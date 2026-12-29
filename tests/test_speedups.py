"""The training-loop speed-ups (conf/speedups/, bla/speedups/PLAN.md items 1-7), each against the code path it replaces:
  1 fused_adamw      Lightning trains with a fused AdamW + gradient clipping (our configure_gradient_clipping clips exactly as
                     Lightning's own), the steps match the foreach ones to rounding, and a resume sets the optimizer to the run's
                     choice whatever the checkpoint's (foreach -> fused and back), "step" on the right device
  2 batched_photom   the training's rendering loss and its gradient into x0_hat = the per-item path's (to rendering rounding)
  3 checkpoint_mid   the middle blocks un-checkpointed: the same forward and gradients, fewer checkpointed blocks
  4 foreach_ema      bit for bit the per-tensor update
  5 clock_sync       events: the union of the batches' [start, GPU end] intervals, ~ the synchronizing clock's total
  6 fast_loss_parts  the same parts / counts (exact counts), the loss to rounding, the gradient into the prediction bit for bit
  7 sparse_x0        the scattered dense x0_raw = the dataset's dense one, bit for bit
  8 fast_gather      the AdaLN rows' / the photom slot gather's gradients bit for bit (tests/test_fast_gather.py)
  conf/speedups/none.yaml is the code before them; the default (and a config without the key) is all.yaml, all eight on.
  With diffusion.fill (smooth-fill): sparse + GPU fill = dense + GPU fill bit for bit, fast x0_hit = the full sums', and the batched
  render prunes diffusion.dead_slots' dead slots as the per-item path does."""
import os
import random
import sys
import time
import types

import lightning.pytorch as pl
import numpy as np
import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

import gs_diffusion as gd
import module
import train_gs

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden"))
import make_corrector_off_golden as base  # noqa: E402
import make_corrector_split_golden as sg  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- config


def test_defaults_are_all_on():
  none = OmegaConf.load(os.path.join(ROOT, "conf", "speedups", "none.yaml"))
  allc = OmegaConf.load(os.path.join(ROOT, "conf", "speedups", "all.yaml"))
  assert dict(allc) == train_gs.SPEEDUP_DEFAULTS == gd.SPEEDUP_DEFAULTS
  assert set(allc) == set(none) and all(allc[k] != none[k] for k in none)   # all eight switched
  # none.yaml = the code before the speed-ups (each switch at the value that skips it)
  assert dict(none) == {"fused_adamw": False, "batched_photom": False, "checkpoint_mid": True, "foreach_ema": False,
                        "clock_sync": "step", "fast_loss_parts": False, "sparse_x0": False, "fast_gather": False}
  for k, v in train_gs.SPEEDUP_DEFAULTS.items():   # a config without the group (old runs resumed, eval_diffusion, tests): all on
    assert train_gs.speedup(OmegaConf.create({}), k) == v
  assert train_gs.speedup is gd.speedup


def test_hydra_group(tmp_path):
  from hydra import compose, initialize_config_dir
  with initialize_config_dir(config_dir=os.path.join(ROOT, "conf"), version_base=None):
    assert dict(compose(config_name="train_gs", overrides=[f"output_dir={tmp_path}"]).speedups) == train_gs.SPEEDUP_DEFAULTS
    off = compose(config_name="train_gs", overrides=[f"output_dir={tmp_path}", "speedups=none", "speedups.fused_adamw=true"])
    assert off.speedups.fused_adamw and not off.speedups.sparse_x0 and off.speedups.clock_sync == "step"


# ---------------------------------------------------------------- 4 EMA


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_foreach_ema_bit_identical(device):
  if device == "cuda" and not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU")
  torch.manual_seed(0)
  m = nn.Sequential(nn.Linear(16, 32), nn.LayerNorm(32), nn.Linear(32, 7)).to(device)
  m[1].weight.requires_grad_(False)   # (frozen parameters have no average)
  a, b = gd.EMAWeights(m, 0.999), gd.EMAWeights(m, 0.999, foreach=True)
  for i in range(12):
    with torch.no_grad():
      for p in m.parameters():
        p.add_(0.01 * torch.randn_like(p))
    a.update(m)
    b.update(m)
  assert set(a.shadow) == set(b.shadow) and a.updates == b.updates
  for n in a.shadow:
    assert torch.equal(a.shadow[n], b.shadow[n]), n


# ---------------------------------------------------------------- 6 fast loss parts


def _model(kind, **diffusion):
  if kind == "split":
    m, _ = sg.build_split("empty", **diffusion)
  else:
    m, _ = base.build("empty", **diffusion)
  return m


class _FixedHead(nn.Module):
  """Returns fixed leaf predictions (so the gradient into the prediction itself is compared, not through a head whose CPU backward
  accumulates in a nondeterministic order)."""

  def __init__(self, pred, pred_br=None):
    super().__init__()
    self.pred, self.pred_br = pred, pred_br

  def forward(self, *a, branches=False, **kw):
    return (self.pred, self.pred_br) if branches else self.pred


NOHIT = {"mode": "on", "nohit": True, "free": "none"}   # diffusion.fill nohit (smooth-fill): its x0_hit part


@pytest.mark.parametrize("kind", ["split", "trunk"])
@pytest.mark.parametrize("cond_p", [0.0, 0.5])
@pytest.mark.parametrize("fill,dead", [(None, False), (NOHIT, False), (None, True)])   # (fill and dead_slots: one or the other)
def test_fast_loss_parts_against_the_full_sums(kind, cond_p, fill, dead):
  m = _model(kind, cond_dropout={"p": cond_p}, **({"fill": fill} if fill else {}))
  assert m.fill_nohit == bool(fill)
  feats, hit, x0_raw, _, _ = base.data(b=4)
  kw = {"dead": hit & (torch.rand(hit.shape, generator=torch.Generator().manual_seed(11)) < 0.3)} if dead else {}
  g = torch.Generator().manual_seed(3)
  shape = (4, base.L, gd.CHANNELS, base.H, base.H)
  out = {}
  for fast in (False, True):
    pred = (torch.randn(shape, generator=g) if not out else out[False]["pred0"]).clone().requires_grad_(True)
    pred_br = None
    if kind == "split":
      br0 = torch.randn((4, base.L, len(gd.SPLIT_INDEX), base.H, base.H), generator=g) if not out else out[False]["br0"]
      pred_br = br0.clone().requires_grad_(True)
    m.head = _FixedHead(pred, pred_br)
    m.fast_parts = fast
    torch.manual_seed(7)
    loss, parts, counts, x0_hat, t = m.training_loss(feats, hit, x0_raw, return_pred=True, **kw)
    loss.backward()
    out[fast] = dict(loss=loss.detach(), parts=parts, counts=counts, t=t, grad=pred.grad, grad_br=None if pred_br is None else pred_br.grad,
                     pred0=pred.detach(), br0=None if pred_br is None else pred_br.detach(), rng=torch.get_rng_state())
  a, b = out[False], out[True]
  assert torch.equal(a["t"], b["t"]) and torch.equal(a["rng"], b["rng"])   # the same random stream
  assert torch.allclose(a["loss"], b["loss"], rtol=2e-6, atol=0)
  assert list(a["parts"]) == list(b["parts"]) and list(a["counts"]) == list(b["counts"])
  if cond_p:
    assert "cond_kept" in a["parts"]
  if dead:   # dead_slots unoccupied: the dead slots are in no part
    assert float(a["counts"]["opacity"]) == float((hit & ~kw["dead"]).sum())
  if fill:   # the hit-only x0 loss: over fewer slots than the loss (the filled no-hit slots of kept tokens are in the loss)
    assert "x0_hit" in a["parts"] and 0 < float(a["counts"]["x0_hit"]) < float(a["counts"]["opacity"])
  for k in a["counts"]:
    assert torch.equal(torch.as_tensor(a["counts"][k]), torch.as_tensor(b["counts"][k])), k
  for k, v in a["parts"].items():
    if v.dtype == torch.bool:
      assert torch.equal(v, b["parts"][k])
    else:
      assert torch.allclose(v, b["parts"][k], rtol=2e-6, atol=1e-12), k
  # the gradient into the prediction: bit for bit (d sum / d slot is 1 / count either way)
  if kind == "split":
    assert torch.equal(a["grad_br"], b["grad_br"]) and a["grad_br"].abs().sum() > 0
    assert a["grad"] is None and b["grad"] is None   # (the merged prediction is only logged)
  else:
    assert torch.equal(a["grad"], b["grad"]) and a["grad"].abs().sum() > 0


@pytest.mark.parametrize("kind", ["split", "trunk"])
@pytest.mark.parametrize("fill", [None, NOHIT])
def test_fast_loss_parts_real_heads_with_corrector(kind, fill):
  corr = sg.CORR if kind == "split" else {"enabled": True, "num_blocks": 2, "photom": "both", "residual": False}
  feats, hit, x0_raw, _, _ = base.data(b=3)
  res = {}
  for fast in (False, True):
    m = _model(kind, corrector=corr, **({"fill": fill} if fill else {}))
    m.fast_parts = fast
    torch.manual_seed(7)
    loss, parts, counts, x0_hat, t, c = m.training_loss(feats, hit, x0_raw, return_pred=True, corrector=True)
    (loss + c["loss"]).backward()
    res[fast] = (loss.detach(), parts, c["loss"].detach(), c["parts"], {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})
  (la, pa, ca, cpa, ga), (lb, pb, cb, cpb, gb) = res[False], res[True]
  assert torch.allclose(la, lb, rtol=2e-6) and torch.allclose(ca, cb, rtol=2e-6)
  assert ("x0_hit" in pa) == bool(fill)
  for x, y in ((pa, pb), (cpa, cpb)):
    assert list(x) == list(y)
    for k in x:
      assert torch.allclose(x[k], y[k], rtol=2e-6, atol=1e-12), k
  assert set(ga) == set(gb)
  for n in ga:   # (the packed head's CPU backward accumulates in a nondeterministic order: ~1e-7 run to run)
    assert torch.allclose(ga[n], gb[n], rtol=1e-5, atol=1e-7), n


def test_fast_log_parts_one_sync_same_logs():
  logged = {False: [], True: []}
  parts = {"a": torch.tensor(0.5), "b": torch.tensor(0.25), "t0-0.25": torch.tensor(0.0)}
  counts = {"a": torch.tensor(12.0), "b": torch.tensor(3.0), "t0-0.25": torch.tensor(0.0)}
  for fast in (False, True):
    fake = types.SimpleNamespace(cfg=OmegaConf.create({"speedups": {"fast_loss_parts": fast}}), device=torch.device("cpu"),
                                 _log_metric=lambda stage, k, v, n, fast=fast: logged[fast].append((stage, k, float(v), n)))
    train_gs.GSLightningModule._log_parts(fake, "train", "loss/x0", parts, counts)
  assert logged[False] == logged[True] == [("train", "loss/x0/a", 0.5, 12), ("train", "loss/x0/b", 0.25, 3)]


# ---------------------------------------------------------------- 3 checkpoint the middle or not


def test_checkpoint_mid_off_same_forward_and_gradients(monkeypatch):
  feats, hit, x0_raw, _, _ = base.data(b=3)
  calls = []
  real = torch.utils.checkpoint.checkpoint
  monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
  res = {}
  for mid in (True, False):
    cfg = sg.split_cfg(token_drop="empty", checkpoint_activations=True)
    cfg.speedups = {"checkpoint_mid": mid}
    torch.manual_seed(0)
    m = gd.GSDiffusionModel(cfg, base.stats())
    sg.perturb(m.head, 1)
    m._feats = lambda f: f
    assert m.head.checkpoint_mid is mid
    calls.clear()
    torch.manual_seed(7)
    loss, parts, counts, x0_hat, t = m.training_loss(feats, hit, x0_raw, return_pred=True)
    loss.backward()
    res[mid] = (loss.detach(), x0_hat.detach(), {n: p.grad for n, p in m.named_parameters() if p.grad is not None}, len(calls))
  (la, xa, ga, na), (lb, xb, gb, nb) = res[True], res[False]
  n_mid = len(m.head.mid_blocks)
  assert na == nb + n_mid and nb == len(m.head.blocks)   # the middle's blocks no longer checkpointed, the branch blocks still
  assert torch.equal(la, lb) and torch.equal(xa, xb)
  for n in ga:   # (the packed head's CPU backward: ~1e-7 nondeterministic)
    assert torch.allclose(ga[n], gb[n], rtol=1e-5, atol=1e-7), n


def test_checkpoint_mid_default_follows_checkpoint_activations():
  cfg = sg.split_cfg(token_drop="empty", checkpoint_activations=True)   # the golden configs: speedups=none
  m = gd.GSDiffusionModel(cfg, base.stats())
  assert m.head.checkpoint_mid is True and m.fast_parts is False
  del cfg["speedups"]   # a config without the group: the speed-ups' defaults, all on
  m = gd.GSDiffusionModel(cfg, base.stats())
  assert m.head.checkpoint_mid is False and m.fast_parts is True


# ---------------------------------------------------------------- 7 sparse x0


def _dense_x0(b, seed=0):
  g = torch.Generator().manual_seed(seed)
  hit = torch.rand(b, 6, 8, 8, generator=g) < 0.3
  x0 = torch.randn(b, gd.CHANNELS, 6, 8, 8, generator=g).half() * hit[:, None]
  return x0, hit


def test_scatter_x0_rows_round_trip():
  x0, hit = _dense_x0(3)
  feats = []
  for i in range(3):
    rows = x0[i].permute(1, 2, 3, 0)[hit[i]]   # (N_i, C) in np.nonzero order
    feats.append({"x0_rows": rows, "source": {"hit": hit[i]}, "source_view": i})
  batch = gd.collate_sparse_x0(feats)
  assert batch["batch_size"] == 3 and batch["x0_rows"].shape == (int(hit.sum()), gd.CHANNELS)
  out = gd.scatter_x0_rows(batch)
  assert "x0_rows" not in out and out["x0_raw"].dtype == torch.float16 and torch.equal(out["x0_raw"], x0)
  bad = gd.collate_sparse_x0(feats)
  bad["x0_rows"] = bad["x0_rows"][1:]
  with pytest.raises((RuntimeError, IndexError)):
    gd.scatter_x0_rows(bad)


def test_encode_grid_rows_are_the_dense_values():
  L, H = 3, 5
  rng = np.random.default_rng(0)
  valid = rng.random((L, H, H)) < 0.4
  n = int(valid.sum())
  q = rng.normal(size=(n, 4))
  grid = gd.Grid(valid, np.nonzero(valid), {
    "gaussian_means": (rng.normal(size=(n, 3)) + [0, 0, 3]).astype(np.float32),
    "gaussian_scales": rng.random((n, 3)).astype(np.float32) * 0.1,
    "gaussian_quats": (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32),
    "gaussian_opacities": rng.random(n).astype(np.float32), "gaussian_colors": rng.random((n, 3)).astype(np.float32)})
  xyz = np.full((L, H, H, 3), np.nan, np.float32)
  xyz[valid] = rng.normal(size=(n, 3)).astype(np.float32)
  source = {"hit": torch.from_numpy(valid), "xyz_cam": torch.from_numpy(xyz), "pose_gl": torch.eye(4),
            "K_depth": torch.tensor([[50.0, 0, 2.5], [0, 50.0, 2.5], [0, 0, 1]])}
  for enc in ({}, {"scale_order": "sorted", "scale_floor_px": 0.1}, {"scale_order": "sorted", "scale_floor_px": 0.1,
                                                                    "scale_floor_mode": "add", "rot_form": "canonical"}):
    dense = gd.encode_grid(grid, source, **enc)
    rows = gd.encode_grid(grid, source, rows=True, **enc)
    assert rows.shape == (n, gd.CHANNELS)
    assert np.array_equal(dense[:, valid].T, rows) and not dense[:, ~valid].any()


@pytest.mark.data
@pytest.mark.parametrize("variant", ["plain", "dead", "nohit", "t1dead", "t1deadmix"])
def test_sparse_dataset_items_scatter_to_the_dense_ones(data_dir, variant, monkeypatch):
  import tempfile
  from gs_dataset import WTFeatureDataset, render_catalog
  from util import collate_with_batch_size
  idx, src = gd.build_grid_index(data_dir("grids_test", "fit", "grids"))
  if not os.path.exists(src):
    pytest.skip(f"local test data missing: {src}")
  listing = gd.make_listing(idx, src, os.path.join(tempfile.mkdtemp(), "listing.h5"))
  cat = render_catalog(src)
  cat = cat.take([p for p, v in enumerate(cat.df["view_idx"].to_list()) if v in set(idx)])
  enc = {"scale_order": "sorted", "scale_floor_px": 0.1}
  fill = {"nohit": {"mode": "on", "nohit": True, "free": "none"}, "t1dead": {"mode": "on", "nohit": True, "free": "dead"},
          "t1deadmix": {"mode": "on", "nohit": True, "free": "dead", "method": "mix", "mix_alpha": 0.5}}.get(variant)
  w = gd.GridTargetDataset(WTFeatureDataset(listing, cat, num_layers=6, num_views=2, depth_size=None, image_size=504,
                                            read_features=False), idx, enc, dead_opacity=0.01 if variant == "dead" else None,
                           fill=fill)
  n = min(len(w), 3)
  if fill:   # the training loader's way (train_gs.fill_on_device): the loader ships the free mask, the fill runs on the device
    with pytest.raises(ValueError, match="fill_in_loader"):
      gd.SparseX0Dataset(w)[0]   # the fill in the loader: a filled x0 is no hit rows
    w.fill_in_loader = False
  random.seed(5)
  dense = collate_with_batch_size([w[i] for i in range(n)])
  random.seed(5)
  sparse = gd.collate_sparse_x0([gd.SparseX0Dataset(w)[i] for i in range(n)])
  assert "x0_raw" not in sparse and sparse["x0_rows"].dtype == torch.float16
  assert set(sparse) == set(dense) - {"x0_raw"} | {"x0_rows"}   # (dead, fill_pending, fill_free: the dense item's)
  dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  monkeypatch.delenv("GSVIAWT_FILL_TIMING", raising=False)
  fake = types.SimpleNamespace(cfg=OmegaConf.create({"diffusion": {"fill": fill}} if fill else {}), device=dev)

  def to_dev(b):
    return {k: (v.to(dev) if torch.is_tensor(v) else {kk: vv.to(dev) for kk, vv in v.items()} if isinstance(v, dict) else v)
            for k, v in b.items()}
  if variant == "dead":
    assert torch.equal(sparse["dead"], dense["dead"]) and dense["dead"].any()
  if variant in ("t1dead", "t1deadmix"):
    assert torch.equal(sparse["fill_free"], dense["fill_free"]) and dense["fill_free"].any()
  unfilled = dense["x0_raw"]
  dense = train_gs.GSLightningModule.on_after_batch_transfer(fake, to_dev(dense), 0)
  got = train_gs.GSLightningModule.on_after_batch_transfer(fake, to_dev(sparse), 0)
  assert got["x0_raw"].dtype == dense["x0_raw"].dtype and torch.equal(got["x0_raw"], dense["x0_raw"])
  assert torch.equal(sparse["image"], dense["image"].cpu()) and torch.equal(sparse["views"]["rgb"], dense["views"]["rgb"].cpu())
  assert fill is None or not torch.equal(dense["x0_raw"].cpu(), unfilled.float())   # (the fill ran)
  with pytest.raises(ValueError, match="slot_shuffle"):
    gd.SparseX0Dataset(gd.GridTargetDataset(w.inner, idx, enc, augment={"slot_shuffle": True}))


def test_sparse_x0_default_falls_back_to_dense_with_slot_shuffle():
  """speedups.sparse_x0 (on by default) with diffusion.augment.slot_shuffle: the training loader stays dense (no error);
  without it the loader is the sparse one."""
  for augment in (None, {"slot_shuffle": True}):
    ds = gd.GridTargetDataset.__new__(gd.GridTargetDataset)   # (only what the loader's construction reads)
    ds.inner, ds.augment = [0, 1], augment
    dm = types.SimpleNamespace(train_ds=ds, cfg=OmegaConf.create({"diffusion": {"enabled": True}, "data": {}, "loader": {"batch_size": 1}}))
    loader = train_gs.GSDataModule.train_dataloader(dm)
    assert isinstance(loader.dataset, gd.SparseX0Dataset) == (augment is None)
    assert (loader.collate_fn is gd.collate_sparse_x0) == (augment is None)


def test_on_after_batch_transfer_scatters_training_batches_only():
  x0, hit = _dense_x0(2, seed=1)
  rows = torch.cat([x0[i].permute(1, 2, 3, 0)[hit[i]] for i in range(2)])
  fake = types.SimpleNamespace()
  out = train_gs.GSLightningModule.on_after_batch_transfer(fake, {"x0_rows": rows, "source": {"hit": hit}, "batch_size": 2}, 0)
  assert torch.equal(out["x0_raw"], x0)
  dense = {"x0_raw": x0, "source": {"hit": hit}}
  assert train_gs.GSLightningModule.on_after_batch_transfer(fake, dense, 0) is dense


@pytest.mark.parametrize("free", [False, True])
def test_sparse_then_gpu_fill_equals_dense_fill(free, monkeypatch):
  """diffusion.fill on the device after speedups.sparse_x0's scatter (one on_after_batch_transfer: scatter, then fill) = the dense
  batch's fill, bit for bit; free (T1 dead): the loader's free mask rides along."""
  monkeypatch.delenv("GSVIAWT_FILL_TIMING", raising=False)
  x0, hit = _dense_x0(2, seed=1)
  hit[:, 0] = True   # (a hit in every layer pair, so the push-pull has sources)
  x0 = torch.randn(x0.shape, generator=torch.Generator().manual_seed(2)).half() * hit[:, None]
  rows = torch.cat([x0[i].permute(1, 2, 3, 0)[hit[i]] for i in range(2)])
  fr = hit & (torch.rand(hit.shape, generator=torch.Generator().manual_seed(3)) < 0.3) if free else None
  dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  cfg = OmegaConf.create({"diffusion": {"fill": {"mode": "on", "nohit": True, "free": "dead" if free else "none"}}})
  fake = types.SimpleNamespace(cfg=cfg, device=dev)

  def batch(**x0_part):
    return {**x0_part, "source": {"hit": hit.clone()}, "batch_size": 2, "fill_pending": torch.ones(2, dtype=torch.bool),
            **({"fill_free": fr.clone()} if free else {})}
  dense = train_gs.GSLightningModule.on_after_batch_transfer(fake, batch(x0_raw=x0.clone()), 0)
  sparse = train_gs.GSLightningModule.on_after_batch_transfer(fake, batch(x0_rows=rows.clone()), 0)
  for out in (dense, sparse):
    assert "x0_rows" not in out and "fill_pending" not in out and "fill_free" not in out
  assert torch.equal(sparse["x0_raw"], dense["x0_raw"]) and sparse["x0_raw"].dtype == torch.float32
  got = sparse["x0_raw"].cpu()
  assert got.permute(0, 2, 3, 4, 1)[~hit].abs().sum() > 0   # (filled: not the zeros at the no-hit slots)
  if free:
    assert (got[:, 0][fr] == -7).all()   # freed: off


# ---------------------------------------------------------------- 2 batched photometric render


def _photom_fake(data_dir, batched, floor_px=None, dead=False, enc=None):
  """enc: the x0 encoding (None: the default); its opacity_form / opacity_eps set on the model."""
  import tempfile
  from gs_dataset import WTFeatureDataset, render_catalog
  from module import DSSIMLoss
  from util import collate_with_batch_size
  idx, src = gd.build_grid_index(data_dir("grids_test", "fit", "grids"))
  if not os.path.exists(src):
    pytest.skip(f"local test data missing: {src}")
  listing = gd.make_listing(idx, src, os.path.join(tempfile.mkdtemp(), "listing.h5"))
  cat = render_catalog(src)
  cat = cat.take([p for p, v in enumerate(cat.df["view_idx"].to_list()) if v in set(idx)])
  w = gd.GridTargetDataset(WTFeatureDataset(listing, cat, num_layers=6, num_views=2, depth_size=None, image_size=504,
                                            read_features=False), idx, enc, dead_opacity=0.01 if dead else None)
  mean, std, lo, hi = gd.compute_stats(w, idx)[:4]
  dev = torch.device("cuda")
  model = gd.GSDiffusionModel.__new__(gd.GSDiffusionModel)
  torch.nn.Module.__init__(model)
  model.backbone = None
  if floor_px is not None:
    model.floor_add_px = floor_px
  model.opacity_form, model.opacity_eps = w.encoding["opacity_form"], w.encoding["opacity_eps"]
  for n, v in (("x0_mean", mean), ("x0_std", std), ("x0_lo", lo), ("x0_hi", hi)):
    model.register_buffer(n, v.float())
  cfg = OmegaConf.create({"loss": {"photom": {"for": ["target"], "l1_weight": 1.0, "dssim_weight": 0.85}},
                          "diffusion": {"photom": {"enabled": True, "weight": 1.0, "t_range": [0.0, 0.7], "t_reduce": "max",
                                                   "validate": True},
                                        **({"dead_slots": {"mode": "unoccupied", "opacity": 0.01}} if dead else {})},
                          "speedups": {"batched_photom": batched}})
  logged = {}
  fake = types.SimpleNamespace(cfg=cfg, device=dev, model=model.to(dev), dssim=DSSIMLoss(reduction="none").to(dev),
                               _log_metric=lambda stage, k, v, n: logged.__setitem__(f"{stage}/{k}", (float(v), n)))
  for name in ("_render_photom", "_photom_per_volume", "_log_photom"):
    setattr(fake, name, (lambda f: lambda *a: f(fake, *a))(getattr(train_gs.GSLightningModule, name)))
  random.seed(11)
  batch = collate_with_batch_size([w[i] for i in range(len(w))])
  batch = {k: (v.to(dev) if torch.is_tensor(v) else {kk: vv.to(dev) for kk, vv in v.items()} if isinstance(v, dict) else v)
           for k, v in batch.items()}
  x0 = ((batch["x0_raw"].float().permute(0, 2, 1, 3, 4) - mean.to(dev)[None, None, :, None, None])
        / std.to(dev)[None, None, :, None, None])
  return fake, batch, x0, logged


@pytest.mark.cuda
@pytest.mark.data
@pytest.mark.parametrize("floor_px,dead", [(None, False), (0.1, False), (None, True)])
def test_batched_photom_matches_the_per_item_render(data_dir, floor_px, dead):
  """dead: diffusion.dead_slots unoccupied -- the per-item path's prune_dead (the dense decode's dead slots at opacity 0) and the
  batched render's own (the gathered rows') render the same pruned prediction."""
  res = {}
  for batched in (False, True, "again"):   # again: the per-item path once more (its own run-to-run noise)
    fake, batch, x0, logged = _photom_fake(data_dir, batched is True, floor_px, dead)
    g = torch.Generator(device="cuda").manual_seed(0)
    x0_hat = (x0 + 0.3 * torch.randn(x0.shape, device="cuda", generator=g)).requires_grad_(True)
    t = torch.full((x0.shape[0], 6), 0.1, device="cuda")
    t[0, 2] = 0.9   # one volume gated off
    with torch.autocast("cuda", dtype=torch.bfloat16):
      loss = train_gs.GSLightningModule._diffusion_photom(fake, "train", batch, x0_hat, t)
    loss.backward()
    res[batched] = (loss.detach(), x0_hat.grad, dict(logged))
  (la, ga, loga), (lb, gb, logb), (_, ga2, _) = res[False], res[True], res["again"]
  assert float(la) > 0 and torch.allclose(la, lb, rtol=1e-5)
  assert set(loga) == set(logb)
  for k in loga:
    assert abs(loga[k][0] - logb[k][0]) <= 1e-4 * max(1.0, abs(loga[k][0])) and loga[k][1] == logb[k][1], k
  hit = batch["source"]["hit"]
  assert float((gb.abs().sum(2) * ~hit).max()) == 0   # no gradient outside the hit slots (the padding rows)
  if dead:   # pruned: the dead slots get no gradient on either path (a Gaussian at opacity 0 is not in the image)
    d = batch["dead"]
    assert d.any() and (d & hit).equal(d)
    assert float(ga.abs().sum(2)[d].max()) == 0 and float(gb.abs().sum(2)[d].max()) == 0
    hit = hit & ~d
  # per slot: all but a handful agree to ~1e-6 of the channel's largest gradient. The handful (degenerate Gaussians: rotation /
  # offset channels) differ by O(the largest) -- as much as the per-item path differs from ITSELF run to run (the rasterizer's
  # atomic accumulation of near-cancelling terms): at most as many outliers as the per-item path's own, plus a margin
  for c in range(gd.CHANNELS):
    a, b, a2 = ga[:, :, c][hit], gb[:, :, c][hit], ga2[:, :, c][hit]
    scale = a.abs().max()
    d = (a - b).abs() / scale
    assert float(torch.quantile(d[:1_000_000], 0.999)) <= 1e-4, c
    outliers, own = int((d > 1e-3).sum()), int(((a - a2).abs() / scale > 1e-3).sum())
    assert outliers <= 2 * own + max(3, 2e-5 * a.numel()), (c, outliers, own)


@pytest.mark.cuda
@pytest.mark.data
def test_batched_photom_validation_stays_per_item(data_dir, monkeypatch):
  fake, batch, x0, logged = _photom_fake(data_dir, True)
  called = []
  monkeypatch.setattr(train_gs, "render_x0_batched", lambda *a: called.append(1))
  t = torch.full((x0.shape[0], 6), 0.1, device="cuda")
  with torch.no_grad():
    train_gs.GSLightningModule._diffusion_photom(fake, "val_views_sval", batch, x0, t)
  assert not called


# ---------------------------------------------------------------- 1 fused AdamW


class _Tiny(train_gs.GSLightningModule):
  """GSLightningModule's optimizer / clipping / resume code on a tiny MLP (not a diffusion model: no EMA, no spike skip)."""

  def __init__(self, fused, seen=None):
    pl.LightningModule.__init__(self)
    self.views_seen = self.pixels_seen = 0
    self.ema, self.spike_skip, self._ema_fresh, self._accepted_since_step = None, None, True, False
    self.cfg = OmegaConf.create({"optim": {"_target_": "torch.optim.AdamW", "_partial_": True, "lr": 1e-2}, "optim_groups": {"backbone": {"lr": 1e-3}},
                                 "sched": None, "speedups": {"fused_adamw": fused}})
    torch.manual_seed(0)
    self.model = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 8))
    self.clock = None
    self.seen = seen if seen is not None else []
    self.norms = []

  def training_step(self, batch, i):
    return 100 * (self.model(batch) - 1).square().mean()   # gradients well above the clip value

  def on_before_optimizer_step(self, optimizer):
    self.norms.append(float(torch.nn.utils.get_total_norm([p.grad for p in self.parameters() if p.grad is not None])))

  def on_train_start(self):
    self._set_fused()
    opt = self.trainer.optimizers[0]
    self.seen.append(([g.get("fused") for g in opt.param_groups],
                      sorted({s["step"].device.type for s in opt.state.values() if "step" in s})))


def _fit(module, steps, ckpt_path=None, save=None):
  # every batch the same: a resumed fit restarts the epoch, and must see what the uninterrupted one saw
  data = torch.utils.data.DataLoader(torch.randn(4, 8, generator=torch.Generator().manual_seed(1)).repeat(16, 1), batch_size=4)
  trainer = pl.Trainer(max_steps=steps, precision="bf16-mixed", gradient_clip_val=1.0, gradient_clip_algorithm="norm", logger=False,
                       enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False, accelerator="gpu",
                       devices=1)
  trainer.fit(module, data, ckpt_path=ckpt_path)
  if save:
    trainer.save_checkpoint(save)
  return trainer


@pytest.mark.cuda
def test_fused_adamw_trains_with_clipping_like_foreach():
  ref, fused = _Tiny(False), _Tiny(True)
  _fit(ref, 6)
  t = _fit(fused, 6)
  opt = t.optimizers[0]
  assert all(g["fused"] for g in opt.param_groups)
  assert min(ref.norms) > 1.0   # clipping active
  for a, b in zip(ref.parameters(), fused.parameters()):
    assert torch.allclose(a, b, rtol=1e-4, atol=1e-6)


@pytest.mark.cuda
def test_fused_clipping_is_lightnings():
  from lightning.pytorch.plugins.precision import MixedPrecision
  from lightning.pytorch.utilities import GradClipAlgorithmType
  torch.manual_seed(0)
  ps = [nn.Parameter(torch.randn(5, 3, device="cuda")) for _ in range(3)]
  grads = [torch.randn_like(p) * 10 for p in ps]
  out = {}
  for fused in (False, True):
    for p, g in zip(ps, grads):
      p.grad = g.clone()
    opt = torch.optim.AdamW(ps, fused=fused)
    trainer = types.SimpleNamespace(precision_plugin=MixedPrecision("bf16-mixed", "cuda"), gradient_clip_val=1.0,
                                    gradient_clip_algorithm="norm")
    fake = types.SimpleNamespace(cfg=OmegaConf.create({"speedups": {"fused_adamw": fused}}), trainer=trainer)
    if fused:
      train_gs.GSLightningModule.configure_gradient_clipping(fake, opt, 1.0, "norm")
    else:   # Lightning's own path
      trainer.precision_plugin.clip_gradients(opt, 1.0, GradClipAlgorithmType.NORM)
    out[fused] = [p.grad.clone() for p in ps]
  assert all(torch.equal(a, b) for a, b in zip(out[False], out[True]))
  assert abs(float(torch.nn.utils.get_total_norm(out[True])) - 1.0) < 1e-5


@pytest.mark.cuda
def test_fused_resume_sets_the_runs_choice(tmp_path):
  seen = []
  _fit(_Tiny(False, seen), 3, save=tmp_path / "foreach.ckpt")
  t = _fit(_Tiny(True, seen), 6, ckpt_path=tmp_path / "foreach.ckpt", save=tmp_path / "fused.ckpt")   # foreach -> fused
  assert seen[-1] == ([True], ["cuda"])
  assert t.global_step == 6
  _fit(_Tiny(False, seen), 8, ckpt_path=tmp_path / "fused.ckpt")                                    # fused -> foreach
  assert seen[-1] == ([None], ["cpu"])
  # resumed = uninterrupted, to rounding
  cont, part = _Tiny(True), _Tiny(True)
  _fit(cont, 6)
  _fit(_Tiny(True), 3, save=tmp_path / "f3.ckpt")
  _fit(part, 6, ckpt_path=tmp_path / "f3.ckpt")
  for a, b in zip(cont.parameters(), part.parameters()):
    assert torch.allclose(a, b, rtol=1e-5, atol=1e-7)


# ---------------------------------------------------------------- 5 the clock without a per-batch synchronize


@pytest.mark.cuda
def test_events_clock_counts_the_gpu_work_once():
  dev = torch.device("cuda")
  x = torch.randn(2048, 2048, device=dev)
  pl_module = types.SimpleNamespace(device=dev)
  trainer = types.SimpleNamespace(should_stop=False)

  def gpu_work():
    y = x
    for _ in range(12):
      y = (y @ x).tanh()
    return y

  for _ in range(3):
    gpu_work()
  torch.cuda.synchronize()
  e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
  e0.record(); gpu_work(); e1.record(); e1.synchronize()
  per_batch = e0.elapsed_time(e1) / 1e3

  def run(sync, gap):
    clock = module.TrainClock(sync=sync)
    tail = clock.tail()
    torch.cuda.synchronize()
    g0, g1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    g0.record()
    wall0, last = time.monotonic(), 0.0
    for _ in range(20):
      tail.on_train_batch_start(trainer, pl_module, None, 0)
      gpu_work()
      clock.on_train_batch_end(trainer, pl_module, None, None, 0)
      s = clock.seconds()
      assert s >= last   # never backwards
      last = s
      time.sleep(gap)   # host-side work off the clock (events: the GPU may still run the batch meanwhile)
    g1.record()
    g1.synchronize()
    return clock.state_dict()["elapsed"], time.monotonic() - wall0, g0.elapsed_time(g1) / 1e3, clock

  # no host gap: the two clocks measure the same
  step, _, _, _ = run("step", 0.0)
  ev, wall, _, clock = run("events", 0.0)
  assert abs(ev - step) <= 0.15 * step and ev <= wall and not clock._pending
  # a host gap shorter than the batch's GPU work: the GPU never idles, the events clock is its busy span (the batches' union)
  ev, wall, span, _ = run("events", 0.3 * per_batch)
  assert ev <= wall and abs(ev - span) <= 0.1 * span


def test_events_clock_on_cpu_is_the_step_clock():
  clock = module.TrainClock(sync="events")
  pl_module = types.SimpleNamespace(device=torch.device("cpu"))
  trainer = types.SimpleNamespace(should_stop=False)
  clock.tail().on_train_batch_start(trainer, pl_module, None, 0)
  time.sleep(0.02)
  clock.on_train_batch_end(trainer, pl_module, None, None, 0)
  assert 0.02 <= clock.state_dict()["elapsed"] < 0.5 and not clock._pending
  with pytest.raises(ValueError):
    module.TrainClock(sync="never")

