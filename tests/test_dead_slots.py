"""diffusion.dead_slots (mode unoccupied): the hit slots whose FITTED opacity is under the threshold are treated in training like slots
without a hit -- noise as the network input, no x0 loss (trunk, split form, corrector), the rendering loss renders the prediction
without them, out of the x0 statistics (own cache dir) -- with the token packing of the hit mask; sampling unchanged. Off: the
golden 28dd842 outputs bit for bit (trunk and split). eval_diffusion's +dead_slots_oracle zeroes exactly the dead slots' opacity."""
import os
import sys
import types

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import gs_diffusion as gd
import train_gs
import eval_diffusion

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden"))
import make_corrector_off_golden as golden  # noqa: E402
import make_corrector_split_golden as sg  # noqa: E402
from test_corrector import assert_same, no_tf32  # noqa: E402,F401  (no_tf32: the autouse fixture, here too)
from test_scale_encoding import synthetic  # noqa: E402

GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden")
CORR = {"enabled": True, "num_blocks": 2, "photom": "both", "residual": False}


def dead_of(hit, seed=11, p=0.3):
  g = torch.Generator().manual_seed(seed)
  return hit & (torch.rand(hit.shape, generator=g) < p)


def models():
  """(name, model, uses_corrector): the trunk, the split hybrid (phase 3), the split hybrid with a corrector."""
  trunk, _ = golden.build("empty")
  split, _ = sg.build_split("empty")
  split_c, _ = sg.build_split("empty", corrector=CORR)
  sg.perturb(split_c.corrector, 9)
  return [("trunk", trunk, False), ("split", split, False), ("split_corr", split_c, True)]


# ---------------------------------------------------------------- config


def test_normalize_dead_slots():
  assert gd.normalize_dead_slots(None) == {"mode": "off", "opacity": 0.01}
  assert gd.normalize_dead_slots({"mode": False}) == {"mode": "off", "opacity": 0.01}   # YAML's unquoted off
  assert gd.normalize_dead_slots({"mode": "unoccupied", "opacity": 0.02}) == {"mode": "unoccupied", "opacity": 0.02}
  assert gd.dead_threshold(None) is None and gd.dead_threshold({"mode": "unoccupied"}) == 0.01
  for bad in ({"mode": "pruned"}, {"opacity": 0}, {"opacity": 1.0}, {"thr": 0.1}):
    with pytest.raises(ValueError):
      gd.normalize_dead_slots(bad)
  root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
  conf = OmegaConf.load(os.path.join(root, "conf", "train_gs.yaml"))
  assert train_gs.dead_slots(conf) == {"mode": "off", "opacity": 0.01}                # the default: off
  assert train_gs.dead_slots(OmegaConf.create({"diffusion": {"enabled": True}}))["mode"] == "off"


# ---------------------------------------------------------------- off = before (trunk and split), dead all-false = off


@pytest.mark.parametrize("arch", ["trunk", "split"])
def test_off_and_empty_dead_mask_are_28dd842_bit_for_bit(arch):
  if arch == "trunk":
    ref = torch.load(os.path.join(GOLDEN, "corrector_off_28dd842.pt"), weights_only=False)["empty"]
    m, _ = golden.build("empty")
  else:
    ref = torch.load(os.path.join(GOLDEN, "split_off_28dd842.pt"), weights_only=False)["empty"]
    m, _ = sg.build_split("empty")
  feats, hit, x0_raw, _, _ = golden.data()
  for kw in ({}, {"dead": torch.zeros_like(hit)}):
    m.zero_grad(set_to_none=True)
    torch.manual_seed(7)
    loss, parts, counts, x0_hat, tt = m.training_loss(feats, hit, x0_raw, return_pred=True, **kw)
    loss.backward()
    grads = golden.fingerprint({n: p.grad for n, p in m.named_parameters() if p.grad is not None})
    assert_same({"loss": loss.detach(), "parts": parts, "x0_hat": x0_hat.detach(), "t": tt, "rng": torch.get_rng_state()},
                {k: ref[k] for k in ("loss", "parts", "x0_hat", "t", "rng")})
    assert_same(grads, ref["grads"], 1e-6)
    with torch.no_grad():
      assert_same(m.training_loss(feats, hit, x0_raw, seeds=[4, 5, 6], **kw)[0], ref["val_loss"])


def test_module_off_passes_nothing():
  cfg = OmegaConf.create({"diffusion": {"enabled": True}})
  assert train_gs.dead_kw(cfg, {}, "cpu") == {}
  g = {"opacity": torch.rand(1, 2, 1, 3, 3)}
  assert train_gs.prune_dead(cfg, {"dead": torch.ones(1, 2, 3, 3, dtype=torch.bool)}, g) is g


# ---------------------------------------------------------------- unoccupied: input, losses


def head_inputs(m):
  calls = []
  mods = [m.head] + ([m.corrector] if m.has_corrector else [])
  for mod in mods:
    mod.register_forward_pre_hook(lambda _m, args, kw: calls.append((args[1].detach().clone(), args[2].clone())), with_kwargs=True)
  return calls


@pytest.mark.parametrize("which", [0, 1, 2])
def test_unoccupied_dead_slots_get_noise_and_no_loss(which):
  name, m, corr = models()[which]
  feats, hit, x0_raw, _, _ = golden.data()
  dead = dead_of(hit)
  assert dead.any() and (hit & ~dead).any()
  seeds = [4, 5, 6]
  ck = {"corrector": True} if corr else {}
  calls = head_inputs(m)
  with torch.no_grad():
    out = m.training_loss(feats, hit, x0_raw, seeds=seeds, return_pred=True, dead=dead, **ck)
  # the network input: noise at the dead slots (as at the invalid ones), the noisy x0 at the live ones
  _, eps = m.eval_noise(seeds, (3, golden.L, gd.CHANNELS, golden.H, golden.H), torch.device("cpu"))
  x_d, t_d = calls[0]
  dm = dead[:, :, None].expand_as(x_d)
  assert torch.equal(x_d[dm], eps[dm])
  t = out[4]
  live = (hit & ~dead)[:, :, None].expand_as(x_d)
  x0 = m.normalize(x0_raw)
  tt = t[:, :, None, None, None].expand_as(x_d)
  assert torch.equal(x_d[live], ((1 - tt) * x0 + tt * eps)[live])
  if corr:   # C: D's detached prediction at the live slots, D's noise at the dead and invalid ones
    a = (hit & ~dead)[:, :, None].float()
    assert torch.equal(calls[1][0], a * out[3] + (1 - a) * x_d)
  # no loss contribution: the dead slots' targets can be anything
  x0_other = x0_raw.clone()
  x0_other.permute(0, 2, 3, 4, 1)[dead] = 1e3
  with torch.no_grad():
    out2 = m.training_loss(feats, hit, x0_other, seeds=seeds, return_pred=True, dead=dead, **ck)
    full = m.training_loss(feats, hit, x0_other, seeds=seeds, return_pred=True, **ck)
  assert torch.equal(out[0], out2[0]) and float(full[0]) > 100 * float(out[0])
  assert set(out[1]) == set(out2[1]) and all(torch.equal(out[1][k], out2[1][k]) for k in out[1])
  assert int(out[2]["opacity"]) == int((hit & ~dead).sum())                     # the slot counts: the live ones
  if corr:
    assert torch.equal(out[5]["loss"], out2[5]["loss"])
  # the loss = the masked mean over the live slots (trunk: 14 channels; split: the 16 branch channels)
  a = (hit & ~dead)[:, :, None].float()
  if name == "trunk":
    torch.testing.assert_close(out[0], ((out[3] - x0).square() * a).sum() / (a.sum() * gd.CHANNELS))
  else:
    with torch.no_grad():
      _, br = m.head(feats, x_d, t_d, m.pack(hit), branches=True)
    torch.testing.assert_close(out[0], ((br - x0[:, :, list(gd.SPLIT_INDEX)]).square() * a).sum() / (a.sum() * 16))


@pytest.mark.parametrize("which", [0, 1])
def test_unoccupied_keeps_the_packing_of_the_hit_mask(which):
  _, m, _ = models()[which]
  feats, hit, x0_raw, _, _ = golden.data()
  dead = dead_of(hit)
  packs = []
  real = m.pack
  m.pack = lambda h: packs.append(h.clone()) or real(h)
  with torch.no_grad():
    m.training_loss(feats, hit, x0_raw, seeds=[4, 5, 6], dead=dead)
  assert packs and all(torch.equal(p, hit) for p in packs)


def test_unoccupied_gradient_does_not_depend_on_dead_targets():
  m, _ = sg.build_split("empty")
  feats, hit, x0_raw, _, _ = golden.data()
  dead = dead_of(hit)
  x0_other = x0_raw.clone()
  x0_other.permute(0, 2, 3, 4, 1)[dead] = -50.0
  grads = []
  for x in (x0_raw, x0_other):
    m.zero_grad(set_to_none=True)
    m.training_loss(feats, hit, x, seeds=[4, 5, 6], dead=dead)[0].backward()
    grads.append({n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})
  assert grads[0].keys() == grads[1].keys()
  for k in grads[0]:   # (the split head's packed backward accumulates in a nondeterministic order: equal up to rounding)
    torch.testing.assert_close(grads[0][k], grads[1][k], rtol=1e-5, atol=1e-7)


# ---------------------------------------------------------------- rendering loss: pruned


def test_prune_dead_zeroes_exactly_the_dead_opacities_and_flatten_drops_them():
  cfg = OmegaConf.create({"diffusion": {"enabled": True, "dead_slots": {"mode": "unoccupied", "opacity": 0.01}}})
  B, L, H = 2, 3, 4
  hit = torch.rand(B, L, H, H, generator=torch.Generator().manual_seed(0)) < 0.8
  dead = dead_of(hit, p=0.4)
  g = {"opacity": torch.rand(B, L, 1, H, H) * 0.9 + 0.05, "scale": torch.rand(B, L, 3, H, H),
       "rotation": torch.randn(B, L, 4, H, H), "sh_dc": torch.rand(B, L, 3, H, H)}
  with pytest.raises(RuntimeError, match="no 'dead'"):
    train_gs.prune_dead(cfg, {}, g)
  out = train_gs.prune_dead(cfg, {"dead": dead}, g)
  assert (out["opacity"][:, :, 0][dead] == 0).all()
  assert torch.equal(out["opacity"][:, :, 0][~dead], g["opacity"][:, :, 0][~dead])
  assert all(out[k] is g[k] for k in ("scale", "rotation", "sh_dc"))
  xyz = torch.randn(B, L, H, H, 3)
  flat = list(train_gs.flatten_gaussians(B, {k: v for k, v in out.items()}, xyz, hit))
  for b in range(B):   # rendered as pruned: the dead Gaussians are there with opacity 0 (gsplat skips alpha < 1/255)
    assert int((flat[b]["opacities"] > 0).sum()) == int((hit[b] & ~dead[b]).sum())


# ---------------------------------------------------------------- dataset, statistics, checkpoints


def test_dead_mask_and_dataset_item():
  grid, source, xyz_cam, hit = synthetic()
  op = np.moveaxis(grid["gaussian_opacities"], 2, 0).copy()
  op[::2] = 0.004
  op[1, 0, 0] = 0.0099999
  grid["gaussian_opacities"] = np.moveaxis(op, 0, 2)
  m = gd.dead_mask(grid, 0.01)
  assert np.array_equal(m, hit & (op < 0.01)) and m.any() and (hit & ~m).any()
  assert np.array_equal(gd.dead_mask(gd.Grid.from_dense(grid), 0.01), m)

  class Inner:
    volumes = types.SimpleNamespace(df={"view_idx": [3]})
    def __len__(self):
      return 1
    def __getitem__(self, i):
      return {"source": source, "source_view": 3}
  Inner.volumes.df = __import__("polars").DataFrame({"view_idx": [3]})
  import gs_diffusion
  real = gs_diffusion.read_grid
  gs_diffusion.read_grid = lambda path: grid
  try:
    off = gd.GridTargetDataset(Inner(), {3: "x.h5"}, {"scale_order": "sorted", "scale_floor_px": 0.1}, seeded=True)
    on = gd.GridTargetDataset(Inner(), {3: "x.h5"}, {"scale_order": "sorted", "scale_floor_px": 0.1}, seeded=True, dead_opacity=0.01)
    a, b = off[0], on[0]
  finally:
    gs_diffusion.read_grid = real
  assert "dead" not in a and torch.equal(b["dead"], torch.from_numpy(m))
  assert torch.equal(a["x0_raw"], b["x0_raw"])                                  # the targets themselves unchanged
  assert gd.stats_tag(off) == "sort_floor0.1px" and gd.stats_tag(on) == "sort_floor0.1px_deadunocc0.01"
  assert gd.stats_tag(types.SimpleNamespace(encoding=gd.normalize_encoding(None), dead_opacity=0.01)) == "deadunocc0.01"


def test_statistics_leave_the_dead_slots_out(tmp_path, monkeypatch):
  grid, source, xyz_cam, hit = synthetic()
  op = np.moveaxis(grid["gaussian_opacities"], 2, 0).copy()
  op[::2] = 0.004
  grid["gaussian_opacities"] = np.moveaxis(op, 0, 2)
  dead = hit & (op < 0.01)
  path = tmp_path / "mesh0_view3.h5"
  path.write_bytes(b"grid")
  monkeypatch.setattr(gd, "read_grid", lambda p: grid)
  enc = gd.normalize_encoding({"scale_order": "sorted", "scale_floor_px": 0.1})
  inner = [{"source": source, "source_view": 3}]
  cache = str(tmp_path / ".x0_moments")
  off = gd._grid_moments(types.SimpleNamespace(encoding=enc, inner=inner), 0, str(path), cache)
  on = gd._grid_moments(types.SimpleNamespace(encoding=enc, inner=inner, dead_opacity=0.01), 0, str(path), cache)
  x = gd.encode_grid(grid, source, rng=np.random.default_rng(3), **enc).astype(np.float64)
  assert off[2] == int(hit.sum()) and on[2] == int((hit & ~dead).sum())
  np.testing.assert_allclose(on[0], x[:, hit & ~dead].sum(1))
  np.testing.assert_allclose(off[0], x[:, hit].sum(1))
  assert sorted(os.listdir(cache)) == ["sort_floor0.1px", "sort_floor0.1px_deadunocc0.01"]   # own cache dir


def test_checkpoint_keeps_its_dead_slots():
  def module(d):
    cfg = OmegaConf.create({"diffusion": {"enabled": True, **({"dead_slots": d} if d is not None else {})}})
    return types.SimpleNamespace(cfg=cfg, views_seen=0, pixels_seen=0, ema=None, spike_skip=None, model=None)
  M = train_gs.GSLightningModule
  ckpt = {}
  M.on_save_checkpoint(module({"mode": "unoccupied"}), ckpt)
  assert ckpt["x0_dead_slots"] == {"mode": "unoccupied", "opacity": 0.01}
  M.on_load_checkpoint(module({"mode": "unoccupied", "opacity": 0.01}), dict(ckpt))
  with pytest.raises(SystemExit, match="dead_slots.mode=unoccupied"):
    M.on_load_checkpoint(module(None), dict(ckpt))
  old = {k: v for k, v in ckpt.items() if k != "x0_dead_slots"}                 # a checkpoint from before: off
  M.on_load_checkpoint(module(None), dict(old))
  with pytest.raises(SystemExit, match="dead_slots"):
    M.on_load_checkpoint(module({"mode": "unoccupied"}), dict(old))


# ---------------------------------------------------------------- eval oracle


def test_oracle_zeroes_exactly_the_dead_slots():
  K, L, H = 3, 4, 5
  g = {"opacity": torch.rand(K, L, 1, H, H) + 0.1, "scale": torch.rand(K, L, 3, H, H)}
  hit = torch.rand(1, L, H, H, generator=torch.Generator().manual_seed(1)) < 0.7
  dead = dead_of(hit, p=0.5)
  out = eval_diffusion.dead_slots_oracle(g, dead)
  d = dead[:, :, None].expand_as(g["opacity"])
  assert (out["opacity"][d] == 0).all() and torch.equal(out["opacity"][~d], g["opacity"][~d])
  assert out["scale"] is g["scale"]
  assert torch.equal(eval_diffusion.dead_slots_oracle(g, torch.zeros_like(dead))["opacity"], g["opacity"])


def test_fixed_targets_dataset_keeps_the_dead_threshold(monkeypatch):
  class Fake(gd.GridTargetDataset):
    def __init__(self):
      self.inner = None
  ds = types.SimpleNamespace(grid_index={}, encoding=gd.normalize_encoding(None), dead_opacity=0.01)
  seen = {}
  monkeypatch.setattr(gd, "GridTargetDataset",
                      lambda out, gi, enc, seeded, dead_opacity, fill=None: seen.setdefault("d", dead_opacity) and types.SimpleNamespace())
  inner = types.SimpleNamespace(volumes=types.SimpleNamespace(df=__import__("polars").DataFrame(
    {"mesh_id": [0], "row": [0]})), source_h5="x", features_h5="y", num_layers=2, depth_size=None, image_size=8,
    read_features=False)
  ds.inner = inner
  monkeypatch.setattr(eval_diffusion.gs_dataset, "render_catalog",
                      lambda p: types.SimpleNamespace(filter=lambda e: None))
  monkeypatch.setattr(eval_diffusion.gs_dataset, "WTFeatureDataset", lambda *a, **k: object())
  eval_diffusion.fixed_targets_dataset(ds, [(0, [1, 2])])
  assert seen["d"] == 0.01
