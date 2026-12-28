"""diffusion.point_drop (gs_pointdrop): re-peel = the depth peel of the reduced point cloud, truncate removes exactly layers k..L-1
of a seeded pixel, targets / anchors / free masks move with their points (render of the re-peeled grid = render of the original
without the dropped Gaussians), the realized rate = the target, select dead, the module hook (drop before the fill, training items
only), off = nothing changes, refusals."""
import os
import types

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import eval_diffusion
import gs_diffusion as gd
import gs_fill
import gs_pointdrop as pdm
import train_gs

CUDA = torch.cuda.is_available()
C = gd.CHANNELS


def cloud(b=2, L=4, h=7, w=9, seed=0, max_n=None):
  """Per pixel a list of n <= L surfaces (depth-sorted points with their own x0 rows and free flags); its depth peel as a batch."""
  rng = np.random.default_rng(seed)
  pts = {}
  for bi in range(b):
    for y in range(h):
      for x in range(w):
        n = int(rng.integers(0, (max_n or L) + 1))
        z = np.sort(rng.uniform(1, 5, n))
        pts[bi, y, x] = [dict(xyz=np.array([rng.normal(), rng.normal(), zz], np.float32), x0=rng.normal(size=C).astype(np.float32),
                              free=bool(rng.random() < 0.3), dead=bool(rng.random() < 0.3)) for zz in z]
  return pts, (b, L, h, w)


def peel(pts, shape):
  """The depth peel (first L surfaces per pixel) of a point cloud -> a training batch (hit, xyz_cam NaN at no-hit, x0_raw 0 there,
  fill_free, drop_dead)."""
  b, L, h, w = shape
  hit = torch.zeros(shape, dtype=torch.bool)
  xyz = torch.full((*shape, 3), float("nan"))
  x0 = torch.zeros(b, C, L, h, w)
  free = torch.zeros(shape, dtype=torch.bool)
  dead = torch.zeros(shape, dtype=torch.bool)
  for (bi, y, x), ps in pts.items():
    for k, p in enumerate(ps[:L]):
      hit[bi, k, y, x] = True
      xyz[bi, k, y, x] = torch.from_numpy(p["xyz"])
      x0[bi, :, k, y, x] = torch.from_numpy(p["x0"])
      free[bi, k, y, x] = p["free"]
      dead[bi, k, y, x] = p["dead"]
  return {"source": {"hit": hit, "xyz_cam": xyz}, "x0_raw": x0, "fill_free": free, "drop_dead": dead}


def same(a, b):
  return torch.equal(torch.nan_to_num(a, nan=-123.0), torch.nan_to_num(b, nan=-123.0))


@pytest.mark.parametrize("seed", range(3))
def test_repeel_equals_peel_of_reduced_cloud(seed):
  pts, shape = cloud(seed=seed)
  batch = peel(pts, shape)
  rng = np.random.default_rng(100 + seed)
  removed = batch["source"]["hit"] & torch.from_numpy(rng.random(shape) < 0.3)
  reduced = {key: [p for k, p in enumerate(ps) if not (k < shape[1] and bool(removed[key[0], k, key[1], key[2]]))]
             for key, ps in pts.items()}
  want = peel(reduced, shape)
  got = pdm.apply_drop(batch, removed, "repeel")
  assert torch.equal(got["source"]["hit"], want["source"]["hit"])
  assert same(got["source"]["xyz_cam"], want["source"]["xyz_cam"])
  assert torch.equal(got["x0_raw"], want["x0_raw"])
  assert torch.equal(got["fill_free"], want["fill_free"])


def test_repeel_on_gpu_equals_cpu():
  if not CUDA:
    pytest.skip("CUDA")
  pts, shape = cloud(seed=5)
  removed = peel(pts, shape)["source"]["hit"] & (torch.rand(shape, generator=torch.Generator().manual_seed(0)) < 0.3)
  a = pdm.apply_drop(peel(pts, shape), removed, "repeel")
  bg = peel(pts, shape)
  bg = {"source": {k: v.cuda() for k, v in bg["source"].items()}, **{k: v.cuda() for k, v in bg.items() if k != "source"}}
  g = pdm.apply_drop(bg, removed.cuda(), "repeel")
  assert torch.equal(g["source"]["hit"].cpu(), a["source"]["hit"]) and torch.equal(g["x0_raw"].cpu(), a["x0_raw"])
  assert same(g["source"]["xyz_cam"].cpu(), a["source"]["xyz_cam"])


def test_truncate_removes_exactly_k_to_last():
  pts, shape = cloud(seed=1)
  batch = peel(pts, shape)
  hit0 = batch["source"]["hit"].clone()
  gen = torch.Generator().manual_seed(3)
  pd = pdm.normalize_point_drop({"mode": "on", "select": "all", "rule": "truncate", "rate": 0.2})
  removed, seeds = pdm.removed_mask(hit0, pd, gen)
  b, L, h, w = shape
  for bi in range(b):
    for y in range(h):
      for x in range(w):
        s = torch.nonzero(seeds[bi, :, y, x])[:, 0]
        col = hit0[bi, :, y, x]
        want = col & (torch.arange(L) >= int(s.min())) if len(s) else torch.zeros(L, dtype=torch.bool)
        assert torch.equal(removed[bi, :, y, x], want)
  x0, xyz = batch["x0_raw"].clone(), batch["source"]["xyz_cam"].clone()
  out = pdm.apply_drop(batch, removed, "truncate")
  keep = hit0 & ~removed
  assert torch.equal(out["source"]["hit"], keep)
  assert torch.equal(out["x0_raw"] * keep[:, None], x0 * keep[:, None])
  assert (out["x0_raw"].permute(0, 2, 3, 4, 1)[removed] == 0).all() and out["source"]["xyz_cam"][removed].isnan().all()
  assert same(out["source"]["xyz_cam"][keep], xyz[keep]) and not out["fill_free"][removed].any()


@pytest.mark.parametrize("rule", ["truncate", "repeel"])
def test_realized_rate_and_reproducible(rule):
  pts, shape = cloud(b=3, L=6, h=40, w=40, seed=2)
  hit = peel(pts, shape)["source"]["hit"]
  pd = pdm.normalize_point_drop({"mode": "on", "select": "all", "rule": rule, "rate": 0.1})
  r1, s1 = pdm.removed_mask(hit, pd, torch.Generator().manual_seed(9))
  r2, _ = pdm.removed_mask(hit, pd, torch.Generator().manual_seed(9))
  assert torch.equal(r1, r2)
  for bi in range(shape[0]):
    frac = float(r1[bi].sum() / hit[bi].sum())
    if rule == "repeel":
      assert int(r1[bi].sum()) == round(0.1 * int(hit[bi].sum()))       # exact
    else:
      assert 0.1 <= frac < 0.11, frac                                  # + the last cascade's ties
  assert (r1 <= hit).all() and (s1 <= r1).all()
  r3, _ = pdm.removed_mask(hit, pd, torch.Generator().manual_seed(10))
  assert not torch.equal(r1, r3)


def test_select_dead():
  pts, shape = cloud(b=2, L=5, h=30, w=30, seed=3)
  batch = peel(pts, shape)
  hit, dead = batch["source"]["hit"], batch["drop_dead"]
  for rule in ("truncate", "repeel"):
    pd = pdm.normalize_point_drop({"mode": "on", "select": "dead", "rule": rule, "rate": 0.5})
    removed, seeds = pdm.removed_mask(hit, pd, torch.Generator().manual_seed(1), dead)
    assert (seeds <= dead & hit).all() and 0.4 < float(seeds.sum() / (dead & hit).sum()) < 0.6
    if rule == "repeel":
      assert torch.equal(removed, seeds)
    else:
      assert (removed & ~dead).any() and torch.equal(removed, (torch.cumsum(seeds.int(), 1) > 0) & hit)
  out = pdm.point_drop_batch(peel(pts, shape), pdm.normalize_point_drop({"mode": "on", "select": "dead", "rule": "truncate",
                                                                          "rate": 0.5}), torch.Generator().manual_seed(1))
  st = out["point_drop_stats"]
  assert "drop_dead" not in out and {"removed_frac", "seed_frac", "visible_removed_frac", "removed_frac_L0", "dead_frac"} <= set(st)
  assert float(st["visible_removed_frac"]) > 0


def test_config_and_refusals():
  root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
  conf = OmegaConf.load(os.path.join(root, "conf", "train_gs.yaml"))
  assert train_gs.point_drop_cfg(conf) == pdm.normalize_point_drop(None) and pdm.normalize_point_drop(None)["mode"] == "off"
  for bad in ({"select": "some"}, {"rule": "cut"}, {"rate": 0.0}, {"rate": 1.5}, {"foo": 1}):
    with pytest.raises(ValueError):
      pdm.normalize_point_drop({"mode": "on", **bad})
  inner = types.SimpleNamespace(volumes=types.SimpleNamespace(df={"view_idx": []}))
  with pytest.raises(ValueError, match="dead_slots"):
    gd.GridTargetDataset(inner, {}, point_drop={"mode": "on"}, dead_opacity=0.01)
  with pytest.raises(ValueError, match="slot_shuffle"):
    gd.GridTargetDataset(inner, {}, point_drop={"mode": "on"}, augment={"slot_shuffle": True})


def test_module_hook_drop_then_fill():
  """on_after_batch_transfer: a training batch ("point_drop") loses its points, THEN is filled (the removed slots filled as no-hit
  ones, from the reduced hit mask); a batch without the key (validation) is untouched by the drop."""
  pts, shape = cloud(b=2, L=4, h=28, w=28, seed=4)
  cfg = OmegaConf.create({"seed": 42, "speedups": {}, "diffusion": {"fill": {"mode": "on", "nohit": True, "free": "none"},
                                                                     "point_drop": {"mode": "on", "rule": "repeel", "rate": 0.1}}})
  fake = types.SimpleNamespace(cfg=cfg, device=torch.device("cpu"), global_step=7)
  batch = peel(pts, shape)
  batch.pop("drop_dead")
  batch.pop("fill_free")
  batch.update(point_drop=torch.ones(2, dtype=torch.bool), fill_pending=torch.ones(2, dtype=torch.bool))
  x0h = batch["x0_raw"].half()
  batch["x0_raw"] = x0h.clone()
  out = train_gs.GSLightningModule.on_after_batch_transfer(fake, batch, 0)
  ref = pdm.point_drop_batch(peel(pts, shape) | {"x0_raw": x0h.clone()}, train_gs.point_drop_cfg(cfg),
                             pdm.generator_for(torch.device("cpu"), 42, 7))
  hit = ref["source"]["hit"]
  assert torch.equal(out["source"]["hit"], hit) and hit.sum() < peel(pts, shape)["source"]["hit"].sum()
  for i in range(2):
    want = gs_fill.fill_x0(ref["x0_raw"][i].float(), hit[i])
    assert torch.equal(out["x0_raw"][i], want)
  assert "point_drop_stats" in out and "point_drop" not in out
  val = peel(pts, shape)
  val.pop("drop_dead"); val.pop("fill_free")
  h0 = val["source"]["hit"].clone()
  assert torch.equal(train_gs.GSLightningModule.on_after_batch_transfer(fake, val, 0)["source"]["hit"], h0)


@pytest.mark.skipif(not CUDA, reason="gsplat needs CUDA")
def test_repeel_render_equals_original_without_dropped():
  """Targets move with their points: the re-peeled grid renders as the original with the dropped Gaussians removed."""
  pts, shape = cloud(b=1, L=4, h=24, w=24, seed=6)
  rng = np.random.default_rng(0)
  for ps in pts.values():
    for p in ps:
      p["xyz"][:2] *= 0.3
      p["x0"] = np.concatenate([[rng.normal(1, 1)], np.log(rng.uniform(0.03, 0.08, 3)), p["x0"][4:8] / np.linalg.norm(p["x0"][4:8]),
                                rng.normal(size=3), rng.normal(0, 0.02, 3)]).astype(np.float32)
  batch = peel(pts, shape)
  removed = batch["source"]["hit"] & torch.from_numpy(rng.random(shape) < 0.25)
  orig = {k: (v.clone() if torch.is_tensor(v) else {kk: vv.clone() for kk, vv in v.items()}) for k, v in batch.items()}
  out = pdm.apply_drop(batch, removed, "repeel")
  dev = torch.device("cuda")
  K = torch.tensor([[40.0, 0, 32], [0, 40.0, 32], [0, 0, 1]])
  model = types.SimpleNamespace(max_sh_degree=0)

  def render(b, drop=None):
    rb = {"source": {"xyz_cam": torch.nan_to_num(b["source"]["xyz_cam"]), "hit": b["source"]["hit"]},
          "views": {"rgb": torch.zeros(1, 1, 3, 64, 64), "viewmat": torch.eye(4)[None, None], "K_image": K[None, None]}}
    g = gd.decode_x0(b["x0_raw"].permute(0, 2, 1, 3, 4).to(dev), torch.zeros(C, device=dev), torch.ones(C, device=dev))
    if drop is not None:
      g["opacity"] = g["opacity"] * (~drop)[:, :, None].to(dev)
    return eval_diffusion.render(model, rb, g, [0], dev)

  a = render(out)
  b = render(orig, removed)
  assert a[1].sum() > 1
  torch.testing.assert_close(a[0], b[0], rtol=0, atol=1e-5)
  torch.testing.assert_close(a[1], b[1], rtol=0, atol=1e-5)
