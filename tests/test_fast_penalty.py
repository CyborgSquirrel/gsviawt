"""smooth_fast.CombinedTables / FinetuneTables (fit_batched batch.fast_penalty): the fit-time smoothness penalty
(anchored_3dgs.SmoothPenalty) of B meshes / grids as one batched, sync-free call == SmoothPenalty.term per mesh / view on its
unpadded rows (value, parts, every gradient; padding rows get exactly zero, finite gradient). CPU, eager (compile off)."""
import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import anchored_3dgs as an
import fit_batched as fb
import smooth_fast

CPU = torch.device("cpu")
H, W, L = 9, 11, 2


@pytest.fixture(autouse=True)
def eager():
  smooth_fast.set_compile(False)
  yield
  smooth_fast.set_compile(True)


def _cfg(**smooth):
  cfg = OmegaConf.load(f"{an.__file__.rsplit('/', 1)[0]}/conf/fit_anchored.yaml")
  for k in ("defaults", "hydra"):
    cfg.pop(k, None)
  for k, v in smooth.items():
    OmegaConf.update(cfg, f"smooth.{k}", v)
  return cfg


def _views(path, n_rows, seed):
  """load_view dicts of a tiny render file: a slanted-plane depth peel (layer 0 dense, layer 1 sparse, holes), random poses"""
  rng = np.random.default_rng(seed)
  depth = np.full((n_rows, H, W, L), np.nan, np.float32)
  yy, xx = np.mgrid[0:H, 0:W]
  for r in range(n_rows):
    d0 = 2.0 + 0.002 * xx + 0.001 * yy + r * 0.01
    d0[rng.random((H, W)) < 0.15] = np.nan                              # holes: views of different sizes
    d0[:, W // 2:] += 0.3 * (rng.random() < 0.5)                         # a depth step (pairs gated out across it)
    depth[r, :, :, 0] = d0
    depth[r, :, :, 1] = np.where(rng.random((H, W)) < 0.5, 2.5 + 0.002 * xx, np.nan)
  K = np.array([[600.0, 0, W / 2], [0, 600.0, H / 2], [0, 0, 1]], np.float32)
  pose = np.stack([np.eye(4, dtype=np.float32) for _ in range(n_rows)])
  for r in range(n_rows):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    pose[r, :3, :3] = q * np.sign(np.linalg.det(q))
  pose[:, :3, 3] = rng.normal(size=(n_rows, 3))
  with h5py.File(path, "w") as f:
    f["depth_peel"] = depth
    f["depth_intrinsics"] = np.stack([K] * n_rows)
    f["image_intrinsics"] = np.stack([K] * n_rows)
    f["camera_pose"] = pose
    f["images"] = rng.integers(0, 255, (n_rows, H, W, 4), dtype=np.uint8)
  with h5py.File(path, "r") as f:
    return [an.load_view(f, r) for r in range(n_rows)]


def _raw(rng, view):
  """random RAW render params of a view's slots (means near the depth-peel points; ~1/4 of the opacities culled)"""
  n = len(view["u"])
  pts = torch.tensor(view["points"], dtype=torch.float32)
  return {"means": pts + torch.tensor(rng.normal(0, 0.05, (n, 3)) * view["foot"][:, None], dtype=torch.float32),
          "scales": torch.tensor(rng.normal(-6, 1, (n, 3)), dtype=torch.float32),
          "quats": torch.tensor(rng.normal(size=(n, 4)), dtype=torch.float32),
          "opacities": torch.tensor(rng.normal(-3, 3, n), dtype=torch.float32)}


KEYS = ("opacities", "quats", "scales", "means")
PAD = {"opacities": fb.PAD_OPACITY, "scales": fb.PAD_SCALE, "quats": 0.0, "means": 0.0}


def _pad(raws, Nmax):
  """B raw dicts -> (B, Nmax, ...) leaves padded like fit_batched (opacity -30, log-scale -20, quat (1,0,0,0), mean 0)"""
  out = {}
  for k in KEYS:
    tail = raws[0][k].shape[1:]
    t = torch.full((len(raws), Nmax) + tuple(tail), PAD[k], dtype=torch.float32)
    for b, r in enumerate(raws):
      t[b, :len(r[k])] = r[k]
    if k == "quats":
      for b, r in enumerate(raws):
        t[b, len(r[k]):, 0] = 1.0
    out[k] = t.requires_grad_(True)
  return out


def _ref(sp, raw, j, stage):
  """SmoothPenalty.term on one view's unpadded rows -> (term, grads, the log entry)"""
  r = {k: v.clone().requires_grad_(True) for k, v in raw.items()}
  t = sp.term(r, j, stage, 100)
  t.backward()
  return t.detach(), {k: r[k].grad if r[k].grad is not None else torch.zeros_like(r[k]) for k in KEYS}, sp.log[-1]


def _check(t, parts, P, raws, refs, sps, views):
  t.sum().backward()
  for b, ref in enumerate(refs):
    if ref is None:
      assert float(t[b].detach()) == 0.0
      for k in KEYS:
        assert torch.count_nonzero(P[k].grad[b]) == 0
      continue
    rt, rg, rlog = ref
    assert torch.allclose(t[b], rt, rtol=2e-6, atol=1e-9), (b, float(t[b]), float(rt))
    pd = {g: float(parts[b, i]) for i, g in enumerate(smooth_fast.GROUPS)}
    for g, x in rlog[5].items():
      assert abs(pd[g] - x) <= 2e-6 * abs(x) + 1e-9, (b, g, pd[g], x)
    n = len(raws[b]["means"])
    for k in KEYS:
      g = P[k].grad[b]
      assert torch.isfinite(g).all()
      assert torch.count_nonzero(g[n:]) == 0, (b, k)                    # padding rows: exactly zero gradient
      sc = rg[k].abs().max().item()
      assert torch.allclose(g[:n], rg[k], atol=2e-6 * sc + 1e-10), (b, k, (g[:n] - rg[k]).abs().max().item(), sc)


@pytest.mark.parametrize("weights", [None, {"opacity": 1.0, "shape_a": 0.0, "offset": 2.0}])
def test_combined_tables_equal_per_mesh_term(tmp_path, weights):
  rng = np.random.default_rng(0)
  kw = {"lam": 0.3} if weights is None else {"lam": 0.3, "weights": weights}
  meshes = [_views(str(tmp_path / f"m{m}.h5"), nv, m) for m, nv in enumerate((4, 3, 5))]
  sps = [an.SmoothPenalty(v, [0.2 + 0.1 * i for i in range(len(v))], _cfg(**kw), CPU, log_every=1) for v in meshes]
  sps[1] = None                                                          # a mesh without the penalty
  sv = [2, 1, 4]
  raws = [_raw(rng, meshes[b][sv[b]]) for b in range(3)]
  Smax = max(len(r["means"]) for r in raws) + 7
  refs = [None if sp is None else _ref(sp, raws[b], sv[b], "combined") for b, sp in enumerate(sps)]
  for sp in sps:
    if sp is not None:
      sp.log.clear()
  tab = smooth_fast.CombinedTables(sps, Smax, CPU)
  # the geos now view into the tables (int32 pairs): the reference term on them is unchanged
  for b in (0, 2):
    again = _ref(sps[b], raws[b], sv[b], "combined")
    assert torch.equal(again[0], refs[b][0]) and all(torch.equal(again[1][k], refs[b][1][k]) for k in KEYS)
    assert sps[b].geos[sv[b]].I.data_ptr() >= tab.pI.data_ptr()
  P = _pad(raws, Smax)
  t, parts = tab(P["opacities"], P["quats"], P["scales"], P["means"], torch.tensor(sv))
  _check(t, parts, P, raws, refs, sps, meshes)
  # the log entry the driver writes for the batched call == SmoothPenalty.term's
  fb._fast_log(sps, [0, 2], "combined", 100, sv, t, parts, 1.0)
  for b in (0, 2):
    got, want = sps[b].log[-1], refs[b][2]
    assert got[:4] == want[:4] and abs(got[4] - want[4]) <= 2e-6 * abs(want[4]) and sorted(got[5]) == sorted(want[5])


def test_finetune_tables_equal_per_view_term(tmp_path):
  rng = np.random.default_rng(1)
  views = _views(str(tmp_path / "m.h5"), 5, 3)
  sp = an.SmoothPenalty(views, [0.1, 0.5, 0.0, 0.25, 0.4], _cfg(lam=0.3), CPU, log_every=1)
  js = [3, 0, 1]
  raws = [_raw(rng, views[j]) for j in js]
  Nmax = max(len(r["means"]) for r in raws) + 3
  refs = [_ref(sp, raws[b], j, "finetune") for b, j in enumerate(js)]
  tab = smooth_fast.FinetuneTables(sp, js, Nmax, CPU)
  P = _pad(raws, Nmax)
  t, parts = tab(P["opacities"], P["quats"], P["scales"], P["means"])
  _check(t, parts, P, raws, refs, [sp] * 3, views)


def test_lam_zero_view_gives_zero(tmp_path):
  rng = np.random.default_rng(2)
  views = _views(str(tmp_path / "m.h5"), 3, 4)
  sp = an.SmoothPenalty(views, [0.0, 0.2, 0.3], _cfg(lam=0.3), CPU)
  raws = [_raw(rng, views[0])]
  P = _pad(raws, len(raws[0]["means"]))
  t, _ = smooth_fast.FinetuneTables(sp, [0], P["means"].shape[1], CPU)(P["opacities"], P["quats"], P["scales"], P["means"])
  assert float(t[0].detach()) == 0.0


def test_split_fast():
  class Other:
    pass
  sp = an.SmoothPenalty.__new__(an.SmoothPenalty)
  sp.geos = []
  o = Other()
  sps, rest = fb._split_fast([[sp], [sp, o], None, [o]])
  assert sps == [sp, sp, None, None]
  assert rest == [None, [o], None, [o]]
