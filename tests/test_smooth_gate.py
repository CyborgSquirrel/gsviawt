"""The smoothness penalty's pair gate (fit_anchored.yaml smooth.gate / gate_k; smooth_finetune.Geo gate; bla/smooth_gate):
peel (default, the fixed depth-peel gate, bit-identical to the pre-gate code), dist3d (the Gaussians' current centres within
gate_k x min footprint, re-decided every call, detached), none (every 4-neighbour both-hit pair of one layer)."""
import h5py
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

import anchored_3dgs as an
import smooth_finetune as sf

CPU = torch.device("cpu")
H, W, L = 8, 10, 2
FX = 600.0


def cfg_default():
  cfg = OmegaConf.load(f"{an.__file__.rsplit('/', 1)[0]}/conf/fit_anchored.yaml")
  for k in ("defaults", "hydra"):
    cfg.pop(k, None)
  return cfg


def smooth_cfg(**kw):
  cfg = cfg_default()
  OmegaConf.update(cfg, "smooth.lam", 1.0)
  for k, v in kw.items():
    OmegaConf.update(cfg, f"smooth.{k}", v)
  return cfg


def views_of(tmp_path, n_rows=2, seed=0):
  """layer 0: two fronto-parallel planes with a depth step at x = 5 (2.0 | 3.0); layer 1 sparse at 3.5"""
  rng = np.random.default_rng(seed)
  depth = np.full((n_rows, H, W, L), np.nan, np.float32)
  xx = np.mgrid[0:H, 0:W][1]
  for r in range(n_rows):
    depth[r, :, :, 0] = np.where(xx < 5, 2.0, 3.0) + 0.001 * xx + r * 0.01
    depth[r, :, :, 1] = np.where(rng.random((H, W)) < 0.6, 3.5 + 0.001 * xx, np.nan)
  K = np.array([[FX, 0, W / 2], [0, FX, H / 2], [0, 0, 1]], np.float32)
  pose = np.stack([np.eye(4, dtype=np.float32) for _ in range(n_rows)])
  pose[:, :3, 3] = rng.normal(size=(n_rows, 3))
  p = str(tmp_path / "r.h5")
  with h5py.File(p, "w") as f:
    f["depth_peel"] = depth
    f["depth_intrinsics"] = np.stack([K] * n_rows)
    f["image_intrinsics"] = np.stack([K] * n_rows)
    f["camera_pose"] = pose
    f["images"] = rng.integers(0, 255, (n_rows, H, W, 4), dtype=np.uint8)
  with h5py.File(p, "r") as f:
    return [an.load_view(f, r) for r in range(n_rows)]


def rand_params(rng, view, jitter=0.05):
  n = len(view["u"])
  pts = torch.tensor(view["points"], dtype=torch.float32)
  return {"means": pts + torch.tensor(rng.normal(0, jitter, (n, 3)) * view["foot"][:, None], dtype=torch.float32),
          "scales": torch.tensor(rng.normal(-6, 1, (n, 3)), dtype=torch.float32),
          "quats": torch.tensor(rng.normal(size=(n, 4)), dtype=torch.float32),
          "opacities": torch.tensor(rng.normal(0, 3, n), dtype=torch.float32)}


# ------------------------------------------------------------- the pre-gate code (smooth-fill 57975dd), verbatim in effect
def old_pairs(geo_idx, valid_shape, xyz_cam, fx, k_surf):
  li, yi, xi = (np.asarray(a, np.int64) for a in geo_idx)
  foot = xyz_cam[:, 2] / float(fx)
  Lr, Hr, Wr = valid_shape
  slot = -np.ones((Lr, Hr, Wr), np.int64)
  slot[li, yi, xi] = np.arange(len(li))
  I, J = [], []
  for a, b in ((slot[:, :, :-1], slot[:, :, 1:]), (slot[:, :-1, :], slot[:, 1:, :])):
    m = (a >= 0) & (b >= 0)
    I.append(a[m]); J.append(b[m])
  I, J = np.concatenate(I), np.concatenate(J)
  z = xyz_cam[:, 2]
  keep = np.abs(z[I] - z[J]) <= float(k_surf) * np.minimum(foot[I], foot[J])
  return I, J, keep


def old_penalty(flat, geo, s, delta, weights, cull):
  q = sf.quantities(flat, geo)
  tot, parts = flat["opacities"].new_zeros(()), {}
  for g, w in weights.items():
    if not w:
      continue
    v = q[g] / s[g]
    I, J = geo.I, geo.J
    if g == "opacity":
      with torch.no_grad():
        ok = (flat["opacities"][I] >= cull) & (flat["opacities"][J] >= cull)
      I, J = I[ok], J[ok]
    h = F.huber_loss(v[I], v[J], delta=delta, reduction="mean") if len(I) else v.sum() * 0
    parts[g] = h.detach()
    tot = tot + float(w) * h
  return tot, parts


def cam_xyz(w):
  vm = w["viewmat"].astype(np.float64)
  return w["points"].astype(np.float64) @ vm[:3, :3].T + vm[:3, 3]


def idx_of(w):
  return (w["layer"], w["v"], w["u"]), (w["valid"].shape[2], w["valid"].shape[0], w["valid"].shape[1])


# ------------------------------------------------------------------------------------------------------------------ tests
def test_default_is_peel():
  cfg = cfg_default()
  assert cfg.smooth.gate == "peel" and float(cfg.smooth.gate_k) == 2.0
  sfc = OmegaConf.load(f"{an.__file__.rsplit('/', 1)[0]}/conf/smooth_finetune.yaml")
  assert "gate" not in sfc   # smooth_finetune.py itself keeps the peel gate (sf.view_geo's Geo default)


@pytest.mark.parametrize("drop_key", [False, True])
def test_peel_bit_identical_to_pre_gate(tmp_path, drop_key):
  """default config (and an old config without the gate keys): the same pairs and the same penalty, bit for bit"""
  views = views_of(tmp_path)
  cfg = smooth_cfg()
  if drop_key:
    cfg.smooth.pop("gate")
    cfg.smooth.pop("gate_k")
  sp = an.SmoothPenalty(views, [1.0, 1.0], cfg, CPU)
  rng = np.random.default_rng(3)
  for j, w in enumerate(views):
    idx, shape = idx_of(w)
    I, J, keep = old_pairs(idx, shape, cam_xyz(w), w["Kd"][0, 0], 2.0)
    geo = sp.geos[j]
    assert geo.gate == "peel" and 0 < keep.sum() < len(keep)          # the step edge drops pairs
    assert np.array_equal(geo.I.numpy(), I[keep]) and np.array_equal(geo.J.numpy(), J[keep])
    assert geo.n_pairs == int(keep.sum()) and geo.n_pairs_all == len(I)
    p = rand_params(rng, w)
    p["opacities"][:6] = -8.0
    got, parts = sp.value(p, j)
    flat = {"opacities": p["opacities"], "scales": p["scales"], "quats": p["quats"], "offset": p["means"] - geo.anchor}
    want, wparts = old_penalty(flat, geo, sp.s, sp.delta, sp.weights, sp.cull)
    assert torch.equal(got, want)
    assert all(torch.equal(parts[g], wparts[g]) for g in wparts)
    assert geo.n_active is None


def test_none_is_peel_without_the_depth_test(tmp_path):
  views = views_of(tmp_path)
  sp_none = an.SmoothPenalty(views, [1.0, 1.0], smooth_cfg(gate="none"), CPU)
  sp_inf = an.SmoothPenalty(views, [1.0, 1.0], smooth_cfg(k_surf=float("inf")), CPU)
  rng = np.random.default_rng(5)
  for j, w in enumerate(views):
    g0, g1 = sp_none.geos[j], sp_inf.geos[j]
    assert g0.n_pairs == g0.n_pairs_all == g1.n_pairs
    assert torch.equal(g0.I, g1.I) and torch.equal(g0.J, g1.J)
    assert g0.n_pairs > an.SmoothPenalty(views, [1.0, 1.0], smooth_cfg(), CPU).geos[j].n_pairs
    p = rand_params(rng, w)
    assert torch.equal(sp_none.value(p, j)[0], sp_inf.value(p, j)[0])


def dist_reference(p, geo, sp, k, cull):
  """the dist3d penalty by hand: numpy gate on the candidate pairs, then the pre-gate penalty on those pairs"""
  m = p["means"].double().numpy()
  I, J = geo.I.numpy(), geo.J.numpy()
  ft = geo.foot.double().numpy()
  ok = np.linalg.norm(m[I] - m[J], axis=1) <= k * np.minimum(ft[I], ft[J])
  sub = type("G", (), {"I": torch.tensor(I[ok]), "J": torch.tensor(J[ok]), "foot": geo.foot, "R": geo.R})()
  flat = {"opacities": p["opacities"], "scales": p["scales"], "quats": p["quats"], "offset": p["means"] - geo.anchor}
  return old_penalty(flat, sub, sp.s, sp.delta, sp.weights, cull), int(ok.sum())


@pytest.mark.parametrize("k", [2.0, 4.0])
def test_dist3d_gate_on_current_centres(tmp_path, k):
  views = views_of(tmp_path, 1)
  w = views[0]
  sp = an.SmoothPenalty(views, [1.0], smooth_cfg(gate="dist3d", gate_k=k), CPU, log_every=1)
  geo = sp.geos[0]
  assert geo.gate == "dist3d" and geo.n_pairs == geo.n_pairs_all
  peel = an.SmoothPenalty(views, [1.0], smooth_cfg(), CPU).geos[0]
  # means ON the depth-peel points: neighbours ~1 footprint apart laterally; the step edge (dz = 1 >> foot) drops out
  p = rand_params(np.random.default_rng(1), w, jitter=0.0)
  (want, _), n_ok = dist_reference(p, geo, sp, k, sp.cull)
  got, _ = sp.value(p, 0)
  assert int(geo.n_active) == n_ok
  assert float(got) == pytest.approx(float(want), rel=1e-6)
  assert n_ok == peel.n_pairs       # on the peel points (small slope, step edge) both gates keep the same pairs
  # move one Gaussian far off its slot: every pair it is in leaves the gate; the rest stay
  g = int(geo.I[0])
  inv = (geo.I == g) | (geo.J == g)
  p2 = {kk: v.clone() for kk, v in p.items()}
  p2["means"][g] += torch.tensor([0.0, 0.0, 0.5])
  (want2, _), n_ok2 = dist_reference(p2, geo, sp, k, sp.cull)
  got2, _ = sp.value(p2, 0)
  assert n_ok2 == n_ok - int(inv.sum()) and int(geo.n_active) == n_ok2
  assert float(got2) == pytest.approx(float(want2), rel=1e-6)
  # ... and gets no gradient from the penalty (the gate itself is detached)
  q = {kk: v.clone().requires_grad_(True) for kk, v in p2.items()}
  t = sp.term(q, 0, "combined", 1)
  t.backward()
  for kk in ("means", "scales", "quats", "opacities"):
    assert float(q[kk].grad[g].abs().sum()) == 0.0
  assert float(q["scales"].grad.abs().sum()) > 0
  assert sp.pair_log[-1] == ("combined", 1, 0, n_ok2, geo.n_pairs)
  # bring it back: the pairs return (re-decided every call)
  sp.value(p, 0)
  assert int(geo.n_active) == n_ok


def test_dist3d_cull_only_drops_opacity_pairs(tmp_path):
  views = views_of(tmp_path, 1)
  w = views[0]
  sp = an.SmoothPenalty(views, [1.0], smooth_cfg(gate="dist3d"), CPU)
  geo = sp.geos[0]
  p = rand_params(np.random.default_rng(2), w, jitter=0.05)
  p["opacities"] = p["opacities"].abs() + 1.0        # all alive
  g = int(geo.I[0])
  p["opacities"][g] = -9.0                           # culled but in place
  q = {kk: v.clone().requires_grad_(True) for kk, v in p.items()}
  sp.term(q, 0, "combined", 1).backward()
  assert float(q["opacities"].grad[g]) == 0.0
  assert float(q["scales"].grad[g].abs().sum()) > 0 and float(q["means"].grad[g].abs().sum()) > 0
  (want, wparts), _ = dist_reference(p, geo, sp, 2.0, sp.cull)
  got, parts = sp.value(p, 0)
  for kk in wparts:
    assert float(parts[kk]) == pytest.approx(float(wparts[kk]), rel=1e-6)


def test_unknown_gate_refused(tmp_path):
  views = views_of(tmp_path, 1)
  with pytest.raises(ValueError):
    an.SmoothPenalty(views, [1.0], smooth_cfg(gate="depth"), CPU)


def test_fast_penalties_refuse_dist3d(tmp_path):
  import smooth_fast
  views = views_of(tmp_path, 1)
  geo = an.SmoothPenalty(views, [1.0], smooth_cfg(gate="dist3d"), CPU).geos[0]
  s = {g: torch.ones(1) for g in sf.GROUPS}
  with pytest.raises(ValueError):
    smooth_fast.FastPenalty(geo, s, 1.0, {"opacity": 1.0}, -5.54)
