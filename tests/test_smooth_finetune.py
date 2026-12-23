"""smooth_finetune.py (CPU): the elementwise log-covariance equals the matmul one, culled opacity pairs are excluded (and get no
gradient from the penalty), lam calibration, the same-surface pair rule, and the grid round trip (stored rows -> flat params ->
rows -> sparse file -> packed file)."""
import os

import h5py
import numpy as np
import pytest
import torch

import anchored_3dgs as an
import grid_io
import smooth_finetune as sf

CPU = torch.device("cpu")


def rand_rot(rng):
  q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
  return q * np.sign(np.linalg.det(q))


def small_geo(rng, L=2, H=6, W=7, k_surf=2.0, jump=None):
  valid = rng.random((L, H, W)) < 0.8
  idx = np.nonzero(valid)
  n = len(idx[0])
  z = 2.0 + 0.001 * rng.normal(size=n)
  if jump is not None:
    z[jump] += 1.0   # far behind its neighbours: no kept pair
  xyz = np.stack([rng.normal(size=n), rng.normal(size=n), z], 1)
  geo = sf.Geo(idx, valid.shape, xyz, 500.0, rand_rot(rng), rng.normal(size=3), k_surf, CPU)
  return geo, idx, xyz


def flat_params(rng, n, geo):
  return {"means_original": geo.anchor.clone(), "offset": torch.tensor(rng.normal(0, 0.01, (n, 3)), dtype=torch.float32),
          "scales": torch.tensor(rng.normal(-6, 1, (n, 3)), dtype=torch.float32),
          "quats": torch.tensor(rng.normal(size=(n, 4)), dtype=torch.float32),
          "opacities": torch.tensor(rng.normal(0, 3, n), dtype=torch.float32),
          "sh0": torch.tensor(rng.normal(size=(n, 1, 3)), dtype=torch.float32)}


S = {g: torch.tensor(v) for g, v in {"opacity": [3.4], "shape_a": [1.7, 1.6, 1.7, 1.1, 1.3, 1.4], "offset": [4.7, 4.8, 4.3]}.items()}


def test_logcov_elementwise_equals_matmul():
  rng = np.random.default_rng(0)
  n = 500
  q = torch.tensor(rng.normal(size=(n, 4)), dtype=torch.float64)
  ls = torch.tensor(rng.normal(size=(n, 3)), dtype=torch.float64)
  R = torch.tensor(rand_rot(rng), dtype=torch.float64)
  a = sf.log_cov(q, ls, R, elementwise=True)
  b = sf.log_cov(q, ls, R, elementwise=False)
  assert torch.allclose(a, b, atol=1e-12)
  # and it is the matrix log of the covariance: exp of the 3x3 log-cov == R Rq diag(s^2) Rq^T R^T
  r2 = np.sqrt(2)
  Lm = torch.stack([torch.stack([a[:, 0], a[:, 3] / r2, a[:, 4] / r2], -1), torch.stack([a[:, 3] / r2, a[:, 1], a[:, 5] / r2], -1),
                    torch.stack([a[:, 4] / r2, a[:, 5] / r2, a[:, 2]], -1)], 1)
  Rc = R[None] @ sf.quat_matrix(q)
  cov = Rc @ torch.diag_embed(torch.exp(2 * ls)) @ Rc.transpose(1, 2)
  assert torch.allclose(torch.linalg.matrix_exp(Lm), cov, rtol=1e-9, atol=1e-12)
  # gauge-free: q and -q give the same log-cov
  assert torch.allclose(sf.log_cov(-q, ls, R), a, atol=1e-12)


def test_penalty_drops_culled_pairs():
  rng = np.random.default_rng(1)
  geo, idx, _ = small_geo(rng)
  n = len(idx[0])
  flat = flat_params(rng, n, geo)
  culled = int(geo.I[0])
  flat["opacities"][culled] = -9.0
  _, parts = sf.penalty(flat, geo, S, 1.0, {"opacity": 1.0}, -5.54)
  I, J = geo.I.numpy(), geo.J.numpy()
  o = flat["opacities"].numpy()
  ok = (o[I] >= -5.54) & (o[J] >= -5.54)
  assert (~ok).sum() >= 1
  x = np.clip(o, -7, 7) / 3.4
  d = np.abs(x[I[ok]] - x[J[ok]])
  want = np.where(d < 1, 0.5 * d ** 2, d - 0.5).mean()
  assert float(parts["opacity"]) == pytest.approx(want, rel=1e-5)
  # no penalty gradient reaches the culled slot's opacity
  op = flat["opacities"].clone().requires_grad_(True)
  tot, _ = sf.penalty({**flat, "opacities": op}, geo, S, 1.0, {"opacity": 1.0}, -5.54)
  tot.backward()
  assert float(op.grad[culled]) == 0.0
  assert float(op.grad.abs().sum()) > 0


def test_pairs_same_surface_only():
  rng = np.random.default_rng(2)
  geo, idx, _ = small_geo(rng, jump=3)
  I, J = geo.I.numpy(), geo.J.numpy()
  assert 3 not in set(I) | set(J)
  assert geo.n_pairs < geo.n_pairs_all
  # every kept pair: same layer, 4-neighbours
  li, yi, xi = idx
  assert (li[I] == li[J]).all()
  assert ((np.abs(yi[I] - yi[J]) + np.abs(xi[I] - xi[J])) == 1).all()


def test_lam_calibration():
  rng = np.random.default_rng(3)
  geo, idx, _ = small_geo(rng)
  flat = flat_params(rng, len(idx[0]), geo)
  w = {"opacity": 1.0, "shape_a": 1.0, "offset": 1.0}
  P0, parts = sf.penalty(flat, geo, S, 1.0, w, -5.54)
  assert float(P0) == pytest.approx(sum(float(v) for v in parts.values()), rel=1e-6)
  L0 = 0.037
  lam = sf.calibrate_lam(0.5, L0, float(P0), 1e-8)
  assert lam * float(P0) == pytest.approx(0.5 * L0, rel=1e-9)   # the penalty is 50 % of the start loss
  assert sf.calibrate_lam(0.5, L0, 0.0, 1e-8) == 0.0
  # delta = 1 Huber of /s_g differences: the penalty depends on the scale of s_g as expected (2x s -> smaller)
  P2, _ = sf.penalty(flat, geo, {g: 2 * v for g, v in S.items()}, 1.0, w, -5.54)
  assert float(P2) < float(P0)


def write_packed(tmp_path):
  """a two-grid packed file made by the fitter's own writer + pack_dir"""
  from test_anchored_sparse import synthetic
  root = tmp_path / "fit"
  for i, name in enumerate(("mesh3_view2", "mesh3_view4")):
    params, view, meta, config = synthetic(i)
    config = {**config, "data": {**config["data"], "primary_view": 7 + i}}
    an.write_view(str(root), name, params, view, meta, config, 1.5, 0.0123)
  packed = str(tmp_path / "grids.h5")
  grid_io.pack_dir(str(root / "grids_sparse"), packed)
  return packed


def test_grid_round_trip_and_repack(tmp_path):
  packed = write_packed(tmp_path)
  index, _, _ = grid_io.read_packed_index(packed)
  out = tmp_path / "smooth" / "grids_sparse"
  out.mkdir(parents=True)
  with h5py.File(packed, "r") as f:
    names = dict(zip(f["rows"][()].tolist(), f["names"].asstr()[()].tolist()))
  for r, ref in index.items():
    g = grid_io.read_grid(ref)
    rng = np.random.default_rng(r)
    anchor = torch.tensor(g.rows["gaussian_means"] + rng.normal(0, 0.01, g.rows["gaussian_means"].shape), dtype=torch.float32)
    rows = sf.to_rows(sf.from_grid(g.rows, anchor, CPU))   # 0 fine-tune steps
    np.testing.assert_allclose(rows["gaussian_means"], g.rows["gaussian_means"], atol=1e-6)
    np.testing.assert_allclose(rows["gaussian_scales"], g.rows["gaussian_scales"], rtol=1e-5)
    np.testing.assert_allclose(rows["gaussian_quats"], g.rows["gaussian_quats"], atol=1e-6)
    np.testing.assert_allclose(rows["gaussian_opacities"], np.clip(g.rows["gaussian_opacities"], 1e-6, 1 - 1e-6), atol=1e-6)
    np.testing.assert_allclose(rows["gaussian_colors"], g.rows["gaussian_colors"], atol=1e-6)
    sf.write_grid(str(out / names[r]), grid_io.packed_file(packed)[ref.group], rows, {"smooth_finetune": "{}"})
  assert not [p for p in os.listdir(out) if p.endswith(".tmp")]
  packed2 = str(tmp_path / "smooth" / "grids.h5")
  grid_io.pack_dir(str(out), packed2)
  index2, src2, shape2 = grid_io.read_packed_index(packed2)
  _, src1, shape1 = grid_io.read_packed_index(packed)
  assert sorted(index2) == sorted(index) and src2 == src1 and shape2 == shape1
  for r in index:
    a, b = grid_io.read_grid(index[r]), grid_io.read_grid(index2[r])
    assert np.array_equal(a.valid, b.valid)
    assert {k: v for k, v in a.attrs.items()} == {k: v for k, v in b.attrs.items() if k != "smooth_finetune"}
    with h5py.File(packed2, "r") as f, h5py.File(packed, "r") as f0:
      g, g0 = f[grid_io.group_name(r)], f0[grid_io.group_name(r)]
      assert g.attrs["config_json"] == g0.attrs["config_json"]
      for k in grid_io.FIELD_NAMES:
        assert g[k].dtype == g0[k].dtype and g[k].compression == g0[k].compression and g[k].shuffle == g0[k].shuffle


# ---------------------------------------------------------------------------------------------- smooth_fast (the fast step)

import smooth_fast as sfast  # noqa: E402


@pytest.fixture
def eager():
  sfast.set_compile(False)   # CPU: the eager versions of the compiled functions (the GPU compiled path: bla/smooth_speed/step)
  yield
  sfast.set_compile(True)


@pytest.mark.parametrize("weights", [{"opacity": 1.0, "shape_a": 1.0, "offset": 1.0}, {"opacity": 0.5, "shape_a": 0.0, "offset": 2.0},
                                     {"shape_a": 1.0}])
def test_fast_penalty_equals_reference(eager, weights):
  rng = np.random.default_rng(11)
  geo, idx, _ = small_geo(rng, L=3, H=20, W=25)
  n = len(idx[0])
  flat = flat_params(rng, n, geo)
  flat["opacities"][::7] = -9.0                      # culled ends: their opacity pairs are dropped
  keys = ("offset", "scales", "quats", "opacities")

  def run(fn):
    p = {**flat, **{k: flat[k].clone().requires_grad_(True) for k in keys}}
    tot, parts = fn(p)
    return tot, parts, torch.autograd.grad(tot, [p[k] for k in keys], allow_unused=True)
  a, pa, ga = run(lambda p: sf.penalty(p, geo, S, 1.0, weights, -5.54))
  b, pb, gb = run(sfast.FastPenalty(geo, S, 1.0, weights, -5.54))
  assert float(b) == pytest.approx(float(a), rel=1e-5)
  for i, g in enumerate(sf.GROUPS):
    if weights.get(g):
      assert float(pb[i]) == pytest.approx(float(pa[g]), rel=1e-5)
  for k, x, y in zip(keys, ga, gb):
    x = torch.zeros_like(flat[k]) if x is None else x
    y = torch.zeros_like(flat[k]) if y is None else y
    assert torch.allclose(x, y, rtol=1e-4, atol=1e-7 * float(x.abs().max()) + 1e-12), k
  # the culled slots' opacities get no penalty gradient
  assert float(gb[3][::7].abs().max()) == 0.0


class _FakeBatch:
  """smooth_batched's Batch layout (padded params (B, Nmax, ...), pairs flattened into B * Nmax with a grid id)."""

  def __init__(self, flats, geos):
    self.B, self.N = len(flats), [len(f["offset"]) for f in flats]
    self.Nmax = Nm = max(self.N) + 3
    pad = {"offset": 0.0, "scales": -20.0, "quats": 0.0, "opacities": -30.0}
    self.p = {}
    for k, v in pad.items():
      t = torch.full((self.B, Nm) + tuple(flats[0][k].shape[1:]), v)
      for b, f in enumerate(flats):
        t[b, :self.N[b]] = f[k]
      self.p[k] = t
    self.p["quats"][:, :, 0] = torch.where(self.p["quats"].abs().sum(-1) == 0, 1.0, self.p["quats"][:, :, 0])
    self.foot = torch.ones(self.B, Nm)
    self.R = torch.stack([g.R for g in geos])
    for b, g in enumerate(geos):
      self.foot[b, :self.N[b]] = g.foot
    self.logfoot = torch.log(self.foot)
    self.I = torch.cat([g.I + b * Nm for b, g in enumerate(geos)])
    self.J = torch.cat([g.J + b * Nm for b, g in enumerate(geos)])
    self.pg = torch.cat([torch.full((len(g.I),), b, dtype=torch.int64) for b, g in enumerate(geos)])


def test_penalty_b_equals_per_grid(eager):
  rng = np.random.default_rng(12)
  w = {"opacity": 1.0, "shape_a": 1.0, "offset": 1.0}
  geos, flats = [], []
  for i, (H, W) in enumerate(((10, 12), (14, 9), (6, 7))):
    geo, idx, _ = small_geo(rng, L=2, H=H, W=W)
    f = flat_params(rng, len(idx[0]), geo)
    f["opacities"][i::5] = -9.0
    geos.append(geo); flats.append(f)
  bt = _FakeBatch(flats, geos)
  for k in ("offset", "scales", "quats", "opacities"):
    bt.p[k].requires_grad_(True)
  tot, parts = sfast.penalty_b(bt, S, 1.0, w, -5.54)
  tot.sum().backward()
  for b, (f, geo) in enumerate(zip(flats, geos)):
    p = {**f, **{k: f[k].clone().requires_grad_(True) for k in ("offset", "scales", "quats", "opacities")}}
    ref, rparts = sf.penalty(p, geo, S, 1.0, w, -5.54)
    ref.backward()
    assert float(tot[b]) == pytest.approx(float(ref), rel=1e-5)
    for g in sf.GROUPS:
      assert float(parts[g][b]) == pytest.approx(float(rparts[g]), rel=1e-5)
    n = len(f["offset"])
    for k in ("offset", "scales", "quats", "opacities"):
      assert torch.allclose(bt.p[k].grad[b, :n], p[k].grad, rtol=1e-4, atol=1e-7 * float(p[k].grad.abs().max()) + 1e-12), k
      assert float(bt.p[k].grad[b, n:].abs().max()) == 0.0          # padding gets no gradient


def test_fast_photometric_equals_reference(eager):
  from module import DSSIMLoss
  g = torch.Generator().manual_seed(0)
  H, W = 40, 52
  gt_alpha = (torch.rand(H, W, 1, generator=g) > 0.3).float() * torch.rand(H, W, 1, generator=g)
  gt = torch.rand(H, W, 3, generator=g) * gt_alpha
  rgb0 = torch.rand(1, H, W, 3, generator=g) * 1.1 - 0.05     # raw (unclamped) render
  alpha0 = torch.rand(1, H, W, 1, generator=g) * 1.1 - 0.05
  bg = torch.rand(3, generator=g)
  dssim = DSSIMLoss()

  def ref(rgb, alpha):   # fit_3dgs.render's clamps + step_target(color) + photometric
    rgb, alpha = rgb.clamp(0, 1), alpha.clamp(0, 1)
    return an.photometric(dssim, rgb + (1 - alpha) * bg, gt + (1 - gt_alpha) * bg, 0.2)
  x, a = rgb0.clone().requires_grad_(True), alpha0.clone().requires_grad_(True)
  v = ref(x, a)
  gx, ga = torch.autograd.grad(v, [x, a])
  y, b = rgb0.clone().requires_grad_(True), alpha0.clone().requires_grad_(True)
  w = sfast.photometric_color(y, b, gt, gt_alpha, bg, 0.2)
  hx, hb = torch.autograd.grad(w, [y, b])
  assert float(w) == pytest.approx(float(v), rel=1e-5)
  assert torch.allclose(hx, gx, rtol=1e-3, atol=1e-4 * float(gx.abs().max()))
  assert torch.allclose(hb, ga, rtol=1e-3, atol=1e-4 * float(ga.abs().max()))
  # batched: per image == single
  wb = sfast.photometric_b(torch.cat([rgb0, rgb0.flip(1)]), torch.cat([alpha0, alpha0.flip(1)]), torch.stack([gt, gt]),
                           torch.stack([gt_alpha, gt_alpha]), torch.stack([bg, bg.flip(0)]), 0.2)
  assert float(wb[0]) == pytest.approx(float(w), rel=1e-6)
  assert float(wb[1]) == pytest.approx(float(sfast.photometric_color(rgb0.flip(1), alpha0.flip(1), gt, gt_alpha, bg.flip(0), 0.2)),
                                       rel=1e-6)


@pytest.mark.parametrize("fused", [True, False])
def test_fused_adamw_equals_make_adam(fused):
  g = torch.Generator().manual_seed(1)
  shapes = {"offset": (50, 3), "scales": (50, 3), "quats": (50, 4), "opacities": (50,), "sh0": (50, 1, 3)}
  init = {k: torch.randn(*s, generator=g) for k, s in shapes.items()}
  lrs = {"offset": 1e-3, "scales": 5e-3, "quats": 1e-3, "opacities": 2.5e-2, "sh0": 2.5e-3}
  pa = {k: v.clone().requires_grad_(True) for k, v in init.items()}
  pb = {k: v.clone().requires_grad_(True) for k, v in init.items()}
  oa = an.make_adam(pa, lrs, 0.3)
  ob, gi = sfast.make_fused_adamw(pb, lrs, 0.3, fused=fused)
  for it in range(5):
    for k in shapes:
      gr = torch.randn(*shapes[k], generator=g)
      pa[k].grad, pb[k].grad = gr.clone(), gr.clone()
    oa["offset"].param_groups[0]["lr"] = ob.param_groups[gi["offset"]]["lr"] = 1e-3 * 0.5 ** it
    for o in oa.values():
      o.step()
    ob.step()
  for k in shapes:
    assert torch.allclose(pa[k], pb[k], rtol=1e-6, atol=1e-7), k
    assert not torch.equal(pa[k], init[k])
