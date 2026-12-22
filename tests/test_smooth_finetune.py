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
