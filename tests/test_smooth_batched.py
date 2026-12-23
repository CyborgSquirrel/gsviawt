"""smooth_batched.py (CPU): the batched penalty == smooth_finetune.penalty per grid (values and gradients), padding gets no
gradient, batches_of respects batch_size / max_gaussians, lr_multiplier ends at 1."""
import numpy as np
import torch

import smooth_batched as sb
import smooth_finetune as sf
from test_smooth_finetune import small_geo, flat_params

CPU = torch.device("cpu")
S = {"opacity": torch.tensor([3.4]), "shape_a": torch.tensor([1.7, 1.7, 1.7, 1.2, 1.3, 1.5]), "offset": torch.tensor([4.7, 4.8, 4.3])}
W = {"opacity": 1.0, "shape_a": 1.0, "offset": 1.0}


def make(seed, sizes):
  rng = np.random.default_rng(seed)
  geos, flats = [], []
  for (L, H, Wd) in sizes:
    geo, idx, _ = small_geo(rng, L, H, Wd)
    flats.append(flat_params(rng, len(idx[0]), geo))
    geos.append(geo)
  return geos, flats


def test_penalty_b_matches_per_grid():
  geos, flats = make(0, [(2, 6, 7), (3, 5, 9), (1, 8, 4)])
  bt = sb.Batch([{k: v.clone() for k, v in f.items()} for f in flats], geos, CPU)
  for k in sb.KEYS:
    bt.p[k].requires_grad_(True)
  tot, parts = sb._penalty_b_ref(bt, S, 1.0, W, -5.54)
  lam = torch.tensor([0.3, 1.7, 0.9])
  (lam * tot).sum().backward()
  for b, (geo, f) in enumerate(zip(geos, flats)):
    fl = {k: v.clone().requires_grad_(k in sb.KEYS) for k, v in f.items()}
    t, pr = sf.penalty(fl, geo, S, 1.0, W, -5.54)
    assert torch.allclose(tot[b], t, rtol=1e-5, atol=1e-6)
    for g in pr:
      assert torch.allclose(parts[g][b], pr[g], rtol=1e-5, atol=1e-6)
    (lam[b] * t).backward()
    n = bt.N[b]
    for k in sb.KEYS:
      if fl[k].grad is None:
        continue
      assert torch.allclose(bt.p[k].grad[b, :n].reshape(fl[k].shape), fl[k].grad, rtol=1e-4, atol=1e-6), k
      assert not bt.p[k].grad[b, n:].any(), f"padding of {k} got a gradient"


def test_flat_of_round_trip():
  geos, flats = make(1, [(2, 6, 7), (2, 4, 4)])
  bt = sb.Batch(flats, geos, CPU)
  for b, f in enumerate(flats):
    g = bt.flat_of(b)
    for k in list(sb.KEYS) + ["means_original"]:
      assert torch.equal(g[k], f[k])


class _G:
  def __init__(self, n):
    self.idx = (np.zeros(n),)


def test_batches_of():
  gs = [{"grid": _G(n), "v": i} for i, n in enumerate([50, 10, 40, 30, 20, 60, 70])]
  bs = sb.batches_of(gs, 3, 130)
  assert sorted(g["v"] for b in bs for g in b) == list(range(7))
  for b in bs:
    ns = [len(g["grid"].idx[0]) for g in b]
    assert len(b) <= 3 and (len(b) == 1 or len(b) * max(ns) <= 130)
    assert ns == sorted(ns)


def test_batches_of_never_mixes_fit_configs():
  gs = [{"grid": _G(n), "v": i, "fit_key": "a" if i % 3 else "b"} for i, n in enumerate([50, 10, 40, 30, 20, 60, 70])]
  bs = sb.batches_of(gs, 4, 1e9)
  assert sorted(g["v"] for b in bs for g in b) == list(range(7))
  assert all(len({g["fit_key"] for g in b}) == 1 for b in bs)


def test_lr_multiplier():
  assert sb.lr_multiplier(None, 5, 10) == 1.0
  for shape in ("linear", "cos"):
    sc = {"boost": 3.0, "shape": shape}
    assert abs(sb.lr_multiplier(sc, 1, 300) - 3.0) < 1e-9 and abs(sb.lr_multiplier(sc, 300, 300) - 1.0) < 1e-9


def test_fast_penalty_b_matches_ref():
  import smooth_fast
  smooth_fast.set_compile(False)
  try:
    geos, flats = make(2, [(2, 6, 7), (3, 5, 9), (1, 8, 4)])
    grads = []
    vals = []
    for fn in (sb._penalty_b_ref, smooth_fast.penalty_b):
      bt = sb.Batch([{k: v.clone() for k, v in f.items()} for f in flats], geos, CPU)
      for k in sb.KEYS:
        bt.p[k].requires_grad_(True)
      tot, parts = fn(bt, S, 1.0, W, -5.54)
      (tot * torch.tensor([0.3, 1.7, 0.9])).sum().backward()
      vals.append((tot.detach(), parts))
      grads.append({k: bt.p[k].grad.clone() for k in sb.KEYS if bt.p[k].grad is not None})
    assert torch.allclose(vals[0][0], vals[1][0], rtol=1e-5, atol=1e-6)
    for g in vals[0][1]:
      assert torch.allclose(vals[0][1][g], vals[1][1][g], rtol=1e-5, atol=1e-6)
    for k in grads[0]:
      assert torch.allclose(grads[0][k], grads[1][k], rtol=1e-4, atol=1e-6), k
  finally:
    smooth_fast.set_compile(True)


def test_stored_lam(tmp_path):
  """lam_from: the stored run's lam for the same grid (name / row / mesh / view, L0 to rtol); anything else refused."""
  import json
  import pytest
  (tmp_path / "_smooth").mkdir()
  info = {"name": "mesh3_view7.h5", "row": 157, "mesh": 3, "view": 7, "L0": 0.0031, "lam": 0.00123}
  (tmp_path / "_smooth" / "mesh3_view7.json").write_text(json.dumps(info))
  g = {"name": "mesh3_view7.h5", "row": 157, "v": 7}
  assert sb.stored_lam(str(tmp_path), g, 3, 0.0031 * (1 + 1e-6), 1e-4) == 0.00123
  with pytest.raises(RuntimeError, match="L0"):
    sb.stored_lam(str(tmp_path), g, 3, 0.0032, 1e-4)
  with pytest.raises(RuntimeError, match="view"):
    sb.stored_lam(str(tmp_path), {**g, "v": 8}, 3, 0.0031, 1e-4)
  with pytest.raises(RuntimeError, match="mesh"):
    sb.stored_lam(str(tmp_path), g, 4, 0.0031, 1e-4)
  with pytest.raises(RuntimeError, match="missing"):
    sb.stored_lam(str(tmp_path), {**g, "name": "mesh3_view8.h5"}, 3, 0.0031, 1e-4)


def test_lam_from_default_off():
  """the config's default keeps every grid's own calibration (lam_from null)."""
  from omegaconf import OmegaConf
  import os
  cfg = OmegaConf.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "conf", "smooth_batched.yaml"))
  assert cfg.lam_from is None and cfg.frac == 0.5
