"""smooth_finetune's blur-target and keep-culled options (CPU; bla/smooth_blur): the blur table against a brute-force window, the
blur penalty's value and its stop-gradient target, culled Gaussians reached by both options, and the defaults unchanged."""
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import smooth_fast
import smooth_finetune as sf
from test_smooth_finetune import CPU, S, flat_params, small_geo

W3 = {"opacity": 1.0, "shape_a": 1.0, "offset": 1.0}


def huber(d):
  a = np.abs(d)
  return np.where(a < 1, 0.5 * a * a, a - 0.5)


def brute_blur(idx, shape, z, foot, k_surf=2.0, r=2, sigma=3.0):
  li, yi, xi = idx
  slot = {(int(l), int(y), int(x)): i for i, (l, y, x) in enumerate(zip(li, yi, xi))}
  out = []
  for c in range(len(li)):
    ws = {}
    for dy in range(-r, r + 1):
      for dx in range(-r, r + 1):
        j = slot.get((int(li[c]), int(yi[c]) + dy, int(xi[c]) + dx))
        if j is not None and abs(z[j] - z[c]) <= k_surf * foot[c]:
          ws[j] = np.exp(-0.5 * (dx * dx + dy * dy) / sigma ** 2)
    t = sum(ws.values())
    out.append({j: w / t for j, w in ws.items()})
  return out


def setup(seed, jump=None):
  rng = np.random.default_rng(seed)
  geo, idx, xyz = small_geo(rng, L=2, H=9, W=10, jump=jump)
  rows, wts = sf.blur_table(idx, (2, 9, 10), xyz[:, 2], geo.foot_np, 2.0, 2, 3.0, CPU)
  return rng, geo, idx, xyz, (rows, wts)


def test_blur_table_equals_brute_force():
  rng, geo, idx, xyz, (rows, wts) = setup(0, jump=5)
  ref = brute_blur(idx, (2, 9, 10), xyz[:, 2], geo.foot_np)
  rows, wts = rows.numpy(), wts.numpy()
  assert rows.shape == wts.shape == (len(idx[0]), 25)
  for c, want in enumerate(ref):
    got = {}
    for j, w in zip(rows[c], wts[c]):
      if w > 0:
        got[int(j)] = got.get(int(j), 0.0) + float(w)
    assert set(got) == set(want)
    assert all(abs(got[j] - want[j]) < 1e-6 for j in want)
  assert ref[5] == {5: pytest.approx(1.0)}    # the far-behind slot only sees itself
  np.testing.assert_allclose(wts.sum(1), 1.0, rtol=1e-6)


def test_blur_penalty_value_and_stopgrad():
  rng, geo, idx, xyz, blur = setup(1)
  n = len(idx[0])
  flat = flat_params(rng, n, geo)
  flat["opacities"][3] = -6.0                # culled: still in the blur penalty
  q = {g: (v / S[g]).double().numpy() for g, v in sf.quantities(flat, geo).items()}
  rows, wts = (x.numpy() for x in blur)
  tot, parts = sf.penalty(flat, geo, S, 1.0, W3, -5.54, kind="blur", blur=blur)
  for g in W3:
    t = (q[g][rows] * wts[..., None]).sum(1)
    assert float(parts[g]) == pytest.approx(huber(q[g] - t).mean(), rel=1e-5)
  assert float(tot) == pytest.approx(sum(float(v) for v in parts.values()), rel=1e-6)
  # stop-gradient target: d/dx of mean Huber(x/s - t) with t constant
  op = flat["opacities"].clone().requires_grad_(True)
  tot, _ = sf.penalty({**flat, "opacities": op}, geo, S, 1.0, {"opacity": 1.0}, -5.54, kind="blur", blur=blur)
  tot.backward()
  x = q["opacity"][:, 0]
  t = (q["opacity"][rows][..., 0] * wts).sum(1)
  raw = flat["opacities"].numpy()
  want = np.clip(x - t, -1, 1) / 3.4 / n * (np.abs(raw) <= 7)   # (the +-7 logit clamp passes no gradient outside)
  np.testing.assert_allclose(op.grad.numpy(), want, rtol=1e-4, atol=1e-9)
  assert float(op.grad[3]) != 0.0           # the culled Gaussian gets a penalty gradient


def test_keep_culled_keeps_culled_pairs():
  rng, geo, idx, _, _ = setup(2)
  n = len(idx[0])
  flat = flat_params(rng, n, geo)
  culled = int(geo.I[0])
  flat["opacities"][culled] = -6.0
  base = OmegaConf.load("conf/smooth_finetune.yaml")
  pc = sf.PenCfg(OmegaConf.merge(base, {"keep_culled": True}))
  assert pc.cull == float("-inf") and pc.kind == "pair"
  _, parts = sf.penalty(flat, geo, S, 1.0, {"opacity": 1.0}, pc.cull)
  o = np.clip(flat["opacities"].numpy(), -7, 7) / 3.4
  I, J = geo.I.numpy(), geo.J.numpy()
  assert float(parts["opacity"]) == pytest.approx(huber(o[I] - o[J]).mean(), rel=1e-5)
  op = flat["opacities"].clone().requires_grad_(True)
  tot, _ = sf.penalty({**flat, "opacities": op}, geo, S, 1.0, {"opacity": 1.0}, pc.cull)
  tot.backward()
  assert float(op.grad[culled]) != 0.0
  # the fast penalty with cull = -inf is the same
  smooth_fast.set_compile(False)
  try:
    ft, fparts = smooth_fast.FastPenalty(geo, S, 1.0, W3, pc.cull)(flat)
    rt, _ = sf.penalty(flat, geo, S, 1.0, W3, pc.cull)
    assert float(ft) == pytest.approx(float(rt), rel=1e-5)
  finally:
    smooth_fast.set_compile(True)


def test_defaults_unchanged():
  base = OmegaConf.load("conf/smooth_finetune.yaml")
  assert base.kind == "pair" and base.keep_culled is False
  old = OmegaConf.create({k: v for k, v in OmegaConf.to_container(base).items()
                          if k not in ("kind", "keep_culled", "blur_radius", "blur_sigma")})
  for c in (base, old):
    pc = sf.PenCfg(c)
    assert (pc.kind, pc.keep_culled, pc.cull) == ("pair", False, -5.54)
  rng, geo, idx, _, _ = setup(3)
  flat = flat_params(rng, len(idx[0]), geo)
  flat["opacities"][int(geo.I[0])] = -6.0
  a, pa = sf.penalty(flat, geo, S, 1.0, W3, -5.54)
  b, pb = sf.penalty(flat, geo, S, 1.0, W3, -5.54, True, "pair", None)
  assert torch.equal(a, b) and all(torch.equal(pa[g], pb[g]) for g in pa)
  with pytest.raises(ValueError):
    sf.penalty(flat, geo, S, 1.0, W3, -5.54, kind="sog")
  with pytest.raises(SystemExit):
    sf.PenCfg(OmegaConf.merge(base, {"kind": "sog"}))
