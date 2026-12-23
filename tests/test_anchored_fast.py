"""anchored_fast.py (fit_anchored fast_step=true) vs the reference loops of anchored_3dgs.py, on the CPU, compiled functions eager.
gsplat has no CPU path, so both loops render with the same toy differentiable rasterizer (the reference's fit_3dgs.render
activations + clamps are kept: only gsplat.rasterization itself is replaced). The GPU check against real gsplat renders and full
fits: bla/fit_speed/step."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

import anchored_3dgs as an
import anchored_fast as af
import smooth_fast as sfast

H, W, A, LEV, NV = 12, 12, 60, 3, 4


def toy_raster(means, quats, scales, opac, colors, viewmat, K, W_, H_, packed=True):
  """A differentiable stand-in for gsplat.rasterization (activated inputs, raw outputs): every parameter reaches the image."""
  R, t = viewmat[0, :3, :3], viewmat[0, :3, 3]
  cam = means @ R.T + t
  uv = cam[:, :2] / cam[:, 2:].abs().clamp(min=0.5) * K[0, 0, 0] + K[0, :2, 2]
  ys, xs = torch.meshgrid(torch.arange(H_, dtype=means.dtype), torch.arange(W_, dtype=means.dtype), indexing="ij")
  pix = torch.stack([xs.reshape(-1), ys.reshape(-1)], -1)
  d2 = ((pix[None] - uv[:, None]) ** 2).sum(-1)
  w = opac[:, None] * torch.exp(-d2 / (2.0 + 50 * scales.prod(-1)[:, None])) * (1 + quats[:, :1] ** 2)
  col = an.SH_C0 * colors[:, 0] + 0.5
  den = w.sum(0)
  rgb = (w.T @ col) / (1 + den)[:, None]
  return rgb.reshape(1, H_, W_, 3), (den / (1 + den)).reshape(1, H_, W_, 1)


def toy_render(p, sh, viewmats, Ks, width, height, packed=True, backgrounds=None):
  """fit_3dgs.render with toy_raster in gsplat's place (same activations, same clamps)."""
  colors = torch.cat([p["sh0"], p["shN"]], 1)
  rgb, alpha = toy_raster(p["means"], F.normalize(p["quats"], dim=-1), torch.exp(p["scales"]), torch.sigmoid(p["opacities"]),
                          colors, viewmats, Ks, width, height)
  return rgb.clamp(0, 1), alpha.clamp(0, 1), {}


@pytest.fixture
def toy(monkeypatch):
  monkeypatch.setattr(an, "render", toy_render)
  monkeypatch.setattr(af, "rasterize", toy_raster)
  sfast.set_compile(False)
  yield
  sfast.set_compile(True)


def scene(seed=0):
  g = np.random.default_rng(seed)
  views = []
  for v in range(NV):
    ang = 2 * np.pi * v / NV
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = [3 * np.sin(ang), 0.2 * v, 3 * np.cos(ang)]
    img = g.random((H, W, 3)).astype(np.float32)
    alpha = (g.random((H, W, 1)) > 0.3).astype(np.float32)
    views.append({"gt": img * alpha, "alpha": alpha, "viewmat": np.linalg.inv(pose).astype(np.float32),
                  "K": np.array([[8, 0, W / 2], [0, 8, H / 2], [0, 0, 1]], np.float32), "pose": pose})
  cams = an.Cameras(views, torch.device("cpu"))
  # collision-free subsets: each view's slots hit distinct anchors
  labels = [torch.tensor(g.permutation(A)[:g.integers(A // 2, A)]) for _ in range(NV)]
  levels = [torch.tensor(g.integers(0, LEV, len(lb))) for lb in labels]
  anchors = {"foot": g.uniform(0.02, 0.1, A), "color": g.random((A, 3)).astype(np.float32)}
  anchors_t = {"pos": torch.tensor(g.normal(0, 0.5, (A, 3)), dtype=torch.float32), "labels": labels, "levels": levels}
  return cams, anchors, anchors_t


def config(background, **kw):
  cfg = OmegaConf.load("conf/fit_anchored.yaml")
  cfg.combined.steps, cfg.finetune.steps = 25, 20
  cfg.loss.background = background
  for k, v in kw.items():
    OmegaConf.update(cfg, k, v)
  return cfg


def init(anchors):
  torch.manual_seed(0)
  p = an.init_params(anchors, LEV, 0.1, torch.device("cpu"))
  g = torch.Generator().manual_seed(3)   # off the symmetric init, so every parameter gets a gradient
  return {k: (v + 0.05 * torch.randn(v.shape, generator=g)).requires_grad_(True) for k, v in p.items()}


def test_gather_view_bit_exact():
  """gather_view == anchored_3dgs.gather + fit_3dgs.render's activations, forward and backward, bit for bit."""
  cams, anchors, anchors_t = scene()
  pa, pb = init(anchors), init(anchors)
  vi = af.view_index(anchors_t, LEV)
  for v in range(NV):
    r = an.gather(pa, anchors_t["pos"], anchors_t["labels"][v], anchors_t["levels"][v])
    ref = (r["means"], F.normalize(r["quats"], dim=-1), torch.exp(r["scales"]), torch.sigmoid(r["opacities"]),
           torch.cat([r["sh0"], r["shN"]], 1))
    fast = af.gather_view(pb, *vi[v])
    gs = [torch.randn(x.shape) for x in ref]
    for a, b in zip(ref, fast):
      assert torch.equal(a, b)
    torch.autograd.backward(ref, gs)
    torch.autograd.backward(fast, gs)
    for k in an.PARAM_KEYS:
      assert torch.equal(pa[k].grad, pb[k].grad), k
      assert pa[k].grad.abs().sum() > 0, k


@pytest.mark.parametrize("background", ["color", "black"])
def test_fit_combined_equals_reference(toy, background):
  cams, anchors, anchors_t = scene()
  out = {}
  for fast in (False, True):
    cfg = config(background, fast_step=fast)
    p = init(anchors)
    rng, gen = np.random.default_rng(5), an.noise_generator("cpu", 5)
    photo, loss = an.fit_combined(p, anchors_t, cams, cfg, 2.0, rng, gen=gen)
    out[fast] = (p, photo, loss, rng.random(), gen.get_state())
  (pr, phr, lr_, rr, gr), (pf, phf, lf, rf, gf) = out[False], out[True]
  assert rr == rf and torch.equal(gr, gf)   # the same draws, in the same number
  np.testing.assert_allclose(phf, phr, rtol=2e-5, atol=1e-7)
  np.testing.assert_allclose(lf, lr_, rtol=2e-5, atol=1e-7)
  p0 = init(anchors)
  for k in an.PARAM_KEYS:
    moved = (pr[k] - p0[k]).norm()
    assert moved > 0, k
    assert (pf[k] - pr[k]).norm() <= 1e-4 * moved, k


@pytest.mark.parametrize("background", ["color", "black"])
def test_finetune_equals_reference(toy, background):
  cams, anchors, anchors_t = scene()
  base = init(anchors)
  out = {}
  for fast in (False, True):
    flat = an.view_params(base, anchors_t["pos"], anchors_t["labels"][1], anchors_t["levels"][1])
    rng, gen = np.random.default_rng([0, 3, 1]), an.noise_generator("cpu", [0, 3, 1])
    photo, loss = an.finetune(flat, cams, config(background, fast_step=fast), 2.0, rng, gen=gen)
    out[fast] = (flat, photo, loss, rng.random(), gen.get_state())
  (fr, phr, lr_, rr, gr), (ff, phf, lf, rf, gf) = out[False], out[True]
  assert rr == rf and torch.equal(gr, gf)
  np.testing.assert_allclose(phf, phr, rtol=2e-5, atol=1e-7)
  np.testing.assert_allclose(lf, lr_, rtol=2e-5, atol=1e-7)
  f0 = an.view_params(base, anchors_t["pos"], anchors_t["labels"][1], anchors_t["levels"][1])
  for k in an.PARAM_KEYS:
    assert not fr[k].requires_grad and not ff[k].requires_grad
    moved = (fr[k] - f0[k]).norm()
    assert moved > 0, k
    assert (ff[k] - fr[k]).norm() <= 1e-4 * moved, k
  assert torch.equal(ff["means_original"], fr["means_original"])


def test_noise_background_refused():
  cams, anchors, anchors_t = scene()
  with pytest.raises(ValueError, match="fast_step"):
    an.fit_combined(init(anchors), anchors_t, cams, config("noise", fast_step=True), 2.0, np.random.default_rng(0),
                    gen=an.noise_generator("cpu", 0))
