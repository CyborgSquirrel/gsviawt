"""speedups.fast_gather (fast_gather.py): the AdaLN modulation rows' and the batched photom slot gather's backward, against torch's
indexing backward they replace: forwards bit-identical, gradients bit-identical (CUDA: the Triton segment sum / the live-row write;
CPU: both paths are torch's indexing). Edge cases: empty segments, one segment, one sample, unsorted segment ids, T = 0, -0.0 and
denormal gradients, a wide dynamic range, bf16; the photom padding rows hitting a live slot 0, an item without hits, no padding.
Model level: SplitBranchHead (mid merged, checkpointed) and the trunk (film frame / every) with fast_gather on vs off (the AdaLN
and FiLM rows), every parameter's gradient bit for bit (fp32, math SDPA: a deterministic backward), and render_x0_batched's
gradient into x0_hat (gsplat replaced by a deterministic stand-in: its own backward accumulates with atomics)."""
import os
import sys
import types

import pytest
import torch
from omegaconf import OmegaConf

import fast_gather as fg
import gs_diffusion as gd
import train_gs

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden"))
import make_corrector_off_golden as base  # noqa: E402
import make_corrector_split_golden as sg  # noqa: E402

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]


def bits(t):
  t = t.detach().contiguous()
  return t.view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def same_bits(a, b):
  return a.shape == b.shape and a.dtype == b.dtype and torch.equal(bits(a), bits(b))


def check_grad(device, a, b):
  """CUDA: bit for bit. CPU: both paths are torch's indexing (the fast path falls back), whose CPU backward is itself not
  reproducible (a parallel accumulate: ~1 ulp run to run), so close only."""
  if device == "cuda":
    assert same_bits(a, b), (a.float() - b.float()).abs().max()
  else:
    assert a.shape == b.shape and a.dtype == b.dtype
    tol = 1e-2 if a.dtype == torch.bfloat16 else 1e-5
    assert torch.allclose(a.float(), b.float(), rtol=tol, atol=tol * float(a.float().abs().max()) + 1e-30)


def _grads(g, dtype, seed):
  """g's shape: N(0, 1) * a log-normal per-row scale (a wide dynamic range), every 97th value -0.0."""
  gen = torch.Generator().manual_seed(seed)
  x = torch.randn(g, generator=gen) * torch.exp(3 * torch.randn(*g[:-1], 1, generator=gen))
  x.view(-1)[::97] = -0.0
  return x.to(dtype)


SEG_CASES = {   # name: (K, N, T, D, seg builder)
  "mean": (4, 4, 3000, 96, lambda n, t, g: torch.sort(torch.randint(0, n, (t,), generator=g)).values),
  "frame": (4, 24, 3000, 96, lambda n, t, g: torch.sort(torch.randint(0, n, (t,), generator=g)).values),
  "mid": (1, 4, 2000, 160, lambda n, t, g: torch.sort(torch.randint(0, n, (t,), generator=g)).values),
  "unsorted": (4, 6, 1000, 64, lambda n, t, g: torch.randint(0, n, (t,), generator=g)),
  "empty_segments": (2, 24, 500, 64, lambda n, t, g: torch.sort(torch.randint(0, 5, (t,), generator=g) * 4).values),
  "one_segment": (4, 1, 1500, 64, lambda n, t, g: torch.zeros(t, dtype=torch.long)),
  "one_sample_of_four": (3, 4, 800, 64, lambda n, t, g: torch.full((t,), 2, dtype=torch.long)),
  "single_row": (2, 3, 1, 64, lambda n, t, g: torch.tensor([1])),
  "no_rows": (2, 3, 0, 64, lambda n, t, g: torch.zeros(0, dtype=torch.long)),
  "odd_d": (2, 5, 333, 1000, lambda n, t, g: torch.sort(torch.randint(0, n, (t,), generator=g)).values),
  # (bf16: torch's kernel rounds once for D <= 32, after every row for D > 32)
  "d16": (4, 4, 1000, 16, lambda n, t, g: torch.sort(torch.randint(0, n, (t,), generator=g)).values),
  "d32": (4, 4, 1000, 32, lambda n, t, g: torch.sort(torch.randint(0, n, (t,), generator=g)).values),
  "d33": (4, 4, 1000, 33, lambda n, t, g: torch.sort(torch.randint(0, n, (t,), generator=g)).values),
  "d1": (2, 3, 500, 1, lambda n, t, g: torch.randint(0, n, (t,), generator=g)),   # (D = 1: falls back to torch's indexing)
  "film_layers": (4, 6, 3000, 96, lambda n, t, g: torch.randint(0, n, (t,), generator=g)),   # (gamma[:, pack.l]: unsorted)
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("case", list(SEG_CASES))
def test_segment_rows_bit_identical(device, dtype, case):
  kk, n, t, d, mk = SEG_CASES[case]
  gen = torch.Generator().manual_seed(len(case))
  seg = mk(n, t, gen).to(device)
  m0 = torch.randn(kk, n, d, generator=gen).to(device, dtype)
  g = _grads((kk, t, d), dtype, 3).to(device)
  out = {}
  for enabled in (False, True):
    m = m0.clone().requires_grad_(True)
    y = fg.segment_rows(seg, n, enabled)(m)
    y.backward(g)
    out[enabled] = (y.detach(), m.grad)
  assert same_bits(out[False][0], out[True][0])   # the forward: the same gather
  check_grad(device, out[False][1], out[True][1])


@pytest.mark.cuda
def test_segment_rows_denormals_and_signed_zeros():
  """Denormal gradients (no flush to zero) and segments whose rows are all -0.0 (torch's accumulate from +0.0 gives +0.0)."""
  seg = torch.sort(torch.randint(0, 4, (2000,), generator=torch.Generator().manual_seed(0))).values.cuda()
  g = _grads((4, 2000, 64), torch.float32, 5).cuda() * 1e-40
  g[:, seg == 1] = -0.0
  res = []
  for enabled in (False, True):
    m = torch.zeros(4, 4, 64, device="cuda", requires_grad=True)
    fg.segment_rows(seg, 4, enabled)(m).backward(g)
    res.append(m.grad)
  assert same_bits(*res) and int((res[0] != 0).sum()) > 0
  assert not torch.signbit(res[1][:, 1]).any()


@pytest.mark.cuda
def test_segment_rows_falls_back_without_grad_and_for_other_dtypes():
  seg = torch.tensor([0, 0, 1], device="cuda")
  m = torch.randn(2, 2, 8, device="cuda", dtype=torch.float16, requires_grad=True)   # fp16: torch's indexing (no kernel for it)
  y = fg.segment_rows(seg, 2)(m)
  assert type(y.grad_fn).__name__ == "IndexBackward0"
  with torch.no_grad():
    assert torch.equal(fg.segment_rows(seg, 2)(m.float()), m.float()[:, seg])
  y = fg.segment_rows(seg, 2)(m.float().detach().requires_grad_(True))
  assert type(y.grad_fn).__name__ == "_SegmentRowsBackward"


def _live_index(hit):
  """render_x0_batched's gather index from a (B, L, H, W) hit mask."""
  B, L, H, W = hit.shape
  dev = hit.device
  flat = hit.reshape(B, -1)
  counts = flat.sum(1)
  nz = flat.nonzero()
  nmax = int(counts.max()) if B else 0
  pos = torch.arange(nz.shape[0], device=dev) - (torch.cumsum(counts, 0) - counts)[nz[:, 0]]
  slot = torch.zeros(B, nmax, dtype=torch.long, device=dev)
  live = torch.zeros(B, nmax, dtype=torch.bool, device=dev)
  slot[nz[:, 0], pos] = nz[:, 1]
  live[nz[:, 0], pos] = True
  bi = torch.arange(B, device=dev)[:, None].expand(B, nmax)
  return bi, slot // (H * W), (slot // W) % H, slot % W, live


def _hit(case, gen):
  B, L, H, W = {"one_item": (1, 3, 20, 24)}.get(case, (4, 3, 20, 24))
  hit = torch.rand(B, L, H, W, generator=gen) < torch.rand(B, 1, 1, 1, generator=gen) * 0.6
  if case == "padding_hits_live_slot0":
    hit[:, 0, 0, 0] = torch.tensor([True, False, True, False])
  elif case == "item_without_hits":
    hit[1] = False
  elif case == "no_padding":
    hit[:] = False
    hit[:, :, :5] = True   # every item the same count
  return hit


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("case", ["padding_hits_live_slot0", "item_without_hits", "no_padding", "one_item"])
def test_live_rows_bit_identical(device, dtype, case):
  """The gather + render_x0_batched's torch.where (the padding rows zeroed) + .float(): forward and gradient into x."""
  gen = torch.Generator().manual_seed(1)
  hit = _hit(case, gen).to(device)
  B, L, H, W = hit.shape
  bi, li, yi, xi, live = _live_index(hit)
  x0 = torch.randn(B, L, 14, H, W, generator=gen).to(device, dtype)
  g = _grads((B, live.shape[1], 14), torch.float32, 2).to(device)
  out = {}
  for enabled in (False, True):
    x = x0.clone().requires_grad_(True)
    rows = torch.where(live[..., None], fg.live_rows(x, bi, li, yi, xi, live, enabled).float(), 0.0)
    rows.backward(g)
    out[enabled] = (rows.detach(), x.grad)
  assert same_bits(out[False][0], out[True][0])
  check_grad(device, out[False][1], out[True][1])
  if device == "cuda":
    assert not (torch.signbit(out[True][1]) & (out[True][1] == 0)).any()   # (+0.0 only, as torch's accumulate)


# ---------------------------------------------------------------- model level


def _cfg(kind, fast, ckpt=False):
  extra = {"film": "every"} if kind == "trunk_film_every" else {}
  cfg = sg.split_cfg(token_drop="empty", checkpoint_activations=ckpt) if kind == "split" else \
      base.model_cfg(token_drop="empty", checkpoint_activations=ckpt, **extra)
  cfg.speedups.fast_gather = fast
  return cfg


def test_flag_plumbing():
  for kind in ("split", "trunk"):
    for fast in (True, False):
      m = gd.GSDiffusionModel(_cfg(kind, fast), base.stats())
      blocks = [b for b in m.modules() if isinstance(b, (gd.DiTBlock, gd.SplitBlock, gd.DiTTrunk, gd.SplitBranchHead))]
      assert blocks and all(b.fast_gather is fast for b in blocks)
  cfg = _cfg("split", False)
  del cfg["speedups"]   # a config without the group: all on
  assert all(b.fast_gather for b in gd.GSDiffusionModel(cfg, base.stats()).modules() if isinstance(b, gd.SplitBlock))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind,ckpt", [("split", True), ("split", False), ("trunk", False), ("trunk", True), ("trunk_film_every", False)])
def test_model_gradients_bit_identical(device, kind, ckpt):
  """The whole training loss (x0 loss of the packed head; split: SplitBranchHead mid merged, branch blocks checkpointed) with
  fast_gather on vs off: loss, x0_hat and every parameter gradient bit for bit (fp32, math SDPA: a deterministic backward)."""
  from torch.nn.attention import SDPBackend, sdpa_kernel
  feats, hit, x0_raw, _, _ = base.data(b=3)
  feats, hit, x0_raw = feats.to(device), hit.to(device), x0_raw.to(device)
  res = {}
  for fast in (False, True):
    torch.manual_seed(0)
    m = gd.GSDiffusionModel(_cfg(kind, fast, ckpt), base.stats())
    sg.perturb(m.head, 1)
    m = m.to(device)
    m._feats = lambda f: f
    torch.manual_seed(7)
    with sdpa_kernel(SDPBackend.MATH):
      loss, parts, counts, x0_hat, t = m.training_loss(feats, hit, x0_raw, return_pred=True)
      loss.backward()
    res[fast] = (loss.detach(), x0_hat.detach(), {n: p.grad for n, p in m.named_parameters() if p.grad is not None})
  (la, xa, ga), (lb, xb, gb) = res[False], res[True]
  assert same_bits(la, lb) and same_bits(xa, xb) and set(ga) == set(gb) and any("modulation" in n for n in ga)
  for n in ga:
    if device == "cuda":
      assert same_bits(ga[n], gb[n]), (n, (ga[n] - gb[n]).abs().max())
    else:   # (the packed head's CPU backward: ~1e-7 nondeterministic, test_speedups.test_checkpoint_mid_off_same_forward_and_gradients)
      assert torch.allclose(ga[n], gb[n], rtol=1e-5, atol=1e-7), n


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_render_x0_batched_gradient_bit_identical(monkeypatch, dtype):
  """render_x0_batched (speedups.batched_photom) with fast_gather on vs off: the same rendered image and gradient into x0_hat,
  bit for bit. gsplat.rasterization replaced by a deterministic differentiable stand-in (gsplat's backward accumulates with
  atomics: not reproducible run to run on its own)."""
  dev = torch.device("cuda")
  gen = torch.Generator().manual_seed(3)
  B, L, H, W, V = 3, 4, 28, 28, 2
  hit = torch.rand(B, L, H, W, generator=gen) < 0.3
  hit[:, 0, 0, 0] = torch.tensor([True, False, True])
  calls = []

  def fake_raster(means, quats, scales, opacities, colors, viewmats, Ks, width, height, **kw):
    calls.append(means.shape)
    s = means.sum(-1) + quats.sum(-1) + scales.sum(-1) + opacities + colors[:, :, 0].sum(-1)   # (B, N)
    w = torch.linspace(-1, 1, s.shape[1], device=s.device)
    img = (s * w).sum(1)[:, None, None, None, None] * torch.linspace(0, 1, height * width * 3, device=s.device).reshape(
        1, 1, height, width, 3)
    return img.expand(-1, viewmats.shape[1], -1, -1, -1), None, {}

  monkeypatch.setattr(train_gs.gsplat, "rasterization", fake_raster)
  mean, std, lo, hi = base.stats()
  model = types.SimpleNamespace(floor_context=lambda b, d: None, x0_mean=mean.to(dev), x0_std=std.to(dev), x0_lo=lo.to(dev),
                                x0_hi=hi.to(dev), decode_clamp="channel", opacity_form="logit", opacity_eps=0.02, max_sh_degree=0)
  batch = {"source": {"hit": hit.to(dev), "xyz_cam": torch.where(hit[..., None], torch.randn(B, L, H, W, 3, generator=gen),
                                                                 float("nan")).to(dev)},
           "views": {"rgb": torch.zeros(B, V, 3, 16, 12), "viewmat": torch.eye(4).expand(B, V, 4, 4).clone(),
                     "K_image": torch.eye(3).expand(B, V, 3, 3).clone()}}
  x0 = torch.randn(B, L, gd.CHANNELS, H, W, generator=gen).to(dev, dtype)
  gout = torch.randn(B, V, 3, 16, 12, generator=gen).to(dev)
  res = {}
  for fast in (False, True):
    x = x0.clone().requires_grad_(True)
    rgb = train_gs.render_x0_batched(model, batch, x, [0, 1], dev, fast_gather=fast)
    rgb.backward(gout)
    res[fast] = (rgb.detach(), x.grad)
  assert len(calls) == 2
  assert same_bits(res[False][0], res[True][0]) and same_bits(res[False][1], res[True][1])
  assert float(res[True][1].abs().sum()) > 0
  assert float((res[True][1].abs().sum(2) * ~hit.to(dev)).max()) == 0


def test_photom_call_site_reads_the_switch(monkeypatch):
  """_photom_per_volume passes speedups.fast_gather to render_x0_batched (a config without it: on)."""
  seen = []
  monkeypatch.setattr(train_gs, "render_x0_batched", lambda *a, fast_gather=None, **k: (seen.append(fast_gather), 1 / 0))
  for sp, want in (({"fast_gather": False}, False), ({}, True)):
    fake = types.SimpleNamespace(cfg=OmegaConf.create({"loss": {"photom": {"for": ["target"]}}, "speedups": sp}),
                                 device=torch.device("cpu"), model=None)
    batch = {"batch_size": 1, "views": {"rgb": torch.zeros(1, 2, 3, 4, 4)}}
    with pytest.raises(ZeroDivisionError):
      train_gs.GSLightningModule._photom_per_volume(fake, batch, train_gs.PhotomX0(torch.zeros(1)))
    assert seen[-1] is want
