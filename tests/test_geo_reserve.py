"""diffusion.geo_desc mode reserve (split heads): head dim 64, the 8 channels GEO_RESERVE_CHANNELS of every head (RoPE pairs i = 14,
15 of both halves) carry q = W_q g + b_q / k = W_k g, replaced (not added), not rotated, not normalized; the content q / k on the
other 56 (QK-norm over those). Checks: the config rules; the channel layout (pairs closed under RoPE); logit = content(56) / 8 +
q_g . k_g / 8 exactly vs a dense explicit-softmax reference, through the head-dim-64 segment attention; the geo term position-
independent; at init the descriptor has no effect (W_q, b_q zero) but a gradient; trained it matters; every split layout (joint,
fact, hybrid B merged, mid shared); blocks subset; CUDA bf16 varlen at head dim 64."""
import pytest
import torch

import geo_desc as gdesc
import gs_diffusion as gd
from gs_decoder import apply_rope, rope_cos_sin
from tests.test_geo_desc import LAYOUTS, SPL, randomize_, rel, scene
from tests.test_geo_ungated import UNG
from tests.test_token_drop import FEAT, L, PS, inputs

RES = {**UNG, "mode": "reserve"}
CH = list(gd.GEO_RESERVE_CHANNELS)
CONTENT = [c for c in range(64) if c not in CH]


def test_config():
  assert gdesc.normalize_geo_desc(RES)["mode"] == "reserve"
  for bad in ({**RES, "dim": 4}, {**RES, "heads": 2}):
    with pytest.raises(ValueError, match="reserve"):
      gdesc.normalize_geo_desc(bad)
  with pytest.raises(ValueError, match="split heads only"):
    gd.DiffusionHead(FEAT, L, patch_size=PS, attention="global", geo_desc=RES)


def test_channels_closed_under_rope():
  """The reserved channels are whole RoPE pairs (c, c + 16 within each 32-half), the 2 lowest frequencies of each half: a vector
  zero there stays zero under every rotation, and a vector zero elsewhere stays zero elsewhere."""
  assert CH == [14, 15, 30, 31, 46, 47, 62, 63]
  cos, sin = rope_cos_sin(6, 64)
  z = torch.randn(36, 1, 64)
  z[..., CH] = 0
  r = apply_rope(z, cos, sin)
  assert (r[..., CH] == 0).all()
  w = torch.zeros(36, 1, 64)
  w[..., CH] = torch.randn(36, 1, 8)
  assert (apply_rope(w, cos, sin)[..., CONTENT] == 0).all()


def block_pair(seed=0):
  torch.manual_seed(seed)
  b = gd.SplitBlock(4, 128, 2)
  b.add_geo_desc(132, 8, 2, "reserve")
  g = torch.Generator().manual_seed(seed + 1)
  with torch.no_grad():
    for n, p in b.named_parameters():
      p.copy_((0.1 if "geo_" in n else 0.2) * torch.randn(p.shape, generator=g))
  return b


def test_logit_is_content56_plus_geo8_exactly():
  """q . k / 8 over the 64 channels = (LN_56 + RoPE content) . / 8 + (W_q g + b_q) . (W_k g) / 8, the reserved channels exactly
  qg / kg (independent of the position); the attention through segment_attention (head dim 64) = a dense explicit softmax over
  content + geo logits."""
  b = block_pair()
  t = 36
  h = torch.randn(4, t, 128)
  g = torch.randn(t, 132)
  cos, sin = rope_cos_sin(6, 64)
  q, k, v = b.qkv(h, cos, sin)
  assert q.shape[-1] == 64 and (q[..., CH] == 0).all() and (k[..., CH] == 0).all()
  qg, kg = b.geo_qk(g)
  qr, kr = gd.geo_reserve(q, k, qg, kg)
  assert torch.equal(qr[..., CH], qg) and torch.equal(kr[..., CH], kg)
  assert torch.equal(qr[..., CONTENT], q[..., CONTENT]) and torch.equal(kr[..., CONTENT], k[..., CONTENT])
  # the content: LayerNorm over the 56 content channels (their affine entries), then RoPE on the full layout
  raw = gd._bmm(h, b.qkv_w).reshape(4, t, 3, 2, 64)[:, :, 0]
  ln = torch.nn.functional.layer_norm(raw[..., CONTENT], (56,)) * b.q_norm_w[:, None, None, CONTENT] + b.q_norm_b[:, None, None, CONTENT]
  full = torch.zeros(4, t, 2, 64)
  full[..., CONTENT] = ln
  torch.testing.assert_close(q, apply_rope(full, cos, sin), atol=1e-5, rtol=1e-5)
  # the logits
  lg = torch.einsum("kthd,jshd->kjhts", qr, kr) / 8
  content = torch.einsum("kthd,jshd->kjhts", q[..., CONTENT], k[..., CONTENT]) / 8
  geo = torch.einsum("kthd,jshd->kjhts", qg, kg) / 8
  torch.testing.assert_close(lg, content + geo, atol=1e-4, rtol=1e-4)   # (fp32 summation order only)
  # position independence: other positions (a shifted RoPE table) leave the reserved channels as they are
  cos2, sin2 = cos.roll(5, 0), sin.roll(5, 0)
  q2, k2, _ = b.qkv(h, cos2, sin2)
  q2r, k2r = gd.geo_reserve(q2, k2, qg, kg)
  assert torch.equal(q2r[..., CH], qr[..., CH]) and torch.equal(k2r[..., CH], kr[..., CH])
  # through the segment attention (head dim 64, the default scale 1 / 8) = the dense reference softmax(content + geo) v
  qj, kj, vj = (z.transpose(0, 1).reshape(t * 4, 2, 64) for z in (qr, kr, v))
  cu = torch.tensor([0, 72, 144], dtype=torch.int32)
  out = gd.segment_attention(qj, kj, vj, cu, 72)
  ref = []
  for a, e in ((0, 72), (72, 144)):
    qc, kc = qj[a:e][..., CONTENT], kj[a:e][..., CONTENT]
    qgj, kgj = qj[a:e][..., CH], kj[a:e][..., CH]
    att = (torch.einsum("shd,thd->hst", qc, kc) + torch.einsum("shd,thd->hst", qgj, kgj)) / 8
    ref.append(torch.einsum("hst,thd->shd", att.softmax(-1), vj[a:e]))
  torch.testing.assert_close(out, torch.cat(ref), atol=1e-5, rtol=1e-5)


def test_block_forward_uses_head_dim_64(monkeypatch):
  """The block's attention calls: head dim 64 only (no 72-wide augmented heads), the geometry not appended."""
  b = block_pair()
  seen = []
  real = gd.segment_attention
  monkeypatch.setattr(gd, "segment_attention", lambda q, k, v, *a, **kw: seen.append((q.shape[-1], kw)) or real(q, k, v, *a, **kw))
  monkeypatch.setattr(gd, "geo_segment_attention", lambda *a, **k: (_ for _ in ()).throw(AssertionError("concat path")))
  t = 20
  x = torch.randn(4, t, 128)
  cos, sin = rope_cos_sin(6, 64)
  adaln = torch.zeros(4, 2, 6, 128)
  seg = torch.cat([torch.zeros(10, dtype=torch.long), torch.ones(10, dtype=torch.long)])
  cu = torch.tensor([0, 40, 80], dtype=torch.int32)
  out = b(x, cos[:t], sin[:t], adaln, seg, cu, 40, geo=torch.randn(t, 132))
  assert torch.isfinite(out).all() and seen and all(s == (64, {}) for s in seen)


def heads(kw, ga, seed=0):
  torch.manual_seed(seed)
  return gd.SplitBranchHead(FEAT, L, patch_size=PS, **SPL, **kw, geo_desc=ga)


@pytest.mark.parametrize("kw", LAYOUTS, ids=["joint", "fact", "shared", "merged"])
def test_heads(kw):
  """At init the descriptor has no effect (W_q, b_q zero) and the q side gets a gradient; trained, the output depends on it; the
  parameters are concat's (same names, shapes, init)."""
  geo = randomize_(heads(kw, RES)).eval()
  cat = heads(kw, {**RES, "mode": "concat"})
  sr, sc = heads(kw, RES).state_dict(), cat.state_dict()
  assert set(sr) == set(sc) and all(torch.equal(v, sc[n]) for n, v in sr.items())
  feats, x_net, t = inputs(None, 4)
  xyz, hit, K = scene()
  gp = gdesc.descriptor(xyz, hit, K, PS, "ffill", 0, "pointnet", lazy=True)
  pack = gd.PackIndex(gd.token_keep(hit, PS, "empty"))
  with torch.no_grad():
    assert torch.equal(geo(feats, x_net, t, pack, geo=gp), geo(feats, x_net, t, pack, geo=gp[[1, 0, 3, 2]]))
  geo.train()
  geo(feats, x_net, t, pack, geo=gp).square().sum().backward()
  blocks = list(geo.blocks) + list(getattr(geo, "mid_blocks", []))
  assert all(b.geo_q_w.grad.abs().sum() > 0 for b in blocks if hasattr(b, "geo_q_w"))
  assert geo.geo_net.mlp[0].weight.grad is None or torch.isfinite(geo.geo_net.mlp[0].weight.grad).all()
  # the reserved q / k columns of qkv_w and the reserved QK-norm entries are unused (zero gradient)
  for b in blocks:
    d = b.qkv_w.shape[1]
    cols = torch.tensor([s * d + hh * 64 + c for s in (0, 1) for hh in range(d // 64) for c in CH])
    assert (b.qkv_w.grad[:, :, cols] == 0).all() and (b.q_norm_w.grad[:, CH] == 0).all()
  randomize_(geo, seed=5, geo_q=True)
  with torch.no_grad():
    a = geo(feats, x_net, t, pack, geo=gp)
    assert torch.isfinite(a).all() and rel(a, geo(feats, x_net, t, pack, geo=gp[[1, 0, 3, 2]])) > 1e-4


def test_blocks_subset():
  """Only the geometry blocks reserve channels; the others keep 64 content channels."""
  kw = LAYOUTS[3]
  geo = heads(kw, {**RES, "blocks": "mid"})
  allb = list(geo.blocks) + list(geo.mid_blocks)
  assert [getattr(b, "geo_mode", None) for b in allb] == [None, None, "reserve", "reserve"]
  h = torch.randn(4, 9, allb[0].qkv_w.shape[1])
  cos, sin = rope_cos_sin(6, 64)
  q, _, _ = allb[0].qkv(h, cos[:9], sin[:9])
  assert (q[..., CH] != 0).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("kw", [LAYOUTS[0], LAYOUTS[3]], ids=["joint", "merged"])
def test_cuda_bf16_varlen_head_dim_64(kw, monkeypatch):
  geo = randomize_(heads(kw, RES), seed=5, geo_q=True).eval()
  feats, x_net, t = inputs(None, 4)
  xyz, hit, K = scene()
  pack = gd.PackIndex(gd.token_keep(hit, PS, "empty"))
  with torch.no_grad():
    ref = geo(feats, x_net, t, pack, geo=gdesc.descriptor(xyz, hit, K, PS, "ffill", 0, "pointnet", lazy=True))
    geo = geo.cuda()
    from torch.nn.attention import varlen
    seen = []
    real = varlen.varlen_attn
    monkeypatch.setattr(varlen, "varlen_attn", lambda q, *a, **k: seen.append(q.shape[-1]) or real(q, *a, **k))
    pc = gd.PackIndex(gd.token_keep(hit.cuda(), PS, "empty"))
    with torch.autocast("cuda", dtype=torch.bfloat16):
      out = geo(feats.cuda(), x_net.cuda(), t.cuda(), pc,
                geo=gdesc.descriptor(xyz.cuda(), hit.cuda(), K.cuda(), PS, "ffill", 0, "pointnet", lazy=True))
  assert seen and set(seen) == {64}
  assert torch.isfinite(out).all() and rel(out.float().cpu(), ref) < 3e-2
