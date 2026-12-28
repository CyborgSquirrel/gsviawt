"""diffusion.geo_desc: the per-token geometry descriptor (geo_desc.py: plane -> planarity 1, line -> linearity 1, the normal's sign and
tilts, the degenerate rule, the forward fill, the normalization) and its q / k channels in the attention (GeoProj / SplitBlock):
off = no parameter, the head's call and the model bit for bit as before; on at init = the baseline's output (to rounding), the
q side gets a gradient, trained the output depends on the descriptors; the packed trunk matches a key-masked dense reference
WITH the channels (the descriptor follows its token); the split head and the hybrids (mid shared | merged; joint / branch / patch
blocks); the model computes the descriptors from the batch and gives them to every head call."""
import math

import pytest
import torch
import torch.nn.functional as F

import geo_desc as gdesc
import gs_diffusion as gd
from gs_decoder import apply_rope
from tests.test_cond_dropout import model_cfg, stats
from tests.test_token_drop import FEAT, GRID, L, P, PS, _masked_sdpa, hit_masks, inputs, rel

H = GRID * PS
GEO = {"enabled": True, "source": "hits", "min_hits": 3, "dim": 8, "heads": "all"}


@pytest.fixture(autouse=True)
def no_tf32():
  saved = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
  torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
  yield
  torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


# ---------------------------------------------------------------- the descriptor

PATCH = 14
FX = 500.0


def K_(fx=FX, c=PATCH / 2):
  return torch.tensor([[fx, 0.0, c], [0.0, fx, c], [0.0, 0.0, 1.0]])


def one_patch(points, mask=None):
  """A single (1, 1, 14, 14) token from (14, 14, 3) points: xyz_cam (1, 1, 14, 14, 3), hit."""
  hit = torch.ones(PATCH, PATCH, dtype=torch.bool) if mask is None else mask
  xyz = torch.where(hit[..., None], points, float("nan"))
  return xyz[None, None], hit[None, None]


def rays(fx=FX, c=PATCH / 2):
  v, u = torch.meshgrid(torch.arange(PATCH) + 0.5, torch.arange(PATCH) + 0.5, indexing="ij")
  return torch.stack([(u - c) / fx, (v - c) / fx, torch.ones_like(u)], -1)       # (14, 14, 3), unit depth


def plane_points(normal, d=2.0):
  """The pixels' rays hitting the plane n . x = n . (0, 0, d)."""
  n = torch.tensor(normal, dtype=torch.float32)
  n = n / n.norm()
  r = rays()
  return r * ((n * torch.tensor([0, 0, d])).sum() / (r * n).sum(-1))[..., None]


def desc(xyz, hit, source="hits", min_hits=8):
  return gdesc.raw_descriptor(xyz, hit, K_()[None], PATCH, source, min_hits)[0, 0, 0]


F_ = {n: i for i, n in enumerate(gdesc.GEO_FEATURES)}


def test_fronto_parallel_plane():
  d = desc(*one_patch(plane_points((0, 0, 1))))
  assert d[F_["planarity"]] > 0.99 and d[F_["linearity"]] < 0.01 and d[F_["scattering"]] < 1e-4 and d[F_["curvature"]] < 1e-4
  assert abs(d[F_["tilt_view"]] - 1) < 1e-3 and d[F_["tilt_up"]] < 1e-3
  assert abs(d[F_["extent"]] - math.sqrt((PATCH ** 2 - 1) / 12) / PATCH) < 1e-3   # a 14-sample grid's std over the footprint
  assert d[F_["hit_frac"]] == 1 and d[F_["fill_frac"]] == 0 and d[F_["valid"]] == 1


def test_tilted_plane_normal_and_sign():
  n = torch.tensor([0.0, -1.0, -1.0]) / math.sqrt(2)                            # facing the camera, tilted 45 deg toward camera-up
  d = desc(*one_patch(plane_points(tuple(n.tolist()))))
  assert d[F_["scattering"]] < 1e-4                                              # flat
  assert abs(d[F_["tilt_up"]] - abs(n[1])) < 0.02
  c = plane_points(tuple(n.tolist())).reshape(-1, 3).mean(0)
  assert abs(d[F_["tilt_view"]] - abs((n * c / c.norm()).sum())) < 0.02
  # the same plane with the opposite normal: the same descriptor (the sign is disambiguated toward the camera)
  d2 = desc(*one_patch(plane_points(tuple((-n).tolist()))))
  torch.testing.assert_close(d, d2, atol=1e-4, rtol=0)


def test_line_and_blob():
  pts = plane_points((0, 0, 1))
  line = torch.zeros(PATCH, PATCH, dtype=torch.bool)
  line[7] = True                                                                 # one pixel row: a line of 14 points
  d = desc(*one_patch(pts, line))
  assert d[F_["linearity"]] > 0.99 and d[F_["planarity"]] < 0.01 and d[F_["valid"]] == 1
  assert abs(d[F_["hit_frac"]] - 14 / 196) < 1e-6
  g = torch.Generator().manual_seed(0)
  blob = torch.randn(PATCH, PATCH, 3, generator=g) * 0.01 + torch.tensor([0, 0, 2.0])
  d = desc(*one_patch(blob))
  assert d[F_["scattering"]] > 0.5 and d[F_["curvature"]] > 0.2                 # isotropic: all eigenvalues alike


def test_degenerate_tokens():
  pts = plane_points((0, 0, 1))
  for n, min_hits, valid in ((2, 3, 0), (5, 8, 0), (8, 8, 1), (3, 3, 1)):
    m = torch.zeros(PATCH, PATCH, dtype=torch.bool)
    m.view(-1)[torch.randperm(PATCH * PATCH, generator=torch.Generator().manual_seed(n))[:n]] = True
    d = desc(*one_patch(pts, m), min_hits=min_hits)
    assert d[F_["valid"]] == valid and torch.isfinite(d).all()
    if not valid:
      assert (d[:gdesc.N_SHAPE] == 0).all() and abs(d[F_["hit_frac"]] - n / 196) < 1e-6
  empty = desc(*one_patch(pts, torch.zeros(PATCH, PATCH, dtype=torch.bool)))
  assert (empty == 0).all()
  # normalized: a degenerate token's shape features 0 (the mean), valid stays 0 / 1
  mean, std = gdesc.stats_of("hits")
  raw = torch.stack([desc(*one_patch(pts)), desc(*one_patch(pts, torch.eye(PATCH, dtype=torch.bool) & False))])
  z = gdesc.normalize_descriptor(raw, mean, std)
  assert (z[1, :gdesc.N_SHAPE] == 0).all() and z[0, -1] == 1 and z[1, -1] == 0
  torch.testing.assert_close(z[0, :gdesc.N_SHAPE], (raw[0, :gdesc.N_SHAPE] - mean[:gdesc.N_SHAPE]) / std[:gdesc.N_SHAPE])


def test_forward_fill_rule():
  """A pixel without a hit at layer l takes its layer l - 1 point (recursively); no layer-0 hit: empty everywhere; layer 0 as is."""
  g = torch.Generator().manual_seed(1)
  depth = torch.randint(0, 4, (2, 3), generator=g)                               # hits per pixel (nested, as depth peels are)
  hit = torch.arange(4)[:, None, None] < depth[None]                             # (L=4, 2, 3)
  xyz = torch.where(hit[..., None], torch.randn(4, 2, 3, 3, generator=g), float("nan"))
  ff, have = gdesc.forward_fill(xyz, hit)
  for y in range(2):
    for x in range(3):
      n = int(depth[y, x])
      for l in range(4):
        if n == 0:
          assert not have[l, y, x] and torch.isnan(ff[l, y, x]).all()
        else:
          assert have[l, y, x] and torch.equal(ff[l, y, x], xyz[min(l, n - 1), y, x])
  assert torch.equal(have, hit[:1].expand_as(hit))                                # every layer: layer 0's pixels (WT's masks)


def test_ffill_descriptor():
  """ffill: layer 0 identical to hits; a deep token with few real hits gets the occluders' copies: fill_frac, valid."""
  pts = plane_points((0, 0, 1))
  xyz = torch.full((1, 2, PATCH, PATCH, 3), float("nan"))
  hit = torch.zeros(1, 2, PATCH, PATCH, dtype=torch.bool)
  xyz[0, 0], hit[0, 0] = pts, True
  hit[0, 1, 3, 3:7] = True                                                       # 4 real layer-1 hits, 1 m behind
  xyz[0, 1, 3, 3:7] = pts[3, 3:7] * 1.5
  a = gdesc.raw_descriptor(xyz, hit, K_()[None], PATCH, "hits", 8)[0]
  b = gdesc.raw_descriptor(xyz, hit, K_()[None], PATCH, "ffill", 8)[0]
  assert torch.equal(a[0], b[0])
  assert a[1, 0, F_["valid"]] == 0 and b[1, 0, F_["valid"]] == 1
  assert abs(b[1, 0, F_["hit_frac"]] - 4 / 196) < 1e-6 and abs(b[1, 0, F_["fill_frac"]] - 192 / 196) < 1e-6


def test_token_order_matches_the_heads():
  """The descriptor's P axis is the tokens' (h w) order: a hit at slot (y, x) lands in patch (y // ps) * grid + x // ps."""
  xyz = torch.full((1, 1, H, H, 3), float("nan"))
  hit = torch.zeros(1, 1, H, H, dtype=torch.bool)
  hit[0, 0, 7, 4] = True
  xyz[0, 0, 7, 4] = torch.tensor([0.0, 0.0, 2.0])
  d = gdesc.raw_descriptor(xyz, hit, K_()[None], PS, "hits", 3)[0, 0]
  assert torch.nonzero(d[:, F_["hit_frac"]]).flatten().tolist() == [3 * GRID + 2]
  assert torch.equal(gd.token_keep(hit, PS, "empty")[0, 0].nonzero().flatten(), torch.tensor([3 * GRID + 2]))


def test_normalize_geo_desc():
  assert gdesc.normalize_geo_desc(None) == {"enabled": False, "kind": "hand", "source": "hits", "min_hits": 8, "dim": 8, "heads": "all"}
  assert gdesc.normalize_geo_desc({"enabled": True, "heads": 4})["heads"] == 4
  for bad in ({"kind": "mlp"}, {"source": "dense"}, {"min_hits": 2}, {"dim": 0}, {"heads": 0}, {"size": 3}):
    with pytest.raises(ValueError):
      gdesc.normalize_geo_desc(bad)
  for src in gdesc.GEO_SOURCES:
    mean, std = gdesc.stats_of(src)
    assert mean.shape == std.shape == (gdesc.GEO_DIM,) and (std > 0).all() and mean[-1] == 0 and std[-1] == 1


# ---------------------------------------------------------------- the attention channels: trunk

def scene(b=4, seed=0):
  """(xyz_cam (B, L, H, W, 3), hit (B, L, H, W), K (B, 3, 3)) with hit_masks' structure and random depths."""
  hit = hit_masks(seed)[:b]
  g = torch.Generator().manual_seed(seed + 5)
  v, u = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(H) + 0.5, indexing="ij")
  z = 1.5 + torch.rand(b, L, H, H, generator=g) + torch.arange(L)[None, :, None, None] * 0.3
  K = torch.tensor([[20.0, 0, H / 2], [0, 20.0, H / 2], [0, 0, 1]]).expand(b, 3, 3)
  xyz = torch.stack([(u - H / 2) / 20 * z, (v - H / 2) / 20 * z, z], -1)
  return torch.where(hit[..., None], xyz, float("nan")), hit, K


def geo_of(b=4, seed=0):
  xyz, hit, K = scene(b, seed)
  return gdesc.descriptor(xyz, hit, K, PS, "hits", 3), hit


def randomize_(head, seed=3, geo_q=False):
  g = torch.Generator().manual_seed(seed)
  with torch.no_grad():
    for n, p in head.named_parameters():
      if "geo_" not in n or geo_q:
        p.copy_((1.0 if "geo_" in n else 0.05) * torch.randn(p.shape, generator=g))
    for n, p in head.named_parameters():
      if n.endswith(("ls1", "ls2")):
        p.fill_(1.0)
  return head


def trunk_heads(attention="global", seed=0, **gkw):
  torch.manual_seed(seed)
  base = randomize_(gd.DiffusionHead(FEAT, L, patch_size=PS, attention=attention)).eval()
  torch.manual_seed(seed)
  geo = gd.DiffusionHead(FEAT, L, patch_size=PS, attention=attention, geo_desc={**GEO, **gkw}).eval()
  missing, unexpected = geo.load_state_dict(base.state_dict(), strict=False)
  assert not unexpected and missing and all(".geo_proj." in k for k in missing)
  return base, geo


def test_off_has_no_parameters_and_refuses_geo():
  plain = gd.DiffusionHead(FEAT, L, patch_size=PS)
  off = gd.DiffusionHead(FEAT, L, patch_size=PS, geo_desc={"enabled": False, "dim": 16})
  assert set(plain.state_dict()) == set(off.state_dict()) and not off.geo_desc
  feats, x_net, t = inputs(plain, 2)
  with pytest.raises(ValueError, match="geo"):
    off(feats, x_net, t, geo=torch.zeros(2, L, P, gdesc.GEO_DIM))
  on = gd.DiffusionHead(FEAT, L, patch_size=PS, geo_desc=GEO)
  with pytest.raises(ValueError, match="geo"):
    on(feats, x_net, t)


def test_parameters_init_and_rng():
  torch.manual_seed(7)
  a = gd.DiffusionHead(FEAT, L, patch_size=PS, num_blocks=3)
  after_a = torch.rand(3)
  torch.manual_seed(7)
  b = gd.DiffusionHead(FEAT, L, patch_size=PS, num_blocks=3, geo_desc={**GEO, "heads": 1})
  after_b = torch.rand(3)
  sb = b.state_dict()
  assert all(torch.equal(v, sb[k]) for k, v in a.state_dict().items()) and torch.equal(after_a, after_b)
  new = {k: v for k, v in sb.items() if k not in a.state_dict()}
  assert set(new) == {f"trunk.blocks.{i}.geo_proj.{w}" for i in range(3) for w in ("q.weight", "q.bias", "k.weight")}
  for blk in b.trunk.blocks:
    assert blk.geo_proj.q.weight.shape == (8, gdesc.GEO_DIM) and (blk.geo_proj.q.weight == 0).all() and (blk.geo_proj.q.bias == 0).all()
    assert blk.geo_proj.k.weight.abs().sum() > 0
  # the runs' size (conf/train_gs.yaml): D 1024, 16 heads, dim 8: per block 2 * 10 * 128 + 128
  assert sum(p.numel() for p in gd.GeoProj(gdesc.GEO_DIM, 16, 8, 16).parameters()) == 2688


@pytest.mark.parametrize("attention", ["global", "frame_ray_global"])
@pytest.mark.parametrize("packed", [False, True])
def test_on_at_init_is_the_baseline(attention, packed):
  base, geo = trunk_heads(attention)
  feats, x_net, t = inputs(base, 4)
  g, hit = geo_of()
  pack = gd.PackIndex(gd.token_keep(hit, PS, "empty")) if packed else None
  with torch.no_grad():
    a = base(feats, x_net, t, pack) if packed else base(feats, x_net, t)
    b = geo(feats, x_net, t, pack, geo=g)
  assert rel(b, a) < 1e-6


def test_gradient_and_dependence():
  _, geo = trunk_heads("global")
  feats, x_net, t = inputs(geo, 4)
  g, hit = geo_of()
  pack = gd.PackIndex(gd.token_keep(hit, PS, "empty"))
  geo.train()
  out = geo(feats, x_net, t, pack, geo=g)
  out.square().sum().backward()
  for blk in geo.trunk.blocks:
    assert blk.geo_proj.q.weight.grad.abs().sum() > 0                            # the zero q side learns
    assert blk.geo_proj.k.weight.grad.abs().sum() == 0                           # (its gradient is through q, 0 at init)
  randomize_(geo, seed=5, geo_q=True)
  with torch.no_grad():
    a = geo(feats, x_net, t, pack, geo=g)
    b = geo(feats, x_net, t, pack, geo=g.flip(0))
  assert torch.isfinite(a).all() and rel(a, b) > 1e-3
  geo.zero_grad()
  out = geo(feats, x_net, t, pack, geo=g)
  out.square().sum().backward()
  assert all(torch.isfinite(p.grad).all() for p in geo.parameters() if p.grad is not None)


def _ref_global_block(blk, x, cos, sin, adaln, keep, g):
  """One global block, dense, the dropped tokens masked as keys, the geo channels appended after RoPE (scale hd ** -0.5)."""
  b, l, p, d = x.shape
  hd = d // blk.num_heads
  mod = (blk.modulation + adaln.float()).unbind(2)
  shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = (m[:, :, None, :] for m in mod)
  h = (blk.norm1(x).float() * (1 + scale_a) + shift_a).reshape(b, l * p, d)
  q, k, v = blk.qkv(h).reshape(b, l * p, 3, blk.num_heads, hd).unbind(2)
  q, k = blk.q_norm(q), blk.k_norm(k)
  q, k = apply_rope(q, cos.repeat(l, 1), sin.repeat(l, 1)), apply_rope(k, cos.repeat(l, 1), sin.repeat(l, 1))
  qg, kg = blk.geo_proj(g.reshape(b, l * p, -1))
  q, k = torch.cat([q, qg], -1), torch.cat([k, kg], -1)
  m = keep.reshape(b, l * p)[:, None, None, :] | torch.eye(l * p, dtype=torch.bool)[None, None]
  att = (torch.einsum("bshd,bthd->bhst", q, k) * hd ** -0.5).masked_fill(~m, float("-inf"))
  y = torch.einsum("bhst,bthd->bshd", att.softmax(-1), v).reshape(b, l, p, d)
  x = x + blk.ls1 * blk.proj(y) * gate_a
  h = blk.norm2(x).float() * (1 + scale_m) + shift_m
  return x + blk.ls2 * blk.mlp(h) * gate_m


def test_packed_matches_key_masked_dense():
  """The packed (varlen-style, per-sample segments) trunk with the channels = a dense reference with the dropped tokens masked as
  keys: each row's descriptor is its own token's."""
  _, geo = trunk_heads("global")
  randomize_(geo, seed=5, geo_q=True)
  tr = geo.trunk
  g, hit = geo_of()
  keep = gd.token_keep(hit, PS, "empty")
  pi = gd.PackIndex(keep)
  gen = torch.Generator().manual_seed(9)
  x = torch.randn(4, L, P, geo.dim, generator=gen)
  t = torch.rand(4, L, generator=gen)
  with torch.no_grad():
    adaln = geo.adaln(t)
    rows = tr.forward_packed(pi.gather(x), adaln, pi, geo=pi.gather(g))
    cos, sin = tr._rope_tables(GRID, x.device)
    films = tr._films(L, x.device, lambda v: v[None, :, None])
    ref, am = x, adaln.mean(1, keepdim=True)
    for blk, cond, gb in zip(tr.blocks, tr.cond, films):
      if gb is not None:
        ref = ref * (1 + gb[0]) + gb[1]
      ref = _ref_global_block(blk, ref, cos, sin, adaln if cond == "frame" else am, keep, g)
    assert rel(rows, ref[keep]) < 1e-5
    # the dropped tokens' descriptors are never read; a kept token's is
    g2 = g.clone()
    g2[~keep] = 7.0
    assert torch.equal(tr.forward_packed(pi.gather(x), adaln, pi, geo=pi.gather(g2)), rows)
    g2[keep.nonzero()[0].tolist()] += 1.0
    assert not torch.equal(tr.forward_packed(pi.gather(x), adaln, pi, geo=pi.gather(g2)), rows)


def test_heads_subset():
  _, geo = trunk_heads("global", heads=1)
  blk = geo.trunk.blocks[0]
  qg, kg = blk.geo_proj(torch.randn(5, gdesc.GEO_DIM))
  assert qg.shape == (5, blk.num_heads, 8) and (kg[:, 1:] == 0).all() and (kg[:, 0] != 0).any()


# ---------------------------------------------------------------- split / hybrid heads

SPL = dict(dim=64, num_blocks=4, image_dim=16)


def split_pair(seed=0, **kw):
  torch.manual_seed(seed)
  base = randomize_(gd.SplitBranchHead(FEAT, L, patch_size=PS, **SPL, **kw)).eval()
  torch.manual_seed(seed)
  geo = gd.SplitBranchHead(FEAT, L, patch_size=PS, **SPL, **kw, geo_desc=GEO).eval()
  missing, unexpected = geo.load_state_dict(base.state_dict(), strict=False)
  assert not unexpected and missing and all(".geo_" in k for k in missing)
  return base, geo


LAYOUTS = [{}, {"attn_pattern": "fact"}, {"mid": "shared", "in_blocks": 1, "mid_blocks": 2, "out_blocks": 1},
           {"mid": "merged", "in_blocks": 1, "mid_blocks": 2, "mid_dim": 128, "out_blocks": 1}]


@pytest.mark.parametrize("kw", LAYOUTS, ids=["joint", "fact", "shared", "merged"])
def test_split_init_baseline_gradient_dependence(kw):
  base, geo = split_pair(**kw)
  n_blocks = len(geo.blocks) + len(getattr(geo, "mid_blocks", []))
  assert sum(1 for k in geo.state_dict() if k.endswith("geo_q_w")) == n_blocks
  feats, x_net, t = inputs(None, 4)
  g, hit = geo_of()
  pack = gd.PackIndex(gd.token_keep(hit, PS, "empty"))
  with torch.no_grad():
    assert rel(geo(feats, x_net, t, pack, geo=g), base(feats, x_net, t, pack)) < 1e-6
  geo.train()
  out, br = geo(feats, x_net, t, pack, geo=g, branches=True)
  br.square().sum().backward()
  for blk in list(geo.blocks) + list(getattr(geo, "mid_blocks", [])):
    assert blk.geo_q_w.grad.abs().sum() > 0 and torch.isfinite(blk.geo_q_w.grad).all()
  randomize_(geo, seed=5, geo_q=True)
  with torch.no_grad():
    a = geo(feats, x_net, t, pack, geo=g)
    g2 = g.clone()
    g2.view(-1, gdesc.GEO_DIM)[pack.flat[0]] += 1.0                                # one kept token's descriptor changed
    b = geo(feats, x_net, t, pack, geo=g2)
  assert torch.isfinite(a).all() and rel(a, b) > 1e-4


def test_split_patch_tokens_share_the_descriptor():
  """Every branch row of a patch gets the patch's descriptor: the per-branch maps see geo_qk's (K, T) rows of the same g."""
  _, geo = split_pair()
  blk = geo.blocks[0]
  randomize_(geo, seed=5, geo_q=True)
  g = torch.randn(6, gdesc.GEO_DIM)
  qg, kg = blk.geo_qk(g)
  for j in range(geo.k):
    torch.testing.assert_close(qg[j].reshape(6, -1), g @ blk.geo_q_w[j] + blk.geo_q_b[j])
    torch.testing.assert_close(kg[j].reshape(6, -1), g @ blk.geo_k_w[j])


# ---------------------------------------------------------------- the model

def batch_of(b=4, seed=0):
  xyz, hit, K = scene(b, seed)
  return {"image": inputs(None, b, seed)[0], "source": {"hit": hit, "xyz_cam": xyz, "K_depth": K},
          "source_view": list(range(10, 10 + b))}


@pytest.mark.parametrize("split", [False, True])
def test_model_off_is_bit_identical(split):
  """A config with geo_desc off = one without the key: the same parameters, loss, gradients and sample, bit for bit."""
  extra = {"split_branches": {"enabled": True, **SPL}, "attention": "global"} if split else {}
  out = []
  threads = torch.get_num_threads()
  torch.set_num_threads(1)   # (multi-threaded CPU backward reductions are not run-to-run bit-reproducible)
  for gk in ({}, {"geo_desc": {"enabled": False, "source": "ffill", "dim": 16}}):
    torch.manual_seed(0)
    m = gd.GSDiffusionModel(model_cfg(token_drop="empty", **extra, **gk), stats())
    randomize_(m.head)
    batch = batch_of()
    image, hit, seeds, floor = m.inputs(batch, "cpu")
    assert m.geo_inputs(batch, "cpu") is None and len(m.full_inputs(batch, "cpu")) == 4
    x0_raw = torch.randn(4, gd.CHANNELS, L, H, H, generator=torch.Generator().manual_seed(2))
    torch.manual_seed(1)
    loss = m.training_loss(image, hit, x0_raw)[0]
    loss.backward()
    out.append((m.state_dict(), loss.detach(), [p.grad.clone() for p in m.head.parameters()],
                m.sample(image, hit, seeds=seeds, steps=2), m(m.full_inputs(batch, "cpu"))))
  torch.set_num_threads(threads)
  (s0, l0, g0, x0, f0), (s1, l1, g1, x1, f1) = out
  assert set(s0) == set(s1) and all(torch.equal(v, s1[k]) for k, v in s0.items())
  assert torch.equal(l0, l1) and all(torch.equal(a, b) for a, b in zip(g0, g1))
  assert all(torch.equal(x0[k], x1[k]) for k in x0) and all(torch.equal(f0[k], f1[k]) for k in f0)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("source", ["hits", "ffill"])
def test_model_passes_geo_everywhere(split, source):
  """inputs() computes the descriptors from the batch; training_loss (both loss paths), sample (plain, guided, hidden_shift),
  sample_staged, xt_probe, predict_x0 and forward all give them to the head (which refuses a call without)."""
  extra = {"split_branches": {"enabled": True, **SPL}, "attention": "global"} if split else {}
  torch.manual_seed(0)
  m = gd.GSDiffusionModel(model_cfg(token_drop="empty", geo_desc={**GEO, "source": source}, **extra), stats())
  randomize_(m.head, geo_q=True)
  batch = batch_of()
  image, hit, seeds, floor = m.inputs(batch, "cpu")
  geo = m.geo_inputs(batch, "cpu")
  xyz, _, K = scene()
  assert torch.equal(geo, gdesc.descriptor(xyz, hit, K, PS, source, 3))
  seen = []
  real = m.head.forward
  m.head.forward = lambda *a, **k: seen.append(k.get("geo")) or real(*a, **k)
  x0_raw = torch.randn(4, gd.CHANNELS, L, H, H)
  for fast in (False, True):
    m.fast_parts = fast
    loss = m.training_loss(image, hit, x0_raw, geo=geo)[0]
    assert torch.isfinite(loss)
    loss.backward()
  m.sample(image, hit, seeds=seeds, steps=2, geo=geo)
  m.sample(image, hit, seeds=seeds, steps=2, geo=geo, hidden_shift=32.0)
  if not split:
    with pytest.warns(UserWarning):
      m.sample(image, hit, seeds=seeds, steps=2, geo=geo, guidance={"scale": 2.0})
    m.sample_staged(image, hit, [[0], [1, 2, 3, 4, 5]], seeds=seeds, steps=2, geo=geo)
  m.xt_probe(image, hit, x0_raw, seeds=seeds, ts=[0.5], geo=geo)
  m.predict_x0(image, hit, torch.randn(4, L, gd.CHANNELS, H, H), torch.rand(4, L), geo=geo)
  m(m.full_inputs(batch, "cpu"))
  del m.head.forward
  assert seen and all(s is not None for s in seen)
  with pytest.raises(ValueError, match="geo"):
    m.sample(image, hit, seeds=seeds, steps=1)


def test_model_refuses_corrector():
  with pytest.raises(SystemExit, match="corrector"):
    gd.GSDiffusionModel(model_cfg(geo_desc=GEO, corrector={"enabled": True}), stats())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA: the bf16 varlen (flash) kernel")
def test_varlen_bf16_matches_fp32():
  _, geo = trunk_heads("global")
  randomize_(geo, seed=5, geo_q=True)
  geo = geo.cuda()
  feats, x_net, t = (z.cuda() for z in inputs(geo, 4))
  g, hit = geo_of()
  pack = gd.PackIndex(gd.token_keep(hit.cuda(), PS, "empty"))
  with torch.no_grad():
    ref = geo(feats, x_net, t, pack, geo=g.cuda())
    with torch.autocast("cuda", dtype=torch.bfloat16):
      out = geo(feats, x_net, t, pack, geo=g.cuda())
  assert rel(out.float(), ref) < 3e-2


# ---------------------------------------------------------------- kind pointnet

def random_patch(seed=0, n=None):
  """An anisotropic, skewed curved patch of points in front of the camera: (14, 14, 3) and a mask with n points (None: all)."""
  g = torch.Generator().manual_seed(seed)
  u, v = (torch.rand(2, PATCH, PATCH, generator=g) - 0.5) * 0.1
  u = u * 2.0 + 0.3 * u.square() * torch.sign(u).clamp_min(0)                    # elongated in u, skewed
  pts = torch.stack([u, v * 0.6, 0.4 * u.square() + 0.2 * v.square()], -1) + torch.tensor([0.05, -0.02, 2.0])
  mask = torch.ones(PATCH, PATCH, dtype=torch.bool)
  if n is not None:
    mask = torch.zeros(PATCH * PATCH, dtype=torch.bool)
    mask[torch.randperm(PATCH * PATCH, generator=g)[:n]] = True
    mask = mask.reshape(PATCH, PATCH)
  return pts, mask


def rot(axis, ang):
  a = torch.tensor(axis, dtype=torch.float32)
  a = a / a.norm()
  k = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
  return torch.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * k @ k


def canon(pts, mask, min_hits=8):
  xyz, hit = one_patch(pts, mask)
  return gdesc.canonical_points(xyz, hit, K_()[None], PATCH, "hits", min_hits)


def sorted_valid(gp):
  """The token's valid canonical points, as a sorted set (permutation-free comparison)."""
  p = gp.pts[0, 0, 0]
  p = p[p[:, 3] > 0.5, :3]
  return p[torch.argsort(p[:, 0] * 1e6 + p[:, 1] * 1e3 + p[:, 2])]


def test_canonical_points_invariance():
  pts, mask = random_patch()
  ref = sorted_valid(canon(pts, mask))
  c = pts.reshape(-1, 3).mean(0)
  cases = {"translate": pts + torch.tensor([0.07, -0.05, 0.0]),                  # lateral: the same depth, the same footprint
           "scale": pts * 1.7,                                                    # about the camera: depth and footprint scale alike
           "rotate": (pts - c) @ rot((0.3, 0.8, 0.5), 0.6).T + c}                 # about the centroid (normal still toward camera)
  for name, q in cases.items():
    torch.testing.assert_close(sorted_valid(canon(q, mask)), ref, atol=2e-4, rtol=0, msg=name)
  # the frame: z the normal (smallest spread), x the largest
  p = ref
  var = p.var(0)
  assert var[0] > var[1] > var[2]


def test_pointnet_invariance_and_permutation():
  torch.manual_seed(0)
  net = gdesc.PointNetDesc()
  pts, mask = random_patch(1, n=120)
  gp = canon(pts, mask)
  out = net(gp.pts, gp.extras)[0, 0, 0]
  assert out.shape == (gdesc.GEO_DIM_POINTNET,) and torch.isfinite(out).all()
  perm = torch.randperm(PATCH * PATCH, generator=torch.Generator().manual_seed(3))
  torch.testing.assert_close(net(gp.pts[..., perm, :], gp.extras)[0, 0, 0], out)
  c = pts[mask].mean(0)
  R = rot((0.2, -0.4, 0.9), 0.5)
  gq = canon((pts - c) @ R.T + c, mask)
  torch.testing.assert_close(net(gq.pts, gq.extras)[0, 0, 0, :gdesc.POINTNET_WIDTH], out[:gdesc.POINTNET_WIDTH], atol=2e-4, rtol=0)
  gs = canon(pts * 1.4 + torch.tensor([0.05, 0.03, 0.0]) * 1.4, mask)
  torch.testing.assert_close(net(gs.pts, gs.extras)[0, 0, 0, :gdesc.POINTNET_WIDTH], out[:gdesc.POINTNET_WIDTH], atol=2e-4, rtol=0)
  # (the extras' tilts are camera-relative by design: not invariant to a lateral move)


def test_pointnet_mask_and_degenerate():
  torch.manual_seed(0)
  net = gdesc.PointNetDesc()
  pts, mask = random_patch(2, n=50)
  gp = canon(pts, mask)
  out = net(gp.pts, gp.extras)
  # an invalid point never wins the max: huge coordinates at the invalid points change nothing
  bad = gp.pts.clone()
  inv = bad[..., 3] < 0.5
  bad[..., :3] = torch.where(inv[..., None], 1e4, bad[..., :3])
  assert torch.equal(net(bad, gp.extras), out)
  assert (gp.pts[..., 3].sum() == 50) and gp.extras[0, 0, 0, 4] == 0
  # too few points: no valid point, the learned part 0, the flag 1, the tilts 0, the hit fraction kept
  few = canon(*random_patch(2, n=5))
  assert few.pts[..., 3].sum() == 0 and few.extras[0, 0, 0, 4] == 1 and (few.extras[0, 0, 0, :2] == 0).all()
  f = net(few.pts, few.extras)[0, 0, 0]
  assert (f[:gdesc.POINTNET_WIDTH] == 0).all() and abs(f[gdesc.POINTNET_WIDTH + 2] - 5 / 196) < 1e-6
  empty = canon(pts, torch.zeros(PATCH, PATCH, dtype=torch.bool))
  assert (net(empty.pts, empty.extras) == torch.cat([torch.zeros(128), torch.tensor([0, 0, 0, 0, 1.0])])).all()


PN = {**GEO, "kind": "pointnet"}


def points_of(b=4, seed=0):
  xyz, hit, K = scene(b, seed)
  return gdesc.descriptor(xyz, hit, K, PS, "hits", 3, "pointnet"), hit


def test_pointnet_trunk_init_gradient_and_packing():
  torch.manual_seed(0)
  base = randomize_(gd.DiffusionHead(FEAT, L, patch_size=PS, attention="global")).eval()
  torch.manual_seed(0)
  geo = gd.DiffusionHead(FEAT, L, patch_size=PS, attention="global", geo_desc=PN).eval()
  missing, unexpected = geo.load_state_dict(base.state_dict(), strict=False)
  assert not unexpected and all(".geo_proj." in k or k.startswith("geo_net.") for k in missing)
  n_new = sum(p.numel() for n, p in geo.named_parameters() if "geo_" in n)
  assert n_new == 8640 + len(geo.trunk.blocks) * (2 * gdesc.GEO_DIM_POINTNET * 2 * 8 + 2 * 8)
  feats, x_net, t = inputs(base, 4)
  gp, hit = points_of()
  pack = gd.PackIndex(gd.token_keep(hit, PS, "empty"))
  with torch.no_grad():
    assert rel(geo(feats, x_net, t, pack, geo=gp), base(feats, x_net, t, pack)) < 1e-6
    # the once-per-sample embedding = the in-head one
    emb = gdesc.head_features(geo, gp, pack)
    assert torch.equal(geo(feats, x_net, t, pack, geo=emb), geo(feats, x_net, t, pack, geo=gp))
  geo.train()
  geo(feats, x_net, t, pack, geo=gp).square().sum().backward()
  assert all(b.geo_proj.q.weight.grad.abs().sum() > 0 for b in geo.trunk.blocks)
  randomize_(geo, seed=5, geo_q=True)
  geo.zero_grad()
  geo(feats, x_net, t, pack, geo=gp).square().sum().backward()
  assert geo.geo_net.mlp[0].weight.grad.abs().sum() > 0 and all(
    torch.isfinite(p.grad).all() for p in geo.parameters() if p.grad is not None)
  with torch.no_grad():
    assert rel(geo(feats, x_net, t, pack, geo=gp), geo(feats, x_net, t, pack, geo=gp[[1, 0, 3, 2]])) > 1e-4
    # the dropped tokens' points are never read
    g2 = gdesc.GeoPoints(gp.pts.clone(), gp.extras.clone())
    g2.pts[~pack.scatter(torch.ones(pack.T, dtype=torch.bool))] = 3.0
    assert torch.equal(geo(feats, x_net, t, pack, geo=g2), geo(feats, x_net, t, pack, geo=gp))


@pytest.mark.parametrize("kw", LAYOUTS, ids=["joint", "fact", "shared", "merged"])
def test_pointnet_split(kw):
  torch.manual_seed(0)
  base = randomize_(gd.SplitBranchHead(FEAT, L, patch_size=PS, **SPL, **kw)).eval()
  torch.manual_seed(0)
  geo = gd.SplitBranchHead(FEAT, L, patch_size=PS, **SPL, **kw, geo_desc=PN).eval()
  geo.load_state_dict(base.state_dict(), strict=False)
  feats, x_net, t = inputs(None, 4)
  gp, hit = points_of()
  pack = gd.PackIndex(gd.token_keep(hit, PS, "empty"))
  with torch.no_grad():
    assert rel(geo(feats, x_net, t, pack, geo=gp), base(feats, x_net, t, pack)) < 1e-6
  randomize_(geo, seed=5, geo_q=True)
  geo.train()
  out, br = geo(feats, x_net, t, pack, geo=gp, branches=True)
  br.square().sum().backward()
  assert geo.geo_net.mlp[0].weight.grad.abs().sum() > 0 and torch.isfinite(out).all()


@pytest.mark.parametrize("split", [False, True])
def test_pointnet_model_embeds_once_per_sample(split):
  extra = {"split_branches": {"enabled": True, **SPL}, "attention": "global"} if split else {}
  torch.manual_seed(0)
  m = gd.GSDiffusionModel(model_cfg(token_drop="empty", geo_desc=PN, **extra), stats())
  randomize_(m.head, geo_q=True)
  batch = batch_of()
  image, hit, seeds, floor = m.inputs(batch, "cpu")
  geo = m.geo_inputs(batch, "cpu")
  assert isinstance(geo, gdesc.GeoPoints) and geo.shape == (4, L, P, 5)
  calls = []
  real = m.head.geo_net.forward
  m.head.geo_net.forward = lambda *a, **k: calls.append(1) or real(*a, **k)
  m.sample(image, hit, seeds=seeds, steps=5, geo=geo)
  assert len(calls) == 1                                                         # once, not once per step
  m.sample(image, hit, seeds=seeds, steps=3, geo=geo, hidden_shift=32.0)
  loss = m.training_loss(image, hit, torch.randn(4, gd.CHANNELS, L, H, H), geo=geo)[0]
  loss.backward()
  assert len(calls) == 3 and m.head.geo_net.mlp[0].weight.grad is not None
  m.xt_probe(image, hit, torch.randn(4, gd.CHANNELS, L, H, H), seeds=seeds, ts=[0.5], geo=geo)
  m(m.full_inputs(batch, "cpu"))
  g = geo[:1].expand(3, *geo.shape[1:])                                          # (train_gs's / eval_diffusion's slicing)
  assert g.pts.shape[0] == 3 and torch.equal(g.pts[2], geo.pts[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA: the bf16 varlen (flash) kernel")
@pytest.mark.parametrize("kind", ["hand", "pointnet"])
@pytest.mark.parametrize("kw", [LAYOUTS[0], LAYOUTS[3]], ids=["joint", "merged"])
def test_varlen_bf16_split(kind, kw):
  torch.manual_seed(0)
  geo = gd.SplitBranchHead(FEAT, L, patch_size=PS, **SPL, **kw, geo_desc={**GEO, "kind": kind})
  randomize_(geo, seed=5, geo_q=True)
  geo = geo.cuda().eval()
  feats, x_net, t = (z.cuda() for z in inputs(None, 4))
  xyz, hit, K = (z.cuda() for z in scene())
  g = gdesc.descriptor(xyz, hit, K, PS, "hits", 3, kind)
  pack = gd.PackIndex(gd.token_keep(hit, PS, "empty"))
  with torch.no_grad():
    ref = geo(feats, x_net, t, pack, geo=g)
    with torch.autocast("cuda", dtype=torch.bfloat16):
      out = geo(feats, x_net, t, pack, geo=g)
  assert rel(out.float(), ref) < 3e-2


# ---------------------------------------------------------------- speed (bla/geo_desc/speed): exact paths and the variants

def test_speed_descriptor_rows_equal_full():
  """flat: the kept tokens' rows only = the full grid's rows gathered, bit for bit (raw_descriptor, canonical_points, both
  sources); the lazy GeoPoints reads the same numbers (rows, pts / extras, slicing / expand)."""
  xyz, hit, K = scene()
  pack = gd.PackIndex(gd.token_keep(hit, PS, "empty"))
  for source in gdesc.GEO_SOURCES:
    full = gdesc.raw_descriptor(xyz, hit, K, PS, source, 3)
    assert torch.equal(gdesc.raw_descriptor(xyz, hit, K, PS, source, 3, flat=pack.flat), pack.gather(full))
    cp = gdesc.canonical_points(xyz, hit, K, PS, source, 3)
    rows = gdesc.canonical_points(xyz, hit, K, PS, source, 3, flat=pack.flat)
    assert torch.equal(rows.pts, pack.gather(cp.pts)) and torch.equal(rows.extras, pack.gather(cp.extras))
    lz = gdesc.descriptor(xyz, hit, K, PS, source, 3, "pointnet", lazy=True)
    assert lz.shape == cp.shape
    r = lz.rows(pack.flat)
    assert torch.equal(r[0], rows.pts) and torch.equal(r[1], rows.extras)
    sub = lz[1:3].expand(2, *lz.shape[1:])
    assert torch.equal(sub.pts, cp.pts[1:3]) and torch.equal(lz.extras, cp.extras)


@pytest.mark.parametrize("split", [False, True])
def test_speed_head_rows_and_lazy_model_exact(split):
  """head_rows = pack.gather(head_features) (no scatter / gather round trip); the model's lazy geo_inputs give the training loss and
  every gradient of the eager GeoPoints bit for bit, and the same sample."""
  extra = {"split_branches": {"enabled": True, **SPL}, "attention": "global"} if split else {}
  threads = torch.get_num_threads()
  torch.set_num_threads(1)
  torch.manual_seed(0)
  m = gd.GSDiffusionModel(model_cfg(token_drop="empty", geo_desc=PN, **extra), stats())
  randomize_(m.head, geo_q=True)
  batch = batch_of()
  image, hit, seeds, floor = m.inputs(batch, "cpu")
  lazy = m.geo_inputs(batch, "cpu")
  xyz, _, K = scene()
  eager = gdesc.descriptor(xyz, hit, K, PS, "hits", 3, "pointnet")
  pack = gd.PackIndex(gd.token_keep(hit, PS, "empty"))
  with torch.no_grad():
    assert torch.equal(gdesc.head_rows(m.head, lazy, pack), pack.gather(gdesc.head_features(m.head, eager, pack)))
    assert torch.equal(gdesc.head_rows(m.head, eager, pack), gdesc.head_rows(m.head, lazy, pack))
  x0_raw = torch.randn(4, gd.CHANNELS, L, H, H, generator=torch.Generator().manual_seed(2))
  out = []
  for g in (eager, lazy):
    m.zero_grad()
    torch.manual_seed(1)
    loss = m.training_loss(image, hit, x0_raw, geo=g)[0]
    loss.backward()
    out.append((loss.detach(), [p.grad.clone() for p in m.head.parameters() if p.grad is not None],
                m.sample(image, hit, seeds=seeds, steps=2, geo=g)))
  torch.set_num_threads(threads)
  (l0, g0, s0), (l1, g1, s1) = out
  assert torch.equal(l0, l1) and len(g0) == len(g1) and all(torch.equal(a, b) for a, b in zip(g0, g1))
  assert all(torch.equal(s0[k], s1[k]) for k in s0)


def _all_heads_geo_attention(q, k, v, qg, kg, cu, mx):
  """adbd069's path: every head at hd + dim (zero channels where a head has none)."""
  hd = q.shape[-1]
  q2, k2, v2, _ = gd.geo_augment(q, k, v, qg, kg)
  return gd.segment_attention(q2, k2, v2, cu, mx, scale=hd ** -0.5)[..., :hd]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_speed_heads_subset_split_call(device):
  """heads n < all: the geometry heads at hd + dim and the others in their own call at hd = adbd069's all heads at hd + dim."""
  if device == "cuda" and not torch.cuda.is_available():
    pytest.skip("CUDA")
  g = torch.Generator().manual_seed(0)
  T, Hh, hd, n = 300, 6, 16, 2
  q, k, v = (torch.randn(T, Hh, hd, generator=g).to(device) for _ in range(3))
  qg, kg = (torch.randn(T, Hh, 8, generator=g).to(device) for _ in range(2))
  qg[:, n:] = 0
  kg[:, n:] = 0
  cu = torch.tensor([0, 120, 300], dtype=torch.int32, device=device)
  with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
    a = gd.geo_segment_attention(q, k, v, qg, kg, cu, 180, n)
    b = _all_heads_geo_attention(q, k, v, qg, kg, cu, 180)
    c = gd.geo_segment_attention(q, k, v, qg, kg, cu, 180, None)
  assert rel(a.float(), b.float()) < (1e-6 if device == "cpu" else 1e-2)
  assert torch.equal(c, b)


@pytest.mark.parametrize("kw", LAYOUTS + [None], ids=["joint", "fact", "shared", "merged", "trunk"])
def test_speed_mode_add(kw):
  """mode add: no extra head dim; both maps zero at init (= the baseline), both get a gradient, trained the output depends on
  the descriptor; dim > the head dim refused."""
  ga = {**PN, "mode": "add"}
  assert gdesc.normalize_geo_desc(ga)["mode"] == "add" and "mode" not in gdesc.normalize_geo_desc(PN)
  torch.manual_seed(0)
  if kw is None:
    base = randomize_(gd.DiffusionHead(FEAT, L, patch_size=PS, attention="frame_ray_global")).eval()
    torch.manual_seed(0)
    geo = gd.DiffusionHead(FEAT, L, patch_size=PS, attention="frame_ray_global", geo_desc=ga).eval()
  else:
    base = randomize_(gd.SplitBranchHead(FEAT, L, patch_size=PS, **SPL, **kw)).eval()
    torch.manual_seed(0)
    geo = gd.SplitBranchHead(FEAT, L, patch_size=PS, **SPL, **kw, geo_desc=ga).eval()
  geo.load_state_dict(base.state_dict(), strict=False)
  k_params = [p for n, p in geo.named_parameters() if n.endswith(("geo_k_w", "geo_proj.k.weight"))]
  assert k_params and all((p == 0).all() for p in k_params)
  feats, x_net, t = inputs(None, 4)
  gp, hit = points_of()
  pack = gd.PackIndex(gd.token_keep(hit, PS, "empty"))
  with torch.no_grad():
    assert rel(geo(feats, x_net, t, pack, geo=gp), base(feats, x_net, t, pack)) < 1e-6
  geo.train()
  geo(feats, x_net, t, pack, geo=gp).square().sum().backward()
  q_params = [p for n, p in geo.named_parameters() if n.endswith(("geo_q_w", "geo_proj.q.weight"))]
  assert all(p.grad.abs().sum() > 0 for p in q_params + k_params)
  randomize_(geo, seed=5, geo_q=True)
  with torch.no_grad():
    assert rel(geo(feats, x_net, t, pack, geo=gp), geo(feats, x_net, t, pack, geo=gp[[1, 0, 3, 2]])) > 1e-4
  with pytest.raises(ValueError, match="head dim"):
    gd.geo_add(torch.zeros(2, 1, 4), torch.zeros(2, 1, 4), torch.zeros(2, 1, 8), torch.zeros(2, 1, 8))


def test_speed_blocks_subset():
  """blocks: mid / branch / a list: only those blocks have (and read) the channels; at init the baseline; refused without a middle."""
  kw = LAYOUTS[3]
  for blocks, want in (("mid", [False, False, True, True]), ("branch", [True, True, False, False]), ([0, 3], [True, False, False, True])):
    g = {**PN, "blocks": blocks}
    assert gdesc.normalize_geo_desc(g)["blocks"] == blocks
    torch.manual_seed(0)
    base = randomize_(gd.SplitBranchHead(FEAT, L, patch_size=PS, **SPL, **kw)).eval()
    torch.manual_seed(0)
    geo = gd.SplitBranchHead(FEAT, L, patch_size=PS, **SPL, **kw, geo_desc=g).eval()
    geo.load_state_dict(base.state_dict(), strict=False)
    assert [hasattr(b, "geo_ch") for b in list(geo.blocks) + list(geo.mid_blocks)] == want
    feats, x_net, t = inputs(None, 4)
    gp, hit = points_of()
    pack = gd.PackIndex(gd.token_keep(hit, PS, "empty"))
    with torch.no_grad():
      assert rel(geo(feats, x_net, t, pack, geo=gp), base(feats, x_net, t, pack)) < 1e-6
    randomize_(geo, seed=5, geo_q=True)
    with torch.no_grad():
      assert rel(geo(feats, x_net, t, pack, geo=gp), geo(feats, x_net, t, pack, geo=gp[[1, 0, 3, 2]])) > 1e-4
  trunk = gd.DiffusionHead(FEAT, L, patch_size=PS, num_blocks=3, geo_desc={**GEO, "blocks": [1]})
  assert [hasattr(b, "geo_proj") for b in trunk.trunk.blocks] == [False, True, False]
  feats, x_net, t = inputs(trunk, 4)
  g, hit = geo_of()
  assert torch.isfinite(trunk(feats, x_net, t, gd.PackIndex(gd.token_keep(hit, PS, "empty")), geo=g)).all()
  for bad in ({"blocks": "mid"}, {"blocks": [7]}):
    with pytest.raises(ValueError):
      gd.DiffusionHead(FEAT, L, patch_size=PS, num_blocks=3, geo_desc={**GEO, **bad})
  for bad in ({"mode": "mul"}, {"blocks": "first"}, {"blocks": []}, {"blocks": [-1]}):
    with pytest.raises(ValueError):
      gdesc.normalize_geo_desc(bad)


# ---------------------------------------------------------------- inject residual / both

@pytest.mark.parametrize("inject", ["residual", "both"])
@pytest.mark.parametrize("kw", LAYOUTS + [None], ids=["joint", "fact", "shared", "merged", "trunk"])
def test_inject_residual(kw, inject):
  """inject residual: a zero-initialized per-block (per-branch) Linear(G, width) added before each block's norm -- at init the
  baseline, its gradient nonzero, trained the output depends on the descriptor; no q / k maps (both: also the q / k channels, whose
  init is qk's); the descriptor embedded once per forward."""
  ga = {**PN, "inject": inject}
  torch.manual_seed(0)
  if kw is None:
    mk = lambda **g: gd.DiffusionHead(FEAT, L, patch_size=PS, attention="frame_ray_global", **g)
  else:
    mk = lambda **g: gd.SplitBranchHead(FEAT, L, patch_size=PS, **SPL, **kw, **g)
  base = randomize_(mk()).eval()
  torch.manual_seed(0)
  geo = mk(geo_desc=ga).eval()
  torch.manual_seed(0)
  qk = mk(geo_desc=PN)
  geo.load_state_dict(base.state_dict(), strict=False)
  res = {n: p for n, p in geo.named_parameters() if "geo_res" in n}
  blocks = list(geo.trunk.blocks) if kw is None else list(geo.blocks) + list(getattr(geo, "mid_blocks", []))
  assert len(res) == 2 * len(blocks) and all((p == 0).all() for p in res.values())
  widths = {p.shape[-1] for n, p in res.items() if n.endswith(("geo_res.bias", "geo_res_b"))}
  want = ({geo.trunk.blocks[0].proj.out_features} if kw is None else
          ({SPL["dim"], kw["mid_dim"]} if kw.get("mid") == "merged" else {SPL["dim"]}))
  assert widths == want
  qkn = {n for n in geo.state_dict() if "geo_" in n and "geo_res" not in n and not n.startswith("geo_net")}
  assert (qkn == {n for n in qk.state_dict() if "geo_" in n and not n.startswith("geo_net")}) == (inject == "both")
  if inject == "residual":
    assert not qkn
  else:   # both: the q / k maps' init is qk's
    sq = qk.state_dict()
    assert all(torch.equal(geo.state_dict()[n], sq[n]) for n in qkn)
  feats, x_net, t = inputs(None, 4)
  gp, hit = points_of()
  pack = gd.PackIndex(gd.token_keep(hit, PS, "empty"))
  with torch.no_grad():
    assert rel(geo(feats, x_net, t, pack, geo=gp), base(feats, x_net, t, pack)) < 1e-6
  geo.train()
  calls = []
  real = geo.geo_net.forward
  geo.geo_net.forward = lambda *a, **k: calls.append(1) or real(*a, **k)
  geo(feats, x_net, t, pack, geo=gp).square().sum().backward()
  assert len(calls) == 1
  del geo.geo_net.forward
  assert all(p.grad.abs().sum() > 0 for n, p in res.items() if n.endswith(("weight", "_w")))
  randomize_(geo, seed=5, geo_q=True)
  with torch.no_grad():
    a = geo(feats, x_net, t, pack, geo=gp)
    assert torch.isfinite(a).all() and rel(a, geo(feats, x_net, t, pack, geo=gp[[1, 0, 3, 2]])) > 1e-4
  if kw is None:   # the dense path too
    with torch.no_grad():
      assert torch.isfinite(geo(feats, x_net, t, geo=gp)).all()


def test_inject_default_and_validation():
  assert "inject" not in gdesc.normalize_geo_desc(PN) and gdesc.normalize_geo_desc({**PN, "inject": "both"})["inject"] == "both"
  with pytest.raises(ValueError):
    gdesc.normalize_geo_desc({"inject": "mlp"})
  torch.manual_seed(0)
  a = gd.DiffusionHead(FEAT, L, patch_size=PS, geo_desc=PN)
  torch.manual_seed(0)
  b = gd.DiffusionHead(FEAT, L, patch_size=PS, geo_desc={**PN, "inject": "qk"})
  sa, sb = a.state_dict(), b.state_dict()
  assert set(sa) == set(sb) and all(torch.equal(v, sb[k]) for k, v in sa.items())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("kw", [LAYOUTS[0], LAYOUTS[3]], ids=["joint", "merged"])
def test_inject_residual_cuda_bf16(kw):
  torch.manual_seed(0)
  base = randomize_(gd.SplitBranchHead(FEAT, L, patch_size=PS, **SPL, **kw)).cuda().eval()
  torch.manual_seed(0)
  geo = gd.SplitBranchHead(FEAT, L, patch_size=PS, **SPL, **kw, geo_desc={**PN, "inject": "residual"}).cuda().eval()
  geo.load_state_dict(base.state_dict(), strict=False)
  feats, x_net, t = (z.cuda() for z in inputs(None, 4))
  gp, hit = points_of()
  gp, hit = gp.to("cuda"), hit.cuda()
  pack = gd.PackIndex(gd.token_keep(hit, PS, "empty"))
  with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    assert torch.equal(geo(feats, x_net, t, pack, geo=gp), base(feats, x_net, t, pack))
  geo.train()
  with torch.autocast("cuda", dtype=torch.bfloat16):
    y = geo(feats, x_net, t, pack, geo=gp)
  y.float().square().sum().backward()
  assert all(torch.isfinite(p.grad).all() for p in geo.parameters() if p.grad is not None)
  assert geo.blocks[0].geo_res_w.grad.abs().sum() > 0
