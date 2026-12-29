"""diffusion.geo_desc's ungated PointNet variant (min_hits null / 0, point_valid_input false, too_few false; bla/geo_desc ffill run):
the config keys (defaults left out, so a default config is the one before them; kind pointnet only), the canonicalization of
EVERY point set (normal patches: the invariances as gated; 1 point / 2 points / collinear / coincident / a line along the ray:
finite, deterministic, the documented fallback frame, unit-safe scale), the PointNet on xyz only (3 -> 64 -> 128) without the
too_few extra (132 numbers), every kept token a finite non-zero embedding with a gradient, the forward-fill rule as used here,
kept-token-only rows = the full grid's rows (packing), the heads and the model (trunk, split, hybrid B; qk and residual)."""
import pytest
import torch

import geo_desc as gdesc
import gs_diffusion as gd
from tests.test_cond_dropout import model_cfg, stats
from tests.test_geo_desc import (GEO, K_, LAYOUTS, PATCH, SPL, batch_of, canon, inputs, one_patch, plane_points, random_patch,
                                 randomize_, rel, rot, scene, sorted_valid)
from tests.test_token_drop import FEAT, GRID, L, PS

UNG = {**GEO, "kind": "pointnet", "source": "ffill", "min_hits": None, "point_valid_input": False, "too_few": False}


def ucanon(pts, mask):
  return canon(pts, mask, min_hits=0)


def pts_mask(points):
  """Explicit points (n, 3) into a 14 x 14 patch (the first n slots, row-major) -> (14, 14, 3), mask."""
  n = len(points)
  full = torch.zeros(PATCH * PATCH, 3)
  full[:n] = points
  mask = torch.zeros(PATCH * PATCH, dtype=torch.bool)
  mask[:n] = True
  return full.reshape(PATCH, PATCH, 3), mask.reshape(PATCH, PATCH)


def frame_of(pts, mask):
  xyz, hit = one_patch(pts, mask)
  return gdesc._patch_geometry(xyz, hit, K_()[None], PATCH, "hits", 0)


# ---------------------------------------------------------------- config

def test_config_keys():
  d = gdesc.normalize_geo_desc(UNG)
  assert d["min_hits"] == 0 and d["point_valid_input"] is False and d["too_few"] is False
  assert gdesc.normalize_geo_desc({**UNG, "min_hits": 0})["min_hits"] == 0
  # at their defaults the new keys are left out: the dict (and a saved config) as before
  pn = gdesc.normalize_geo_desc({**GEO, "kind": "pointnet", "point_valid_input": True, "too_few": True})
  assert "point_valid_input" not in pn and "too_few" not in pn and pn == gdesc.normalize_geo_desc({**GEO, "kind": "pointnet"})
  assert gdesc.kind_dim(d) == 132 and gdesc.kind_dim(pn) == 133 == gdesc.kind_dim("pointnet")
  assert gdesc.kind_dim(gdesc.normalize_geo_desc(GEO)) == gdesc.GEO_DIM
  for bad in ({**GEO, "min_hits": None}, {**GEO, "min_hits": 0}, {**GEO, "point_valid_input": False}, {**GEO, "too_few": False},
              {**UNG, "min_hits": 2}, {**UNG, "too_few": "no"}):
    with pytest.raises(ValueError):
      gdesc.normalize_geo_desc(bad)


# ---------------------------------------------------------------- canonicalization

def test_normal_patches_invariances_and_gated_agreement():
  """A normal patch: ungated = gated (the frame and points identical: neither degenerate nor a third-moment tie) and the same
  translation / scale / rotation invariances."""
  for seed, n in ((0, None), (1, 120), (4, 9)):
    pts, mask = random_patch(seed, n)
    ref = ucanon(pts, mask)
    gated = canon(pts, mask, min_hits=3)
    assert torch.equal(ref.pts, gated.pts) and torch.equal(ref.extras, gated.extras)
  pts, mask = random_patch()
  ref = sorted_valid(ucanon(pts, mask))
  c = pts.reshape(-1, 3).mean(0)
  for name, q in {"translate": pts + torch.tensor([0.07, -0.05, 0.0]), "scale": pts * 1.7,
                  "rotate": (pts - c) @ rot((0.3, 0.8, 0.5), 0.6).T + c}.items():
    torch.testing.assert_close(sorted_valid(ucanon(q, mask)), ref, atol=2e-4, rtol=0, msg=name)


def test_one_point():
  """1 point: valid, its canonical point the origin, normal = the view direction (tilt_view 1), finite, deterministic."""
  for p in ([0.0, 0.0, 2.0], [0.3, -0.2, 1.5], [-0.05, 0.4, 4.0]):
    pts, mask = pts_mask(torch.tensor([p]))
    gp = ucanon(pts, mask)
    v = gp.pts[0, 0, 0]
    assert v[:, 3].sum() == 1 and torch.equal(v[0], torch.tensor([0.0, 0.0, 0.0, 1.0])) and (v[1:] == 0).all()
    ex = gp.extras[0, 0, 0]
    assert torch.isfinite(ex).all() and abs(ex[1] - 1) < 1e-6 and abs(ex[2] - 1 / 196) < 1e-7 and ex[4] == 0
    g = frame_of(pts, mask)
    r = torch.tensor(p) / torch.tensor(p).norm()
    torch.testing.assert_close(g["evecs"][0, 0, 0, :, 0], -r)
    assert abs(ex[0] - abs(r[1])) < 1e-6                                          # tilt_up = |n_y| of that normal
    f = g["evecs"][0, 0, 0]
    torch.testing.assert_close(f.T @ f, torch.eye(3), atol=1e-6, rtol=0)          # an orthonormal frame
    assert f[0, 2] > 0                                                            # major: the camera's +x, made orthogonal
    again = ucanon(pts, mask)
    assert torch.equal(again.pts, gp.pts) and torch.equal(again.extras, gp.extras)


def test_two_points_and_collinear():
  """2 points / a collinear row: x the line, the points on it (y = z = 0), symmetric pairs order- and sign-independent, the
  normal orthogonal to the line and toward the camera; tiny separations stay finite and O(separation / footprint)."""
  a, b = torch.tensor([0.1, 0.05, 2.0]), torch.tensor([0.13, 0.02, 2.04])
  out = []
  for order in ((a, b), (b, a)):
    pts, mask = pts_mask(torch.stack(order))
    gp = ucanon(pts, mask)
    v = gp.pts[0, 0, 0, :2]
    assert gp.pts[0, 0, 0, :, 3].sum() == 2 and torch.isfinite(gp.pts).all()
    assert v[:, 1:3].abs().max() < 1e-5 and abs(v[0, 0] + v[1, 0]) < 1e-5 and v[:, 0].abs().min() > 0.1
    out.append(sorted_valid(gp))
    g = frame_of(pts, mask)
    f = g["evecs"][0, 0, 0]
    torch.testing.assert_close(f.T @ f, torch.eye(3), atol=1e-5, rtol=0)
    d = (b - a) / (b - a).norm()
    assert abs(abs(f[:, 2] @ d) - 1) < 1e-5 and abs(f[:, 0] @ d) < 1e-5 and (f[:, 0] @ g["c"][0, 0, 0]) < 0
    assert f[0, 2] >= 0                                                           # the tie-break: major . +x >= 0
  torch.testing.assert_close(out[0], out[1], atol=1e-5, rtol=0)
  # a row of a tilted plane (14 collinear points) and coincident points
  row = plane_points((0.3, -0.2, 1.0))[5]
  pts, mask = pts_mask(row)
  gp = ucanon(pts, mask)
  assert torch.isfinite(gp.pts).all() and gp.pts[0, 0, 0, :14, 1:3].abs().max() < 1e-4
  pts, mask = pts_mask(torch.tensor([[0.1, 0.0, 2.0]] * 3))
  gp = ucanon(pts, mask)
  assert (gp.pts[0, 0, 0, :3, :3] == 0).all() and abs(gp.extras[0, 0, 0, 1] - 1) < 1e-6
  # tiny separation: unit-safe (the footprint is a function of the depth only)
  pts, mask = pts_mask(torch.stack([a, a + torch.tensor([1e-7, 0, 0])]))
  gp = ucanon(pts, mask)
  assert torch.isfinite(gp.pts).all() and gp.pts[0, 0, 0, :, :3].abs().max() < 1e-3
  # a line along the view ray: the fallback normal (camera +y removed), finite, orthonormal
  r = a / a.norm()
  pts, mask = pts_mask(torch.stack([a, a + 0.05 * r]))
  g = frame_of(pts, mask)
  f = g["evecs"][0, 0, 0]
  assert torch.isfinite(f).all()
  torch.testing.assert_close(f.T @ f, torch.eye(3), atol=1e-4, rtol=0)


def test_gated_is_unchanged_for_few_points():
  """The gated default keeps its rule: too few points -> no valid point, too_few 1 (and the ungated mode has neither)."""
  pts, mask = random_patch(2, n=5)
  gated, ung = canon(pts, mask), ucanon(pts, mask)
  assert gated.pts[..., 3].sum() == 0 and gated.extras[0, 0, 0, 4] == 1
  assert ung.pts[..., 3].sum() == 5 and ung.extras[0, 0, 0, 4] == 0 and torch.isfinite(ung.pts).all()


# ---------------------------------------------------------------- the PointNet

def net_of(seed=0):
  torch.manual_seed(seed)
  return gdesc.point_net(gdesc.normalize_geo_desc(UNG))


def test_pointnet_xyz_only_132():
  net = net_of()
  assert net.mlp[0].in_features == 3 and sum(p.numel() for p in net.parameters()) == 3 * 64 + 64 + 64 * 128 + 128
  pts, mask = random_patch(1, n=60)
  gp = ucanon(pts, mask)
  out = net(gp.pts, gp.extras)[0, 0, 0]
  assert out.shape == (132,) and torch.equal(out[128:], gp.extras[0, 0, 0, :4])
  # the validity channel is only the pool's mask: points that do not exist never enter (huge coordinates there change nothing)
  bad = gp.pts.clone()
  bad[..., :3] = torch.where((bad[..., 3] < 0.5)[..., None], 1e4, bad[..., :3])
  assert torch.equal(net(bad, gp.extras)[0, 0, 0], out)
  # and the MLP never reads it: the same xyz through the first layer = the embedding before the pool
  f = net.mlp(gp.pts[0, 0, 0, mask.flatten(), :3]).amax(0)
  torch.testing.assert_close(out[:128], torch.nn.functional.layer_norm(f, (128,)))
  # the defaults' net: 4 inputs, 133 out (the extras' too_few kept)
  torch.manual_seed(0)
  assert gdesc.point_net(gdesc.normalize_geo_desc({**GEO, "kind": "pointnet"})).mlp[0].in_features == 4


@pytest.mark.parametrize("n", [1, 2, 3, 7, 196])
def test_tiny_tokens_finite_nonzero_with_gradient(n):
  net = net_of()
  pts, mask = random_patch(3, n=None if n == 196 else n)
  gp = ucanon(pts, mask)
  out = net(gp.pts, gp.extras)[0, 0, 0]
  assert torch.isfinite(out).all() and out[:128].norm() > 1.0
  net.zero_grad()
  out[:128].square().sum().backward() if n > 1 else out[:128].mul(torch.linspace(-1, 1, 128)).sum().backward()
  gw = net.mlp[0].weight.grad
  assert torch.isfinite(gw).all() and all(torch.isfinite(p.grad).all() for p in net.parameters())
  assert net.mlp[2].weight.grad.abs().sum() > 0


# ---------------------------------------------------------------- forward fill, kept tokens, packing

def test_ffill_rule_and_fractions():
  """source ffill: a layer-1 pixel without a hit takes its layer-0 point; the token's points = real + filled, hit_frac /
  fill_frac count them; a pixel with no layer-0 hit is no point at any layer."""
  pts = plane_points((0, 0, 1))
  xyz = torch.full((1, 2, PATCH, PATCH, 3), float("nan"))
  hit = torch.zeros(1, 2, PATCH, PATCH, dtype=torch.bool)
  hit[0, 0, :, :10] = True                                                       # layer 0: 140 hits (4 columns empty)
  xyz[0, 0] = torch.where(hit[0, 0, ..., None], pts, float("nan"))
  hit[0, 1, 3, 3:4] = True                                                       # layer 1: 1 real hit
  xyz[0, 1, 3, 3] = pts[3, 3] * 1.5
  gp = gdesc.canonical_points(xyz, hit, K_()[None], PATCH, "ffill", 0)
  ok = gp.pts[0, 1, 0, :, 3]
  assert ok.sum() == 140 and (ok.reshape(PATCH, PATCH)[:, 10:] == 0).all()
  assert abs(gp.extras[0, 1, 0, 2] - 1 / 196) < 1e-7 and abs(gp.extras[0, 1, 0, 3] - 139 / 196) < 1e-7
  h = gdesc.canonical_points(xyz, hit, K_()[None], PATCH, "hits", 0)
  assert h.pts[0, 1, 0, :, 3].sum() == 1 and torch.equal(h.pts[0, 0], gp.pts[0, 0])


def test_every_kept_token_embedded_and_rows_exact():
  """On a scene: every kept token (>= 1 real hit) has >= 1 point and a finite, non-zero 128 (no zero vector, no flag); the kept
  rows (lazy, flat) = the full grid's rows gathered, bit for bit; head_rows = pack.gather(head_features)."""
  xyz, hit, K = scene()
  pack = gd.PackIndex(gd.token_keep(hit, PS, "empty"))
  for source in gdesc.GEO_SOURCES:
    full = gdesc.canonical_points(xyz, hit, K, PS, source, 0)
    rows = gdesc.canonical_points(xyz, hit, K, PS, source, 0, flat=pack.flat)
    assert torch.equal(rows.pts, pack.gather(full.pts)) and torch.equal(rows.extras, pack.gather(full.extras))
    lz = gdesc.descriptor(xyz, hit, K, PS, source, 0, "pointnet", lazy=True)
    r = lz.rows(pack.flat)
    assert torch.equal(r[0], rows.pts) and torch.equal(r[1], rows.extras)
    n = rows.pts[..., 3].sum(-1)
    assert (n >= 1).all() and (n == 1).any()                                      # (the scene has 1-point tokens)
    assert (rows.extras[:, 4] == 0).all() and torch.isfinite(rows.pts).all()
    head = gd.DiffusionHead(FEAT, L, patch_size=PS, attention="global", geo_desc={**UNG, "source": source})
    with torch.no_grad():
      e = gdesc.head_rows(head, lz, pack)
      assert e.shape == (pack.T, 132) and torch.isfinite(e).all() and (e[:, :128].norm(dim=-1) > 1.0).all()
      assert torch.equal(e, pack.gather(gdesc.head_features(head, full, pack)))


# ---------------------------------------------------------------- heads and model

def _heads(kw, ga):
  torch.manual_seed(0)
  if kw is None:
    mk = lambda **g: gd.DiffusionHead(FEAT, L, patch_size=PS, attention="global", **g)
  else:
    mk = lambda **g: gd.SplitBranchHead(FEAT, L, patch_size=PS, **SPL, **kw, **g)
  base = randomize_(mk()).eval()
  torch.manual_seed(0)
  geo = mk(geo_desc=ga).eval()
  missing, unexpected = geo.load_state_dict(base.state_dict(), strict=False)
  assert not unexpected and all("geo_" in k for k in missing)
  return base, geo


@pytest.mark.parametrize("inject", ["qk", "residual"])
@pytest.mark.parametrize("kw", [None, LAYOUTS[0], LAYOUTS[3]], ids=["trunk", "split", "hybridB"])
def test_heads(kw, inject):
  """At init the baseline; the PointNet gets a gradient; trained, the output depends on the descriptor; the maps read 132."""
  ga = {**UNG, "inject": inject}
  base, geo = _heads(kw, ga)
  assert geo.geo_net.mlp[0].in_features == 3
  dims = {d for n, p in geo.named_parameters() if "geo_" in n and not n.startswith("geo_net") for d in p.shape}
  assert 132 in dims and 133 not in dims
  feats, x_net, t = inputs(None, 4)
  xyz, hit, K = scene()
  gp = gdesc.descriptor(xyz, hit, K, PS, "ffill", 0, "pointnet", lazy=True)
  pack = gd.PackIndex(gd.token_keep(hit, PS, "empty"))
  with torch.no_grad():
    assert rel(geo(feats, x_net, t, pack, geo=gp), base(feats, x_net, t, pack)) < 1e-6
  randomize_(geo, seed=5, geo_q=True)
  geo.train()
  out = geo(feats, x_net, t, pack, geo=gp)
  out.square().sum().backward()
  assert torch.isfinite(out).all() and geo.geo_net.mlp[0].weight.grad.abs().sum() > 0
  assert all(torch.isfinite(p.grad).all() for p in geo.parameters() if p.grad is not None)
  with torch.no_grad():
    assert rel(geo(feats, x_net, t, pack, geo=gp), geo(feats, x_net, t, pack, geo=gp[[1, 0, 3, 2]])) > 1e-4


@pytest.mark.parametrize("split", [False, True])
def test_model(split):
  """The model reads the new keys: geo_inputs canonicalizes ungated with ffill; training loss finite, sampling works."""
  extra = {"split_branches": {"enabled": True, **SPL, **LAYOUTS[3]}, "attention": "global"} if split else {}
  torch.manual_seed(0)
  m = gd.GSDiffusionModel(model_cfg(token_drop="empty", geo_desc={**UNG, "inject": "residual"}, **extra), stats())
  randomize_(m.head, geo_q=True)
  batch = batch_of()
  image, hit, seeds, floor = m.inputs(batch, "cpu")
  geo = m.geo_inputs(batch, "cpu")
  xyz, _, K = scene()
  want = gdesc.canonical_points(xyz, hit, K, PS, "ffill", 0)
  assert torch.equal(geo.pts, want.pts) and torch.equal(geo.extras, want.extras)
  loss = m.training_loss(image, hit, torch.randn(4, gd.CHANNELS, L, GRID * PS, GRID * PS), geo=geo)[0]
  loss.backward()
  assert torch.isfinite(loss) and m.head.geo_net.mlp[0].weight.grad.abs().sum() > 0
  s = m.sample(image, hit, seeds=seeds, steps=2, geo=geo)
  assert all(torch.isfinite(v).all() for v in s.values() if torch.is_tensor(v) and v.is_floating_point())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("inject", ["qk", "residual"])
@pytest.mark.parametrize("kw", [None, LAYOUTS[3]], ids=["trunk", "hybridB"])
def test_cuda_bf16(kw, inject):
  """CUDA, bf16 autocast, varlen flash: the ungated descriptor (1-point tokens included) finite, close to the CPU fp32 numbers;
  the canonical points on CUDA = CPU (to fp32 eigh rounding)."""
  ga = {**UNG, "inject": inject}
  base, geo = _heads(kw, ga)
  randomize_(geo, seed=5, geo_q=True)
  feats, x_net, t = inputs(None, 4)
  xyz, hit, K = scene()
  pack = gd.PackIndex(gd.token_keep(hit, PS, "empty"))
  cpu = gdesc.canonical_points(xyz, hit, K, PS, "ffill", 0, flat=pack.flat)
  cu = gdesc.canonical_points(xyz.cuda(), hit.cuda(), K.cuda(), PS, "ffill", 0, flat=pack.flat.cuda())
  assert torch.equal(cu.pts[..., 3].cpu(), cpu.pts[..., 3])
  torch.testing.assert_close(sorted_rows(cu.pts.cpu()), sorted_rows(cpu.pts), atol=1e-3, rtol=0)
  with torch.no_grad():
    ref = geo(feats, x_net, t, pack, geo=gdesc.descriptor(xyz, hit, K, PS, "ffill", 0, "pointnet", lazy=True))
    geo = geo.cuda()
    pc = gd.PackIndex(gd.token_keep(hit.cuda(), PS, "empty"))
    with torch.autocast("cuda", dtype=torch.bfloat16):
      out = geo(feats.cuda(), x_net.cuda(), t.cuda(), pc,
                geo=gdesc.descriptor(xyz.cuda(), hit.cuda(), K.cuda(), PS, "ffill", 0, "pointnet", lazy=True))
  assert torch.isfinite(out).all() and rel(out.float().cpu(), ref) < 3e-2


def sorted_rows(p):
  """Per token, its valid points sorted (the frame's sign / order ambiguities are per point set, not per point)."""
  key = p[..., 0] * 1e6 + p[..., 1] * 1e3 + p[..., 2] + (1 - p[..., 3]) * 1e12
  return torch.gather(p, -2, torch.argsort(key, -1)[..., None].expand_as(p))
