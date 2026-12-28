"""diffusion.image_inject: concat (the default) = the f9dbaf3 head bit for bit (parameters, outputs, gradients, a sampling loop's
calls), trunk / split / hybrid A (mid shared) / hybrid B (mid merged); residual = no image at the input (the token is the noise
projection + branch_embed only), the image enters through the per-block maps before each block's norm: block 0's default-
initialized (the image reaches the stream and, through a trained readout, the output from step 0), the later blocks' zero; the
rows each block receives are the input path's feature rows in the packed / joint / merged order; finite forward / backward; CUDA
bf16."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import gs_diffusion as gd
from tests.test_cond_dropout import model_cfg, stats
from tests.test_token_drop import FEAT, L, P, PS, hit_masks, inputs, rel

ROOT = Path(__file__).resolve().parents[1]
OLD_SHA = "f9dbaf3"
SPL = dict(dim=64, num_blocks=4, image_dim=16)
LAYOUTS = {"split": {}, "hybridA": {"mid": "shared", "in_blocks": 1, "mid_blocks": 2, "out_blocks": 1},
           "hybridB": {"mid": "merged", "in_blocks": 1, "mid_blocks": 2, "mid_dim": 128, "out_blocks": 1}}
TRUNK = dict(dim=64, in_proj="split", in_proj_image_dim=16, attention="global", num_blocks=3)


@pytest.fixture(autouse=True)
def no_tf32():
  saved = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
  torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
  yield
  torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


@pytest.fixture
def deterministic():
  """The FiLM gathers' backward (index_put accumulate) is order-nondeterministic on CPU even for one code against itself."""
  saved = torch.are_deterministic_algorithms_enabled()
  torch.use_deterministic_algorithms(True)
  yield
  torch.use_deterministic_algorithms(saved)


@pytest.fixture(scope="module")
def old_gd(tmp_path_factory):
  """gs_diffusion.py of f9dbaf3 (the branch point; training-bit-identical to bdb9632) as its own module."""
  if os.environ.get("OLD_GS_DIFFUSION"):   # (a copy of that file, where git is unavailable, e.g. a worktree inside a container)
    src = Path(os.environ["OLD_GS_DIFFUSION"]).read_bytes()
  else:
    try:
      src = subprocess.run(["git", "-C", str(ROOT), "show", f"{OLD_SHA}:gs_diffusion.py"], check=True, capture_output=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
      pytest.skip(f"git show {OLD_SHA} unavailable (set OLD_GS_DIFFUSION)")
  path = tmp_path_factory.mktemp("old") / "gs_diffusion_old.py"
  path.write_bytes(src)
  spec = importlib.util.spec_from_file_location("gs_diffusion_old", path)
  mod = importlib.util.module_from_spec(spec)
  sys.modules["gs_diffusion_old"] = mod
  spec.loader.exec_module(mod)
  return mod


def build(mod, kind, seed=0, **kw):
  torch.manual_seed(seed)
  if kind == "trunk":
    return mod.DiffusionHead(FEAT, L, patch_size=PS, **TRUNK, **kw)
  return mod.SplitBranchHead(FEAT, L, patch_size=PS, **SPL, **LAYOUTS[kind], **kw)


def nontrivial_(head, seed=3):
  """Every parameter random except the image maps (img_res*); LayerScales 1: no near-identity block."""
  g = torch.Generator().manual_seed(seed)
  with torch.no_grad():
    for n, p in head.named_parameters():
      if "img_res" not in n:
        p.copy_(0.05 * torch.randn(p.shape, generator=g))
      if n.endswith(("ls1", "ls2")):
        p.fill_(1.0)
  return head


def img_maps(head):
  """The image maps in run order: [(weight, bias)] per block."""
  if isinstance(head, gd.DiffusionHead):
    return [(b.img_res.weight, b.img_res.bias) for b in head.trunk.blocks]
  order = list(head.blocks[:head.n_in]) + list(getattr(head, "mid_blocks", [])) + list(head.blocks[head.n_in:])
  return [(b.img_res_w, b.img_res_b) for b in order]


def stream_hook(head):
  """Records the residual stream after the last block (before the readout)."""
  rec = []
  last = head.trunk.blocks[-1] if isinstance(head, gd.DiffusionHead) else head.blocks[-1]
  if isinstance(head, gd.DiffusionHead):
    last.register_forward_hook(lambda m, a, o: rec.append(o.detach().clone()))
    head.trunk.blocks[-1].forward_packed = _wrap(head.trunk.blocks[-1].forward_packed, rec)
  else:
    last.register_forward_hook(lambda m, a, o: rec.append(o.detach().clone()))
  return rec


def _wrap(f, rec):
  def g(*a, **k):
    o = f(*a, **k)
    rec.append(o.detach().clone())
    return o
  return g


KINDS = ["trunk", "split", "hybridA", "hybridB"]


# ---------------------------------------------------------------- concat (default) = f9dbaf3 bit for bit

@pytest.mark.parametrize("ckpt", [False, True], ids=["plain", "checkpointed"])
@pytest.mark.parametrize("kind", KINDS)
def test_default_bit_identical_to_f9dbaf3(old_gd, deterministic, kind, ckpt):
  old = build(old_gd, kind, checkpoint_activations=ckpt)
  rng_old = torch.random.get_rng_state()
  new = build(gd, kind, checkpoint_activations=ckpt)
  assert torch.equal(rng_old, torch.random.get_rng_state())          # the same random stream after the head
  new2 = build(gd, kind, checkpoint_activations=ckpt, image_inject="concat")
  so, sn, sn2 = old.state_dict(), new.state_dict(), new2.state_dict()
  assert list(so) == list(sn) == list(sn2) and all(torch.equal(so[k], sn[k]) and torch.equal(so[k], sn2[k]) for k in so)
  nontrivial_(old)
  nontrivial_(new)
  feats, x_net, t = inputs(None, 4)
  pack = gd.PackIndex(gd.token_keep(hit_masks(), PS, "empty"))
  uncond = torch.tensor([False, True, False, False])
  for pk in (None, pack):
    old.zero_grad()
    new.zero_grad()
    yo, yn = old(feats, x_net, t, pk, uncond=uncond), new(feats, x_net, t, pk, uncond=uncond)
    assert torch.equal(yo, yn)
    yo.square().sum().backward()
    yn.square().sum().backward()
    go, gn = dict(old.named_parameters()), dict(new.named_parameters())
    assert all((go[k].grad is None and gn[k].grad is None) or torch.equal(go[k].grad, gn[k].grad) for k in go)
  # a sampling loop's head calls (x_net updated from each prediction, t stepped down), eval
  old.eval()
  new.eval()
  xo = xn = x_net
  with torch.no_grad():
    for s in (1.0, 0.6, 0.3, 0.1):
      tt = torch.full_like(t, s)
      po, pn = old(feats, xo, tt, pack), new(feats, xn, tt, pack)
      assert torch.equal(po, pn)
      xo, xn = 0.5 * xo + 0.5 * po, 0.5 * xn + 0.5 * pn
  assert torch.equal(xo, xn)


def test_model_default_and_validation():
  """GSDiffusionModel without the key / with concat: the same head parameters; residual with the corrector refused; bad values."""
  sd = {}
  for v in (None, "concat"):
    cfg = model_cfg()
    if v is not None:
      cfg.diffusion.image_inject = v
    torch.manual_seed(0)
    m = gd.GSDiffusionModel(cfg, stats())
    sd[v] = m.head.state_dict()
    assert m.image_inject == "concat"
  assert list(sd[None]) == list(sd["concat"]) and all(torch.equal(sd[None][k], sd["concat"][k]) for k in sd[None])
  with pytest.raises(ValueError):
    gd.normalize_image_inject("add")
  with pytest.raises(ValueError):   # the lossless (unprojected) trunk
    gd.DiffusionHead(FEAT, L, patch_size=PS, image_inject="residual")
  cfg = model_cfg()
  cfg.diffusion.image_inject = "residual"
  cfg.diffusion.corrector = {"enabled": True}
  with pytest.raises(SystemExit):
    gd.GSDiffusionModel(cfg, stats())


# ---------------------------------------------------------------- residual

@pytest.mark.parametrize("kind", KINDS)
def test_residual_structure(kind):
  head = build(gd, kind, image_inject="residual")
  names = set(dict(head.named_parameters()))
  assert not {"in_image_w", "in_image_b", "in_proj_image.weight", "in_proj.weight"} & names
  width = SPL["dim"] if kind != "trunk" else TRUNK["dim"]
  if kind == "trunk":
    assert (head.in_proj_noise.in_features, head.in_proj_noise.out_features) == (head.noise_dim, width) and head.in_proj is None
  else:
    assert head.in_noise_w.shape == (4, head.noise_dim, width) and head.branch_embed.shape == (4, width)
  maps = img_maps(head)
  assert maps[0][0].abs().sum() > 0 and maps[0][1].abs().sum() > 0                 # block 0: default init
  assert all((w == 0).all() and (b == 0).all() for w, b in maps[1:])                # the later blocks: zero
  shapes = {tuple(w.shape) for w, _ in maps}
  if kind == "trunk":
    assert shapes == {(width, FEAT)}                                                 # (nn.Linear: out, in)
  elif kind == "hybridB":
    assert shapes == {(4, FEAT, width), (1, FEAT, LAYOUTS[kind]["mid_dim"])}
  elif kind == "hybridA":
    assert shapes == {(4, FEAT, width), (1, FEAT, width)}
  else:
    assert shapes == {(4, FEAT, width)}


@pytest.mark.parametrize("kind", KINDS)
def test_residual_image_only_through_the_blocks(kind):
  """At true init the stream before the readout depends on the image (through block 0's map only: zeroed, it does not); with the
  readout trained (random), the output does too; with every image map zero the output is independent of the image (no input
  path); forward / backward finite; every block's map gets a gradient."""
  head = build(gd, kind, image_inject="residual").eval()
  feats, x_net, t = inputs(None, 4)
  feats2 = feats[[1, 0, 3, 2]]
  pack = gd.PackIndex(gd.token_keep(hit_masks(), PS, "empty"))
  rec = stream_hook(head)
  with torch.no_grad():
    y = head(feats, x_net, t, pack)
    assert (y == 0).all()                                                            # the zero-init readout
    head(feats2, x_net, t, pack)
  a, b = rec[-2], rec[-1]
  assert rel(a, b) > 1e-3                                                            # the image is in the stream from step 0
  w0, b0 = img_maps(head)[0]
  with torch.no_grad():
    saved = w0.clone()
    w0.zero_()
    rec.clear()
    head(feats, x_net, t, pack)
    head(feats2, x_net, t, pack)
    assert torch.equal(rec[-2], rec[-1])                                             # nothing else carries the image
    w0.copy_(saved)
  # a trained (random) readout: the image reaches the output
  with torch.no_grad():
    if kind == "trunk":
      head.out.weight.normal_(std=0.05)
    else:
      head.out_w.normal_(std=0.05)
    assert rel(head(feats, x_net, t, pack), head(feats2, x_net, t, pack)) > 1e-3
  nontrivial_(head).train()   # (hybrid B: the zero-init unmerge would cut the middle's gradient)
  for pk in (pack, None):
    head.zero_grad()
    y = head(feats, x_net, t, pk, uncond=torch.tensor([False, True, False, False]))
    assert torch.isfinite(y).all()
    y.square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None)
    assert all(w.grad.abs().sum() > 0 and bb.grad.abs().sum() > 0 for w, bb in img_maps(head))


def test_residual_uncond_has_no_image():
  """A dropped (uncond) sample gets the null at every block: its prediction does not change with its image."""
  for kind in KINDS:
    head = nontrivial_(build(gd, kind, image_inject="residual")).eval()
    with torch.no_grad():
      for w, b in img_maps(head):
        w.normal_(std=0.05)
        b.normal_(std=0.05)
    feats, x_net, t = inputs(None, 4)
    feats2 = feats.clone()
    feats2[1] = torch.randn_like(feats2[1])
    unc = torch.tensor([False, True, False, False])
    with torch.no_grad():
      ya, yb = head(feats, x_net, t, uncond=unc), head(feats2, x_net, t, uncond=unc)
    # sample 1's own image does not reach it (the z-score is per sample: the other samples unchanged too)
    assert torch.equal(ya[1], yb[1]) and torch.equal(ya[0], yb[0])


@pytest.mark.parametrize("kind", KINDS)
def test_residual_rows_order(kind):
  """Each block receives exactly the input path's feature rows: the packed rows (trunk packed, branch blocks, merged middle), the
  joint order K i + j (shared middle), the dense (B, L, P, F) tensor (trunk dense)."""
  head = build(gd, kind, image_inject="residual").eval()
  feats, x_net, t = inputs(None, 4)
  pack = gd.PackIndex(gd.token_keep(hit_masks(), PS, "empty"))
  z = (feats - feats.mean((1, 2, 3), keepdim=True)) / (feats.var((1, 2, 3), keepdim=True, unbiased=False) + 1e-6).sqrt()
  z = z * head.img_token_scale
  rows = pack.gather(z)
  got = []
  if kind == "trunk":
    blocks = list(head.trunk.blocks)
    for blk in blocks:
      f = blk.forward_packed
      blk.forward_packed = (lambda f: lambda *a: got.append(("p", a[-1])) or f(*a))(f)
      blk.register_forward_pre_hook(lambda m, a: got.append(("d", a[-1])))
    with torch.no_grad():
      head(feats, x_net, t, pack)
      head(feats, x_net, t)
    assert [k for k, _ in got] == ["p"] * len(blocks) + ["d"] * len(blocks)
    assert all(torch.equal(v, rows) for k, v in got if k == "p")
    assert all(torch.equal(v, z) for k, v in got if k == "d")
    return
  mids = list(getattr(head, "mid_blocks", []))
  for blk in list(head.blocks) + mids:
    is_mid = any(blk is m for m in mids)
    blk.register_forward_pre_hook((lambda mid: lambda m, a: got.append((mid, a[-1])))(is_mid))
  with torch.no_grad():
    head(feats, x_net, t, pack)
  assert len(got) == len(head.blocks) + len(getattr(head, "mid_blocks", []))
  for mid, v in got:
    want = rows.repeat_interleave(4, 0) if mid and kind == "hybridA" else rows
    assert torch.equal(v, want)


def test_residual_packed_trunk_matches_dense_all_kept():
  """Every token kept: the packed trunk = the dense trunk (the image rows follow their tokens)."""
  head = build(gd, "trunk", image_inject="residual").eval()
  with torch.no_grad():
    for w, b in img_maps(head):
      w.normal_(std=0.05)
    head.out.weight.normal_(std=0.05)
  feats, x_net, t = inputs(None, 2)
  pack = gd.PackIndex(torch.ones(2, L, P, dtype=torch.bool))
  with torch.no_grad():
    assert rel(head(feats, x_net, t, pack), head(feats, x_net, t)) < 1e-5


def test_residual_model_and_params():
  """GSDiffusionModel builds the residual head from diffusion.image_inject; the parameter delta of the hybrid B layout."""
  cfg = model_cfg()
  cfg.diffusion.image_inject = "residual"
  cfg.diffusion.dim = 64
  cfg.diffusion.in_proj = "split"
  cfg.diffusion.in_proj_image_dim = 16
  m = gd.GSDiffusionModel(cfg, stats())
  assert m.head.image_inject == "residual" and not hasattr(m.head, "in_proj_image")
  n = lambda h: sum(p.numel() for p in h.parameters())
  c, r = build(gd, "hybridB"), build(gd, "hybridB", image_inject="residual")
  k, d, md, nd = 4, SPL["dim"], LAYOUTS["hybridB"]["mid_dim"], c.noise_dim
  delta = (-k * (FEAT * SPL["image_dim"] + SPL["image_dim"]) + k * SPL["image_dim"] * (nd + 1)       # input: no image map, noise wider
           + 2 * k * (FEAT * d + d) + 2 * (FEAT * md + md))                                        # 2 branch + 2 middle maps
  assert n(r) - n(c) == delta


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("kind", KINDS)
def test_residual_cuda_bf16(kind):
  head = build(gd, kind, image_inject="residual", checkpoint_activations=True).cuda()
  with torch.no_grad():
    (head.out.weight if kind == "trunk" else head.out_w).normal_(std=0.05)
  feats, x_net, t = (z.cuda() for z in inputs(None, 4))
  pack = gd.PackIndex(gd.token_keep(hit_masks().cuda(), PS, "empty"))
  with torch.autocast("cuda", dtype=torch.bfloat16):
    y = head(feats, x_net, t, pack)
    y2 = head(feats[[1, 0, 3, 2]], x_net, t, pack)
  assert torch.isfinite(y).all() and rel(y.float(), y2.float()) > 1e-3
  y.float().square().sum().backward()
  assert all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None)
  assert all(w.grad.abs().sum() > 0 for w, _ in img_maps(head))
