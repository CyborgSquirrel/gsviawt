"""diffusion.split_branches branch identity: branch_embed (false: no input embedding), branch_rope (RoPE pairs on a branch axis) and
branch_bias (a learned (query branch, key branch) logit bias in 4 reserved channels per head). The defaults are the code before
them bit for bit; each option against an independent dense reference (explicit per-branch rotation tables / an explicit additive
float bias in the masked SDPA, the content q / k on 60 channels at the 1/8 softmax scale), forward and gradients, for the plain
split head and both hybrids; the bias appears exactly in the logits, branch RoPE's logits are position-free; bf16 varlen on CUDA."""
import math

import pytest
import torch
import torch.nn.functional as F
from einops import rearrange

import gs_diffusion as gd
from gs_decoder import apply_rope
from tests.test_cond_dropout import model_cfg, stats
from tests.test_split_branches import MIDS, SPLIT, inputs, slot_keep, split_head
from tests.test_token_drop import FEAT, GRID, L, P, PS, hit_masks, rel

H = GRID * PS
CONTENT = [c for c in range(64) if c not in gd.BRANCH_BIAS_CHANNELS]
OPTS = {"rope2": dict(branch_rope=2), "rope4": dict(branch_rope=4, branch_rope_freqs=[1, 2]), "bias": dict(branch_bias=True),
        "noembed": dict(branch_embed=False), "noembed_bias": dict(branch_embed=False, branch_bias=True)}


@pytest.fixture(autouse=True)
def no_tf32():
  saved = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
  torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
  yield
  torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


def randomize_bias(head, seed=11):
  g = torch.Generator().manual_seed(seed)
  with torch.no_grad():
    for n, p in head.named_parameters():
      if n.endswith("branch_bias"):
        p.copy_(torch.randn(p.shape, generator=g))
  return head


# ---------------------------------------------------------------- the dense reference

def ref_tables(cos, sin, branch, opts):
  """The dense reference's rotation tables of a branch (cos / sin (S, 64)): the position tables, or with branch_rope the first
  `pairs` lowest-frequency pairs (row i=15, column i=15, row i=14, column i=14: channels i, i + 16 | 32 + i, 48 + i) at
  f * 2 pi branch / 4, written out independently of gd.branch_rope_tables."""
  n = opts.get("branch_rope", 0)
  if not n or branch is None:
    return cos, sin
  freqs = list(opts.get("branch_rope_freqs", [1, 2]))
  cos, sin = cos.clone(), sin.clone()
  for m, (axis, i) in enumerate([(0, 15), (1, 15), (0, 14), (1, 14)][:n]):
    a = freqs[m % len(freqs)] * 2 * math.pi * branch / 4
    for c in (32 * axis + i, 32 * axis + i + 16):
      cos[:, c], sin[:, c] = math.cos(a), math.sin(a)
  return cos, sin


def ref_block(blk, xs, ads, keep, cos, sin, pidx, branches, opts):
  """tests.test_split_branches.ref_joint_block (joint kind) with the branch options: entry i (branch branches[i], or None: no
  branch, mid merged) rotated by its own tables; branch_bias: the content QK-norm over the 60 non-reserved channels, the logits
  q_c . k_c / 8 + B[h, a, b] as an explicit float mask."""
  b, l, p, _ = xs[0].shape
  ln = lambda x, w, bb: F.layer_norm(x, (x.shape[-1],)) * w + bb
  key_ok = keep.reshape(b, l * p).repeat(1, len(xs))
  n = len(xs) * l * p
  bias = hasattr(blk, "branch_bias")
  qs, ks, vs, mods = [], [], [], []
  for i, x in enumerate(xs):
    k, D = pidx(i), x.shape[-1]
    mod = [m[:, :, None] for m in (blk.modulation[k] + ads[i]).unbind(2)]
    mods.append(mod)
    h = ln(x, blk.norm1_w[k], blk.norm1_b[k]) * (1 + mod[1]) + mod[0]
    q, kk, v = (h.reshape(b, l * p, D) @ blk.qkv_w[k]).reshape(b, l * p, 3, blk.num_heads, -1).unbind(2)
    cs, sn = ref_tables(cos, sin, branches[i], opts)
    if bias:   # the 60 content channels: normalized on their own, rotated in the 64-channel layout (reserved = 0), then taken
      pad = lambda z: torch.zeros(*z.shape[:-1], 64).index_copy(-1, torch.tensor(CONTENT), z)
      q = apply_rope(pad(ln(q[..., CONTENT], blk.q_norm_w[k][CONTENT], blk.q_norm_b[k][CONTENT])), cs, sn)[..., CONTENT]
      kk = apply_rope(pad(ln(kk[..., CONTENT], blk.k_norm_w[k][CONTENT], blk.k_norm_b[k][CONTENT])), cs, sn)[..., CONTENT]
    else:
      q, kk = apply_rope(ln(q, blk.q_norm_w[k], blk.q_norm_b[k]), cs, sn), apply_rope(ln(kk, blk.k_norm_w[k], blk.k_norm_b[k]), cs, sn)
    qs.append(q)
    ks.append(kk)
    vs.append(v)
  q, k_, v = torch.cat(qs, 1), torch.cat(ks, 1), torch.cat(vs, 1)
  allowed = key_ok[:, None, None, :] | torch.eye(n, dtype=torch.bool)[None, None]           # (B, 1, n, n)
  if bias:
    br = torch.tensor(branches).repeat_interleave(l * p)                                  # (n,) the token's branch
    add = blk.branch_bias[:, br][:, :, br]                                                 # (heads, n, n): B[h, a(query), b(key)]
    mask = torch.where(allowed, add[None], torch.tensor(float("-inf")))
    y = F.scaled_dot_product_attention(q.transpose(1, 2), k_.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, scale=0.125)
  else:
    y = F.scaled_dot_product_attention(q.transpose(1, 2), k_.transpose(1, 2), v.transpose(1, 2), attn_mask=allowed)
  y = y.transpose(1, 2).reshape(b, len(xs), l, p, -1)
  out = []
  for i, x in enumerate(xs):
    k, mod = pidx(i), mods[i]
    x = x + blk.ls1[k] * (y[:, i] @ blk.proj_w[k] + blk.proj_b[k]) * mod[2]
    h = ln(x, blk.norm2_w[k], blk.norm2_b[k]) * (1 + mod[4]) + mod[3]
    out.append(x + blk.ls2[k] * ((F.gelu(h @ blk.fc1_w[k] + blk.fc1_b[k]) @ blk.fc2_w[k] + blk.fc2_b[k]) * mod[5]))
  return out


def ref_forward(head, feats, x_net, t, keep, opts):
  """tests.test_split_branches.ref_forward with the branch options (every branch block joint)."""
  b, l, p, _ = feats.shape
  K, D = head.k, head.dim
  feats = (feats - feats.mean((1, 2, 3), keepdim=True)) / (feats.var((1, 2, 3), keepdim=True, unbiased=False) + 1e-6).sqrt()
  feats = feats * head.img_token_scale
  emb = F.silu(head.time_embed(gd.sinusoidal_embedding(t.reshape(-1) * 1000.0, head.t_embed_channels)))
  xs, ads, films = [], [], []
  for k, (_, chans) in enumerate(gd.SPLIT_BRANCHES):
    patches = rearrange(x_net[:, :, list(chans)], "b l c (h py) (w px) -> b l (h w) (c py px)", py=PS, px=PS)
    tok = torch.cat([feats @ head.in_image_w[k] + head.in_image_b[k], patches @ head.in_noise_w[k] + head.in_noise_b[k]], -1)
    xs.append(tok + head.branch_embed[k] if opts.get("branch_embed", True) else tok)
    ads.append((emb @ head.time_proj_w[k] + head.time_proj_b[k]).reshape(b, l, 6, D))
    e = F.gelu(head.layer_embed[k] @ head.film1_w[k] + head.film1_b[k]) @ head.film2_w[k] + head.film2_b[k]
    films.append(e.chunk(2, -1))
  cos, sin = gd.rope_cos_sin(GRID, 64)
  cos, sin = cos.repeat(l, 1), sin.repeat(l, 1)
  allb = list(range(K))

  def middle(xs):
    ad = head.mid_time_proj(emb).reshape(b, l, 6, head.mid_dim)
    pick = lambda cond: ad if cond == "frame" else ad.mean(1, keepdim=True)
    if head.mid == "shared":
      for blk, cond in zip(head.mid_blocks, head.mid_cond):
        xs = ref_block(blk, xs, [pick(cond)] * K, keep, cos, sin, lambda i: 0, allb, opts)
      return xs
    m = [head.merge(torch.cat(xs, -1))]
    for blk, cond in zip(head.mid_blocks, head.mid_cond):
      m = ref_block(blk, m, [pick(cond)], keep, cos, sin, lambda i: 0, [None], opts)
    return [xs[k] + m[0] @ head.unmerge_w[k] + head.unmerge_b[k] for k in range(K)]

  for j, (blk, cond) in enumerate(zip(head.blocks, head.cond)):
    if j == head.n_in and head.mid != "none":
      xs = middle(xs)
    if cond == "frame":
      xs = [xs[k] * (1 + films[k][0][None, :, None]) + films[k][1][None, :, None] for k in range(K)]
    a = [ads[k] if cond == "frame" else ads[k].mean(1, keepdim=True) for k in range(K)]
    xs = ref_block(blk, xs, a, keep, cos, sin, lambda i: i, allb, opts)
  if head.mid != "none" and head.n_in == len(head.blocks):
    xs = middle(xs)
  outs = [rearrange(xs[k] @ head.out_w[k] + head.out_b[k], "b l (h w) (c py px) -> b l c (h py) (w px)", h=GRID, w=GRID, py=PS, px=PS)
          for k in range(K)]
  return torch.cat(outs, 2)


# ---------------------------------------------------------------- config / defaults


def test_normalize():
  n = gd.normalize_split_branches(None)
  assert (n["branch_embed"], n["branch_rope"], n["branch_rope_freqs"], n["branch_bias"]) == (True, 0, (1, 2), False)
  assert gd.normalize_split_branches({"branch_rope": 4, "branch_rope_freqs": [1]})["branch_rope_freqs"] == (1,)
  for bad in ({"branch_rope": 3}, {"branch_rope": 8}, {"branch_rope_freqs": []}, {"branch_rope_freqs": [0]},
              {"branch_rope": 2, "branch_bias": True}):
    with pytest.raises(ValueError):
      gd.normalize_split_branches(bad)
  assert gd.BRANCH_BIAS_CHANNELS == (15, 31, 47, 63) and gd.BRANCH_ROPE_PAIRS[:2] == ((15, 31), (47, 63))
  # the given-up pairs are the lowest position frequencies: rope_cos_sin's angle per patch at those channels
  cos, sin = gd.rope_cos_sin(2, 64)
  ang = torch.atan2(sin[1], cos[1])                                                      # patch (0, 1): the column angle
  assert torch.allclose(ang[47], torch.tensor(100 ** (-15 / 16))) and torch.allclose(ang[46], torch.tensor(100 ** (-14 / 16)))
  assert ang[32:64].abs().min() == ang[47].abs()


@pytest.mark.parametrize("mid", list(MIDS))
def test_explicit_defaults_are_bit_identical(mid):
  """The keys at their defaults: the same parameters, init, output, gradients as without them (the cross-commit check against
  f9dbaf3 is bla/branch_id/off_equiv.py)."""
  feats, x_net, t = inputs(2)
  pack = gd.PackIndex(gd.token_keep(hit_masks()[:2], PS, "empty"))
  heads = [split_head(**MIDS[mid]), split_head(**MIDS[mid], branch_embed=True, branch_rope=0, branch_rope_freqs=(1, 2),
                                                branch_bias=False)]
  sa, sb = (h.state_dict() for h in heads)
  assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
  res = []
  for h in heads:
    out = h(feats, x_net, t, pack, branches=True)[1]
    out.square().sum().backward()
    res.append((out.detach(), [p.grad for p in h.parameters()]))
  # (the packed backward's index gathers accumulate in a nondeterministic order on the CPU: gradients equal up to rounding there;
  # the bit-for-bit gradient check is the cross-commit one on every token kept and the CUDA training gate)
  assert torch.equal(res[0][0], res[1][0]) and all(rel(a, b) < 1e-6 for a, b in zip(res[0][1], res[1][1]))


def test_config_wiring_and_refusals():
  for opt in OPTS.values():
    m = gd.GSDiffusionModel(model_cfg(split_branches={**SPLIT, **MIDS["merged"], **opt}, attention="global"), stats())
    h = m.head
    assert hasattr(h, "branch_embed") == opt.get("branch_embed", True) and h.branch_rope == opt.get("branch_rope", 0)
    assert all(hasattr(b, "branch_bias") == opt.get("branch_bias", False) for b in h.blocks)
    assert not any(hasattr(b, "branch_bias") for b in h.mid_blocks)                     # merged: never
  with pytest.raises(SystemExit, match="corrector"):
    gd.GSDiffusionModel(model_cfg(split_branches={**SPLIT, **MIDS["merged"], "branch_bias": True}, attention="global",
                                  corrector={"enabled": True}), stats())
  with pytest.raises(ValueError, match="geo_desc"):
    split_head(branch_rope=2, geo_desc={"enabled": True, "kind": "hand"})
  # attn patterns: only the joint blocks get the bias table
  h = split_head(attn_pattern="fact", branch_bias=True)
  assert [hasattr(b, "branch_bias") for b in h.blocks] == [True, False, False, True]
  # mid shared: its blocks too, sized by the number of branches
  h = split_head(**MIDS["shared"], branch_bias=True)
  assert all(b.branch_bias.shape == (1, 4, 4) for b in list(h.blocks) + list(h.mid_blocks))


def test_full_size_parameter_counts():
  count = lambda **kw: sum(p.numel() for p in gd.SplitBranchHead(1024, 6, 14, **kw).parameters())
  hb = dict(mid="merged", in_blocks=2, mid_blocks=4, mid_dim=2048, out_blocks=2)
  with torch.device("meta"):
    base = count(**hb)
    assert count(**hb, branch_rope=2) == base and count(**hb, branch_rope=4) == base
    assert count(**hb, branch_bias=True) == base + 4 * 16 * 16                                # 4 joint blocks x 16 heads x 4 x 4
    assert count(**hb, branch_embed=False) == base - 4 * 1024
    assert count(**hb, branch_embed=False, branch_bias=True) == base - 4096 + 1024
    a = dict(mid="shared", in_blocks=4, mid_blocks=12, out_blocks=2)
    assert count(**a, branch_bias=True) == count(**a) + 18 * 16 * 16                          # A: 6 branch + 12 shared blocks


# ---------------------------------------------------------------- branch_embed


@pytest.mark.parametrize("mid", list(MIDS))
def test_no_branch_embed(mid):
  """false: no parameter, every other parameter inits as the default's; the output is the default's with the embedding zeroed (bit
  for bit); forward and backward fine."""
  a, b = split_head(**MIDS[mid]), split_head(**MIDS[mid], branch_embed=False)
  sa, sb = a.state_dict(), b.state_dict()
  assert "branch_embed" in sa and "branch_embed" not in sb and list(sb) == [k for k in sa if k != "branch_embed"]
  assert all(torch.equal(sa[k], sb[k]) for k in sb)
  feats, x_net, t = inputs(2)
  pack = gd.PackIndex(gd.token_keep(hit_masks()[:2], PS, "empty"))
  with torch.no_grad():
    a.branch_embed.zero_()
    assert torch.equal(a(feats, x_net, t, pack), b(feats, x_net, t, pack))
  b(feats, x_net, t, pack).square().sum().backward()
  assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in b.parameters())


# ---------------------------------------------------------------- against the dense reference


@pytest.mark.parametrize("opt", list(OPTS))
@pytest.mark.parametrize("mid", list(MIDS))
def test_packed_matches_the_dense_reference(mid, opt):
  head = randomize_bias(split_head(**MIDS[mid], **OPTS[opt]))
  feats, x_net, t = inputs(4)
  keep = gd.token_keep(hit_masks(), PS, "empty")
  ref = ref_forward(head, feats, x_net, t, keep, OPTS[opt])
  br = head(feats, x_net, t, gd.PackIndex(keep), branches=True)[1]
  s = slot_keep(keep)
  assert rel(br * s, ref * s) < 1e-5
  # the reference with the options dropped differs (the options are not vacuous here)
  if opt != "noembed":
    plain = {k: v for k, v in OPTS[opt].items() if k == "branch_embed"}
    if "branch_bias" not in OPTS[opt]:
      assert rel(br * s, ref_forward(head, feats, x_net, t, keep, plain) * s) > 1e-4


@pytest.mark.parametrize("opt", ["rope2", "bias"])
@pytest.mark.parametrize("mid", list(MIDS))
def test_packed_gradients_match_the_dense_reference(mid, opt):
  head = randomize_bias(split_head(**MIDS[mid], **OPTS[opt]))
  feats, x_net, t = inputs(4)
  keep = gd.token_keep(hit_masks(), PS, "empty")
  s = slot_keep(keep)
  w = torch.randn(4, L, 16, H, H)
  grads = []
  for fn in (lambda x: ref_forward(head, feats, x, t, keep, OPTS[opt]),
             lambda x: head(feats, x, t, gd.PackIndex(keep), branches=True)[1]):
    head.zero_grad()
    x = x_net.clone().requires_grad_(True)
    (fn(x) * s * w).sum().backward()
    grads.append((x.grad * s, {n: p.grad.clone() for n, p in head.named_parameters()}))
  (gx0, gp0), (gx1, gp1) = grads
  assert rel(gx1, gx0) < 1e-5
  for n in gp0:
    assert rel(gp1[n], gp0[n]) < 1e-4, n
  if opt == "bias":
    assert all(gp1[n].abs().sum() > 0 for n in gp1 if n.endswith("branch_bias"))


@pytest.mark.parametrize("mid", list(MIDS))
def test_bias_at_init_is_the_60_channel_model(mid):
  """branch_bias at init (B = 0): exactly the model whose content q / k have 60 channels (the reference without a bias term: plain
  q_c . k_c / 8); the bias table is the only change relative to that."""
  head = split_head(**MIDS[mid], branch_bias=True)
  feats, x_net, t = inputs(4)
  keep = gd.token_keep(hit_masks(), PS, "empty")
  s = slot_keep(keep)
  br = head(feats, x_net, t, gd.PackIndex(keep), branches=True)[1]
  ref = ref_forward(head, feats, x_net, t, keep, {"branch_bias": True})
  assert rel(br * s, ref * s) < 1e-5
  # and differs from the 64-channel default (the same weights): the reserved channels are really out of the content
  plain = split_head(**MIDS[mid])
  plain.load_state_dict({k: v for k, v in head.state_dict().items() if not k.endswith("branch_bias")})
  assert rel(plain(feats, x_net, t, gd.PackIndex(keep), branches=True)[1] * s, br * s) > 1e-4


# ---------------------------------------------------------------- the logits


def _block(**kw):
  torch.manual_seed(0)
  blk = gd.SplitBlock(4, 128, 2)
  if kw.get("bias"):
    blk.add_branch_bias(4)
    with torch.no_grad():
      blk.branch_bias.copy_(torch.randn(2, 4, 4))
  return blk


def test_bias_appears_exactly_in_the_logits():
  """qkv's q . k / 8 = the 60-channel content logits / 8 + B[h, a, b]: every query row of branch a, every key row of branch b."""
  blk = _block(bias=True)
  t = 30
  h = torch.randn(4, t, 128)
  cos, sin = gd.rope_cos_sin(GRID, 64)
  pos = torch.randint(0, GRID * GRID, (t,))
  q, k, _ = blk.qkv(h, cos[pos], sin[pos])
  logit = torch.einsum("athd,bshd->habts", q, k) / 8                                     # (heads, a, b, T, T)
  qc, kc, _ = _block().qkv(h, cos[pos], sin[pos])                                         # the same weights, no bias: for the projection
  qr, kr, _ = _bmm_qkv(blk, h)
  ln = lambda z, w, b: F.layer_norm(z[..., CONTENT], (60,)) * w[:, None, None, CONTENT] + b[:, None, None, CONTENT]
  pad = lambda z: torch.zeros(*z.shape[:-1], 64).index_copy(-1, torch.tensor(CONTENT), z)
  qn = apply_rope(pad(ln(qr, blk.q_norm_w, blk.q_norm_b)), cos[pos], sin[pos])
  kn = apply_rope(pad(ln(kr, blk.k_norm_w, blk.k_norm_b)), cos[pos], sin[pos])
  content = torch.einsum("athd,bshd->habts", qn[..., CONTENT], kn[..., CONTENT]) / 8
  assert torch.allclose(logit, content + blk.branch_bias[:, :, :, None, None], atol=1e-5, rtol=0)
  assert not torch.allclose(qc, q)   # (the default's q uses all 64 channels)
  assert (q[..., list(gd.BRANCH_BIAS_CHANNELS)] == 8 * blk.branch_bias.permute(1, 0, 2)[:, None]).all()
  assert (k[..., list(gd.BRANCH_BIAS_CHANNELS)] == torch.eye(4)[:, None, None]).all()


def _bmm_qkv(blk, h):
  kk, t, d = h.shape
  return (torch.bmm(h, blk.qkv_w).reshape(kk, t, 3, blk.num_heads, d // blk.num_heads).unbind(2))


@pytest.mark.parametrize("pairs", [2, 4])
def test_branch_rope_logits_are_position_free(pairs):
  """The branch pairs' part of q . k does not change when the rows' patch positions change (and the other pairs' does); it depends
  on the two branches only through (theta_a - theta_b): branches (a, b) and (a + 1, b + 1) give the same pair logits for the same
  unrotated vectors."""
  blk = _block()
  t = 40
  h = torch.randn(4, t, 128)
  cos, sin = gd.rope_cos_sin(36, 64)                                                     # (the runs' 36 x 36 patch grid)
  pos = torch.randint(0, 36 * 36, (t,))
  ch = [c for pr in gd.BRANCH_ROPE_PAIRS[:pairs] for c in pr]
  other = [c for c in range(64) if c not in ch]
  logits = []
  for pp in (pos, torch.randint(0, 36 * 36, (t,))):   # (every row its own new position: a common shift is invisible to any RoPE)
    cb, sb = gd.branch_rope_tables(cos[pp], sin[pp], 4, pairs, (1, 2))
    q, k, _ = blk.qkv(h, cb, sb)
    logits.append([torch.einsum("athd,bshd->habts", q[..., c], k[..., c]) for c in (ch, other)])
  assert torch.allclose(logits[0][0], logits[1][0], atol=1e-5, rtol=0)
  assert not torch.allclose(logits[0][1], logits[1][1], atol=1e-3)
  # relative branch angle only: the same vectors u, w at branches (a, b) and (a + 1, b + 1)
  u, w = torch.randn(t, 2, 64), torch.randn(t, 2, 64)
  cb, sb = gd.branch_rope_tables(cos[pos], sin[pos], 4, pairs, (1, 2))
  rot = lambda z, j: gd._rope_rows(z, cb[j], sb[j])[..., ch]
  for a, b in ((0, 1), (1, 3), (2, 2)):
    d0 = (rot(u, a) * rot(w, b)).sum(-1)
    d1 = (rot(u, (a + 1) % 4) * rot(w, (b + 1) % 4)).sum(-1)
    assert torch.allclose(d0, d1, atol=1e-5)
  # different relative branches give different pair logits (the axis carries the branch)
  assert not torch.allclose((rot(u, 0) * rot(w, 0)).sum(-1), (rot(u, 0) * rot(w, 1)).sum(-1), atol=1e-3)


def test_branch_rope_tables():
  cos, sin = gd.rope_cos_sin(GRID, 64)
  pos = torch.arange(10)
  cb, sb = gd.branch_rope_tables(cos[pos], sin[pos], 4, 4, (1, 2))
  ch = [c for pr in gd.BRANCH_ROPE_PAIRS for c in pr]
  other = [c for c in range(64) if c not in ch]
  assert torch.equal(cb[:, :, other], cos[pos][None, :, other].expand(4, -1, -1))
  for j in range(4):
    for m, f in enumerate((1, 2, 1, 2)):
      for c in gd.BRANCH_ROPE_PAIRS[m]:
        assert torch.allclose(cb[j, :, c], torch.tensor(math.cos(f * 2 * math.pi * j / 4)), atol=1e-6)
        assert torch.allclose(sb[j, :, c], torch.tensor(math.sin(f * 2 * math.pi * j / 4)), atol=1e-6)


# ---------------------------------------------------------------- the model / sampler


@pytest.mark.parametrize("opt", ["rope2", "noembed_bias"])
def test_model_loss_sampler_state_dict(tmp_path, opt):
  cfg = model_cfg(split_branches={**SPLIT, **MIDS["merged"], **OPTS[opt]}, attention="global", token_drop="empty")
  torch.manual_seed(0)
  m = gd.GSDiffusionModel(cfg, stats())
  m._feats = lambda f: f
  randomize_bias(m.head)
  feats, _, _ = inputs(2)
  hit = hit_masks()[:2]
  loss, parts, counts = m.training_loss(feats, hit, torch.randn(2, gd.CHANNELS, L, H, H), seeds=[3, 4])
  loss.backward()
  assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.head.parameters())
  torch.save(m.state_dict(), tmp_path / "m.pt")
  torch.manual_seed(5)
  fresh = gd.GSDiffusionModel(cfg, stats())
  fresh._feats = lambda f: f
  fresh.load_state_dict(torch.load(tmp_path / "m.pt"), strict=True)
  a, b = m.sample(feats, hit, seeds=[1, 2], steps=2), fresh.sample(feats, hit, seeds=[1, 2], steps=2)
  assert all(torch.equal(a[k], b[k]) for k in a)


# ---------------------------------------------------------------- CUDA


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (varlen flash)")
@pytest.mark.parametrize("opt", list(OPTS))
@pytest.mark.parametrize("mid", list(MIDS))
def test_varlen_bf16_matches_fp32(mid, opt):
  head = randomize_bias(split_head(device="cpu", **MIDS[mid], **OPTS[opt])).cuda()
  head.checkpoint_activations = True
  feats, x_net, t = inputs(4, device="cuda")
  keep = gd.token_keep(hit_masks().cuda(), PS, "empty")
  pack = gd.PackIndex(keep)
  with torch.no_grad():
    ref = head(feats, x_net, t, pack)
  x = x_net.clone().requires_grad_(True)
  with torch.autocast("cuda", dtype=torch.bfloat16):
    out = head(feats, x, t, pack)
  out.float().sum().backward()
  s = slot_keep(keep.cpu()).cuda()
  assert rel(out.float() * s, ref * s) < 0.03 and torch.isfinite(x.grad).all()
  assert all(p.grad is None or torch.isfinite(p.grad).all() for p in head.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (varlen flash)")
def test_bias_exact_under_flash():
  """The varlen flash kernel (bf16) sees the bias exactly: one joint block, the same q / k content, B vs B + c on one (a, b)
  pair of one head changes that head's logits of exactly those pairs by c: checked through the attention's output against a
  dense bf16-input fp32 reference with the explicit additive bias."""
  torch.manual_seed(0)
  blk = gd.SplitBlock(4, 128, 2).cuda()
  blk.add_branch_bias(4)
  with torch.no_grad():
    blk.branch_bias.copy_(torch.randn(2, 4, 4, device="cuda").bfloat16().float())   # bf16-representable: 8 B exact in bf16
  t = 50
  h = torch.randn(4, t, 128, device="cuda")
  cos, sin = gd.rope_cos_sin(GRID, 64)
  pos = torch.randint(0, GRID * GRID, (t,))
  cos, sin = cos[pos].cuda(), sin[pos].cuda()
  with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    q, k, v = blk.qkv(h, cos, sin)
    joint = lambda z: z.transpose(0, 1).reshape(t * 4, *z.shape[2:])
    cu = torch.tensor([0, 4 * t], dtype=torch.int32, device="cuda")
    out = gd.segment_attention(joint(q), joint(k), joint(v), cu, 4 * t).float()          # (4 T, heads, 64)
  qb, kb, vb = (joint(z).bfloat16().float() for z in (q, k, v))
  br = torch.arange(4, device="cuda").repeat(t)                                            # the joint row order's branches
  qc, kc = qb[..., CONTENT], kb[..., CONTENT]
  logit = torch.einsum("ihd,jhd->hij", qc, kc) / 8 + blk.branch_bias[:, br][:, :, br]
  ref = torch.einsum("hij,jhd->ihd", logit.softmax(-1), vb)
  assert rel(out, ref) < 1e-2
  # without the bias term the reference is clearly further off
  ref0 = torch.einsum("hij,jhd->ihd", (torch.einsum("ihd,jhd->hij", qc, kc) / 8).softmax(-1), vb)
  assert rel(out, ref0) > 3 * rel(out, ref)
