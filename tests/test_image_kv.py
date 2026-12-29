"""diffusion.image_cond kv: the image features as P image tokens per sample (one per image patch, background included, the backbone's
distinct mix sets concatenated) appended to every attention block as extra keys / values only. The default (concat, or no key) is
the model bit for bit as before; the packed varlen head (separate cu_seqlens for queries and keys) equals an independent dense
reference with an explicit per-sample key mask (grid keys of the kept tokens + the sample's image keys), forward and gradients,
for the split head and the hybrids (mid shared | merged), with a sample without any kept token in the batch; every block gets the
same image tokens (never updated); the output depends on the features, the gradients reach every block's image K / V; the null
condition; the single trunk (attention global); the model (loss, sampler with hidden_shift, decode, checkpoint round trip); the
narrow hybrid B (768 / 1536) and the baseline layout at full size; bf16 varlen on CUDA."""
import pytest
import torch
import torch.nn.functional as F
from einops import rearrange

import gs_diffusion as gd
from gs_decoder import apply_rope
from tests.test_cond_dropout import model_cfg, stats
from tests.test_split_branches import MIDS, SPLIT, inputs, slot_keep
from tests.test_token_drop import FEAT, GRID, L, P, PS, hit_masks, rel

H = GRID * PS
LAYERS = (0, 1)   # the image tokens' layers at test size (first_rest's two mix sets)


@pytest.fixture(autouse=True)
def no_tf32():
  saved = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
  torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
  yield
  torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


def kv_head(seed=0, device="cpu", randomize=True, **kw):
  torch.manual_seed(seed)
  head = gd.SplitBranchHead(FEAT, L, patch_size=PS, dim=SPLIT["dim"], num_blocks=SPLIT["num_blocks"], image_dim=SPLIT["image_dim"],
                            image_cond="kv", image_layers=LAYERS, **kw).to(device)
  if randomize:
    g = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():
      for n, p in head.named_parameters():
        if n.endswith(("ls1", "ls2")):
          p.fill_(1.0)
        elif n.endswith(("out_w", "out_b", "film2_w", "film2_b", "unmerge_w", "unmerge_b", "img_k_norm_w", "img_k_norm_b")):
          p.copy_((1.0 if "img_k_norm_w" in n else 0.0) + 0.05 * torch.randn(p.shape, generator=g))
  return head


def keep_with_empty_sample():
  """token_keep of hit_masks, sample 1 without any kept token (its segment is absent from cu_global)."""
  keep = gd.token_keep(hit_masks(), PS, "empty")
  keep[1] = False
  return keep


# ---------------------------------------------------------------- the dense reference

def ref_image_kv(blk, f, cos, sin):
  """f (B, P, F') -> k, v (B, P, heads, hd) from blk's image parameters, written out."""
  d = blk.norm1_w.shape[1]
  kv = (f @ blk.img_kv_w + blk.img_kv_b).reshape(*f.shape[:2], 2, blk.num_heads, d // blk.num_heads)
  k = F.layer_norm(kv[:, :, 0], (kv.shape[-1],)) * blk.img_k_norm_w + blk.img_k_norm_b
  return apply_rope(k, cos, sin), kv[:, :, 1]


def ref_block(blk, xs, ads, keep, cos, sin, pidx, img):
  """One block on the dense tokens xs (a list of (B, L, P, D)): ONE SDPA per sample over [every entry's grid keys | the sample's P
  image keys], the dropped grid tokens masked (explicit key mask; a query also sees its own key, so a dropped query's row is
  finite); img = (f (B, P, F'), cos_p, sin_p (P, hd))."""
  b, l, p, _ = xs[0].shape
  ln = lambda x, w, bb: F.layer_norm(x, (x.shape[-1],)) * w + bb
  n = len(xs) * l * p
  ki, vi = ref_image_kv(blk, *img)
  qs, ks, vs, mods = [], [], [], []
  for i, x in enumerate(xs):
    k, D = pidx(i), x.shape[-1]
    mod = [m[:, :, None] for m in (blk.modulation[k] + ads[i]).unbind(2)]
    mods.append(mod)
    h = ln(x, blk.norm1_w[k], blk.norm1_b[k]) * (1 + mod[1]) + mod[0]
    q, kk, v = (h.reshape(b, l * p, D) @ blk.qkv_w[k]).reshape(b, l * p, 3, blk.num_heads, -1).unbind(2)
    q, kk = ln(q, blk.q_norm_w[k], blk.q_norm_b[k]), ln(kk, blk.k_norm_w[k], blk.k_norm_b[k])
    qs.append(apply_rope(q, cos, sin))
    ks.append(apply_rope(kk, cos, sin))
    vs.append(v)
  q, k_, v = torch.cat(qs, 1), torch.cat(ks + [ki], 1), torch.cat(vs + [vi], 1)
  grid_ok = keep.reshape(b, l * p).repeat(1, len(xs))                               # (B, n)
  key_ok = torch.cat([grid_ok, torch.ones(b, p, dtype=torch.bool)], 1)              # every image key valid
  own = torch.cat([torch.eye(n, dtype=torch.bool), torch.zeros(n, p, dtype=torch.bool)], 1)
  m = key_ok[:, None, None, :] | own[None, None]
  y = F.scaled_dot_product_attention(q.transpose(1, 2), k_.transpose(1, 2), v.transpose(1, 2), attn_mask=m).transpose(1, 2)
  y = y.reshape(b, len(xs), l, p, -1)
  out = []
  for i, x in enumerate(xs):
    k, mod = pidx(i), mods[i]
    x = x + blk.ls1[k] * (y[:, i] @ blk.proj_w[k] + blk.proj_b[k]) * mod[2]
    h = ln(x, blk.norm2_w[k], blk.norm2_b[k]) * (1 + mod[4]) + mod[3]
    out.append(x + blk.ls2[k] * ((F.gelu(h @ blk.fc1_w[k] + blk.fc1_b[k]) @ blk.fc2_w[k] + blk.fc2_b[k]) * mod[5]))
  return out


def ref_forward(head, feats, x_net, t, keep):
  b, l, p, _ = feats.shape
  K, D = head.k, head.dim
  feats = (feats - feats.mean((1, 2, 3), keepdim=True)) / (feats.var((1, 2, 3), keepdim=True, unbiased=False) + 1e-6).sqrt()
  feats = feats * head.img_token_scale
  f = torch.cat([feats[:, i] for i in head.image_layers], -1)                         # (B, P, F')
  emb = F.silu(head.time_embed(gd.sinusoidal_embedding(t.reshape(-1) * 1000.0, head.t_embed_channels)))
  xs, ads, films = [], [], []
  for k, (_, chans) in enumerate(gd.SPLIT_BRANCHES):
    patches = rearrange(x_net[:, :, list(chans)], "b l c (h py) (w px) -> b l (h w) (c py px)", py=PS, px=PS)
    xs.append(patches @ head.in_noise_w[k] + head.in_noise_b[k] + head.branch_embed[k])   # no image at the input
    ads.append((emb @ head.time_proj_w[k] + head.time_proj_b[k]).reshape(b, l, 6, D))
    e = F.gelu(head.layer_embed[k] @ head.film1_w[k] + head.film1_b[k]) @ head.film2_w[k] + head.film2_b[k]
    films.append(e.chunk(2, -1))
  cos_p, sin_p = head._rope_tables(GRID, feats.device)
  img = (f, cos_p, sin_p)
  cos, sin = cos_p.repeat(l, 1), sin_p.repeat(l, 1)

  def middle(xs):
    ad = head.mid_time_proj(emb).reshape(b, l, 6, head.mid_dim)
    pick = lambda cond: ad if cond == "frame" else ad.mean(1, keepdim=True)
    if head.mid == "shared":
      for blk, cond in zip(head.mid_blocks, head.mid_cond):
        xs = ref_block(blk, xs, [pick(cond)] * K, keep, cos, sin, lambda i: 0, img)
      return xs
    m = [head.merge(torch.cat(xs, -1))]
    for blk, cond in zip(head.mid_blocks, head.mid_cond):
      m = ref_block(blk, m, [pick(cond)], keep, cos, sin, lambda i: 0, img)
    return [xs[k] + m[0] @ head.unmerge_w[k] + head.unmerge_b[k] for k in range(K)]

  for j, (blk, cond) in enumerate(zip(head.blocks, head.cond)):
    if j == head.n_in and head.mid != "none":
      xs = middle(xs)
    if cond == "frame":
      xs = [xs[k] * (1 + films[k][0][None, :, None]) + films[k][1][None, :, None] for k in range(K)]
    a = [ads[k] if cond == "frame" else ads[k].mean(1, keepdim=True) for k in range(K)]
    xs = ref_block(blk, xs, a, keep, cos, sin, lambda i: i, img)
  if head.mid != "none" and head.n_in == len(head.blocks):
    xs = middle(xs)
  outs = [rearrange(xs[k] @ head.out_w[k] + head.out_b[k], "b l (h w) (c py px) -> b l c (h py) (w px)", h=GRID, w=GRID, py=PS, px=PS)
          for k in range(K)]
  return torch.cat(outs, 2)


# ---------------------------------------------------------------- default = as before

def _model(seed=0, **d):
  torch.manual_seed(seed)
  m = gd.GSDiffusionModel(model_cfg(**d), stats())
  m._feats = lambda f: f
  return m


ARCHS = {
  "trunk": dict(dim=64, in_proj="split", in_proj_image_dim=16, attention="global", token_drop="empty"),
  "split": dict(split_branches=SPLIT, attention="global", token_drop="empty"),
  "hybridA": dict(split_branches={**SPLIT, **MIDS["shared"]}, attention="global", token_drop="empty"),
  "hybridB": dict(split_branches={**SPLIT, **MIDS["merged"]}, attention="global", token_drop="empty"),
}


@pytest.mark.parametrize("arch", list(ARCHS))
def test_default_concat_is_bit_for_bit_the_config_without_the_key(arch):
  """image_cond concat == no key: the same parameters (names, init), loss, gradients and sample, exactly. (Against the code before
  the key: the cluster's equivalence gate, bdb9632 vs this commit on the 7103 config, and the old-tree check of the report.)"""
  a, b = _model(**ARCHS[arch]), _model(**ARCHS[arch], image_cond="concat")
  sa, sb = a.state_dict(), b.state_dict()
  assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
  assert not any("img_" in k for k in sa)
  feats, _, _ = inputs(2)
  hit = hit_masks()[:2]
  x0_raw = torch.randn(2, gd.CHANNELS, L, H, H)
  la, lb = a.training_loss(feats, hit, x0_raw, seeds=[3, 4])[0], b.training_loss(feats, hit, x0_raw, seeds=[3, 4])[0]
  assert torch.equal(la, lb)
  la.backward(), lb.backward()
  ga, gb = dict(a.named_parameters()), dict(b.named_parameters())
  assert all((ga[k].grad is None and gb[k].grad is None) or torch.equal(ga[k].grad, gb[k].grad) for k in ga)
  sa_, sb_ = a.sample(feats, hit, seeds=[1, 2], steps=2), b.sample(feats, hit, seeds=[1, 2], steps=2)
  assert all(torch.equal(sa_[k], sb_[k]) for k in sa_)


def test_config_refusals():
  with pytest.raises(SystemExit):
    _model(image_cond="cross")
  with pytest.raises(ValueError):   # the trunk: global attention only
    _model(dim=64, attention="frame_ray_global", image_cond="kv")
  with pytest.raises(ValueError):   # branch / patch blocks
    _model(split_branches={**SPLIT, "attn_pattern": "alt"}, attention="global", image_cond="kv")
  with pytest.raises(SystemExit):
    _model(split_branches=SPLIT, attention="global", image_cond="kv", corrector={"enabled": True})


def test_image_layers_of_the_backbone():
  class B:
    pass
  b = B()
  b.layer_sets = [0, 1, 1, 1, 1, 1]
  assert gd.image_layers(b, 6) == (0, 1)
  b.layer_sets = None
  assert gd.image_layers(b, 6) == (0,)
  b.layer_sets = list(range(6))
  assert gd.image_layers(b, 6) == tuple(range(6))
  assert gd.image_layers(torch.nn.Identity(), 6) == tuple(range(6))


# ---------------------------------------------------------------- the split head / hybrids

def test_kv_parameters():
  h = kv_head(randomize=False, **MIDS["merged"])
  assert not hasattr(h, "in_image_w") and h.in_noise_w.shape == (4, 4 * PS * PS, 64)
  for blk in h.blocks:
    assert blk.img_kv_w.shape == (len(LAYERS) * FEAT, 2 * 64) and blk.img_k_norm_w.shape == (64,)
  for blk in h.mid_blocks:
    assert blk.img_kv_w.shape == (len(LAYERS) * FEAT, 2 * 128)


@pytest.mark.parametrize("which", ["partial", "empty_sample", "all"])
@pytest.mark.parametrize("mid", list(MIDS))
def test_kv_packed_matches_the_dense_reference(which, mid):
  head = kv_head(**MIDS[mid])
  feats, x_net, t = inputs(4)
  keep = {"partial": gd.token_keep(hit_masks(), PS, "empty"), "empty_sample": keep_with_empty_sample(),
          "all": torch.ones(4, L, P, dtype=torch.bool)}[which]
  ref = ref_forward(head, feats, x_net, t, keep)
  _, br = head(feats, x_net, t, gd.PackIndex(keep), branches=True)
  s = slot_keep(keep)
  assert rel(br * s, ref * s) < 1e-5
  if which == "all":
    assert torch.equal(head(feats, x_net, t, branches=True)[1], br)


@pytest.mark.parametrize("mid", list(MIDS))
def test_kv_packed_gradients_match_the_dense_reference(mid):
  head = kv_head(**MIDS[mid])
  feats, x_net, t = inputs(4)
  keep = keep_with_empty_sample()
  s = slot_keep(keep)
  w = torch.randn(4, L, 16, H, H)
  grads = []
  for fn in (lambda f: ref_forward(head, f, x_net, t, keep), lambda f: head(f, x_net, t, gd.PackIndex(keep), branches=True)[1]):
    head.zero_grad()
    f = feats.clone().requires_grad_(True)
    (fn(f) * s * w).sum().backward()
    grads.append((f.grad, {n: p.grad.clone() for n, p in head.named_parameters() if p.grad is not None}))
  (gf0, gp0), (gf1, gp1) = grads
  assert rel(gf1, gf0) < 1e-5 and gf1.abs().sum() > 0
  assert set(gp0) == set(gp1)
  for n in gp0:
    assert rel(gp1[n], gp0[n]) < 1e-4, n
  for blk in list(head.blocks) + list(getattr(head, "mid_blocks", [])):   # every block's image K / V gets a gradient
    assert blk.img_kv_w.grad.abs().sum() > 0 and blk.img_k_norm_w.grad.abs().sum() > 0


@pytest.mark.parametrize("mid", list(MIDS))
def test_samples_are_independent(mid):
  """Each sample attends only to its own image keys (the cu_seqlens_k pairing): a sample alone == that sample in the batch."""
  head = kv_head(**MIDS[mid])
  feats, x_net, t = inputs(4)
  keep = keep_with_empty_sample()
  with torch.no_grad():
    full = head(feats, x_net, t, gd.PackIndex(keep), branches=True)[1]
    for i in (0, 2, 3):
      one = head(feats[i:i + 1], x_net[i:i + 1], t[i:i + 1], gd.PackIndex(keep[i:i + 1]), branches=True)[1]
      s = slot_keep(keep[i:i + 1])
      assert rel(full[i:i + 1] * s, one * s) < 1e-5


@pytest.mark.parametrize("mid", list(MIDS))
def test_image_tokens_fixed_and_the_output_depends_on_them(mid, monkeypatch):
  head = kv_head(**MIDS[mid])
  feats, x_net, t = inputs(2)
  keep = gd.token_keep(hit_masks()[:2], PS, "empty")
  seen = []
  orig = gd.SplitBlock.image_kv
  monkeypatch.setattr(gd.SplitBlock, "image_kv", lambda self, f, c, s_: seen.append(f) or orig(self, f, c, s_))
  with torch.no_grad():
    a = head(feats, x_net, t, gd.PackIndex(keep))
  n_blocks = len(head.blocks) + len(getattr(head, "mid_blocks", []))
  assert len(seen) == n_blocks and all(f is seen[0] for f in seen)               # one tensor, never updated between blocks
  z = (feats - feats.mean((1, 2, 3), keepdim=True)) / (feats.var((1, 2, 3), keepdim=True, unbiased=False) + 1e-6).sqrt()
  assert torch.equal(seen[0], gd.image_rows(z * head.img_token_scale, LAYERS))
  f2 = feats.clone()
  f2[:, 1] += torch.randn_like(f2[:, 1])                                           # layer 1's mix set only
  with torch.no_grad():
    b = head(f2, x_net, t, gd.PackIndex(keep))
  s = slot_keep(keep)
  assert rel(a * s, b * s) > 1e-4                                                   # (fp noise ~1e-7)


def test_null_condition_ignores_the_image():
  head = kv_head(**MIDS["merged"])
  feats, x_net, t = inputs(2)
  pack = gd.PackIndex(gd.token_keep(hit_masks()[:2], PS, "empty"))
  unc = torch.tensor([True, False])
  with torch.no_grad():
    a = head(feats, x_net, t, pack, uncond=unc)
    b = head(feats + torch.randn_like(feats), x_net, t, pack, uncond=unc)
  assert torch.equal(a[0], b[0]) and not torch.equal(a[1], b[1])


# ---------------------------------------------------------------- the single trunk

def trunk(seed=0, image_cond="kv"):
  torch.manual_seed(seed)
  h = gd.DiffusionHead(FEAT, L, patch_size=PS, dim=64, num_blocks=3, attention="global", image_cond=image_cond,
                       image_layers=LAYERS, checkpoint_activations=True)
  g = torch.Generator().manual_seed(seed + 100)
  with torch.no_grad():
    for n, p in h.named_parameters():
      if n.endswith(("ls1", "ls2")):
        p.fill_(1.0)
      elif n.startswith(("out.", "trunk.film.2")):
        p.copy_(0.05 * torch.randn(p.shape, generator=g))
  return h


def test_trunk_kv():
  h = trunk()
  assert not hasattr(h, "in_proj_image") and h.in_proj is None and h.in_proj_noise.in_features == gd.CHANNELS * PS * PS
  assert h.trunk.blocks[0].img_kv.weight.shape == (128, len(LAYERS) * FEAT)
  feats, x_net, t = inputs(4)
  every = torch.ones(4, L, P, dtype=torch.bool)
  with torch.no_grad():
    dense = h(feats, x_net, t)                                                       # SDPA with the image keys concatenated
    packed = h(feats, x_net, t, gd.PackIndex(every))                                 # varlen layout, every token kept
  assert rel(packed, dense) < 1e-5
  keep = keep_with_empty_sample()
  with torch.no_grad():
    full = h(feats, x_net, t, gd.PackIndex(keep))
    for i in (0, 2, 3):
      one = h(feats[i:i + 1], x_net[i:i + 1], t[i:i + 1], gd.PackIndex(keep[i:i + 1]))
      s = slot_keep(keep[i:i + 1])
      assert rel(full[i:i + 1] * s, one * s) < 1e-5
  f = feats.clone().requires_grad_(True)
  out = h(f, x_net, t, gd.PackIndex(keep))
  (out * slot_keep(keep)).square().sum().backward()
  assert f.grad.abs().sum() > 0 and all(b.img_kv.weight.grad.abs().sum() > 0 for b in h.trunk.blocks)


# ---------------------------------------------------------------- the model

@pytest.mark.parametrize("arch", list(ARCHS))
def test_model_loss_sampler_and_round_trip(arch, tmp_path):
  m = _model(**ARCHS[arch], image_cond="kv")
  assert m.image_cond == "kv" and m.head.image_layers == tuple(range(L))          # (Identity backbone: every layer)
  with torch.no_grad():   # (a fresh readout is zero: no gradient into the blocks)
    for n, p in m.head.named_parameters():
      if n in ("out.weight", "out_w"):
        p.normal_(0, 0.05)
  feats, _, _ = inputs(2)
  hit = hit_masks()[:2]
  x0_raw = torch.randn(2, gd.CHANNELS, L, H, H)
  loss = m.training_loss(feats, hit, x0_raw, seeds=[3, 4])[0]
  loss.backward()
  assert torch.isfinite(loss) and any("img_kv" in n and p.grad is not None and p.grad.abs().sum() > 0
                                      for n, p in m.named_parameters())
  for kw in ({}, {"hidden_shift": 32.0}):
    g = m.sample(feats, hit, seeds=[1, 2], steps=3, **kw)
    assert all(torch.isfinite(v).all() for v in g.values())
  torch.save(m.state_dict(), tmp_path / "m.pt")
  fresh = _model(seed=5, **ARCHS[arch], image_cond="kv")
  fresh.load_state_dict(torch.load(tmp_path / "m.pt"), strict=True)
  a, b = m.sample(feats, hit, seeds=[1, 2], steps=2), fresh.sample(feats, hit, seeds=[1, 2], steps=2)
  assert all(torch.equal(a[k], b[k]) for k in a)
  with pytest.raises(RuntimeError):   # a concat checkpoint does not load into kv (and back)
    _model(**ARCHS[arch]).load_state_dict(m.state_dict(), strict=True)


# ---------------------------------------------------------------- full size: hybrid B at 1024 / 2048 and the narrow 768 / 1536, 512 / 1024

def hybrid_b(dim, mid_dim, image_cond="kv", **kw):
  return gd.SplitBranchHead(1024, 6, 14, dim=dim, image_dim=256, mid="merged", in_blocks=2, mid_blocks=4, mid_dim=mid_dim,
                            out_blocks=2, image_cond=image_cond, image_layers=(0, 1) if image_cond == "kv" else None, **kw)


def n_params(m):
  return sum(p.numel() for p in m.parameters())


@pytest.mark.parametrize("dim,mid_dim", [(1024, 2048), (768, 1536), (512, 1024)])
def test_full_size_layout(dim, mid_dim):
  with torch.device("meta"):
    h, base = hybrid_b(dim, mid_dim), hybrid_b(dim, mid_dim, "concat")
  assert h.num_heads == dim // 64 and all(b.num_heads == dim // 64 for b in h.blocks)
  assert all(b.num_heads == mid_dim // 64 for b in h.mid_blocks)
  assert h.in_noise_w.shape == (4, 784, dim) and not hasattr(h, "in_image_w")
  assert (h.merge.in_features, h.merge.out_features) == (4 * dim, mid_dim) and h.unmerge_w.shape == (4, mid_dim, dim)
  assert h.time_proj_w.shape == (4, dim, 6 * dim) and h.mid_time_proj.out_features == 6 * mid_dim
  assert h.film2_w.shape == (4, dim, 2 * dim) and h.out_w.shape == (4, dim, 784)
  assert all(b.img_kv_w.shape == (2048, 2 * dim) for b in h.blocks)
  assert all(b.img_kv_w.shape == (2048, 2 * mid_dim) for b in h.mid_blocks)
  added = sum(p.numel() for n, p in h.named_parameters() if ".img_" in n)
  removed = base.in_image_w.numel() + base.in_image_b.numel()
  assert n_params(h) == n_params(base) - removed + 4 * 785 * 256 + added   # (in_noise: 784 -> dim instead of dim - 256, + bias)
  print(f"\nhybrid B {dim}/{mid_dim}: concat {n_params(base):,} kv {n_params(h):,} (added image K/V {added:,}, removed in_image "
        f"{removed:,})")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (varlen flash)")
@pytest.mark.parametrize("mid", list(MIDS))
def test_varlen_bf16_matches_fp32(mid):
  head = kv_head(device="cuda", **MIDS[mid])
  head.checkpoint_activations = True
  feats, x_net, t = inputs(4, device="cuda")
  keep = keep_with_empty_sample().cuda()
  pack = gd.PackIndex(keep)
  with torch.no_grad():
    ref = head(feats, x_net, t, pack)
  f = feats.clone().requires_grad_(True)
  with torch.autocast("cuda", dtype=torch.bfloat16):
    out = head(f, x_net, t, pack)
  out.float().sum().backward()
  s = slot_keep(keep.cpu()).cuda()
  assert rel(out.float() * s, ref * s) < 0.03 and torch.isfinite(f.grad).all() and f.grad.abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (varlen flash)")
@pytest.mark.parametrize("dim,mid_dim", [(1024, 2048), (768, 1536), (512, 1024)])
def test_full_size_cuda_forward_backward(dim, mid_dim):
  """The real layout (36 x 36 patches, 6 layers, first_rest's 2 sets) on CUDA in bf16, checkpointed: finite, the image K / V of
  every block trained; bf16 vs fp32 of the same weights."""
  torch.manual_seed(0)
  head = hybrid_b(dim, mid_dim, checkpoint_activations=True).cuda()
  with torch.no_grad():   # (a fresh readout / unmerge is zero: no gradient into the blocks / the middle)
    head.out_w.normal_(0, 0.02)
    head.unmerge_w.normal_(0, 0.02)
  g = torch.Generator().manual_seed(0)
  b = 2
  feats = torch.randn(b, 6, 1296, 1024, generator=g).cuda()
  x_net = torch.randn(b, 6, gd.CHANNELS, 504, 504, generator=g).cuda()
  t = torch.rand(b, 6, generator=g).cuda()
  depth = torch.randint(0, 7, (b, 504, 504), generator=g)
  hit = (torch.arange(6)[None, :, None, None] < depth[:, None]).cuda()
  pack = gd.PackIndex(gd.token_keep(hit, 14, "empty"))
  with torch.autocast("cuda", dtype=torch.bfloat16):
    out = head(feats, x_net, t, pack)
  out.float().square().mean().backward()
  assert torch.isfinite(out).all()
  for blk in list(head.blocks) + list(head.mid_blocks):
    assert blk.img_kv_w.grad.abs().sum() > 0
  with torch.no_grad():
    ref = head(feats, x_net, t, pack)
  assert rel(out.float(), ref) < 0.03


@pytest.mark.parametrize("dim", [1024, 768])
def test_full_size_plain_split8_layout(dim):
  """The plain split head (mid none, 8 joint branch blocks) with kv: heads of 64, the noise-only input at the full width, one image
  K / V per block (shared by the branches); the concat model at 1024 is the plain split 8 run's 449,053,760."""
  kw = dict(dim=dim, num_blocks=8, image_dim=256, attn_pattern="joint", opacity_in=("offset", "colour", "scale"))
  with torch.device("meta"):
    h = gd.SplitBranchHead(1024, 6, 14, image_cond="kv", image_layers=(0, 1), **kw)
    base = gd.SplitBranchHead(1024, 6, 14, **kw)
  assert h.mid == "none" and len(h.blocks) == 8 and all(b.num_heads == dim // 64 and b.attn == "joint" for b in h.blocks)
  assert h.in_noise_w.shape == (4, 784, dim) and not hasattr(h, "in_image_w") and h.out_w.shape == (4, dim, 784)
  assert all(b.img_kv_w.shape == (2048, 2 * dim) for b in h.blocks)
  added = sum(p.numel() for n, p in h.named_parameters() if ".img_" in n)
  assert n_params(h) == n_params(base) - 1_049_600 + 4 * 785 * 256 + added
  if dim == 1024:
    assert n_params(base) == 449_053_760
  print(f"\nplain split 8 x {dim}: concat {n_params(base):,} kv {n_params(h):,} (added image K/V {added:,})")
