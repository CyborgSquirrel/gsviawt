"""diffusion.split_branches.opacity_in: the branches of the split head that predict the opacity. The default ([offset, colour, scale])
is the head as before (its parameters, init, outputs and loss: the golden tests); [colour]: the opacity predicted by the colour branch
only -- 14 branch outputs, the merged opacity = the colour branch's (no mean), the x0 loss = the plain masked MSE over the 14 channels,
gradients into the opacity only through the colour branch (the offset / scale branches' padded 4th input / readout slots get none);
with the fill (T1 dead, push-pull), rot_form bk, the corrector (on / off, residual), the speed-ups (fast loss parts), the sampler
(lockstep, hidden_shift) and the checkpoint refusals (another opacity_in is refused, strict or not)."""
import os
import sys
import types

import pytest
import torch
from omegaconf import OmegaConf

import gs_diffusion as gd
import train_gs
import eval_diffusion

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden"))
import make_corrector_split_golden as sg  # noqa: E402
from test_corrector import no_tf32  # noqa: E402,F401  (the autouse fixture, here too)

base = sg.base
L, H, PS = sg.L, sg.H, base.PS
COL = ["colour"]
DEAD = {"mode": "on", "nohit": True, "free": "dead", "opacity_threshold": 0.01}   # T1 dead, push-pull (method default)
BK = {"scale_order": "sorted", "scale_floor_px": 0.1, "scale_floor_mode": "max", "rot_form": "bk"}
CORR = {"enabled": True, "num_blocks": 2, "photom": "both", "residual": False}
_ALL = os.path.join(base.ROOT, "conf", "speedups", "all.yaml")


def tensors(d):
  """The floating-point tensors of a sample's dict."""
  return {k: v for k, v in d.items() if torch.is_tensor(v) and v.is_floating_point()}


def build(opacity_in=None, token_drop="empty", speedups=False, **diffusion):
  cfg = sg.split_cfg(token_drop=token_drop, **diffusion)
  if opacity_in is not None:
    cfg.diffusion.split_branches.opacity_in = opacity_in
  if speedups:
    cfg.speedups = OmegaConf.load(_ALL)
  torch.manual_seed(0)
  m = gd.GSDiffusionModel(cfg, base.stats())
  sg.perturb(m.head, 1)
  if m.has_corrector:
    sg.perturb(m.corrector, 9)
  m._feats = lambda f: f
  return m


# ---------------------------------------------------------------- config / layout


def test_normalize_opacity_in():
  assert gd.normalize_split_branches(None)["opacity_in"] == ("offset", "colour", "scale")
  assert gd.normalize_split_branches({"opacity_in": ["colour"]})["opacity_in"] == ("colour",)
  assert gd.normalize_split_branches({"opacity_in": "colour"})["opacity_in"] == ("colour",)
  assert gd.normalize_split_branches({"opacity_in": ["scale", "offset"]})["opacity_in"] == ("offset", "scale")
  assert gd.normalize_split_branches({"opacity_in": OmegaConf.create(["colour"])})["opacity_in"] == ("colour",)
  yaml = OmegaConf.load(os.path.join(base.ROOT, "conf", "train_gs.yaml")).diffusion.split_branches.opacity_in
  assert gd.normalize_split_branches({"opacity_in": yaml})["opacity_in"] == gd.SPLIT_OPACITY_BRANCHES
  for bad in ([], ["rotation"], ["colour", "colour"], ["color"]):
    with pytest.raises(ValueError, match="opacity_in"):
      gd.normalize_split_branches({"opacity_in": bad})


def test_layout():
  idx, pad, names = gd.split_layout()
  assert idx == gd.SPLIT_INDEX and pad == tuple(range(16)) and names == ("offset", "colour", "scale")
  idx, pad, names = gd.split_layout(("colour",))
  assert idx == (11, 12, 13, 8, 9, 10, 0, 1, 2, 3, 4, 5, 6, 7) and names == ("colour",)
  assert pad == (0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15)                      # offset / scale: slot 4 (3, 11) unused


def test_default_head_has_the_same_parameters_and_init():
  """the explicit default = no key (the state_dict, its init); [colour]: the same parameters (names, shapes, init values) + the
  opacity_in_mask buffer."""
  sds = {}
  for name, oi in (("none", None), ("default", ["offset", "colour", "scale"]), ("colour", COL)):
    cfg = sg.split_cfg(token_drop="empty")
    if oi is not None:
      cfg.diffusion.split_branches.opacity_in = oi
    torch.manual_seed(0)
    sds[name] = gd.GSDiffusionModel(cfg, base.stats()).state_dict()
  assert sds["none"].keys() == sds["default"].keys() and all(torch.equal(sds["none"][k], sds["default"][k]) for k in sds["none"])
  assert set(sds["colour"]) - set(sds["none"]) == {"head.opacity_in_mask"}
  assert all(torch.equal(sds["none"][k], sds["colour"][k]) for k in sds["none"])
  assert sds["colour"]["head.opacity_in_mask"].tolist() == [0, 1, 0]


# ---------------------------------------------------------------- the head


def test_colour_head_outputs():
  m = build(COL)
  feats, hit, _, x_net, t = base.data()
  with torch.no_grad():
    merged, br = m.head(feats, x_net, t, m.pack(hit), branches=True)
  assert br.shape == (3, L, 14, H, H) and merged.shape == (3, L, gd.CHANNELS, H, H)
  assert m.head.split_index == (11, 12, 13, 8, 9, 10, 0, 1, 2, 3, 4, 5, 6, 7)
  for j, c in enumerate(m.head.split_index):   # every channel its one branch's, the opacity the colour branch's (no mean)
    assert torch.equal(merged[:, :, c], br[:, :, j])
  assert torch.equal(merged[:, :, 0], br[:, :, 6])


def test_offset_and_scale_branches_do_not_see_the_opacity():
  """[colour]: with the branches' cross-attention off (ls1 = 0, unmerge 0), a change of the noisy opacity moves only the colour
  branch (and the merged opacity); the default's offset / scale branches do see it (the control)."""
  feats, hit, _, x_net, t = base.data()
  x2 = x_net.clone()
  x2[:, :, 0] += 1.0
  for oi in (COL, None):
    m = build(oi)
    with torch.no_grad():
      for blk in list(m.head.blocks) + list(m.head.mid_blocks):
        blk.ls1.zero_()
      m.head.unmerge_w.zero_()
      m.head.unmerge_b.zero_()
      (_, a), (_, b) = m.head(feats, x_net, t, m.pack(hit), branches=True), m.head(feats, x2, t, m.pack(hit), branches=True)
    moved = [(a[:, :, j] - b[:, :, j]).abs().max() > 1e-6 for j in range(a.shape[2])]
    if oi == COL:   # offset 0-2, colour 3-6, scale 7-9, rotation 10-13
      assert moved == [False] * 3 + [True] * 4 + [False] * 7
    else:
      assert all(moved[:12]) and not any(moved[12:])


# ---------------------------------------------------------------- the loss


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("extra", ["plain", "fill_bk", "corrector", "residual"])
def test_colour_loss_is_the_plain_14_channel_mse(fast, extra):
  kw = {"plain": {}, "fill_bk": {"fill": DEAD, "scale_encoding": BK}, "corrector": {"corrector": CORR},
        "residual": {"corrector": {**CORR, "residual": True}}}[extra]
  m = build(COL, **kw)
  m.fast_parts = fast
  feats, hit, x0_raw, _, _ = base.data()
  seen = {}
  m.head.register_forward_hook(lambda mod, args, out: seen.update(br=out[1]) if isinstance(out, tuple) else None)
  out = m.training_loss(feats, hit, x0_raw, seeds=[4, 5, 6], return_pred=True, corrector=m.has_corrector)
  loss, parts, counts, x0_hat = out[:4]
  x0 = m.normalize(x0_raw)
  live = m.input_mask(hit)                                                         # fill nohit, loss dense: + the filled slots
  a = live[:, :, None].float()
  if extra == "fill_bk":
    assert m.fill_nohit and (live & ~hit).any()                                    # the fill is on: filled no-hit slots in the loss
  ref = ((x0_hat.float() - x0).square() * a).sum() / (a.sum() * 14)                # the merged prediction's plain masked MSE
  torch.testing.assert_close(loss, ref, rtol=2e-6, atol=0)
  br = seen["br"]
  assert br.shape[2] == 14
  torch.testing.assert_close(loss, ((br.float() - x0[:, :, list(m.head.split_index)]).square() * a).sum() / (a.sum() * 14),
                             rtol=2e-6, atol=0)
  assert {k for k in parts if k.startswith("opacity_")} == {"opacity_colour"}
  torch.testing.assert_close(parts["opacity_colour"], parts["opacity"], rtol=2e-6, atol=0)   # the merged opacity is the colour's
  assert int(counts["opacity_colour"]) == int(a.sum())
  if m.has_corrector:
    c = out[-1]
    torch.testing.assert_close(c["loss"], ((c["x0_hat"].float() - x0).square() * a).sum() / (a.sum() * 14), rtol=2e-6, atol=0)
    assert {k for k in c["parts"] if k.startswith("opacity_")} == {"opacity_colour"}
    assert m.corrector.split_index == m.head.split_index
  # gradients: into the opacity only through the colour branch; the padded slots none
  m.zero_grad(set_to_none=True)
  (loss + (out[-1]["loss"] if m.has_corrector else 0)).backward()
  ps2 = PS * PS
  for head in [m.head] + ([m.corrector] if m.has_corrector else []):
    for k in (0, 2):                                                               # offset, scale: slot 4 (the opacity's place)
      assert (head.out_w.grad[k, :, 3 * ps2:] == 0).all() and (head.out_b.grad[k, 3 * ps2:] == 0).all()
      assert (head.in_noise_w.grad[k, 3 * ps2:] == 0).all()
    assert head.out_w.grad[1, :, 3 * ps2:].abs().sum() > 0                         # colour's opacity
    assert head.out_w.grad[0, :, :3 * ps2].abs().sum() > 0 and head.out_w.grad[2, :, :3 * ps2].abs().sum() > 0


def test_colour_fast_parts_equal_the_full_ones():
  feats, hit, x0_raw, _, _ = base.data()
  res = {}
  for fast in (False, True):
    m = build(COL, corrector=CORR)
    m.fast_parts = fast
    torch.manual_seed(3)
    loss, parts, counts, c = m.training_loss(feats, hit, x0_raw, corrector=True)
    (loss + c["loss"]).backward()
    res[fast] = (loss, parts, c, {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})
  (l0, p0, c0, g0), (l1, p1, c1, g1) = res[False], res[True]
  torch.testing.assert_close(l0, l1, rtol=1e-5, atol=0)
  assert p0.keys() == p1.keys() and c0["parts"].keys() == c1["parts"].keys()
  for k in p0:
    torch.testing.assert_close(p0[k], p1[k], rtol=1e-4, atol=1e-7)
  assert g0.keys() == g1.keys()
  for n in g0:
    torch.testing.assert_close(g0[n], g1[n], rtol=1e-4, atol=1e-7)


def test_colour_with_the_speedups_config():
  m = build(COL, speedups=True, corrector=CORR)
  assert m.fast_parts and not m.head.checkpoint_mid
  feats, hit, x0_raw, _, _ = base.data()
  torch.manual_seed(3)
  loss, parts, counts, c = m.training_loss(feats, hit, x0_raw, corrector=True)
  (loss + c["loss"]).backward()
  assert torch.isfinite(loss) and "opacity_colour" in parts and "opacity_offset" not in parts


def test_colour_sampler():
  feats, hit, x0_raw, _, _ = base.data()
  for corr in (None, CORR):
    m = build(COL, **({} if corr is None else {"corrector": corr}))
    with torch.no_grad():
      for kw in ({"steps": 3}, {"steps": 4, "hidden_shift": 32.0}):
        x, y = m.sample(feats, hit, seeds=[1, 2, 3], **kw), m.sample(feats, hit, seeds=[1, 2, 3], **kw)
        assert x.keys() == y.keys() and all(torch.isfinite(v).all() and torch.equal(v, y[k]) for k, v in tensors(x).items())


@pytest.mark.parametrize("fast", [False, True])
def test_opacity_loss_weight_restores_the_default_share(fast):
  """opacity_in [colour] + opacity_loss_weight 3: (the 13 other channels + 3 x the opacity) / 16, = the default's loss form with its
  three opacity copies equal; the gradients the plain loss's except the opacity's (x3 and both / 16 vs / 14)."""
  with pytest.raises(ValueError, match="opacity_loss_weight"):
    gd.normalize_split_branches({"opacity_loss_weight": 0})
  feats, hit, x0_raw, _, _ = base.data()
  cfg = sg.split_cfg(token_drop="empty")
  cfg.diffusion.split_branches.opacity_in = COL
  cfg.diffusion.split_branches.opacity_loss_weight = 3.0
  torch.manual_seed(0)
  m = gd.GSDiffusionModel(cfg, base.stats())
  sg.perturb(m.head, 1)
  m._feats = lambda f: f
  m.fast_parts = fast
  m1 = build(COL)
  m1.fast_parts = fast
  assert m1.split_loss_w is None and m.split_loss_w.tolist() == [1.0] * 6 + [3.0] + [1.0] * 7
  assert "split_loss_w" not in m.state_dict() and "split_loss_w" in dict(m.named_buffers())   # (non-persistent: checkpoints as before)
  loss, parts, _, x0_hat, _ = m.training_loss(feats, hit, x0_raw, seeds=[4, 5, 6], return_pred=True)
  l1, p1, _, x1, _ = m1.training_loss(feats, hit, x0_raw, seeds=[4, 5, 6], return_pred=True)
  assert torch.equal(x0_hat, x1)
  x0 = m.normalize(x0_raw)
  a = hit[:, :, None].float()
  e = ((x0_hat.float() - x0).square() * a).sum((0, 1, 3, 4)) / a.sum()             # (14,) per channel, merged order
  torch.testing.assert_close(loss, (e[1:].sum() + 3 * e[0]) / 16, rtol=2e-6, atol=0)
  torch.testing.assert_close(l1, e.sum() / 14, rtol=2e-6, atol=0)
  for k in p1:
    torch.testing.assert_close(parts[k], p1[k])                                    # the logged parts unweighted


# ---------------------------------------------------------------- checkpoints


def test_checkpoint_refusals(tmp_path):
  col, col2, dflt = build(COL), build(COL), build(None)
  two = build(["offset", "colour"])
  col2.load_state_dict(col.state_dict(), strict=True)                              # same opacity_in: fine
  for a, b in ((dflt, col), (col, dflt), (two, col), (col, two)):
    for strict in (True, False):
      with pytest.raises(RuntimeError, match="opacity_in"):
        b.load_state_dict(a.state_dict(), strict=strict)
  sd = lambda m: {f"model.{k}": v for k, v in m.state_dict().items()}
  train_gs.check_opacity_in_state(col, sd(col), "x")
  train_gs.check_opacity_in_state(dflt, sd(dflt), "x")
  for a, b in ((dflt, col), (col, dflt), (two, col)):
    with pytest.raises(SystemExit, match="opacity_in"):
      train_gs.check_opacity_in_state(b, sd(a), "x")
  cc, cd = build(COL, corrector=CORR), build(None, corrector=CORR)
  assert "model.corrector.opacity_in_mask" in sd(cc)
  train_gs.check_opacity_in_state(cc, sd(cc), "x")
  with pytest.raises(SystemExit, match="opacity_in"):
    train_gs.check_opacity_in_state(cc, sd(cd), "x")
  mod = lambda m: types.SimpleNamespace(model=m, ema=None, load_state_dict=lambda s, strict: torch.nn.ModuleDict({"model": m})
                                        .load_state_dict(s, strict=strict))
  save = lambda m, name: (torch.save({"state_dict": sd(m)}, tmp_path / name), str(tmp_path / name))[1]
  with pytest.raises(SystemExit, match="opacity_in"):
    eval_diffusion.load_checkpoint(mod(build(COL)), save(dflt, "default.ckpt"))
  assert eval_diffusion.load_checkpoint(mod(build(COL)), save(col, "colour.ckpt")) is False
  fake = types.SimpleNamespace(cfg=OmegaConf.create({"diffusion": {"enabled": True}}), model=col, ema="untouched")
  with pytest.raises(SystemExit, match="opacity_in"):
    train_gs.GSLightningModule.on_load_checkpoint(fake, {"state_dict": sd(dflt), "x0_encoding": None})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_cuda_bf16_colour_train_and_sample():
  m = build(COL, speedups=True, corrector=CORR, fill=DEAD).cuda()
  feats, hit, x0_raw, _, _ = base.data()
  feats, hit, x0_raw = feats.cuda(), hit.cuda(), x0_raw.cuda()
  with torch.autocast("cuda", dtype=torch.bfloat16):
    loss, parts, counts, c = m.training_loss(feats, hit, x0_raw, corrector=True)
    (loss + c["loss"]).backward()
    with torch.no_grad():
      x = m.sample(feats, hit, seeds=[1, 2, 3], steps=3, hidden_shift=32.0, corrector_k=1)
  assert torch.isfinite(loss) and all(torch.isfinite(v).all() for v in tensors(x).values())
