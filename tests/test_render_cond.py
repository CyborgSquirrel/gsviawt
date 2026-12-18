"""diffusion.render_cond (the hybrid split-branch head): at every model call the CURRENT noisy state, decoded, is rendered at the source
camera and given to the head (render: RGB + alpha; diff: minus the input image's) through a per-branch zero-initialized Linear on the
patch grid. Off: bit for bit the code before it (the golden tests of test_corrector.py / test_corrector_split.py, parametrized with
render_cond off). On at init: exactly the outputs of the model without it (zero-init; the other parameters' init unchanged). The render
input is the render of x_t itself (training: the schedule's x_t; sampling: every step's state, incl. hidden_shift), without a
gradient; the real renderer equals a direct gsplat render of the decoded state at the source camera; checkpoints round-trip, and
mismatched ones (off <-> on, render <-> diff) are refused. The CPU tests use a stub renderer (gsplat is CUDA-only)."""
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
import make_corrector_off_golden as base  # noqa: E402
from test_corrector import assert_same, no_tf32  # noqa: E402,F401  (no_tf32: the autouse fixture, here too)

L, H = sg.L, sg.H
B = 3


class StubRender:
  """A deterministic stand-in for render_source_view (same signature): a per-pixel function of the decoded Gaussians of the live
  slots, so the head's input depends on the state. Records every call."""

  def __init__(self):
    self.calls = []

  def __call__(self, gauss, xyz_cam, live, K, size):
    self.calls.append({"gauss": {k: v.detach().clone() for k, v in gauss.items()}, "live": live.clone(), "K": K.clone(),
                       "size": size, "grad": torch.is_grad_enabled(),
                       "requires_grad": any(v.requires_grad for v in gauss.values())})
    w = live.float()[:, :, None]
    rgb = (torch.sigmoid(gauss["sh_dc"]) * w).sum(1) / L
    alpha = (gauss["opacity"] * w).sum(1) / L
    return torch.cat([rgb, alpha], 1)


def make_ctx(b=B, seed=5):
  g = torch.Generator().manual_seed(seed)
  xyz = torch.randn(b, L, H, H, 3, generator=g)
  xyz[..., 2] = xyz[..., 2].abs() + 2
  K = torch.eye(3)[None].repeat(b, 1, 1)
  return {"xyz_cam": xyz, "K": K, "size": H, "rgb": torch.rand(b, 3, H, H, generator=g),
          "alpha": torch.rand(b, 1, H, H, generator=g), "floor": None}


def build(token_drop="none", mode="render", perturb=False):
  m, init = sg.build_split(token_drop, **({} if mode is None else {"render_cond": {"mode": mode}}))
  if mode not in (None, "off"):
    m.render_fn = StubRender()
    if perturb:
      g = torch.Generator().manual_seed(11)
      with torch.no_grad():
        m.head.render_w.copy_(0.05 * torch.randn(m.head.render_w.shape, generator=g))
        m.head.render_b.copy_(0.05 * torch.randn(m.head.render_b.shape, generator=g))
  return m, init


# ---------------------------------------------------------------- config


def test_normalize_render_cond():
  for off in (None, False, {}, {"mode": "off"}, {"mode": False}, {"mode": None}):
    assert gd.normalize_render_cond(off) == {"mode": "off"}
  assert gd.normalize_render_cond({"mode": "diff"}) == {"mode": "diff"}
  for bad in ({"mode": "both"}, {"mode": "render", "scale": 2}):
    with pytest.raises(ValueError):
      gd.normalize_render_cond(bad)
  y = OmegaConf.create("render_cond:\n  mode: off\n")   # YAML's bare off
  assert gd.normalize_render_cond(y.render_cond) == {"mode": "off"}


def test_unsupported_combinations():
  with pytest.raises(SystemExit, match="single trunk"):
    base.build("none", render_cond={"mode": "render"})
  with pytest.raises(SystemExit, match="corrector"):
    sg.build_split("none", render_cond={"mode": "render"}, corrector={**sg.CORR, "split": None})
  m, _ = build()
  feats, hit, _, _, _ = base.data()
  with pytest.raises(ValueError, match="render_ctx"):   # a render_cond model needs the context
    m.sample(feats, hit, seeds=[1, 2, 3], steps=2)
  with pytest.raises(ValueError, match="sample_staged"):
    m.sample_staged(feats, hit, [[0], [1, 2, 3, 4, 5]], render_ctx=make_ctx())
  off, _ = build(mode=None)
  feats, hit, _, x_net, t = base.data()
  with pytest.raises(ValueError, match="needs forward's render"):
    off.head(feats, x_net, t, render=torch.zeros(B, 4, H, H))
  with pytest.raises(ValueError, match="needs forward's render"):
    m.head(feats, x_net, t)


def test_parameters():
  off, init_off = build(mode=None)
  for mode in ("render", "diff"):
    m, init = build(mode=mode)
    assert set(init) - set(init_off) == {"head.render_w", "head.render_b"}
    assert all(torch.equal(init[k], init_off[k]) for k in init_off)   # every other parameter's init as without it
    assert m.head.render_w.shape == (4, 4 * sg.base.PS ** 2, sg.SPLIT["dim"]) and not m.head.render_w.any()
    assert not m.head.render_b.any()
    assert m.render_cond == mode and m.head.render_cond == mode
  assert not any("render" in k for k in init_off)


# ---------------------------------------------------------------- zero-init = off


@pytest.mark.parametrize("mode", ["render", "diff"])
@pytest.mark.parametrize("token_drop", ["none", "empty"])
def test_zero_init_outputs_equal_off(mode, token_drop):
  off, _ = build(token_drop, mode=None)
  on, _ = build(token_drop, mode=mode)
  feats, hit, x0_raw, x_net, t = base.data()
  ctx = make_ctx()
  out = {}
  for name, m, kw in (("off", off, {}), ("on", on, {"render_ctx": ctx})):
    r = {}
    with torch.no_grad():
      rnd = m._render_input(x_net, hit[:, :, None].float(), kw.get("render_ctx"))
      r["head"] = m.head(feats, x_net, t, m.pack(hit), branches=True, **({} if rnd is None else {"render": rnd}))
    m.zero_grad(set_to_none=True)
    torch.manual_seed(7)
    loss, parts, counts, x0_hat, tt = m.training_loss(feats, hit, x0_raw, return_pred=True, **kw)
    loss.backward()
    r.update(loss=loss.detach(), parts=parts, x0_hat=x0_hat.detach(), t=tt, rng=torch.get_rng_state(),
             grads={n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None and "render_" not in n})
    with torch.no_grad():
      r["val"] = m.training_loss(feats, hit, x0_raw, seeds=[4, 5, 6], **kw)[0]
      r["sample"] = m.sample(feats, hit, seeds=[1, 2, 3], steps=3, **kw)
      r["sample_mf32"] = m.sample(feats, hit, seeds=[1, 2, 3], steps=4, hidden_shift=32.0, **kw)
      r["forward"] = m((feats, hit, [1, 2, 3], None, *([ctx] if kw else [])))
    out[name] = r
  grads_on, grads_off = out["on"].pop("grads"), out["off"].pop("grads")
  assert_same(out["on"], out["off"])
  # (the split head always runs on packed rows: its backward's index gathers accumulate in a nondeterministic order on the CPU)
  assert_same(grads_on, grads_off, 1e-6)
  assert on.head.render_w.grad is not None and on.head.render_w.grad.abs().sum() > 0   # zero-init, but it trains
  assert len(on.render_fn.calls) > 0


def test_perturbed_embedding_uses_the_render():
  """Non-vacuous: with non-zero render weights the prediction depends on the render (another render, another prediction)."""
  m, _ = build(perturb=True)
  off, _ = build(mode=None)
  feats, hit, _, x_net, t = base.data()
  r = torch.rand(B, 4, H, H)
  with torch.no_grad():
    a = m.head(feats, x_net, t, render=r)
    b = m.head(feats, x_net, t, render=r + 0.5)
    c = off.head(feats, x_net, t)
  assert not torch.equal(a, b) and not torch.equal(a, c)


# ---------------------------------------------------------------- what is rendered


def _xt(m, hit, x0_raw, seeds, t):
  x0 = m.normalize(x0_raw)
  _, eps = m.eval_noise(seeds, x0.shape, x0.device)
  a = hit[:, :, None].float()
  return a * ((1 - t[:, :, None, None, None]) * x0 + t[:, :, None, None, None] * eps) + (1 - a) * eps


@pytest.mark.parametrize("mode", ["render", "diff"])
def test_training_renders_x_t_itself_without_gradient(mode):
  m, _ = build(mode=mode, perturb=True)
  feats, hit, x0_raw, _, _ = base.data()
  t = torch.tensor([[0.9, 0.95, 1.0, 1.0, 1.0, 1.0], [0.3, 0.5, 0.6, 0.7, 0.8, 0.9], [0.1] * L])   # per-layer t
  ctx = make_ctx()
  x0_raw = x0_raw.clone().requires_grad_(True)
  loss = m.training_loss(feats, hit, x0_raw, seeds=[4, 5, 6], t=t, render_ctx=ctx)[0]
  loss.backward()
  (call,) = m.render_fn.calls
  assert not call["grad"] and not call["requires_grad"]   # an input: no graph through the render
  want = m.decode(_xt(m, hit, x0_raw.detach(), [4, 5, 6], t))
  for k in want:
    assert torch.equal(call["gauss"][k], want[k]), k
  assert torch.equal(call["live"], hit.bool()) and call["size"] == H and torch.equal(call["K"], ctx["K"])
  # the head's input: the stub's render (render) or it minus the input image and alpha (diff)
  stub = StubRender()(want, ctx["xyz_cam"], hit.bool(), ctx["K"], H)
  got = m._render_input(_xt(m, hit, x0_raw.detach(), [4, 5, 6], t), hit[:, :, None].float(), ctx)
  ref = stub if mode == "render" else stub - torch.cat([ctx["rgb"], ctx["alpha"]], 1)
  assert torch.equal(got, ref) and not got.requires_grad


def test_dead_slots_render_the_live_slots_only():
  m, _ = build(perturb=True)
  feats, hit, x0_raw, _, _ = base.data()
  dead = torch.zeros_like(hit)
  dead[:, 1] = hit[:, 1]
  m.training_loss(feats, hit, x0_raw, seeds=[4, 5, 6], render_ctx=make_ctx(), dead=dead)
  assert torch.equal(m.render_fn.calls[0]["live"], hit.bool() & ~dead.bool())


@pytest.mark.parametrize("alpha", [None, 32.0])
def test_sampler_renders_the_current_state_every_step(alpha):
  m, _ = build(perturb=True)
  feats, hit, _, _, _ = base.data()
  states, ts = [], []

  def traj(step, t, x, x0_hat):
    if x0_hat is not None:
      states.append(x.clone())
      ts.append(t.clone())

  steps = 4
  with torch.no_grad():
    m.sample(feats, hit, seeds=[1, 2, 3], steps=steps, hidden_shift=alpha, trajectory=traj, render_ctx=make_ctx())
  calls = m.render_fn.calls
  assert len(calls) == steps
  _, eps = m.eval_noise([1, 2, 3], (B, L, gd.CHANNELS, H, H), "cpu")
  a = hit[:, :, None].float()
  for x, c in zip(states, calls):
    want = m.decode(a * x + (1 - a) * eps)
    for k in want:
      assert torch.equal(c["gauss"][k], want[k]), k
    assert not c["grad"]
  if alpha is not None:   # the per-layer t: the occluded layers noisier than layer 0
    assert (ts[1][1:] > ts[1][0]).all()


def test_context_of_one_volume_is_expanded():
  m, _ = build(perturb=True)
  feats, hit, _, _, _ = base.data()
  ctx1 = {k: (v[:1] if torch.is_tensor(v) else v) for k, v in make_ctx().items()}
  ctxk = {k: (v[:1].expand(B, *v.shape[1:]) if torch.is_tensor(v) else v) for k, v in make_ctx().items()}
  f1, h1 = feats[:1].expand(B, *feats.shape[1:]), hit[:1].expand(B, *hit.shape[1:])
  with torch.no_grad():
    a = m.sample(f1, h1, seeds=[1, 2, 3], steps=2, render_ctx=ctx1)
    b = m.sample(f1, h1, seeds=[1, 2, 3], steps=2, render_ctx=ctxk)
  assert_same(a, b)


def test_render_context_from_a_batch():
  m, _ = build()
  S, W = H, 2 * H
  K = torch.tensor([[W * 1.0, 0, W / 2], [0, W * 1.0, W / 2], [0, 0, 1]])
  batch = {"image": torch.rand(2, 3, S, S), "views": {"alpha": torch.rand(2, 3, 1, W, W), "K_image": K[None, None].repeat(2, 3, 1, 1)},
           "source": {"xyz_cam": torch.randn(2, L, H, H, 3), "hit": torch.ones(2, L, H, H, dtype=torch.bool)}, "source_view": [0, 1]}
  ctx = m.render_context(batch, "cpu")
  torch.testing.assert_close(ctx["K"][0], K * torch.tensor([[0.5], [0.5], [1.0]]))
  assert ctx["size"] == S and ctx["alpha"].shape == (2, 1, S, S) and torch.equal(ctx["rgb"], batch["image"])
  assert len(m.inputs(batch, "cpu")) == 5 and set(m.render_kw(batch, "cpu")) == {"render_ctx"}
  off, _ = build(mode=None)
  assert len(off.inputs(batch, "cpu")) == 4 and off.render_kw(batch, "cpu") == {} and off.render_context(batch, "cpu") is None


# ---------------------------------------------------------------- checkpoints


def test_checkpoint_round_trip_and_refusals(tmp_path):
  on, _ = build(perturb=True)
  on2, _ = build()
  on2.load_state_dict(on.state_dict(), strict=True)
  feats, hit, _, _, _ = base.data()
  with torch.no_grad():
    assert_same(on.sample(feats, hit, seeds=[1, 2, 3], steps=2, render_ctx=make_ctx()),
                on2.sample(feats, hit, seeds=[1, 2, 3], steps=2, render_ctx=make_ctx()))
  off, _ = build(mode=None)
  diff, _ = build(mode="diff")
  sd = lambda m: {f"model.{k}": v for k, v in m.state_dict().items()}
  train_gs.check_render_cond_state(off, sd(off), "old")
  train_gs.check_render_cond_state(on, sd(on), "new", "render")
  with pytest.raises(SystemExit, match="no render_cond weights"):
    train_gs.check_render_cond_state(on, sd(off), "old")
  with pytest.raises(SystemExit, match="has render_cond weights"):
    train_gs.check_render_cond_state(off, sd(on), "new")
  with pytest.raises(SystemExit, match="mode=render, this config has diff"):
    train_gs.check_render_cond_state(diff, sd(on), "R", "render")
  # eval_diffusion.load_checkpoint
  mod = lambda m: types.SimpleNamespace(model=m, ema=None, load_state_dict=lambda s, strict: torch.nn.ModuleDict({"model": m})
                                        .load_state_dict(s, strict=strict))
  path = tmp_path / "old.ckpt"
  torch.save({"state_dict": sd(off)}, path)
  with pytest.raises(SystemExit, match="no render_cond weights"):
    eval_diffusion.load_checkpoint(mod(on), str(path))
  assert eval_diffusion.load_checkpoint(mod(build(mode=None)[0]), str(path)) is False
  path = tmp_path / "r.ckpt"
  torch.save({"state_dict": sd(on), "render_cond": "render"}, path)
  with pytest.raises(SystemExit, match="this config has diff"):
    eval_diffusion.load_checkpoint(mod(diff), str(path))
  assert eval_diffusion.load_checkpoint(mod(build()[0]), str(path)) is False
  # the Lightning hooks: saved mode written, mismatches refused on resume
  fake = types.SimpleNamespace(cfg=OmegaConf.create({"diffusion": {"enabled": True}}), model=on, ema=None, spike_skip=None,
                               views_seen=0, pixels_seen=0)
  ck = {"state_dict": sd(on)}
  train_gs.GSLightningModule.on_save_checkpoint(fake, ck)
  assert ck["render_cond"] == "render"
  fake.model = diff
  with pytest.raises(SystemExit, match="this config has diff"):
    train_gs.GSLightningModule.on_load_checkpoint(fake, {**ck, "x0_encoding": None})
  fake.model = off
  ck_off = {"state_dict": sd(off)}
  train_gs.GSLightningModule.on_save_checkpoint(fake, ck_off)
  assert "render_cond" not in ck_off   # off: the checkpoint as before


def test_optimizer_gets_the_render_embedding():
  m, _ = build()
  m.backbone = torch.nn.Linear(2, 2)
  cfg = OmegaConf.create({"optim": {"_target_": "torch.optim.AdamW", "_partial_": True, "lr": 1e-3},
                          "optim_groups": {"backbone": {"lr": 1e-2}}})
  out = train_gs.GSLightningModule.configure_optimizers(types.SimpleNamespace(cfg=cfg, model=m, clock=None))
  ids = {id(p) for g in out["optimizer"].param_groups for p in g["params"]}
  assert id(m.head.render_w) in ids and id(m.head.render_b) in ids


# ---------------------------------------------------------------- the real renderer (CUDA)


@pytest.mark.cuda
def test_render_source_view_equals_direct_gsplat():
  """The real renderer on a toy decoded state = gsplat.rasterization of the live slots' Gaussians (means = anchor + offset) at the
  identity viewmat with K at the image size, over black; dead / invalid slots are not rendered."""
  import gsplat
  dev = "cuda"
  m, _ = build(mode="render")
  m.render_fn = gd.render_source_view
  m = m.to(dev)
  feats, hit, x0_raw, _, _ = base.data()
  hit = hit.to(dev)
  S = 32
  ctx = make_ctx()
  ctx = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ctx.items()}
  ctx["K"] = torch.tensor([[S * 1.0, 0, S / 2], [0, S * 1.0, S / 2], [0, 0, 1]], device=dev)[None].repeat(B, 1, 1)
  ctx["size"], ctx["rgb"], ctx["alpha"] = S, torch.rand(B, 3, S, S, device=dev), torch.rand(B, 1, S, S, device=dev)
  x = _xt(m, hit, x0_raw.to(dev), [4, 5, 6], torch.full((B, L), 0.4, device=dev))
  a = hit[:, :, None].float()
  got = m._render_input(x, a, ctx)
  g = m.decode(x)
  for i in range(B):
    v = hit[i].reshape(-1)
    means = ctx["xyz_cam"][i].reshape(-1, 3)[v] + g["offset"][i].permute(0, 2, 3, 1).reshape(-1, 3)[v]
    rgb, alpha, _ = gsplat.rasterization(
      means=means, quats=g["rotation"][i].permute(0, 2, 3, 1).reshape(-1, 4)[v],
      scales=g["scale"][i].permute(0, 2, 3, 1).reshape(-1, 3)[v], opacities=g["opacity"][i].reshape(-1)[v],
      colors=g["sh_dc"][i].permute(0, 2, 3, 1).reshape(-1, 1, 3)[v], viewmats=torch.eye(4, device=dev)[None], Ks=ctx["K"][i:i + 1],
      width=S, height=S, sh_degree=0, packed=True)
    torch.testing.assert_close(got[i, :3], rgb[0].permute(2, 0, 1).clamp(0, 1), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got[i, 3:], alpha[0].permute(2, 0, 1).clamp(0, 1), rtol=1e-5, atol=1e-5)
  assert got[:, 3].amax() > 0.05   # (not vacuous: something is in view)
  # a volume without a live slot: zeros
  z = m._render_input(x, torch.zeros_like(a), ctx)
  assert not z.any()
  # diff: minus the input image and alpha
  m.render_cond = "diff"
  d = m._render_input(x, a, ctx)
  torch.testing.assert_close(d, got - torch.cat([ctx["rgb"], ctx["alpha"]], 1))


@pytest.mark.cuda
def test_cuda_bf16_packed_train_and_sample():
  """On the GPU under bf16 autocast with the real renderer: training (render weights get gradients) and sampling (MF32) run."""
  dev = "cuda"
  m, _ = build("empty", perturb=True)
  m.render_fn = gd.render_source_view
  m = m.to(dev)
  feats, hit, x0_raw, _, _ = base.data()
  feats, hit, x0_raw = feats.to(dev), hit.to(dev), x0_raw.to(dev)
  ctx = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in make_ctx().items()}
  ctx["K"][:, 0, 0] = ctx["K"][:, 1, 1] = float(H)
  ctx["K"][:, 0, 2] = ctx["K"][:, 1, 2] = H / 2
  with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = m.training_loss(feats, hit, x0_raw, render_ctx=ctx)[0]
    m.zero_grad(set_to_none=True)
    loss.backward()
    assert m.head.render_w.grad is not None and m.head.render_w.grad.abs().sum() > 0
    with torch.no_grad():
      out = m.sample(feats, hit, seeds=[1, 2, 3], steps=3, hidden_shift=32.0, render_ctx=ctx)
  assert all(torch.isfinite(v).all() for v in out.values())
