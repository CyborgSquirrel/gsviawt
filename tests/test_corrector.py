"""diffusion.corrector (Correction Training, Ahn et al., arXiv 2610.14136): off is the code of 28dd842 bit for bit (init, head, training
loss + gradients + random stream, samples; tests/golden); the corrector's loss reaches the corrector only (stop-gradient: the denoiser's
gradients from it are exactly zero); the sampler is Algorithm 2 (K corrector calls per step on the prediction, x_t and the per-layer t
fixed) for K = 0..3, with the Modality-Forcing per-layer t and lock_layers; K = 0 is the denoiser alone; the trajectory hook gets the
corrected prediction; checkpoints round-trip, and a checkpoint without (with) the corrector's weights is refused by a model with
(without) one; the optimizer gets the corrector's parameters with optim_groups; the train step's loss composition per
corrector.photom; eval_diffusion's corrector_k."""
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
import make_corrector_off_golden as golden  # noqa: E402

GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden", "corrector_off_28dd842.pt")
CORR = {"enabled": True, "num_blocks": 2, "photom": "both", "residual": False}


@pytest.fixture(autouse=True)
def no_tf32():
  saved = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
  torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
  yield
  torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


def assert_same(a, b, tol=None, path=""):
  if isinstance(a, dict):
    assert set(a) == set(b), path
    for k in a:
      assert_same(a[k], b[k], tol, f"{path}/{k}")
  elif isinstance(a, (tuple, list)):
    assert len(a) == len(b), path
    for i, (x, y) in enumerate(zip(a, b)):
      assert_same(x, y, tol, f"{path}/{i}")
  elif torch.is_tensor(a):
    if tol is None:
      assert a.dtype == b.dtype and torch.equal(a, b), path
    else:
      torch.testing.assert_close(a, b, rtol=tol, atol=tol, msg=path)
  else:
    assert a == b, path


# ---------------------------------------------------------------- config / off = before


def test_normalize_corrector():
  assert gd.normalize_corrector(None) == {"enabled": False, "num_blocks": 4, "photom": "both", "residual": False, "split": None}
  assert gd.normalize_corrector({"enabled": True, "photom": "corrector"})["photom"] == "corrector"
  for bad in ({"photom": "denoiser"}, {"num_blocks": 0}, {"input_xt": True}):
    with pytest.raises(ValueError):
      gd.normalize_corrector(bad)


@pytest.mark.parametrize("token_drop", ["none", "empty"])
@pytest.mark.parametrize("extra", [{}, {"corrector": {"enabled": False, "num_blocks": 7, "photom": "corrector"}},
                                   {"render_cond": {"mode": "off"}}, {"render_cond": {"mode": False}}])
def test_off_is_28dd842_bit_for_bit(token_drop, extra):
  """The golden values were computed by tests/golden/make_corrector_off_golden.py at 28dd842 (CPU)."""
  ref = torch.load(GOLDEN, weights_only=False)[token_drop]
  m, _ = golden.build(token_drop, **extra)
  assert not m.has_corrector and not any(k.startswith("corrector.") for k in m.state_dict())
  got = golden.record(token_drop, **extra)
  grads = got.pop("grads")
  ref_grads = ref.pop("grads")
  assert_same(got, ref)            # init, head, loss, parts, x0_hat, t, RNG state after the step, val loss, samples, forward
  # (the packed backward's index gathers accumulate in a nondeterministic order on the CPU: equal up to rounding there)
  assert_same(grads, ref_grads, None if token_drop == "none" else 1e-6)


def test_unsupported_combinations():
  # (split_branches: supported since corrector-split, tests/test_corrector_split.py)
  for extra in ({"colour_noise": {"mode": "separate"}},):
    with pytest.raises(SystemExit, match="corrector"):
      golden.build("none", corrector=CORR, **extra)


def test_on_builds_a_second_head_and_keeps_the_denoiser_init():
  torch.manual_seed(0)
  off = gd.GSDiffusionModel(golden.model_cfg(), golden.stats())
  rng_off = torch.get_rng_state()
  torch.manual_seed(0)
  on = gd.GSDiffusionModel(golden.model_cfg(corrector=CORR), golden.stats())
  assert torch.equal(torch.get_rng_state(), rng_off)                       # built on a forked RNG
  assert on.has_corrector and isinstance(on.corrector, gd.DiffusionHead) and len(on.corrector.trunk.blocks) == 2
  assert on.corrector.dim == on.head.dim and hasattr(on.corrector, "in_proj_image")
  sd_off, sd_on = off.state_dict(), on.state_dict()
  assert set(sd_on) == set(sd_off) | {k for k in sd_on if k.startswith("corrector.")}
  assert all(torch.equal(sd_off[k], sd_on[k]) for k in sd_off)


# ---------------------------------------------------------------- training: the stop-gradient


def corrector_model(token_drop="none", **corr):
  m, _ = golden.build(token_drop, corrector={**CORR, **corr})
  g = torch.Generator().manual_seed(9)
  with torch.no_grad():   # a non-trivial corrector too
    for n, p in m.corrector.named_parameters():
      if n.startswith("out.") or ".ls" in n:
        p.copy_(0.05 * torch.randn(p.shape, generator=g))
  return m


@pytest.mark.parametrize("token_drop", ["none", "empty"])
def test_corrector_loss_reaches_the_corrector_only(token_drop):
  m = corrector_model(token_drop)
  feats, hit, x0_raw, _, _ = golden.data()
  feats = feats.clone().requires_grad_(True)                             # stands for the (trainable) image features
  torch.manual_seed(7)
  loss, parts, counts, x0_hat, t, corr = m.training_loss(feats, hit, x0_raw, return_pred=True, corrector=True)
  m.zero_grad(set_to_none=True)
  corr["loss"].backward(retain_graph=True)
  d_grads = [p.grad for p in m.head.parameters()]
  assert all(g is None or not g.any() for g in d_grads)                  # sg(x0_hat): nothing reaches the denoiser
  assert any(p.grad is not None and p.grad.any() for p in m.corrector.parameters())
  assert feats.grad is not None and feats.grad.any()                     # the shared features do get it (as the paper's conditioning)
  m.zero_grad(set_to_none=True)
  loss.backward()
  assert all(p.grad is None for p in m.corrector.parameters())           # and the denoiser's loss does not reach the corrector
  # C's loss: the masked x0 loss of its prediction, from D's detached prediction at the valid slots and D's noise elsewhere
  x0 = m.normalize(x0_raw)
  a = hit[:, :, None].float()
  ref = ((corr["x0_hat"] - x0).square() * a).sum() / (a.sum() * gd.CHANNELS)
  torch.testing.assert_close(corr["loss"], ref)
  assert set(corr["parts"]) == set(parts) - {"cond_drop"}


def test_training_loss_with_and_without_the_corrector_flag():
  """corrector=False on a corrector model: the denoiser's loss, prediction and random stream exactly as with it (C runs after)."""
  m = corrector_model()
  feats, hit, x0_raw, _, _ = golden.data()
  torch.manual_seed(7)
  a = m.training_loss(feats, hit, x0_raw, return_pred=True)
  rng_a = torch.get_rng_state()
  torch.manual_seed(7)
  b = m.training_loss(feats, hit, x0_raw, return_pred=True, corrector=True)
  assert len(a) == 5 and len(b) == 6 and torch.equal(torch.get_rng_state(), rng_a)
  assert torch.equal(a[0], b[0]) and torch.equal(a[3], b[3])
  assert len(m.training_loss(feats, hit, x0_raw, seeds=[1, 2, 3], corrector=True)) == 4
  off, _ = golden.build("none")
  with pytest.raises(ValueError, match="no corrector"):
    off.training_loss(feats, hit, x0_raw, corrector=True)


def test_residual_is_the_identity_at_init():
  m, _ = golden.build("none", corrector={**CORR, "residual": True})
  feats, hit, x0_raw, x_net, t = golden.data()
  a = hit[:, :, None].float()
  x0p = torch.randn_like(x_net)
  out = m._correct(feats, x0p, x_net, a, t, None, hit=hit)              # zero-init out: C's output 0, + its input
  torch.testing.assert_close(out, x0p)


# ---------------------------------------------------------------- the sampler: Algorithm 2


B, L, H, W = 2, 6, 8, 8


def toy_shell(with_corrector=True):
  """A GSDiffusionModel with toy heads: D and C nonlinear in their input and t (so the order of the calls matters), recording calls."""
  m = object.__new__(gd.GSDiffusionModel)
  torch.nn.Module.__init__(m)
  m.schedule, m.num_layers, m.steps, m.eval_seed = gd.LayerAwareSchedule(L), L, 1, 0
  for k, v in (("x0_mean", torch.zeros(gd.CHANNELS)), ("x0_std", torch.ones(gd.CHANNELS)),
               ("x0_lo", torch.full((gd.CHANNELS,), -10.0)), ("x0_hi", torch.full((gd.CHANNELS,), 10.0))):
    m.register_buffer(k, v)
  calls = []

  class Head(torch.nn.Module):
    def __init__(self, name, f):
      super().__init__()
      self.name, self.f = name, f

    def forward(self, feats, x_net, t):
      calls.append((self.name, x_net.clone(), t.clone()))
      return self.f(x_net, t)
  m.head = Head("D", D_FN)
  if with_corrector:
    m.corrector = Head("C", C_FN)
    m.corrector_cfg = {**gd.CORRECTOR_DEFAULTS, "enabled": True}
  m._feats = lambda image: None
  return m, calls


D_FN = lambda x, t: 0.6 * torch.tanh(x) + 0.3 * t[:, :, None, None, None]
C_FN = lambda x, t: 0.8 * x + 0.1 * torch.sin(3 * x) - 0.2 * t[:, :, None, None, None] ** 2


def reference_sample(m, hit, seeds, steps, K, ts_l, lock=None):
  """Algorithm 2 written out: per step pred = D(x_t, t); K times pred = C(pred, t); x = x - dt (x - pred) / t (per layer)."""
  _, eps = m.eval_noise(seeds, (B, L, gd.CHANNELS, H, W), "cpu")
  a = hit[:, :, None].float()
  x = eps.clone()
  free = torch.ones(L, dtype=torch.bool)
  if lock is not None:
    free[lock[1]] = False
    x = torch.where(free[None, :, None, None, None], x, lock[0])
  for i in range(steps):
    t = torch.where(free, ts_l[i], torch.zeros(())).expand(B, L)
    pred = D_FN(a * x + (1 - a) * eps, t)
    for _ in range(K):
      pred = C_FN(a * pred + (1 - a) * eps, t)
    t5 = ts_l[i][None, :, None, None, None]
    x_next = x - (t5 - ts_l[i + 1][None, :, None, None, None]) * (x - pred) / t5
    x = torch.where(free[None, :, None, None, None], x_next, x)
  return m.decode(x)


def grid(steps, alpha=None):
  ts = torch.linspace(1.0, 0.0, steps + 1)
  ts_l = ts[:, None].repeat(1, L)
  if alpha is not None:
    ts_l[:, 1:] = (alpha * ts / (1 + (alpha - 1) * ts))[:, None]
  return ts_l


@pytest.mark.parametrize("alpha", [None, 32.0])
@pytest.mark.parametrize("K", [0, 1, 2, 3])
def test_sampler_is_algorithm_2(K, alpha):
  hit = torch.rand(B, L, H, W, generator=torch.Generator().manual_seed(0)) > 0.3
  m, calls = toy_shell()
  steps = 4
  out = m.sample(torch.zeros(B, 3, 4, 4), hit, seeds=[3, 4], steps=steps, hidden_shift=alpha, corrector_k=K)
  ref = reference_sample(m, hit, [3, 4], steps, K, grid(steps, alpha))
  assert_same(out, ref, 1e-6)
  assert [c[0] for c in calls] == (["D"] + ["C"] * K) * steps
  for i in range(steps):                                                 # C gets the same per-layer t as D at that step
    blk = calls[i * (K + 1):(i + 1) * (K + 1)]
    for c in blk:
      torch.testing.assert_close(c[2], grid(steps, alpha)[i][None].expand(B, L))


def test_k0_is_the_denoiser_alone_and_default_is_1():
  hit = torch.rand(B, L, H, W, generator=torch.Generator().manual_seed(1)) > 0.3
  m, _ = toy_shell()
  plain, _ = toy_shell(with_corrector=False)
  for alpha in (None, 32.0):
    a = m.sample(torch.zeros(B, 3, 4, 4), hit, seeds=[3, 4], steps=3, hidden_shift=alpha, corrector_k=0)
    b = plain.sample(torch.zeros(B, 3, 4, 4), hit, seeds=[3, 4], steps=3, hidden_shift=alpha)
    assert_same(a, b)
    d = m.sample(torch.zeros(B, 3, 4, 4), hit, seeds=[3, 4], steps=3, hidden_shift=alpha)
    e = m.sample(torch.zeros(B, 3, 4, 4), hit, seeds=[3, 4], steps=3, hidden_shift=alpha, corrector_k=1)
    assert_same(d, e)
  with pytest.raises(ValueError, match="no corrector"):
    plain.sample(torch.zeros(B, 3, 4, 4), hit, seeds=[3, 4], steps=3, corrector_k=1)
  for bad in (-1, 1.5):
    with pytest.raises(ValueError, match="corrector_k"):
      m.sample(torch.zeros(B, 3, 4, 4), hit, seeds=[3, 4], steps=3, corrector_k=bad)
  with pytest.raises(ValueError, match="guidance"):
    with pytest.warns(UserWarning):
      m.sample(torch.zeros(B, 3, 4, 4), hit, seeds=[3, 4], steps=3, guidance={"scale": 2.0})
  with pytest.raises(ValueError, match="sample_staged"):
    m.sample_staged(torch.zeros(B, 3, 4, 4), hit, [[0], [1, 2, 3, 4, 5]], seeds=[3, 4], steps=2)


def test_lock_layers_and_trajectory():
  hit = torch.rand(B, L, H, W, generator=torch.Generator().manual_seed(2)) > 0.3
  m, calls = toy_shell()
  lock_x0 = torch.randn(B, L, gd.CHANNELS, H, W, generator=torch.Generator().manual_seed(5))
  seen = []
  rec = lambda step, t, x, x0_hat: seen.append(None if x0_hat is None else x0_hat.clone())
  out = m.sample(torch.zeros(B, 3, 4, 4), hit, seeds=[3, 4], steps=3, lock=(lock_x0, [0]), corrector_k=2, trajectory=rec)
  ref = reference_sample(m, hit, [3, 4], 3, 2, grid(3), lock=(lock_x0, [0]))
  assert_same(out, ref, 1e-6)
  assert all(float(c[2][:, 0].abs().max()) == 0.0 for c in calls)        # the locked layer at t = 0, for D and C alike
  # the hook's x0_hat is the last corrector call's output of that step
  c_outs = [C_FN(c[1], c[2]) for c in calls if c[0] == "C"]
  assert len(seen) == 4 and seen[-1] is None
  for i in range(3):
    torch.testing.assert_close(seen[i], c_outs[2 * i + 1])


def test_real_model_sampler_k_matches_manual_loop():
  """The real heads (packed tokens): sample with K = 2 equals the loop of D then 2 corrector calls by hand."""
  m = corrector_model("empty")
  feats, hit, _, _, _ = golden.data()
  with torch.no_grad():
    out = m.sample(feats, hit, seeds=[1, 2, 3], steps=2, corrector_k=2)
    _, eps = m.eval_noise([1, 2, 3], (3, L, gd.CHANNELS, H, W), "cpu")
    a = hit[:, :, None].float()
    x, pack = eps, m.pack(hit)
    ts = torch.linspace(1, 0, 3)
    for i in range(2):
      t = ts[i].expand(3, L)
      pred = m.head(feats, a * x + (1 - a) * eps, t, pack).float()
      for _ in range(2):
        pred = m.corrector(feats, a * pred + (1 - a) * eps, t, pack).float()
      x = x - (ts[i] - ts[i + 1]) * (x - pred) / ts[i]
  assert_same(out, m.decode(x))


# ---------------------------------------------------------------- checkpoints, optimizer, train step, eval


def test_checkpoint_round_trip_and_refusals(tmp_path):
  on = corrector_model()
  on2, _ = golden.build("none", corrector=CORR)
  on2.load_state_dict(on.state_dict(), strict=True)
  feats, hit, _, _, _ = golden.data()
  with torch.no_grad():
    assert_same(on.sample(feats, hit, seeds=[1, 2, 3], steps=2, corrector_k=2), on2.sample(feats, hit, seeds=[1, 2, 3], steps=2, corrector_k=2))
  off, _ = golden.build("none")
  sd = lambda m: {f"model.{k}": v for k, v in m.state_dict().items()}
  train_gs.check_corrector_state(off, sd(off), "old")                     # old into old: fine
  train_gs.check_corrector_state(on, sd(on), "new")
  with pytest.raises(SystemExit, match="no corrector weights"):
    train_gs.check_corrector_state(on, sd(off), "old")
  with pytest.raises(SystemExit, match="has corrector weights"):
    train_gs.check_corrector_state(off, sd(on), "new")
  # eval_diffusion.load_checkpoint: an old checkpoint into a corrector run is refused, an old one into an old run loads
  path = tmp_path / "old.ckpt"
  torch.save({"state_dict": sd(off)}, path)
  mod = lambda m: types.SimpleNamespace(model=m, ema=None, load_state_dict=lambda s, strict: torch.nn.ModuleDict({"model": m})
                                        .load_state_dict(s, strict=strict))
  with pytest.raises(SystemExit, match="no corrector weights"):
    eval_diffusion.load_checkpoint(mod(on), str(path))
  assert eval_diffusion.load_checkpoint(mod(golden.build("none")[0]), str(path)) is False
  # the Lightning hook (resume): refused before the EMA is touched
  fake = types.SimpleNamespace(cfg=OmegaConf.create({"diffusion": {"enabled": True}}), model=on, ema="untouched")
  with pytest.raises(SystemExit, match="no corrector weights"):
    train_gs.GSLightningModule.on_load_checkpoint(fake, {"state_dict": sd(off), "x0_encoding": None})


def test_optimizer_gets_the_corrector_with_optim_groups():
  m = corrector_model()
  m.backbone = torch.nn.Linear(2, 2)
  cfg = OmegaConf.create({"optim": {"_target_": "torch.optim.AdamW", "_partial_": True, "lr": 1e-3},
                          "optim_groups": {"backbone": {"lr": 1e-2}}})
  out = train_gs.GSLightningModule.configure_optimizers(types.SimpleNamespace(cfg=cfg, model=m, clock=None))
  ids = {id(p) for g in out["optimizer"].param_groups for p in g["params"]}
  assert all(id(p) in ids for p in m.corrector.parameters()) and all(id(p) in ids for p in m.head.parameters())
  assert out["optimizer"].param_groups[1]["lr"] == 1e-2
  off, _ = golden.build("none")
  off.backbone = torch.nn.Linear(2, 2)
  out = train_gs.GSLightningModule.configure_optimizers(types.SimpleNamespace(cfg=cfg, model=off, clock=None))
  assert [id(p) for p in out["optimizer"].param_groups[0]["params"]] == [id(p) for p in off.head.parameters()]


def fake_train_module(photom_mode, logged, photom=True):
  d_loss, c_loss = torch.tensor(0.5, requires_grad=True), torch.tensor(0.25, requires_grad=True)
  corr = {"loss": c_loss, "parts": {"opacity": torch.tensor(1.0)}, "counts": {"opacity": 1}, "x0_hat": "C"}
  return types.SimpleNamespace(
    cfg=OmegaConf.create({"diffusion": {"photom": {"enabled": photom, "weight": 10.0}, "x0_weight": 1.0}}), views_seen=0,
    pixels_seen=0, _accepted_since_step=False, spike_skip=types.SimpleNamespace(check=lambda v: False, average=None),
    model=types.SimpleNamespace(corrector_cfg={"photom": photom_mode}),
    _diffusion_losses=lambda batch: (d_loss, {}, {}, "D", None, corr),
    _photom_active=lambda: photom,
    _diffusion_photom=lambda stage, batch, x0_hat, t, log=None, key="loss/photom", **k: logged.append(("photom", x0_hat, key)) or torch.tensor(
      {"D": 1.0, "C": 2.0}[x0_hat]),
    _log_metric=lambda stage, k, v, n: logged.append((k, float(v))),
    _log_parts=lambda stage, prefix, p, c: logged.extend((f"{prefix}/{k}", None) for k in p))


def test_train_step_loss_composition():
  batch = {"batch_size": 4, "x0_raw": torch.zeros(1, 14, 6, 8, 8)}
  logged = []
  loss = train_gs.GSLightningModule._diffusion_train_step(fake_train_module("both", logged), batch)
  assert float(loss.detach()) == pytest.approx(0.5 + 10 * 1.0 + 0.25 + 10 * 2.0)
  assert ("photom", "D", "loss/photom") in logged and ("photom", "C", "loss/photom_corr") in logged
  keys = dict(e for e in logged if e[0] != "photom")
  assert keys["loss/x0"] == 0.5 and keys["loss/x0_corr"] == 0.25 and "loss/x0_corr/opacity" in keys
  logged.clear()
  loss = train_gs.GSLightningModule._diffusion_train_step(fake_train_module("corrector", logged), batch)
  assert float(loss.detach()) == pytest.approx(0.5 + 0.25 + 10 * 2.0)
  assert [e for e in logged if e[0] == "photom"] == [("photom", "C", "loss/photom_corr")]
  logged.clear()   # the rendering loss not active yet: the two x0 losses
  loss = train_gs.GSLightningModule._diffusion_train_step(fake_train_module("both", logged, photom=False), batch)
  assert float(loss.detach()) == pytest.approx(0.75) and not [e for e in logged if e[0] == "photom"]


def test_photom_key():
  M = train_gs.GSLightningModule
  per = {"l1": torch.tensor([1.0, 2.0]), "total": torch.tensor([1.0, 2.0])}
  logged = {}
  fake = types.SimpleNamespace(
    cfg=OmegaConf.create({"diffusion": {"photom": {"t_range": [0.0, 1.0], "t_reduce": "max"}}}), device="cpu",
    model=types.SimpleNamespace(decode=lambda x, floor: x, floor_context=lambda b, d: None),
    _photom_per_volume=lambda batch, gauss: per, _log_metric=lambda stage, k, v, n: logged.__setitem__(k, float(v)))
  fake._log_photom = lambda *a, **k: M._log_photom(fake, *a, **k)
  fake._render_photom = lambda *a, **k: M._render_photom(fake, *a, **k)
  M._diffusion_photom(fake, "train", {"batch_size": 2}, None, torch.tensor([[0.1], [0.2]]), key="loss/photom_corr")
  assert set(logged) == {"loss/photom_corr_frac", "loss/photom_corr_l1", "loss/photom_corr"}


def test_eval_corrector_k():
  on, off = types.SimpleNamespace(has_corrector=True), types.SimpleNamespace(has_corrector=False)
  c = lambda **k: OmegaConf.create(k)
  assert eval_diffusion.corrector_k(c(corrector_k=None), on) == 1
  assert eval_diffusion.corrector_k(c(corrector_k=3), on) == 3
  assert eval_diffusion.corrector_k(c(corrector_k=0), on) == 0
  assert eval_diffusion.corrector_k(c(corrector_k=None), off) is None
  assert eval_diffusion.corrector_k(c(), off) is None
  with pytest.raises(SystemExit, match="no corrector"):
    eval_diffusion.corrector_k(c(corrector_k=1), off)
  with pytest.raises(SystemExit, match="layer_stages"):
    eval_diffusion.corrector_k(c(corrector_k=1, layer_stages=[[0]]), on)


@pytest.mark.cuda
def test_cuda_bf16_packed_train_and_sample():
  """On the GPU under bf16 autocast (the varlen flash path of the packed tokens): the corrector's loss trains C only, and sampling
  with K = 0..2 runs; K = 0 equals the model's samples without the corrector's calls."""
  m = corrector_model("empty").cuda()
  feats, hit, x0_raw, _, _ = golden.data()
  feats, hit, x0_raw = feats.cuda(), hit.cuda(), x0_raw.cuda()
  with torch.autocast("cuda", dtype=torch.bfloat16):
    loss, parts, counts, corr = m.training_loss(feats, hit, x0_raw, corrector=True)
    m.zero_grad(set_to_none=True)
    (loss + corr["loss"]).backward(retain_graph=True)
    assert all(p.grad is not None for p in m.corrector.parameters() if p.requires_grad and p.dim() > 1)
    m.zero_grad(set_to_none=True)
    corr["loss"].backward()
    assert all(p.grad is None or not p.grad.any() for p in m.head.parameters())
    with torch.no_grad():
      outs = [m.sample(feats, hit, seeds=[1, 2, 3], steps=3, hidden_shift=32.0, corrector_k=k) for k in (0, 1, 2)]
  assert all(torch.isfinite(v).all() for o in outs for v in o.values())
  assert not torch.equal(outs[0]["opacity"], outs[1]["opacity"])
