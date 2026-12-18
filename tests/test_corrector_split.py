"""diffusion.corrector on the hybrid split-branch head (diffusion.split_branches, mid merged; hybrid B = schedule.phase 3,
hidden-synced t). Off: the split models are the code of 28dd842 bit for bit, and the single trunk's corrector is origin/corrector's
(0ba3162, the trunk corrector runs' code) bit for bit (tests/golden/make_corrector_split_golden.py). On: C is a second
SplitBranchHead (D's widths / mid / mid_dim, corrector.split's layout, default D's), built on a forked RNG (D's init unchanged); its
loss (D's split form) reaches C only; C gets D's per-layer (phase 3) t and D's detached prediction at the valid slots, D's noise
elsewhere; the sampler is Algorithm 2 for K = 0..3 (lockstep and hidden_shift 32) with the real heads, K = 0 = D alone;
checkpoints round-trip, old / mismatched ones are refused; the optimizer gets C."""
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
from test_corrector import assert_same, grid, no_tf32  # noqa: E402,F401  (no_tf32: the autouse fixture, here too)

GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden")
L, H = sg.L, sg.H
CORR = {"enabled": True, "num_blocks": 2, "photom": "both", "residual": False}


def split_corrector_model(token_drop="none", **corr):
  m, init = sg.build_split(token_drop, corrector={**CORR, **corr})
  sg.perturb(m.corrector, 9)   # a non-trivial corrector too
  return m, init


# ---------------------------------------------------------------- config


def test_normalize_corrector_split():
  assert gd.normalize_corrector({"split": {"mid_blocks": 3}})["split"] == {"in_blocks": None, "mid_blocks": 3, "out_blocks": None}
  for bad in ({"split": {"num_blocks": 2}}, {"split": {"mid_blocks": 0}}, {"split": {"in_blocks": -1}}):
    with pytest.raises(ValueError):
      gd.normalize_corrector(bad)
  with pytest.raises(SystemExit, match="only with diffusion.split_branches"):   # the trunk's corrector has num_blocks
    sg.base.build("none", corrector={**CORR, "split": {"mid_blocks": 1}})
  cfg = sg.split_cfg(corrector={**CORR, "split": {"mid_blocks": 1}})
  cfg.diffusion.split_branches = {"enabled": True, "dim": 64, "image_dim": 16, "num_blocks": 2}   # mid none
  with pytest.raises(SystemExit, match="mid shared"):
    gd.GSDiffusionModel(cfg, sg.base.stats())
  cfg.diffusion.corrector.split = None   # mid none, mirrored: C = D's num_blocks
  m = gd.GSDiffusionModel(cfg, sg.base.stats())
  assert len(m.corrector.blocks) == 2 and m.corrector.mid == "none"


# ---------------------------------------------------------------- off = before; the trunk corrector = origin/corrector


@pytest.mark.parametrize("token_drop", ["none", "empty"])
@pytest.mark.parametrize("extra", [{}, {"corrector": {"enabled": False, "num_blocks": 7, "split": {"mid_blocks": 1}}},
                                   {"render_cond": {"mode": "off"}}])
def test_split_off_is_28dd842_bit_for_bit(token_drop, extra):
  ref = torch.load(os.path.join(GOLDEN, "split_off_28dd842.pt"), weights_only=False)[token_drop]
  m, _ = sg.build_split(token_drop, **extra)
  assert not m.has_corrector and not any(k.startswith("corrector.") for k in m.state_dict())
  got = sg.record_split_off(token_drop, **extra)
  assert float(got["head"].norm()) > 1 and float(got["head_branches"].norm()) > 1   # (not vacuous)
  grads, ref_grads = got.pop("grads"), ref.pop("grads")
  assert_same(got, ref)
  # (the split head always runs on packed rows: its backward's index gathers accumulate in a nondeterministic order on the CPU,
  # ~1e-7 relative run to run at 28dd842 itself: equal up to rounding)
  assert_same(grads, ref_grads, 1e-6)


@pytest.mark.parametrize("token_drop", ["none", "empty", "residual"])
def test_trunk_corrector_is_0ba3162_bit_for_bit(token_drop):
  ref = torch.load(os.path.join(GOLDEN, "corrector_on_0ba3162.pt"), weights_only=False)[token_drop]
  got = (sg.record_corrector_on("empty", residual=True, photom="corrector") if token_drop == "residual"
         else sg.record_corrector_on(token_drop))
  grads, ref_grads = got.pop("grads"), ref.pop("grads")
  assert_same(got, ref)
  assert_same(grads, ref_grads, None if token_drop == "none" else 1e-6)


# ---------------------------------------------------------------- construction


def test_split_corrector_builds_a_second_split_head_and_keeps_the_denoiser_init():
  torch.manual_seed(0)
  off = gd.GSDiffusionModel(sg.split_cfg(), sg.base.stats())
  rng_off = torch.get_rng_state()
  torch.manual_seed(0)
  on = gd.GSDiffusionModel(sg.split_cfg(corrector=CORR), sg.base.stats())
  assert torch.equal(torch.get_rng_state(), rng_off)                     # built on a forked RNG
  c, d = on.corrector, on.head
  assert isinstance(c, gd.SplitBranchHead) and on.has_corrector
  assert (c.dim, c.mid, c.mid_dim, c.n_in, len(c.blocks), len(c.mid_blocks)) == (d.dim, "merged", 128, 1, 2, 2)
  assert c.in_image_w.shape == d.in_image_w.shape and c.merge.weight.shape == d.merge.weight.shape
  assert c.cond == d.cond and c.mid_cond == d.mid_cond                   # the same per-layer t / FiLM pattern
  sd_off, sd_on = off.state_dict(), on.state_dict()
  assert set(sd_on) == set(sd_off) | {k for k in sd_on if k.startswith("corrector.")}
  assert {k[len("corrector."):] for k in sd_on if k.startswith("corrector.")} == {k[len("head."):] for k in sd_off if k.startswith("head.")}
  assert all(torch.equal(sd_off[k], sd_on[k]) for k in sd_off)
  # its own layout: corrector.split (a key null: D's)
  torch.manual_seed(0)
  own = gd.GSDiffusionModel(sg.split_cfg(corrector={**CORR, "split": {"in_blocks": 2, "mid_blocks": 1}}), sg.base.stats())
  assert (own.corrector.n_in, len(own.corrector.blocks), len(own.corrector.mid_blocks)) == (2, 3, 1)
  assert all(torch.equal(sd_off[k], v) for k, v in own.state_dict().items() if k in sd_off)


# ---------------------------------------------------------------- training


def spy(m):
  """Records the (x_net, t) every call of D (m.head) and C (m.corrector) gets."""
  calls = []
  for name, mod in (("D", m.head), ("C", m.corrector)):
    mod.register_forward_pre_hook(lambda _m, args, kw, name=name: calls.append((name, args[1].detach().clone(), args[2].clone())),
                                  with_kwargs=True)
  return calls


@pytest.mark.parametrize("token_drop", ["none", "empty"])
def test_split_corrector_loss_reaches_the_corrector_only(token_drop):
  m, _ = split_corrector_model(token_drop)
  feats, hit, x0_raw, _, _ = sg.base.data()
  feats = feats.clone().requires_grad_(True)
  calls = spy(m)
  torch.manual_seed(7)
  loss, parts, counts, x0_hat, t, corr = m.training_loss(feats, hit, x0_raw, return_pred=True, corrector=True)
  m.zero_grad(set_to_none=True)
  corr["loss"].backward(retain_graph=True)
  assert all(p.grad is None or not p.grad.any() for p in m.head.parameters())   # sg(x0_hat): nothing reaches D
  assert any(p.grad is not None and p.grad.any() for p in m.corrector.parameters())
  assert feats.grad is not None and feats.grad.any()
  m.zero_grad(set_to_none=True)
  loss.backward()
  assert all(p.grad is None for p in m.corrector.parameters())
  # phase 3 (hidden-synced t): C gets D's per-layer t, D's detached prediction at the valid slots and D's noise elsewhere
  assert [c[0] for c in calls] == ["D", "C"]
  (_, x_d, t_d), (_, x_c, t_c) = calls
  assert t_d.shape == (3, L) and torch.equal(t_c, t_d) and torch.equal(t, t_d)
  assert not torch.equal(t_d[:, 0:1].expand_as(t_d), t_d)               # (a per-layer t, not one shared value)
  a = hit[:, :, None].float()
  assert torch.equal(x_c, a * x0_hat.detach() + (1 - a) * x_d)          # (invalid slots: D's input there is the noise)
  # C's loss: D's split form (the 16 branch channels), its parts D's
  x0 = m.normalize(x0_raw)
  with torch.no_grad():
    merged, br = m.corrector(feats, x_c, t_c, m.pack(hit), branches=True)
  torch.testing.assert_close(corr["x0_hat"], merged)
  ref = ((br - x0[:, :, list(gd.SPLIT_INDEX)]).square() * a).sum() / (a.sum() * 16)
  torch.testing.assert_close(corr["loss"], ref)
  assert set(corr["parts"]) == set(parts) - {"cond_drop"} and "merged" in corr["parts"] and "opacity_colour" in corr["parts"]
  torch.testing.assert_close(corr["parts"]["merged"], ((merged - x0).square() * a).sum() / (a.sum() * gd.CHANNELS))


def test_split_training_loss_with_and_without_the_corrector_flag():
  m, _ = split_corrector_model()
  feats, hit, x0_raw, _, _ = sg.base.data()
  torch.manual_seed(7)
  a = m.training_loss(feats, hit, x0_raw, return_pred=True)
  rng_a = torch.get_rng_state()
  torch.manual_seed(7)
  b = m.training_loss(feats, hit, x0_raw, return_pred=True, corrector=True)
  assert len(a) == 5 and len(b) == 6 and torch.equal(torch.get_rng_state(), rng_a)
  assert torch.equal(a[0], b[0]) and torch.equal(a[3], b[3]) and torch.equal(a[4], b[4])
  assert len(m.training_loss(feats, hit, x0_raw, seeds=[1, 2, 3], corrector=True)) == 4
  # D's loss / prediction on the corrector model = the corrector-off model's (same D weights)
  off, _ = sg.build_split("none")
  torch.manual_seed(7)
  c = off.training_loss(feats, hit, x0_raw, return_pred=True)
  assert torch.equal(a[0], c[0]) and torch.equal(a[3], c[3])


def test_split_residual_is_the_identity_at_init():
  m, _ = sg.build_split("none", corrector={**CORR, "residual": True})   # (C unperturbed: zero-init readout)
  feats, hit, _, x_net, t = sg.base.data()
  a = hit[:, :, None].float()
  x0p = torch.randn_like(x_net)
  out, out_br = m._correct(feats, x0p, x_net, a, t, None, branches=True)
  torch.testing.assert_close(out, x0p)
  torch.testing.assert_close(out_br, x0p[:, :, list(gd.SPLIT_INDEX)])
  torch.testing.assert_close(m._correct(feats, x0p, x_net, a, t, None), x0p)


# ---------------------------------------------------------------- the sampler: Algorithm 2 with the real split heads


def manual_sample(m, feats, hit, seeds, steps, K, alpha):
  """Algorithm 2 by hand: per step pred = D(x_t, t); K times pred = C(a pred + (1 - a) eps, t); per-layer Euler step."""
  b = hit.shape[0]
  _, eps = m.eval_noise(seeds, (b, L, gd.CHANNELS, H, H), "cpu")
  a = hit[:, :, None].float()
  x, pack, ts_l = eps.clone(), m.pack(hit), grid(steps, alpha)
  for i in range(steps):
    t = ts_l[i][None].expand(b, L)
    pred = m.head(feats, a * x + (1 - a) * eps, t, pack).float()
    for _ in range(K):
      pred = m.corrector(feats, a * pred + (1 - a) * eps, t, pack).float()
    t5, t5n = ts_l[i][None, :, None, None, None], ts_l[i + 1][None, :, None, None, None]
    x = x - (t5 - t5n) * (x - pred) / t5
  return m.decode(x)


@pytest.mark.parametrize("alpha", [None, 32.0])
@pytest.mark.parametrize("K", [0, 1, 2, 3])
def test_split_sampler_is_algorithm_2(K, alpha):
  m, _ = split_corrector_model("empty")
  feats, hit, _, _, _ = sg.base.data()
  calls = spy(m)
  steps = 3
  with torch.no_grad():
    out = m.sample(feats, hit, seeds=[1, 2, 3], steps=steps, hidden_shift=alpha, corrector_k=K)
    n = len(calls)
    ref = manual_sample(m, feats, hit, [1, 2, 3], steps, K, alpha)
  assert_same(out, ref, 1e-6)
  assert [c[0] for c in calls[:n]] == (["D"] + ["C"] * K) * steps
  for i in range(steps):                                                 # every call of a step at that step's per-layer t
    for c in calls[i * (K + 1):(i + 1) * (K + 1)]:
      torch.testing.assert_close(c[2], grid(steps, alpha)[i][None].expand(3, L))


@pytest.mark.parametrize("alpha", [None, 32.0])
def test_split_k0_is_the_denoiser_alone(alpha):
  m, _ = split_corrector_model("empty")
  off, _ = sg.build_split("empty")   # the same D weights (C on a forked RNG; the same perturbation of D)
  feats, hit, x0_raw, _, _ = sg.base.data()
  with torch.no_grad():
    a = m.sample(feats, hit, seeds=[1, 2, 3], steps=3, hidden_shift=alpha, corrector_k=0)
    b = off.sample(feats, hit, seeds=[1, 2, 3], steps=3, hidden_shift=alpha)
    assert_same(a, b)
    assert_same(m.sample(feats, hit, seeds=[1, 2, 3], steps=3, hidden_shift=alpha),
                m.sample(feats, hit, seeds=[1, 2, 3], steps=3, hidden_shift=alpha, corrector_k=1))   # default K = 1
    lock = (m.normalize(x0_raw), [0])
    assert_same(m.sample(feats, hit, seeds=[1, 2, 3], steps=3, lock=lock, corrector_k=0), off.sample(feats, hit, seeds=[1, 2, 3],
                                                                                                    steps=3, lock=lock))
    assert not torch.equal(a["opacity"], m.sample(feats, hit, seeds=[1, 2, 3], steps=3, hidden_shift=alpha, corrector_k=1)["opacity"])


# ---------------------------------------------------------------- checkpoints, optimizer


def test_split_checkpoint_round_trip_and_refusals(tmp_path):
  on, _ = split_corrector_model("empty")
  on2, _ = sg.build_split("empty", corrector=CORR)
  on2.load_state_dict(on.state_dict(), strict=True)
  feats, hit, _, _, _ = sg.base.data()
  with torch.no_grad():
    assert_same(on.sample(feats, hit, seeds=[1, 2, 3], steps=2, hidden_shift=32.0, corrector_k=2),
                on2.sample(feats, hit, seeds=[1, 2, 3], steps=2, hidden_shift=32.0, corrector_k=2))
  off, _ = sg.build_split("empty")
  sd = lambda m: {f"model.{k}": v for k, v in m.state_dict().items()}
  train_gs.check_corrector_state(off, sd(off), "old")
  train_gs.check_corrector_state(on, sd(on), "new")
  with pytest.raises(SystemExit, match="no corrector weights"):
    train_gs.check_corrector_state(on, sd(off), "old")
  with pytest.raises(SystemExit, match="has corrector weights"):
    train_gs.check_corrector_state(off, sd(on), "new")
  mod = lambda m: types.SimpleNamespace(model=m, ema=None, load_state_dict=lambda s, strict: torch.nn.ModuleDict({"model": m})
                                        .load_state_dict(s, strict=strict))
  save = lambda m, name: (torch.save({"state_dict": sd(m)}, tmp_path / name), str(tmp_path / name))[1]
  with pytest.raises(SystemExit, match="no corrector weights"):                 # an old (no corrector) split checkpoint
    eval_diffusion.load_checkpoint(mod(on2), save(off, "old.ckpt"))
  assert eval_diffusion.load_checkpoint(mod(sg.build_split("empty")[0]), str(tmp_path / "old.ckpt")) is False
  other, _ = sg.build_split("empty", corrector={**CORR, "split": {"mid_blocks": 1}})   # a different corrector layout
  with pytest.raises(SystemExit, match="state_dict mismatch"):
    eval_diffusion.load_checkpoint(mod(other), save(on, "new.ckpt"))
  trunk, _ = sg.build_trunk_corrector("empty")                                  # a trunk corrector checkpoint
  with pytest.raises((SystemExit, RuntimeError)):
    eval_diffusion.load_checkpoint(mod(on2), save(trunk, "trunk.ckpt"))
  fake = types.SimpleNamespace(cfg=OmegaConf.create({"diffusion": {"enabled": True}}), model=on, ema="untouched")
  with pytest.raises(SystemExit, match="no corrector weights"):
    train_gs.GSLightningModule.on_load_checkpoint(fake, {"state_dict": sd(off), "x0_encoding": None})


def test_split_optimizer_gets_the_corrector_with_optim_groups():
  m, _ = split_corrector_model()
  m.backbone = torch.nn.Linear(2, 2)
  cfg = OmegaConf.create({"optim": {"_target_": "torch.optim.AdamW", "_partial_": True, "lr": 1e-3},
                          "optim_groups": {"backbone": {"lr": 1e-2}}})
  out = train_gs.GSLightningModule.configure_optimizers(types.SimpleNamespace(cfg=cfg, model=m, clock=None))
  ids = {id(p) for g in out["optimizer"].param_groups for p in g["params"]}
  assert all(id(p) in ids for p in m.corrector.parameters()) and all(id(p) in ids for p in m.head.parameters())


@pytest.mark.cuda
def test_cuda_bf16_split_train_and_sample():
  """GPU, bf16 autocast, packed varlen attention: C's loss trains C only; sampling K = 0..2 under MF32 runs and K changes it."""
  m, _ = split_corrector_model("empty")
  m = m.cuda()
  feats, hit, x0_raw, _, _ = sg.base.data()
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
