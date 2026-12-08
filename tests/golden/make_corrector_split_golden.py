"""Golden outputs for tests/test_corrector_split.py (CPU):
  split_off_28dd842.pt      hybrid split-branch models (SplitBranchHead, mid merged, 1 / 2 / 1 blocks, schedule.phase 3 = hidden-
                            synced t), token_drop none / empty, WITHOUT a corrector, as computed by the code of commit 28dd842 (before
                            diffusion.corrector): init, head output (+ branch outputs), training loss + parts + gradients + random
                            stream, samples (lockstep, hidden_shift 32, lock_layers), forward.
  corrector_on_0ba3162.pt   the single-trunk model WITH the corrector (origin/corrector 0ba3162, the trunk corrector runs' code):
                            init, training loss + the corrector's loss dict + gradients + random stream, samples for corrector_k
                            0..3 (lockstep, hidden_shift 32, lock_layers).
Run from the repo root with GSD_ROOT = a checkout of the commit whose gs_diffusion.py is to be recorded:
  GSD_ROOT=/tmp/gsd_28dd842 python tests/golden/make_corrector_split_golden.py split_off
  GSD_ROOT=/tmp/gsd_0ba3162 python tests/golden/make_corrector_split_golden.py corrector_on"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
  sys.path.insert(0, os.environ["GSD_ROOT"])   # the recorded commit's gs_diffusion (imported before the helper below)
import gs_diffusion as gd  # noqa: E402

sys.path.insert(0, HERE)
import make_corrector_off_golden as base  # noqa: E402

L, H = base.L, base.H
SPLIT = {"enabled": True, "dim": 64, "image_dim": 16, "mid": "merged", "mid_dim": 128, "in_blocks": 1, "mid_blocks": 2,
         "out_blocks": 1}
CORR = {"enabled": True, "num_blocks": 2, "photom": "both", "residual": False}
SPLIT_ZERO_INIT = ("out_w", "out_b", "unmerge_w", "unmerge_b", "film2_w", "film2_b", "ls1", "ls2")


def split_cfg(**diffusion):
  cfg = base.model_cfg(split_branches=SPLIT, **diffusion)
  cfg.diffusion.schedule.phase = 3   # hybrid B: hidden-synced t
  return cfg


def perturb(module, seed):
  """A non-trivial head (its zero-init readout / unmerge / FiLM and LayerScale 1e-4 would make the comparisons vacuous)."""
  g = torch.Generator().manual_seed(seed)
  with torch.no_grad():
    for n, p in module.named_parameters():
      leaf = n.rsplit(".", 1)[-1]
      if n.startswith("out.") or ".ls" in n or leaf in SPLIT_ZERO_INIT:
        p.copy_(0.05 * torch.randn(p.shape, generator=g))


def build_split(token_drop, **diffusion):
  torch.manual_seed(0)
  m = gd.GSDiffusionModel(split_cfg(token_drop=token_drop, **diffusion), base.stats())
  init = {k: v.clone() for k, v in m.state_dict().items()}
  perturb(m.head, 1)
  m._feats = lambda f: f
  return m, init


def build_trunk_corrector(token_drop, **corr):
  m, init = base.build(token_drop, corrector={**CORR, **corr})
  perturb(m.corrector, 9)
  return m, init


def record_split_off(token_drop, **diffusion):
  m, init = build_split(token_drop, **diffusion)
  feats, hit, x0_raw, x_net, t = base.data()
  out = {"init": base.fingerprint(init)}
  with torch.no_grad():
    out["head"], out["head_branches"] = m.head(feats, x_net, t, m.pack(hit), branches=True)
  m.zero_grad(set_to_none=True)
  torch.manual_seed(7)
  loss, parts, counts, x0_hat, tt = m.training_loss(feats, hit, x0_raw, return_pred=True)
  loss.backward()
  out.update(loss=loss.detach(), parts={k: v.clone() for k, v in parts.items()}, x0_hat=x0_hat.detach(), t=tt,
             grads=base.fingerprint({n: p.grad for n, p in m.named_parameters() if p.grad is not None}),
             rng=torch.get_rng_state())
  with torch.no_grad():
    out["val_loss"] = m.training_loss(feats, hit, x0_raw, seeds=[4, 5, 6])[0]
    out["sample"] = m.sample(feats, hit, seeds=[1, 2, 3], steps=3)
    out["sample_mf32"] = m.sample(feats, hit, seeds=[1, 2, 3], steps=4, hidden_shift=32.0)
    out["sample_lock"] = m.sample(feats, hit, seeds=[1, 2, 3], steps=3, lock=(m.normalize(x0_raw), [0]))
    out["forward"] = m((feats, hit, [1, 2, 3], None))
  return out


def record_corrector_on(token_drop, **corr):
  m, init = build_trunk_corrector(token_drop, **corr)
  feats, hit, x0_raw, _, _ = base.data()
  out = {"init": base.fingerprint(init)}
  m.zero_grad(set_to_none=True)
  torch.manual_seed(7)
  loss, parts, counts, x0_hat, tt, c = m.training_loss(feats, hit, x0_raw, return_pred=True, corrector=True)
  (loss + c["loss"]).backward()
  out.update(loss=loss.detach(), parts={k: v.clone() for k, v in parts.items()}, x0_hat=x0_hat.detach(), t=tt,
             corr_loss=c["loss"].detach(), corr_parts={k: v.clone() for k, v in c["parts"].items()},
             corr_x0_hat=c["x0_hat"].detach(),
             grads=base.fingerprint({n: p.grad for n, p in m.named_parameters() if p.grad is not None}),
             rng=torch.get_rng_state())
  with torch.no_grad():
    out["val"] = m.training_loss(feats, hit, x0_raw, seeds=[4, 5, 6], corrector=True)[3]["loss"]
    for k in range(4):
      out[f"sample_k{k}"] = m.sample(feats, hit, seeds=[1, 2, 3], steps=3, corrector_k=k)
      out[f"sample_mf32_k{k}"] = m.sample(feats, hit, seeds=[1, 2, 3], steps=4, hidden_shift=32.0, corrector_k=k)
    out["sample_lock_k2"] = m.sample(feats, hit, seeds=[1, 2, 3], steps=3, lock=(m.normalize(x0_raw), [0]), corrector_k=2)
    out["forward"] = m((feats, hit, [1, 2, 3], None))
  return out


if __name__ == "__main__":
  which = sys.argv[1]
  if which == "split_off":
    path, rec = os.path.join(HERE, "split_off_28dd842.pt"), record_split_off
  elif which == "corrector_on":
    path, rec = os.path.join(HERE, "corrector_on_0ba3162.pt"), lambda d: record_corrector_on(d)
  else:
    raise SystemExit(f"split_off | corrector_on, got {which!r}")
  print("gs_diffusion from", gd.__file__)
  out = {d: rec(d) for d in ("none", "empty")}
  if which == "corrector_on":
    out["residual"] = record_corrector_on("empty", residual=True, photom="corrector")
  torch.save(base.compact(out), path)
  print("wrote", path)
