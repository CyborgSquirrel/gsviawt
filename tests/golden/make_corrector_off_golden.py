"""Writes tests/golden/corrector_off_28dd842.pt: a small GSDiffusionModel's init (state_dict), head output, training loss + parts +
gradients and samples (lockstep, hidden_shift 32, lock_layers) as computed by the code of commit 28dd842 (before
diffusion.corrector). tests/test_corrector.py checks that the current code with the corrector off reproduces them. Run (CPU) from the
repo root at 28dd842: python tests/golden/make_corrector_off_golden.py"""
import os
import sys

import torch
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import gs_diffusion as gd  # noqa: E402

L, GRID, PS, FEAT = 6, 4, 2, 32
H = GRID * PS
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corrector_off_28dd842.pt")


# speedups=none (conf/speedups/none.yaml; absent at 28dd842, where the key is ignored): the golden values are the code before the
# speed-ups, and a config without the group now gets them all (gs_diffusion.SPEEDUP_DEFAULTS); the speed-ups' own paths are
# compared with these in tests/test_speedups.py
_NONE = os.path.join(ROOT, "conf", "speedups", "none.yaml")
SPEEDUPS_NONE = OmegaConf.to_container(OmegaConf.load(_NONE)) if os.path.exists(_NONE) else {}


def model_cfg(**diffusion):
  return OmegaConf.create({
    "speedups": SPEEDUPS_NONE,
    "model": {"backbone": {"_target_": "torch.nn.Identity"}, "patch_size": PS, "feature_dim": FEAT,
              "transformer": {"layer_scale_init": 1e-4}},
    "data": {"num_layers": L},
    "diffusion": {"num_blocks": 2, "img_token_scale": 0.3, "steps": 3, "eval_seed": 0, "dim": 64, "in_proj": "split",
                  "in_proj_image_dim": 16, "attention": "global",
                  "schedule": {"standard": {"mu": 0.0, "sigma": 1.0}, "plateau": {"mu": 0.0, "sigma": 1.0, "mirror": False},
                               "uniform": True, "phase": 1},
                  **diffusion}})


def stats():
  return torch.zeros(gd.CHANNELS), torch.ones(gd.CHANNELS), -3 * torch.ones(gd.CHANNELS), 3 * torch.ones(gd.CHANNELS)


def build(token_drop, **diffusion):
  torch.manual_seed(0)
  m = gd.GSDiffusionModel(model_cfg(token_drop=token_drop, **diffusion), stats())
  init = {k: v.clone() for k, v in m.state_dict().items()}
  g = torch.Generator().manual_seed(1)
  with torch.no_grad():   # a non-trivial head (zero-init out / LayerScale 1e-4 would make the comparisons vacuous)
    for n, p in m.head.named_parameters():
      if n.startswith("out.") or ".ls" in n:
        p.copy_(0.05 * torch.randn(p.shape, generator=g))
  m._feats = lambda f: f
  return m, init


def data(b=3, seed=2):
  g = torch.Generator().manual_seed(seed)
  feats = torch.randn(b, L, GRID * GRID, FEAT, generator=g)
  depth = torch.randint(0, L + 1, (b, H, H), generator=g)
  hit = torch.arange(L)[None, :, None, None] < depth[:, None]
  hit &= torch.rand(hit.shape, generator=g) < 0.9
  x0_raw = torch.randn(b, gd.CHANNELS, L, H, H, generator=g)
  x_net = torch.randn(b, L, gd.CHANNELS, H, H, generator=g)
  t = torch.rand(b, L, generator=g)
  return feats, hit, x0_raw, x_net, t


def fingerprint(sd):
  """{name: (float64 sum, float64 sum of squares, the first 8 values)}: the tensors themselves would make a 4 MB golden file."""
  return {k: (v.double().sum(), v.double().square().sum(), v.flatten()[:8].clone()) for k, v in sd.items()}


def record(token_drop, **diffusion):
  """diffusion: more config keys (the test's corrector off: none, or {"corrector": {"enabled": False}})."""
  m, init = build(token_drop, **diffusion)
  feats, hit, x0_raw, x_net, t = data()
  out = {"init": fingerprint(init)}
  with torch.no_grad():
    out["head"] = m._head(feats, x_net, t, m.pack(hit), hit=hit)
  m.zero_grad(set_to_none=True)
  torch.manual_seed(7)
  loss, parts, counts, x0_hat, tt = m.training_loss(feats, hit, x0_raw, return_pred=True)
  loss.backward()
  out.update(loss=loss.detach(), parts={k: v.clone() for k, v in parts.items()}, x0_hat=x0_hat.detach(), t=tt,
             grads=fingerprint({n: p.grad for n, p in m.named_parameters() if p.grad is not None}),
             rng=torch.get_rng_state())
  with torch.no_grad():
    out["val_loss"] = m.training_loss(feats, hit, x0_raw, seeds=[4, 5, 6])[0]
    out["sample"] = m.sample(feats, hit, seeds=[1, 2, 3], steps=3)
    out["sample_mf32"] = m.sample(feats, hit, seeds=[1, 2, 3], steps=4, hidden_shift=32.0)
    out["sample_lock"] = m.sample(feats, hit, seeds=[1, 2, 3], steps=3, lock=(m.normalize(x0_raw), [0]))
    out["forward"] = m((feats, hit, [1, 2, 3], None))
  return out


def compact(x):
  """Every tensor cloned (torch.save writes a view's whole storage)."""
  if isinstance(x, dict):
    return {k: compact(v) for k, v in x.items()}
  if isinstance(x, (tuple, list)):
    return type(x)(compact(v) for v in x)
  return x.clone() if torch.is_tensor(x) else x


if __name__ == "__main__":
  torch.save(compact({d: record(d) for d in ("none", "empty")}), OUT)
  print("wrote", OUT)
