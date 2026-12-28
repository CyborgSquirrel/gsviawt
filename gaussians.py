"""Small Gaussian-parameter helpers, numpy/torch only: the SH band-0 constant, the opacity logit, the x0 opacity channel's forms
(opacity_form), the 4 quaternion forms of a Gaussian, and the layout of the diffusion model's x0 channels.

The one home of what module.py, fit_3dgs.py and gs_diffusion.py each used to define themselves (the old names are
re-exported there: `from module import SH_C0`, `gs_diffusion.quat_forms`, `gs_diffusion.SCALE`, ... keep working).
Importing this pulls in neither lightning nor wandb.

Left where they are on purpose (not the same numbers): gs_diffusion.encode_grid's own opacity logit (clip at 1e-6, then
clamped to +-OPACITY_LOGIT_CLAMP: the cached x0 moments depend on it), anchored_3dgs.py's (no clip) and
diffusion_schedule._logit (a timestep logit, torch).
"""

import numpy as np
import torch

SH_C0 = 0.28209479177387814  # SH band-0 constant, for RGB <-> sh0 in the .ply


def logit(x, eps):
  """numpy logit of x clipped into [eps, 1 - eps]. eps has no default on purpose: the call sites use different ones
  (module.init_gaussians and fit_3dgs.py 1e-4, encode_grid 1e-6), and it changes the result."""
  x = np.clip(x, eps, 1.0 - eps)
  return np.log(x / (1.0 - x))


# ---------------------------------------------------------------------------
# the x0 opacity channel's form (diffusion.scale_encoding.opacity_form; gs_diffusion.encode_grid / decode_x0, gs_fill's "off")
# ---------------------------------------------------------------------------

OPACITY_FORMS = ("logit", "sqrt", "softlogit")
OFF_LOGIT = -7.0   # the encoding's logit clamp, -gs_diffusion.OPACITY_LOGIT_CLAMP: "off" (sigmoid 9.1e-4 < gsplat's 1/255 cull)


def opacity_from_logit(lg, form, eps):
  """The x0 opacity channel of the (clamped, +-7) opacity logits lg (numpy): logit -> lg itself (the same array, bit for bit);
  sqrt -> sqrt(a); softlogit -> logit(eps + (1 - 2 eps) a); a = sigmoid(lg), in float64, the result in lg's dtype. So every form
  stores the same Gaussians (the logit form's targets after its clamp), only written differently."""
  if form == "logit":
    return lg
  a = 1.0 / (1.0 + np.exp(-np.asarray(lg, np.float64)))
  if form == "sqrt":
    out = np.sqrt(a)
  elif form == "softlogit":
    s = float(eps) + (1.0 - 2.0 * float(eps)) * a
    out = np.log(s / (1.0 - s))
  else:
    raise ValueError(f"opacity_form must be one of {OPACITY_FORMS}, got {form!r}")
  return out.astype(np.asarray(lg).dtype)


def opacity_off_value(form, eps):
  """The x0 opacity channel's value of "off" (opacity sigmoid(OFF_LOGIT)): OFF_LOGIT itself for the logit form."""
  if form == "logit":
    return OFF_LOGIT
  return float(opacity_from_logit(np.array([OFF_LOGIT]), form, eps)[0])


def opacity_decode(x, form, eps):
  """The x0 opacity channel x (torch, raw = de-normalized) -> opacity in [0, 1], differentiable: logit sigmoid(x) | sqrt
  clamp(x, 0, 1)^2 | softlogit clamp((sigmoid(x) - eps) / (1 - 2 eps), 0, 1)."""
  if form == "logit":
    return torch.sigmoid(x)
  if form == "sqrt":
    return x.clamp(0.0, 1.0).square()
  if form == "softlogit":
    return ((torch.sigmoid(x) - float(eps)) / (1.0 - 2.0 * float(eps))).clamp(0.0, 1.0)
  raise ValueError(f"opacity_form must be one of {OPACITY_FORMS}, got {form!r}")


def quat_forms(q):
  """(N, 4) wxyz -> (N, 4 forms, 4): q times 1, i, j, k -- the same Gaussian with two of its axes flipped (a 180 degree turn about
  one of its own axes). The 4 forms are exactly the rotations that leave an ellipsoid (with fixed axis order) unchanged.
  q a numpy array or a torch tensor (the result is the same kind)."""
  stack = torch.stack if isinstance(q, torch.Tensor) else np.stack
  w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  return stack([q, stack([-x, w, z, -y], 1), stack([-y, -z, w, x], 1), stack([-z, y, -x, w], 1)], 1)


# ---------------------------------------------------------------------------
# the diffusion model's x0 channels (gs_diffusion.py): per slot, these fields in this order
# ---------------------------------------------------------------------------

X0_FIELDS = ("opacity", "scale", "rotation", "sh_dc", "offset")
X0_DIMS = (1, 3, 4, 3, 3)
X0_CHANNELS = sum(X0_DIMS)   # 14
X0_SLICES = {name: slice(int(o), int(o) + d) for name, o, d in zip(X0_FIELDS, np.cumsum((0,) + X0_DIMS)[:-1], X0_DIMS)}
