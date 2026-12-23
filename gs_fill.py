"""diffusion.fill: smooth (push-pull) filling of the x0 parameter maps, as the fill/split spectral analysis measured them
(bla/fill_split_spectra/fs_compute.py: push_pull, fill_layer and its T1 / whole-layer passes, moved here unchanged).

Per grid, on the raw x0 encode_grid gives (CHANNELS, L, H, W), float64, every layer on its own, every channel on its own:
  1. free hit slots (free: dead = fitted opacity < opacity_threshold | importance = dead | the least important prune_frac of the
     grid's Gaussians): push-pull filled from the KEPT hit slots, then their opacity logit set to OFF_LOGIT (-7: the encoding's
     clamp, sigmoid 9.1e-4 < gsplat's 1/255 cutoff -- off, invisible). free none: no such pass. (diffusion.scale_encoding.opacity_form
     sqrt / softlogit: the opacity channel is that form, push-pulled as it is; "off" is its value of opacity sigmoid(-7), off_value.)
  2. nohit: the slots without a depth-peel hit push-pull filled from ALL hit slots (the freed ones with their pass-1 values
     included); the opacity there is the filled value (never rendered).
freed_opacity keep (instead of off): pass 1 fills the freed slots' 13 other channels as above, but their opacity logit stays the
slot's own encoded (fitted) value instead of OFF_LOGIT -- a dead Gaussian's logit, < logit(opacity_threshold) (the fitter freezes
them near -5.54: sigmoid ~ 1/255, so they render faintly or are culled, as in the original fit). Pass 2 then sees those values
(the no-hit opacity near freed slots is filled from them, not from -7); every other channel and slot is the off fill's.
Push-pull (Gortler et al. 1996): pull = 2x2 averages weighted by the source mask down to 1x1 (coarse weight min(1, sum w));
push = bilinear upsample, fine = w v + (1 - w) up. Quaternions are sign-aligned to the layer's mean axis (Markley: principal
eigenvector of sum q q^T over the sources) before the averaging, renormalized and put back to w >= 0 after (an average that
cancels: the mean axis). A layer without any source slot: its holes 0.
method const: nothing is filled here (the x0 stays 0 at the no-hit slots); GSDiffusionModel sets the no-hit targets of kept
tokens to 0 in NORMALIZED units (each channel's data mean) and treats them like filled ones (input, loss, sampler feedback).
method nearest (instead of push-pull): every hole COPIES all channels of its nearest source slot of the same layer (Euclidean
pixel distance; ties: the smallest row-major index), found by jump flooding (nearest_index); the two passes, the -7 of the freed
slots and the empty layers as above. Quaternions are copied as they are. align False (rot_form bk, whose stored quaternion
versions are neighbour-consistent): the push-pull averages the quaternions as stored (no Markley sign alignment, no w >= 0 after);
the Markley axis only where an average cancels.
method mix: per hole mix_alpha * NN + (1 - mix_alpha) * push-pull, both of the same pass (the NN of the same sources), every
channel; the kept / hit slots exact, the two passes, the -7 of the freed slots and the empty layers as above. Quaternions follow the
push-pull's convention: the NN copy is taken from the values the push-pull averages (align True: sign-aligned to the layer's mean
axis; align False, rot_form bk: as stored), mixed with the push-pull's renormalized quaternion, renormalized (the Markley axis where
the mix cancels), w >= 0 after only with align True. (The offline analysis bla/smooth_fill/normconv sign-aligned for every
encoding; with bk the training mixes the stored versions.) mix_alpha 0: push-pull, 1: nearest (to float rounding).
loss (training): dense = the filled no-hit slots of kept tokens are in the x0 loss | hit = only the hit slots (the baseline's loss
mask; the filled slots are still the network input and fed back when sampling).

importance (free importance): I_i = sum over the fit's training views (anchor + views 0, 5, ..., 40 of the mesh) of
sum_pixels w_ip (gsplat's compositing weight alpha T), exact via a 1-channel colour-1 render's gradient (blend_weight;
bla/gaussian_importance/gi_compute.py). The ranking (ascending importance, ties by row: np.lexsort) is precomputed per shard by
compute_importance.py into an importance file holding each grid's least-important-prune_frac mask (packed bits, grid row order)."""

import functools
import glob
import math
import os

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data

import grid_io
from gaussians import OFF_LOGIT, opacity_off_value   # OFF_LOGIT -7.0 = -gs_diffusion.OPACITY_LOGIT_CLAMP
QUAT = slice(4, 8)
FILL_MODES = ("off", "on")
FILL_FREES = ("none", "dead", "importance")
FILL_METHODS = ("pushpull", "nearest", "const", "mix")   # const: no fill here; the model's no-hit targets are 0 normalized (the
                                                         # mean); mix: mix_alpha NN + (1 - mix_alpha) push-pull
FILL_LOSSES = ("dense", "hit")
FILL_FREED_OPACITIES = ("off", "keep")   # the freed slots' opacity logit: OFF_LOGIT | their own encoded (fitted) value
FILL_DEFAULTS = dict(mode="off", nohit=True, free="none", opacity_threshold=0.01, prune_frac=0.5, masks=None, method="pushpull",
                     loss="dense", mix_alpha=0.5, freed_opacity="off")
FILL_DTYPE = torch.float32      # fill_x0: the fill's dtype (float64 is ~18x slower on consumer GPUs; equal to fs_compute to ~1e-5)
TRAIN_VIEWS = tuple(range(0, 45, 5))   # the importance's views (with the anchor)
IMPORTANCE_LAYOUT = "importance_low"


def normalize_fill(d):
  """diffusion.fill (None / missing keys: the defaults, off) -> the complete, validated dict. mode off (YAML false / null: off)."""
  d = {**FILL_DEFAULTS, **dict(d or {})}
  unknown = sorted(set(d) - set(FILL_DEFAULTS))
  if unknown:
    raise ValueError(f"diffusion.fill: unknown keys {unknown}")
  d["mode"] = "off" if d["mode"] in (False, None) else ("on" if d["mode"] is True else str(d["mode"]))
  if d["mode"] not in FILL_MODES:
    raise ValueError(f"diffusion.fill.mode must be one of {FILL_MODES}, got {d['mode']!r}")
  d["free"] = "none" if d["free"] in (False, None) else str(d["free"])
  if d["free"] not in FILL_FREES:
    raise ValueError(f"diffusion.fill.free must be one of {FILL_FREES}, got {d['free']!r}")
  d["nohit"] = bool(d["nohit"])
  d["opacity_threshold"] = float(d["opacity_threshold"])
  d["prune_frac"] = float(d["prune_frac"])
  if not 0 < d["opacity_threshold"] < 1:
    raise ValueError(f"diffusion.fill.opacity_threshold must be in (0, 1), got {d['opacity_threshold']}")
  if not 0 < d["prune_frac"] < 1:
    raise ValueError(f"diffusion.fill.prune_frac must be in (0, 1), got {d['prune_frac']}")
  d["masks"] = None if d["masks"] is None else str(d["masks"])
  d["method"], d["loss"] = str(d["method"]), str(d["loss"])
  if d["method"] not in FILL_METHODS:
    raise ValueError(f"diffusion.fill.method must be one of {FILL_METHODS}, got {d['method']!r}")
  if d["loss"] not in FILL_LOSSES:
    raise ValueError(f"diffusion.fill.loss must be one of {FILL_LOSSES}, got {d['loss']!r}")
  d["mix_alpha"] = float(d["mix_alpha"])
  if not 0 <= d["mix_alpha"] <= 1:
    raise ValueError(f"diffusion.fill.mix_alpha must be in [0, 1], got {d['mix_alpha']}")
  d["freed_opacity"] = "off" if d["freed_opacity"] in (False, None) else str(d["freed_opacity"])   # (YAML 1.1: off = False)
  if d["freed_opacity"] not in FILL_FREED_OPACITIES:
    raise ValueError(f"diffusion.fill.freed_opacity must be one of {FILL_FREED_OPACITIES}, got {d['freed_opacity']!r}")
  if d["mode"] == "on" and d["freed_opacity"] == "keep" and d["free"] == "none":
    raise ValueError("diffusion.fill.freed_opacity=keep needs free slots (diffusion.fill.free dead | importance)")
  if d["method"] == "const" and (not d["nohit"] or d["free"] != "none"):
    raise ValueError("diffusion.fill.method=const: only nohit=true, free=none (the no-hit targets are the channel means)")
  if d["mode"] == "on" and not d["nohit"] and d["free"] == "none":
    raise ValueError("diffusion.fill.mode=on with nohit=false and free=none: nothing to fill")
  if d["mode"] == "on" and d["free"] == "importance" and d["masks"] is None:
    raise ValueError("diffusion.fill.free=importance needs diffusion.fill.masks (the directory of compute_importance.py's files)")
  return d


def fill_on(fill):
  return fill is not None and normalize_fill(fill)["mode"] == "on"


def fill_tag(fill):
  """The x0 moments cache's tag part of a fill ("" when off)."""
  f = normalize_fill(fill)
  if f["mode"] == "off":
    return ""
  parts = ["fill"] + (["nohit"] if f["nohit"] else [])
  if f["free"] == "dead":
    parts.append(f"dead{f['opacity_threshold']:g}")
  elif f["free"] == "importance":
    parts.append(f"imp{f['prune_frac']:g}dead{f['opacity_threshold']:g}")
  if f["method"] == "nearest":   # (loss, const: no tag, the statistics don't depend on them: const fills no hit slot)
    parts.append("nn")
  elif f["method"] == "mix":     # (mix_alpha only matters for mix)
    parts.append(f"mix{f['mix_alpha']:g}")
  if f["freed_opacity"] == "keep":   # (the freed slots are hit slots: their opacity is in the statistics)
    parts.append("keepop")
  return "".join(parts)


def off_value(encoding):
  """The freed slots' "off" opacity for an x0 encoding (dict with opacity_form / opacity_eps; None or without them: the logit form):
  the encoded value of opacity sigmoid(OFF_LOGIT) -- OFF_LOGIT itself for the logit form (diffusion.scale_encoding.opacity_form)."""
  e = encoding or {}
  return opacity_off_value(e.get("opacity_form", "logit"), e.get("opacity_eps", 0.02))


def quat_align(encoding):
  """fill_layers' align for an x0 encoding (dict with rot_form): False for rot_form bk (its quaternions averaged as stored)."""
  return (encoding or {}).get("rot_form") != "bk"


# ---------------------------------------------------------------------------------------------------------------- push-pull
def push_pull(v, w):
  """v (N, C, H, W) float, w (N, H, W) bool / {0, 1}: N independent maps (a layer each) -> v filled everywhere (exact where w = 1).
  Gortler et al. 1996: pull = 2x2 weighted averages, coarse weight min(1, sum w); push = bilinear upsample, fine = w v + (1 - w) up.
  (fs_compute.push_pull, batched: the same ops per map; a map without any source is all zero.)"""
  n_, c, h, wd = v.shape
  n = 1 << int(math.ceil(math.log2(max(h, wd))))
  V = v.new_zeros((n_, c, n, n))
  W = v.new_zeros((n_, 1, n, n))
  V[:, :, :h, :wd] = v
  W[:, 0, :h, :wd] = w.to(v.dtype)
  tiny = 1e-300 if v.dtype == torch.float64 else 1e-30
  pyr = [(V, W)]
  while V.shape[-1] > 1:
    ws = F.avg_pool2d(W, 2) * 4
    vs = F.avg_pool2d(V * W, 2) * 4
    V = torch.where(ws > 0, vs / ws.clamp_min(tiny), torch.zeros_like(vs))
    W = ws.clamp(max=1.0)
    pyr.append((V, W))
  filled = pyr[-1][0]
  for V, W in reversed(pyr[:-1]):
    up = F.interpolate(filled, size=V.shape[-2:], mode="bilinear", align_corners=False)
    filled = W * V + (1 - W) * up
  return filled[:, :, :h, :wd]


def _align_maps(y, s, align):
  """fill_layers' sign alignment of the maps y (n, C, H, W) (in place) with sources s (n, H, W): -> (y, the maps' mean axes ev (n, 4))."""
  q = y[:, QUAT]                                                  # (n, 4, H, W)
  ev = torch.linalg.eigh(torch.einsum("nihw,njhw->nij", q * s[:, None].to(q.dtype), q))[1][..., -1]   # (n, 4)
  if align:
    sign = torch.where(torch.einsum("ni,nihw->nhw", ev, q) < 0, -1.0, 1.0).to(q.dtype)
    y[:, QUAT] = q * sign[:, None]
  return y, ev


def fill_layers(x, src, dst, pyramid_dtype=None, align=True, mix_alpha=None, groups=None):
  """x (N, C, H, W) raw x0 maps (one layer each), src / dst (N, H, W) bool -> x with its dst slots filled from its src slots
  (a new tensor; the other slots unchanged). fs_compute.fill_layer per map: quaternions sign-aligned to the map's mean axis
  (principal eigenvector of sum q q^T over src) before the push-pull, renormalized (an average that cancels: the mean axis) and
  put back to w >= 0 after; a map with dst but no src: its dst 0. pyramid_dtype: the push-pull's dtype (None: x's); the sign
  alignment and the renormalization stay in x's. align False (rot_form bk): the quaternions averaged as stored, renormalized (the
  mean axis where the average cancels), no w >= 0. mix_alpha (method mix; None: push-pull): every dst slot = mix_alpha * its
  nearest src slot's value (nearest_index, of the values the push-pull averages: sign-aligned or as stored) + (1 - mix_alpha) *
  the push-pull's; the quaternion part of the push-pull renormalized first and the mix renormalized again (the mean axis where it
  cancels), w >= 0 after only with align. groups (train_gs.fill_batch: a batch's B volumes as B * L maps): the mean axes and the sign
  alignment per consecutive group of that many maps, by exactly the calls a fill_layers of that group alone makes (the covariance
  einsum and eigh depend on the batch on CUDA), the push-pull and everything after it on all maps at once (every map on its own):
  the result is the per-group calls', bit for bit (tests/test_fill_batch_batched.py)."""
  out = x.clone()
  has_src, has_dst = src.flatten(1).any(1), dst.flatten(1).any(1)
  for i in torch.nonzero(has_dst & ~has_src)[:, 0].tolist():
    out[i] = torch.where(dst[i][None], torch.zeros_like(out[i]), out[i])
  idx = torch.nonzero(has_dst & has_src)[:, 0]
  if not len(idx):
    return out
  s, d = src[idx], dst[idx]
  if groups is None:
    y, ev = _align_maps(x[idx].clone(), s, align)
  else:   # (idx is ascending: the groups' maps in turn)
    ys, evs = [], []
    for g0 in range(0, len(x), int(groups)):
      g = slice(g0, g0 + int(groups))
      ig = torch.nonzero(has_dst[g] & has_src[g])[:, 0]
      if len(ig):
        yg, eg = _align_maps(x[g][ig].clone(), src[g][ig], align)
        ys.append(yg)
        evs.append(eg)
    y, ev = torch.cat(ys), torch.cat(evs)
  f = push_pull(y if pyramid_dtype is None else y.to(pyramid_dtype), s).to(y.dtype)

  def unit(q):   # renormalized; the map's mean axis where the average cancels
    nq = q.norm(dim=1, keepdim=True)
    return torch.where(nq > 1e-6, q / nq.clamp_min(1e-12), ev[:, :, None, None].expand_as(q))

  qf = unit(f[:, QUAT])
  if mix_alpha is not None:
    a = float(mix_alpha)
    nn = copy_from(y, nearest_index(s), d)                         # (every dst slot of these maps has a source)
    f[:, QUAT] = qf
    f = a * nn + (1 - a) * f
    qf = unit(f[:, QUAT])
  f[:, QUAT] = torch.where(qf[:, :1] < 0, -qf, qf) if align else qf
  out[idx] = torch.where(d[:, None], f, x[idx])
  return out


def fill_x0(x0, hit, free=None, nohit=True, dtype=FILL_DTYPE, pyramid_dtype=None, method="pushpull", align=True, mix_alpha=0.5,
            freed_opacity="off", off=OFF_LOGIT, groups=None):
  """The fill of one grid's raw x0 (C, L, H, W) (tensor, any float dtype, any device): free (L, H, W) bool (None: no free slots)
  filled from the kept hit slots and set to OFF_LOGIT; then (nohit) the slots without a hit filled from all hit slots
  (fs_compute.run_one's T1 and whole-layer passes). -> (C, L, H, W) float32. pyramid_dtype: the push-pulls' (float32 by default:
  float64 is ~18x slower on consumer GPUs; the result is fs_compute's (float64) to ~1e-6, tests/test_smooth_fill.py).
  method: pushpull | nearest (copy the nearest source slot, nearest_index; every map on its own, so L may be a batch's B * L).
  align: fill_layers' (push-pull, mix). mix_alpha: method mix's (fill_layers; every map on its own, so L may be B * L here too).
  freed_opacity: off (the free slots' opacity OFF_LOGIT) | keep (their own value in x0, in `dtype`). off: the value "off" is in the
  x0's opacity channel (off_value(the encoding); OFF_LOGIT for the logit form). groups (method pushpull; train_gs.fill_batch, L = a
  batch's B * L maps): fill_layers' -- every group of that many layers filled as by its own fill_x0 call, bit for bit."""
  if groups is not None and method != "pushpull":
    raise ValueError(f"fill_x0: groups only for method pushpull, got {method!r}")
  if method not in FILL_METHODS:
    raise ValueError(f"fill_x0: method must be one of {FILL_METHODS}, got {method!r}")
  if freed_opacity not in FILL_FREED_OPACITIES:
    raise ValueError(f"fill_x0: freed_opacity must be one of {FILL_FREED_OPACITIES}, got {freed_opacity!r}")
  with torch.autocast(device_type=x0.device.type, enabled=False):   # (eval_diffusion reads its volumes under bf16 autocast: the
    return _fill_x0(x0, hit, free, nohit, dtype, pyramid_dtype, method, align, mix_alpha,   # fill in `dtype` regardless; eigh)
                    freed_opacity, off, groups)


def _fill_x0(x0, hit, free, nohit, dtype, pyramid_dtype, method, align, mix_alpha, freed_opacity="off", off=OFF_LOGIT, groups=None):
  hit = hit.to(x0.device, torch.bool)
  x = x0.to(dtype).transpose(0, 1)                                # (L, C, H, W)
  if method == "const":   # (the model sets the no-hit targets: they are 0 in normalized units)
    return x.transpose(0, 1).float().contiguous()
  if free is not None:
    free = free.to(x0.device, torch.bool)
    own = x[:, 0].clone() if freed_opacity == "keep" else None   # (L, H, W): the encoded opacity logits
    if method == "nearest":
      x = copy_from(x, nearest_index(hit & ~free), free)
    else:
      x = fill_layers(x, hit & ~free, free, pyramid_dtype, align, mix_alpha if method == "mix" else None, groups)
    x[:, 0] = torch.where(free, torch.full_like(x[:, 0], off) if own is None else own, x[:, 0])
  if nohit:
    if method == "nearest":
      x = copy_from(x, nearest_index(hit), ~hit)
    else:
      x = fill_layers(x, hit, ~hit, pyramid_dtype, align, mix_alpha if method == "mix" else None, groups)
  return x.transpose(0, 1).float().contiguous()


# ------------------------------------------------------------------------------------------------- nearest source (jump flooding)
JFA_NONE = 1 << 30            # "no candidate": its squared distance and index (above any real one: d2 <= 2 * 2^20, idx < 2^20)


def jfa_steps(h, w):
  """1+JFA+2 (Rong & Tan 2006): step 1, then n/2, n/4, ..., 1 (n the power of two >= max(h, w)), then 2, 1."""
  n = 1 << int(math.ceil(math.log2(max(h, w, 2))))
  return [1] + [n >> i for i in range(1, int(math.log2(n)) + 1)] + [2, 1]


def _shift(t, dy, dx, fill):
  """out[:, y, x] = t[:, y + dy, x + dx], `fill` outside."""
  n, h, w = t.shape
  out = torch.full_like(t, fill)
  y0, y1, x0, x1 = max(0, -dy), h - max(0, dy), max(0, -dx), w - max(0, dx)
  if y1 > y0 and x1 > x0:
    out[:, y0:y1, x0:x1] = t[:, y0 + dy:y1 + dy, x0 + dx:x1 + dx]
  return out


def _jfa_step(sy, sx, bd, bi, Y, X, k: int):
  """One jump-flooding step of size k: every pixel looks at the seeds of its 8 neighbours at distance k and keeps the best for its
  OWN location, lexicographically (squared distance, row-major seed index): exact integer arithmetic (int32), so the result is the
  same on every device. sy / sx (N, H, W) int32 seed coordinates (-1: none), bd / bi its squared distance / index (JFA_NONE: none)."""
  w = Y.shape[-1]
  for dy in (-k, 0, k):
    for dx in (-k, 0, k):
      if dy == 0 and dx == 0:
        continue
      cy, cx = _shift(sy, dy, dx, -1), _shift(sx, dy, dx, -1)
      ok = cy >= 0
      d2 = torch.where(ok, (Y - cy) * (Y - cy) + (X - cx) * (X - cx), JFA_NONE)
      ci = torch.where(ok, cy * w + cx, JFA_NONE)
      m = (d2 < bd) | ((d2 == bd) & (ci < bi))
      sy, sx, bd, bi = torch.where(m, cy, sy), torch.where(m, cx, sx), torch.where(m, d2, bd), torch.where(m, ci, bi)
  return sy, sx, bd, bi


_JFA_COMPILED = {}


def _jfa_step_fn(device):
  """The step function: torch.compile'd on CUDA (one fused kernel per step size; GSVIAWT_JFA_COMPILE=0: eager), eager on the CPU.
  Both are the same integer arithmetic: the same result. A compile that fails falls back to eager (logged once)."""
  if device.type != "cuda" or os.environ.get("GSVIAWT_JFA_COMPILE", "1") == "0":
    return _jfa_step
  if "fn" not in _JFA_COMPILED:
    import torch._dynamo as dynamo
    dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 256)   # one graph per (step size, map shape)
    if hasattr(dynamo.config, "recompile_limit"):
      dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, 256)
    _JFA_COMPILED["fn"] = torch.compile(_jfa_step, dynamic=False)
  return _JFA_COMPILED["fn"]


def nearest_index(src):
  """src (N, H, W) bool -> (N, H, W) int64: per pixel the row-major index (y * W + x) of its nearest source pixel of the same map
  (squared Euclidean distance; ties: the smallest index), by jump flooding (1+JFA+2; JFA is exact in all but rare configurations,
  tests/test_nn_bk_fill.py measures it against brute force); -1 in a map without any source. Sources map to themselves."""
  n, h, w = src.shape
  dev = src.device
  if h * w >= (1 << 20) or max(h, w) >= (1 << 10):
    raise ValueError(f"nearest_index: maps up to 1023 x 1023 (int32 keys), got {h} x {w}")
  Y = torch.arange(h, device=dev, dtype=torch.int32).view(1, h, 1).expand(n, h, w).contiguous()
  X = torch.arange(w, device=dev, dtype=torch.int32).view(1, 1, w).expand(n, h, w).contiguous()
  none = torch.full_like(Y, -1)
  sy, sx = torch.where(src, Y, none), torch.where(src, X, none)
  bd = torch.where(src, torch.zeros_like(Y), torch.full_like(Y, JFA_NONE))
  bi = torch.where(src, Y * w + X, torch.full_like(Y, JFA_NONE))
  step = _jfa_step_fn(dev)
  for k in jfa_steps(h, w):
    try:
      sy, sx, bd, bi = step(sy, sx, bd, bi, Y, X, k)
    except Exception as e:   # (torch.compile unavailable, e.g. no C compiler for Triton: the eager step, same result)
      if step is _jfa_step:
        raise
      import logging
      logging.getLogger(__name__).warning("gs_fill.nearest_index: torch.compile failed (%s: %s), eager from now on", type(e).__name__, e)
      os.environ["GSVIAWT_JFA_COMPILE"] = "0"
      return nearest_index(src)
  return torch.where(bd < JFA_NONE, bi, torch.full_like(bi, -1)).long()


def copy_from(x, seed, dst):
  """x (N, C, H, W), seed (N, H, W) row-major source index (-1: none), dst (N, H, W) bool -> x with x[dst] = x[seed] (no
  source: 0); a new tensor."""
  n, c, h, w = x.shape
  g = x.reshape(n, c, h * w).gather(2, seed.clamp_min(0).reshape(n, 1, h * w).expand(n, c, h * w)).view(n, c, h, w)
  g = torch.where((seed >= 0)[:, None], g, torch.zeros_like(g))
  return torch.where(dst[:, None], g, x)


# ---------------------------------------------------------------------------------------------------------------- free slots
def dense_mask(grid, rows_mask):
  """(N,) bool in the grid's row order -> (L, H, W) bool."""
  d = np.zeros(grid.valid.shape, bool)
  li, yi, xi = grid.idx
  d[li[rows_mask], yi[rows_mask], xi[rows_mask]] = True
  return d


def low_importance(importance, prune_frac):
  """(N,) importance -> (N,) bool: the round(N prune_frac) least important (ascending, ties by row; fs_compute.run_one)."""
  n = len(importance)
  order = np.lexsort((np.arange(n), importance))
  low = np.zeros(n, bool)
  low[order[:int(round(n * prune_frac))]] = True
  return low


def free_rows(grid, fill, ref=None):
  """(N,) bool: the grid's free Gaussians under fill (None for free none). ref: the grid's GridRef (free importance: its
  importance file's mask)."""
  f = normalize_fill(fill)
  if f["free"] == "none":
    return None
  free = np.asarray(grid.rows["gaussian_opacities"]).reshape(-1) < f["opacity_threshold"]
  if f["free"] == "importance":
    if not isinstance(ref, grid_io.GridRef):
      raise ValueError("diffusion.fill.free=importance: only for grids of packed files (the importance files are keyed by row)")
    free = free | read_low(f["masks"], ref, len(free), f["prune_frac"])
  return free


def free_dense(grid, fill, ref=None):
  """(L, H, W) bool: the grid's free slots under fill, or None (free none)."""
  free = free_rows(grid, fill, ref)
  return None if free is None else dense_mask(grid, free)


def fill_device(method):
  """Where apply_fill fills: method nearest / mix on the GPU when this is a main process with CUDA (eval_diffusion, previews; the eager CPU
  jump flooding takes ~10 s a grid) -- the same integer arithmetic and copies, so the same result as on the CPU (GSVIAWT_FILL_CPU=1:
  the CPU anyway); everything else (and DataLoader workers) on the CPU."""
  if method not in ("nearest", "mix") or os.environ.get("GSVIAWT_FILL_CPU") == "1" or torch.utils.data.get_worker_info() is not None:
    return torch.device("cpu")
  return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def apply_fill(x0, grid, hit, fill, ref=None, align=True, off=OFF_LOGIT):
  """encode_grid's raw x0 (C, L, H, W) float32 numpy of `grid` -> the filled x0 (float32 numpy; fill off: x0 itself). hit (L, H, W)
  bool. align: quat_align(the encoding); off: off_value(the encoding). Filled on fill_device(method)."""
  f = normalize_fill(fill)
  if f["mode"] == "off":
    return x0
  free = free_dense(grid, f, ref)
  dev = fill_device(f["method"])
  return fill_x0(torch.from_numpy(np.asarray(x0)).to(dev), torch.as_tensor(np.asarray(hit, bool)),
                 None if free is None else torch.from_numpy(free), f["nohit"], method=f["method"], align=align,
                 mix_alpha=f["mix_alpha"], freed_opacity=f["freed_opacity"], off=off).cpu().numpy()


# ---------------------------------------------------------------------------------------------------------- importance files
def importance_stamp(grids_path):
  st = os.stat(grids_path)
  return np.array([st.st_size, st.st_mtime_ns], np.int64)


@functools.lru_cache(maxsize=None)
def _importance_index(masks_dir, pid):
  """{abspath of a packed grids file: its importance file} of masks_dir (pid: one cache per process)."""
  out = {}
  for p in sorted(glob.glob(os.path.join(masks_dir, "*.h5"))):
    with h5py.File(p, "r") as f:
      if f.attrs.get("layout") != IMPORTANCE_LAYOUT:
        continue
      g = os.path.abspath(str(f.attrs["grids_path"]))
      if g in out:
        raise SystemExit(f"{masks_dir}: two importance files for {g}: {out[g]}, {p}")
      out[g] = p
  return out


@functools.lru_cache(maxsize=None)
def _importance_rows(path, pid):
  f = grid_io.packed_file(path)
  return f["rows"][()], f["offsets"][()], float(f.attrs["prune_frac"])


def importance_file(masks_dir, grids_path):
  grids_path = os.path.abspath(grids_path)
  p = _importance_index(os.path.abspath(masks_dir), os.getpid()).get(grids_path)
  if p is None:
    raise SystemExit(f"diffusion.fill.free=importance: no importance file for {grids_path} in {masks_dir} (compute_importance.py)")
  return p


def read_low(masks_dir, ref, n, prune_frac):
  """(n,) bool: grid ref's least-important-prune_frac mask from its importance file in masks_dir."""
  p = importance_file(masks_dir, ref.path)
  rows, offsets, frac = _importance_rows(p, os.getpid())
  if abs(frac - prune_frac) > 1e-9:
    raise SystemExit(f"{p}: masks for prune_frac {frac:g}, diffusion.fill.prune_frac is {prune_frac:g}")
  i = int(np.searchsorted(rows, ref.row))
  if i >= len(rows) or rows[i] != ref.row:
    raise SystemExit(f"{p}: no mask for grid row {ref.row}")
  f = grid_io.packed_file(p)
  if int(f["count"][i]) != n:
    raise SystemExit(f"{p}: grid row {ref.row} has {int(f['count'][i])} Gaussians in the mask, {n} in the grid")
  bits = f["low_bits"][int(offsets[i]):int(offsets[i + 1])]
  return np.unpackbits(bits, count=n).astype(bool)


# ---------------------------------------------------------------------------------------------------------------- importance
def blend_weight(g, viewmat, K, W, H):
  """(sum_p w_ip (N,) float64, rendered alpha sum) of Gaussians g {means, quats, scales, opac (activated)} in one view: a
  1-channel colour-1 render's gradient (gi_compute.blend_weight; gsplat packed, sh_degree None)."""
  import gsplat
  ones = torch.ones(len(g["means"]), 1, device=g["means"].device, requires_grad=True)
  rgb, alpha, _ = gsplat.rasterization(means=g["means"], quats=g["quats"], scales=g["scales"], opacities=g["opac"], colors=ones,
                                       viewmats=viewmat[None], Ks=K[None], width=W, height=H, sh_degree=None, packed=True,
                                       render_mode="RGB")
  (gr,) = torch.autograd.grad(rgb.sum(), ones)
  return gr[:, 0].double(), float(alpha.detach().double().sum())
