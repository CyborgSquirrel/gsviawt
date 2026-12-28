"""Diffusion mode of train_gs.py: a diffusion model over the fitted layered 3DGS grids (World Tracing's recipe).

The data are fit_3dgs.py `gaussian_layout=layered` fits, one finalized grid .h5 per source view (see
finalize_fit_dataset.py: `mesh<M>_view<V>.h5`, (H, W, 6, .) arrays, NaN where a slot has no Gaussian). Gaussian POSITIONS come
from the source view's point cloud (the depth peel, as everywhere in train_gs.py); the model generates, per slot, 14 channels
(CHANNELS), normalized per channel (x0):
    opacity (1)   logit, clamped to +-7 (diffusion.scale_encoding.opacity_form: or sqrt / softlogit of its sigmoid)
    scale (3)     log of the absolute size
    rotation (4)  unit quaternion in the source camera frame, sign canonicalized (w >= 0)
    sh_dc (3)     (rgb - 0.5) / SH_C0 (degree-0 colour, what the head's sh_dc means)
    offset (3)    the fitted mean minus the depth-peel position (camera frame)

WT's recipe, as the paper gives it (https://arxiv.org/abs/2606.13652): rectified flow x_t = (1 - t) x0 + t eps, the network outputs x0
(x0-parameterization), the loss is the squared L2 distance to x0 on the valid slots, invalid slots' input is replaced by the noise
(x_net = A x_t + (1 - A) eps, A = the point cloud's per-layer hit mask), timestep conditioning by AdaLN (t * 1000, sinusoidal, MLP, 6
modulation vectors per block), per-layer timesteps (diffusion_schedule.py), 20 Euler steps of v = (x_t - x0_hat) / max(t, 0.05).

Architecture otherwise as the baseline's: the frozen DINOv2 mix backbone (model/backbone=moge_mix) and a 3-block frame/ray/global
trunk; the token is lossless, the 1024 feature channels next to the raw 14 * 14 * 14 noisy values of the patch (padded to a multiple
of 64 for the heads).
"""

import contextlib
import glob
import json
import logging
import math
import os
import random
import warnings
import zipfile

import h5py
import hydra
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from einops import rearrange
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from diffusion_schedule import LayerAwareSchedule, normalize_colour_noise, sample_colour_geo
# the x0 layout, SH_C0 and quat_forms live in gaussians.py (re-exported here: gs_diffusion.CHANNELS, gs_diffusion.SCALE, ...)
from gaussians import SH_C0, X0_CHANNELS, X0_DIMS, X0_FIELDS, X0_SLICES, quat_forms  # noqa: F401
from gaussians import OPACITY_FORMS, opacity_decode, opacity_from_logit, opacity_off_value
import gs_dataset
from gs_dataset import OPENGL_TO_OPENCV, rotate_quats_wxyz
from gs_decoder import AttentionBlock, apply_rope, rope_cos_sin
import grid_io
import gs_fill
import gs_pointdrop
import gs_rotfix
import geo_desc as geo_desc_mod
from grid_io import Grid, grid_shape, load_grid, read_grid  # noqa: F401  (load_grid: the dense dict, for the callers that want it)
from util import register_eval_resolver

log = logging.getLogger(__name__)

# the run configs' ${eval:...} fields (module.py registered it when this module still imported it, for SH_C0)
register_eval_resolver()

FIELDS, DIMS, CHANNELS = X0_FIELDS, X0_DIMS, X0_CHANNELS   # 14 channels
OPACITY_LOGIT_CLAMP = 7.0
T_MIN_CLAMP = 0.05     # WT's: the x0 -> velocity conversion divides by max(t, T_MIN_CLAMP) (no longer our samplers' default: below
                       # t = 0.05 it only partly denoises, which hid how unstable our many-step sampling is; sample(t_min=T_MIN_CLAMP) restores it)


# ---------------------------------------------------------------------------
# grids <-> x0 channels
# ---------------------------------------------------------------------------

def permute_scale_axes(scale, quat, order):
  """(N, 3) scales, (N, 4) wxyz quaternions, (N, 3) axis orders -> the same Gaussians with their axes in that order: the scales
  permuted and the rotation's columns permuted to match (a column negated where the permutation is a reflection -- a Gaussian is
  symmetric under axis negation). Covariance R diag(s^2) R^T unchanged."""
  from scipy.spatial.transform import Rotation
  R = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()                        # (N, 3, 3)
  R = np.take_along_axis(R, order[:, None, :], axis=2)
  R[np.linalg.det(R) < 0, :, 2] *= -1
  q = Rotation.from_matrix(R).as_quat()[:, [3, 0, 1, 2]]
  return np.take_along_axis(scale, order, axis=1), q.astype(np.float32)


def sort_scale_axes(scale, quat):
  """The Gaussians with their axes ordered largest -> smallest (permute_scale_axes)."""
  return permute_scale_axes(scale, quat, np.argsort(-scale, axis=1))


ENCODING_DEFAULTS = dict(scale_order="keep", scale_floor_px=None, scale_floor_mode="max", rot_form="keep",
                         empty_opacity=None, empty_form="footprint",   # what a config without the key means
                         opacity_form="logit", opacity_eps=0.02)        # (opacity_eps: softlogit's only)
SCALE_ORDERS = ("keep", "sorted", "random")
ROT_FORMS = ("keep", "canonical", "random", "bk")   # bk: gs_rotfix (neighbour-consistent versions, precomputed picks)
SCALE_FLOOR_MODES = ("max", "add")
EMPTY_FORMS = ("footprint", "floor", "floor_size")
FLOOR_ADD_EPS = 0.1   # scale_floor_mode add: an axis at (or under) the floor is stored as this fraction of the floor above it


def normalize_encoding(encoding):
  """diffusion.scale_encoding (or a checkpoint's x0_encoding) -> the complete, validated encoding dict. The defaults fill missing keys;
  the legacy boolean scale_sort (configs and checkpoints before scale_order) maps to scale_order sorted / keep."""
  e = dict(encoding or {})
  if "scale_sort" in e:
    legacy = "sorted" if e.pop("scale_sort") else "keep"
    if e.setdefault("scale_order", legacy) != legacy:
      raise ValueError(f"scale_encoding: scale_sort and scale_order disagree ({legacy} vs {e['scale_order']})")
  e = {**ENCODING_DEFAULTS, **e}
  unknown = sorted(set(e) - set(ENCODING_DEFAULTS))
  if unknown:
    raise ValueError(f"scale_encoding: unknown keys {unknown}")
  if e["scale_order"] not in SCALE_ORDERS:
    raise ValueError(f"scale_order must be one of {SCALE_ORDERS}, got {e['scale_order']!r}")
  if e["rot_form"] not in ROT_FORMS:
    raise ValueError(f"rot_form must be one of {ROT_FORMS}, got {e['rot_form']!r}")
  if e["rot_form"] == "bk" and e["scale_order"] == "random":
    raise ValueError("rot_form bk: not with scale_order random (a fresh axis order re-randomizes the quaternion versions)")
  if e["rot_form"] == "bk" and e["empty_opacity"] is not None:
    raise ValueError("rot_form bk: not with empty_opacity (the empty Gaussians' identity rotation is not a picked version)")
  if e["scale_floor_mode"] not in SCALE_FLOOR_MODES:
    raise ValueError(f"scale_floor_mode must be one of {SCALE_FLOOR_MODES}, got {e['scale_floor_mode']!r}")
  if e["empty_opacity"] is not None and not 0 < float(e["empty_opacity"]) < 1:
    raise ValueError(f"empty_opacity must be in (0, 1) or null, got {e['empty_opacity']!r}")
  if e["empty_form"] not in EMPTY_FORMS:
    raise ValueError(f"empty_form must be one of {EMPTY_FORMS}, got {e['empty_form']!r}")
  if e["empty_opacity"] is not None and e["empty_form"] in ("floor", "floor_size") and e["scale_floor_px"] is None:
    raise ValueError(f"empty_form {e['empty_form']} needs scale_floor_px")
  if e["opacity_form"] not in OPACITY_FORMS:
    raise ValueError(f"opacity_form must be one of {OPACITY_FORMS}, got {e['opacity_form']!r}")
  e["opacity_eps"] = float(e["opacity_eps"])
  if not 0 < e["opacity_eps"] < 0.5:
    raise ValueError(f"opacity_eps must be in (0, 0.5), got {e['opacity_eps']!r}")
  if e["opacity_form"] != "logit" and e["empty_opacity"] is not None:
    raise ValueError(f"opacity_form {e['opacity_form']}: not with empty_opacity (the empty Gaussians' rows are written as logits)")
  return e


def set_rot_form(q, rot_form, rng=None):
  """(N, 4) wxyz -> the same Gaussians' quaternions in the requested form, w >= 0. canonical: the form with the largest |w| (the
  one closest to no rotation in this frame); random: a uniformly random form per Gaussian; keep: q unchanged."""
  if rot_form == "keep":
    return q
  if rot_form == "bk":
    raise ValueError("set_rot_form: rot_form bk needs the grid's picks (encode_grid's rot_pick, gs_rotfix)")
  forms = quat_forms(q)
  pick = (np.abs(forms[:, :, 0]).argmax(1) if rot_form == "canonical"
          else (rng if rng is not None else np.random.default_rng()).integers(4, size=len(q)))
  out = forms[np.arange(len(q)), pick]
  return np.where(out[:, :1] < 0, -out, out).astype(q.dtype)


def encode_grid(grid, source, scale_order=None, scale_floor_px=None, rot_form="keep", rng=None, scale_sort=None,
                scale_floor_mode="max", empty_opacity=None, empty_form="footprint", rows=False, rot_pick=None,
                opacity_form="logit", opacity_eps=0.02):
  """The grid's Gaussians as raw (un-normalized) x0 channels, (CHANNELS, L, H, W) float32, zero at the slots without a Gaussian.
  rows: only the valid slots' values instead, (N, CHANNELS) float32 in np.nonzero(valid) order (the dense x0's values there, bit for
  bit: the dense one is these scattered into zeros).
  `grid`: a grid_io.Grid (read_grid: a sparse file's rows, used as they are) or load_grid's dense dict (gathered into one first: the
  same rows, so the same x0 bit for bit).
  `source`: the dataset item's "source" dict (xyz_cam (L, H, W, 3) with NaN where there is no hit, hit (L, H, W), pose_gl (4, 4),
  K_depth (3, 3)).
  scale_floor_px: every scale axis is raised to at least this fraction of the pixel footprint at the Gaussian's depth in the source
  camera (z / fx): an axis thinner than ~1/10 px is invisible, but its log value (where the fit happened to leave it) is a wide,
  unpredictable target. scale_floor_mode: how the floor is applied -- max (every axis raised to it, the channel the log of the
  axis) | add (the channel the log of the axis's excess over the floor, at least FLOOR_ADD_EPS floors: the decode adds the floor
  back, scale = floor + exp(channel), so no prediction is ever under it; an axis at the floor renders FLOOR_ADD_EPS floors larger).
  scale_order: the order of every Gaussian's axes (the rotation permuted to match) -- keep (as fitted),
  sorted (largest -> smallest, sort_scale_axes: a scale channel means the same axis in every slot), random (a fresh random order per
  call). scale_sort: the legacy boolean (True = sorted). Both render the same as the grid (bla/_test_scale_reencode.py: floor 0.1 px >= 56 dB PSNR
  against the original render over 5000 renders). rot_form (set_rot_form, after the sort): which of a Gaussian's 4 equivalent
  quaternions is stored -- keep (as fitted, in the camera frame: after the sort an effectively random one), canonical (largest
  |w|), random (a fresh random one per call; rng: its generator, default a fresh one), bk (gs_rotfix: canonical, then the one of
  the 8 versions (forms and their negatives) rot_pick (N,) 0..7 says, the grid's precomputed neighbour-consistent choice; the sign
  as picked, not w >= 0).
  empty_opacity: the fitted Gaussians with opacity below it are written as the canonical empty Gaussian (empty_gaussian_rows: opacity
  empty_opacity / 2, on its point (offset 0), isotropic at one pixel footprint, identity rotation, colour 0.5 grey) instead of their
  fitted, invisible-but-arbitrary parameters; the slot stays valid (the hit mask is the point cloud's). null: off.
  empty_form: the empty Gaussian's opacity and size -- footprint (as above) | floor (opacity at the logit clamp, -OPACITY_LOGIT_CLAMP;
  every axis exactly at the scale floor, scale_floor_px of a pixel at its depth) | floor_size (the floor's size, the footprint form's
  opacity empty_opacity / 2).
  opacity_form (gaussians.opacity_from_logit): the opacity channel is logit (the logit clipped at 1e-6 and clamped to
  +-OPACITY_LOGIT_CLAMP, as always) | sqrt (sqrt of that logit's sigmoid) | softlogit (logit(opacity_eps + (1 - 2 opacity_eps) a) of
  it): every form stores the same (clamped) opacities; decode_x0 inverts it (gaussians.opacity_decode). Not with empty_opacity."""
  # scale_order None: keep, or the legacy flag's choice; both given must agree
  e = normalize_encoding({**({"scale_order": scale_order} if scale_order is not None else {}), "scale_floor_px": scale_floor_px,
                          "scale_floor_mode": scale_floor_mode, "rot_form": rot_form, **({"scale_sort": scale_sort} if scale_sort is not None else {}),
                          "opacity_form": opacity_form, "opacity_eps": opacity_eps})
  if e["opacity_form"] != "logit" and empty_opacity is not None:
    raise ValueError(f"opacity_form {e['opacity_form']}: not with empty_opacity (the empty Gaussians' rows are written as logits)")
  scale_order, rot_form = e["scale_order"], e["rot_form"]
  if "random" in (scale_order, rot_form) and rng is None:
    rng = np.random.default_rng()
  if not isinstance(grid, Grid):
    grid = Grid.from_dense(grid)
  valid = grid.valid                                                 # (L, H, W)
  hit = source["hit"].numpy()
  mismatch = int((valid != hit).sum())
  if mismatch:   # one slot is enough: a Gaussian without a point (NaN offset) would poison the loss
    raise ValueError(
      f"the grid's layer_valid disagrees with the point cloud's hit mask on {mismatch} of {valid.size} slots: "
      "is this grid from this render / this view?")
  c2w = source["pose_gl"].numpy() @ OPENGL_TO_OPENCV
  w2c = np.linalg.inv(c2w)
  # the math on the valid slots only (~6% of them), as (N, .) rows in [valid]'s order, scattered into the zeros once; every op is
  # elementwise per slot (or per row), so the values are the dense version's bit for bit, and the rng draws the same (N, .) shapes
  li, yi, xi = grid.idx                                              # np.nonzero(valid)
  take = lambda k: grid.rows[k]                                      # (N, .)
  means = take("gaussian_means")                                     # world frame
  # world -> source camera; a single row doubled: numpy's matmul takes BLAS gemv for one row, gemm (the dense version's, (W, 3)
  # per (layer, row)) for more, and the two can differ in the last bit
  means_cam = ((np.repeat(means, 2, 0) if len(means) == 1 else means) @ w2c[:3, :3].T)[:len(means)] + w2c[:3, 3]
  offset = means_cam - source["xyz_cam"].numpy()[li, yi, xi]

  quat = np.zeros((len(li), 4), np.float32)
  scales = take("gaussian_scales").astype(np.float32)
  floor = None
  if scale_floor_px is not None:
    footprint = means_cam[:, 2] / float(source["K_depth"][0, 0])                   # (N,): one pixel's size at that depth
    floor = float(scale_floor_px) * np.nan_to_num(footprint)[:, None]
    if scale_floor_mode == "max":
      scales = np.maximum(scales, floor)
  if len(li):
    q = rotate_quats_wxyz(take("gaussian_quats"), c2w[:3, :3].T)    # world -> source camera
    if scale_order == "sorted":
      scales, q = sort_scale_axes(scales, q)
    elif scale_order == "random":
      scales, q = permute_scale_axes(scales, q, np.argsort(rng.random((len(q), 3)), axis=1))
    q = np.where(q[:, :1] < 0, -q, q)                                # q and -q are one rotation: w >= 0
    if rot_form == "bk":   # the picked version of the canonical form (its sign included)
      if rot_pick is None:
        raise ValueError("encode_grid: rot_form bk needs rot_pick (gs_rotfix.read_picks)")
      quat[:] = gs_rotfix.apply_picks(set_rot_form(q, "canonical"), rot_pick)
    else:
      quat[:] = set_rot_form(q, rot_form, rng)
  elif rot_form == "bk" and rot_pick is not None and len(rot_pick):
    raise ValueError(f"encode_grid: {len(rot_pick)} picks for a grid without Gaussians")

  opacity = np.clip(take("gaussian_opacities"), 1e-6, 1 - 1e-6)
  opacity = np.clip(np.log(opacity / (1 - opacity)), -OPACITY_LOGIT_CLAMP, OPACITY_LOGIT_CLAMP)
  opacity = opacity_from_logit(opacity, e["opacity_form"], e["opacity_eps"])   # (logit: the same array)
  if floor is not None and scale_floor_mode == "add":   # (after the sort: the excess has the axes' order, the floor is per Gaussian)
    scales = np.maximum(scales - floor, FLOOR_ADD_EPS * floor)
  scale = np.log(np.maximum(scales, 1e-8))
  color = (take("gaussian_colors") - 0.5) / SH_C0

  values = np.concatenate([opacity[:, None], scale, quat, color, offset], axis=-1).astype(np.float32)   # (N, CHANNELS)
  if empty_opacity is not None and len(li):
    empty = take("gaussian_opacities").reshape(-1) < float(empty_opacity)
    if empty.any():
      z = source["xyz_cam"].numpy()[li[empty], yi[empty], xi[empty], 2]
      footprint = z / float(source["K_depth"][0, 0])
      if empty_form in ("floor", "floor_size"):   # exactly the floor at the point's depth (the size the floor itself is: scale_floor_px of it)
        footprint = float(scale_floor_px) * footprint
      if floor is not None:   # as the fitted axes: max -> raised to the floor; add -> the channel is the excess over it
        f = floor[empty, 0]
        footprint = np.maximum(footprint, f) if scale_floor_mode == "max" else np.maximum(footprint - f, FLOOR_ADD_EPS * f)
      values[empty] = empty_gaussian_rows(footprint, float(empty_opacity), empty_form)
  if rows:
    return values                                                    # (N, CHANNELS)
  x0 = np.zeros((CHANNELS,) + valid.shape, np.float32)
  x0[:, li, yi, xi] = values.T
  return x0                                                          # (CHANNELS, L, H, W)


def empty_gaussian_rows(footprint, empty_opacity, empty_form="footprint"):
  """(N, CHANNELS) raw x0 rows of the canonical empty Gaussian (encode_grid's empty_opacity) at N slots with these footprints (the
  scale per axis, world units): opacity empty_opacity / 2 (logit), log-scale log(footprint) on all 3 axes, quaternion (1, 0, 0, 0),
  SH0 0 (colour 0.5), offset 0. empty_form floor: the opacity logit at -OPACITY_LOGIT_CLAMP instead (floor_size: as footprint)."""
  o = 0.5 * empty_opacity
  rows = np.zeros((len(footprint), CHANNELS), np.float32)
  rows[:, 0] = -OPACITY_LOGIT_CLAMP if empty_form == "floor" else np.log(o / (1 - o))
  rows[:, X0_SLICES["scale"]] = np.log(np.maximum(footprint, 1e-8))[:, None]
  rows[:, X0_SLICES["rotation"].start] = 1.0
  return rows


SCALE, ROTATION, OFFSET = X0_SLICES["scale"], X0_SLICES["rotation"], X0_SLICES["offset"]
_SCALE_IDX = torch.arange(SCALE.start, SCALE.stop)


def augment_x0(x0, source, rng, slot_shuffle=False, slot_shuffle_block=2, slot_shuffle_max_px=3.0):
  """Render-invariant augmentation of an item's raw x0 (CHANNELS, L, H, W) (encode_grid's), returned as a new array: the same
  Gaussians, written down differently. Training items only (diffusion.augment); the statistics and the validations see encode_grid.
  (A random scale-axis order is an encoding option instead: diffusion.scale_encoding.scale_order=random.)
  slot_shuffle: every layer is tiled into n x n blocks (n = slot_shuffle_block; the tiling shifted by a random 0..n-1 slots in
  each direction per item, the partial blocks at the borders left alone); every block has its Gaussians randomly permuted among its
  slots (all or nothing: the fitted arrangement is just one of the permutations): every channel moves along, the offsets are
  re-anchored to the new slot (mean = anchor + offset kept). Only the block's valid slots whose anchors are within slot_shuffle_max_px
  pixel footprints of the block's mean anchor take part (not across depth edges); the others stay.
  (With the x0 loss on, the x0 target is shuffled too: at high t its best prediction blends a block's Gaussians.)"""
  x0 = x0.copy()
  if slot_shuffle:
    shuffle_slots(x0, source, rng, int(slot_shuffle_block), slot_shuffle_max_px)
  return x0


def shuffle_slots(x0, source, rng, n, max_px):
  """augment_x0's block shuffle, in place on x0 (CHANNELS, L, H, W)."""
  c, l, h, w = x0.shape
  sy, sx = (int(v) for v in rng.integers(n, size=2))                 # the tiling's shift, 0..n-1 slots
  hb, wb = (h - sy) // n, (w - sx) // n
  if hb == 0 or wb == 0:
    return
  rows, cols = slice(sy, sy + hb * n), slice(sx, sx + wb * n)

  anchor = source["xyz_cam"].numpy()[:, rows, cols]                  # (L, H', W', 3)
  hit = source["hit"].numpy()[:, rows, cols]                         # (L, H', W')
  A = anchor.reshape(l, hb, n, wb, n, 3).transpose(0, 1, 3, 2, 4, 5).reshape(l, hb, wb, n * n, 3)
  V = hit.reshape(l, hb, n, wb, n).transpose(0, 1, 3, 2, 4).reshape(l, hb, wb, n * n)
  X = x0[:, :, rows, cols].reshape(c, l, hb, n, wb, n).transpose(0, 1, 2, 4, 3, 5).reshape(c, l, hb, wb, n * n)

  with warnings.catch_warnings():                                    # blocks without a valid slot: "mean of empty slice"
    warnings.simplefilter("ignore", RuntimeWarning)
    centre = np.nanmean(np.where(V[..., None], A, np.nan), axis=3, keepdims=True)                   # (L, hb, wb, 1, 3)
  dist = np.linalg.norm(A - centre, axis=-1)                                                          # NaN at invalid slots
  footprint = np.nan_to_num(A[..., 2]) / float(source["K_depth"][0, 0])
  take = V & (np.nan_to_num(dist, nan=np.inf) <= max_px * footprint)                         # (L, hb, wb, n*n)

  # a uniform random permutation of each block's taking slots among themselves; the others map to themselves
  pos = np.broadcast_to(np.arange(n * n), take.shape)
  dest = np.sort(np.where(take, pos, n * n), axis=-1)                # the taking slots, in order (then n*n padding)
  src = np.take_along_axis(pos, np.argsort(np.where(take, rng.random(take.shape), 2.0), axis=-1), axis=-1)
  k = take.sum(-1, keepdims=True)
  first = np.arange(n * n) < k                                       # (L, hb, wb, n*n): the first k entries are real
  perm = np.concatenate([np.broadcast_to(np.arange(n * n), take.shape), np.zeros(take.shape[:-1] + (1,), int)], -1)
  np.put_along_axis(perm, np.where(first, dest, n * n), src, axis=-1)   # slot -> the slot its Gaussian comes from (padding -> the
  perm = perm[..., :n * n]                                           #   extra column, dropped)

  Xn = np.take_along_axis(X, np.broadcast_to(perm, X.shape), axis=-1)
  An = np.take_along_axis(A, perm[..., None].repeat(3, -1), axis=-2)                                 # the Gaussians' old anchors
  off = Xn[OFFSET] + np.moveaxis(An, -1, 0) - np.moveaxis(A, -1, 0)  # mean = old anchor + offset, re-anchored to the new slot
  Xn[OFFSET] = np.where(take, off, X[OFFSET])
  x0[:, :, rows, cols] = Xn.reshape(c, l, hb, wb, n, n).transpose(0, 1, 2, 4, 3, 5).reshape(c, l, hb * n, wb * n)


def quat_to_matrix(q):
  """(N, 4) unit wxyz quaternions -> (N, 3, 3) rotation matrices (torch; scipy's convention)."""
  w, x, y, z = q.unbind(-1)
  return torch.stack([
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def matrix_to_quat(R):
  """(N, 3, 3) rotation matrices -> (N, 4) unit wxyz quaternions with w >= 0 (torch; the largest-component branch per row)."""
  m = R
  t = torch.stack([1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2], 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2],
                   1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]], 1).clamp_min(1e-12)
  r = t.sqrt()                                                       # 2|w|, 2|x|, 2|y|, 2|z|
  a, b, c = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]
  d, e, f = m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1]
  cand = torch.stack([
    torch.stack([r[:, 0] / 2, a / (2 * r[:, 0]), b / (2 * r[:, 0]), c / (2 * r[:, 0])], 1),
    torch.stack([a / (2 * r[:, 1]), r[:, 1] / 2, d / (2 * r[:, 1]), e / (2 * r[:, 1])], 1),
    torch.stack([b / (2 * r[:, 2]), d / (2 * r[:, 2]), r[:, 2] / 2, f / (2 * r[:, 2])], 1),
    torch.stack([c / (2 * r[:, 3]), e / (2 * r[:, 3]), f / (2 * r[:, 3]), r[:, 3] / 2], 1)], 1)   # (N, 4 branches, 4)
  q = cand[torch.arange(len(m), device=m.device), t.argmax(1)]
  q = F.normalize(q, dim=1)
  return torch.where(q[:, :1] < 0, -q, q)


def format_projection(mean, std, hit, anchor_z, fx, scale_sort=False, scale_floor_px=None, scale_order=None, rot_form="keep",
                      scale_floor_mode="max", quat="unit", empty_opacity=None, empty_form="footprint"):
  """A function on normalized x0 predictions (B, L, CHANNELS, H, W) that puts the valid slots' Gaussians into the training grids'
  format (encode_grid with this encoding): the scale axes ordered largest -> smallest (the rotation permuted to match, as
  sort_scale_axes), every axis at least scale_floor_px pixel footprints, the rotation a unit quaternion with w >= 0. For the sampler's
  intermediate predictions (GSDiffusionModel.sample's `project`): render-invariant apart from the floor. hit (B or 1, L, H, W);
  anchor_z (L, H, W) the anchors' depth (the floor is at the Gaussian's mean depth: anchor + offset z); fx the depth camera's
  focal length. Takes the run's encoding as keywords: scale_order (keep | sorted | random; only sorted is projected) or the legacy
  scale_sort, rot_form (canonical: the quaternion form with the largest |w|; keep / random: left as predicted). quat: unit (the
  rotation becomes a unit quaternion with w >= 0) | keep (the predicted quaternion is left exactly as it is,
  except where the sort reorders the axes: there the permuted rotation at the predicted length, its sign as matrix_to_quat gives it)."""
  if scale_floor_px is not None and scale_floor_mode != "max":
    raise NotImplementedError("format_projection: only scale_floor_mode max (with add the decode applies the floor itself)")
  if quat not in ("unit", "keep"):
    raise ValueError(f"format_projection: quat must be unit or keep, got {quat!r}")
  if quat == "keep" and rot_form == "canonical":
    raise NotImplementedError("format_projection: quat=keep with rot_form canonical")
  if rot_form == "bk":   # (its w >= 0 / sort would re-canonicalize the predicted versions)
    raise NotImplementedError("format_projection: rot_form bk")
  if scale_order is not None:
    scale_sort = scale_order == "sorted"
  sc, ro = SCALE, ROTATION   # the scale and rotation channels

  def project(x0):
    x = x0.clone()
    v = hit.expand(x.shape[0], *hit.shape[1:]).bool()                # (B, L, H, W)
    raw = x * std[None, None, :, None, None] + mean[None, None, :, None, None]
    s = raw[:, :, sc].permute(0, 1, 3, 4, 2)[v].float()               # (N, 3) log-scales
    q_raw = raw[:, :, ro].permute(0, 1, 3, 4, 2)[v].float()
    q = F.normalize(q_raw, dim=1)
    moved = torch.zeros(len(q), dtype=torch.bool, device=q.device)
    if scale_sort:
      order = torch.argsort(-s, dim=1, stable=True)   # stable: tied axes (the floor ties many) keep their order -- as encode_grid's
                                                      # sort, so an encoded grid is a fixed point (CUDA's unstable sort reverses ties)
      R = torch.gather(quat_to_matrix(q), 2, order[:, None, :].expand(-1, 3, -1))
      R[torch.linalg.det(R) < 0, :, 2] *= -1
      q, s = matrix_to_quat(R), torch.gather(s, 1, order)
      moved = (order != torch.arange(3, device=order.device)).any(1)
    else:
      q = torch.where(q[:, :1] < 0, -q, q)
    if rot_form == "canonical":   # q times 1, i, j, k: the same Gaussian; keep the one with the largest |w|
      forms = quat_forms(q)
      q = forms[torch.arange(len(q), device=q.device), forms[:, :, 0].abs().argmax(1)]
      q = torch.where(q[:, :1] < 0, -q, q)
    if quat == "keep":   # as predicted, but where the axes were reordered: the permuted rotation at the predicted length
      q = torch.where(moved[:, None], q * q_raw.norm(dim=1, keepdim=True), q_raw)
    if scale_floor_px is not None:
      z = anchor_z.expand(*v.shape)[v].float() + raw[:, :, OFFSET.start + 2].permute(0, 1, 2, 3)[v].float()   # the mean's depth, as encode_grid
      floor = torch.log(float(scale_floor_px) * z.clamp_min(1e-3) / float(fx))   # (a wild predicted offset must not make it NaN)
      s = torch.maximum(s, floor[:, None])
    out = raw.permute(0, 1, 3, 4, 2).clone()                          # (B, L, H, W, C)
    out[..., sc][v] = s.to(out.dtype)
    out[..., ro][v] = q.to(out.dtype)
    sub = out.permute(0, 1, 4, 2, 3)
    return (sub - mean[None, None, :, None, None]) / std[None, None, :, None, None]

  return project


DECODE_CLAMPS = ("channel", "scale")


def decode_x0(x0, mean, std, lo=None, hi=None, clamp="channel", floor=None, opacity_form="logit", opacity_eps=0.02):
  """Normalized x0 (B, L, CHANNELS, H, W) -> the Gaussian dict flatten_gaussians reads (gs_decoder.activate_gaussians' layout).
  lo / hi (CHANNELS,): the range of every channel in the training grids (an unbounded exp(scale) of a half-trained sampler would
  otherwise become a scene-sized Gaussian). clamp (diffusion.decode_clamp): channel = every channel clamped into its own range;
  scale = only the 3 scale channels, all into ONE range (the smallest lo and the largest hi over the 3 axes: with sorted axes a
  per-axis range would cut an axis written into the "wrong" channel), every other channel unclamped (as gs_decoder's head).
  A clamped value has no gradient. floor (scale_floor_mode add; GSDiffusionModel.floor_context): {"px": scale_floor_px, "anchor_z"
  (B, L, H, W), "fx" (B,)}: scale = floor + exp(channel), the floor scale_floor_px pixel footprints at the Gaussian's mean depth
  (anchor + offset z, as encode_grid's), raw_scale its log. opacity_form / opacity_eps (diffusion.scale_encoding's): the opacity
  channel's form, decoded after the clamp (gaussians.opacity_decode; logit: sigmoid, as always)."""
  raw = x0 * std[None, None, :, None, None] + mean[None, None, :, None, None]
  if lo is not None:
    if clamp == "scale":
      idx = _SCALE_IDX.to(lo.device)
      lo = torch.full_like(lo, -float("inf")).index_fill(0, idx, float(lo[SCALE].min()))
      hi = torch.full_like(hi, float("inf")).index_fill(0, idx, float(hi[SCALE].max()))
    elif clamp != "channel":
      raise ValueError(f"decode clamp must be one of {DECODE_CLAMPS}, got {clamp!r}")
    raw = torch.maximum(torch.minimum(raw, hi[None, None, :, None, None]), lo[None, None, :, None, None])
  opacity, scale, rotation, sh_dc, offset = raw.split(DIMS, dim=2)
  size = torch.exp(scale)
  if floor is not None:
    z = floor["anchor_z"][:, :, None].to(raw) + offset[:, :, 2:3]                   # (B, L, 1, H, W): the mean's depth
    size = size + float(floor["px"]) * z.clamp_min(1e-3) / floor["fx"].to(raw)[:, None, None, None, None]
    scale = torch.log(size)
  return {
    "opacity": opacity_decode(opacity, opacity_form, opacity_eps),
    "raw_scale": scale,
    "scale": size,
    "rotation": F.normalize(rotation + 1e-6, dim=2),
    "sh_dc": sh_dc,
    "offset": offset,
  }


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def build_grid_index(grids_dir, source_h5=None):
  """{row of the render h5 of the grid's source view: the grid}, and the render h5 the grids were fit from (the grids' own attribute,
  a path on the machine that fit them; source_h5 overrides it, for another machine). grids_dir: a directory of grid files (the
  values: their paths) or a packed file (grid_io, pack_grids.py; the values: grid_io.GridRef, the index read from the file
  alone) -- whichever the path points at."""
  if os.path.isfile(grids_dir):
    index, source, _ = grid_io.read_packed_index(grids_dir)
    if not index:
      raise SystemExit(f"no grids in the packed file {grids_dir!r}")
    return index, source_h5 or source
  index, sources = {}, set()
  for path in sorted(glob.glob(os.path.join(grids_dir, "*.h5"))):
    with h5py.File(path, "r") as f:
      if f.attrs.get("layout") == grid_io.PACKED_LAYOUT:
        raise SystemExit(f"{path}: a packed grids file inside the grids dir {grids_dir!r}: give it as the grids path itself, "
                         "or move it out")
      index[int(f.attrs["primary_view_row"])] = path
      sources.add(str(f.attrs["source_h5"]))
  if not index:
    raise SystemExit(f"no finalized grids (*.h5 with primary_view_row) in {grids_dir!r}")
  if len(sources) != 1:
    raise SystemExit(f"the grids in {grids_dir!r} come from several render files: {sorted(sources)}")
  return index, source_h5 or sources.pop()


def build_shard_index(shards, out_dir):
  """data.shards ([{source_h5, grids_dir}, ...]) -> (grid index {corpus row: grid path}, the corpus render file
  (gs_dataset.render_corpus, in out_dir), its per-shard rows (render_corpus' list, + each shard's grids_dir)). Each shard's grids
  are indexed as build_grid_index does (source_h5 null: the grids' own attribute), at its rows' offset in the corpus."""
  per, sources = [], []
  for k, s in enumerate(shards):
    if s.get("grids_dir") is None:
      raise SystemExit(f"data.shards[{k}]: grids_dir is required")
    index, src = build_grid_index(str(s.grids_dir), None if s.get("source_h5") is None else str(s.source_h5))
    per.append(index)
    sources.append(src)
  corpus, info = gs_dataset.render_corpus(sources, out_dir)
  grid_index = {}
  for index, s, spec in zip(per, info, shards):
    s["grids_dir"] = str(spec.grids_dir)
    bad = sorted(r for r in index if not 0 <= r < s["rows"])
    if bad:
      raise SystemExit(f"{spec.grids_dir}: grids of rows {bad[:5]} outside {s['source_h5']} ({s['rows']} rows)")
    grid_index.update({s["row_offset"] + r: p for r, p in index.items()})
  return grid_index, corpus, info


def extra_dataset(name, spec, like, encoding, patch_size, out_dir, dead_opacity=None, fill=None):
  """An extra eval set (extra_sets.<name>) from another render file: max_meshes of its meshes (a random subset by (spec.seed, name);
  null: all), as sources their views with view number < max_source_view_num (null: all), targets drawn from all of the mesh's
  other views (the run's data.num_views per volume; kid: kid_selection). The grids of spec.grids_dir give the 'fit' and the
  oracles; grids_dir null: none (the set has to skip 'fit'). The x0 normalization stays the run's (its training grids). `like`:
  one of the run's datasets, for the item settings (layers, sizes, num_views). The listing goes to
  <out_dir>/listing_<name>.h5. (eval_diffusion's extra_sets; train_gs.py's data.extra_val_sets.)"""
  inner_like = getattr(like, "inner", like)
  source_h5 = str(spec.source_h5)
  cat = gs_dataset.render_catalog(source_h5)
  meshes = sorted(cat.df["mesh_id"].unique().to_list())
  if spec.get("max_meshes") is not None and int(spec.max_meshes) < len(meshes):
    rng = np.random.default_rng([int(spec.get("seed", 0)), *map(ord, name)])
    meshes = sorted(rng.choice(meshes, int(spec.max_meshes), replace=False).tolist())
  cat = cat.filter(pl.col("mesh_id").is_in(meshes))
  src = cat if spec.get("max_source_view_num") is None else cat.filter(pl.col("view_num") < int(spec.max_source_view_num))
  rows = sorted(src.df["view_idx"].to_list())
  grid_index = None
  if spec.get("grids_dir") is not None:
    grid_index, _ = build_grid_index(str(spec.grids_dir), source_h5)
    check_grids(grid_index, int(inner_like.image_size), int(patch_size), int(inner_like.num_layers))
    missing = sorted(set(rows) - set(grid_index))
    if missing:
      raise SystemExit(f"extra set {name}: source views (rows) {missing[:5]}... have no grid in {spec.grids_dir!r} (max_source_view_num)")
  listing = make_listing({r: None for r in rows}, source_h5, os.path.join(out_dir, f"listing_{name}.h5"))
  ds = gs_dataset.WTFeatureDataset(
    listing, cat, num_layers=inner_like.num_layers, num_views=inner_like.num_views,
    allow_source_as_target=inner_like.allow_source_as_target, depth_size=inner_like.depth_size, image_size=inner_like.image_size,
    read_features=inner_like.read_features)
  if grid_index is None:
    return ds
  ds = GridTargetDataset(ds, grid_index, encoding, seeded=True, dead_opacity=dead_opacity, fill=fill)
  ds.seed_targets = False
  return ds


def check_grids(grid_index, image_size, patch_size, num_layers):
  """The grids' (H, W, L) must be the model's grid: image_size square (a multiple of the patch size, so the patches tile it) and
  num_layers layers. (data.depth_size must stay null: grids are at the depth peel's own resolution.)"""
  h, w, l = grid_shape(next(iter(grid_index.values())))
  if (h, w) != (image_size, image_size) or h % patch_size or l != num_layers:
    raise SystemExit(
      f"the grids are {h}x{w} with {l} layers, but the model wants {image_size}x{image_size} (a multiple of the patch size "
      f"{patch_size}) with {num_layers} layers: check data.image_size / data.num_layers")


def make_listing(grid_index, source_h5, out_path):
  """The 'features' file GSDataModule's datasets are built from, without features: one row per grid (its source view and mesh)."""
  rows = sorted(grid_index)
  with h5py.File(source_h5, "r") as f:
    meshes = f["mesh_index"][:][rows]
  with h5py.File(out_path, "w") as f:
    f.create_dataset("view_indices", data=np.array(rows, np.int64))
    f.create_dataset("mesh_index", data=np.asarray(meshes, np.int64))
    f.create_dataset("features", data=np.zeros((len(rows), 1, 1, 1), np.float16)).attrs["stored_as_uint16_bits"] = False
    f.attrs["source_h5"] = source_h5
    f.attrs["input"] = source_h5
  return out_path


# Training-loop speed-ups (conf/speedups/): a config without the group (saved before it existed: old runs resumed, eval_diffusion,
# tests' own configs) has these, = conf/speedups/all.yaml -- all seven on (speedups=none: the code before them, each switch off).
SPEEDUP_DEFAULTS = {"fused_adamw": True, "batched_photom": True, "checkpoint_mid": False, "foreach_ema": True, "clock_sync": "events",
                    "fast_loss_parts": True, "sparse_x0": True}


def speedup(cfg, name):
  """cfg.speedups.<name> (bla/speedups/PLAN.md items 1-7, conf/speedups/); without the key: SPEEDUP_DEFAULTS (all on)."""
  return OmegaConf.select(cfg, f"speedups.{name}", default=SPEEDUP_DEFAULTS[name])


SHUFFLE_TARGETS = ("shuffled", "canonical")


class GridTargetDataset(Dataset):
  """Wraps a dataset of render items (gs_dataset.WTFeatureDataset) and adds each item's ground-truth Gaussians, "x0_raw"
  (CHANNELS, L, H, W) (see encode_grid, with `encoding`: its scale_order / scale_floor_px / rot_form), read from the grid file of its source view."""

  def __init__(self, inner, grid_index, encoding=None, seeded=False, augment=None, dead_opacity=None, fill=None, point_drop=None):
    """seeded: the random parts of the encoding (scale_order / rot_form random) and the target views are a function of the item's
    source view, the same in every epoch and every run (validation sets); otherwise fresh per call (training). augment: augment_x0's keyword arguments
    (diffusion.augment), for the training set only; None: none. dead_opacity (diffusion.dead_slots unoccupied's threshold; also
    eval_diffusion's dead_slots_oracle): each item also has "dead" (L, H, W) bool, dead_mask (the valid slots with fitted opacity
    below it), and the x0 statistics leave those slots out (stats_tag); None: no "dead", the items as before.
    fill (diffusion.fill, gs_fill; None / off: none): "x0_raw" is the filled grid (gs_fill.fill_x0: the free slots, then the slots
    without a hit). fill_in_loader False (the training's datasets: train_gs fills on the GPU, in on_after_batch_transfer): the item
    keeps the unfilled x0 and carries "fill_pending" True and (free slots) "fill_free" (L, H, W) bool for it; the x0 statistics
    are the filled grids' either way.
    point_drop (diffusion.point_drop, gs_pointdrop; the training set only): every item carries "point_drop" True (the module removes
    points on the device, before the fill) and, select dead, "drop_dead" (L, H, W) bool (dead_mask at its opacity_threshold)."""
    self.inner = inner
    self.point_drop = gs_pointdrop.normalize_point_drop(point_drop)
    if self.point_drop["mode"] == "on" and dead_opacity is not None:
      raise ValueError("diffusion.point_drop with diffusion.dead_slots unoccupied: not implemented (refused)")
    self.fill = gs_fill.normalize_fill(fill)
    self.fill_in_loader = True
    if self.fill["mode"] == "on" and dead_opacity is not None:
      raise ValueError("diffusion.fill with diffusion.dead_slots unoccupied: one or the other")
    self.dead_opacity = None if dead_opacity is None else float(dead_opacity)
    self.seeded = seeded
    self.seed_targets = seeded   # eval_diffusion turns this off: it seeds the target views itself (its own, older convention)
    augment = dict(augment or {})
    # slot_shuffle_target (not an augment_x0 argument): shuffled = the shuffled grid is the target (and the noised input), as
    # before | canonical = only the noised INPUT is built from the shuffled grid ("x0_input_raw"); the target "x0_raw" stays the
    # grid as fitted, so the model has to put each Gaussian back in its own slot
    self.shuffle_target = str(augment.pop("slot_shuffle_target", "shuffled"))
    if self.shuffle_target not in SHUFFLE_TARGETS:
      raise ValueError(f"augment.slot_shuffle_target must be one of {SHUFFLE_TARGETS}, got {self.shuffle_target!r}")
    self.augment = augment if augment.get("slot_shuffle") else None   # the default: off
    if self.augment and self.fill["mode"] == "on":
      raise ValueError("diffusion.fill with diffusion.augment.slot_shuffle: not implemented")
    self.grid_index = grid_index
    self.encoding = normalize_encoding(encoding)
    if self.augment and self.point_drop["mode"] == "on":
      raise ValueError("diffusion.point_drop with diffusion.augment.slot_shuffle: refused (the shuffle reads the full point cloud)")
    if self.augment and self.encoding["rot_form"] == "bk":
      raise ValueError("rot_form bk with diffusion.augment.slot_shuffle: the shuffled blocks would get new seams (refused)")
    if (self.point_drop["mode"] == "on" and self.point_drop["rule"] == "repeel" and self.encoding["rot_form"] == "bk"):
      # (repeel moves a column's deeper Gaussians up a layer: their picks were chosen against their old layer's neighbours)
      raise ValueError("rot_form bk with diffusion.point_drop.rule=repeel: the moved Gaussians would get new seams (refused; "
                       "rule=truncate moves nothing)")
    self.volumes = inner.volumes   # the preview code reads the volumes' mesh/view columns
    missing = sorted(set(int(v) for v in inner.volumes.df["view_idx"].to_list()) - set(grid_index))
    if missing:
      raise SystemExit(f"source views {missing} have no grid file")

  def __len__(self):
    return len(self.inner)

  def __getitem__(self, idx):
    return self.get(idx)

  def get(self, idx, sparse=False):
    """The item; sparse (SparseX0Dataset, speedups.sparse_x0): "x0_rows" (N, CHANNELS) float16, the valid slots' values in
    np.nonzero(hit) order, instead of the dense "x0_raw" (the same values: scatter_x0_rows makes it from them); everything else
    ("dead", diffusion.fill's "fill_pending" / "fill_free" -- the fill itself then runs on the device, after the scatter) as dense."""
    if self.seed_targets:   # the volume's target views (drawn from Python's global random) a function of the volume; global state kept
      state = random.getstate()
      random.seed(f"val_targets/{int(self.volumes.df['view_idx'][idx])}")
      try:
        item = self.inner[idx]
      finally:
        random.setstate(state)
    else:
      item = self.inner[idx]
    grid = read_grid(self.grid_index[item["source_view"]])
    # half precision in transit (dense (14, 6, 504, 504) is 85 MB in float32): the log-scales (|x| < 17), logits, colours and offsets
    # lose < 2% of the channel's std; the model upcasts it
    rng = np.random.default_rng(int(item["source_view"])) if self.seeded else None
    if rng is None and "random" in (self.encoding["scale_order"], self.encoding["rot_form"]):
      # scale_order / rot_form random in training: a fresh stream per call from torch's RNG (seeded per dataloader worker from the
      # run's seed, as augment's), so train_seed makes such a run reproducible (no draw at all for the other encodings)
      rng = np.random.default_rng(int(torch.randint(2 ** 62, ())))
    pick = grid_picks(grid, self.grid_index[item["source_view"]], self.encoding)
    if sparse:
      if self.augment:
        raise ValueError("speedups.sparse_x0: not with diffusion.augment.slot_shuffle (it moves values between slots densely)")
      if self.fill["mode"] == "on" and self.fill_in_loader:   # the filled x0 has values outside the hit slots: not rows
        raise ValueError("speedups.sparse_x0 with diffusion.fill: only with the fill on the device (fill_in_loader False)")
      item["x0_rows"] = torch.from_numpy(encode_grid(grid, item["source"], rng=rng, rows=True, rot_pick=pick, **self.encoding)).half()
      x0 = None
    else:
      x0 = encode_grid(grid, item["source"], rng=rng, rot_pick=pick, **self.encoding)
    if self.fill["mode"] == "on":   # diffusion.fill: the free slots, then the slots without a hit (gs_fill)
      ref = self.grid_index[item["source_view"]]
      if self.fill_in_loader:
        x0 = gs_fill.apply_fill(x0, grid, item["source"]["hit"].numpy(), self.fill, ref, align=gs_fill.quat_align(self.encoding),
                                off=gs_fill.off_value(self.encoding))
      else:
        item["fill_pending"] = True
        free = gs_fill.free_dense(grid, self.fill, ref)
        if free is not None:
          item["fill_free"] = torch.from_numpy(free)
    if self.augment:   # a fresh stream per call: torch's RNG is seeded per dataloader worker
      shuffled = augment_x0(x0, item["source"], np.random.default_rng(int(torch.randint(2 ** 62, ()))), **self.augment)
      if self.shuffle_target == "canonical":
        item["x0_input_raw"] = torch.from_numpy(shuffled).half()
      else:
        x0 = shuffled
    if x0 is not None:
      item["x0_raw"] = torch.from_numpy(x0).half()
    if self.dead_opacity is not None:
      item["dead"] = torch.from_numpy(dead_mask(grid, self.dead_opacity))
    if self.point_drop["mode"] == "on":
      item["point_drop"] = True
      if self.point_drop["select"] == "dead":
        item["drop_dead"] = torch.from_numpy(dead_mask(grid, self.point_drop["opacity_threshold"]))
    return item


def grid_picks(grid, ref, encoding):
  """rot_form bk: the grid's picks (gs_rotfix.read_picks; ref its GridRef); any other rot_form: None."""
  if encoding["rot_form"] != "bk":
    return None
  return gs_rotfix.read_picks(ref, encoding, len(grid.idx[0]))


class SparseX0Dataset(Dataset):
  """speedups.sparse_x0: a GridTargetDataset's items with x0 as its valid rows ("x0_rows", GridTargetDataset.get(sparse=True)) -- the
  training loader's dataset (collate_sparse_x0; the module scatters them on the device, scatter_x0_rows). The wrapped dataset itself
  (previews, statistics) stays dense."""

  def __init__(self, ds):
    if not isinstance(ds, GridTargetDataset):
      raise TypeError(f"SparseX0Dataset wraps a GridTargetDataset, got {type(ds).__name__}")
    if ds.augment:
      raise ValueError("speedups.sparse_x0: not with diffusion.augment.slot_shuffle (it moves values between slots densely)")
    self.ds = ds

  def __len__(self):
    return len(self.ds)

  def __getitem__(self, idx):
    return self.ds.get(idx, sparse=True)


def collate_sparse_x0(features):
  """util.collate_with_batch_size for SparseX0Dataset items: their "x0_rows" (N_i, CHANNELS) concatenated (item order) -- one
  (sum N_i, CHANNELS) tensor -- the rest collated as usual."""
  from util import collate_with_batch_size
  rows = [f["x0_rows"] for f in features]
  batch = collate_with_batch_size([{k: v for k, v in f.items() if k != "x0_rows"} for f in features])
  batch["x0_rows"] = torch.cat(rows)
  return batch


def scatter_x0_rows(batch):
  """A collate_sparse_x0 batch (on any device) -> the batch with the dense "x0_raw" (B, CHANNELS, L, H, W) in the rows' dtype, zero
  at the slots without a hit (GridTargetDataset's dense x0_raw, value for value); other batches unchanged."""
  if "x0_rows" not in batch:
    return batch
  rows = batch.pop("x0_rows")
  hit = batch["source"]["hit"].to(rows.device)
  b, l, h, w = hit.shape
  x0 = torch.zeros(b, CHANNELS, l, h, w, dtype=rows.dtype, device=rows.device)
  x0.permute(0, 2, 3, 4, 1)[hit] = rows   # boolean-mask order = per item np.nonzero order, items in turn: the rows' order
  batch["x0_raw"] = x0
  return batch


def encoding_tag(encoding):
  """The cache subdirectory of an encoding's moments: "" for the default encoding (the caches written before encodings existed)."""
  e = normalize_encoding(encoding)
  parts = {"keep": [], "sorted": ["sort"], "random": ["randorder"]}[e["scale_order"]]
  parts = parts + ([f"floor{float(e['scale_floor_px']):g}px" + ("add" if e["scale_floor_mode"] == "add" else "")]
                   if e["scale_floor_px"] is not None else [])
  parts += [f"rot{e['rot_form']}"] if e["rot_form"] != "keep" else []
  parts += [f"empty{float(e['empty_opacity']):g}" + {"footprint": "", "floor": "floor", "floor_size": "floorsize"}[e["empty_form"]]] if e["empty_opacity"] is not None else []
  parts += {"logit": [], "sqrt": ["opsqrt"], "softlogit": [f"opsoft{e['opacity_eps']:g}"]}[e["opacity_form"]]
  return "_".join(parts)


DEAD_SLOTS_MODES = ("off", "unoccupied")
DEAD_SLOTS_DEFAULTS = dict(mode="off", opacity=0.01)   # diffusion.dead_slots without the key: off


def normalize_dead_slots(d):
  """diffusion.dead_slots (or a checkpoint's x0_dead_slots; None / missing keys: the defaults, off) -> {"mode", "opacity"}. mode off
  (YAML's boolean false / null read as off) | unoccupied: the training treats the slots whose FITTED opacity is below `opacity` as
  slots without a depth-peel hit (dead_mask): noise in the network input, no x0 / rendering loss there (rendered as pruned), and
  out of the x0 statistics. Sampling is unchanged (the model gets the depth peel's hit mask: it cannot know which slots are dead)."""
  d = {**DEAD_SLOTS_DEFAULTS, **dict(d or {})}
  unknown = sorted(set(d) - set(DEAD_SLOTS_DEFAULTS))
  if unknown:
    raise ValueError(f"diffusion.dead_slots: unknown keys {unknown}")
  mode = "off" if d["mode"] in (False, None) else str(d["mode"])
  if mode not in DEAD_SLOTS_MODES:
    raise ValueError(f"diffusion.dead_slots.mode must be one of {DEAD_SLOTS_MODES}, got {d['mode']!r}")
  if not 0 < float(d["opacity"]) < 1:
    raise ValueError(f"diffusion.dead_slots.opacity must be in (0, 1), got {d['opacity']!r}")
  return {"mode": mode, "opacity": float(d["opacity"])}


def dead_threshold(dead_slots):
  """The fitted-opacity threshold of diffusion.dead_slots mode unoccupied, else None (off)."""
  d = normalize_dead_slots(dead_slots)
  return d["opacity"] if d["mode"] == "unoccupied" else None


def dead_mask(grid, threshold):
  """(L, H, W) bool: the grid's valid slots whose fitted opacity (as stored, unclamped, full precision) is below threshold."""
  if not isinstance(grid, Grid):
    grid = Grid.from_dense(grid)
  out = np.zeros(grid.valid.shape, bool)
  li, yi, xi = grid.idx
  out[li, yi, xi] = np.asarray(grid.rows["gaussian_opacities"]).reshape(-1) < float(threshold)
  return out


def stats_tag(dataset):
  """The x0 moments cache subdirectory of a GridTargetDataset: its encoding's (encoding_tag), + deadunocc<threshold> when its dead
  slots are left out of the statistics (dead_opacity, diffusion.dead_slots unoccupied)."""
  tag = encoding_tag(dataset.encoding)
  thr = getattr(dataset, "dead_opacity", None)
  fill = gs_fill.fill_tag(getattr(dataset, "fill", None))   # diffusion.fill: its own caches (also nohit only, whose numbers match)
  return "_".join(p for p in (tag, f"deadunocc{float(thr):g}" if thr is not None else "", fill) if p)


MOMENTS_DIR = ".x0_moments"


def moments_cache_dir(grid):
  """The x0 moments cache of a grid (a build_grid_index value): <its grids dir>/.x0_moments for a grid file (the cache of every run
  so far), <the packed file's dir>/.x0_moments for a packed file's grid (its entries in a subdirectory named after the file:
  _moments_entry)."""
  return os.path.join(os.path.dirname(grid.path if isinstance(grid, grid_io.GridRef) else grid), MOMENTS_DIR)


def _moments_entry(grid, cache_dir):
  """(cache file of the grid under cache_dir (None: no cache), stamp): a grid file's <name>.npz, stamped with the file's (size,
  mtime); a packed file's grid <packed name>/row<R>.npz, stamped with the packed file's (size, mtime) (the file is never modified
  in place: a repacked file has another mtime, so every entry of the old one is stale)."""
  packed = isinstance(grid, grid_io.GridRef)
  st = os.stat(grid.path if packed else grid)
  stamp = np.array([st.st_size, st.st_mtime_ns], np.int64)
  if not cache_dir:
    return None, stamp
  name = os.path.join(os.path.basename(grid.path), f"row{grid.row}.npz") if packed else os.path.basename(grid) + ".npz"
  return os.path.join(cache_dir, name), stamp


def moments_side_files(dataset, grid):
  """The files besides the grid itself that a grid's x0 moments depend on (their (size, mtime) are in the cache entry's "side"
  stamp, _side_stamp): rot_form bk's picks file (gs_rotfix.picks_path) and diffusion.fill free=importance's importance file of the
  grid (in fill.masks). Only for grids of packed files (the only ones either works with)."""
  if not isinstance(grid, grid_io.GridRef):
    return []
  out = []
  if normalize_encoding(getattr(dataset, "encoding", None))["rot_form"] == "bk":
    out.append(gs_rotfix.picks_path(grid.path))
  fill = gs_fill.normalize_fill(getattr(dataset, "fill", None))
  if fill["mode"] == "on" and fill["free"] == "importance":
    out.append(gs_fill.importance_file(fill["masks"], grid.path))
  return out


def _side_stamp(files):
  """The "side" stamp of a moments cache entry: JSON [[abspath, size, mtime_ns], ...] of moments_side_files ("" when none)."""
  if not files:
    return ""
  return json.dumps([[os.path.abspath(f), int(os.stat(f).st_size), int(os.stat(f).st_mtime_ns)] for f in files])


def _side_ok(z, side, files, cache):
  """Whether a cache entry (its npz z, at path cache) is current for the side files: its "side" stamp equals `side`; an entry
  written without one (by code from before the side stamp, which only stamps the grid) counts as current when every side file is
  older than the entry (the entry was computed after the file's last change)."""
  if not side:
    return True
  if "side" in z.files:
    return str(z["side"]) == side
  written = os.stat(cache).st_mtime_ns
  return all(os.stat(f).st_mtime_ns < written for f in files)


def _moments_of(x0, hit):
  """(sum, sum of squares, count, min, max) of x0 (CHANNELS, L, H, W) over hit (L, H, W) bool tensor, float64."""
  x = torch.as_tensor(x0)[:, hit].double()   # (CHANNELS, valid slots), full precision
  if x.shape[1]:
    return (x.sum(1).numpy(), x.square().sum(1).numpy(), x.shape[1], x.amin(1).numpy(), x.amax(1).numpy())
  # a grid without a Gaussian: no moments (compute_stats raises when no grid has any)
  return (np.zeros(CHANNELS), np.zeros(CHANNELS), 0, np.full(CHANNELS, np.inf), np.full(CHANNELS, -np.inf))


def _save_moments(cache, stamp, moments, side=""):
  """side: _side_stamp (stored next to the grid's stamp, which stays as it was: older code copies keep reading the entry)."""
  if cache:
    try:
      os.makedirs(os.path.dirname(cache), exist_ok=True)
      # atomic: written to a temporary name of this process, then renamed over the cache (runs started together on a fresh grids
      # dir compute the same files at the same time; a reader never sees a partial one)
      tmp = f"{cache}.{os.getpid()}.tmp.npz"
      np.savez(tmp, stamp=stamp, s=moments[0], s2=moments[1], n=moments[2], lo=moments[3], hi=moments[4],
               **({"side": np.array(side)} if side else {}))
      os.replace(tmp, cache)
    except OSError:
      pass   # a read-only grids dir: just recompute next time


def finish_moments(p, device):
  """A deferred _grid_moments (defer=True: diffusion.fill method nearest / mix with free slots, from a DataLoader worker) finished in
  this process on `device`: the grid's dense x0 from its rows, the free pass filled (gs_fill.fill_x0, as apply_fill does), the
  moments over the hit slots, cached. -> the moments (the same numbers as _grid_moments without defer)."""
  li, yi, xi = (torch.from_numpy(np.asarray(a)) for a in p["idx"])
  x0 = torch.zeros((CHANNELS,) + tuple(p["shape"]), dtype=torch.float32)
  x0[:, li, yi, xi] = torch.as_tensor(p["rows"]).T
  hit = torch.zeros(tuple(p["shape"]), dtype=torch.bool)
  hit[li, yi, xi] = True
  free = torch.zeros_like(hit)
  free[li, yi, xi] = torch.as_tensor(p["free_rows"])
  x0 = gs_fill.fill_x0(x0.to(device), hit, free, nohit=False, method=p["method"], align=p["align"],
                       mix_alpha=p.get("mix_alpha", 0.5), freed_opacity=p.get("freed_opacity", "off"),
                       off=p.get("off", gs_fill.OFF_LOGIT)).cpu()
  moments = _moments_of(x0, hit)
  _save_moments(p["cache"], p["stamp"], moments, p.get("side", ""))
  return moments


def _grid_moments(dataset, i, path, cache_dir, defer=False):
  """(sum, sum of squares, count, min, max) of the x0 channels over the valid slots of volume i; cached per grid (a grid file:
  its size + mtime; a packed file's grid: the packed file's, _moments_entry) and per encoding (dataset.encoding: its own
  subdirectory of cache_dir). cache_dir may be a function of the grid (moments_cache_dir: each grid's own grids dir / packed file's
  dir). defer (diffusion.fill method nearest / mix with free slots, in a DataLoader worker): an uncached grid comes back as the dict
  finish_moments completes on the GPU (its hit rows, slots, free rows: the fill is not done here)."""
  if callable(cache_dir):
    cache_dir = cache_dir(path)
  if cache_dir and stats_tag(dataset):   # (the encoding's tag, + the dead slots' when they are left out)
    cache_dir = os.path.join(cache_dir, stats_tag(dataset))
  cache, stamp = _moments_entry(path, cache_dir)
  side_files = moments_side_files(dataset, path) if cache else []   # (rot_form bk's picks, fill importance's masks)
  side = _side_stamp(side_files)
  if cache and os.path.exists(cache):
    try:   # (a file another run is replacing right now is complete either way: the writer below is atomic; an unreadable one is
      with np.load(cache) as z:   #  recomputed)
        if z["stamp"].shape == stamp.shape and (z["stamp"] == stamp).all() and _side_ok(z, side, side_files, cache):
          return z["s"], z["s2"], int(z["n"]), z["lo"], z["hi"]
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
      pass
  item = dataset.inner[i]
  grid = read_grid(path)
  hit = item["source"]["hit"]
  if getattr(dataset, "dead_opacity", None) is not None:   # diffusion.dead_slots unoccupied: the dead slots are not valid ones here
    hit = hit & ~torch.from_numpy(dead_mask(grid, dataset.dead_opacity))
  fill = gs_fill.normalize_fill(getattr(dataset, "fill", None))
  if defer and fill["mode"] == "on" and fill["free"] != "none" and getattr(dataset, "dead_opacity", None) is None:
    if not torch.equal(hit, torch.from_numpy(grid.valid)):
      raise ValueError("the grid's layer_valid disagrees with the point cloud's hit mask")
    rows = encode_grid(grid, item["source"], rng=np.random.default_rng(int(item["source_view"])), rows=True,
                       rot_pick=grid_picks(grid, path, dataset.encoding), **dataset.encoding)
    return {"rows": rows, "idx": grid.idx, "shape": grid.valid.shape, "free_rows": gs_fill.free_rows(grid, fill, path),
            "method": fill["method"], "mix_alpha": fill["mix_alpha"], "freed_opacity": fill["freed_opacity"],
            "align": gs_fill.quat_align(dataset.encoding), "off": gs_fill.off_value(dataset.encoding), "cache": cache,
            "stamp": stamp, "side": side}
  x0 = encode_grid(grid, item["source"], rng=np.random.default_rng(int(item["source_view"])),
                   rot_pick=grid_picks(grid, path, dataset.encoding), **dataset.encoding)
  if fill["mode"] == "on" and fill["free"] != "none":   # diffusion.fill: the freed hit slots' values (nohit alone: no hit slot changes)
    x0 = gs_fill.apply_fill(x0, grid, hit.numpy(), {**fill, "nohit": False}, path, align=gs_fill.quat_align(dataset.encoding),
                            off=gs_fill.off_value(dataset.encoding))
  moments = _moments_of(torch.from_numpy(x0), hit)
  _save_moments(cache, stamp, moments, side)
  return moments


class _MomentsJobs(Dataset):
  """compute_stats's per-grid moments as a dataset (in order: the totals are the sequential loop's)."""

  def __init__(self, dataset, grid_index, cache_dir, defer=False):
    self.dataset, self.grid_index, self.cache_dir, self.defer = dataset, grid_index, cache_dir, defer

  def __len__(self):
    return len(self.dataset)

  def __getitem__(self, i):
    torch.set_num_threads(1)
    return _grid_moments(self.dataset, i, self.grid_index[int(self.dataset.volumes.df["view_idx"][i])], self.cache_dir, self.defer)


def compute_stats(dataset, grid_index, cache_dir=None):
  """Per-channel (mean, std, min, max) of the x0 channels over the VALID slots of `dataset`'s volumes (the training grids). The
  moments of each grid are cached in cache_dir, so the pass over the grids happens once; the volumes are read without their
  target views and image."""
  inner = dataset.inner
  saved = inner.num_views, inner.image_size
  inner.num_views, inner.image_size = 0, None
  total = np.zeros(CHANNELS)
  total2 = np.zeros(CHANNELS)
  lo = np.full(CHANNELS, np.inf)
  hi = np.full(CHANNELS, -np.inf)
  count = 0
  fill = gs_fill.normalize_fill(getattr(dataset, "fill", None))
  # diffusion.fill method nearest / mix with free slots: the workers encode, this process fills on the GPU (finish_moments; the CPU
  # jump flooding takes ~10 s a grid)
  defer = (fill["mode"] == "on" and fill["method"] in ("nearest", "mix") and fill["free"] != "none" and torch.cuda.is_available()
           and os.environ.get("GSVIAWT_FILL_CPU") != "1")
  dev = torch.device("cuda") if defer else None
  if fill["mode"] == "on":   # diffusion.fill: its own (uncached at first) moments, a fill per grid with free slots -- in parallel
    moments = _MomentsJobs(dataset, grid_index, cache_dir, defer)
    workers = min(16, os.cpu_count() or 1)
    it = iter(torch.utils.data.DataLoader(moments, batch_size=None, num_workers=workers, collate_fn=lambda m: m,
                                          prefetch_factor=4 if workers else None, persistent_workers=False))
  else:
    it = (_grid_moments(dataset, i, grid_index[int(dataset.volumes.df["view_idx"][i])], cache_dir) for i in range(len(dataset)))
  try:
    for m in it:
      s, s2, n, lo_i, hi_i = finish_moments(m, dev) if isinstance(m, dict) else m
      total += s
      total2 += s2
      count += n
      lo, hi = np.minimum(lo, lo_i), np.maximum(hi, hi_i)
  finally:
    inner.num_views, inner.image_size = saved
  if count == 0:
    raise ValueError("no valid Gaussian slot in the training grids")
  mean = total / count
  std = np.sqrt(np.maximum(total2 / count - mean ** 2, 0)).clip(min=1e-4)
  log.info("x0 statistics over %d valid slots of %d grids: mean %s std %s", count, len(dataset), mean.round(3), std.round(3))
  return tuple(torch.from_numpy(v).float() for v in (mean, std, lo, hi))


# ---------------------------------------------------------------------------
# network
# ---------------------------------------------------------------------------

TOKEN_DROPS = ("none", "empty", "empty_except_layer0")
COND_NULLS = ("zeros", "learned")
GUIDANCE_DEFAULTS = dict(scale=1.0, interval=(0.0, 1.0), fields=None)   # diffusion.cfg: what a config without the key means


def normalize_cond_dropout(cd):
  """diffusion.cond_dropout (None or missing keys: off) -> {"p": float in [0, 1], "null": zeros | learned}."""
  cd = {"p": 0.0, "null": "zeros", **dict(cd or {})}
  unknown = sorted(set(cd) - {"p", "null"})
  if unknown:
    raise ValueError(f"diffusion.cond_dropout: unknown keys {unknown}")
  p = float(cd["p"])
  if not 0.0 <= p <= 1.0:
    raise ValueError(f"diffusion.cond_dropout.p must be in [0, 1], got {p}")
  if cd["null"] not in COND_NULLS:
    raise ValueError(f"diffusion.cond_dropout.null must be one of {COND_NULLS}, got {cd['null']!r}")
  return {"p": p, "null": str(cd["null"])}


def normalize_guidance(g):
  """diffusion.cfg (classifier-free guidance at sampling; None or missing keys: the defaults, off) -> {"scale": float,
  "interval": (lo, hi), "fields": tuple of FIELDS names or None (all)}."""
  g = {**GUIDANCE_DEFAULTS, **{k: v for k, v in dict(g or {}).items()}}
  unknown = sorted(set(g) - set(GUIDANCE_DEFAULTS))
  if unknown:
    raise ValueError(f"diffusion.cfg: unknown keys {unknown}")
  lo, hi = (float(v) for v in g["interval"])
  if lo > hi:
    raise ValueError(f"diffusion.cfg.interval must be [lo, hi] with lo <= hi, got {[lo, hi]}")
  fields = None
  if g["fields"] is not None:
    fields = tuple(str(f) for f in g["fields"])
    bad = sorted(set(fields) - set(FIELDS))
    if bad or not fields:
      raise ValueError(f"diffusion.cfg.fields must be a non-empty subset of {FIELDS} (or null: all), got {list(fields)}")
  return {"scale": float(g["scale"]), "interval": (lo, hi), "fields": fields}


def warn_guidance_without_dropout(guidance, cond_dropout_p):
  """Guidance (scale != 1) on a run trained without condition dropout: its unconditional branch was never trained."""
  if guidance["scale"] != 1.0 and float(cond_dropout_p) == 0.0:
    msg = (f"diffusion.cfg.scale={guidance['scale']:g} on a run trained with diffusion.cond_dropout.p=0: the unconditional "
           "branch (null image condition) was never trained, so it (and the guided mix) is not meaningful")
    log.warning(msg)
    warnings.warn(msg)


def token_keep(hit, patch_size, token_drop):
  """The tokens the trunk runs on (diffusion.token_drop), (B, L, P) bool in the tokens' (b, l, (h w)) order, or None (none: all, the
  dense path). A token is one layer's patch; it is empty when none of its patch_size^2 slots is valid (hit). empty: every empty
  token dropped; empty_except_layer0: the empty tokens of layers 1.. dropped, all of layer 0 kept (its empty patches are the
  background: image features only)."""
  if token_drop not in TOKEN_DROPS:
    raise ValueError(f"token_drop must be one of {TOKEN_DROPS}, got {token_drop!r}")
  if token_drop == "none":
    return None
  b, l, h, w = hit.shape
  keep = hit.bool().reshape(b, l, h // patch_size, patch_size, w // patch_size, patch_size).any(5).any(3).reshape(b, l, -1)
  if token_drop == "empty_except_layer0":
    keep[:, 0] = True
  return keep


_DENSE_PACKS = {}


def dense_pack(b, l, p, device):
  """The PackIndex of every token of a (b, l, p) grid (cached per shape and device: it is read-only, and building it costs a
  nonzero and two host syncs)."""
  key = (int(b), int(l), int(p), str(torch.device(device)))
  if key not in _DENSE_PACKS:
    _DENSE_PACKS[key] = PackIndex(torch.ones(b, l, p, dtype=torch.bool, device=device))
  return _DENSE_PACKS[key]


class PackIndex:
  """Index tables for running the trunk on the kept tokens of a (B, L, P) keep mask only, as packed (T, D) rows in (b, l, p) order:
  a frame segment (one (sample, layer)) and a global segment (one sample) are contiguous runs of rows (cu_frame / cu_global, the
  zero-length ones left out); the ray block's columns (one (sample, patch) with >= 1 kept layer) are a (C, L) table of row
  indices, -1 where that layer's token is dropped."""

  def __init__(self, keep):
    B, L, P = keep.shape
    dev = keep.device
    self.B, self.L, self.P = B, L, P
    self.flat = keep.reshape(-1).nonzero().squeeze(1)                 # (T,) the kept tokens' flat (b, l, p) indices
    self.T = len(self.flat)
    self.b = self.flat // (L * P)
    self.l = (self.flat // P) % L
    self.p = self.flat % P
    self.frame = self.b * L + self.l                                  # (T,) the row's (sample, layer)
    self.cu_frame, self.max_frame = self._cu(self.frame, B * L)
    self.cu_global, self.max_global = self._cu(self.b, B)
    table = torch.full((B * P, L), -1, dtype=torch.long, device=dev)  # (sample, patch) x layer -> row
    col = self.b * P + self.p
    table[col, self.l] = torch.arange(self.T, device=dev)
    used = (table >= 0).any(1)
    self.ray_table = table[used]                                      # (C, L)
    self.ray_valid = self.ray_table >= 0
    self.ray_col = (used.cumsum(0) - 1)[col]                          # (T,) the row's place in the table: (ray_col, l)

  @staticmethod
  def _cu(seg, n):
    counts = torch.bincount(seg, minlength=n)
    counts = counts[counts > 0]                                       # the rows are sorted by segment
    cu = torch.zeros(len(counts) + 1, dtype=torch.int32, device=seg.device)
    cu[1:] = counts.cumsum(0)
    return cu, int(counts.max()) if len(counts) else 0

  def gather(self, x):
    """(B, L, P, ...) -> the kept rows (T, ...)."""
    return x.reshape(self.B * self.L * self.P, *x.shape[3:])[self.flat]

  def scatter(self, rows):
    """(T, ...) rows -> (B, L, P, ...), zeros at the dropped tokens."""
    out = rows.new_zeros(self.B * self.L * self.P, *rows.shape[1:]).index_copy(0, self.flat, rows)
    return out.reshape(self.B, self.L, self.P, *rows.shape[1:])


def segment_attention(q, k, v, cu, max_len, scale=None, cu_k=None, max_k=None):
  """q, k, v (T, H, hd) -> (T, H, hd): softmax attention within the segments cu (int32 cumulative lengths). Under CUDA autocast
  (bf16 / fp16) torch's varlen flash kernel, at the autocast dtype (as SDPA's dense path under autocast); otherwise (fp32, CPU)
  SDPA per segment. scale: the softmax scale (None: the kernels' default, hd ** -0.5; diffusion.geo_desc passes the unaugmented
  head dim's). cu_k / max_k (diffusion.image_cond kv): the keys' / values' own segments (k, v (T_k, H, hd)), segment i's queries
  q[cu[i]:cu[i+1]] over the keys k[cu_k[i]:cu_k[i+1]]; None: the queries' (self-attention, the call as before)."""
  kw = {} if scale is None else {"scale": scale}
  cu_k, max_k = (cu, max_len) if cu_k is None else (cu_k, max_k)
  if q.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") in (torch.bfloat16, torch.float16):
    from torch.nn.attention.varlen import varlen_attn
    dt = torch.get_autocast_dtype("cuda")
    return varlen_attn(q.to(dt).contiguous(), k.to(dt).contiguous(), v.to(dt).contiguous(), cu, cu_k, max_len, max_k, **kw)
  bq, bk = cu.tolist(), cu_k.tolist()
  return torch.cat([F.scaled_dot_product_attention(q[a:e].transpose(0, 1), k[c:f].transpose(0, 1), v[c:f].transpose(0, 1), **kw)
                    .transpose(0, 1) for a, e, c, f in zip(bq[:-1], bq[1:], bk[:-1], bk[1:])])


IMAGE_CONDS = ("concat", "kv")


def image_layers(backbone, num_layers):
  """diffusion.image_cond kv: the layers whose features are distinct image information -- the backbone's mix sets
  (gs_backbone.MoGeMixBackbone.layer_sets: shared (None) -> (0,), the (B, 1, P, F) map expanded; first_rest -> (0, 1);
  per_layer -> all), each set's first layer; a backbone without layer_sets: every layer (num_layers)."""
  if not hasattr(backbone, "layer_sets"):
    return tuple(range(num_layers))
  sets = backbone.layer_sets
  if sets is None:
    return (0,)
  return tuple(sorted({s: i for i, s in reversed(list(enumerate(sets)))}.values()))


class ImageKV:
  """diffusion.image_cond kv: the layout of one attention's keys / values = every query segment's own rows followed by its
  sample's image tokens (n_img per sample). cu_q (int32 (S + 1,)): the query segments over n_grid rows; seg_sample (S,): each
  segment's sample (the image rows of sample b are b n_img .. (b + 1) n_img of the image K / V). index (T_k,): row j of the key
  sequence = row index[j] of cat([grid K, image K]) (grid rows first, then all B n_img image rows); cu_k / max_k: its segments.
  Built once per forward (every block of that row space reuses it); no host sync (the sizes are Python ints)."""

  def __init__(self, cu_q, max_q, seg_sample, n_grid, n_img):
    s = len(cu_q) - 1
    dev = cu_q.device
    cu_q = cu_q.long()
    len_q = cu_q.diff()
    self.cu_k = (cu_q + n_img * torch.arange(s + 1, device=dev)).to(torch.int32)
    self.max_k = int(max_q) + int(n_img)
    total = int(n_grid) + s * int(n_img)
    seg = torch.repeat_interleave(torch.arange(s, device=dev), len_q + n_img, output_size=total)
    pos = torch.arange(total, device=dev) - self.cu_k.long()[seg]
    grid_row = cu_q[seg] + pos
    img_row = n_grid + seg_sample.long()[seg] * n_img + (pos - len_q[seg])
    self.index = torch.where(pos < len_q[seg], grid_row, img_row)

  def gather(self, k_grid, k_img):
    """(n_grid, H, hd), (B n_img, H, hd) -> the key sequence (T_k, H, hd)."""
    return torch.cat([k_grid, k_img.to(k_grid.dtype)])[self.index]


def present_samples(pack):
  """The samples with >= 1 kept token, in order (the segments of pack.cu_global: PackIndex._cu drops the empty ones)."""
  return torch.bincount(pack.b, minlength=pack.B).nonzero().squeeze(1)


def image_rows(feats, layers):
  """diffusion.image_cond kv: the (z-scored, scaled / nulled) features (B, L, P, F) -> the image tokens (B P, len(layers) F): one
  token per image patch, its features of the given (distinct) layers concatenated (the backbone's mix sets: first_rest = layers
  0 and 1; layers 2.. repeat layer 1's)."""
  b, _, p, f = feats.shape
  return feats[:, list(layers)].permute(0, 2, 1, 3).reshape(b * p, len(layers) * f)


def geo_augment(q, k, v, qg, kg):
  """diffusion.geo_desc: q, k (..., heads, hd) -> [q, qg], [k, kg] (the geometry channels appended AFTER RoPE and the QK-norm: not
  rotated, not normalized), zero-padded to a head dim that is a multiple of 8 (the flash kernels'), v zero-padded to the same
  (flash needs one head dim for q, k, v; the attention's output is sliced back to hd by the caller). Returns (q', k', v', hd)."""
  hd = q.shape[-1]
  q, k = torch.cat([q, qg.to(q.dtype)], dim=-1), torch.cat([k, kg.to(k.dtype)], dim=-1)
  pad = -q.shape[-1] % 8
  if pad:
    q, k = F.pad(q, (0, pad)), F.pad(k, (0, pad))
  return q, k, F.pad(v, (0, q.shape[-1] - hd)), hd


def geo_add(q, k, qg, kg):
  """diffusion.geo_desc mode add: qg / kg (..., heads, dim) added into the LAST dim channels of q / k (..., heads, hd) (after RoPE
  and the QK-norm, as concat's channels): the head dim stays hd. score = q . k + q_tail . kg + qg . k_tail + qg . kg."""
  if qg.shape[-1] > q.shape[-1]:
    raise ValueError(f"diffusion.geo_desc mode add: dim {qg.shape[-1]} > the head dim {q.shape[-1]}")
  pad = (q.shape[-1] - qg.shape[-1], 0)
  return q + F.pad(qg.to(q.dtype), pad), k + F.pad(kg.to(k.dtype), pad)


def geo_channels(q, k, qg, kg, mode="concat"):
  """The explicit-softmax paths' (ray / patch: no kernel, no padding) q, k with the geometry channels: concat appended | add."""
  if mode == "add":
    return geo_add(q, k, qg, kg)
  return torch.cat([q, qg.to(q.dtype)], -1), torch.cat([k, kg.to(k.dtype)], -1)


def geo_segment_attention(q, k, v, qg, kg, cu, max_len, n_geo=None, mode="concat"):
  """segment_attention with the geometry channels: q, k, v (N, H, hd), qg / kg (N, H, dim) (zero past the first n_geo heads) ->
  (N, H, hd). concat: the first n_geo heads (None: all) at head dim hd + dim (geo_augment, the softmax scale hd's), the other heads
  in their own call at hd -- the same numbers as every head at hd + dim with zero channels (heads are independent), without
  the larger kernel for them. add: geo_add, one call at hd."""
  hd, h = q.shape[-1], q.shape[-2]
  if mode == "add":
    q, k = geo_add(q, k, qg, kg)
    return segment_attention(q, k, v, cu, max_len)
  n = h if n_geo is None else min(int(n_geo), h)
  if n < h:
    a = geo_segment_attention(q[:, :n], k[:, :n], v[:, :n], qg[:, :n], kg[:, :n], cu, max_len)
    return torch.cat([a, segment_attention(q[:, n:], k[:, n:], v[:, n:], cu, max_len)], dim=-2)
  q, k, v, _ = geo_augment(q, k, v, qg, kg)
  return segment_attention(q, k, v, cu, max_len, scale=hd ** -0.5)[..., :hd]


class GeoProj(nn.Module):
  """diffusion.geo_desc's per-block maps of a token's descriptor g (..., G) to `dim` extra q / k channels per head, for the first
  `heads` of the block's num_heads heads (the others' channels 0): q-side Linear(G, heads dim) with bias, ZERO-initialized; k-side
  Linear(G, heads dim) without bias, nn.Linear's default (small random) init. At init the extra score q_g . k_g is 0 for every
  pair (the baseline's attention), and its gradient into the q side is not (both zero would give none). The q-side bias lets a
  query prefer keys of some descriptor everywhere; a k-side bias would only shift a query's row (softmax-invariant)."""

  def __init__(self, geo_dim, num_heads, dim, heads, mode="concat"):
    """mode add (geo_add): the k side zero-initialized too (with a random k side the cross term q_tail . kg would change the
    attention at init); both still get a gradient through the cross terms."""
    super().__init__()
    self.num_heads, self.dim, self.heads, self.mode = num_heads, dim, min(num_heads, heads), mode
    self.q = nn.Linear(geo_dim, self.heads * dim)
    self.k = nn.Linear(geo_dim, self.heads * dim, bias=False)
    nn.init.zeros_(self.q.weight)
    nn.init.zeros_(self.q.bias)
    if mode == "add":
      nn.init.zeros_(self.k.weight)

  def forward(self, g):
    """g (..., G) -> (qg, kg), each (..., num_heads, dim)."""
    qg, kg = (p(g.float()).reshape(*g.shape[:-1], self.heads, self.dim) for p in (self.q, self.k))
    if self.heads < self.num_heads:
      qg, kg = (F.pad(z, (0, 0, 0, self.num_heads - self.heads)) for z in (qg, kg))
    return qg, kg


def sinusoidal_embedding(t, dim=256, theta=10_000.0):
  """WT's (Wan 2.1's) timestep embedding: [cos, sin] of t * theta^(-k / (dim / 2)); t: (N,) -> (N, dim) float32."""
  half = dim // 2
  freqs = torch.outer(t.double(), torch.pow(theta, -torch.arange(half, device=t.device).double() / half))
  return torch.cat([freqs.cos(), freqs.sin()], dim=1).float()


class DiTBlock(AttentionBlock):
  """AttentionBlock with WT's DiT-style AdaLN (DecoderBlockDiT): the timestep gives, per (sample, layer), a shift / scale / gate for
  the attention and for the MLP, added to a learned per-block modulation. adaln: (B, L or 1, 6, D).
  mask (diffusion.mask_attn, DiTTrunk.add_mask_attn): the token's validity embedding (..., mask_attn.dim), mapped by this block's
  zero-initialized `mask_proj` (Linear(dim_m, n * dim), n = 2: q, k | 3: q, k, v) to terms ADDED to its attention's q, k (and v),
  per head as qkv lays them out: after the QK-norm, before RoPE (the added term is position-encoded like the rest of q / k, and
  the norm cannot rescale it away); v has no norm. None (no mask_proj, or no mask given): the attention exactly as before."""

  def __init__(self, dim, num_heads, mode, mlp_ratio=4.0, layer_scale_init=1e-4):
    super().__init__(dim, num_heads, mode, mlp_ratio, layer_scale_init)
    self.modulation = nn.Parameter(torch.randn(6, dim) / dim ** 0.5)

  def _qkv(self, h, add):
    """h (..., D) -> q, k, v (..., heads, hd): the projection, the QK-norm, and the mask terms add (..., n * D) or None."""
    lead, d = h.shape[:-1], h.shape[-1]
    q, k, v = self.qkv(h).reshape(*lead, 3, self.num_heads, d // self.num_heads).unbind(-3)
    q, k = self.q_norm(q), self.k_norm(k)
    if add is not None:
      add = add.reshape(*lead, -1, self.num_heads, d // self.num_heads)
      q, k = q + add[..., 0, :, :].to(q.dtype), k + add[..., 1, :, :].to(k.dtype)
      if add.shape[-3] == 3:
        v = v + add[..., 2, :, :].to(v.dtype)
    return q, k, v

  def add_image_kv(self, image_dim):
    """diffusion.image_cond kv: the block's image K / V projection `img_kv` Linear(image_dim, 2 D) and the image keys' QK-norm
    `img_k_norm` (LayerNorm(hd), as k_norm)."""
    d = self.qkv.in_features
    self.img_kv = nn.Linear(image_dim, 2 * d)
    self.img_k_norm = nn.LayerNorm(d // self.num_heads)

  def image_kv(self, f, cos_i, sin_i):
    """f (..., N, image_dim) image tokens -> k, v (..., N, heads, hd): projected, k QK-normed and rotated at the image patch's
    (row, col) (cos_i (N, hd)). Never a query, never updated."""
    d = self.qkv.in_features
    k, v = self.img_kv(f).reshape(*f.shape[:-1], 2, self.num_heads, d // self.num_heads).unbind(-3)
    return apply_rope(self.img_k_norm(k), cos_i, sin_i), v

  def _mask_add(self, mask):
    """The block's (q, k[, v]) terms of the validity embedding mask, or None."""
    return None if mask is None else self.mask_proj(mask)

  def _geo_in(self, x, geo):
    """diffusion.geo_desc: (x, geo for the attention). inject residual / both: x + geo_res(geo) (before the norm: q, k, v and the
    MLP all see it); the attention gets geo only with the q / k channels (geo_proj)."""
    if geo is None:
      return x, None
    if hasattr(self, "geo_res"):
      x = x + self.geo_res(geo).to(x.dtype)
    return x, (geo if hasattr(self, "geo_proj") else None)

  def _attend_normed(self, h, cos, sin, add=None, geo=None, img=None):
    """Like AttentionBlock._attend, with the (modulated) normalization already applied. geo: the tokens' descriptors (n, s, G)
    (diffusion.geo_desc: this block's geo_proj appends their channels to q / k after RoPE) or None. img (diffusion.image_cond
    kv): (f (n, P, image_dim), cos_i, sin_i (P, hd)): the image keys / values appended to every sequence's."""
    n, s, d = h.shape
    q, k, v = self._qkv(h, add)
    if cos is not None:
      q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    if img is not None:
      ki, vi = self.image_kv(*img)
      k, v = torch.cat([k, ki.to(k.dtype)], 1), torch.cat([v, vi.to(v.dtype)], 1)
    if geo is not None and self.geo_proj.mode == "add":
      q, k = geo_add(q, k, *self.geo_proj(geo))
      geo = None
    if geo is None:
      out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    else:
      q, k, v, hd = geo_augment(q, k, v, *self.geo_proj(geo))
      out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=hd ** -0.5)[..., :hd]
    return self.proj(out.transpose(1, 2).reshape(n, s, d))

  def _attend_short(self, h, add=None, geo=None):
    """Attention over sequences of a handful of tokens (the L layers of a pixel): an explicit softmax(q k^T) v. The fused kernels are
    built for long sequences: flash pads to 128 and its backward asks 9.3 GiB of scratch at batch 4 with 59 heads, this needs ~2 GiB
    with the gradients and is faster."""
    n, s, d = h.shape
    hd = d // self.num_heads
    q, k, v = self._qkv(h, add)                                                             # (n, s, heads, hd)
    if geo is not None:   # (the explicit softmax: no padding needed, the scale stays hd's)
      q, k = geo_channels(q, k, *self.geo_proj(geo), self.geo_proj.mode)
    att = torch.einsum("nshd,nthd->nhst", q, k) * hd ** -0.5
    out = torch.einsum("nhst,nthd->nshd", att.softmax(-1).to(v.dtype), v)
    return self.proj(out.reshape(n, s, d))

  def _mix(self, h, cos, sin, b, l, p, d, add=None, geo=None, img=None):
    """add: the mask terms (B, L, P, n * D) or None, reshaped as h is for each attention pattern; geo (B, L, P, G) or None, alike.
    img (image_cond kv, global blocks only): the image tokens (B, P, image_dim)."""
    if img is not None and self.mode != "global":
      raise ValueError(f"DiTBlock: image_cond kv only in global blocks, got mode {self.mode!r}")
    if self.mode == "frame":
      a = None if add is None else add.reshape(b * l, p, -1)
      g = None if geo is None else geo.reshape(b * l, p, -1)
      return self._attend_normed(h.reshape(b * l, p, d), cos, sin, a, g).reshape(b, l, p, d)
    if self.mode == "ray":
      a = None if add is None else add.transpose(1, 2).reshape(b * p, l, -1)
      g = None if geo is None else geo.transpose(1, 2).reshape(b * p, l, -1)
      return self._attend_short(h.transpose(1, 2).reshape(b * p, l, d), a, g).reshape(b, p, l, d).transpose(1, 2)
    a = None if add is None else add.reshape(b, l * p, -1)
    g = None if geo is None else geo.reshape(b, l * p, -1)
    return self._attend_normed(h.reshape(b, l * p, d), cos.repeat(l, 1), sin.repeat(l, 1), a, g,
                               None if img is None else (img, cos, sin)).reshape(b, l, p, d)

  def forward(self, x, cos, sin, adaln, mask=None, geo=None, img=None):
    """mask: the validity embedding (B, L, P, dim_m) (diffusion.mask_attn) or None. geo: the tokens' descriptors (B, L, P, G)
    (diffusion.geo_desc) or None."""
    x, geo = self._geo_in(x, geo)
    b, l, p, d = x.shape
    mod = (self.modulation + adaln.float()).unbind(2)                 # six (B, L or 1, D)
    shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = (m[:, :, None, :] for m in mod)
    h = (self.norm1(x).float() * (1 + scale_a) + shift_a).to(x.dtype)
    x = x + (self.ls1 * self._mix(h, cos, sin, b, l, p, d, self._mask_add(mask), geo, img) * gate_a).to(x.dtype)
    h = (self.norm2(x).float() * (1 + scale_m) + shift_m).to(x.dtype)
    return x + (self.ls2 * self.mlp(h) * gate_m).to(x.dtype)

  def _mix_packed(self, h, pack, cos_r, sin_r, add=None, geo=None, img=None):
    """_mix on packed rows h (T, D): the frame / global blocks attend within the rows' segments (RoPE at each row's own patch
    position), the ray block over each column's kept layers (the explicit softmax, the dropped layers' keys masked). add: the
    rows' mask terms (T, n * D) or None. geo: the rows' descriptors (T, G) (diffusion.geo_desc) or None."""
    t, d = h.shape
    hd = d // self.num_heads
    q, k, v = self._qkv(h, add)                                                             # (T, heads, hd)
    if geo is not None:
      qg, kg = self.geo_proj(geo)                                                           # (T, heads, dim) each
    if self.mode == "ray" and geo is not None:
      q, k = geo_channels(q, k, qg, kg, self.geo_proj.mode)
    if self.mode == "ray":
      idx = pack.ray_table.clamp_min(0)                                                     # (C, L)
      att = torch.einsum("cshd,cthd->chst", q[idx], k[idx]) * hd ** -0.5
      att = att.masked_fill(~pack.ray_valid[:, None, None, :], float("-inf"))
      out = torch.einsum("chst,cthd->cshd", att.softmax(-1).to(v.dtype), v[idx])[pack.ray_col, pack.l]   # back to rows
    else:
      q, k = apply_rope(q, cos_r, sin_r), apply_rope(k, cos_r, sin_r)
      cu, mx = (pack.cu_frame, pack.max_frame) if self.mode == "frame" else (pack.cu_global, pack.max_global)
      if img is not None:   # image_cond kv (global blocks): (f (B P, F'), cos_i, sin_i (B P, hd), the ImageKV of cu_global)
        if self.mode != "global" or geo is not None:
          raise ValueError(f"DiTBlock: image_cond kv only in global blocks without geo_desc, got mode {self.mode!r}")
        f, cos_i, sin_i, lay = img
        ki, vi = self.image_kv(f, cos_i, sin_i)
        out = segment_attention(q, lay.gather(k, ki), lay.gather(v, vi), cu, mx, cu_k=lay.cu_k, max_k=lay.max_k)
      elif geo is None:
        out = segment_attention(q, k, v, cu, mx)
      else:
        out = geo_segment_attention(q, k, v, qg, kg, cu, mx, self.geo_proj.heads, self.geo_proj.mode)
    return self.proj(out.reshape(t, d))

  def forward_packed(self, x, pack, cos_r, sin_r, adaln, seg, mask=None, geo=None, img=None):
    """forward on the packed rows x (T, D) of a PackIndex. adaln (N, 6, D) and seg (T,): row i is modulated by adaln[seg[i]] (the
    frame blocks: N = B * L, one per (sample, layer); ray / global: N = B, the layers' mean). mask: the rows' validity embedding
    (T, dim_m) or None. geo: the rows' descriptors (T, G) or None."""
    x, geo = self._geo_in(x, geo)
    mod = self.modulation + adaln.float()                                                    # (N, 6, D)
    row = lambda i: mod[:, i][seg]                                                           # (T, D), gathered when used
    h = (self.norm1(x).float() * (1 + row(1)) + row(0)).to(x.dtype)
    x = x + (self.ls1 * self._mix_packed(h, pack, cos_r, sin_r, self._mask_add(mask), geo, img) * row(2)).to(x.dtype)
    h = (self.norm2(x).float() * (1 + row(4)) + row(3)).to(x.dtype)
    return x + (self.ls2 * self.mlp(h) * row(5)).to(x.dtype)


class DiTTrunk(nn.Module):
  """gs_decoder.TransformerTrunk with AdaLN blocks: frame -> ray -> global, the per-layer FiLM before every frame block, and WT's
  timestep rule: the frame blocks get each layer's own AdaLN input, the ray and global blocks the mean over the layers.
  attention (diffusion.attention): frame_ray_global (as above) | global (every block attends globally; the conditioning stays per
  POSITION: the blocks at the frame positions (0, 3, 6, ...) still get the FiLM before them and the per-layer AdaLN, the others the
  layer-mean AdaLN -- only the attention pattern changes)."""

  MODES = ("frame", "ray", "global")
  ATTENTIONS = ("frame_ray_global", "global")
  FILMS = ("frame", "every")

  def __init__(self, dim, num_layers, num_blocks, num_heads, mlp_ratio=4.0, layer_scale_init=1e-4, checkpoint_activations=False,
               attention="frame_ray_global", film="frame"):
    """film (diffusion.film): frame (one FiLM MLP layer_embed -> Linear -> GELU -> Linear (zero-init) -> (gamma, beta) per depth
    layer, the same before every frame-position block) | every (a FiLM before EVERY block, each block k its own (gamma_k, beta_k):
    the layer_embed table and the MLP's hidden layer `film` (Linear -> GELU) are shared, the output projection is one zero-initialized
    Linear per block, `film_heads[k]`; zero-init: a fresh model computes exactly what frame's does, x unchanged by every FiLM)."""
    super().__init__()
    if attention not in self.ATTENTIONS:
      raise ValueError(f"attention must be one of {self.ATTENTIONS}, got {attention!r}")
    if film not in self.FILMS:
      raise ValueError(f"film must be one of {self.FILMS}, got {film!r}")
    self.film_mode = film
    self.checkpoint_activations = checkpoint_activations
    self.num_heads = num_heads
    self.cond = [self.MODES[i % 3] for i in range(num_blocks)]   # each block's conditioning role (its frame/ray/global position)
    self.blocks = nn.ModuleList(
      DiTBlock(dim, num_heads, c if attention == "frame_ray_global" else "global", mlp_ratio, layer_scale_init) for c in self.cond)
    self.layer_embed = nn.Embedding(num_layers, dim)
    if film == "frame":
      self.film = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2 * dim))
      nn.init.zeros_(self.film[-1].weight)
      nn.init.zeros_(self.film[-1].bias)
    else:
      self.film = nn.Sequential(nn.Linear(dim, dim), nn.GELU())
      self.film_heads = nn.ModuleList(nn.Linear(dim, 2 * dim) for _ in range(num_blocks))
      for h in self.film_heads:
        nn.init.zeros_(h.weight)
        nn.init.zeros_(h.bias)
    self._rope = {}

  def add_mask_attn(self, mode, mask_dim):
    """diffusion.mask_attn: every block gets its zero-initialized `mask_proj`, Linear(mask_dim, n * dim) (n = 2: q, k | 3: q, k,
    v; one fused Linear = one per targeted projection), see DiTBlock. Called by DiffusionHead after everything else is built."""
    n = {"qk": 2, "qkv": 3}[mode]
    for block in self.blocks:
      block.mask_proj = nn.Linear(mask_dim, n * block.qkv.in_features)
      nn.init.zeros_(block.mask_proj.weight)
      nn.init.zeros_(block.mask_proj.bias)

  def add_geo_desc(self, geo_dim, dim, heads, mode="concat", blocks="all", qk=True, residual=False):
    """diffusion.geo_desc: every block (blocks: those of geo_desc.geo_block_mask) gets its GeoProj `geo_proj` (see there; qk) and / or
    its zero-initialized residual map `geo_res` Linear(G, D) (residual: DiTBlock._geo_in). Called by DiffusionHead after everything
    else."""
    on = geo_desc_mod.geo_block_mask(blocks, len(self.blocks))
    for block, o in zip(self.blocks, on):
      if o and qk:
        block.geo_proj = GeoProj(geo_dim, self.num_heads, dim, self.num_heads if heads == "all" else int(heads), mode)
    for block, o in zip(self.blocks, on):   # (after the q / k maps: inject both's q / k init = qk's)
      if o and residual:
        block.geo_res = nn.Linear(geo_dim, block.proj.out_features)
        nn.init.zeros_(block.geo_res.weight)
        nn.init.zeros_(block.geo_res.bias)

  @staticmethod
  def _extra(mask, geo, block=None):
    """The blocks' optional trailing arguments: () with neither (the calls as before), (mask,), or (mask, geo); block: geo only if
    that block has the channels (diffusion.geo_desc.blocks)."""
    if block is not None and not (hasattr(block, "geo_proj") or hasattr(block, "geo_res")):
      geo = None
    if geo is not None:
      return (mask, geo)
    return () if mask is None else (mask,)

  def _films(self, num_layers, device, index):
    """Per block: (gamma, beta), each (L, D) put through index (to the tokens' shape), applied before it; None: no FiLM before that
    block (film frame, a non-frame position). frame: ONE indexed pair shared by the frame blocks (the graph exactly as before)."""
    e = self.film(self.layer_embed(torch.arange(num_layers, device=device)))
    if self.film_mode == "frame":
      gamma, beta = e.chunk(2, dim=-1)
      gb = index(gamma), index(beta)
      return [gb if cond == "frame" else None for cond in self.cond]
    return [tuple(index(v) for v in head(e).chunk(2, dim=-1)) for head in self.film_heads]

  def _rope_tables(self, grid, device):
    key = (grid, device)
    if key not in self._rope:
      cos, sin = rope_cos_sin(grid, self.blocks[0].qkv.in_features // self.num_heads)
      self._rope[key] = (cos.to(device), sin.to(device))
    return self._rope[key]

  def forward(self, x, adaln, mask=None, geo=None, img=None):
    """mask: the tokens' validity embedding (B, L, P, dim_m) (diffusion.mask_attn) or None (the trunk exactly as before). geo: the
    tokens' descriptors (B, L, P, G) (diffusion.geo_desc) or None. img: the image tokens (B, P, F') (diffusion.image_cond kv)."""
    ik = {} if img is None else {"img": img}
    _, num_layers, num_patches, _ = x.shape
    grid = int(round(num_patches ** 0.5))
    cos, sin = self._rope_tables(grid, x.device)
    films = self._films(num_layers, x.device, lambda v: v[None, :, None])
    adaln_mean = adaln.mean(1, keepdim=True)
    for block, cond, gb in zip(self.blocks, self.cond, films):
      if gb is not None:
        x = x * (1 + gb[0]) + gb[1]
      a = adaln if cond == "frame" else adaln_mean
      extra = self._extra(mask, geo, block)   # (no mask, no geo: the calls as before)
      if self.checkpoint_activations and torch.is_grad_enabled():
        x = torch.utils.checkpoint.checkpoint(block, x, cos, sin, a, *extra, use_reentrant=False, **ik)
      else:
        x = block(x, cos, sin, a, *extra, **ik)
    return x

  def forward_packed(self, x, adaln, pack, mask=None, geo=None, img=None):
    """forward on the kept tokens of `pack` only: x (T, D) packed rows, adaln (B, L, 6, D) -> (T, D). What forward computes for
    them when the dropped tokens are left out of every block (as keys too): the same weights, FiLM, RoPE and AdaLN per token.
    mask: the rows' validity embedding (T, dim_m) or None. geo: the rows' descriptors (T, G) or None. img: the image tokens
    (B, P, F') (diffusion.image_cond kv) or None."""
    b, num_layers = adaln.shape[:2]
    cos, sin = self._rope_tables(int(round(pack.P ** 0.5)), x.device)
    cos_r, sin_r = cos[pack.p], sin[pack.p]                           # RoPE at each row's own patch position
    ik = {}
    if img is not None:   # (B P, F') rows at their patch's RoPE; the keys' layout over cu_global, once
      ik = {"img": (img.reshape(-1, img.shape[-1]), cos.repeat(b, 1), sin.repeat(b, 1),
                    ImageKV(pack.cu_global, pack.max_global, present_samples(pack), pack.T, pack.P))}
    films = self._films(num_layers, x.device, lambda v: v[pack.l])   # per block (T, D) each, or None
    adaln_frame = adaln.reshape(b * num_layers, *adaln.shape[2:])
    adaln_mean = adaln.mean(1)                                        # (B, 6, D)
    for block, cond, gb in zip(self.blocks, self.cond, films):
      if gb is not None:
        x = x * (1 + gb[0]) + gb[1]
      if cond == "frame":
        a, seg = adaln_frame, pack.frame
      else:
        a, seg = adaln_mean, pack.b
      extra = self._extra(mask, geo, block)
      if self.checkpoint_activations and torch.is_grad_enabled():
        x = torch.utils.checkpoint.checkpoint(block.forward_packed, x, pack, cos_r, sin_r, a, seg, *extra, use_reentrant=False,
                                              **ik)
      else:
        x = block.forward_packed(x, pack, cos_r, sin_r, a, seg, *extra, **ik)
    return x


READOUTS = ("linear", "slice")
IN_PROJS = ("shared", "split")
MASK_ATTN_MODES = ("none", "qk", "qkv")
MASK_ATTN_DEFAULTS = dict(mode="none", dim=256, hidden=256)   # diffusion.mask_attn: what a config without the key means


def normalize_mask_attn(m):
  """diffusion.mask_attn (None or missing keys: the defaults, off) -> {"mode": none | qk | qkv, "dim": int, "hidden": int}."""
  m = {**MASK_ATTN_DEFAULTS, **dict(m or {})}
  unknown = sorted(set(m) - set(MASK_ATTN_DEFAULTS))
  if unknown:
    raise ValueError(f"diffusion.mask_attn: unknown keys {unknown}")
  if m["mode"] not in MASK_ATTN_MODES:
    raise ValueError(f"diffusion.mask_attn.mode must be one of {MASK_ATTN_MODES}, got {m['mode']!r}")
  if int(m["dim"]) < 1 or int(m["hidden"]) < 1:
    raise ValueError(f"diffusion.mask_attn.dim / hidden must be >= 1, got {m['dim']} / {m['hidden']}")
  return {"mode": str(m["mode"]), "dim": int(m["dim"]), "hidden": int(m["hidden"])}


class DiffusionHead(nn.Module):
  """(image features (B, L, P, D), the network's noisy x (B, L, C, H, W), t (B, L)) -> x0_hat (B, L, C, H, W).
  Token = [normalized features | the patch's raw noisy values | zero pad]: nothing is squeezed through a projection -- unless dim is
  set below that width (diffusion.dim): then a learned Linear maps the token to dim (DiT's patch embedding), a smaller trunk."""

  def __init__(self, feature_dim, num_layers, channels=CHANNELS, patch_size=14, dim=None, num_blocks=3, mlp_ratio=4.0,
               layer_scale_init=1e-4, t_embed_channels=256, img_token_scale=0.3, checkpoint_activations=False, cond_null="zeros",
               readout="linear", in_proj="shared", in_proj_image_dim=None, attention="frame_ray_global", film="frame",
               colour_separate=False, mask_attn=None, geo_desc=None, image_cond="concat", image_layers=None):
    """image_cond (diffusion.image_cond): concat (the default: the features in every token, as below) | kv (the token is the noisy
    values only, `in_proj_noise` Linear(C patch^2, dim) to the full width -- in_proj / in_proj_image_dim not read; the features
    of the layers image_layers (None: all) concatenated per image patch are P image tokens per sample, appended to every block's
    attention as keys / values only via the block's own img_kv (DiTBlock.add_image_kv; built last, on a forked CPU RNG); needs
    attention=global, a projected width, readout linear, no geo_desc).
    cond_null (diffusion.cond_dropout.null): what a dropped sample's image tokens become -- zeros (the z-scored features' mean;
    no parameter) | learned (a learned (feature_dim,) vector, zero-initialized: the parameter `null_cond` exists only then).
    readout (diffusion.readout): linear (the zero-initialized output projection `out`) | slice (no output layer: x0_hat IS the
    trunk's final residual stream at the token's noisy-value channels -- the stream starts as the token itself, so a fresh model
    returns its input x_net there; needs the lossless width, no in_proj).
    in_proj (diffusion.in_proj), below the lossless width: shared (one Linear maps the whole token [features | noisy values] to dim)
    | split (two: the image features to in_proj_image_dim, the noisy values to dim - in_proj_image_dim, concatenated -- the two
    kinds of information enter the stream in separate channels, and the noisy values get an explicit share of the width).
    film (diffusion.film): DiTTrunk's. colour_separate (diffusion.colour_noise.mode separate): the timestep is a pair (t_g, t_c) per
    (sample, layer) -- t (B, L, 2) -- and the time MLP's input is the two sinusoidal embeddings concatenated (2 * t_embed_channels
    wide); joint (False): one t (B, L), one embedding, the parameters as before (old checkpoints load).
    mask_attn (diffusion.mask_attn, normalize_mask_attn's keys; None: off): each token's validity -- the patch_size^2 hit bits of its
    patch, in the (py px) order of its noisy values -- embedded by a shared MLP `mask_embed` (Linear(patch_size^2, hidden) -> GELU ->
    Linear(hidden, dim)), and added to every trunk block's q, k (qk) or q, k, v (qkv) through the block's zero-initialized
    mask_proj (DiTBlock): a fresh model computes exactly what one without it does. Built last, on a forked CPU RNG, so the other
    parameters' init (and the random stream after the head) is the one without it; forward then needs `hit`. none: no
    parameter (old checkpoints load).
    geo_desc (diffusion.geo_desc, geo_desc.normalize_geo_desc's keys; None / disabled: off, no parameter): every trunk block gets a
    GeoProj (geo_desc.dim extra q / k channels per head from the token's descriptor, after RoPE, outside the QK-norm, values
    unchanged; zero-initialized q side), built last on a forked CPU RNG; forward then needs `geo` (B, L, P, GEO_DIM)."""
    super().__init__()
    if cond_null not in COND_NULLS:
      raise ValueError(f"cond_null must be one of {COND_NULLS}, got {cond_null!r}")
    if cond_null == "learned":
      self.null_cond = nn.Parameter(torch.zeros(feature_dim))
    self.patch_size, self.channels, self.img_token_scale, self.t_embed_channels = patch_size, channels, img_token_scale, t_embed_channels
    self.noise_dim = channels * patch_size ** 2
    in_dim = feature_dim + self.noise_dim
    self.dim = dim or int(math.ceil(in_dim / 64) * 64)
    if self.dim % 64:
      raise ValueError(f"diffusion.dim={self.dim} must be a multiple of 64")
    if in_proj not in IN_PROJS:
      raise ValueError(f"in_proj must be one of {IN_PROJS}, got {in_proj!r}")
    self.projected = self.dim < in_dim   # below the lossless width: the token is projected to dim
    if image_cond not in IMAGE_CONDS:
      raise ValueError(f"image_cond must be one of {IMAGE_CONDS}, got {image_cond!r}")
    self.image_cond = image_cond
    if image_cond == "kv":
      if not self.projected or attention != "global" or readout != "linear" or geo_desc_mod.normalize_geo_desc(geo_desc)["enabled"]:
        raise ValueError(f"image_cond kv: needs a projected width (diffusion.dim below {in_dim}), attention=global, readout=linear "
                         f"and no geo_desc; got dim={self.dim}, attention={attention!r}, readout={readout!r}")
      in_proj = "kv"
    self.in_proj = nn.Linear(in_dim, self.dim) if self.projected and in_proj == "shared" else None
    if image_cond == "kv":
      self.in_proj_noise = nn.Linear(self.noise_dim, self.dim)
    elif self.projected and in_proj == "split":
      if in_proj_image_dim is None or not 0 < int(in_proj_image_dim) < self.dim:
        raise ValueError(f"in_proj=split needs 0 < in_proj_image_dim < dim={self.dim}, got {in_proj_image_dim!r}")
      self.in_proj_image = nn.Linear(feature_dim, int(in_proj_image_dim))
      self.in_proj_noise = nn.Linear(self.noise_dim, self.dim - int(in_proj_image_dim))
    elif in_proj == "split":
      raise ValueError(f"in_proj=split needs a projected token (diffusion.dim below the lossless {in_dim}), got dim={self.dim}")
    self.pad = 0 if self.projected else self.dim - in_dim
    self.colour_separate = bool(colour_separate)
    t_in = 2 * t_embed_channels if self.colour_separate else t_embed_channels
    self.time_embed = nn.Sequential(nn.Linear(t_in, self.dim), nn.SiLU(), nn.Linear(self.dim, self.dim))
    self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(self.dim, 6 * self.dim))
    self.trunk = DiTTrunk(self.dim, num_layers, num_blocks, self.dim // 64, mlp_ratio, layer_scale_init, checkpoint_activations,
                          attention, film)
    if readout not in READOUTS:
      raise ValueError(f"readout must be one of {READOUTS}, got {readout!r}")
    self.readout = readout
    if readout == "slice":
      if self.projected:
        raise ValueError(f"readout=slice needs the lossless token width (diffusion.dim null or >= {in_dim}), got dim={self.dim}")
      self.feature_dim = feature_dim   # the noisy values sit at channels [feature_dim, feature_dim + noise_dim) of the stream
    else:
      self.out = nn.Linear(self.dim, self.noise_dim)
      nn.init.zeros_(self.out.weight)
      nn.init.zeros_(self.out.bias)
    ma = normalize_mask_attn(mask_attn)
    self.mask_attn = ma["mode"]
    if self.mask_attn != "none":
      with torch.random.fork_rng(devices=[]):
        self.mask_embed = nn.Sequential(nn.Linear(patch_size ** 2, ma["hidden"]), nn.GELU(), nn.Linear(ma["hidden"], ma["dim"]))
        self.trunk.add_mask_attn(self.mask_attn, ma["dim"])
    gd = geo_desc_mod.normalize_geo_desc(geo_desc)
    self.geo_desc = gd["enabled"]
    if self.geo_desc:
      with torch.random.fork_rng(devices=[]):
        if gd["kind"] == "pointnet":   # the learned descriptor (geo_desc.PointNetDesc), shared by every block
          self.geo_net = geo_desc_mod.PointNetDesc()
        qk, res = geo_desc_mod.injects(gd)
        self.trunk.add_geo_desc(geo_desc_mod.kind_dim(gd["kind"]), gd["dim"], gd["heads"], gd.get("mode", "concat"),
                                gd.get("blocks", "all"), qk, res)
    if image_cond == "kv":
      self.image_layers = tuple(range(num_layers)) if image_layers is None else tuple(int(i) for i in image_layers)
      with torch.random.fork_rng(devices=[]):
        for block in self.trunk.blocks:
          block.add_image_kv(len(self.image_layers) * feature_dim)

  def _read(self, h):
    """The trunk's output (..., dim) -> the x0 prediction (..., noise_dim)."""
    if self.readout == "slice":
      return h[..., self.feature_dim:self.feature_dim + self.noise_dim]
    return self.out(h)

  def adaln(self, t):
    """t: (B, L) in [0, 1] -> (B, L, 6, D), in fp32 (WT computes the time embedding outside autocast). colour_separate: t (B, L, 2)
    = (t_g, t_c), or (B, L) = both at t (t_c = t_g: the probe, the shared-t validations, staged sampling)."""
    if self.colour_separate:
      if t.dim() == 2:
        t = torch.stack([t, t], dim=-1)
      b, l, _ = t.shape
      with torch.autocast(device_type=t.device.type, enabled=False):
        emb = torch.cat([sinusoidal_embedding(t[..., 0].reshape(-1) * 1000.0, self.t_embed_channels),
                         sinusoidal_embedding(t[..., 1].reshape(-1) * 1000.0, self.t_embed_channels)], dim=-1)
        return self.time_proj(self.time_embed(emb)).reshape(b, l, 6, self.dim)
    b, l = t.shape
    with torch.autocast(device_type=t.device.type, enabled=False):
      emb = self.time_embed(sinusoidal_embedding(t.reshape(-1) * 1000.0, self.t_embed_channels))
      return self.time_proj(emb).reshape(b, l, 6, self.dim)

  def forward(self, feats, x_net, t, pack=None, uncond=None, hit=None, geo=None):
    """geo (B, L, P, GEO_DIM): the tokens' geometry descriptors (diffusion.geo_desc: required; otherwise not accepted).
    pack: a PackIndex (diffusion.token_drop): the trunk and the output projection run on its kept tokens only, and the
    prediction is 0 at the dropped ones (fully empty patches: nothing reads them). None: every token (the dense path).
    uncond: (B,) bool, the samples whose image condition is replaced by the null (diffusion.cond_dropout): every token of the sample
    (all layers, all patches) gets the null instead of its z-scored, img_token_scale-scaled features; None: no sample (the call
    exactly as before). hit (B, L, H, W): the validity mask, read by mask_attn only (needed then; the null condition keeps it: it
    is not the image)."""
    if (geo is None) == self.geo_desc:
      raise ValueError(f"DiffusionHead: geo_desc {'on: needs' if self.geo_desc else 'off: takes no'} geo descriptors (forward's geo)")
    b, l, p, _ = feats.shape
    feats = (feats - feats.mean((1, 2, 3), keepdim=True)) / (feats.var((1, 2, 3), keepdim=True, unbiased=False) + 1e-6).sqrt()
    if uncond is not None:   # after the per-sample z-score and the scale (a null before them would be renormalized), before packing
      null = self.null_cond.to(feats.dtype) if hasattr(self, "null_cond") else feats.new_zeros(())
      feats = torch.where(uncond.to(feats.device).bool()[:, None, None, None], null, feats * self.img_token_scale)
    patches = rearrange(x_net, "b l c (h py) (w px) -> b l (h w) (c py px)", py=self.patch_size, px=self.patch_size)
    if pack is not None and pack.T == 0:   # nothing kept (no valid slot in the batch): no output is read, the dense path keeps the
      pack = None                          # graph (a loss of 0 with zero gradients) without an empty attention
    mask = None
    if self.mask_attn != "none":
      if hit is None:
        raise ValueError("DiffusionHead: mask_attn needs the hit mask (forward's hit)")
      mask = rearrange(hit.to(device=x_net.device, dtype=torch.float32), "b l (h py) (w px) -> b l (h w) (py px)",
                       py=self.patch_size, px=self.patch_size)
    if geo is not None:   # (kind pointnet: the learned descriptor of the kept tokens, unless already embedded; packed: their rows)
      geo = geo_desc_mod.head_rows(self, geo, pack).to(device=x_net.device, dtype=torch.float32)
    img = None
    if self.image_cond == "kv":   # the image tokens (B, P, F'): every patch, not packed
      img = image_rows(feats if uncond is not None else feats * self.img_token_scale, self.image_layers).reshape(b, p, -1)
    if pack is not None:   # the feature z-scoring above stays over all tokens; everything after it is per token
      feats, patches = pack.gather(feats), pack.gather(patches)
      mask = None if mask is None else pack.gather(mask)
    if mask is not None:
      mask = self.mask_embed(mask)                                     # (B, L, P | T, mask_attn.dim)
    feats = feats if uncond is not None else feats * self.img_token_scale
    if img is not None:   # image_cond kv: the noisy values only
      tokens = self.in_proj_noise(patches.to(feats.dtype))
    elif hasattr(self, "in_proj_image"):   # in_proj split: each part projected on its own
      tokens = torch.cat([self.in_proj_image(feats), self.in_proj_noise(patches.to(feats.dtype))], dim=-1)
    else:
      tokens = torch.cat([feats, patches.to(feats.dtype)], dim=-1)
    if self.in_proj is not None:
      tokens = self.in_proj(tokens)
    elif self.pad:
      tokens = F.pad(tokens, (0, self.pad))
    extra = DiTTrunk._extra(mask, geo)   # (no mask, no geo: the trunk's calls as before)
    ik = {} if img is None else {"img": img}
    if pack is None:
      out = self._read(self.trunk(tokens, self.adaln(t), *extra, **ik))
    else:
      out = pack.scatter(self._read(self.trunk.forward_packed(tokens, self.adaln(t), pack, *extra, **ik)))
    grid = int(round(p ** 0.5))
    return rearrange(out, "b l (h w) (c py px) -> b l c (h py) (w px)", h=grid, w=grid, py=self.patch_size, px=self.patch_size)


# ---------------------------------------------------------------------------
# split branches (diffusion.split_branches): one transformer per channel group, joint attention
# ---------------------------------------------------------------------------

# the branches and their x0 channels, in the order of a branch's patch values (c py px) and of its readout; three branches also
# predict the opacity (channel 0), the rotation branch only the quaternion. Every branch has 4 channels.
_O = X0_SLICES["opacity"].start
SPLIT_BRANCHES = (
  ("offset", tuple(range(X0_SLICES["offset"].start, X0_SLICES["offset"].stop)) + (_O,)),
  ("colour", tuple(range(X0_SLICES["sh_dc"].start, X0_SLICES["sh_dc"].stop)) + (_O,)),
  ("scale", tuple(range(X0_SLICES["scale"].start, X0_SLICES["scale"].stop)) + (_O,)),
  ("rotation", tuple(range(X0_SLICES["rotation"].start, X0_SLICES["rotation"].stop))),
)
SPLIT_INDEX = tuple(c for _, chans in SPLIT_BRANCHES for c in chans)   # (16,): the branch outputs' x0 channels, concatenated
SPLIT_BRANCH_CHANNELS = 4
# diffusion.split_branches.opacity_in: the branches that predict the opacity (the default: all three of SPLIT_BRANCHES' opacity
# branches, their mean the merged opacity); a branch without it has 3 channels (its input / readout slot 4 zero-padded / dropped)
SPLIT_OPACITY_BRANCHES = tuple(n for n, chans in SPLIT_BRANCHES if _O in chans)   # ("offset", "colour", "scale")
SPLIT_DEFAULTS = dict(enabled=False, dim=1024, num_blocks=9, image_dim=256,   # diffusion.split_branches without the key: off
                      mid="none", in_blocks=4, mid_blocks=12, mid_dim=None, out_blocks=2, attn_pattern="joint",
                      opacity_in=SPLIT_OPACITY_BRANCHES, opacity_loss_weight=1.0)


def normalize_opacity_in(spec):
  """diffusion.split_branches.opacity_in (None: the default, every opacity branch) -> a tuple in SPLIT_BRANCHES' order: a
  non-empty subset of SPLIT_OPACITY_BRANCHES without repeats."""
  if spec is None:
    return SPLIT_OPACITY_BRANCHES
  names = [spec] if isinstance(spec, str) else [str(n) for n in spec]
  if not names or len(set(names)) != len(names) or set(names) - set(SPLIT_OPACITY_BRANCHES):
    raise ValueError(f"diffusion.split_branches.opacity_in: a non-empty subset of {list(SPLIT_OPACITY_BRANCHES)} without repeats, "
                     f"got {spec!r}")
  return tuple(n for n in SPLIT_OPACITY_BRANCHES if n in names)


def split_layout(opacity_in=SPLIT_OPACITY_BRANCHES):
  """The split head's channel layout for opacity_in (normalized): (index, pad, opacity_names). index: the branch outputs' x0
  channels, concatenated (SPLIT_INDEX for the default; 14 for opacity_in of one branch); pad (len(index),): each branch output's
  place among the K * SPLIT_BRANCH_CHANNELS padded patch slots; opacity_names: the opacity predictions' branches, in index order."""
  index, pad, names = [], [], []
  for k, (name, chans) in enumerate(SPLIT_BRANCHES):
    chans = tuple(c for c in chans if c != _O or name in opacity_in)
    for i, c in enumerate(chans):
      index.append(c)
      pad.append(k * SPLIT_BRANCH_CHANNELS + i)
      if c == _O:
        names.append(name)
  return tuple(index), tuple(pad), tuple(names)
SPLIT_MIDS = ("none", "shared", "merged")
# the branch blocks' attention kinds: joint = one softmax over every branch's kept tokens of the sample (K^2 N^2 pairs); branch = each
# branch's tokens over that branch's tokens only (K N^2); patch = the K branch tokens of one kept patch over each other (K^2 per patch)
SPLIT_ATTNS = ("joint", "branch", "patch")
SPLIT_ATTN_PRESETS = {"joint": ("joint",), "alt": ("joint", "branch", "branch"), "fact": ("joint", "branch", "patch")}


def split_attn_pattern(spec, n):
  """diffusion.split_branches.attn_pattern -> the n branch blocks' attention kinds (a list): a preset name (SPLIT_ATTN_PRESETS, the
  block at i gets the preset's i % len) or a list of n kinds (SPLIT_ATTNS); None = joint everywhere."""
  if spec is None or isinstance(spec, str):
    name = "joint" if spec is None else spec
    if name not in SPLIT_ATTN_PRESETS:
      raise ValueError(f"diffusion.split_branches.attn_pattern: a preset {sorted(SPLIT_ATTN_PRESETS)} or a list, got {spec!r}")
    pre = SPLIT_ATTN_PRESETS[name]
    return [pre[i % len(pre)] for i in range(n)]
  out = [str(a) for a in spec]
  if len(out) != n or any(a not in SPLIT_ATTNS for a in out):
    raise ValueError(f"diffusion.split_branches.attn_pattern: needs {n} kinds of {SPLIT_ATTNS} (one per branch block), got {out}")
  return out


def normalize_split_branches(s):
  """diffusion.split_branches (None or missing keys: the defaults, off) -> {"enabled", "dim", "num_blocks", "image_dim", "mid",
  "in_blocks", "mid_blocks", "mid_dim", "out_blocks", "attn_pattern", "opacity_in"} (attn_pattern: the branch blocks' kinds, a list;
  non-joint kinds only with mid none; opacity_in: normalize_opacity_in's tuple; opacity_loss_weight: the weight of each opacity
  branch output in the split x0 loss, whose divisor is then the sum of the channel weights: 1 = the plain mean over the branch
  outputs; opacity_in [colour] + 3 = the default's form, (13 channels + 3 x the opacity) / 16). mid none: num_blocks branch blocks (in / mid / out_blocks, mid_dim not
  read); shared | merged: in_blocks branch blocks -> mid_blocks middle blocks -> out_blocks branch blocks (num_blocks not read);
  mid_dim: the middle's width (shared: null = dim, must equal it; merged: needed)."""
  s = {**SPLIT_DEFAULTS, **dict(s or {})}
  unknown = sorted(set(s) - set(SPLIT_DEFAULTS))
  if unknown:
    raise ValueError(f"diffusion.split_branches: unknown keys {unknown}")
  out = {"enabled": bool(s["enabled"]), "dim": int(s["dim"]), "num_blocks": int(s["num_blocks"]), "image_dim": int(s["image_dim"]),
         "mid": str(s["mid"]), "in_blocks": int(s["in_blocks"]), "mid_blocks": int(s["mid_blocks"]),
         "mid_dim": None if s["mid_dim"] is None else int(s["mid_dim"]), "out_blocks": int(s["out_blocks"])}
  if out["dim"] % 64 or out["dim"] < 64:
    raise ValueError(f"diffusion.split_branches.dim must be a positive multiple of 64 (heads of 64), got {out['dim']}")
  if not 0 < out["image_dim"] < out["dim"] or out["num_blocks"] < 1:
    raise ValueError(f"diffusion.split_branches: needs 0 < image_dim < dim and num_blocks >= 1, got {out}")
  if out["mid"] not in SPLIT_MIDS:
    raise ValueError(f"diffusion.split_branches.mid must be one of {SPLIT_MIDS}, got {out['mid']!r}")
  if out["mid"] != "none":
    if out["mid"] == "shared":
      out["mid_dim"] = out["dim"] if out["mid_dim"] is None else out["mid_dim"]
      if out["mid_dim"] != out["dim"]:
        raise ValueError(f"diffusion.split_branches.mid=shared: mid_dim must be dim ({out['dim']}), got {out['mid_dim']}")
    if out["mid_dim"] is None or out["mid_dim"] % 64 or out["mid_dim"] < 64:
      raise ValueError(f"diffusion.split_branches.mid={out['mid']}: mid_dim must be a positive multiple of 64, got {out['mid_dim']}")
    if out["in_blocks"] < 0 or out["out_blocks"] < 0 or out["mid_blocks"] < 1:
      raise ValueError(f"diffusion.split_branches: needs in_blocks, out_blocks >= 0 and mid_blocks >= 1, got {out}")
  n_branch = out["num_blocks"] if out["mid"] == "none" else out["in_blocks"] + out["out_blocks"]
  spec = s["attn_pattern"]
  out["attn_pattern"] = split_attn_pattern(spec if spec is None or isinstance(spec, str) else list(spec), n_branch)
  if out["mid"] != "none" and set(out["attn_pattern"]) - {"joint"}:
    raise ValueError(f"diffusion.split_branches.attn_pattern: non-joint kinds only with mid none, got {out['attn_pattern']}")
  spec = s["opacity_in"]
  out["opacity_in"] = normalize_opacity_in(spec if spec is None or isinstance(spec, str) else list(spec))
  out["opacity_loss_weight"] = float(s["opacity_loss_weight"])
  if not out["opacity_loss_weight"] > 0:
    raise ValueError(f"diffusion.split_branches.opacity_loss_weight must be > 0, got {out['opacity_loss_weight']}")
  return out


def _linear_init(k, fan_in, fan_out, bias=True):
  """K stacked nn.Linear(fan_in, fan_out) weights (K, fan_in, fan_out) (and biases (K, fan_out)) with nn.Linear's default init."""
  bound = 1.0 / math.sqrt(fan_in)
  w = nn.Parameter(torch.empty(k, fan_in, fan_out).uniform_(-bound, bound))
  return (w, nn.Parameter(torch.empty(k, fan_out).uniform_(-bound, bound))) if bias else w


def _bmm(x, w, b=None):
  """x (K, T, in) @ w (K, in, out) (+ b (K, out)) -> (K, T, out): one batched matmul for all branches."""
  return torch.bmm(x, w) if b is None else torch.baddbmm(b[:, None, :], x, w)   # (autocast casts all three)


def _ln(x, w, b, eps=1e-5):
  """LayerNorm over the last dim with per-branch affine w, b (K, D) (x (K, ..., D))."""
  shape = (w.shape[0],) + (1,) * (x.dim() - 2) + (w.shape[1],)
  return F.layer_norm(x, (x.shape[-1],), eps=eps) * w.reshape(shape) + b.reshape(shape)


class SplitBlock(nn.Module):
  """K DiTBlocks (global attention) side by side, stacked parameters (K, ...): each branch its own AdaLN modulation, norms,
  qkv (no bias), QK-norm, out-proj, MLP and LayerScales. attn joint: the attention is ONE softmax over the union of all branches'
  tokens of a sample (MMDiT's joint attention); branch: each branch's tokens attend to that branch's tokens of the sample only;
  patch: the K branch tokens of one kept patch attend to each other only (an explicit K x K softmax). Same init as DiTBlock's per
  branch."""

  def __init__(self, k, dim, num_heads, mlp_ratio=4.0, layer_scale_init=1e-4, attn="joint"):
    super().__init__()
    if dim % num_heads or (dim // num_heads) % 4:
      raise ValueError(f"dim={dim} must split into num_heads={num_heads} heads of a multiple-of-4 size (2D RoPE)")
    if attn not in SPLIT_ATTNS:
      raise ValueError(f"attn must be one of {SPLIT_ATTNS}, got {attn!r}")
    self.k, self.num_heads, self.attn = k, num_heads, attn   # (attn: no parameter, the state dict is the same for every kind)
    hd, hid = dim // num_heads, int(dim * mlp_ratio)
    self.norm1_w, self.norm1_b = nn.Parameter(torch.ones(k, dim)), nn.Parameter(torch.zeros(k, dim))
    self.qkv_w = _linear_init(k, dim, 3 * dim, bias=False)
    self.q_norm_w, self.q_norm_b = nn.Parameter(torch.ones(k, hd)), nn.Parameter(torch.zeros(k, hd))
    self.k_norm_w, self.k_norm_b = nn.Parameter(torch.ones(k, hd)), nn.Parameter(torch.zeros(k, hd))
    self.proj_w, self.proj_b = _linear_init(k, dim, dim)
    self.ls1 = nn.Parameter(layer_scale_init * torch.ones(k, dim))
    self.norm2_w, self.norm2_b = nn.Parameter(torch.ones(k, dim)), nn.Parameter(torch.zeros(k, dim))
    self.fc1_w, self.fc1_b = _linear_init(k, dim, hid)
    self.fc2_w, self.fc2_b = _linear_init(k, hid, dim)
    self.ls2 = nn.Parameter(layer_scale_init * torch.ones(k, dim))
    self.modulation = nn.Parameter(torch.randn(k, 6, dim) / dim ** 0.5)

  def add_geo_desc(self, geo_dim, dim, heads, mode="concat"):
    """diffusion.geo_desc: per branch GeoProj's maps, stacked (K, ...): geo_q_w (K, G, heads dim) and geo_q_b zero-initialized,
    geo_k_w nn.Linear's default init, no bias (see GeoProj; mode add: zero too). Called last (the other parameters' init unchanged)."""
    self.geo_dim, self.geo_ch, self.geo_heads, self.geo_mode = geo_dim, dim, min(self.num_heads, heads), mode
    self.geo_q_w = nn.Parameter(torch.zeros(self.k, geo_dim, self.geo_heads * dim))
    self.geo_q_b = nn.Parameter(torch.zeros(self.k, self.geo_heads * dim))
    self.geo_k_w = _linear_init(self.k, geo_dim, self.geo_heads * dim, bias=False)
    if mode == "add":
      with torch.no_grad():
        self.geo_k_w.zero_()

  def add_geo_res(self, geo_dim):
    """diffusion.geo_desc inject residual / both: per branch a zero-initialized Linear(G, D) with bias, stacked (K, G, D) / (K, D),
    added to the rows before the block's norm (forward). Zeros: no random stream used."""
    d = self.norm1_w.shape[1]
    self.geo_res_w = nn.Parameter(torch.zeros(self.k, geo_dim, d))
    self.geo_res_b = nn.Parameter(torch.zeros(self.k, d))

  def add_image_kv(self, image_dim):
    """diffusion.image_cond kv: the block's image K / V projection, ONE for all its K branches (the image tokens are shared by
    the joint attention): img_kv_w (image_dim, 2 D), img_kv_b (2 D) (nn.Linear's default init), and the image keys' QK-norm
    (a LayerNorm over the head dim like the grid keys', its own affine img_k_norm_w / _b: the grid k_norm is per branch)."""
    d = self.norm1_w.shape[1]
    hd = d // self.num_heads
    w, b = _linear_init(1, image_dim, 2 * d)
    self.img_kv_w, self.img_kv_b = nn.Parameter(w[0].detach()), nn.Parameter(b[0].detach())
    self.img_k_norm_w, self.img_k_norm_b = nn.Parameter(torch.ones(hd)), nn.Parameter(torch.zeros(hd))

  def image_kv(self, f, cos_i, sin_i):
    """f (B P, image_dim) image tokens -> k, v (B P, heads, hd): the projection, the QK-norm and RoPE at the image patch's
    (row, col) (cos_i (B P, hd)) on k; v as projected. Never a query, never updated: the same for every block call."""
    d = self.norm1_w.shape[1]
    k, v = F.linear(f, self.img_kv_w.t(), self.img_kv_b).reshape(f.shape[0], 2, self.num_heads, d // self.num_heads).unbind(1)
    k = F.layer_norm(k, (k.shape[-1],)) * self.img_k_norm_w + self.img_k_norm_b
    return apply_rope(k, cos_i, sin_i), v

  @property
  def has_geo(self):
    """The block reads the descriptors (q / k channels and / or the residual map)."""
    return hasattr(self, "geo_ch") or hasattr(self, "geo_res_w")

  def geo_qk(self, g):
    """g (T, G) the rows' descriptors (every branch's row of a patch shares its patch's) -> (qg, kg), each (K, T, heads, dim)."""
    kk, t = self.k, g.shape[0]
    gk = g.float()[None].expand(kk, -1, -1)
    with torch.autocast(device_type=g.device.type, enabled=False):
      qg = _bmm(gk, self.geo_q_w, self.geo_q_b).reshape(kk, t, self.geo_heads, self.geo_ch)
      kg = _bmm(gk, self.geo_k_w).reshape(kk, t, self.geo_heads, self.geo_ch)
    if self.geo_heads < self.num_heads:
      qg, kg = (F.pad(z, (0, 0, 0, self.num_heads - self.geo_heads)) for z in (qg, kg))
    return qg, kg

  def qkv(self, h, cos_r, sin_r):
    """h (K, T, D) -> q, k, v (K, T, heads, hd): the projection, the QK-norm, RoPE at the rows' patch positions (cos_r (T, hd))."""
    kk, t, d = h.shape
    q, k, v = _bmm(h, self.qkv_w).reshape(kk, t, 3, self.num_heads, d // self.num_heads).unbind(2)
    q, k = _ln(q, self.q_norm_w, self.q_norm_b), _ln(k, self.k_norm_w, self.k_norm_b)
    return apply_rope(q, cos_r, sin_r), apply_rope(k, cos_r, sin_r), v

  def forward(self, x, cos_r, sin_r, adaln, seg, cu, max_len, geo=None, img=None):
    """img (diffusion.image_cond kv; attn joint only): (f (B P, image_dim) the image tokens, cos_i / sin_i (B P, hd) their RoPE,
    an ImageKV of this block's row space): the image K / V (image_kv) appended to every segment's keys / values (one softmax over
    the segment's grid keys and its sample's image keys); None: the attention as before.
    geo (diffusion.geo_desc): the rows' descriptors (T, G), appended to q / k after RoPE (geo_qk, geo_augment), or None.
    x (K, T, D) packed rows (PackIndex order); adaln (K, N, 6, D), seg (T,): row i of branch j is modulated by adaln[j, seg[i]];
    cu / max_len: the samples' segments of the JOINT row order (K * PackIndex.cu_global): row i of branch j is joint row K i + j,
    so a sample's K * T_b rows are contiguous. attn branch: cu / max_len are the (branch, sample) segments of the BRANCH-MAJOR
    rows (row i of branch j is row j T + i; SplitBranchHead.forward's cu_branch); patch: cu / max_len not read."""
    kk, t, d = x.shape
    if geo is not None and hasattr(self, "geo_res_w"):   # inject residual / both: before the norm
      x = x + _bmm(geo.float()[None].expand(kk, -1, -1), self.geo_res_w, self.geo_res_b).to(x.dtype)
    if not hasattr(self, "geo_ch"):   # (no q / k channels)
      geo = None
    mod = self.modulation[:, None] + adaln.float()                                           # (K, N, 6, D)
    row = lambda i: mod[:, :, i][:, seg]                                                     # (K, T, D)
    h = (_ln(x, self.norm1_w, self.norm1_b).float() * (1 + row(1)) + row(0)).to(x.dtype)
    q, k, v = self.qkv(h, cos_r, sin_r)
    hd = d // self.num_heads
    qg = kg = None
    if geo is not None:   # the geometry channels, (K, T, heads, dim) each, put through the joint / flat reshapes as q / k
      qg, kg = self.geo_qk(geo)
      if self.attn == "patch":   # (the explicit softmax: no padding)
        q, k = geo_channels(q, k, qg, kg, self.geo_mode)
    attend = lambda q, k, v, qg, kg: (segment_attention(q, k, v, cu, max_len) if qg is None else
                                      geo_segment_attention(q, k, v, qg, kg, cu, max_len, self.geo_heads, self.geo_mode))
    if img is not None:
      if self.attn != "joint" or qg is not None:
        raise ValueError(f"SplitBlock: image_cond kv needs attn joint and no geo_desc channels, got attn={self.attn!r}")
      f, cos_i, sin_i, lay = img
      ki, vi = self.image_kv(f, cos_i, sin_i)
      joint = lambda z: z.transpose(0, 1).reshape(t * kk, *z.shape[2:])
      out = segment_attention(joint(q), lay.gather(joint(k), ki), lay.gather(joint(v), vi), cu, max_len, cu_k=lay.cu_k,
                              max_k=lay.max_k)
      out = out.reshape(t, kk, d).transpose(0, 1)
    elif self.attn == "joint":
      joint = lambda z: None if z is None else z.transpose(0, 1).reshape(t * kk, *z.shape[2:])   # (K, T, ...) -> (T K, ...)
      out = attend(joint(q), joint(k), joint(v), joint(qg), joint(kg))                       # (T K, heads, hd)
      out = out.reshape(t, kk, d).transpose(0, 1)                                            # back to (K, T, D)
    elif self.attn == "branch":
      flat = lambda z: None if z is None else z.reshape(kk * t, *z.shape[2:])                # (K, T, ...) -> (K T, ...): no copy
      out = attend(flat(q), flat(k), flat(v), flat(qg), flat(kg)).reshape(kk, t, d)
    else:   # patch: K tokens per segment, every one kept (the branches share the kept tokens): no mask
      att = torch.einsum("kthd,jthd->thkj", q, k) * hd ** -0.5
      out = torch.einsum("thkj,jthd->kthd", att.softmax(-1).to(v.dtype), v).reshape(kk, t, d)
    x = x + (self.ls1[:, None] * _bmm(out.to(h.dtype), self.proj_w, self.proj_b) * row(2)).to(x.dtype)
    h = (_ln(x, self.norm2_w, self.norm2_b).float() * (1 + row(4)) + row(3)).to(x.dtype)
    m = _bmm(F.gelu(_bmm(h, self.fc1_w, self.fc1_b)), self.fc2_w, self.fc2_b)
    return x + (self.ls2[:, None] * m * row(5)).to(x.dtype)


class SplitBranchHead(nn.Module):
  """diffusion.split_branches: DiffusionHead's interface ((image features (B, L, P, F), the network's noisy x (B, L, 14, H, W), t (B, L))
  -> x0_hat (B, L, 14, H, W)), the 14 channels split over K = 4 branches (SPLIT_BRANCHES: offset + opacity, colour + opacity,
  scale + opacity, rotation), each its own transformer of width `dim` (heads of 64) and `num_blocks` blocks (MMDiT-style):
    input   the z-scored image features * img_token_scale -> its own Linear(F, image_dim) | its group's 4 x patch^2 noisy values ->
            its own Linear(4 patch^2, dim - image_dim), concatenated (DiffusionHead's in_proj split, the same 1/4 image share at the
            defaults), plus a learned branch embedding (dim,)
    blocks  SplitBlock: per branch its own AdaLN modulation / norms / qkv / out-proj / MLP; by default ONE joint global attention
            per block over every branch's tokens of the sample (the same kept tokens and the same 2D RoPE positions in every branch);
            attn_pattern (mid none): per block joint | branch (own branch's tokens only) | patch (the K tokens of one patch only),
            a preset (alt: joint branch branch, fact: joint branch patch, repeated) or a list
    time    one shared sinusoid -> MLP time_embed (as DiffusionHead's), per branch its own SiLU -> Linear(dim, 6 dim) time_proj
            (MMDiT: a shared conditioning vector, per-stream modulation); WT's rule per block position: the blocks at i % 3 == 0
            get the per-layer AdaLN and the per-layer FiLM (per branch its own layer_embed -> Linear -> GELU -> zero-init Linear),
            the others the layer mean -- DiTTrunk's attention=global, film=frame pattern
    readout per branch a zero-initialized Linear(dim, 4 patch^2) to its channels
  The merged prediction (forward's default) puts every branch's channels in place; the opacity is the MEAN of the three branches'
  normalized opacity predictions (normalized x0 is affine in the logit: the mean of the logits). forward(..., branches=True) also
  returns the branch outputs (B, L, 16, H, W) in SPLIT_INDEX's channel order (each opacity on its own, for the x0 loss).
  opacity_in (diffusion.split_branches.opacity_in; None: all three): the branches that predict the opacity. A branch without it has
  3 channels: the weights stay (K, 4 patch^2, ...) / (K, D, 4 patch^2) (the same parameters as the default), its input's 4th slot
  is zeros and its readout's 4th slot is dropped; the merged opacity is the mean over opacity_in's predictions (one: that one), the
  branch outputs (B, L, len(self.split_index), H, W) in self.split_index's order (14 channels for one opacity branch). A non-default
  opacity_in is in the state_dict (buffer "opacity_in_mask"): a checkpoint of another opacity_in is refused on load.
  Runs on packed rows always: pack None = every token kept (the dense case), one code path."""

  def __init__(self, feature_dim, num_layers, patch_size=14, dim=1024, num_blocks=9, image_dim=256, mlp_ratio=4.0,
               layer_scale_init=1e-4, t_embed_channels=256, img_token_scale=0.3, checkpoint_activations=False, cond_null="zeros",
               mid="none", in_blocks=4, mid_blocks=12, mid_dim=None, out_blocks=2, attn_pattern=None, opacity_in=None,
               geo_desc=None, image_cond="concat", image_layers=None):
    """image_cond (diffusion.image_cond): concat (the default: the image features projected into every grid token's input, as
    described above) | kv (the grid tokens' input is the noisy values only, Linear(4 patch^2, dim) + branch_embed, no in_image_*;
    the image features are a set of P image tokens per sample -- one per image patch, background included, the features of the
    layers image_layers (None: all num_layers) concatenated -- appended to EVERY attention (branch blocks and middle blocks) as
    extra keys / values only, through each block's own image K / V projection (SplitBlock.add_image_kv; QK-norm, 2D RoPE at the
    image patch's (row, col)): one softmax over the segment's grid keys and its sample's image keys. Image tokens are never
    queries, have no MLP and are never updated. Every branch block joint (attn_pattern), no geo_desc.
    geo_desc (diffusion.geo_desc; None / disabled: off, no parameter): every branch block and middle block gets the geometry
    channels (SplitBlock.add_geo_desc; every branch token of a patch, and its merged / shared middle token, shares the patch's
    descriptor), built last on a forked CPU RNG; forward then needs `geo`."""
    super().__init__()
    if mid not in SPLIT_MIDS:
      raise ValueError(f"mid must be one of {SPLIT_MIDS}, got {mid!r}")
    if cond_null not in COND_NULLS:
      raise ValueError(f"cond_null must be one of {COND_NULLS}, got {cond_null!r}")
    if cond_null == "learned":
      self.null_cond = nn.Parameter(torch.zeros(feature_dim))
    k = len(SPLIT_BRANCHES)
    self.k, self.dim, self.num_heads = k, int(dim), int(dim) // 64
    self.patch_size, self.channels, self.img_token_scale, self.t_embed_channels = patch_size, CHANNELS, img_token_scale, t_embed_channels
    self.checkpoint_activations = checkpoint_activations
    self.checkpoint_mid = True   # speedups.checkpoint_mid (set by GSDiffusionModel): False = the middle blocks never checkpointed
    self.noise_dim = SPLIT_BRANCH_CHANNELS * patch_size ** 2
    assert _O == 0 and sorted(set(SPLIT_INDEX)) == list(range(CHANNELS))
    self.opacity_in = normalize_opacity_in(opacity_in)
    self.split_index, pad, self.opacity_names = split_layout(self.opacity_in)  # the branch outputs' x0 channels (16 by default)
    self.padded = len(self.split_index) < k * SPLIT_BRANCH_CHANNELS
    # the K * 4 patch slots' x0 channels (CHANNELS: a zero channel appended to x_net, a 3-channel branch's 4th slot) and the branch
    # outputs' places among them
    slot = [CHANNELS] * (k * SPLIT_BRANCH_CHANNELS)
    for j, c in zip(pad, self.split_index):
      slot[j] = c
    self._branch_index = slot
    self._out_slots = list(pad)
    self._opacity_at = tuple(j for j, c in enumerate(self.split_index) if c == _O)             # its places among the branch outputs
    self._rest_at = tuple(self.split_index.index(c) for c in range(1, CHANNELS))               # channels 1..13's places
    if self.opacity_in != SPLIT_OPACITY_BRANCHES:   # (the default's state_dict unchanged)
      self.register_buffer("opacity_in_mask", self._opacity_mask(self.opacity_in))
    if image_cond not in IMAGE_CONDS:
      raise ValueError(f"image_cond must be one of {IMAGE_CONDS}, got {image_cond!r}")
    self.image_cond = image_cond
    if image_cond == "kv":   # the grid token: the noisy values only, to the full width
      self.in_noise_w, self.in_noise_b = _linear_init(k, self.noise_dim, self.dim)
    else:
      self.in_image_w, self.in_image_b = _linear_init(k, feature_dim, image_dim)
      self.in_noise_w, self.in_noise_b = _linear_init(k, self.noise_dim, self.dim - image_dim)
    self.branch_embed = nn.Parameter(0.02 * torch.randn(k, self.dim))
    self.time_embed = nn.Sequential(nn.Linear(t_embed_channels, self.dim), nn.SiLU(), nn.Linear(self.dim, self.dim))
    self.time_proj_w, self.time_proj_b = _linear_init(k, self.dim, 6 * self.dim)
    self.layer_embed = nn.Parameter(torch.randn(k, num_layers, self.dim))   # (nn.Embedding's N(0, 1) init)
    self.film1_w, self.film1_b = _linear_init(k, self.dim, self.dim)
    self.film2_w = nn.Parameter(torch.zeros(k, self.dim, 2 * self.dim))
    self.film2_b = nn.Parameter(torch.zeros(k, 2 * self.dim))
    self.mid = mid
    # the depth positions: [branch blocks 0 .. n_in) [middle] [branch blocks n_in ..); the conditioning role by the position in that
    # whole sequence (frame at i % 3 == 0: per-layer AdaLN, and the per-branch FiLM before a frame-position BRANCH block)
    n_branch = num_blocks if mid == "none" else in_blocks + out_blocks
    self.n_in = n_branch if mid == "none" else in_blocks
    n_mid = 0 if mid == "none" else mid_blocks
    roles = [DiTTrunk.MODES[i % 3] for i in range(n_branch + n_mid)]
    self.cond = roles[:self.n_in] + roles[self.n_in + n_mid:]   # the branch blocks' roles
    self.mid_cond = roles[self.n_in:self.n_in + n_mid]
    self.attn_pattern = split_attn_pattern(attn_pattern, n_branch)
    if mid != "none" and set(self.attn_pattern) - {"joint"}:
      raise ValueError(f"attn_pattern: non-joint kinds only with mid none, got {self.attn_pattern}")
    self.blocks = nn.ModuleList(SplitBlock(k, self.dim, self.num_heads, mlp_ratio, layer_scale_init, attn=a)
                                for a in self.attn_pattern)
    self.out_w = nn.Parameter(torch.zeros(k, self.dim, self.noise_dim))
    self.out_b = nn.Parameter(torch.zeros(k, self.noise_dim))
    self._rope = {}
    if mid != "none":   # (built last: mid none's parameters and their init are the plain split model's)
      self.mid_dim = int(mid_dim if mid_dim is not None else self.dim)
      if mid == "shared" and self.mid_dim != self.dim:
        raise ValueError(f"mid=shared needs mid_dim == dim ({self.dim}), got {self.mid_dim}")
      # one stack for every branch's tokens (K = 1 SplitBlocks: the same weights for all), its own AdaLN projection
      self.mid_blocks = nn.ModuleList(SplitBlock(1, self.mid_dim, self.mid_dim // 64, mlp_ratio, layer_scale_init)
                                      for _ in range(mid_blocks))
      self.mid_time_proj = nn.Linear(self.dim, 6 * self.mid_dim)
      if mid == "merged":   # a patch's K branch tokens -> one token, and back (residual, zero-init: the branch path intact at init)
        self.merge = nn.Linear(k * self.dim, self.mid_dim)
        self.unmerge_w = nn.Parameter(torch.zeros(k, self.mid_dim, self.dim))
        self.unmerge_b = nn.Parameter(torch.zeros(k, self.dim))
    gd = geo_desc_mod.normalize_geo_desc(geo_desc)
    self.geo_desc = gd["enabled"]
    if self.geo_desc:   # (last: every other parameter's init unchanged)
      heads = gd["heads"]
      with torch.random.fork_rng(devices=[]):
        if gd["kind"] == "pointnet":
          self.geo_net = geo_desc_mod.PointNetDesc()
        allb = list(self.blocks) + list(getattr(self, "mid_blocks", []))
        on = geo_desc_mod.geo_block_mask(gd.get("blocks", "all"), len(self.blocks), len(allb) - len(self.blocks))
        qk, res = geo_desc_mod.injects(gd)
        for block, o in zip(allb, on):
          if o and qk:
            block.add_geo_desc(geo_desc_mod.kind_dim(gd["kind"]), gd["dim"], block.num_heads if heads == "all" else int(heads),
                               gd.get("mode", "concat"))
          if o and res:
            block.add_geo_res(geo_desc_mod.kind_dim(gd["kind"]))
    if image_cond == "kv":   # (last: the blocks' own parameters and their init as without)
      if self.geo_desc or set(self.attn_pattern) != {"joint"}:
        raise ValueError(f"image_cond kv: needs every branch block joint and no geo_desc, got attn_pattern={self.attn_pattern}, "
                         f"geo_desc={self.geo_desc}")
      self.image_layers = tuple(range(num_layers)) if image_layers is None else tuple(int(i) for i in image_layers)
      for block in list(self.blocks) + list(getattr(self, "mid_blocks", [])):
        block.add_image_kv(len(self.image_layers) * feature_dim)

  def _rope_tables(self, grid, device):
    key = (grid, device)
    if key not in self._rope:
      cos, sin = rope_cos_sin(grid, self.dim // self.num_heads)
      self._rope[key] = (cos.to(device), sin.to(device))
    return self._rope[key]

  @staticmethod
  def _opacity_mask(opacity_in):
    return torch.tensor([n in opacity_in for n in SPLIT_OPACITY_BRANCHES], dtype=torch.uint8)

  def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
    """Refuses a state_dict of another opacity_in (its buffer "opacity_in_mask"; none: the default), strict or not: the parameters
    have the same shapes for every opacity_in."""
    saved = state_dict.get(prefix + "opacity_in_mask")
    saved = SPLIT_OPACITY_BRANCHES if saved is None else tuple(
      n for n, m in zip(SPLIT_OPACITY_BRANCHES, saved.tolist()) if m)
    if saved != self.opacity_in:
      raise RuntimeError(f"{prefix or 'SplitBranchHead'}: the checkpoint's diffusion.split_branches.opacity_in is {list(saved)}, "
                         f"this model's {list(self.opacity_in)} (the same parameter shapes, different heads): use the run's config")
    super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

  def adaln(self, t, mid=False):
    """t (B, L) -> (K, B, L, 6, D), fp32 (autocast off, as DiffusionHead.adaln). mid: also the middle's (1, B, L, 6, mid_dim)
    (its own projection of the same shared time embedding)."""
    b, l = t.shape
    with torch.autocast(device_type=t.device.type, enabled=False):
      emb = F.silu(self.time_embed(sinusoidal_embedding(t.reshape(-1) * 1000.0, self.t_embed_channels)))   # (B L, D)
      ad = _bmm(emb[None].expand(self.k, -1, -1), self.time_proj_w, self.time_proj_b).reshape(self.k, b, l, 6, self.dim)
      if not mid:
        return ad
      return ad, self.mid_time_proj(emb).reshape(1, b, l, 6, self.mid_dim)

  def _run(self, block, *args, checkpoint=True):
    """block(*args), activation-checkpointed with checkpoint_activations (and `checkpoint`) while gradients are on."""
    if checkpoint and self.checkpoint_activations and torch.is_grad_enabled():
      return torch.utils.checkpoint.checkpoint(block, *args, use_reentrant=False)
    return block(*args)

  def _middle(self, x, pack, cos_r, sin_r, ad_mid, geo=None, img=None):
    """The middle (mid shared | merged) on the branch rows x (K, T, D) -> (K, T, D).
    shared: every branch's rows through the same K = 1 blocks, as ONE sequence in the joint row order (row i of branch j is row
            K i + j: the attention segments are the branch blocks' K * cu_global), RoPE at each row's patch; no FiLM
    merged: per kept token, its K branch tokens concatenated -> Linear(K D, mid_dim) -> the mid_dim blocks over the T merged rows
            (cu_global) -> per branch a zero-initialized Linear(mid_dim, D) ADDED to its branch token; no FiLM
    img (image_cond kv): (f, cos_i, sin_i, the joint rows' ImageKV, the merged rows' ImageKV) or None."""
    kk, t, d = x.shape
    b, l = pack.B, pack.L
    a_frame, a_mean = ad_mid.reshape(1, b * l, 6, self.mid_dim), ad_mid.mean(2)
    if self.mid == "shared":
      h = x.transpose(0, 1).reshape(1, t * kk, d)
      cj, sj = cos_r.repeat_interleave(kk, 0), sin_r.repeat_interleave(kk, 0)
      seg_f, seg_b = pack.frame.repeat_interleave(kk), pack.b.repeat_interleave(kk)
      cu, mx = pack.cu_global * kk, pack.max_global * kk
      gj = None if geo is None else geo.repeat_interleave(kk, 0)                             # the joint row order's
      im = None if img is None else img[:3] + (img[3],)
    else:
      h = self.merge(x.transpose(0, 1).reshape(t, kk * d))[None]                            # (1, T, mid_dim)
      cj, sj, seg_f, seg_b, cu, mx = cos_r, sin_r, pack.frame, pack.b, pack.cu_global, pack.max_global
      gj = geo
      im = None if img is None else img[:3] + (img[4],)
    for block, cond in zip(self.mid_blocks, self.mid_cond):
      a, seg = (a_frame, seg_f) if cond == "frame" else (a_mean, seg_b)
      extra = () if gj is None or not block.has_geo else (gj,)   # (geo_desc.blocks: only the blocks that read it)
      extra = extra if im is None else (None, im)
      h = self._run(block, h, cj, sj, a, seg, cu, mx, *extra, checkpoint=self.checkpoint_mid)
    if self.mid == "shared":
      return h.reshape(t, kk, d).transpose(0, 1)
    return x + _bmm(h.expand(kk, -1, -1), self.unmerge_w, self.unmerge_b).to(x.dtype)

  def films(self):
    """(gamma, beta), each (K, L, D): the per-branch, per-depth-layer FiLM."""
    e = _bmm(F.gelu(_bmm(self.layer_embed, self.film1_w, self.film1_b)), self.film2_w, self.film2_b)
    return e.chunk(2, dim=-1)

  def forward(self, feats, x_net, t, pack=None, uncond=None, hit=None, branches=False, geo=None):
    """DiffusionHead.forward's arguments (hit: unused, accepted for the call's shape; geo (B, L, P, GEO_DIM): geo_desc's, required
    then). branches: also return the branch outputs (B, L, 16, H, W) (self.split_index's channels: SPLIT_INDEX by default, 14 for
    one opacity branch)."""
    if (geo is None) == self.geo_desc:
      raise ValueError(f"SplitBranchHead: geo_desc {'on: needs' if self.geo_desc else 'off: takes no'} geo descriptors (geo)")
    if t.dim() != 2:
      raise ValueError(f"SplitBranchHead: t must be (B, L) (colour_noise joint), got {tuple(t.shape)}")
    b, l, p, _ = feats.shape
    feats = (feats - feats.mean((1, 2, 3), keepdim=True)) / (feats.var((1, 2, 3), keepdim=True, unbiased=False) + 1e-6).sqrt()
    if uncond is not None:
      null = self.null_cond.to(feats.dtype) if hasattr(self, "null_cond") else feats.new_zeros(())
      feats = torch.where(uncond.to(feats.device).bool()[:, None, None, None], null, feats * self.img_token_scale)
    else:
      feats = feats * self.img_token_scale
    if pack is None or pack.T == 0:   # every token (nothing kept: the dense graph, a loss of 0 with zero gradients)
      pack = dense_pack(b, l, p, feats.device)
    # each branch's own channels' patch values: (K, B, L, P, 4 py px) -> the kept rows (K, T, 4 patch^2)
    if self.padded:   # (opacity_in not every branch: a zero channel for the 3-channel branches' 4th slot)
      x_net = torch.cat([x_net, x_net.new_zeros(x_net[:, :, :1].shape)], dim=2)
    xb = x_net[:, :, self._branch_index].reshape(b, l, self.k, SPLIT_BRANCH_CHANNELS, *x_net.shape[-2:])
    patches = rearrange(xb, "b l k c (h py) (w px) -> b l (h w) k (c py px)", py=self.patch_size, px=self.patch_size)
    rows_f, rows_x = pack.gather(feats), pack.gather(patches).transpose(0, 1)                # (T, F), (K, T, 4 patch^2)
    rows_g = None if geo is None else geo_desc_mod.head_rows(self, geo, pack).to(device=feats.device, dtype=torch.float32)   # (T, G)
    gx = () if rows_g is None else (rows_g,)
    if self.image_cond == "kv":   # no image at the input
      noise = _bmm(rows_x.to(rows_f.dtype), self.in_noise_w, self.in_noise_b)
      x = noise + self.branch_embed[:, None].to(noise.dtype)                                 # (K, T, D)
    else:
      img = _bmm(rows_f[None].expand(self.k, -1, -1), self.in_image_w, self.in_image_b)
      noise = _bmm(rows_x.to(rows_f.dtype), self.in_noise_w, self.in_noise_b)
      x = torch.cat([img, noise], dim=-1) + self.branch_embed[:, None].to(img.dtype)        # (K, T, D)

    cos, sin = self._rope_tables(int(round(p ** 0.5)), x.device)
    cos_r, sin_r = cos[pack.p], sin[pack.p]
    kv = None
    if self.image_cond == "kv":   # the image tokens (B P, F') at RoPE (row, col) of their patch; the key layouts, once
      present = present_samples(pack)
      kv = (image_rows(feats, self.image_layers), cos.repeat(b, 1), sin.repeat(b, 1),
            ImageKV(pack.cu_global * self.k, pack.max_global * self.k, present, self.k * pack.T, p),
            ImageKV(pack.cu_global, pack.max_global, present, pack.T, p) if self.mid == "merged" else None)
    gamma, beta = self.films()
    gamma, beta = gamma[:, pack.l], beta[:, pack.l]                                          # (K, T, D)
    if self.mid == "none":
      ad = self.adaln(t)                                                                     # (K, B, L, 6, D)
    else:
      ad, ad_mid = self.adaln(t, mid=True)
    ad_frame, ad_mean = ad.reshape(self.k, b * l, 6, self.dim), ad.mean(2)
    cu, mx = pack.cu_global * self.k, pack.max_global * self.k
    if "branch" in self.attn_pattern:   # the (branch, sample) segments of the branch-major rows (K T): branch j's at j T + cu_global
      cu_b = torch.cat([pack.cu_global[:-1] + j * pack.T for j in range(self.k)] + [pack.cu_global.new_tensor([self.k * pack.T])])
      segs = {"joint": (cu, mx), "branch": (cu_b, pack.max_global), "patch": (cu, mx)}
    else:
      segs = {"joint": (cu, mx), "patch": (cu, mx)}
    for i, (block, cond) in enumerate(zip(self.blocks, self.cond)):
      if i == self.n_in and self.mid != "none":
        x = self._middle(x, pack, cos_r, sin_r, ad_mid, rows_g, kv)
      if cond == "frame":
        x = x * (1 + gamma) + beta
        a, seg = ad_frame, pack.frame
      else:
        a, seg = ad_mean, pack.b
      extra = (None, kv[:3] + (kv[3],)) if kv is not None else (gx if block.has_geo else ())
      x = self._run(block, x, cos_r, sin_r, a, seg, *segs[block.attn], *extra)
    if self.mid != "none" and self.n_in == len(self.blocks):   # (out_blocks 0: the middle last)
      x = self._middle(x, pack, cos_r, sin_r, ad_mid, rows_g, kv)
    y = _bmm(x, self.out_w, self.out_b)                                                      # (K, T, 4 patch^2)
    grid = int(round(p ** 0.5))
    y = pack.scatter(y.transpose(0, 1))                                                      # (B, L, P, K, 4 patch^2)
    y = rearrange(y, "b l (h w) k (c py px) -> b l (k c) (h py) (w px)", h=grid, w=grid, py=self.patch_size, px=self.patch_size)
    if self.padded:   # the 3-channel branches' 4th readout slot dropped
      y = y[:, :, self._out_slots]
    # the merged 14 channels: the opacity the mean of its predictions (three by default; one: that one), every other channel its
    # one branch's
    opac = y[:, :, list(self._opacity_at)]
    opac = opac.mean(2, keepdim=True) if len(self._opacity_at) > 1 else opac
    merged = torch.cat([opac, y[:, :, list(self._rest_at)]], dim=2)
    return (merged, y) if branches else merged


COLOUR_SCHEDULE_KINDS = ("first", "power", "lead")
COLOUR_SCHEDULE_DEFAULT = {"kind": "power", "gamma": 1.0}   # t_c = t_g: colour and geometry together


CORRECTOR_PHOTOMS = ("both", "corrector")
CORRECTOR_DEFAULTS = dict(enabled=False, num_blocks=4, photom="both", residual=False,   # diffusion.corrector without the key: off
                          split=None)
CORRECTOR_SPLIT_KEYS = ("in_blocks", "mid_blocks", "out_blocks")   # diffusion.corrector.split (split_branches models): C's layout


def normalize_corrector(c):
  """diffusion.corrector (None or missing keys: the defaults, off) -> {"enabled", "num_blocks", "photom", "residual", "split"}.
  split: None (a split_branches model's corrector mirrors the denoiser's layout) or {"in_blocks", "mid_blocks", "out_blocks"}
  (each None = the denoiser's)."""
  c = {**CORRECTOR_DEFAULTS, **dict(c or {})}
  unknown = sorted(set(c) - set(CORRECTOR_DEFAULTS))
  if unknown:
    raise ValueError(f"diffusion.corrector: unknown keys {unknown}")
  split = None
  if c["split"] is not None:
    split = dict(c["split"])
    bad = sorted(set(split) - set(CORRECTOR_SPLIT_KEYS))
    if bad:
      raise ValueError(f"diffusion.corrector.split: unknown keys {bad} (known: {CORRECTOR_SPLIT_KEYS})")
    split = {k: None if split.get(k) is None else int(split[k]) for k in CORRECTOR_SPLIT_KEYS}
    if any(v is not None and v < 0 for v in split.values()) or (split["mid_blocks"] is not None and split["mid_blocks"] < 1):
      raise ValueError(f"diffusion.corrector.split: needs in_blocks, out_blocks >= 0 and mid_blocks >= 1, got {split}")
  if c["photom"] not in CORRECTOR_PHOTOMS:
    raise ValueError(f"diffusion.corrector.photom must be one of {CORRECTOR_PHOTOMS}, got {c['photom']!r}")
  if int(c["num_blocks"]) < 1:
    raise ValueError(f"diffusion.corrector.num_blocks must be >= 1, got {c['num_blocks']}")
  return {"enabled": bool(c["enabled"]), "num_blocks": int(c["num_blocks"]), "photom": str(c["photom"]),
          "residual": bool(c["residual"]), "split": split}


def corrector_split_layout(split, layout):
  """A split_branches model's corrector (SplitBranchHead) keyword arguments for its layout: split = the denoiser's normalized
  diffusion.split_branches, layout = diffusion.corrector.split (None: the denoiser's layout; a key None: the denoiser's value).
  mid none: only the mirrored layout (num_blocks, attn_pattern: the denoiser's); shared | merged: in_blocks / mid_blocks /
  out_blocks of layout, mid / mid_dim the denoiser's, every branch block joint."""
  if split["mid"] == "none":
    if layout is not None:
      raise SystemExit("diffusion.corrector.split: only with split_branches.mid shared | merged (mid none: the corrector mirrors "
                       "the denoiser's num_blocks / attn_pattern, corrector.split null)")
    return {"num_blocks": split["num_blocks"], "attn_pattern": split["attn_pattern"]}
  out = {k: split[k] if layout is None or layout[k] is None else layout[k] for k in CORRECTOR_SPLIT_KEYS}
  return {"mid": split["mid"], "mid_dim": split["mid_dim"], **out}


def normalize_colour_schedule(cs):
  """The sampler's colour schedule of a colour_noise separate model (None: COLOUR_SCHEDULE_DEFAULT) -> a plain dict:
    {kind: first, f}   colour goes 1 -> 0 linearly over the first fraction f in (0, 1] of the steps, t_c = max(0, 1 - s / f) at the
                       step fraction s = i / N (t_g = 1 - s); f = "1/N": finished after the first step (the one-step anchor), any N
    {kind: power, gamma}  t_c = t_g ** gamma, gamma >= 1 (1: t_c = t_g)
    {kind: lead, delta}   constant lead: t_c = max(0, t_g - delta), delta in [0, 1), except t_c[0] = 1 (the colour starts as pure
                          noise, so the first step takes it from 1 to max(0, 1 - 1/N - delta))
  Every way t_c <= t_g at every step."""
  cs = dict(COLOUR_SCHEDULE_DEFAULT if cs is None else cs)
  kind = cs.get("kind")
  if kind == "first":
    f = cs.get("f")
    if f != "1/N":
      f = float(f)
      if not 0.0 < f <= 1.0:
        raise ValueError(f"colour_schedule first: f must be in (0, 1] or '1/N', got {f}")
    return {"kind": "first", "f": f}
  if kind == "power":
    g = float(cs.get("gamma", 1.0))
    if g < 1.0:
      raise ValueError(f"colour_schedule power: gamma must be >= 1 (t_c <= t_g), got {g}")
    return {"kind": "power", "gamma": g}
  if kind == "lead":
    d = float(cs.get("delta", 0.0))
    if not 0.0 <= d < 1.0:
      raise ValueError(f"colour_schedule lead: delta must be in [0, 1), got {d}")
    return {"kind": "lead", "delta": d}
  raise ValueError(f"colour_schedule kind must be one of {COLOUR_SCHEDULE_KINDS}, got {kind!r}")


def colour_schedule_ts(cs, steps, device=None):
  """(t_g, t_c), each (steps + 1,) float32: the sampler's geometry grid t_g = linspace(1, 0) and the colour one of the (normalized)
  colour schedule cs; t_c[0] = 1, t_c[-1] = 0, t_c <= t_g."""
  ts = torch.linspace(1.0, 0.0, steps + 1, device=device)
  if cs["kind"] == "power":
    tc = ts if cs["gamma"] == 1.0 else ts ** cs["gamma"]
  elif cs["kind"] == "lead":
    tc = ts if cs["delta"] == 0.0 else (ts - cs["delta"]).clamp_min(0.0)
    tc[0] = 1.0
  else:
    f = 1.0 / steps if cs["f"] == "1/N" else cs["f"]
    s = torch.arange(steps + 1, device=device, dtype=torch.float64) / steps
    tc = (1.0 - s / f).clamp_min(0.0).float()
    tc = torch.minimum(tc, ts)   # (equal up to rounding; never above)
  return ts, tc


class GSDiffusionModel(nn.Module):
  """The frozen image backbone + DiffusionHead, with the training loss and the sampler. Same surface as train_gs.GSModel for the code
  that renders (inputs(), forward() -> the Gaussian dict, max_sh_degree, backbone, head): forward() SAMPLES."""

  max_sh_degree = 0
  phase = 1   # diffusion.schedule.phase (set in __init__)
  decode_clamp = "channel"   # diffusion.decode_clamp (set in __init__)
  floor_add_px = None        # diffusion.scale_encoding.scale_floor_px with scale_floor_mode add (set in __init__): the decode adds it
  opacity_form = "logit"     # diffusion.scale_encoding.opacity_form / opacity_eps (set in __init__): the decode inverts it
  opacity_eps = 0.02
  token_drop = "none"        # diffusion.token_drop (set in __init__)
  fill_nohit = False         # diffusion.fill nohit (set in __init__)
  fill_loss_hit = False      # diffusion.fill loss hit: the x0 loss over the hit slots only (the filled ones input only)
  fill_const = False         # diffusion.fill method const: the no-hit targets 0 (normalized), not a fill of the data
  cond_dropout_p = 0.0       # diffusion.cond_dropout.p (set in __init__): 0 = never dropped, nothing drawn
  guidance = GUIDANCE_DEFAULTS   # diffusion.cfg, normalized (set in __init__): scale 1 = conditional only, one forward per step
  colour_noise = {"mode": "joint", "draw": "cond_uniform"}   # diffusion.colour_noise, normalized (set in __init__)
  colour_separate = False        # colour_noise mode separate (set in __init__)
  mask_attn = "none"             # diffusion.mask_attn.mode (set in __init__): not none = the head is given the hit mask
  split_branches = False         # diffusion.split_branches.enabled (set in __init__): the head is a SplitBranchHead
  fast_parts = False             # speedups.fast_loss_parts (set in __init__): training_loss's loss and parts from small sums
  geo_desc = False               # diffusion.geo_desc.enabled (set in __init__): the head is given the tokens' geometry descriptors

  def __init__(self, cfg, stats):
    super().__init__()
    d = cfg.diffusion
    self.cfg_d = d
    if cfg.model.get("backbone") is None:
      raise SystemExit("diffusion mode needs an image backbone: model/backbone=moge_mix")
    self.num_layers = int(cfg.data.num_layers)
    self.patch_size = int(cfg.model.patch_size)
    # (configs without the keys, older runs: no dropout, no guidance)
    cond_dropout = normalize_cond_dropout(d.get("cond_dropout"))
    self.cond_dropout_p = cond_dropout["p"]
    self.guidance = normalize_guidance(d.get("cfg"))
    warn_guidance_without_dropout(self.guidance, self.cond_dropout_p)
    self.colour_noise = normalize_colour_noise(d.get("colour_noise"))   # (configs without the key: joint, as before)
    self.colour_separate = self.colour_noise["mode"] == "separate"
    mask_attn = normalize_mask_attn(d.get("mask_attn"))   # (configs without the key: none, as before)
    self.mask_attn = mask_attn["mode"]
    # (configs without the key: off, no parameter, bit for bit)
    self.geo_desc_cfg = geo_desc_mod.normalize_geo_desc(d.get("geo_desc"))
    self.geo_desc = self.geo_desc_cfg["enabled"]
    if self.geo_desc and normalize_corrector(d.get("corrector"))["enabled"]:
      raise SystemExit("diffusion.geo_desc with diffusion.corrector: not implemented (refused)")
    self.backbone = hydra.utils.instantiate(cfg.model.backbone)
    # diffusion.image_cond (configs without the key: concat, the model bit for bit as before)
    self.image_cond = str(d.get("image_cond", "concat"))
    if self.image_cond not in IMAGE_CONDS:
      raise SystemExit(f"diffusion.image_cond must be one of {IMAGE_CONDS}, got {self.image_cond!r}")
    ikv = {}
    if self.image_cond == "kv":
      bad = [k for k, v in (("geo_desc", self.geo_desc), ("corrector", normalize_corrector(d.get("corrector"))["enabled"])) if v]
      if bad:
        raise SystemExit(f"diffusion.image_cond kv with {bad}: not implemented (refused)")
      ikv = {"image_cond": "kv", "image_layers": image_layers(self.backbone, self.num_layers)}
    split = normalize_split_branches(d.get("split_branches"))   # (configs without the key: off, the single trunk)
    self.split_branches = split["enabled"]
    # the split heads' (denoiser's and corrector's) branch outputs: their x0 channels (SPLIT_INDEX by default; opacity_in of one
    # branch: 14) and the opacity predictions' places among them with their loss parts' names ("opacity_<branch>")
    self.split_index, _, names = split_layout(split["opacity_in"])
    self.split_opacity_parts = tuple((j, f"opacity_{n}") for j, n in zip(
      (j for j, c in enumerate(self.split_index) if c == _O), names))
    # split_branches.opacity_loss_weight != 1: the split x0 loss's per-channel weights (C_br,) and their sum (the divisor); None: 1
    w = split["opacity_loss_weight"]
    # (a non-persistent buffer: on the model's device, no copy per loss call; not in the state dict, so checkpoints are unchanged)
    self.register_buffer("split_loss_w", None if w == 1.0 else torch.tensor([w if c == _O else 1.0 for c in self.split_index]),
                         persistent=False)
    if self.split_branches:
      bad = {k: v for k, v in (("attention", str(d.get("attention", "frame_ray_global"))), ("film", str(d.get("film", "frame"))),
                               ("readout", str(d.get("readout", "linear"))), ("mask_attn.mode", self.mask_attn),
                               ("colour_noise.mode", self.colour_noise["mode"]))
             if v != {"attention": "global", "film": "frame", "readout": "linear", "mask_attn.mode": "none",
                      "colour_noise.mode": "joint"}[k]}
      if bad:
        raise SystemExit(f"diffusion.split_branches: only with attention=global, film=frame, readout=linear, mask_attn none, "
                         f"colour_noise joint; got {bad}")
      # (diffusion.dim / num_blocks / in_proj / in_proj_image_dim are the single trunk's: not read)
      self.head = SplitBranchHead(
        int(cfg.model.feature_dim), self.num_layers, patch_size=self.patch_size, dim=split["dim"], num_blocks=split["num_blocks"],
        image_dim=split["image_dim"], img_token_scale=float(d.img_token_scale),
        checkpoint_activations=bool(d.get("checkpoint_activations", False)),
        layer_scale_init=float(cfg.model.transformer.layer_scale_init), cond_null=cond_dropout["null"],
        attn_pattern=split["attn_pattern"], opacity_in=split["opacity_in"], geo_desc=self.geo_desc_cfg, **ikv,
        **({} if split["mid"] == "none" else {k: split[k] for k in ("mid", "in_blocks", "mid_blocks", "mid_dim", "out_blocks")}))
    else:
      self.head = DiffusionHead(
        int(cfg.model.feature_dim), self.num_layers, patch_size=self.patch_size, dim=d.get("dim"), num_blocks=int(d.num_blocks),
        img_token_scale=float(d.img_token_scale), checkpoint_activations=bool(d.get("checkpoint_activations", False)),
        layer_scale_init=float(cfg.model.transformer.layer_scale_init), cond_null=cond_dropout["null"],
        readout=str(d.get("readout", "linear")),   # (configs without the key, older runs: the linear output projection)
        in_proj=str(d.get("in_proj", "shared")), in_proj_image_dim=d.get("in_proj_image_dim"),   # (without the keys: one shared projection)
        attention=str(d.get("attention", "frame_ray_global")),   # (configs without the key: the frame/ray/global pattern)
        film=str(d.get("film", "frame")),   # (configs without the key: the FiLM at the frame positions only)
        colour_separate=self.colour_separate, mask_attn=mask_attn, geo_desc=self.geo_desc_cfg, **ikv)
    self.corrector_cfg = normalize_corrector(d.get("corrector"))   # (configs without the key: off, no parameter, bit for bit)
    if self.corrector_cfg["enabled"]:
      bad = [k for k, v in (("colour_noise separate", self.colour_separate),
                            ("schedule.fixed_t", d.schedule.get("fixed_t") is not None)) if v]
      if bad:
        raise SystemExit(f"diffusion.corrector: not with {bad}")
      if self.corrector_cfg["split"] is not None and not self.split_branches:
        raise SystemExit("diffusion.corrector.split: only with diffusion.split_branches (the single trunk's corrector: "
                         "corrector.num_blocks)")
      # Correction training (Ahn et al., arXiv 2610.14136): a second head of the same kind (width, conditioning, packing), its own
      # corrector.num_blocks blocks; its token's values are the denoiser's (detached) x0 prediction instead of the noisy state.
      # Built last, on a forked CPU RNG: the denoiser's init and the random stream after the model are those without it.
      if self.split_branches:   # the same SplitBranchHead (widths, mid kind, mid_dim, attention), the layout of corrector.split
        with torch.random.fork_rng(devices=[]):
          self.corrector = SplitBranchHead(
            int(cfg.model.feature_dim), self.num_layers, patch_size=self.patch_size, dim=split["dim"],
            image_dim=split["image_dim"], img_token_scale=float(d.img_token_scale),
            checkpoint_activations=bool(d.get("checkpoint_activations", False)),
            layer_scale_init=float(cfg.model.transformer.layer_scale_init), cond_null=cond_dropout["null"],
            opacity_in=split["opacity_in"], **corrector_split_layout(split, self.corrector_cfg["split"]))
      else:
        with torch.random.fork_rng(devices=[]):
          self.corrector = DiffusionHead(
            int(cfg.model.feature_dim), self.num_layers, patch_size=self.patch_size, dim=d.get("dim"),
            num_blocks=self.corrector_cfg["num_blocks"], img_token_scale=float(d.img_token_scale),
            checkpoint_activations=bool(d.get("checkpoint_activations", False)),
            layer_scale_init=float(cfg.model.transformer.layer_scale_init), cond_null=cond_dropout["null"],
            readout=str(d.get("readout", "linear")), in_proj=str(d.get("in_proj", "shared")),
            in_proj_image_dim=d.get("in_proj_image_dim"), attention=str(d.get("attention", "frame_ray_global")),
            film=str(d.get("film", "frame")), colour_separate=False, mask_attn=mask_attn)
    self.fast_parts = bool(speedup(cfg, "fast_loss_parts"))
    if not bool(speedup(cfg, "checkpoint_mid")):
      for head in (self.head, getattr(self, "corrector", None)):
        if isinstance(head, SplitBranchHead):
          head.checkpoint_mid = False
    mean, std, lo, hi = stats
    self.register_buffer("x0_mean", mean.clone().float())
    self.register_buffer("x0_std", std.clone().float())
    self.register_buffer("x0_lo", lo.clone().float())     # the training grids' range of each channel: samples are clamped into it
    self.register_buffer("x0_hi", hi.clone().float())
    self.decode_clamp = str(d.get("decode_clamp", "channel"))   # (configs without the key: every channel, as before)
    enc = normalize_encoding(dict(d.scale_encoding) if d.get("scale_encoding") is not None else None)
    self.floor_add_px = (float(enc["scale_floor_px"]) if enc["scale_floor_mode"] == "add" and enc["scale_floor_px"] is not None
                         else None)
    self.opacity_form, self.opacity_eps = enc["opacity_form"], enc["opacity_eps"]   # the x0 opacity channel's form (decode)
    if self.decode_clamp not in DECODE_CLAMPS:
      raise SystemExit(f"diffusion.decode_clamp must be one of {DECODE_CLAMPS}, got {self.decode_clamp!r}")
    fixed_t = d.schedule.get("fixed_t")
    if fixed_t is not None and cfg.diffusion.get("photom") is not None and cfg.diffusion.photom.enabled:
      raise SystemExit("diffusion.schedule.fixed_t with diffusion.photom: the rendering loss's t gate never opens at t = 1, the "
                       "loss would silently be zero")
    if fixed_t is not None and (float(fixed_t) != 1.0 or int(d.steps) != 1):
      raise SystemExit("diffusion.schedule.fixed_t: only 1.0 (always pure noise: a deterministic regressor from the image, the "
                       f"same-architecture control), with diffusion.steps=1 (one step from noise = the x0 prediction); got "
                       f"fixed_t={fixed_t}, steps={d.steps}")
    self.schedule = LayerAwareSchedule(self.num_layers, standard=dict(d.schedule.standard), plateau=dict(d.schedule.plateau),
                                       uniform=bool(d.schedule.get("uniform", False)),   # (configs without the key: logit-normal)
                                       fixed_t=fixed_t)
    self.phase = int(d.schedule.get("phase", 1))
    if self.phase not in (1, 2, 3):
      raise SystemExit(f"diffusion.schedule.phase must be 1, 2 or 3, got {self.phase}")
    if self.colour_separate and (fixed_t is not None or self.phase != 1):
      raise SystemExit("diffusion.colour_noise.mode=separate draws its own per-layer (t_g, t_c) (diffusion_schedule.sample_colour_geo): "
                       f"needs schedule.phase=1 and no schedule.fixed_t, got phase={self.phase}, fixed_t={fixed_t}")
    self.steps = int(d.steps)
    self.eval_seed = int(d.eval_seed)
    self.token_drop = str(d.get("token_drop", "none"))   # (configs without the key: every token, as before)
    if self.token_drop not in TOKEN_DROPS:
      raise SystemExit(f"diffusion.token_drop must be one of {TOKEN_DROPS}, got {self.token_drop!r}")
    fill = gs_fill.normalize_fill(dict(d.fill) if d.get("fill") is not None else None)   # diffusion.fill (configs without the key: off)
    self.fill_nohit = fill["mode"] == "on" and fill["nohit"]
    self.fill_loss_hit = self.fill_nohit and fill["loss"] == "hit"
    self.fill_const = self.fill_nohit and fill["method"] == "const"
    if fill["mode"] == "on" and normalize_dead_slots(dict(d.dead_slots) if d.get("dead_slots") is not None else None)["mode"] != "off":
      raise SystemExit("diffusion.fill with diffusion.dead_slots unoccupied: one or the other")

  def input_mask(self, hit):
    """(B, L, H, W) bool: the slots whose network input is the noisy grid (the others: pure noise) and that are in the x0 loss --
    the hit mask; diffusion.fill nohit: every slot of a token with at least one hit (token_keep empty), the filled slots without a
    hit included. Sampling feeds those slots' state back the same way."""
    if not self.fill_nohit:
      return hit
    b, l, h, w = hit.shape
    p = self.patch_size
    keep = token_keep(hit, p, "empty").reshape(b, l, h // p, 1, w // p, 1)
    return keep.expand(b, l, h // p, p, w // p, p).reshape(b, l, h, w)

  def pack(self, hit):
    """The PackIndex of diffusion.token_drop for this hit mask (B, L, H, W), or None (token_drop none: the dense trunk)."""
    if self.token_drop == "none":
      return None
    return PackIndex(token_keep(hit, self.patch_size, self.token_drop))

  def _head(self, feats, x_net, t, pack, uncond=None, hit=None, head=None, geo=None):
    """self.head (or `head`: the corrector), with the pack only when there is one (token_drop none: the head's call exactly as
    before), the null-condition mask uncond (B,) only when there is one, and the hit mask (B, L, H, W) only with diffusion.mask_attn
    on, and the geometry descriptors geo only when given (diffusion.geo_desc)."""
    head = self.head if head is None else head
    kw = {"hit": hit} if self.mask_attn != "none" else {}
    if geo is not None:
      kw["geo"] = geo
    if uncond is not None:
      return head(feats, x_net, t, pack, uncond=uncond, **kw)
    if kw:
      return head(feats, x_net, t, pack, **kw)
    return head(feats, x_net, t) if pack is None else head(feats, x_net, t, pack)

  @property
  def has_corrector(self):
    """diffusion.corrector is on: the model has the corrector head (`corrector`)."""
    return "corrector" in self._modules

  def _correct(self, feats, x0_prev, eps, a, t, pack, uncond=None, hit=None, branches=False):
    """One corrector call (diffusion.corrector): C(sg(x0_prev), t) -> the corrected x0 prediction (B, L, C, H, W, normalized). Its
    input is x0_prev (detached: no gradient into what produced it) at the valid slots and the noise eps at the invalid ones -- the
    slots' handling of the denoiser's input; the same timesteps t, packing, condition and hit mask as the denoiser's call.
    corrector.residual: x0_prev + the head's output (zero-initialized: the identity at init) instead of the output itself.
    branches (split_branches models; training_loss): (the merged prediction, the branch outputs (B, L, 16, H, W) in split_index's
    channel order; residual: x0_prev's channels added to each branch's, so the merged = the mean of the branches' as without)."""
    x0_prev = x0_prev.detach().to(eps.dtype)
    x_in = a * x0_prev + (1 - a) * eps
    if branches:
      out, out_br = self.corrector(feats, x_in, t, pack, uncond=uncond, branches=True)
      if self.corrector_cfg["residual"]:
        return x0_prev + out, x0_prev[:, :, list(self.split_index)] + out_br
      return out, out_br
    out = self._head(feats, x_in, t, pack, uncond, hit=hit, head=self.corrector)
    return x0_prev + out if self.corrector_cfg["residual"] else out

  @staticmethod
  def _uncond(condition, b, device):
    """condition (True: every sample conditioned | False: none | a (B,) bool tensor, True = that sample keeps its image) -> the
    head's uncond mask (B,) bool, or None (every sample conditioned: the head's call as before)."""
    if condition is True:
      return None
    if condition is False:
      return torch.ones(b, dtype=torch.bool, device=device)
    condition = torch.as_tensor(condition, device=device)
    if condition.shape != (b,) or condition.dtype != torch.bool:
      raise ValueError(f"condition must be True, False or a ({b},) bool tensor, got {condition.dtype} {tuple(condition.shape)}")
    return ~condition

  def predict_x0(self, image, hit, x_net, t, condition=True, feats=None, geo=None):
    """The head's x0 prediction (B, L, C, H, W, normalized) for the network input x_net (B, L, C, H, W: the noisy grid, invalid
    slots already noise, as training_loss / sample build it) at timesteps t (B, L), with diffusion.token_drop's packing from hit.
    condition: True (conditional) | False (unconditional: every sample's image tokens the null) | a (B,) bool tensor (True = that
    sample conditioned). feats: the backbone's features of image, if already computed (then image is not read)."""
    feats = self._feats(image) if feats is None else feats
    a = self.input_mask(hit)[:, :, None].to(x_net.dtype)
    return self._head(feats, self._net_input(x_net, a), t, self.pack(hit), self._uncond(condition, x_net.shape[0], x_net.device),
                      hit=hit, geo=geo)

  def _guided_x0(self, feats, x_net, t, pack, guidance, hit=None, geo=None):
    """The guided x0 prediction (float) of one sampler step inside the guidance interval: x0_u + scale * (x0_c - x0_u), on
    guidance["fields"] only (the other channels: the conditional prediction). Scale 0 on all fields: the unconditional forward
    alone."""
    s, fields = guidance["scale"], guidance["fields"]
    x_u = self._head(feats, x_net, t, pack, torch.ones(x_net.shape[0], dtype=torch.bool, device=x_net.device), hit=hit,
                     geo=geo).float()
    if s == 0.0 and fields is None:
      return x_u
    x_c = self._head(feats, x_net, t, pack, hit=hit, geo=geo).float()
    out = x_u + s * (x_c - x_u)
    if fields is not None:
      on = torch.zeros(CHANNELS, dtype=torch.bool, device=out.device)
      for f in fields:
        on[X0_SLICES[f]] = True
      out = torch.where(on[None, None, :, None, None], out, x_c)
    return out

  def inputs(self, batch, device):
    """(image, hit mask, per-volume seeds, floor context): the noise of a sample is a function of its volume (see eval_noise).
    (diffusion.geo_desc's descriptors: geo_inputs, a separate call, so every 4-tuple caller stays as it was.)"""
    seeds = [self.eval_seed + int(v) for v in batch["source_view"]]
    return batch["image"].to(device), batch["source"]["hit"].to(device), seeds, self.floor_context(batch, device)

  def full_inputs(self, batch, device):
    """inputs() + (geo_inputs(),) when diffusion.geo_desc is on (forward's 5-tuple), else inputs() itself."""
    inp = self.inputs(batch, device)
    return inp + (self.geo_inputs(batch, device, hit=inp[1]),) if self.geo_desc else inp

  def geo_inputs(self, batch, device, hit=None):
    """diffusion.geo_desc: the tokens' geometry descriptors (B, L, P, GEO_DIM) float32 (geo_desc.descriptor) from the batch's source
    view -- its depth-peel hit points xyz_cam, hit mask (or `hit`) and K_depth; None when off."""
    if not self.geo_desc:
      return None
    src = batch["source"]
    hit = src["hit"].to(device) if hit is None else hit
    g = self.geo_desc_cfg
    return geo_desc_mod.descriptor(src["xyz_cam"].to(device), hit, src["K_depth"].to(device), self.patch_size, g["source"],
                                   g["min_hits"], g["kind"], lazy=True)   # (pointnet: canonicalized when a head reads it, kept tokens only)

  def _geo_once(self, geo, pack):
    """The sampler's descriptors, embedded ONCE per call (kind pointnet: the head's PointNet on the clean points of the kept
    tokens; hand / None: as given): every step's head call reuses them."""
    if geo is None:
      return None
    return geo_desc_mod.head_features(self.head, geo, pack)

  def floor_context(self, batch, device):
    """What decode needs of the batch for scale_floor_mode add (decode_x0's floor), else None."""
    if self.floor_add_px is None:
      return None
    src = batch["source"]
    return {"px": self.floor_add_px, "anchor_z": torch.nan_to_num(src["xyz_cam"][..., 2].to(device).float()),
            "fx": src["K_depth"][:, 0, 0].to(device).float()}

  def _feats(self, image):
    feats = self.backbone(image)
    return feats.expand(-1, self.num_layers, -1, -1) if feats.shape[1] == 1 else feats

  def targets(self, x0_raw, hit):
    """normalize(x0_raw), with diffusion.fill method const: 0 at the slots without a hit (each channel's mean)."""
    x0 = self.normalize(x0_raw)
    if self.fill_const:
      x0 = torch.where(hit.to(x0.device, torch.bool)[:, :, None], x0, torch.zeros_like(x0))
    return x0

  def normalize(self, x0_raw):
    """(B, C, L, H, W) raw -> (B, L, C, H, W) normalized."""
    x0 = x0_raw.permute(0, 2, 1, 3, 4)
    return (x0 - self.x0_mean[None, None, :, None, None]) / self.x0_std[None, None, :, None, None]

  def _draw_t(self, b, generator=None):
    """The training timesteps on the CPU: (B, L) from the schedule (colour_noise joint), or (B, L, 2) = (t_g, t_c) from
    colour_noise.draw (separate)."""
    if self.colour_separate:
      return sample_colour_geo(b, self.num_layers, self.colour_noise["draw"], generator=generator)
    return self.schedule.sample(b, phase=self.phase, generator=generator)

  def _t_channels(self, t):
    """The timesteps (B, L) or (B, L, 2) -> the per-channel noise level, broadcastable to x0 (B, L, C, H, W): (B, L, 1, 1, 1) joint;
    (B, L, C, 1, 1) separate (the colour channels at t_c, the rest at t_g)."""
    if t.dim() == 2:
      return t[:, :, None, None, None]
    colour = torch.zeros(CHANNELS, dtype=torch.bool, device=t.device)
    colour[X0_SLICES["sh_dc"]] = True
    return torch.where(colour[None, None, :], t[..., 1:2], t[..., 0:1])[..., None, None]

  def eval_noise(self, seeds, shape, device):
    """Per-volume reproducible randomness: the timesteps (B, L) -- (B, L, 2) = (t_g, t_c) with colour_noise separate -- and the noise
    (B, L, C, H, W) of volume i are a function of seeds[i] only, so a volume gets the same ones in every validation, whatever the
    subset or the order."""
    ts, epss = [], []
    for seed in seeds:
      ts.append(self._draw_t(1, generator=torch.Generator().manual_seed(int(seed))))
      gen = torch.Generator(device=device).manual_seed(int(seed))
      epss.append(torch.randn((1, *shape[1:]), device=device, generator=gen))
    return torch.cat(ts).to(device), torch.cat(epss)

  def _net_input(self, x_net, a):
    """The noisy grid the network sees. The deterministic control (schedule.fixed_t = 1) gets no noise at all, only the validity
    mask (0 at valid slots, 1 at invalid): a diffusion model can tell valid from invalid slots in its input (invalid slots are
    re-noised at every sampler step, valid ones carry the partial x0), so a regressor without the mask would be handicapped."""
    if self.schedule.fixed_t is None:
      return x_net
    return (1 - a).expand_as(x_net).to(x_net.dtype)

  def training_loss(self, image, hit, x0_raw, seeds=None, return_pred=False, t=None, condition=None, x0_input_raw=None,
                    corrector=False, dead=None, geo=None):
    """The masked x0 loss. Returns (loss, parts, counts): parts = per-field and per-t-bucket detached means, counts the number of valid
    slots each is a mean over (a bucket can be empty: it is not a mean then, and must not be logged). seeds: per-volume seeds
    for the timesteps and the noise (validation); None: the global random stream. return_pred: also the prediction x0_hat
    (B, L, C, H, W, normalized, with its graph) and the timesteps t (B, L), for the rendering loss (diffusion.photom). t: these
    timesteps (B, L) instead of the schedule's (the noise is still the seeds').
    condition: None = the training's condition dropout (diffusion.cond_dropout): on the global random stream only (seeds None) with
    p > 0, each sample's image condition is replaced by the null with probability p (one draw of (B,) uniforms on x0's device, after
    the timesteps and the noise; with p = 0 nothing is drawn); seeded calls (validations) are conditional. True | False | a (B,)
    bool tensor (True = that sample conditioned): that, explicitly (e.g. the unconditional branch's validation loss). When a
    dropout was drawn, parts also holds "cond_drop" (the (B,) bool mask; not a mean: the caller pops it) and the x0 loss over
    the conditioned / dropped samples' valid slots as "cond_kept" / "cond_dropped" (counts: their slots).
    x0_input_raw: the grid the noised input is built from, when it differs from the target x0_raw (augment.slot_shuffle_target
    canonical: the slot-shuffled grid, same validity mask); None: x0_raw itself.
    corrector (diffusion.corrector models only): also the corrector's loss, appended to the return value as a dict {"loss" (with its
    graph: into the corrector, and the image features, only), "parts", "counts" (as the denoiser's: per field and t bucket),
    "x0_hat" (C's prediction, normalized, with its graph)}: C(sg(x0_hat), t) against the same x0 on the same valid slots, with the
    denoiser's timesteps, noise (at the invalid slots), packing and condition (Correction Training, K_train = 1). split_branches:
    C's loss has D's form (the branch outputs' 16 channels, each opacity on its own), its parts D's too ("merged", "opacity_<branch>"
    and the merged prediction's per field / t bucket), "x0_hat" the merged prediction. False: the call, and its random streams, as
    without a corrector.
    dead (diffusion.dead_slots unoccupied): (B, L, H, W) bool, hit slots treated as slots without a hit -- the network input there
    is the noise (as at the invalid slots) and they are in no loss (the x0 loss, its parts, the split form, the corrector's); the
    token packing (and mask_attn's mask) stay the hit mask's, as when sampling. None: every hit slot, as before.
    diffusion.fill loss hit: the losses (x0, parts, the corrector's) over the hit slots only (a_loss); the filled no-hit slots of
    kept tokens are still the network's (and the corrector's) noisy input (a). Otherwise a_loss = a.
    geo: the tokens' geometry descriptors (geo_inputs; diffusion.geo_desc only)."""
    if corrector and not self.has_corrector:
      raise ValueError("training_loss(corrector=True): the model has no corrector (diffusion.corrector.enabled)")
    feats = self._feats(image)
    x0 = self.targets(x0_raw, hit)
    x0_in = x0 if x0_input_raw is None else self.targets(x0_input_raw, hit)
    b, l = x0.shape[:2]
    if seeds is None:
      if t is not None:
        raise ValueError("training_loss: t needs seeds (the given timesteps are a validation's, with its seeded noise)")
      t = self._draw_t(b).to(x0.device)                                               # (B, L) | separate: (B, L, 2)
      eps = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype)
    else:
      t_seeded, eps = self.eval_noise(seeds, x0.shape, x0.device)
      # the deterministic control (schedule.fixed_t) has no other timestep: its prediction doesn't depend on one
      t = t_seeded if t is None or self.schedule.fixed_t is not None else t.to(x0.device, t_seeded.dtype)
      if self.colour_separate and t.dim() == 2:   # a given shared t (B, L): colour at the same t
        t = torch.stack([t, t], dim=-1)
    if self.colour_separate:   # x_t per channel group; the t buckets, the returned t (the rendering loss's gate): t_g
      t_ch, t_head, t = self._t_channels(t), t, t[..., 0]
      t5 = t[:, :, None, None, None]
    else:
      t_ch = t5 = t[:, :, None, None, None]
      t_head = t
    live = hit if dead is None else hit & ~dead.to(hit.device, torch.bool)           # dead_slots unoccupied: the dead ones out
    a_loss = live[:, :, None].to(x0.dtype) if self.fill_loss_hit else None           # diffusion.fill loss hit: the hit slots alone
    live = self.input_mask(live)                                                     # diffusion.fill nohit: + the filled no-hit slots
    a = live[:, :, None].to(x0.dtype)                                                # (B, L, 1, H, W): the validity mask
    if a_loss is None:
      a_loss = a
    x_net = self._net_input(a * ((1 - t_ch) * x0_in + t_ch * eps) + (1 - a) * eps, a)  # WT Eq. 7: invalid slots see the max noise
    drop = None
    if condition is None:
      if seeds is None and self.cond_dropout_p > 0:   # (p = 0: no draw, the random streams as without dropout)
        drop = torch.rand(b, device=x0.device) < self.cond_dropout_p                 # (B,) True = the null condition
      uncond = drop
    else:
      uncond = self._uncond(condition, b, x0.device)
    if self.fast_parts:   # speedups.fast_loss_parts: the same loss (to rounding; its gradients bit for bit) and parts from sums
      return self._training_loss_fast(feats, x0, x_net, a, t_head, t5, uncond, drop, eps, hit, return_pred, t, corrector, a_loss,
                                      geo=geo)
    valid = a_loss.sum().clamp_min(1)
    pack = self.pack(hit)   # (built once: the denoiser's and the corrector's calls use the same tokens)
    if self.split_branches:   # every branch on its own channels (each opacity on its own): the mean over the 16 predicted channels
      idx = self.split_index                                                          # (16 | opacity_in of one branch: 14)
      x0_hat, x0_br = self.head(feats, x_net, t_head, pack, uncond=uncond, branches=True, **({} if geo is None else {"geo": geo}))
      err_br = (x0_br.float() - x0[:, :, list(idx)]).square()                         # (B, L, 16, H, W)
      loss = self._split_loss(err_br * a_loss, valid)
      err = (x0_hat.float() - x0).square()                                            # the merged prediction's: the parts below
    else:
      x0_hat = self._head(feats, x_net, t_head, pack, uncond, hit=hit, geo=geo)
      err = (x0_hat.float() - x0).square()                                            # (B, L, C, H, W)
      loss = (err * a_loss).sum() / (valid * CHANNELS)
    with torch.no_grad():
      parts, counts = {}, {}
      if self.split_branches:   # the merged prediction's x0 loss (what a single trunk's loss/x0 is) and each branch's opacity
        self._split_parts(err, err_br, a_loss, valid, parts, counts, self.split_opacity_parts)
      if drop is not None:
        parts["cond_drop"] = drop
        for name, sel in (("cond_kept", ~drop), ("cond_dropped", drop)):
          m = a_loss * sel[:, None, None, None, None].to(a.dtype)
          counts[name] = m.sum()
          parts[name] = ((err * m).sum() / (counts[name].clamp_min(1) * CHANNELS)).detach()
      self._x0_parts(err, a_loss, valid, t5, parts, counts)
      if self.fill_nohit:   # diffusion.fill nohit: the x0 loss over the hit slots alone (comparable to a run without the fill)
        ah = hit[:, :, None].to(err.dtype)
        counts["x0_hit"] = ah.sum()
        parts["x0_hit"] = ((err * ah).sum() / (counts["x0_hit"].clamp_min(1) * CHANNELS)).detach()
    extra = ()
    if corrector:
      if self.split_branches:   # C's loss of D's form: every branch on its own channels, the mean over the 16 predicted channels
        x0_c, x0_c_br = self._correct(feats, x0_hat, eps, a, t_head, pack, uncond, hit=hit, branches=True)
        cidx = self.split_index
        err_c_br = (x0_c_br.float() - x0[:, :, list(cidx)]).square()
        err_c = (x0_c.float() - x0).square()
        corr = {"loss": self._split_loss(err_c_br * a_loss, valid), "parts": {}, "counts": {}, "x0_hat": x0_c}
        with torch.no_grad():
          self._split_parts(err_c, err_c_br, a_loss, valid, corr["parts"], corr["counts"], self.split_opacity_parts)
      else:
        x0_c = self._correct(feats, x0_hat, eps, a, t_head, pack, uncond, hit=hit)
        err_c = (x0_c.float() - x0).square()
        corr = {"loss": (err_c * a_loss).sum() / (valid * CHANNELS), "parts": {}, "counts": {}, "x0_hat": x0_c}
      with torch.no_grad():
        self._x0_parts(err_c, a_loss, valid, t5, corr["parts"], corr["counts"])
      extra = (corr,)
    if return_pred:
      return (loss, parts, counts, x0_hat, t) + extra
    return (loss, parts, counts) + extra

  def _training_loss_fast(self, feats, x0, x_net, a, t_head, t5, uncond, drop, eps, hit, return_pred, t, corrector, a_loss=None,
                          geo=None):
    """training_loss after the noising, speedups.fast_loss_parts: every masked sum over the slots done once, per (volume, layer,
    channel) -- S (B, L, C) of the merged prediction's squared error (no graph), Sbr (B, L, 16) of the branch outputs' (split_branches)
    -- and the loss and every part (the same keys and counts) from those. The counts are exact (sums of 0/1 under 2^24); the loss
    and the parts differ from training_loss's full-size sums by rounding only, the loss's gradients not at all (d sum / d slot is
    the same 1 / count either way). a_loss: the loss mask (diffusion.fill loss hit; None: a, the input mask)."""
    a_loss = a if a_loss is None else a_loss
    nbl = a_loss.sum((2, 3, 4))                                                           # (B, L): valid slots per layer
    valid = nbl.sum().clamp_min(1)
    tl = t5[:, :, 0, 0, 0]                                                           # (B, L): each layer's bucket t
    pack = self.pack(hit)

    def losses(pred, pred_br):
      """(loss with its graph, S (B, L, C) no graph, Sbr (B, L, 16) no graph or None)."""
      if self.split_branches:
        idx = self.split_index
        sbr = ((pred_br.float() - x0[:, :, list(idx)]).square() * a_loss).sum((3, 4))
        with torch.no_grad():
          S = ((pred.float() - x0).square() * a_loss).sum((3, 4))
        return self._split_loss(sbr, valid), S, sbr.detach()
      sg = ((pred.float() - x0).square() * a_loss).sum((3, 4))
      return sg.sum() / (valid * CHANNELS), sg.detach(), None

    if self.split_branches:
      x0_hat, x0_br = self.head(feats, x_net, t_head, pack, uncond=uncond, branches=True, **({} if geo is None else {"geo": geo}))
    else:
      x0_hat, x0_br = self._head(feats, x_net, t_head, pack, uncond, hit=hit, geo=geo), None
    loss, S, Sbr = losses(x0_hat, x0_br)
    parts, counts = {}, {}
    with torch.no_grad():
      self._parts_from_sums(S, Sbr, nbl, valid, tl, parts, counts, drop=drop, opacity_parts=self.split_opacity_parts)
      if self.fill_nohit:   # diffusion.fill nohit: training_loss's x0_hit (the x0 loss over the hit slots alone), from its own sums
        ah = hit[:, :, None].to(S.dtype)
        sh = ((x0_hat.float() - x0).square() * ah).sum((3, 4))                       # (B, L, C)
        counts["x0_hit"] = ah.sum()
        parts["x0_hit"] = (sh.sum() / (counts["x0_hit"].clamp_min(1) * CHANNELS)).detach()
    extra = ()
    if corrector:
      if self.split_branches:
        x0_c, x0_c_br = self._correct(feats, x0_hat, eps, a, t_head, pack, uncond, hit=hit, branches=True)
      else:
        x0_c, x0_c_br = self._correct(feats, x0_hat, eps, a, t_head, pack, uncond, hit=hit), None
      c_loss, c_S, c_Sbr = losses(x0_c, x0_c_br)
      corr = {"loss": c_loss, "parts": {}, "counts": {}, "x0_hat": x0_c}
      with torch.no_grad():
        self._parts_from_sums(c_S, c_Sbr, nbl, valid, tl, corr["parts"], corr["counts"], opacity_parts=self.split_opacity_parts)
      extra = (corr,)
    if return_pred:
      return (loss, parts, counts, x0_hat, t) + extra
    return (loss, parts, counts) + extra

  def _split_loss(self, e, valid):
    """The split x0 loss from the masked squared errors e (B, L, C_br, ...) of the branch outputs: their mean over the valid slots and
    the C_br channels; split_branches.opacity_loss_weight != 1: the opacity channels weighted, divided by the weights' sum."""
    if self.split_loss_w is None:
      return e.sum() / (valid * len(self.split_index))
    w = self.split_loss_w.to(e.device)
    per = e.sum([d for d in range(e.dim()) if d != 2])                              # (C_br,)
    return (per * w).sum() / (valid * w.sum())

  @staticmethod
  def _parts_from_sums(S, Sbr, nbl, valid, tl, parts, counts, drop=None, opacity_parts=None):
    """_split_parts (Sbr given) + the condition-dropout parts (drop given) + _x0_parts, in that order, from the per-(volume, layer,
    channel) masked sums S (B, L, C) / Sbr (B, L, 16), the valid slots per layer nbl (B, L) and the layers' t tl (B, L).
    opacity_parts: the model's split_opacity_parts (needed with Sbr)."""
    if Sbr is not None:
      parts["merged"] = (S.sum() / (valid * CHANNELS)).detach()
      counts["merged"] = valid
      for j, name in opacity_parts:
        parts[name] = (Sbr[:, :, j].sum() / valid).detach()
        counts[name] = valid
    s_bl = S.sum(2)                                                                  # (B, L)
    if drop is not None:
      parts["cond_drop"] = drop
      for name, sel in (("cond_kept", ~drop), ("cond_dropped", drop)):
        m = sel[:, None].to(nbl.dtype)
        counts[name] = (nbl * m).sum()
        parts[name] = ((s_bl * m).sum() / (counts[name].clamp_min(1) * CHANNELS)).detach()
    for name, sl in X0_SLICES.items():
      parts[name] = (S[:, :, sl].sum() / (valid * (sl.stop - sl.start))).detach()
      counts[name] = valid
    for lo, hi in ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)):
      m = ((tl >= lo) & (tl < hi)).to(nbl.dtype)
      name = f"t{lo:g}-{min(hi, 1):g}"
      counts[name] = (nbl * m).sum()
      parts[name] = ((s_bl * m).sum() / (counts[name].clamp_min(1) * CHANNELS)).detach()

  @staticmethod
  def _split_parts(err, err_br, a, valid, parts, counts, opacity_parts):
    """training_loss's split_branches parts: the merged prediction's x0 loss ("merged", from err (B, L, C, H, W)) and each branch's
    own opacity's ("opacity_<branch>" of opacity_parts = the model's split_opacity_parts, from the branch errors err_br (B, L, 16, H, W)), over
    the valid slots a, into parts / counts."""
    parts["merged"] = ((err * a).sum() / (valid * CHANNELS)).detach()
    counts["merged"] = valid
    for j, name in opacity_parts:
      parts[name] = ((err_br[:, :, j] * a[:, :, 0]).sum() / valid).detach()
      counts[name] = valid

  @staticmethod
  def _x0_parts(err, a, valid, t5, parts, counts):
    """training_loss's per-field and per-t-bucket means of the squared error err (B, L, C, H, W) over the valid slots a, into
    parts / counts."""
    for name, sl in X0_SLICES.items():
      dim = sl.stop - sl.start
      parts[name] = ((err[:, :, sl] * a).sum() / (valid * dim)).detach()
      counts[name] = valid
    for lo, hi in ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)):
      in_bucket = a * ((t5 >= lo) & (t5 < hi)).to(a.dtype)
      name = f"t{lo:g}-{min(hi, 1):g}"
      counts[name] = in_bucket.sum()
      parts[name] = ((err * in_bucket).sum() / (counts[name].clamp_min(1) * CHANNELS)).detach()

  @torch.no_grad()
  def xt_probe(self, image, hit, x0_raw, seeds, ts, gain_delta=0.01, geo=None):
    """The x_t reliance probe (diffusion.probe): does the x0 prediction use the noisy input, or only the image? Per volume and per
    shared timestep t in ts (every layer at t, as in the sampler), from x_t = (1 - t) x0 + t eps with the volume's own seeded noise
    (eval_noise: the validation loss's; invalid slots at the noise, through _net_input, as the model always sees them):
      err_model  the masked x0 error of the model's prediction (the head call of training_loss / sample, packing included), per
                 valid slot and channel, in normalized units
      err_copy   the same error of c(t) x_t, c = (1 - t) / ((1 - t)^2 + t^2): the best linear estimate of unit-variance data from
                 x_t alone (its error is t^2 / ((1 - t)^2 + t^2) on such data)
      gain       <x0_hat(x_t + delta) - x0_hat(x_t), delta> / |delta|^2 over the valid slots, delta = gain_delta z (z a seeded
                 standard normal on the valid slots, its own stream: not eps's): the prediction's response to its input (1 / (1 - t)
                 for "unshrink x_t", 0 for a prediction that ignores it); its two forwards in fp32 (autocast off), so a small delta
                 is not lost to bf16
    Returns {t: {"err_model", "err_copy", "gain", "valid"}}, each (B,) float32 on the device (valid: the volume's valid slots; a
    volume without any has NaN values). The volumes run one at a time (bounded memory, and each volume's values do not depend on
    the batch it came in); nothing draws from a global random stream. colour_noise separate: every channel at t, the model given
    t_c = t_g = t (the sampler's power gamma=1 path; err_copy's formula stays exact)."""
    device = image.device
    b, l = hit.shape[:2]
    x0_all = self.targets(x0_raw.to(device).float(), hit)                            # (B, L, C, H, W)
    out = {float(t): {k: torch.full((b,), float("nan"), device=device) for k in ("err_model", "err_copy", "gain", "valid")}
           for t in ts}
    fp32 = torch.autocast(device_type=device.type, enabled=False)
    for i in range(b):
      x0, h = x0_all[i:i + 1], hit[i:i + 1]
      feats = self._feats(image[i:i + 1])
      pack = self.pack(h)
      gi = None if geo is None else self._geo_once(geo[i:i + 1], pack)
      _, eps = self.eval_noise([seeds[i]], x0.shape, device)
      a = self.input_mask(h)[:, :, None].to(x0.dtype)                                # (1, L, 1, H, W)
      n = a.sum() * CHANNELS
      for t in ts:
        out[float(t)]["valid"][i] = a.sum()
      if n == 0:
        continue
      for t in ts:
        t = float(t)
        res = out[t]
        # the deterministic control (schedule.fixed_t) has no other timestep (as training_loss); its input has no x_t anyway
        t_in = torch.full((1, l), float(self.schedule.fixed_t) if self.schedule.fixed_t is not None else t, device=device)
        x_t = (1 - t) * x0 + t * eps
        head = lambda x, f=feats: self._head(f, self._net_input(a * x + (1 - a) * eps, a), t_in, pack, hit=h, geo=gi).float()
        masked_mse = lambda pred: ((pred - x0).square() * a).sum() / n
        res["err_model"][i] = masked_mse(head(x_t))
        res["err_copy"][i] = masked_mse((1 - t) / ((1 - t) ** 2 + t ** 2) * x_t)
        gen = torch.Generator(device=device).manual_seed(
          int(np.random.SeedSequence([int(seeds[i]), round(t * 1e6), 0x7874]).generate_state(1)[0]))   # 0x7874: "xt"
        delta = gain_delta * torch.randn(x0.shape, device=device, generator=gen) * a
        with fp32:
          f32 = feats.float()
          base = head(x_t.float(), f32)
          moved = head(x_t.float() + delta, f32)
        res["gain"][i] = ((moved - base) * delta).sum() / delta.square().sum()
    return out

  @torch.no_grad()
  def sample(self, image, hit, seeds=None, steps=None, project=None, floor=None, guidance=None, inject=None, t_min=0.0,
             lock=None, colour_schedule=None, hidden_shift=None, trajectory=None, hidden_shift_grid="visible",
             visible_steps=None, corrector_k=None, geo=None):
    """geo: the tokens' geometry descriptors (geo_inputs; diffusion.geo_desc only; every step's head call gets them).
    20 Euler steps of the flow from pure noise -> the Gaussian dict. The noise of volume i is a function of seeds[i] (default:
    eval_seed + i): reproducible. Invalid slots stay at the noise. project: applied to every step's x0 prediction before it is used
    (e.g. format_projection; the last step's x0 prediction is the output).
    guidance: classifier-free guidance (diffusion.cfg's keys; None: the model's, self.guidance). scale 1: the conditional
    prediction only (one forward per step, as without guidance); otherwise, at the steps whose t is in interval (inclusive):
    x0_u + scale * (x0_c - x0_u) on the raw (normalized) predictions of fields (null: all), before project and the decode's clamp
    (scale 0 on all fields: the unconditional prediction, one forward); outside the interval: the conditional prediction.
    inject: (x0, fields): before every model call, the state's channels of those fields (X0_FIELDS names) are replaced by the given
    normalized x0 (B, L, C, H, W) noised to the step's t along the sampler's own noise, (1 - t) x0 + t eps (the rectified-flow path from
    eps to x0, as in training); the other channels evolve as usual. The output keeps the model's own last prediction of those fields
    (an oracle test, e.g. ground-truth colours: eval_diffusion's inject_fields). x0 = "onestep": the model's own first prediction (the
    t = 1 call from the pure noise, i.e. the one-step sample) is the injected x0 from the second step on.
    t_min: the Euler step divides (x - x0_hat) by max(t, t_min). 0 (the default): divide by t itself, every step lands exactly on the
    straight path to x0_hat (the last step returns x0_hat). T_MIN_CLAMP (0.05, WT's clamp, the default before Nov 18 2026): with
    more than 1 / t_min steps the steps below t_min only partly denoise (at 50 steps ~1.4 % of the noise is left); <= 20 steps identical.
    lock: (x0, layers): those depth layers are held at the given normalized x0 (B, L, C, H, W) from the start and given to the model at
    t = 0 (clean) at every step; only the other layers are denoised (an oracle test, e.g. the ground-truth surface layer 0:
    eval_diffusion's lock_layers).
    colour_schedule (colour_noise separate models only; normalize_colour_schedule, None: power gamma 1 = t_c = t_g): the colour
    channels follow their own grid t_c (colour_schedule_ts) and the rest t_g = linspace(1, 0); each group takes the exact Euler step
    with its own dt (x - dt (x - x0_hat) / t), the model given (t_g, t_c) per layer. Once t_c is 0 the colour is fixed (its last
    step landed on that step's x0 prediction) and the model is given t_c = 0. Locked layers: both 0; inject: each channel at its own
    group's t; the guidance interval is checked on t_g.
    hidden_shift (alpha, None: lockstep): Modality Forcing's sampling schedule (arXiv 2606.13676, t_depth = f_alpha(t_rgb)) with
    the visible layer 0 as the leading stream: layer 0 follows t = linspace(1, 0) and layers 1.. follow the SD3 shift of it,
    t_h = alpha t / (1 + (alpha - 1) t) (alpha > 1: the occluded layers stay noisier, MF's default alpha 32); each layer takes the exact
    Euler step with its own dt, the model given the per-layer t; the guidance interval is checked on layer 0's t.
    hidden_shift_grid (with hidden_shift only): which stream's t the steps are uniform in. "visible" (the default, as above): layer 0
    on t = linspace(1, 0), layers 1.. on f_alpha(t). "hidden" (the flipped schedule): layers 1.. on tau = linspace(1, 0) and layer 0 on
    the inverse map f_{1/alpha}(tau) = tau / (alpha - (alpha - 1) tau) -- the same (t_visible, t_hidden) path, only the steps are placed
    uniformly in t_hidden (the visible layer denoises in the first few steps).
    trajectory (None: nothing extra; an observer only, the sample is the same with or without it): called as
    trajectory(step=k, t=t_k, x=x_k, x0_hat=x0_hat_k) at every step k = 0 .. steps - 1 with the state the model is given (normalized,
    (B, L, C, H, W), after inject / lock; k = 0: the pure noise), its per-layer schedule t (L,) (locked layers: the model is given 0)
    and the model's x0 prediction from it (after project), then once more with k = steps, the final state (the output's normalized
    x0) and x0_hat=None. The tensors are the sampler's own (not to be modified in place: copy them).
    corrector_k (K; diffusion.corrector models; None: 1 for a corrector model, 0 otherwise): Correction Training's sampler
    (Algorithm 2 of arXiv 2610.14136): at EVERY step the denoiser's prediction x0_hat = D(x_t, t) is replaced K times by the
    corrector's, x0_hat = C(x0_hat, t) (the state x_t, the per-layer t -- hidden_shift / visible_steps / lock's zeros -- and the
    noise at the invalid slots unchanged between the calls), then project and the usual Euler step use it (the trajectory hook's
    x0_hat is the corrected one; inject onestep takes the corrected one-step prediction). K = 0: the denoiser alone, exactly. Not
    with classifier-free guidance (scale != 1)."""
    if corrector_k is None:
      corrector_k = 1 if self.has_corrector else 0
    if int(corrector_k) != corrector_k or corrector_k < 0:
      raise ValueError(f"corrector_k must be an integer >= 0, got {corrector_k!r}")
    corrector_k = int(corrector_k)
    if corrector_k > 0 and not self.has_corrector:
      raise ValueError(f"corrector_k={corrector_k}: the model has no corrector (diffusion.corrector.enabled)")
    if trajectory is not None and self.colour_separate:
      raise ValueError("trajectory: not with a colour_noise separate model")
    if hidden_shift_grid not in ("visible", "hidden"):
      raise ValueError(f"hidden_shift_grid must be visible or hidden, got {hidden_shift_grid!r}")
    if visible_steps is not None:
      if hidden_shift is not None:
        raise ValueError("visible_steps: not with hidden_shift (two different per-layer schedules)")
      if colour_schedule is not None or self.colour_separate:
        raise ValueError("visible_steps: not with colour_schedule / a colour_noise separate model")
      if int(visible_steps) != visible_steps or not 1 <= int(visible_steps) <= (steps or self.steps):
        raise ValueError(f"visible_steps must be an integer in 1 .. steps ({steps or self.steps}), got {visible_steps!r}")
      visible_steps = int(visible_steps)
    if hidden_shift is not None and (colour_schedule is not None or self.colour_separate):
      raise ValueError("hidden_shift: not with colour_schedule / a colour_noise separate model")
    if hidden_shift is not None and not float(hidden_shift) > 0:   # (alpha 0: 0/0 = NaN schedules; < 0: meaningless)
      raise ValueError(f"hidden_shift (alpha) must be > 0, got {hidden_shift!r}")
    if colour_schedule is not None and not self.colour_separate:
      raise ValueError("colour_schedule: only for a diffusion.colour_noise.mode=separate model")
    if self.colour_separate:
      return self._sample_separate(image, hit, seeds, steps, project, floor, guidance, inject, t_min, lock,
                                   normalize_colour_schedule(colour_schedule), geo=geo)
    if guidance is None:
      guidance = self.guidance
    else:
      guidance = normalize_guidance(guidance)
      warn_guidance_without_dropout(guidance, self.cond_dropout_p)
    if corrector_k > 0 and guidance["scale"] != 1.0:
      raise ValueError("corrector_k > 0: not with classifier-free guidance (guidance scale != 1)")
    steps = steps or self.steps
    feats = self._feats(image)
    b, l = hit.shape[:2]
    seeds = seeds if seeds is not None else [self.eval_seed + i for i in range(b)]
    _, eps = self.eval_noise(seeds, (b, l, CHANNELS, *hit.shape[-2:]), image.device)
    a = self.input_mask(hit)[:, :, None].to(eps.dtype)
    x = eps
    ts = torch.linspace(1.0, 0.0, steps + 1, device=image.device)
    ts_l = ts[:, None].repeat(1, l)   # (steps + 1, L): every layer's t at every step
    if hidden_shift is not None:
      al = float(hidden_shift)
      if hidden_shift_grid == "visible":
        ts_l[:, 1:] = (al * ts / (1 + (al - 1) * ts))[:, None]
      else:   # flipped: the occluded layers on the uniform grid, layer 0 on f_{1/alpha}
        ts_l[:, 0] = ts / (al - (al - 1) * ts)
    if visible_steps is not None:   # layer 0 linear over the first V steps, then 0 (locked below); layers 1.. on ts
      ts_l[:, 0] = 0.0
      ts_l[:visible_steps + 1, 0] = torch.linspace(1.0, 0.0, visible_steps + 1, device=image.device)
    pack = self.pack(hit)   # the same tokens at every step
    geo = self._geo_once(geo, pack)
    if inject is not None:
      inj_x0, fields = inject
      onestep = isinstance(inj_x0, str)
      if onestep and inj_x0 != "onestep":
        raise ValueError(f"inject x0 must be a tensor or 'onestep', got {inj_x0!r}")
      on = torch.zeros(CHANNELS, dtype=torch.bool, device=x.device)
      for f in fields:
        on[X0_SLICES[f]] = True
      on = on[None, None, :, None, None]
      inj_x0 = None if onestep else inj_x0.to(x.dtype).expand_as(x)
    free = torch.ones(l, dtype=torch.bool, device=x.device)
    if lock is not None:
      lock_x0, lock_layers = lock
      free[list(lock_layers)] = False
      x = torch.where(free[None, :, None, None, None], x, lock_x0.to(x.dtype).expand_as(x))
    for i in range(steps):
      t = ts_l[i, 0]   # layer 0's t (the guidance interval's)
      t_l = ts_l[i][None].expand(b, l) if lock is None else torch.where(free[None], ts_l[i][None], torch.zeros_like(t)).expand(b, l)
      t5 = ts_l[i][None, :, None, None, None]   # per layer, for the state updates
      if inject is not None and inj_x0 is not None:   # (not into locked layers: they stay the clean lock x0 the model is told t = 0 for)
        x = torch.where(on & free[None, :, None, None, None], (1 - t5) * inj_x0 + t5 * eps, x)
      x_net = self._net_input(a * x + (1 - a) * eps, a)
      lo, hi = guidance["interval"]
      if guidance["scale"] != 1.0 and lo <= float(t) <= hi:
        x0_hat = self._guided_x0(feats, x_net, t_l, pack, guidance, hit=hit, geo=geo)
      else:
        x0_hat = self._head(feats, x_net, t_l, pack, hit=hit, geo=geo).float()
      for _ in range(corrector_k):   # Correction Training: K corrector calls on the raw prediction, x_t and t fixed
        x0_hat = self._correct(feats, x0_hat, eps, a, t_l, pack, hit=hit).float()
      if project is not None:
        x0_hat = project(x0_hat)
      if inject is not None and inj_x0 is None:   # "onestep": the first (t = 1) prediction is the injected x0 from now on
        inj_x0 = x0_hat.detach().clone()
      if trajectory is not None:
        trajectory(step=i, t=ts_l[i], x=x, x0_hat=x0_hat)
      dt = t5 - ts_l[i + 1][None, :, None, None, None]
      x_next = x - dt * (x - x0_hat) / (t5.clamp(min=t_min) if t_min > 0 else t5)
      move = free
      if visible_steps is not None and i >= visible_steps:   # layer 0 finished after step V: kept exactly (its dt is 0, its t 0)
        move = free.clone()
        move[0] = False
      x = x_next if move is free and lock is None else torch.where(move[None, :, None, None, None], x_next, x)
    if trajectory is not None:
      trajectory(step=steps, t=ts_l[steps], x=x, x0_hat=None)
    return self.decode(x, floor)

  @torch.no_grad()
  def _sample_separate(self, image, hit, seeds, steps, project, floor, guidance, inject, t_min, lock, cs, geo=None):
    """sample() for a colour_noise separate model (see there): the geometry channels on t_g, the colour channels on cs's t_c."""
    if guidance is None:
      guidance = self.guidance
    else:
      guidance = normalize_guidance(guidance)
      warn_guidance_without_dropout(guidance, self.cond_dropout_p)
    steps = steps or self.steps
    feats = self._feats(image)
    b, l = hit.shape[:2]
    seeds = seeds if seeds is not None else [self.eval_seed + i for i in range(b)]
    _, eps = self.eval_noise(seeds, (b, l, CHANNELS, *hit.shape[-2:]), image.device)
    a = self.input_mask(hit)[:, :, None].to(eps.dtype)
    x = eps
    ts_g, ts_c = colour_schedule_ts(cs, steps, device=image.device)
    colour = torch.zeros(CHANNELS, dtype=torch.bool, device=x.device)
    colour[X0_SLICES["sh_dc"]] = True
    colour = colour[None, None, :, None, None]
    pack = self.pack(hit)
    geo = self._geo_once(geo, pack)
    if inject is not None:
      inj_x0, fields = inject
      onestep = isinstance(inj_x0, str)
      if onestep and inj_x0 != "onestep":
        raise ValueError(f"inject x0 must be a tensor or 'onestep', got {inj_x0!r}")
      on = torch.zeros(CHANNELS, dtype=torch.bool, device=x.device)
      for f in fields:
        on[X0_SLICES[f]] = True
      on = on[None, None, :, None, None]
      inj_x0 = None if onestep else inj_x0.to(x.dtype).expand_as(x)
    free = torch.ones(l, dtype=torch.bool, device=x.device)
    if lock is not None:
      lock_x0, lock_layers = lock
      free[list(lock_layers)] = False
      x = torch.where(free[None, :, None, None, None], x, lock_x0.to(x.dtype).expand_as(x))

    def div(t):
      return t.clamp(min=t_min) if t_min > 0 else t

    for i in range(steps):
      tg, tc = ts_g[i], ts_c[i]
      t_l = torch.stack([tg, tc]).expand(b, l, 2)
      if lock is not None:
        t_l = torch.where(free[None, :, None], t_l, torch.zeros_like(t_l))
      t_ch = torch.where(colour, tc, tg)
      if inject is not None and inj_x0 is not None:   # (not into locked layers, as in sample)
        x = torch.where(on & free[None, :, None, None, None], (1 - t_ch) * inj_x0 + t_ch * eps, x)
      x_net = self._net_input(a * x + (1 - a) * eps, a)
      lo, hi = guidance["interval"]
      if guidance["scale"] != 1.0 and lo <= float(tg) <= hi:
        x0_hat = self._guided_x0(feats, x_net, t_l, pack, guidance, hit=hit, geo=geo)
      else:
        x0_hat = self._head(feats, x_net, t_l, pack, hit=hit, geo=geo).float()
      if project is not None:
        x0_hat = project(x0_hat)
      if inject is not None and inj_x0 is None:
        inj_x0 = x0_hat.detach().clone()
      x_g = x - (tg - ts_g[i + 1]) * (x - x0_hat) / div(tg)
      x_c = x - (tc - ts_c[i + 1]) * (x - x0_hat) / div(tc) if float(tc) > 0 else x   # finished colour: fixed
      x_next = torch.where(colour, x_c, x_g)
      x = x_next if lock is None else torch.where(free[None, :, None, None, None], x_next, x)
    return self.decode(x, floor)

  def sample_staged(self, image, hit, stages, seeds=None, steps=None, floor=None, t_min=0.0, geo=None, **kw):
    """Layer-staged sampling: stages = groups of depth layers (e.g. [[0], [1, 2, 3, 4, 5]]), denoised one group after the other, each
    over `steps` Euler steps. While a group is denoised, the earlier groups are held at their finished (normalized) state and given at
    t = 0, the later groups stay at the sampler's pure noise and are given at t = 1. Same noise (seeds) as sample(). Returns the
    Gaussian dict of the final state. Not for a diffusion.corrector model (no corrector_k here)."""
    if self.has_corrector:
      raise ValueError("sample_staged: not implemented for a diffusion.corrector model")
    b, l = hit.shape[:2]
    steps = steps or self.steps
    feats = self._feats(image)
    seeds = seeds if seeds is not None else [self.eval_seed + i for i in range(b)]
    _, eps = self.eval_noise(seeds, (b, l, CHANNELS, *hit.shape[-2:]), image.device)
    a = self.input_mask(hit)[:, :, None].to(eps.dtype)
    pack = self.pack(hit)
    geo = self._geo_once(geo, pack)
    x = eps.clone()
    ts = torch.linspace(1.0, 0.0, steps + 1, device=image.device)
    done = torch.zeros(l, dtype=torch.bool, device=x.device)
    for group in stages:
      act = torch.zeros(l, dtype=torch.bool, device=x.device)
      act[list(group)] = True
      for i in range(steps):
        t = ts[i]
        t_l = torch.where(act, t, torch.where(done, torch.zeros_like(t), torch.ones_like(t)))[None].expand(b, l)
        x_net = self._net_input(a * x + (1 - a) * eps, a)
        x0_hat = self._head(feats, x_net, t_l, pack, hit=hit, geo=geo).float()
        x_next = x - (t - ts[i + 1]) * (x - x0_hat) / (t.clamp(min=t_min) if t_min > 0 else t)
        x = torch.where(act[None, :, None, None, None], x_next, x)
      done |= act
    return self.decode(x, floor)

  def decode(self, x0, floor=None):
    """Normalized x0 (B, L, C, H, W) -> the Gaussian dict (differentiable inside the clamp range). floor: floor_context's (needed
    with scale_floor_mode add)."""
    if self.floor_add_px is not None and floor is None:
      raise ValueError("scale_floor_mode add: decode needs the floor context (GSDiffusionModel.floor_context)")
    return decode_x0(x0.float(), self.x0_mean, self.x0_std, self.x0_lo, self.x0_hi, clamp=self.decode_clamp, floor=floor,
                     opacity_form=self.opacity_form, opacity_eps=self.opacity_eps)

  def forward(self, inputs):
    """inputs: inputs()'s (image, hit, seeds, floor), or full_inputs()' with the geometry descriptors as a fifth element."""
    image, hit, seeds, floor = inputs[:4]
    geo = inputs[4] if len(inputs) > 4 else None
    if geo is None:
      return self.sample(image, hit, seeds, floor=floor)
    return self.sample(image, hit, seeds, floor=floor, geo=geo)


# ---------------------------------------------------------------------------
# EMA
# ---------------------------------------------------------------------------

class EMAWeights:
  """Exponential moving average of a module's trainable parameters (WT: decay 0.9995 after warmup). The decay ramps up as
  min(decay, (1 + n) / (10 + n)) over the first updates. Lives on the parameters' device, fp32."""

  def __init__(self, module, decay=0.9995, foreach=False):
    """foreach (speedups.foreach_ema): update with two foreach ops over all the tensors instead of a per-tensor loop -- the same
    mul then add on every element, bit for bit."""
    self.decay = float(decay)
    self.foreach = bool(foreach)
    self.updates = 0
    self.shadow = {n: p.detach().clone().float() for n, p in module.named_parameters() if p.requires_grad}
    self.stash = {}   # while applied(): the module's own tensors (a checkpoint saved then must hold these, not the average)

  @torch.no_grad()
  def update(self, module):
    self.updates += 1
    d = min(self.decay, (1 + self.updates) / (10 + self.updates))
    params = dict(module.named_parameters())
    if self.foreach:
      shadow, live = [], []
      for n, s in self.shadow.items():
        p = params[n]
        if s.device != p.device:   # the module moved to the GPU after the average was made
          s = self.shadow[n] = s.to(p.device)
        shadow.append(s)
        live.append(p.detach().float())
      torch._foreach_mul_(shadow, d)
      torch._foreach_add_(shadow, live, alpha=1 - d)
      return
    for n, s in self.shadow.items():
      if s.device != params[n].device:   # the module moved to the GPU after the average was made
        s = self.shadow[n] = s.to(params[n].device)
      s.mul_(d).add_(params[n].detach().float(), alpha=1 - d)

  @contextlib.contextmanager
  def applied(self, module):
    """Run with the averaged weights in the module; the live weights come back afterwards. The two tensors are swapped (the
    parameter's data points at the average and the average's slot keeps the live one's), no copy: nothing is allocated."""
    params = dict(module.named_parameters())
    try:
      with torch.no_grad():
        for n, s in self.shadow.items():
          p = params[n]
          if s.device != p.device or s.dtype != p.dtype:
            s = self.shadow[n] = s.to(p.device, p.dtype)
          self.stash[n] = p.data
          p.data = s
      yield
    finally:
      with torch.no_grad():
        for n, live in self.stash.items():
          params[n].data = live
      self.stash = {}

  def state_dict(self):
    return {"decay": self.decay, "updates": self.updates, "shadow": {n: s.cpu() for n, s in self.shadow.items()}}

  def load_state_dict(self, state):
    self.updates = int(state["updates"])
    missing = sorted(set(self.shadow) - set(state["shadow"]))
    unexpected = sorted(set(state["shadow"]) - set(self.shadow))
    if missing:   # runs before Lightning loads the model's weights: the copy made at __init__, not the checkpoint's weights
      log.warning(
        "EMA checkpoint has no average for %d parameters, they keep their initial copy (not the checkpoint's weights): %s",
        len(missing), missing)
    if unexpected:
      log.warning("EMA checkpoint has %d parameters the model no longer has, dropped: %s", len(unexpected), unexpected)
    for n, s in state["shadow"].items():
      if n in self.shadow:
        self.shadow[n].copy_(s.to(self.shadow[n].device))


class SpikeSkip:
  """WT's loss-spike filter: a loss above `factor` times the running average of the accepted losses is skipped (no
  optimizer step). A non-finite loss is always skipped and never enters the average. The filter only skips spikes once
  `warmup` losses have been accepted -- counted by the filter itself and checkpointed with it, so a chained resume keeps
  its average and does not restart the warmup. factor None: off, nothing is skipped (the average of the finite losses is
  still kept, for logging)."""

  def __init__(self, factor=4.0, decay=0.99, warmup=200):
    self.factor = None if factor is None else float(factor)
    self.decay = float(decay)
    self.warmup = int(warmup)
    self.average = None   # running average of the accepted losses
    self.accepted = 0     # losses folded into it
    self.nonfinite = 0    # non-finite losses seen (all skipped)

  def check(self, value):
    """True: skip this loss. False: it is accepted and folded into the average."""
    value = float(value)
    if not math.isfinite(value):
      self.nonfinite += 1
      return self.factor is not None   # off: the step goes ahead, but the average stays finite
    if self.factor is not None and self.accepted >= self.warmup and value > self.factor * self.average:
      return True
    self.average = value if self.average is None else self.decay * self.average + (1 - self.decay) * value
    self.accepted += 1
    return False

  def state_dict(self):
    return {"average": self.average, "accepted": self.accepted, "nonfinite": self.nonfinite}

  def load_state_dict(self, state):
    # factor/decay/warmup stay the config's, so a resumed run can change them
    self.average = state["average"]
    self.accepted = int(state["accepted"])
    self.nonfinite = int(state.get("nonfinite", 0))
