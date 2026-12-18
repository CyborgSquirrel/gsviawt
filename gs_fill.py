"""diffusion.fill: smooth (push-pull) filling of the x0 parameter maps, as the fill/split spectral analysis measured them
(bla/fill_split_spectra/fs_compute.py: push_pull, fill_layer and its T1 / whole-layer passes, moved here unchanged).

Per grid, on the raw x0 encode_grid gives (CHANNELS, L, H, W), float64, every layer on its own, every channel on its own:
  1. free hit slots (free: dead = fitted opacity < opacity_threshold | importance = dead | the least important prune_frac of the
     grid's Gaussians): push-pull filled from the KEPT hit slots, then their opacity logit set to OFF_LOGIT (-7: the encoding's
     clamp, sigmoid 9.1e-4 < gsplat's 1/255 cutoff -- off, invisible). free none: no such pass.
  2. nohit: the slots without a depth-peel hit push-pull filled from ALL hit slots (the freed ones with their pass-1 values
     included); the opacity there is the filled value (never rendered).
Push-pull (Gortler et al. 1996): pull = 2x2 averages weighted by the source mask down to 1x1 (coarse weight min(1, sum w));
push = bilinear upsample, fine = w v + (1 - w) up. Quaternions are sign-aligned to the layer's mean axis (Markley: principal
eigenvector of sum q q^T over the sources) before the averaging, renormalized and put back to w >= 0 after (an average that
cancels: the mean axis). A layer without any source slot: its holes 0.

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

import grid_io

OFF_LOGIT = -7.0                 # = -gs_diffusion.OPACITY_LOGIT_CLAMP
QUAT = slice(4, 8)
FILL_MODES = ("off", "on")
FILL_FREES = ("none", "dead", "importance")
FILL_DEFAULTS = dict(mode="off", nohit=True, free="none", opacity_threshold=0.01, prune_frac=0.5, masks=None)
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
  return "".join(parts)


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


def fill_layers(x, src, dst, pyramid_dtype=None):
  """x (N, C, H, W) raw x0 maps (one layer each), src / dst (N, H, W) bool -> x with its dst slots filled from its src slots
  (a new tensor; the other slots unchanged). fs_compute.fill_layer per map: quaternions sign-aligned to the map's mean axis
  (principal eigenvector of sum q q^T over src) before the push-pull, renormalized (an average that cancels: the mean axis) and
  put back to w >= 0 after; a map with dst but no src: its dst 0. pyramid_dtype: the push-pull's dtype (None: x's); the sign
  alignment and the renormalization stay in x's."""
  out = x.clone()
  has_src, has_dst = src.flatten(1).any(1), dst.flatten(1).any(1)
  for i in torch.nonzero(has_dst & ~has_src)[:, 0].tolist():
    out[i] = torch.where(dst[i][None], torch.zeros_like(out[i]), out[i])
  idx = torch.nonzero(has_dst & has_src)[:, 0]
  if not len(idx):
    return out
  y, s, d = x[idx].clone(), src[idx], dst[idx]
  q = y[:, QUAT]                                                  # (n, 4, H, W)
  ev = torch.linalg.eigh(torch.einsum("nihw,njhw->nij", q * s[:, None].to(q.dtype), q))[1][..., -1]   # (n, 4)
  sign = torch.where(torch.einsum("ni,nihw->nhw", ev, q) < 0, -1.0, 1.0).to(q.dtype)
  y[:, QUAT] = q * sign[:, None]
  f = push_pull(y if pyramid_dtype is None else y.to(pyramid_dtype), s).to(y.dtype)
  qf = f[:, QUAT]
  nq = qf.norm(dim=1, keepdim=True)
  qf = torch.where(nq > 1e-6, qf / nq.clamp_min(1e-12), ev[:, :, None, None].expand_as(qf))
  f[:, QUAT] = torch.where(qf[:, :1] < 0, -qf, qf)
  out[idx] = torch.where(d[:, None], f, x[idx])
  return out


def fill_x0(x0, hit, free=None, nohit=True, dtype=FILL_DTYPE, pyramid_dtype=None):
  """The fill of one grid's raw x0 (C, L, H, W) (tensor, any float dtype, any device): free (L, H, W) bool (None: no free slots)
  filled from the kept hit slots and set to OFF_LOGIT; then (nohit) the slots without a hit filled from all hit slots
  (fs_compute.run_one's T1 and whole-layer passes). -> (C, L, H, W) float32. pyramid_dtype: the push-pulls' (float32 by default:
  float64 is ~18x slower on consumer GPUs; the result is fs_compute's (float64) to ~1e-6, tests/test_smooth_fill.py)."""
  hit = hit.to(x0.device, torch.bool)
  x = x0.to(dtype).transpose(0, 1)                                # (L, C, H, W)
  if free is not None:
    free = free.to(x0.device, torch.bool)
    x = fill_layers(x, hit & ~free, free, pyramid_dtype)
    x[:, 0] = torch.where(free, torch.full_like(x[:, 0], OFF_LOGIT), x[:, 0])
  if nohit:
    x = fill_layers(x, hit, ~hit, pyramid_dtype)
  return x.transpose(0, 1).float().contiguous()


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


def apply_fill(x0, grid, hit, fill, ref=None):
  """encode_grid's raw x0 (C, L, H, W) float32 numpy of `grid` -> the filled x0 (float32 numpy, on the CPU; fill off: x0 itself).
  hit (L, H, W) bool."""
  f = normalize_fill(fill)
  if f["mode"] == "off":
    return x0
  free = free_dense(grid, f, ref)
  return fill_x0(torch.from_numpy(np.asarray(x0)), torch.as_tensor(np.asarray(hit, bool)),
                 None if free is None else torch.from_numpy(free), f["nohit"]).numpy()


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
