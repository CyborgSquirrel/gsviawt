#!/usr/bin/env python3
"""Smoothness-regularized fine-tune of a shard's fitted grids (bla/smooth_reg/README.md: setting "pair (a), 50 %, delta 1, 1000
steps"), into a NEW packed grids file; the input file is only read.

Per grid (mesh M, training view V): the dataset fitter's per-view fine-tune (anchored_3dgs.finetune: the 45 training views'
cameras, the grid's own fit config from its config_json -- lrs, loss.background color, lambda_dssim, offset lr pos_lr_start ->
pos_lr_end over the run, AdamW offset weight decay --, fresh Adam), `steps` steps, started from the STORED grid, plus

  lam * sum_g w_g mean_{pairs, channels} Huber_delta(Delta_g / s_g)

over the 4-neighbour (right, down) slot pairs of one depth-peel layer of view V kept when |z_i - z_j| <= k_surf x min footprint
(footprint = z / fx of the depth-peel point, depth intrinsics), groups (camera frame of view V, gauge-free):
  opacity  logit clamped to +-7; pairs with either logit < cull (gsplat's 1/255 cull) dropped, decided every step (detached)
  shape_a  log-covariance logm(Sigma / foot^2) = Rc diag(2 log(s / foot)) Rc^T (log-scales floored at log 0.1), elementwise
           (no batched matmuls), 6 components (diagonal, sqrt2 x off-diagonal)
  offset   (mean - depth-peel point) in the camera frame / footprint
s_g = the per-channel dataset std of each quantity (conf, from bla/smooth_reg/stats.json). lam per grid: frac x L0 / P0, L0 = the
stored grid's mean photometric loss over the training views (one fixed colour-background draw per view), P0 = its penalty.
means_original (the offset's weight-decay target) = view V's depth-peel point (the merged anchor is not stored).
Held-out views (regression.held_views, 45-49) are never used for training; their PSNR (over black) is logged before / after.

Modes (one Hydra entry point):
  finetune  every grid of the meshes of this worker (sorted meshes [worker::num_workers]) -> <out_dir>/grids_sparse/<name>.h5
            (the input group's attrs + datasets, the five fields replaced, + attr smooth_finetune; <name>.h5.tmp -> rename) and
            <out_dir>/_smooth/<name>.json (lam, L0, P0, penalty, PSNRs, timing). Resumable per view (a finished view's file is
            skipped), each mesh's 50 views loaded once. deadline (unix s): no new grid is started after deadline - margin_s.
  pack      all grids present -> grid_io.pack_dir -> <out_dir>/grids.h5 (verified bit-identical), summary json, the staging
            dir deleted (delete_staging)
  validate  n_validate grids: re-read from both packed files, render the held-out views (PSNR original vs smoothed, checked
            against the fine-tune's own numbers) and copy them (+ their rows' depth peel / camera) into <out_dir>/sample.h5

    python smooth_finetune.py grids=<shard>/anchored_wd0.3_rbg/grids.h5 source_h5=<render.h5> \
        out_dir=<shard>/anchored_wd0.3_rbg_smooth50 shard_id=4 [worker=0 num_workers=3] [mode=pack|validate]
"""

import json
import logging
import os
import shutil
import time

import h5py
import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

import grid_io

log = logging.getLogger(__name__)

GROUPS = ("opacity", "shape_a", "offset")
SQRT2 = float(np.sqrt(2.0))


# ---------------------------------------------------------------------------------------------------------------- penalty

GATES = ("peel", "dist3d", "none")


class Geo:
  """View V's geometry of a grid's rows (grid.idx order): world -> camera rotation R, depth-peel points (camera frame and world),
  footprints, the neighbour pairs (I, J) the penalty may use. Candidates: 4-neighbour slots of one depth-peel layer, both hit.
  gate (bla/smooth_gate):
    peel   (default): candidates kept iff |z_i - z_j| <= k_surf x min(foot_i, foot_j), z = the slots' depth-peel depths; fixed
    dist3d: all candidates here; penalty() keeps a pair only while |mean_i - mean_j| <= gate_k x min(foot_i, foot_j) (the two
            Gaussians' CURRENT centres, footprints at the peel depth), re-decided every call, detached
    none:   all candidates, no depth / distance check."""

  def __init__(self, idx, valid_shape, xyz_cam, fx, R, t, k_surf, device, gate="peel", gate_k=2.0):
    if gate not in GATES:
      raise ValueError(f"smooth gate must be one of {GATES}, got {gate!r}")
    self.gate, self.gate_k = str(gate), float(gate_k)
    li, yi, xi = (np.asarray(a, np.int64) for a in idx)
    xyz_cam = np.asarray(xyz_cam, np.float64)
    R = np.asarray(R, np.float64)
    self.foot_np = xyz_cam[:, 2] / float(fx)
    world = (xyz_cam - np.asarray(t, np.float64)) @ R           # x_cam = R x_world + t
    self.anchor = torch.tensor(world, device=device, dtype=torch.float32)
    self.R = torch.tensor(R, device=device, dtype=torch.float32)
    self.foot = torch.tensor(self.foot_np, device=device, dtype=torch.float32)
    L, H, W = valid_shape
    slot = -np.ones((L, H, W), np.int64)
    slot[li, yi, xi] = np.arange(len(li))
    I, J = [], []
    for a, b in ((slot[:, :, :-1], slot[:, :, 1:]), (slot[:, :-1, :], slot[:, 1:, :])):
      m = (a >= 0) & (b >= 0)
      I.append(a[m]); J.append(b[m])
    I, J = np.concatenate(I), np.concatenate(J)
    z = xyz_cam[:, 2]
    if gate == "peel":
      keep = np.abs(z[I] - z[J]) <= float(k_surf) * np.minimum(self.foot_np[I], self.foot_np[J])
    else:
      keep = np.ones(len(I), bool)
    self.n_pairs_all, self.n_pairs = len(I), int(keep.sum())   # dist3d: n_pairs = candidates (active ones: n_active)
    self.n_active = None   # dist3d: the last penalty() call's active pair count (detached 0-d tensor; no sync)
    self.I = torch.tensor(I[keep], device=device)
    self.J = torch.tensor(J[keep], device=device)


def quat_matrix(q):
  q = F.normalize(q, dim=-1)
  w, x, y, z = q.unbind(-1)
  return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                      2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                      2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)


def log_cov(quats, log_scales, R, elementwise=True):
  """(N, 6) camera-frame log-covariance components (diag, sqrt2 x off-diag) of R Rq diag(2 ls) Rq^T R^T."""
  Rq = quat_matrix(quats)
  if elementwise:
    Rc = (R[None, :, :, None] * Rq[:, None, :, :]).sum(2)
    Lc = (Rc[:, :, None, :] * (2 * log_scales)[:, None, None, :] * Rc[:, None, :, :]).sum(-1)
  else:
    Rc = R[None] @ Rq
    Lc = Rc @ torch.diag_embed(2 * log_scales) @ Rc.transpose(1, 2)
  return torch.stack([Lc[:, 0, 0], Lc[:, 1, 1], Lc[:, 2, 2], SQRT2 * Lc[:, 0, 1], SQRT2 * Lc[:, 0, 2], SQRT2 * Lc[:, 1, 2]], -1)


def quantities(flat, geo, log_floor=float(np.log(0.1)), elementwise=True):
  """-> {group: (N, c)} in the penalty's units (before / s_g)."""
  ls = torch.clamp(flat["scales"] - torch.log(geo.foot)[:, None], min=log_floor)
  return {"opacity": flat["opacities"].clamp(-7, 7)[:, None],
          "shape_a": log_cov(flat["quats"], ls, geo.R, elementwise),
          "offset": (flat["offset"] @ geo.R.T) / geo.foot[:, None]}


KINDS = ("pair", "blur")


def blur_table(idx, valid_shape, z, foot, k_surf, radius, sigma, device):
  """Neighbour rows + normalized weights ((N, (2r+1)^2) each) of the depth-gated, masked Gaussian blur around every slot
  (bla/smooth_blur): the (2r+1)^2 window of the slot's own depth-peel layer, hit slots only, kept iff |z_j - z_c| <= k_surf x
  foot_c (the centre's footprint; the centre itself always), weight exp(-(dx^2 + dy^2) / (2 sigma^2)), normalized by the kept weights.
  Window cells not kept point at the centre with weight 0. z, foot: the slots' depth-peel depth and footprint (grid.idx order)."""
  li, yi, xi = (np.asarray(a, np.int64) for a in idx)
  z, foot = np.asarray(z, np.float64), np.asarray(foot, np.float64)
  L, H, W = valid_shape
  n = len(li)
  slot = -np.ones((L, H, W), np.int64)
  slot[li, yi, xi] = np.arange(n)
  self_ = np.arange(n)
  rows, wts = [], []
  for dy in range(-radius, radius + 1):
    for dx in range(-radius, radius + 1):
      y, x = yi + dy, xi + dx
      ok = (y >= 0) & (y < H) & (x >= 0) & (x < W)
      j = np.full(n, -1, np.int64)
      j[ok] = slot[li[ok], y[ok], x[ok]]
      ok = j >= 0
      ok[ok] &= np.abs(z[j[ok]] - z[ok]) <= float(k_surf) * foot[ok]
      rows.append(np.where(ok, j, self_))
      wts.append(ok * np.exp(-0.5 * (dx * dx + dy * dy) / float(sigma) ** 2))
  rows, wts = np.stack(rows, 1), np.stack(wts, 1)
  wts /= wts.sum(1, keepdims=True)
  return torch.tensor(rows, device=device), torch.tensor(wts, device=device, dtype=torch.float32)


def blur_penalty(flat, geo, s, delta, weights, blur, elementwise=True):
  """kind blur: sum_g w_g mean_{slots, channels} Huber_delta(v_g - stopgrad(blur(v_g))), v_g = quantity_g / s_g, over ALL slots
  (culled Gaussians included; no cull drop). blur = blur_table(...). -> (total, {group: detached value})."""
  q = quantities(flat, geo, elementwise=elementwise)
  rows, wts = blur
  tot, parts = flat["opacities"].new_zeros(()), {}
  for g, w in weights.items():
    if not w:
      continue
    v = q[g] / s[g]
    with torch.no_grad():
      t = (v[rows] * wts[..., None]).sum(1)
    h = F.huber_loss(v, t, delta=delta, reduction="mean")
    parts[g] = h.detach()
    tot = tot + float(w) * h
  return tot, parts


def penalty(flat, geo, s, delta, weights, cull, elementwise=True, kind="pair", blur=None):
  """sum_g w_g mean_{pairs, channels} Huber_delta(Delta_g / s_g); opacity pairs with a culled end (logit < cull) dropped.
  geo.gate dist3d: only the pairs whose current centres (flat offset + geo.anchor) are within gate_k x min footprint (detached,
  every call; the mean is over these active pairs). kind blur: blur_penalty (blur = its table; cull unused).
  -> (total, {group: detached value})."""
  if kind == "blur":
    return blur_penalty(flat, geo, s, delta, weights, blur, elementwise)
  if kind != "pair":
    raise ValueError(f"penalty kind must be one of {KINDS}, got {kind!r}")
  q = quantities(flat, geo, elementwise=elementwise)
  tot, parts = flat["opacities"].new_zeros(()), {}
  I0, J0 = geo.I, geo.J
  if getattr(geo, "gate", "peel") == "dist3d":
    with torch.no_grad():
      m = flat["offset"].detach() + geo.anchor
      ok = (m[I0] - m[J0]).norm(dim=-1) <= geo.gate_k * torch.minimum(geo.foot[I0], geo.foot[J0])
      geo.n_active = ok.sum()
    I0, J0 = I0[ok], J0[ok]
  for g, w in weights.items():
    if not w:
      continue
    v = q[g] / s[g]
    I, J = I0, J0
    if g == "opacity":
      with torch.no_grad():
        ok = (flat["opacities"][I] >= cull) & (flat["opacities"][J] >= cull)
      I, J = I[ok], J[ok]
    h = F.huber_loss(v[I], v[J], delta=delta, reduction="mean") if len(I) else v.sum() * 0
    parts[g] = h.detach()
    tot = tot + float(w) * h
  return tot, parts


def calibrate_lam(frac, L0, P0, min_p0):
  """lam = frac x L0 / P0 (the penalty is `frac` of the photometric loss at the start); 0 when P0 < min_p0 (no pairs to smooth)."""
  return 0.0 if P0 < min_p0 else float(frac) * float(L0) / float(P0)


# ---------------------------------------------------------------------------------------------------------------- grids

def from_grid(rows, anchor, device):
  """A grid's rows -> the fitter's flat params (offset from anchor, log-scales, quats, opacity logits, sh0)."""
  from gaussians import SH_C0
  t = lambda a: torch.tensor(np.ascontiguousarray(a), device=device, dtype=torch.float32)
  op = t(rows["gaussian_opacities"]).clamp(1e-6, 1 - 1e-6)
  return {"means_original": anchor.clone(), "offset": t(rows["gaussian_means"]) - anchor,
          "scales": torch.log(t(rows["gaussian_scales"])), "quats": t(rows["gaussian_quats"]),
          "opacities": torch.log(op / (1 - op)), "sh0": ((t(rows["gaussian_colors"]) - 0.5) / SH_C0)[:, None, :]}


def to_rows(flat):
  """flat params -> grid rows with fit_3dgs.save_output_layered's conventions (normalized quats, no sign flip; sigmoid opacity;
  colours SH_C0 sh0 + 0.5 clipped at 0), float32 numpy."""
  from gaussians import SH_C0
  p = {k: flat[k].detach().float().cpu().numpy() for k in ("offset", "scales", "quats", "opacities", "sh0")}
  means = flat["means_original"].detach().float().cpu().numpy() + p["offset"]
  quats = p["quats"] / np.linalg.norm(p["quats"], axis=-1, keepdims=True)
  return {"gaussian_means": means.astype(np.float32), "gaussian_scales": np.exp(p["scales"]).astype(np.float32),
          "gaussian_quats": quats.astype(np.float32),
          "gaussian_opacities": (1.0 / (1.0 + np.exp(-p["opacities"]))).astype(np.float32),
          "gaussian_colors": np.clip(SH_C0 * p["sh0"][:, 0, :] + 0.5, 0.0, None).astype(np.float32)}


def write_grid(path, src, rows, extra_attrs):
  """A sparse grid file at path: src's (a packed file's grid group) attrs with their HDF5 types and its mask / offsets values, the
  five fields = rows (float32, one chunk, ROW_CODEC, src's dataset attrs), + extra_attrs. Written to path + '.tmp', fsynced, read
  back, renamed."""
  n = len(src["gaussian_opacities"])
  for k, c in grid_io.FIELDS:
    want = (n,) + ((c,) if c > 1 else ())
    if rows[k].dtype != np.float32 or rows[k].shape != want or not np.isfinite(rows[k]).all():
      raise ValueError(f"{path}: {k} must be finite float32 {want}, got {rows[k].dtype} {rows[k].shape}")
  tmp = path + ".tmp"
  try:
    with h5py.File(tmp, "w") as f:
      grid_io._copy_attrs(src, f)
      for k, v in extra_attrs.items():
        f.attrs[k] = v
      m = src["layer_valid_lhw"]
      l, h, w = m.shape
      d = f.create_dataset("layer_valid_lhw", data=m[()], chunks=(1, h, w), **grid_io.MASK_CODEC)
      grid_io._copy_attrs(m, d)
      d = f.create_dataset("layer_offsets", data=src["layer_offsets"][()])
      grid_io._copy_attrs(src["layer_offsets"], d)
      for k, _ in grid_io.FIELDS:
        r = rows[k]
        d = f.create_dataset(k, data=r, **(dict(chunks=r.shape, **grid_io.ROW_CODEC) if len(r) else {}))
        grid_io._copy_attrs(src[k], d)
      extra = set(src) - set(grid_io.SPARSE_DATASETS)
      if extra:
        raise ValueError(f"{path}: the source grid has extra datasets {sorted(extra)}")
    grid_io._fsync(tmp)
    g = grid_io.read_grid(tmp)
    assert all(np.array_equal(g.rows[k], rows[k]) for k in grid_io.FIELD_NAMES)
    os.replace(tmp, path)
  finally:
    if os.path.exists(tmp):
      os.remove(tmp)


# ---------------------------------------------------------------------------------------------------------------- data

def load_mesh(h5_path, rows, train, held, device):
  """The mesh's views (anchored_3dgs.load_view, + depth intrinsics) -> cams (training views), held cams, per-view extras."""
  import anchored_3dgs as an
  with h5py.File(h5_path, "r") as f:
    views = {v: an.load_view(f, rows[v]) for v in train + held}
    for v in views:
      views[v]["Kd"] = np.asarray(f["depth_intrinsics"][rows[v]]).astype(np.float64)
      views[v]["depth"] = np.asarray(f["depth_peel"][rows[v]])
  cams = an.Cameras([views[v] for v in train], device)
  held_cams = an.Cameras([views[v] for v in held], device)
  scene_extent = an.scene_extent_of(np.stack([views[v]["pose"] for v in train]))
  return views, cams, held_cams, scene_extent


def view_geo(view, grid, k_surf, device, pc=None):
  """Geo of a grid from its own view's depth peel; checks the grid's slots == the view's hits. pc (PenCfg) of kind blur: also
  geo.blur = blur_table(...) of the slots."""
  depth = view["depth"]                                    # (H, W, L)
  valid = depth > 0
  if grid.valid.shape != tuple(np.transpose(valid, (2, 0, 1)).shape) or not np.array_equal(grid.valid, valid.transpose(2, 0, 1)):
    raise RuntimeError("grid slots != the view's depth-peel hits")
  li, yi, xi = grid.idx
  z = depth[yi, xi, li].astype(np.float64)
  Kd = view["Kd"]
  x = ((xi + 0.5) - Kd[0, 2]) / Kd[0, 0] * z
  y = ((yi + 0.5) - Kd[1, 2]) / Kd[1, 1] * z
  xyz = np.stack([x, y, z], 1)
  vm = view["viewmat"].astype(np.float64)                  # OpenCV world -> camera
  geo = Geo(grid.idx, grid.valid.shape, xyz, Kd[0, 0], vm[:3, :3], vm[:3, 3], k_surf, device)
  # the world points must be load_view's (unproject_depth_peel) ones
  pts = np.zeros(valid.shape + (3,))
  pts[view["v"], view["u"], view["layer"]] = view["points"]
  err = np.abs(geo.anchor.cpu().numpy() - pts[yi, xi, li]).max() / max(float(np.abs(pts).max()), 1e-9)
  if err > 1e-4:
    raise RuntimeError(f"depth-peel points disagree with unproject_depth_peel (rel err {err:.2g})")
  if pc is not None and pc.kind == "blur":
    geo.blur = blur_table(grid.idx, grid.valid.shape, z, geo.foot_np, k_surf, pc.blur_radius, pc.blur_sigma, device)
  return geo


def psnr_views(p, cams, ids):
  return [float(-10 * torch.log10((cams.render(p, i)[0].clamp(0, 1) - cams.gt[i]).pow(2).mean())) for i in ids]


# ---------------------------------------------------------------------------------------------------------------- fine-tune

def finetune(flat, cams, fit, scene_extent, steps, lam, geo, s, pc, rng, gen, fast=True, packed=True):
  """anchored_3dgs.finetune + lam * penalty, in place. -> (photometric (steps,), penalty (steps,)) numpy.
  fast: smooth_fast.finetune (same math and random draws, fused / compiled / sync-free step, ~2x faster); False: the reference
  loop below. packed: gsplat packed mode (fast path only; False: 5-12 % less GPU time per step, same result to float noise)."""
  if fast:
    import smooth_fast
    pen_fn = None
    if pc.kind == "blur" and lam > 0:   # (the fast loop with the eager blur penalty; pair: smooth_fast's FastPenalty)
      pen_fn = lambda f: penalty(f, geo, s, pc.delta, pc.weights, pc.cull, pc.elementwise, "blur", geo.blur)
    return smooth_fast.finetune(flat, cams, fit, scene_extent, steps, lam, geo, s, pc, rng, gen, packed=packed, penalty_fn=pen_fn)
  import anchored_3dgs as an
  from module import DSSIMLoss
  background = an.check_background(fit)
  params = {k: flat[k].requires_grad_(True) for k in an.PARAM_KEYS}
  lrs = {k: float(fit.lr[k]) for k in an.PARAM_KEYS}
  lrs["offset"] *= scene_extent
  opt = an.make_adam(params, lrs, fit.lr.offset_weight_decay)
  dssim = DSSIMLoss().to(cams.gt.device)
  views = list(range(len(cams)))
  photo_log, pen_log = [], []
  for it in range(1, steps + 1):
    cam = int(rng.choice(views))
    rgb, gt = an.step_target(cams, an.flat_render_params(flat), cam, background, gen)
    photo = an.photometric(dssim, rgb, gt, float(fit.loss.lambda_dssim))
    opt["offset"].param_groups[0]["lr"] = lrs["offset"] * an.exp_factor(it, steps, float(fit.finetune.pos_lr_start),
                                                                          float(fit.finetune.pos_lr_end))
    loss = photo
    if lam > 0:
      pen, _ = penalty(flat, geo, s, pc.delta, pc.weights, pc.cull, pc.elementwise, pc.kind, getattr(geo, "blur", None))
      loss = photo + lam * pen
      pen_log.append(pen.detach())
    for o in opt.values():
      o.zero_grad(set_to_none=True)
    loss.backward()
    for o in opt.values():
      o.step()
    photo_log.append(photo.detach())
  for k in an.PARAM_KEYS:
    flat[k] = flat[k].detach()
  return (torch.stack(photo_log).cpu().numpy() if photo_log else np.zeros(0),
          torch.stack(pen_log).cpu().numpy() if pen_log else np.zeros(0))


class PenCfg:
  """kind pair (default): the pair penalty; keep_culled: its opacity pairs with a culled end are NOT dropped (cull = -inf).
  kind blur: blur_penalty over every slot (blur_radius, blur_sigma; culled Gaussians included, cull unused)."""

  def __init__(self, cfg):
    self.delta, self.cull, self.elementwise = float(cfg.delta), float(cfg.cull), bool(cfg.elementwise)
    self.kind, self.keep_culled = str(cfg.get("kind", "pair")), bool(cfg.get("keep_culled", False))
    if self.kind not in KINDS:
      raise SystemExit(f"kind must be one of {KINDS}, got {self.kind!r}")
    if self.keep_culled:
      self.cull = float("-inf")
    self.blur_radius, self.blur_sigma = int(cfg.get("blur_radius", 2)), float(cfg.get("blur_sigma", 3.0))
    self.weights = {g: float(w) for g, w in cfg.weights.items() if g in GROUPS}
    if set(cfg.weights) - set(GROUPS):
      raise SystemExit(f"weights: unknown groups {sorted(set(cfg.weights) - set(GROUPS))} (known {GROUPS})")


def fit_config(group):
  """The grid's own fit config (its config_json's anchored block: lr, loss, finetune, regression, val_fraction)."""
  c = json.loads(group.attrs["config_json"])
  a = c["anchored"] if "anchored" in c and "lr" in c["anchored"] else c
  return OmegaConf.create({k: a[k] for k in ("lr", "loss", "finetune", "regression", "val_fraction")})


def one_grid(cfg, sh, m, v, name, ref, views, cams, held_cams, scene_extent, train, held, s, pc, device, out):
  import anchored_3dgs as an
  t0 = time.perf_counter()
  g = grid_io.read_grid(ref)
  src = grid_io.packed_file(ref.path)[ref.group]
  if int(g.attrs["mesh_index"]) != m or int(g.attrs["primary_view_in_mesh"]) != v:
    raise RuntimeError(f"{name}: attrs mesh {g.attrs['mesh_index']} view {g.attrs['primary_view_in_mesh']}")
  fit = fit_config(src)
  if str(fit.loss.background) != "color" or [int(x) for x in fit.regression.held_views] != held:
    raise RuntimeError(f"{name}: fit config background {fit.loss.background} held {fit.regression.held_views}")
  if abs(float(g.attrs["scene_extent"]) - scene_extent) > 1e-4 * scene_extent:
    raise RuntimeError(f"{name}: scene_extent {g.attrs['scene_extent']} != {scene_extent}")
  geo = view_geo(views[v], g, cfg.k_surf, device, pc)
  flat = from_grid(g.rows, geo.anchor, device)
  j = train.index(v)
  blur = getattr(geo, "blur", None)
  key = [int(sh), int(m), int(v)]
  with torch.no_grad():
    p = an.flat_render_params(flat)
    from module import DSSIMLoss
    dssim = DSSIMLoss().to(device)
    gen0 = an.noise_generator(device, [12345] + key)
    L0 = float(np.mean([float(an.photometric(dssim, *an.step_target(cams, p, i, "color", gen0), float(fit.loss.lambda_dssim)))
                        for i in range(len(cams))]))
    P0, parts0 = penalty(flat, geo, s, pc.delta, pc.weights, pc.cull, pc.elementwise, pc.kind, blur)
    P0 = float(P0)
    psnr0 = {"held": psnr_views(p, held_cams, range(len(held_cams))), "anchor": psnr_views(p, cams, [j])[0]}
  lam = calibrate_lam(cfg.frac, L0, P0, cfg.min_p0)
  rng = np.random.default_rng([int(cfg.seed)] + key)
  gen = an.noise_generator(device, [int(cfg.seed)] + key)
  torch.cuda.synchronize(); t1 = time.perf_counter()
  with torch.enable_grad():
    photo, pen = finetune(flat, cams, fit, scene_extent, int(cfg.steps), lam, geo, s, pc, rng, gen, fast=bool(cfg.fast_step),
                          packed=bool(cfg.render_packed))
  torch.cuda.synchronize(); t_loop = time.perf_counter() - t1
  with torch.no_grad():
    p = an.flat_render_params(flat)
    P1, parts1 = penalty(flat, geo, s, pc.delta, pc.weights, pc.cull, pc.elementwise, pc.kind, blur)
    psnr1 = {"held": psnr_views(p, held_cams, range(len(held_cams))), "anchor": psnr_views(p, cams, [j])[0]}
  rows = to_rows(flat)
  info = {"name": name, "row": ref.row, "mesh": m, "view": v, "N": len(g.idx[0]), "pairs": geo.n_pairs, "pairs_all": geo.n_pairs_all,
          "L0": L0, "P0": P0, "parts0": {k: float(x) for k, x in parts0.items()}, "lam": lam, "P_end": float(P1),
          "parts_end": {k: float(x) for k, x in parts1.items()}, "photo_last100": float(photo[-100:].mean()) if len(photo) else None,
          "psnr_before": psnr0, "psnr_after": psnr1,
          "culled_before": float((g.rows["gaussian_opacities"] < 1 / 255).mean()),
          "culled_after": float((rows["gaussian_opacities"] < 1 / 255).mean()),
          "sec_loop": t_loop, "ms_per_step": 1000 * t_loop / max(1, int(cfg.steps)), "sec_total": None}
  record = {"steps": int(cfg.steps), "frac": float(cfg.frac), "delta": pc.delta, "weights": pc.weights, "k_surf": float(cfg.k_surf),
            "cull": float(cfg.cull), "fast_step": bool(cfg.fast_step), "render_packed": bool(cfg.render_packed), "lam": lam, "L0": L0, "P0": P0,
            "seed": int(cfg.seed), "source_grids": ref.path, "code": cfg.code_tag}
  if pc.kind != "pair" or pc.keep_culled:   # (recorded only off the default, so default grids keep their exact attr)
    record.update({"kind": pc.kind, "keep_culled": pc.keep_culled, "blur_radius": pc.blur_radius, "blur_sigma": pc.blur_sigma})
  write_grid(os.path.join(out, "grids_sparse", name), src, rows, {"smooth_finetune": json.dumps(record)})
  info["sec_total"] = time.perf_counter() - t0
  # (after the grid: a view counts as done when its grid exists; a json without its grid is rewritten on resume)
  tmp = os.path.join(out, "_smooth", name[:-3] + ".json.tmp")
  with open(tmp, "w") as f:
    json.dump(info, f)
  os.replace(tmp, tmp[:-4])
  return info


def mesh_of_rows(source_h5):
  with h5py.File(source_h5, "r") as f:
    return np.asarray(f["mesh_index"])


def run_finetune(cfg):
  import anchored_3dgs as an
  device = torch.device(cfg.device)
  index, _, _ = grid_io.read_packed_index(cfg.grids)
  with h5py.File(cfg.grids, "r") as f:
    names = dict(zip(f["rows"][()].tolist(), f["names"].asstr()[()].tolist()))
  out = os.path.abspath(cfg.out_dir)
  os.makedirs(os.path.join(out, "grids_sparse"), exist_ok=True)
  os.makedirs(os.path.join(out, "_smooth"), exist_ok=True)
  mesh_index = mesh_of_rows(cfg.source_h5)
  meshes = sorted({int(mesh_index[r]) for r in index})
  if cfg.meshes is not None:
    meshes = [m for m in meshes if m in set(int(x) for x in cfg.meshes)]
  mine = meshes[int(cfg.worker)::int(cfg.num_workers)]
  s = {g: torch.tensor(list(cfg.std[g]), device=device, dtype=torch.float32) for g in GROUPS}
  pc = PenCfg(cfg)
  held = [int(x) for x in cfg.held_views]
  deadline = float(cfg.deadline) - float(cfg.margin_s) if cfg.deadline else float("inf")
  log.info("worker %d/%d: %d of %d meshes, %d grids in %s", cfg.worker, cfg.num_workers, len(mine), len(meshes), len(index), cfg.grids)
  done_n, t_start = 0, time.perf_counter()
  for m in mine:
    rows = an.mesh_rows(cfg.source_h5, m)
    if len(rows) != 50:
      raise RuntimeError(f"mesh {m}: {len(rows)} views")
    train, held_ = an.split_views(len(rows), 0.1, held)
    assert held_ == held
    todo = [v for v in train if rows[v] in index
            and not os.path.exists(os.path.join(out, "grids_sparse", names[rows[v]]))]
    if not todo:
      continue
    if time.time() > deadline:
      log.info("STOPPED_FOR_TIME before mesh %d", m)
      return
    tl = time.perf_counter()
    views, cams, held_cams, scene_extent = load_mesh(cfg.source_h5, rows, train, held, device)
    log.info("mesh %d: %d grids to do, views loaded in %.1f s", m, len(todo), time.perf_counter() - tl)
    for v in todo:
      if time.time() > deadline:
        log.info("STOPPED_FOR_TIME in mesh %d", m)
        return
      name = names[rows[v]]
      info = one_grid(cfg, cfg.shard_id, m, v, name, index[rows[v]], views, cams, held_cams, scene_extent, train, held, s, pc,
                      device, out)
      done_n += 1
      dh = np.mean(info["psnr_after"]["held"]) - np.mean(info["psnr_before"]["held"])
      log.info("%s N=%d lam=%.3g held %.2f -> %+.3f dB anchor %+.3f dB, %.1f ms/step, %.1f s/grid (worker mean %.1f s/grid)",
               name, info["N"], info["lam"], np.mean(info["psnr_before"]["held"]), dh,
               info["psnr_after"]["anchor"] - info["psnr_before"]["anchor"], info["ms_per_step"], info["sec_total"],
               (time.perf_counter() - t_start) / done_n)
    del views, cams, held_cams
    torch.cuda.empty_cache()
  log.info("WORKER_DONE %d grids", done_n)


def summarize(out, index, names):
  infos = []
  for r in sorted(index):
    p = os.path.join(out, "_smooth", names[r][:-3] + ".json")
    if os.path.exists(p):
      infos.append(json.load(open(p)))
  dh = np.array([np.mean(i["psnr_after"]["held"]) - np.mean(i["psnr_before"]["held"]) for i in infos])
  da = np.array([i["psnr_after"]["anchor"] - i["psnr_before"]["anchor"] for i in infos])
  se = lambda x: float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")
  return {"n": len(infos), "held_delta_db": [float(dh.mean()), se(dh)], "anchor_delta_db": [float(da.mean()), se(da)],
          "held_before": float(np.mean([np.mean(i["psnr_before"]["held"]) for i in infos])),
          "lam_median": float(np.median([i["lam"] for i in infos])), "lam_zero": int(sum(i["lam"] == 0 for i in infos)),
          "s_per_grid": float(np.mean([i["sec_total"] for i in infos])), "ms_per_step": float(np.mean([i["ms_per_step"] for i in infos])),
          "culled_before": float(np.mean([i["culled_before"] for i in infos])),
          "culled_after": float(np.mean([i["culled_after"] for i in infos])),
          "pen_ratio_end_over_start": float(np.median([i["P_end"] / max(i["P0"], 1e-12) for i in infos]))}


def run_pack(cfg):
  index, _, _ = grid_io.read_packed_index(cfg.grids)
  with h5py.File(cfg.grids, "r") as f:
    names = dict(zip(f["rows"][()].tolist(), f["names"].asstr()[()].tolist()))
  out = os.path.abspath(cfg.out_dir)
  packed = os.path.join(out, "grids.h5")
  staging = os.path.join(out, "grids_sparse")
  if not os.path.exists(packed):
    missing = [names[r] for r in index if not os.path.exists(os.path.join(staging, names[r]))]
    if missing:
      raise SystemExit(f"{len(missing)} of {len(index)} grids not fine-tuned yet, e.g. {missing[:3]}")
    for p in os.listdir(staging):
      if p.endswith(".tmp"):
        os.remove(os.path.join(staging, p))   # (a killed writer's leftover)
    t = time.perf_counter()
    r = grid_io.pack_dir(staging, packed, progress=lambda i, n: (i % 500 == 0 or i == n) and log.info("  packed %d / %d", i, n))
    log.info("packed %d grids -> %s, %.2f GB, %.0f s, %d not contiguous", r["n_grids"], packed, r["bytes"] / 1e9,
             time.perf_counter() - t, len(r["overlapping"]))
  idx2, _, _ = grid_io.read_packed_index(packed)
  if sorted(idx2) != sorted(index):
    raise SystemExit(f"{packed}: rows differ from {cfg.grids}")
  summ = summarize(out, index, names)
  with open(os.path.join(out, "smooth_summary.json"), "w") as f:
    json.dump(summ, f, indent=1)
  log.info("summary: %s", json.dumps(summ))
  if cfg.delete_staging and os.path.isdir(staging):
    shutil.rmtree(staging)
    log.info("deleted the staging dir %s", staging)
  log.info("PACK_DONE")


def run_validate(cfg):
  import anchored_3dgs as an
  device = torch.device(cfg.device)
  out = os.path.abspath(cfg.out_dir)
  packed = os.path.join(out, "grids.h5")
  idx0, _, _ = grid_io.read_packed_index(cfg.grids)
  idx1, _, _ = grid_io.read_packed_index(packed)
  with h5py.File(cfg.grids, "r") as f:
    names = dict(zip(f["rows"][()].tolist(), f["names"].asstr()[()].tolist()))
  mesh_index = mesh_of_rows(cfg.source_h5)
  rng = np.random.default_rng([int(cfg.shard_id), 777])
  pick = sorted(rng.choice(sorted(idx1), size=min(int(cfg.n_validate), len(idx1)), replace=False).tolist())
  held = [int(x) for x in cfg.held_views]
  res = []
  sample = os.path.join(out, "sample.h5")
  tmp = sample + ".tmp"
  with h5py.File(tmp, "w") as so, h5py.File(cfg.source_h5, "r") as sf:
    so.attrs["source_h5"] = cfg.source_h5
    so.attrs["shard_id"] = int(cfg.shard_id)
    for r in pick:
      m = int(mesh_index[r])
      rows = an.mesh_rows(cfg.source_h5, m)
      v = rows.index(r)
      train, _ = an.split_views(len(rows), 0.1, held)
      views, cams, held_cams, _ = load_mesh(cfg.source_h5, rows, [v], held, device)
      ps = {}
      for tag, ref in (("orig", idx0[r]), ("smooth", idx1[r])):
        g = grid_io.read_grid(ref)
        geo = view_geo(views[v], g, cfg.k_surf, device)
        with torch.no_grad():
          p = an.flat_render_params(from_grid(g.rows, geo.anchor, device))
          ps[tag] = float(np.mean(psnr_views(p, held_cams, range(len(held_cams)))))
        grid_io.packed_file(ref.path).copy(grid_io.packed_file(ref.path)[ref.group], so, name=f"{tag}/{r}")
      for k in ("depth_peel", "depth_intrinsics", "camera_pose"):
        so.create_dataset(f"source/{r}/{k}", data=sf[k][r])
      info = json.load(open(os.path.join(out, "_smooth", names[r][:-3] + ".json")))
      own = (float(np.mean(info["psnr_before"]["held"])), float(np.mean(info["psnr_after"]["held"])))
      res.append({"row": r, "mesh": m, "view": v, "psnr_orig": ps["orig"], "psnr_smooth": ps["smooth"], "finetune_log": own})
      log.info("row %d (mesh %d view %d): held PSNR orig %.3f smooth %.3f (%+.3f dB); fine-tune log %.3f -> %.3f", r, m, v,
               ps["orig"], ps["smooth"], ps["smooth"] - ps["orig"], *own)
      if abs(ps["smooth"] - own[1]) > 0.05 or abs(ps["orig"] - own[0]) > 0.05:
        raise RuntimeError(f"row {r}: the packed grid's PSNR disagrees with the fine-tune's log")
  os.replace(tmp, sample)
  d = np.array([x["psnr_smooth"] - x["psnr_orig"] for x in res])
  with open(os.path.join(out, "validate.json"), "w") as f:
    json.dump({"grids": res, "delta_mean": float(d.mean()), "delta_se": float(d.std(ddof=1) / np.sqrt(len(d)))}, f, indent=1)
  log.info("VALIDATE_OK %d grids: held PSNR smooth - orig %+.3f +- %.3f dB; sample -> %s", len(d), d.mean(),
           d.std(ddof=1) / np.sqrt(len(d)), sample)


@hydra.main(version_base=None, config_path="conf", config_name="smooth_finetune")
def main(cfg: DictConfig) -> None:
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
  os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
  torch.set_num_threads(int(cfg.threads))
  {"finetune": run_finetune, "pack": run_pack, "validate": run_validate}[str(cfg.mode)](cfg)


if __name__ == "__main__":
  main()
