"""Anchored layered 3DGS: one shared Gaussian set per mesh, fitted jointly over all its training views, from which every
view's layered grid (one Gaussian per depth-peel slot, fit_3dgs.py `gaussian_layout=layered`'s format) is cut out.

Per mesh (the rows of a render_objaverse.py h5 with one `mesh_index`):
  - slots: every training view's depth-peel hits (unproject_depth_peel order), with their footprint (one depth pixel's width at
    the hit, z / f), front-pixel colour and sample spacing (footprint / max(|cos(normal, view ray)|, 0.2))
  - merge (cluster_slots): collision-free centroid clustering of all slots into anchors -- an anchor never holds two slots of
    one view, so a view's slots map 1:1 onto its anchors (its "subset")
  - combined fit (fit_combined): per-anchor offset (free 3D, from the anchor = its slots' mean), quaternion, SH0 colour, and
    `levels` density levels of log-scale + opacity logit; a view renders its subset at, per anchor, the level of its own spacing
    relative to the anchor's mean spacing (view_levels). Each step: a random training view's subset, rendered into an independent
    random training camera, 0.8 L1 + 0.2 D-SSIM over the subset (loss.background black: render over black vs premultiplied GT;
    noise: both over a fresh uniform-noise image every step, also in the fine-tune; color: over one fresh random solid colour);
    dense Adam over all anchors, AdamW with decoupled weight decay lr.offset_weight_decay for the offsets (pulls them back toward the anchor; an L2 loss term barely acts under Adam's
    per-parameter scaling); the offset lr decays exponentially offset_lr_start -> offset_lr_end (x base) over the run.
  - per-view fine-tune (finetune): the view's subset at its levels, flattened to one Gaussian per slot, from the combined fit's
    parameters (never from another view's fine-tune: anchors are shared), fresh optimizer, a few hundred steps with the cameras of
    all training views.
  - outputs (write_view): <root>/grids_sparse/mesh<M>_view<V>.h5, the finalized grid in grid_io.py's sparse layout (the dense
    grid of fit_3dgs.py's own grid writer, built in memory, stamped as finalize_fit_dataset.py does and converted as
    convert_grids_sparse.py does: the same file, bit for bit); training reads it with diffusion.grids_dir=<root>/grids_sparse.
    No dense grid on disk unless save_dense (then also the old <root>/mesh<M>_view<V>/gaussians.grid.h5, for finalize).

The Hydra entry point (stages, resume, config) is fit_anchored.py; this module is the per-stage library.
"""

import hashlib
import io
import json
import logging
import os
import shutil

import h5py
import numpy as np
import torch
from scipy.spatial import cKDTree

import grid_io
from cameras import unproject_depth_peel
from fit_3dgs import render, save_output_layered
from module import DSSIMLoss, OPENGL_TO_OPENCV, SH_C0

log = logging.getLogger(__name__)

PARAM_KEYS = ("offset", "scales", "quats", "opacities", "sh0")
LEVELED = ("scales", "opacities")   # one entry per density level and anchor


# ---------------------------------------------------------------------------
# views / slots
# ---------------------------------------------------------------------------

def mesh_rows(hdf5_path, mesh_index):
  """The h5 rows of one mesh, sorted (its local view v is rows[v])."""
  with h5py.File(hdf5_path, "r") as f:
    rows = np.flatnonzero(np.asarray(f["mesh_index"]) == int(mesh_index))
  if not len(rows):
    raise SystemExit(f"{hdf5_path}: no rows with mesh_index {mesh_index}")
  return [int(r) for r in rows]


def split_views(n, val_fraction, held_views):
  """(train, excluded) local view indices. held_views (regression mode) replaces the validation split; otherwise the last
  round(val_fraction x n) views are excluded."""
  if held_views is not None:
    held = sorted(int(v) for v in held_views)
    if any(not 0 <= v < n for v in held):
      raise SystemExit(f"regression.held_views {held}: the mesh has {n} views")
  else:
    n_val = int(round(float(val_fraction) * n))
    held = list(range(n - n_val, n))
  train = [v for v in range(n) if v not in held]
  if not train:
    raise SystemExit("no training views left")
  return train, held


def scene_extent_of(poses):
  """fit_3dgs.load_scene_h5's scene_extent: 1.1 x the largest distance of a training camera from their mean."""
  centers = poses[:, :3, 3]
  return float(np.max(np.linalg.norm(centers - centers.mean(axis=0), axis=1)) * 1.1) or 1.0


def load_view(f, row):
  """One h5 row's slots + camera. Slots in unproject_depth_peel order: points (N,3) world, u/v/layer (depth-peel pixel / layer),
  foot (N,), the front image pixel's RGB (N,3) in [0,1] (not premultiplied), spacing (N,). Also the premultiplied GT image, its
  alpha (H,W,1) and the camera (OpenCV world-to-camera viewmat, image K) and the raw depth peel (for the grid's layer_valid check)."""
  depth = np.asarray(f["depth_peel"][row])                        # (H,W,L) f32
  Kd = np.asarray(f["depth_intrinsics"][row])
  pose = np.asarray(f["camera_pose"][row]).astype(np.float32)
  image = np.asarray(f["images"][row])                            # (IH,IW,3|4) u8
  pts, u, v, layer = unproject_depth_peel(depth, Kd, pose, "world")
  foot = depth[v, u, layer] / np.sqrt(Kd[0, 0] * Kd[1, 1])
  # the image pixel containing the depth pixel's centre (module.init_gaussians' mapping; RGB and depth may differ in size)
  dh, dw = depth.shape[:2]
  ih, iw = image.shape[:2]
  iv = np.clip(np.floor((v + 0.5) * (ih / dh)), 0, ih - 1).astype(np.int64)
  iu = np.clip(np.floor((u + 0.5) * (iw / dw)), 0, iw - 1).astype(np.int64)
  color = image[iv, iu, :3].astype(np.float32) / 255
  if "depth_peel_normals" in f:
    n = np.asarray(f["depth_peel_normals"][row])[v, u, layer].astype(np.float64)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    ray = (pts - pose[:3, 3]) / np.linalg.norm(pts - pose[:3, 3], axis=1, keepdims=True)
    cos = np.nan_to_num(np.abs((n * ray).sum(1)), nan=1.0)        # no normal: head-on
  else:
    log.warning("row %d: no depth_peel_normals -- spacing = footprint", row)
    cos = np.ones(len(pts))
  spacing = foot / np.maximum(cos, 0.2)
  img = image.astype(np.float32) / 255
  rgb, alpha = (img[..., :3], img[..., 3:4]) if img.shape[-1] == 4 else (img, np.ones_like(img[..., :1]))
  return {
    "row": int(row), "points": pts, "u": u, "v": v, "layer": layer, "foot": foot, "color": color, "spacing": spacing,
    "gt": np.ascontiguousarray(rgb * alpha), "alpha": np.ascontiguousarray(alpha), "viewmat": np.linalg.inv(pose @ OPENGL_TO_OPENCV).astype(np.float32),
    "K": np.asarray(f["image_intrinsics"][row]).astype(np.float32), "pose": pose, "valid": depth > 0,
    "Kd": Kd.astype(np.float64),
  }


# ---------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------

def cluster_slots(P, F, V, r=1.0, k=8, max_rounds=200, verbose=True):
  """Collision-free merge of slots into anchors: centroid-linkage clustering with a cannot-link constraint (an anchor never holds
  two slots of the same view), in rounds of mutual-nearest-neighbour merges:
    - every slot starts as its own cluster (count 1, view set = its view)
    - each round: for every cluster, its nearest valid partner among its k nearest clusters (KD-tree on the current means): no
      shared view, means within r x min(the two clusters' mean footprints), and the merged cluster's RMS spread around its new
      mean <= r x that footprint; pairs that are each other's partner merge (sums of positions / footprints / squared norms add)
    - until a round merges nothing (or max_rounds)
  Every slot keeps weight 1, so an anchor's position is the plain mean of its slots, independent of merge order.
  P (N,3) positions, F (N,) footprints, V (N,) view ids (any non-negative ints; a cluster's view set is a bitmask of
  ceil((max+1) / 64) uint64 words, so any number of views works). Returns (labels (N,) slot -> anchor, anchor means, counts,
  mean footprints)."""
  n = len(P)
  V = np.asarray(V, np.int64)
  label = np.arange(n)                      # slot -> current cluster id (ids index the arrays below)
  S = P.astype(np.float64).copy()           # sum of positions
  Q = (P.astype(np.float64) ** 2).sum(1)    # sum of squared norms (for the RMS spread)
  Fs = F.astype(np.float64).copy()          # sum of footprints
  C = np.ones(n, np.int64)                  # counts
  M = np.zeros((n, int(V.max()) // 64 + 1 if n else 1), np.uint64)   # view bitmasks, 64 views per word
  M[np.arange(n), V // 64] = np.uint64(1) << (V % 64).astype(np.uint64)
  alive = np.arange(n)
  for rnd in range(max_rounds):
    if len(alive) < 2:
      break
    mu = S[alive] / C[alive, None]
    fo = Fs[alive] / C[alive]
    kk = min(k + 1, len(alive))
    dist, nb = cKDTree(mu).query(mu, k=kk, workers=-1)
    dist, nb = dist[:, 1:], nb[:, 1:]       # drop self
    a = np.arange(len(alive))[:, None]
    lim = r * np.minimum(fo[:, None], fo[nb])
    Ma = M[alive]
    ok = (dist <= lim) & ~(Ma[:, None, :] & Ma[nb]).any(-1)
    cn = C[alive][:, None] + C[alive][nb]
    Sn = S[alive][:, None, :] + S[alive][nb]
    Qn = Q[alive][:, None] + Q[alive][nb]
    rms2 = Qn / cn - ((Sn / cn[..., None]) ** 2).sum(-1)
    ok &= rms2 <= lim ** 2
    has = ok.any(1)
    first = np.argmax(ok, 1)                # neighbours are sorted by distance: first valid = nearest valid
    partner = np.where(has, nb[a[:, 0], first], -1)
    mutual = has & (partner >= 0) & (partner[np.clip(partner, 0, None)] == np.arange(len(alive)))
    i = np.flatnonzero(mutual & (np.arange(len(alive)) < partner))
    if i.size == 0:
      break
    gi, gj = alive[i], alive[partner[i]]   # merge cluster gj into gi
    S[gi] += S[gj]; Q[gi] += Q[gj]; Fs[gi] += Fs[gj]; C[gi] += C[gj]; M[gi] |= M[gj]
    remap = np.arange(n)
    remap[gj] = gi
    label = remap[label]
    dead = np.zeros(n, bool); dead[gj] = True
    alive = alive[~dead[alive]]
    if verbose and (rnd < 5 or rnd % 10 == 0):
      log.info("  merge round %d: %d pairs, %d clusters", rnd, i.size, len(alive))
  ids, label = np.unique(label, return_inverse=True)
  label = label.ravel()
  # cannot-link holds: no anchor has two slots of one view
  assert len(np.unique(label * (int(V.max()) + 1) + V)) == n, "an anchor holds two slots of one view"
  return label, S[ids] / C[ids, None], C[ids], Fs[ids] / C[ids]


def build_anchors(views, r, n_levels, k=8, max_rounds=200):
  """Merges the training views' slots (views: load_view dicts, in training-view order) into anchors. Returns a dict: labels
  (all slots, views concatenated), slot_counts (per view), anchor pos / foot / spacing (the means over its slots) / color (its
  first slot's, in view order), and levels (per slot: the density level its view uses at its anchor)."""
  P = np.concatenate([w["points"] for w in views])
  F = np.concatenate([w["foot"] for w in views])
  Vi = np.concatenate([np.full(len(w["points"]), j) for j, w in enumerate(views)])
  labels, _, cnt, _ = cluster_slots(P, F, Vi, r=r, k=k, max_rounds=max_rounds, verbose=True)
  n_anchor = int(labels.max()) + 1
  pos = np.stack([np.bincount(labels, weights=P[:, i], minlength=n_anchor) for i in range(3)], 1) / cnt[:, None]
  foot = np.bincount(labels, weights=F, minlength=n_anchor) / cnt
  sp_all = np.concatenate([w["spacing"] for w in views])
  spacing = np.bincount(labels, weights=sp_all, minlength=n_anchor) / cnt
  first = np.full(n_anchor, -1)
  first[labels[::-1]] = np.arange(len(labels))[::-1]           # each anchor's first slot
  color = np.concatenate([w["color"] for w in views])[first]
  # density level per slot: log2 of its view's spacing over the anchor's mean spacing, rounded, centred on the middle level
  # (float32 like the prototype's torch path, so ties round the same way)
  ratio = np.log(sp_all / spacing[labels]).astype(np.float32)
  levels = np.clip(np.round(ratio / np.float32(np.log(2))) + (n_levels - 1) // 2, 0, n_levels - 1).astype(np.int64)
  counts = np.array([len(w["points"]) for w in views], np.int64)
  log.info("%d slots of %d views -> %d anchors (r %.3g); a view uses %.0f%% of them on average; slots per anchor median %d",
           len(P), len(views), n_anchor, r, 100 * counts.mean() / n_anchor, int(np.median(cnt)))
  return {"labels": labels, "slot_counts": counts, "pos": pos, "foot": foot, "spacing": spacing, "color": color,
          "levels": levels}


def per_view(arr, slot_counts):
  """Splits a concatenated per-slot array into the views' pieces."""
  return np.split(arr, np.cumsum(slot_counts)[:-1])


def labels_digest(labels):
  return hashlib.sha1(np.ascontiguousarray(labels, np.int64).tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# parameters / rendering
# ---------------------------------------------------------------------------

def init_params(anchors, n_levels, init_opacity, device):
  """Per-anchor parameters: offset 0, isotropic scale = the anchor's footprint, levels spaced one octave apart around it,
  identity rotation, opacity init_opacity, SH0 from the first slot's colour."""
  foot = torch.tensor(anchors["foot"], device=device, dtype=torch.float32)
  n = len(foot)
  lev = (torch.arange(n_levels, device=device, dtype=torch.float32) - (n_levels - 1) / 2) * float(np.log(2))
  return {
    "offset": torch.zeros(n, 3, device=device),
    "scales": torch.log(foot)[:, None, None].repeat(1, n_levels, 3) + lev[None, :, None],
    "quats": torch.tensor([[1.0, 0, 0, 0]], device=device).repeat(n, 1),
    "opacities": torch.full((n, n_levels), float(np.log(init_opacity / (1 - init_opacity))), device=device),
    "sh0": ((torch.tensor(anchors["color"], device=device, dtype=torch.float32) - 0.5) / SH_C0)[:, None, :],
  }


def gather(params, anchor_pos, idx, lev):
  """A subset's flat render parameters (fit_3dgs.render's dict) from per-anchor params: anchor idx at level lev."""
  return {
    "means": anchor_pos[idx] + params["offset"][idx], "quats": params["quats"][idx],
    "scales": params["scales"][idx, lev], "opacities": params["opacities"][idx, lev],
    "sh0": params["sh0"][idx], "shN": params["sh0"].new_zeros(len(idx), 0, 3),
  }


def view_params(params, anchor_pos, labels_v, levels_v):
  """One view's subset at its levels, flattened to one Gaussian per slot (slot order; collision-free merge -> 1:1): a dict of
  detached copies, means_original (the anchor, frozen) + offset."""
  with torch.no_grad():
    return {
      "means_original": anchor_pos[labels_v].clone(), "offset": params["offset"][labels_v].clone(),
      "scales": params["scales"][labels_v, levels_v].clone(), "quats": params["quats"][labels_v].clone(),
      "opacities": params["opacities"][labels_v, levels_v].clone(), "sh0": params["sh0"][labels_v].clone(),
    }


def flat_render_params(flat):
  return {"means": flat["means_original"] + flat["offset"], "quats": flat["quats"], "scales": flat["scales"],
          "opacities": flat["opacities"], "sh0": flat["sh0"], "shN": flat["sh0"].new_zeros(len(flat["sh0"]), 0, 3)}


def flat_numpy(flat):
  """fit_3dgs.py's flat parameter layout (save_output / write_ply / save_output_layered): means world, raw log-scales (N,3),
  quats (N,4), opacity logits (N,), sh0 (N,1,3), shN (N,0,3)."""
  p = flat_render_params(flat)
  return {k: v.detach().float().cpu().numpy() for k, v in p.items()}


class Cameras:
  """The GPU-resident targets of a set of views: premultiplied GT (V,H,W,3), its alpha (V,H,W,1), viewmats, image Ks."""

  def __init__(self, views, device):
    self.gt = torch.tensor(np.stack([w["gt"] for w in views]), device=device)
    self.alpha = torch.tensor(np.stack([w["alpha"] for w in views]), device=device)
    self.viewmat = torch.tensor(np.stack([w["viewmat"] for w in views]), device=device)
    self.K = torch.tensor(np.stack([w["K"] for w in views]), device=device)
    self.H, self.W = self.gt.shape[1:3]

  def __len__(self):
    return len(self.gt)

  def render(self, p, i):
    rgb, _, _ = render(p, 0, self.viewmat[[i]], self.K[[i]], self.W, self.H)
    return rgb

  def render_rgba(self, p, i):
    """(rgb (1,H,W,3) over black, alpha (1,H,W,1))"""
    rgb, alpha, _ = render(p, 0, self.viewmat[[i]], self.K[[i]], self.W, self.H)
    return rgb, alpha


BACKGROUNDS = ("black", "noise", "color")


def check_background(cfg):
  bg = str(cfg.loss.get("background", "black"))
  if bg not in BACKGROUNDS:
    raise SystemExit(f"loss.background must be one of {BACKGROUNDS}, got {bg!r}")
  return bg


def step_target(cams, p, cam, background, gen):
  """(render, GT) for one training step. black: the render over black vs the premultiplied GT (unchanged). noise: both composited
  over the same fresh per-pixel uniform RGB noise image bg ~ U[0,1]^(H,W,3) drawn from `gen`. color: both composited over one
  fresh solid colour bg ~ U[0,1]^3 drawn from `gen`."""
  if background == "black":
    return cams.render(p, cam), cams.gt[cam]
  rgb, alpha = cams.render_rgba(p, cam)
  shape = (cams.H, cams.W, 3) if background == "noise" else (3,)
  bg = torch.rand(*shape, device=cams.gt.device, generator=gen)
  return rgb + (1 - alpha) * bg, cams.gt[cam] + (1 - cams.alpha[cam]) * bg


def noise_generator(device, seed):
  """The torch generator of the noise backgrounds (separate from the numpy camera rng); seed: an int or a SeedSequence entropy
  list."""
  s = int(np.random.SeedSequence(seed).generate_state(1, np.uint64)[0] >> 1)
  return torch.Generator(device=device).manual_seed(s)


def photometric(dssim, rgb, gt, lambda_dssim):
  """(1 - lambda) L1 + lambda D-SSIM, rgb (1,H,W,3), gt (H,W,3)."""
  l1 = (rgb - gt[None]).abs().mean()
  ds = dssim(rgb.permute(0, 3, 1, 2), gt[None].permute(0, 3, 1, 2))
  return (1 - lambda_dssim) * l1 + lambda_dssim * ds


@torch.no_grad()
def heldout_psnr(p, cams):
  """Mean over cams of the full-image PSNR (render clamped to [0,1], GT premultiplied over black, no background) -- fit_3dgs's
  val/PSNR."""
  return float(np.mean([float(-10 * torch.log10((cams.render(p, i)[0] - cams.gt[i]).pow(2).mean())) for i in range(len(cams))]))


def exp_factor(it, steps, start, end):
  """lr factor at 1-indexed step it: exponential start -> end over steps."""
  return start * (end / start) ** ((it - 1) / max(1, steps - 1))


def make_adam(params, lrs, offset_wd):
  """dense Adam per parameter group; the offsets AdamW with decoupled weight decay offset_wd (pull toward offset 0)"""
  return {k: (torch.optim.AdamW([params[k]], lr=float(lrs[k]), eps=1e-15, weight_decay=float(offset_wd)) if k == "offset"
              else torch.optim.Adam([params[k]], lr=float(lrs[k]), eps=1e-15)) for k in params}


# ---------------------------------------------------------------------------
# optimization
# ---------------------------------------------------------------------------

class SmoothPenalty:
  """Optional smoothness penalty during the fit (config block `smooth`, off by default; bla/smooth_fullfit): smooth_finetune.py's
  pair (a) penalty -- lam_v * sum_g w_g mean_{pairs, channels} Huber_delta(Delta_g / s_g) over view v's same-surface 4-neighbour
  slot pairs (opacity logit with culled pairs dropped every step, camera log-covariance, offset / footprint) -- applied to the
  Gaussians a step renders:
    - combined fit: the drawn subset view sv's Gaussians on sv's own slot lattice and camera frame, with lam_sv (so the penalty
      reaches an anchor on the same steps as its photometric gradient); the offset term is the mean minus sv's OWN depth-peel
      point (not the merged anchor), as in the grid sv gets; the strength ramps linearly 0 -> 1 over the first `ramp` x steps
    - per-view fine-tune (smooth.finetune): the view's flattened grid, its lam_v, no ramp.
  The fitter has a fixed topology (no densification, pruning or opacity reset), so the pairs never change; a Gaussian only
  'dies' through gsplat's 1/255 render cull, and its opacity pairs are then dropped (re-decided every step, detached).
  views: load_view dicts in training-view order; lams: lam per training view (index like views / cams)."""

  def __init__(self, views, lams, cfg, device, log_every=100):
    import smooth_finetune as sf
    self.sf = sf
    sc = cfg.smooth
    self.lams = [float(x) for x in lams]
    self.ramp = float(sc.ramp)
    self.delta, self.cull = float(sc.delta), float(sc.cull)
    self.weights = {g: float(w) for g, w in sc.weights.items()}
    if set(self.weights) - set(sf.GROUPS):
      raise SystemExit(f"smooth.weights: unknown groups {sorted(set(self.weights) - set(sf.GROUPS))} (known {sf.GROUPS})")
    self.s = {g: torch.tensor(list(sc.std[g]), device=device, dtype=torch.float32) for g in sf.GROUPS}
    # pair gate (bla/smooth_gate): peel (missing key too) = the fixed depth-peel gate above; dist3d / none: smooth_finetune.Geo
    self.gate, self.gate_k = str(sc.get("gate", "peel")), float(sc.get("gate_k", 2.0))
    self.geos = [self.view_geo(w, float(sc.k_surf), device) for w in views]
    self.log_every = int(log_every)
    self.log = []   # (stage, step, view, lam_eff, penalty, {group: part}) every log_every steps (synced there only)
    self.pair_log = []   # (stage, step, view, active pairs, candidate pairs) at the same steps (dist3d: the gate's count)

  def view_geo(self, w, k_surf, device):
    """smooth_finetune.Geo of one view's slots in load_view order (idx = layer, v, u; camera = the OpenCV viewmat)."""
    vm = w["viewmat"].astype(np.float64)
    R, t = vm[:3, :3], vm[:3, 3]
    xyz_cam = w["points"].astype(np.float64) @ R.T + t
    valid = w["valid"]
    if self.gate == "peel":   # exactly the pre-gate call
      return self.sf.Geo((w["layer"], w["v"], w["u"]), (valid.shape[2], valid.shape[0], valid.shape[1]), xyz_cam,
                         float(w["Kd"][0, 0]), R, t, k_surf, device)
    return self.sf.Geo((w["layer"], w["v"], w["u"]), (valid.shape[2], valid.shape[0], valid.shape[1]), xyz_cam,
                       float(w["Kd"][0, 0]), R, t, k_surf, device, gate=self.gate, gate_k=self.gate_k)

  def factor(self, it, steps):
    """the combined fit's ramp factor at 1-indexed step it"""
    if self.ramp <= 0:
      return 1.0
    return min(1.0, it / (self.ramp * steps))

  def value(self, p, j):
    """(penalty, parts) of render params p (fit_3dgs.render's dict: means, scales, quats, opacities) on view j's slots, the
    offset taken from view j's own depth-peel points."""
    geo = self.geos[j]
    flat = {"opacities": p["opacities"], "scales": p["scales"], "quats": p["quats"], "offset": p["means"] - geo.anchor}
    return self.sf.penalty(flat, geo, self.s, self.delta, self.weights, self.cull, True)

  def term(self, p, j, stage, it, factor=1.0):
    lam = self.lams[j] * factor
    if lam <= 0:
      return None
    pen, parts = self.value(p, j)
    if self.log_every and it % self.log_every == 0:
      self.log.append((stage, it, j, lam, float(pen.detach()), {k: float(v) for k, v in parts.items()}))
      geo = self.geos[j]
      act = int(geo.n_active) if geo.n_active is not None else geo.n_pairs
      self.pair_log.append((stage, it, j, act, geo.n_pairs))
    return lam * pen


def smooth_active(cfg):
  sc = cfg.get("smooth")
  return sc is not None and (float(sc.get("lam", 0.0)) > 0 or bool(sc.get("lam_views")))


def smooth_lams(cfg, train):
  """lam per training view: smooth.lam_views[v] (a {local view: lam} mapping, or a json file of one) where given, else
  smooth.lam. A json path containing '{M}' is a per-mesh template (shard mode: every mesh its own calibrated lams), filled
  with cfg.mesh_index; that file must then list every training view (no fallback to smooth.lam)."""
  sc = cfg.smooth
  lv = sc.get("lam_views")
  per_mesh = isinstance(lv, str) and "{M}" in lv
  if isinstance(lv, str):
    if per_mesh:
      if cfg.get("mesh_index") is None:
        raise SystemExit(f"smooth.lam_views {lv!r} is a per-mesh template ({{M}}) but mesh_index is not set")
      lv = lv.replace("{M}", str(int(cfg.mesh_index)))
    with open(lv) as f:
      lv = json.load(f)
  lv = {int(k): float(x) for k, x in (dict(lv) if lv else {}).items()}
  if per_mesh:
    missing = [int(v) for v in train if int(v) not in lv]
    if missing:
      raise SystemExit(f"smooth.lam_views (mesh {int(cfg.mesh_index)}): no lam for training views {missing}")
  return [lv.get(int(v), float(sc.lam)) for v in train]


SCALE_KINDS = ("quad", "hinge", "l1", "aniso")


class ScaleReg:
  """Optional scale regularization during the fit (config block `scale_reg`, off by default; bla/scale_reg). Terms on each
  rendered Gaussian's log-scales in units of its slot's footprint, x = log s - log fp (fp = load_view's foot: one depth pixel's
  width at the slot's depth), each a mean over the subset's Gaussians (and axes), all Gaussians (culled ones too):
    quad  (k):  mean_{g, axis} (max(x, log floor) - log k)^2        pulled toward k footprints from both sides
    hinge (k):  mean_{g, axis} max(0, x - log k)^2                   only axes larger than k footprints
    l1:         mean_{g, axis} s / fp                                3DGS-MCMC style, no target
    aniso (r):  mean_g max(0, max_axis x - max(min_axis x, log floor) - log r)^2   s_max / s_min above r
  floor (footprints): quad and aniso see an axis below floor x fp as AT the floor (no gradient there): the dataset encoding
  floors log-scales at 0.1 px, so detail below it is invisible downstream, and flat surface Gaussians (thin normal axis) are
  not inflated. The loss gets sum_i lam_i x term_i, with the strength ramping linearly 0 -> 1 over the first `ramp` x
  combined.steps of the combined fit. Applied like SmoothPenalty: combined fit = the drawn subset view's Gaussians with that
  view's slot footprints; per-view fine-tune (scale_reg.finetune) = the view's flattened grid.
  views: load_view dicts in training-view order."""

  def __init__(self, views, cfg, device, log_every=100):
    sc = cfg.scale_reg
    self.terms = [(str(t["kind"]), float(t.get("k", 1.0)), float(t["lam"])) for t in sc.terms]
    bad = [k for k, _, _ in self.terms if k not in SCALE_KINDS]
    if bad:
      raise SystemExit(f"scale_reg.terms: unknown kinds {bad} (known {SCALE_KINDS})")
    if any(k != "l1" and not kk > 0 for k, kk, _ in self.terms):
      raise SystemExit("scale_reg.terms: k must be > 0")
    self.log_floor = float(np.log(float(sc.floor)))
    self.ramp = float(sc.ramp)
    self.log_foot = [torch.tensor(np.log(np.asarray(w["foot"], np.float64)), device=device, dtype=torch.float32) for w in views]
    self.log_every = int(log_every)
    self.log = []   # (stage, step, view, factor, {kind_k: value}) every log_every steps (synced there only)

  @staticmethod
  def name(kind, k):
    return kind if kind == "l1" else f"{kind}_{k:g}"

  def factor(self, it, steps):
    if self.ramp <= 0:
      return 1.0
    return min(1.0, it / (self.ramp * steps))

  def parts(self, log_scales, log_foot):
    """{term name: unweighted value} of log-scales (N,3) with per-Gaussian log footprints (N,)"""
    x = log_scales - log_foot[:, None]
    xf = torch.clamp(x, min=self.log_floor)
    out = {}
    for kind, k, _ in self.terms:
      if kind == "quad":
        v = (xf - float(np.log(k))).pow(2).mean()
      elif kind == "hinge":
        v = torch.relu(x - float(np.log(k))).pow(2).mean()
      elif kind == "l1":
        v = torch.exp(x).mean()
      else:
        v = torch.relu(x.amax(1) - xf.amin(1) - float(np.log(k))).pow(2).mean()
      out[self.name(kind, k)] = v
    return out

  def value(self, p, j):
    """(sum_i lam_i term_i, {term name: unweighted value}) of render params p on view j's slots"""
    parts = self.parts(p["scales"], self.log_foot[j])
    pen = sum(lam * parts[self.name(kind, k)] for kind, k, lam in self.terms)
    return pen, parts

  def term(self, p, j, stage, it, factor=1.0):
    if factor <= 0 or not any(lam > 0 for _, _, lam in self.terms):
      return None
    pen, parts = self.value(p, j)
    if self.log_every and it % self.log_every == 0:
      self.log.append((stage, it, j, factor, {k: float(v.detach()) for k, v in parts.items()}))
    return factor * pen


def scale_reg_active(cfg):
  sc = cfg.get("scale_reg")
  return sc is not None and any(float(t["lam"]) > 0 for t in (sc.get("terms") or []))


def penalty_term(pens, p, j, stage, it, steps=None):
  """the summed loss term of one penalty or a list of them (SmoothPenalty / ScaleReg: .term, .factor) on view j's slots;
  steps: the combined fit's step count (each penalty's ramp), None in the fine-tune (no ramp). None if every term is off.
  (Also the fast loop's hook, anchored_fast.)"""
  out = None
  for pen in (pens if isinstance(pens, (list, tuple)) else [pens]):
    t = pen.term(p, j, stage, it, pen.factor(it, steps)) if steps is not None else pen.term(p, j, stage, it)
    if t is not None:
      out = t if out is None else out + t
  return out


def _fast(cfg):
  """fast_step on and the background one the fast loop has (black | color); loss.background noise always runs the reference
  loop (logged)."""
  if not cfg.get("fast_step", False):
    return False
  if check_background(cfg) == "noise":
    log.info("fast_step: loss.background noise is not in the fast loop -- the reference loop runs")
    return False
  return True


def fit_combined(params, anchors_t, cams, cfg, scene_extent, rng, log_step=None, gen=None, smooth=None):
  """The combined fit, in place on `params` (per-anchor, requires_grad). anchors_t: {"pos": (A,3), "labels": [per-view slot ->
  anchor (N_v,)], "levels": [per-view (N_v,)]} on the device, views indexed like cams. Each step: subset view and camera drawn
  independently from the training views; gen: the noise-background generator (loss.background noise); smooth: a SmoothPenalty,
  a ScaleReg or a list of them (None: off, the plain fit; also in the fast loop). Returns (photometric, total) per-step losses
  (numpy)."""
  if _fast(cfg):   # the fast loop (anchored_fast.py): same result to float noise
    import anchored_fast
    return anchored_fast.fit_combined(params, anchors_t, cams, cfg, scene_extent, rng, log_step, gen, smooth)
  background = check_background(cfg)
  steps = int(cfg.combined.steps)
  lrs = {k: float(cfg.lr[k]) for k in PARAM_KEYS}
  lrs["offset"] *= scene_extent
  opt = make_adam(params, lrs, cfg.lr.offset_weight_decay)
  dssim = DSSIMLoss().to(cams.gt.device)
  views = list(range(len(cams)))
  photo_log, loss_log = [], []   # detached GPU scalars, copied to the host once at the end (no per-step sync)
  for it in range(1, steps + 1):
    sv = int(rng.choice(views))
    cam = int(rng.choice(views))
    idx, lev = anchors_t["labels"][sv], anchors_t["levels"][sv]
    p = gather(params, anchors_t["pos"], idx, lev)
    rgb, gt = step_target(cams, p, cam, background, gen)
    photo = photometric(dssim, rgb, gt, float(cfg.loss.lambda_dssim))
    opt["offset"].param_groups[0]["lr"] = lrs["offset"] * exp_factor(
      it, steps, float(cfg.combined.offset_lr_start), float(cfg.combined.offset_lr_end))
    loss = photo
    if smooth is not None:
      t = penalty_term(smooth, p, sv, "combined", it, steps)
      if t is not None:
        loss = photo + t
    for o in opt.values():
      o.zero_grad(set_to_none=True)
    loss.backward()
    for o in opt.values():
      o.step()
    photo_log.append(photo.detach()); loss_log.append(loss.detach())
    if log_step is not None:
      log_step(it, photo.detach(), loss.detach())
  return torch.stack(photo_log).cpu().numpy(), torch.stack(loss_log).cpu().numpy()


def finetune(flat, cams, cfg, scene_extent, rng, log_step=None, gen=None, smooth=None, view=None):
  """Per-view fine-tune of a flattened subset (view_params; offset/scales/quats/opacities/sh0 trained, means_original frozen),
  in place, fresh Adam; cameras drawn from all training views; offset lr exponential pos_lr_start -> pos_lr_end (x the combined
  base); gen: the noise-background generator (loss.background noise); smooth + view: a SmoothPenalty and the subset's training-view
  index (None: off; also a ScaleReg or a list of penalties; also in the fast loop). Returns (photometric, total) per-step losses
  (numpy)."""
  if _fast(cfg):
    import anchored_fast
    return anchored_fast.finetune(flat, cams, cfg, scene_extent, rng, log_step, gen, smooth, view)
  background = check_background(cfg)
  steps = int(cfg.finetune.steps)
  params = {k: flat[k].requires_grad_(True) for k in PARAM_KEYS}
  lrs = {k: float(cfg.lr[k]) for k in PARAM_KEYS}
  lrs["offset"] *= scene_extent
  opt = make_adam(params, lrs, cfg.lr.offset_weight_decay)
  dssim = DSSIMLoss().to(cams.gt.device)
  views = list(range(len(cams)))
  photo_log, loss_log = [], []   # detached GPU scalars, copied to the host once at the end (no per-step sync)
  for it in range(1, steps + 1):
    cam = int(rng.choice(views))
    p = flat_render_params(flat)
    rgb, gt = step_target(cams, p, cam, background, gen)
    photo = photometric(dssim, rgb, gt, float(cfg.loss.lambda_dssim))
    opt["offset"].param_groups[0]["lr"] = lrs["offset"] * exp_factor(
      it, steps, float(cfg.finetune.pos_lr_start), float(cfg.finetune.pos_lr_end))
    loss = photo
    if smooth is not None:
      t = penalty_term(smooth, p, view, "finetune", it)
      if t is not None:
        loss = photo + t
    for o in opt.values():
      o.zero_grad(set_to_none=True)
    loss.backward()
    for o in opt.values():
      o.step()
    photo_log.append(photo.detach()); loss_log.append(loss.detach())
    if log_step is not None:
      log_step(it, photo.detach(), loss.detach())
  for k in PARAM_KEYS:
    flat[k] = flat[k].detach()
  return torch.stack(photo_log).cpu().numpy(), torch.stack(loss_log).cpu().numpy()


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------

SPARSE_DIR = "grids_sparse"   # <root>/grids_sparse/<name>.h5: the finalized sparse grids (train with diffusion.grids_dir=<that>)


def sparse_path(root, name):
  return os.path.join(root, SPARSE_DIR, name + ".h5")


def _dense_done(root, name):
  """A view's dense grid already exists: in the run dir, or collected by finalize_fit_dataset.py into grids/. A run-dir fit
  that is not an anchored one (e.g. a fit_3dgs.py fit in the same root) is an error, not a finished view."""
  run = os.path.join(root, name)
  if os.path.exists(os.path.join(run, "gaussians.grid.h5")):
    meta = os.path.join(run, "gaussians.h5")
    with h5py.File(meta if os.path.exists(meta) else os.path.join(run, "gaussians.grid.h5"), "r") as f:
      if "config_json" not in f.attrs or "anchored" not in json.loads(f.attrs["config_json"]):
        raise SystemExit(f"{run} holds a fit that is not an anchored one -- use a separate output_dir")
    return True
  return os.path.exists(os.path.join(root, "grids", name + ".h5"))


def view_done(root, name, save_dense=False):
  """A view is done when its sparse grid is in <root>/grids_sparse/. A sparse file that is not an anchored fit's is an error.
  A view with a dense grid (run dir or grids/) but no sparse one -- a root fitted with the old dense-only output, or a save_dense
  run stopped between its two writes -- is never refit: with save_dense its sparse grid is made from that dense grid here
  (sparse_from_dense), without it is an error (convert that root with finalize_fit_dataset.py + convert_grids_sparse.py, or
  resume it with save_dense=true). A view with only its sparse grid counts as done also with save_dense (no refit just to
  write its dense grid)."""
  sp = sparse_path(root, name)
  if not os.path.exists(sp) and _dense_done(root, name):
    if not save_dense:
      raise SystemExit(f"{root}: {name} has a dense grid but no {SPARSE_DIR}/{name}.h5 (a root fitted with the old dense-only "
                       "output): finalize + convert it (finalize_fit_dataset.py, convert_grids_sparse.py), or rerun with "
                       "save_dense=true (which converts it), instead of refitting it")
    sparse_from_dense(root, name)
  if not os.path.exists(sp):
    return False
  with h5py.File(sp, "r") as f:
    if "config_json" not in f.attrs or "anchored" not in json.loads(f.attrs["config_json"]):
      raise SystemExit(f"{sp} holds a grid that is not an anchored fit's -- use a separate output_dir")
  return True


def _to_sparse(mem, root, name):
  """An in-memory dense grid file (its fit metadata attrs) -> stamped as finalize_fit_dataset.py does -> <root>/grids_sparse/<name>.h5
  (grid_io.convert_file: <name>.h5.tmp, verified, fsynced, renamed). The dense file on disk, if any, is never touched."""
  from finalize_fit_dataset import stamp_attrs
  min_free = 2 << 30
  os.makedirs(os.path.join(root, SPARSE_DIR), exist_ok=True)
  if shutil.disk_usage(root).free < min_free:
    raise RuntimeError(f"{root}: less than {min_free >> 30} GB free on the output disk")
  with h5py.File(mem, "r+") as g:
    g.attrs.update(stamp_attrs(name, dict(g.attrs)))
  grid_io.convert_file(mem, sparse_path(root, name), fsync=True)


def sparse_from_dense(root, name):
  """<root>/grids_sparse/<name>.h5 from the view's existing dense grid (run dir, else grids/; read into memory, the file is left
  as it is): the file the old finalize + convert path makes from it (stamp_attrs gives the same attrs again on a finalized one)."""
  run = os.path.join(root, name, "gaussians.grid.h5")
  src = run if os.path.exists(run) else os.path.join(root, "grids", name + ".h5")
  with open(src, "rb") as f:
    mem = io.BytesIO(f.read())
  log.info("%s: sparse grid made from the existing dense grid %s", name, src)
  _to_sparse(mem, root, name)


def _dense_grid(target, params_np, view, meta, config, scene_extent, final_loss, name):
  """The fit's dense grid (save_output_layered; layer_valid == the view's depth_peel > 0, checked) with its metadata attrs
  (config_json = `config`, final_loss, num_gaussians, num_gaussians_seeded, scene_extent), into target (a path or a file object)."""
  grid_meta = {"u": view["u"], "v": view["v"], "layer": view["layer"], "H": view["valid"].shape[0],
               "W": view["valid"].shape[1], "L": view["valid"].shape[2], **meta}
  save_output_layered(target, params_np, grid_meta)
  with h5py.File(target, "r+") as g:
    if not np.array_equal(np.asarray(g["layer_valid"]), view["valid"]):
      raise RuntimeError(f"{name}: layer_valid != depth_peel > 0")
    n = len(params_np["means"])
    g.attrs.update({"config_json": json.dumps(config), "final_loss": float(final_loss), "num_gaussians": n,
                    "num_gaussians_seeded": n, "scene_extent": float(scene_extent)})


def write_view(root, name, params_np, view, meta, config, scene_extent, final_loss, save_dense=False):
  """<root>/grids_sparse/<name>.h5: the view's grid finalized, in grid_io.py's sparse layout -- exactly the file the old path
  (dense gaussians.grid.h5 -> finalize_fit_dataset.py -> convert_grids_sparse.py) gives: the dense grid is built in memory only
  (never on disk), stamped with finalize_fit_dataset.stamp_attrs, converted and verified by grid_io.convert_file (written to
  <name>.h5.tmp, which build_grid_index's *.h5 glob skips, fsynced, renamed into place).
  save_dense: also <root>/<name>/gaussians.grid.h5, the old dense grid-only run dir (unstamped; finalize_fit_dataset.py collects
  it into grids/, written into <root>/.tmp_<name> and renamed into place); its sparse copy is already in grids_sparse/, so no
  convert_grids_sparse.py run is needed (or possible: finalize's stamping makes the dense file newer than its sparse copy)."""
  if not all(np.isfinite(v).all() for v in params_np.values()):
    raise RuntimeError(f"{name}: non-finite parameters")
  if save_dense and not _dense_done(root, name):
    tmp = os.path.join(root, ".tmp_" + name)
    if os.path.exists(tmp):
      shutil.rmtree(tmp)
    os.makedirs(tmp)
    _dense_grid(os.path.join(tmp, "gaussians.grid.h5"), params_np, view, meta, config, scene_extent, final_loss, name)
    verify_written(tmp)
    final = os.path.join(root, name)
    if os.path.exists(final):   # an older, grid-less dir (view_done was false): replaced
      shutil.rmtree(final)
    os.replace(tmp, final)
  mem = io.BytesIO()
  _dense_grid(mem, params_np, view, meta, config, scene_extent, final_loss, name)
  _to_sparse(mem, root, name)


def verify_written(d):
  """fsync every file in d (surfaces delayed write errors, e.g. a full disk, that close() did not report) and read
  every h5 dataset back, so a truncated file is never renamed into place as a finished view."""
  min_free = 2 << 30
  if shutil.disk_usage(d).free < min_free:
    raise RuntimeError(f"{d}: less than {min_free >> 30} GB free on the output disk")
  for f in sorted(os.listdir(d)):
    p = os.path.join(d, f)
    fd = os.open(p, os.O_RDONLY)
    try:
      os.fsync(fd)
    finally:
      os.close(fd)
    if f.endswith(".h5"):
      with h5py.File(p, "r") as h:
        h.visititems(lambda _, obj: obj[...] if isinstance(obj, h5py.Dataset) else None)
        dict(h.attrs)


def save_npz_atomic(path, **arrays):
  tmp = path + ".tmp.npz"
  try:
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
  finally:
    if os.path.exists(tmp):   # a failed write (e.g. a full disk) leaves no partial temp behind
      os.remove(tmp)


def write_json_atomic(path, obj):
  tmp = path + ".tmp"
  try:
    with open(tmp, "w") as f:
      json.dump(obj, f, indent=1)
    os.replace(tmp, path)
  finally:
    if os.path.exists(tmp):
      os.remove(tmp)
