#!/usr/bin/env python3
"""Batched driver of fit_anchored.py: the same anchored layered 3DGS fit per mesh (anchored_3dgs.py), with the same outputs, but
with more work per GPU step and the CPU stages taken off the GPU's path. Throughput study: bla/fit_speed/throughput/README.md.

  - combined fit: B meshes (batch.meshes) trained in ONE optimizer step. Their per-anchor parameters are concatenated into flat
    tensors (+ one padding row: opacity logit -30, log-scale -20, so gsplat culls it), each step every mesh's own subset view is
    gathered, padded to Smax (the largest subset of the group) and rendered into that mesh's own camera in one gsplat call with a
    batch dim (unpacked: gsplat 1.5.3's packed mode is wrong for batch index > 0). Loss = sum_b photo_b: each mesh's gradient is
    its single-mesh gradient. Adam stays dense over every anchor (as the reference). The offsets are one leaf tensor per mesh, in
    their own AdamW group: the lr (lr.offset x scene_extent x the exp schedule) and so the decoupled decay differ per mesh.
  - fine-tune: up to batch.finetune views of one mesh per step (padded (B, Nmax) leaves, each view its own camera), like
    smooth_batched.py; all of a mesh's views share scene_extent, so one lr per parameter.
  - every mesh / view keeps the reference's random streams, drawn up front in the reference's order: combined
    default_rng(seed) (subset view, then camera, per step) + noise_generator(seed) (one colour per step); fine-tune
    default_rng([seed, M, v]) + noise_generator([seed, M, v]).
  - CPU stages overlapped: the merge (cluster_slots, ~20 s / mesh) of the next group runs in a spawned worker process, the next
    group's views are read on a thread, the grid files (+ regression.json order, DONE) are written on a writer thread.
  - batch.procs > 1: that many worker processes on this GPU, each over a disjoint share of the meshes (then the pack, once).
  - OOM retry: a combined fit (or a fine-tune batch) that raises torch.OutOfMemoryError is dropped, its GPU memory freed, and the
    same meshes (views) are fitted again as two halves (4 -> 2+2 -> 1 each), recursively; only a single mesh (view) that still
    OOMs alone raises. A smaller batch is the same fit (per-mesh / per-view streams and gradients), and each half's outputs are
    written as soon as it finishes (combined.npz per mesh), so a kill mid-retry resumes like any other kill.
loss.background: black or color (production: color); noise is not batched (use fit_anchored.py).

Outputs and resume: exactly dataset-builder's fit_anchored.py shard mode -- <output_dir>/grids_sparse/mesh<M>_view<V>.h5 (written
by anchored_3dgs.write_view), <output_dir>/_anchored/mesh<M>/{anchors.npz, combined.npz (+ combined.done, smooth-fill's marker),
timing.json, regression.json (per view, before its grid), DONE (last)}; packed=<file>: once every listed mesh is DONE, pack
(grid_io.pack_dir) and delete the per-view files + intermediates. combined.npz / anchors.npz are interchangeable with
fit_anchored.py's (same fingerprints), so either script resumes the other's state.

    python fit_batched.py hdf5_path=<shard>/render.h5 mesh_indices=all output_dir=<shard>/fit packed=<shard>/grids.h5 \\
        loss.background=color 'regression.held_views=[45,46,47,48,49]' [batch.meshes=4 batch.finetune=16 batch.procs=2]
Library: fit_shard(cfg) (the builder's fit_anchored.fit_shard, cfg = fit_anchored's config + the `batch` keys, defaults below).
"""

import concurrent.futures as cf
import gc
import glob
import json
import logging
import multiprocessing as mp
import os
import queue
import shutil
import threading
import time

import h5py
import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

import anchored_3dgs as an
import grid_io

log = logging.getLogger(__name__)

DONE = "DONE"
INTERMEDIATES = ("anchors.npz", "combined.npz", "combined.done")   # deleted after packing
BATCH_DEFAULTS = {"meshes": 4, "finetune": 16, "max_gaussians": 3.0e6, "fast_step": True, "procs": 1, "prefetch": True,
                  "compile": True, "combined_lr_schedule": None, "fast_penalty": True}
PAD_OPACITY, PAD_SCALE = -30.0, -20.0


def batch_cfg(cfg):
  b = dict(BATCH_DEFAULTS)
  if cfg.get("batch") is not None:
    b.update(OmegaConf.to_container(cfg.batch, resolve=True))
  return b


# ---------------------------------------------------------------------------------------------------------------- step fns

def _photometric_ref(rgb, alpha, gt, gt_alpha, bg, lambda_dssim, _cache={}):
  """anchored_3dgs.step_target (black / color) + photometric per image, batched: raw rgb (B,H,W,3) / alpha (B,H,W,1) clamped
  like fit_3dgs.render, render and premultiplied GT both composited over bg (B,3) (zeros = black: the plain render vs the GT)
  -> (B,). D-SSIM = module.DSSIMLoss (the reference's) per image."""
  from module import DSSIMLoss
  dev = rgb.device
  if dev not in _cache:
    _cache[dev] = DSSIMLoss(reduction="none").to(dev)
  rgb, alpha = rgb.clamp(0.0, 1.0), alpha.clamp(0.0, 1.0)
  bgv = bg[:, None, None, :]
  pred, tgt = rgb + (1 - alpha) * bgv, gt + (1 - gt_alpha) * bgv
  l1 = (pred - tgt).abs().mean((1, 2, 3))
  ds = _cache[dev](pred.permute(0, 3, 1, 2).contiguous(), tgt.permute(0, 3, 1, 2).contiguous()).mean((1, 2, 3))
  return (1 - lambda_dssim) * l1 + lambda_dssim * ds


class Steps:
  """The step functions: fast (smooth_fast's compiled photometric_b + one fused AdamW) or the plain references (DSSIMLoss,
  anchored_3dgs.make_adam-style Adam / AdamW per group, foreach)."""

  def __init__(self, fast=True, compile_=True):
    self.fast = bool(fast)
    if self.fast:
      import smooth_fast
      smooth_fast.set_compile(bool(compile_))
      self.photometric = smooth_fast.photometric_b
    else:
      self.photometric = _photometric_ref

  def adam(self, groups):
    """groups: [{"params": [...], "lr", "weight_decay"}] -> one AdamW (eps 1e-15; AdamW with wd 0 == Adam)"""
    kw = {"fused": True} if self.fast else {"foreach": True}
    return torch.optim.AdamW(groups, eps=1e-15, **kw)


def rasterize(means, quats, scales, opacities, sh0, viewmats, Ks, W, H):
  """fit_3dgs.render for a batch WITHOUT the output clamps (the photometric clamps): means (B,N,3) ..., viewmats (B,4,4), Ks
  (B,3,3) -> raw rgb (B,H,W,3), alpha (B,H,W,1). Unpacked: gsplat 1.5.3's packed mode renders batch index > 0 wrong."""
  import gsplat
  rgb, alpha, _ = gsplat.rasterization(
    means=means, quats=F.normalize(quats, dim=-1), scales=torch.exp(scales), opacities=torch.sigmoid(opacities),
    colors=sh0, sh_degree=0, viewmats=viewmats[:, None], Ks=Ks[:, None], width=W, height=H, render_mode="RGB",
    packed=False)
  return rgb[:, 0], alpha[:, 0]


def check_background_b(cfg):
  bg = an.check_background(cfg)
  if bg not in ("black", "color"):
    raise SystemExit(f"fit_batched: loss.background {bg} is not batched (black | color); use fit_anchored.py")
  return bg


def bg_stream(background, seed, steps, device):
  """the reference's background draws for one stream: color -> torch.rand(3, generator) per step, in order (steps, 3);
  black -> zeros (the reference draws nothing)."""
  if background == "black":
    return torch.zeros(steps, 3, device=device)
  gen = an.noise_generator(device, seed)
  if steps == 0:
    return torch.zeros(0, 3, device=device)
  return torch.stack([torch.rand(3, device=device, generator=gen) for _ in range(steps)])


_COMBINED_STREAMS = {}


def combined_streams(seed, n_views, steps, background, device):
  """fit_combined's draws: rng = default_rng(seed), per step sv = rng.choice(views) then cam = rng.choice(views); colour per
  step from noise_generator(seed). The same for every mesh with the same view count (cached). -> sv, cam (steps,) int64 np,
  bg (steps, 3) device."""
  key = (int(seed), int(n_views), int(steps), background, str(device))
  if key not in _COMBINED_STREAMS:
    rng = np.random.default_rng(int(seed))
    views = list(range(n_views))
    sv = np.empty(steps, np.int64); cam = np.empty(steps, np.int64)
    for i in range(steps):
      sv[i] = int(rng.choice(views)); cam[i] = int(rng.choice(views))
    _COMBINED_STREAMS[key] = (sv, cam, bg_stream(background, int(seed), steps, device))
  return _COMBINED_STREAMS[key]


def lr_multiplier(sched, it, steps):
  """sched None: 1 (the reference). {boost: k, shape: linear|cos|const}: every lr x a factor going k -> 1 over the run (the
  smooth fine-tune's fewer-steps option, smooth_batched.lr_multiplier)."""
  if not sched:
    return 1.0
  k, shape = float(sched["boost"]), str(sched.get("shape", "linear"))
  x = (it - 1) / max(1, steps - 1)
  w = {"linear": 1 - x, "cos": 0.5 * (1 + np.cos(np.pi * x)), "const": 1.0}[shape]
  return 1.0 + (k - 1.0) * w


# ---------------------------------------------------------------------------------------------------------------- combined

class StackedCams:
  """Several meshes' training cameras stacked (B, Vmax, ...) on the device (views beyond a mesh's count: copies of its view 0,
  never drawn)."""

  def __init__(self, cams_list):
    self.B = len(cams_list)
    self.n = [len(c) for c in cams_list]
    V = max(self.n)
    H, W = cams_list[0].H, cams_list[0].W
    if any((c.H, c.W) != (H, W) for c in cams_list):
      raise ValueError("fit_batched: the meshes of a combined batch must share the image size")
    self.H, self.W = H, W

    def st(k):
      return torch.stack([torch.cat([getattr(c, k)] + [getattr(c, k)[:1]] * (V - len(c))) for c in cams_list])
    self.gt, self.alpha, self.viewmat, self.K = st("gt"), st("alpha"), st("viewmat"), st("K")


def fit_combined_b(jobs, cfg, scene_extents, steps_fn, device, log_every=1000, sched=None, smooths=None, fast_penalty=False):
  """The combined fit of len(jobs) meshes in lockstep. jobs[b]: {"anchors": build_anchors dict, "cams": an.Cameras}. Returns per
  mesh (params dict (detached, its own anchors), photometric (steps,), loss (steps,)) -- fit_combined's results."""
  background = check_background_b(cfg)
  B = len(jobs)
  steps = int(cfg.combined.steps)
  L = int(cfg.levels)
  inits = [an.init_params(j["anchors"], L, float(cfg.init_opacity), device) for j in jobs]
  A = [len(p["offset"]) for p in inits]
  start = np.concatenate([[0], np.cumsum(A)])
  T = int(start[-1])                                   # row T = padding
  pad = {"scales": torch.full((1, L, 3), PAD_SCALE, device=device), "opacities": torch.full((1, L), PAD_OPACITY, device=device),
         "quats": torch.tensor([[1.0, 0, 0, 0]], device=device), "sh0": torch.zeros(1, 1, 3, device=device)}
  flat = {k: torch.cat([p[k] for p in inits] + [pad[k]]).requires_grad_(True) for k in ("scales", "opacities", "quats", "sh0")}
  offsets = [p["offset"].requires_grad_(True) for p in inits]
  off_pad = torch.zeros(1, 3, device=device)
  pos = torch.cat([torch.tensor(j["anchors"]["pos"], device=device, dtype=torch.float32) for j in jobs]
                  + [torch.zeros(1, 3, device=device)])
  # per mesh, per view: the subset's global anchor rows and levels, padded to Smax with the padding row
  counts = [j["anchors"]["slot_counts"] for j in jobs]
  Vmax = max(len(c) for c in counts)
  Smax = int(max(c.max() for c in counts))
  IDX = torch.full((B, Vmax, Smax), T, dtype=torch.int64)
  LEV = torch.zeros((B, Vmax, Smax), dtype=torch.int64)
  for b, j in enumerate(jobs):
    labs = an.per_view(j["anchors"]["labels"], counts[b])
    levs = an.per_view(j["anchors"]["levels"], counts[b])
    for v in range(len(labs)):
      IDX[b, v, :len(labs[v])] = torch.from_numpy(labs[v].astype(np.int64) + int(start[b]))
      LEV[b, v, :len(levs[v])] = torch.from_numpy(levs[v].astype(np.int64))
  IDX = IDX.to(device)
  LIDX = (IDX * L + LEV.to(device)).contiguous()                 # rows of the (T+1)*L flattened leveled params
  del LEV
  cams = StackedCams([j["cams"] for j in jobs])
  # streams (the reference's, per mesh)
  SV, CAM, BG = [], [], []
  for b in range(B):
    sv, cam, bg = combined_streams(int(cfg.seed), cams.n[b], steps, background, device)
    SV.append(sv); CAM.append(cam); BG.append(bg)
  SV = torch.tensor(np.stack(SV, 1), device=device)            # (steps, B)
  CAM = torch.tensor(np.stack(CAM, 1), device=device)
  BG = torch.stack(BG, 1) if steps else torch.zeros(0, B, 3, device=device)   # (steps, B, 3)
  lr = {k: float(cfg.lr[k]) for k in an.PARAM_KEYS}
  wd = float(cfg.lr.offset_weight_decay)
  groups = [{"params": [offsets[b]], "lr": lr["offset"] * scene_extents[b], "weight_decay": wd} for b in range(B)]
  groups += [{"params": [flat[k]], "lr": lr[k], "weight_decay": 0.0} for k in ("scales", "quats", "opacities", "sh0")]
  opt = steps_fn.adam(groups)
  ld = float(cfg.loss.lambda_dssim)
  o0, o1 = float(cfg.combined.offset_lr_start), float(cfg.combined.offset_lr_end)
  ar = torch.arange(B, device=device)
  photo_log = torch.zeros(steps, B, device=device)
  loss_log = torch.zeros(steps, B, device=device)
  smooths = smooths if smooths is not None and any(x is not None for x in smooths) else None
  tables, slow = None, smooths
  if smooths is not None and fast_penalty:   # the SmoothPenalties as one batched call (smooth_fast.CombinedTables); others per mesh
    sps, slow = _split_fast(smooths)
    if any(sp is not None for sp in sps):
      import smooth_fast
      tables = smooth_fast.CombinedTables(sps, Smax, device)
      sp_live = [b for b, sp in enumerate(sps) if sp is not None]
    if all(x is None for x in slow):
      slow = None
  SVh = SV.cpu().numpy() if (slow is not None or tables is not None) else None
  for it in range(1, steps + 1):
    sv, cam = SV[it - 1], CAM[it - 1]
    sel, lsel = IDX[ar, sv].reshape(-1), LIDX[ar, sv].reshape(-1)  # (B * Smax,): index_select gathers (anchored_fast's)
    off = torch.cat(offsets + [off_pad])
    g = lambda t, i, *tail: t.index_select(0, i).view(B, Smax, *tail)
    means, quats = g(pos, sel, 3) + g(off, sel, 3), g(flat["quats"], sel, 4)
    scales, opac = g(flat["scales"].view(-1, 3), lsel, 3), g(flat["opacities"].view(-1), lsel)
    rgb, alpha = rasterize(means, quats, scales, opac, g(flat["sh0"], sel, 1, 3), cams.viewmat[ar, cam], cams.K[ar, cam],
                           cams.W, cams.H)
    photo = steps_fn.photometric(rgb, alpha, cams.gt[ar, cam], cams.alpha[ar, cam], BG[it - 1], ld)
    loss = photo.sum()
    if tables is not None:   # batched: every mesh's SmoothPenalty term on its own subset view in one compiled call (no sync)
      fac = sps[sp_live[0]].factor(it, steps)
      if fac > 0:
        t, parts = tables(opac, quats, scales, means, sv)
        if fac != 1.0:
          t = t * fac
        loss = loss + t.sum()
        loss_log[it - 1] = t.detach()   # (0 on a mesh without the penalty: its lam row is 0)
        _fast_log(sps, sp_live, "combined", it, SVh[it - 1], t, parts, fac)
    if slow is not None:   # the fit-time smoothness hook (anchored_3dgs.SmoothPenalty), per mesh on its own unpadded subset
      for b, sm in enumerate(slow):
        if sm is None:
          continue
        v = int(SVh[it - 1, b]); n = int(counts[b][v])
        t = an.penalty_term(sm, {"means": means[b, :n], "scales": scales[b, :n], "quats": quats[b, :n], "opacities": opac[b, :n]},
                            v, "combined", it, steps)
        if t is not None:
          loss = loss + t
          loss_log[it - 1, b] = loss_log[it - 1, b] + t.detach() if tables is not None else t.detach()
    f = an.exp_factor(it, steps, o0, o1)
    mult = lr_multiplier(sched, it, steps)
    for b in range(B):
      opt.param_groups[b]["lr"] = lr["offset"] * scene_extents[b] * f * mult
    if sched:
      for gi, k in enumerate(("scales", "quats", "opacities", "sh0")):
        opt.param_groups[B + gi]["lr"] = lr[k] * mult
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    photo_log[it - 1] = photo.detach()
    if log_every and it % int(log_every) == 0:
      log.info("combined step %d: photometric %s", it, " ".join(f"{float(x):.5f}" for x in photo.detach()))
  photo_np = photo_log.cpu().numpy()
  loss_np = photo_np + loss_log.cpu().numpy()          # total = photometric + the smoothness term (0 without)
  out = []
  for b in range(B):
    s, e = int(start[b]), int(start[b + 1])
    p = {"offset": offsets[b].detach(), **{k: flat[k].detach()[s:e] for k in ("scales", "quats", "opacities", "sh0")}}
    out.append(({k: p[k].contiguous() for k in an.PARAM_KEYS}, photo_np[:, b].copy(), loss_np[:, b].copy()))
  return out


def _split_fast(smooths):
  """per mesh: (its SmoothPenalty for the batched fast tables, or None; the rest of its penalties, or None) -- a mesh's list of
  fit-time penalties (an.penalty_term's), None = none"""
  import smooth_fast
  sps, rest = [], []
  for sm in smooths:
    lst = [] if sm is None else (list(sm) if isinstance(sm, (list, tuple)) else [sm])
    fast = [x for x in lst if isinstance(x, an.SmoothPenalty) and smooth_fast.fast_capable(x)]
    if len(fast) > 1:
      raise ValueError("fit_batched fast_penalty: more than one SmoothPenalty per mesh")
    sps.append(fast[0] if fast else None)
    other = [x for x in lst if not (fast and x is fast[0])]
    rest.append(other or None)
  return sps, rest


def _fast_log(sps, live, stage, it, views, t, parts, fac):
  """SmoothPenalty.term's log entries (every log_every steps; the one host sync of such a step) for the batched fast call:
  sps[b] on its view views[b], t (B,) = lam x factor x penalty, parts (B, 3) unweighted in smooth_fast.GROUPS order"""
  import smooth_fast
  todo = [b for b in live if sps[b].log_every and it % sps[b].log_every == 0]
  if not todo:
    return
  ph = parts.cpu().numpy()
  for b in todo:
    sp, j = sps[b], int(views[b])
    lam = sp.lams[j] * fac
    if lam <= 0:
      continue
    pd = {g: float(ph[b, i]) for i, g in enumerate(smooth_fast.GROUPS) if sp.weights.get(g)}
    sp.log.append((stage, it, j, lam, float(sum(sp.weights[g] * x for g, x in pd.items())), pd))
    if hasattr(sp, "pair_log"):   # (smooth-fill: fixed pairs here, so active = candidates)
      sp.pair_log.append((stage, it, j, sp.geos[j].n_pairs, sp.geos[j].n_pairs))


# ---------------------------------------------------------------------------------------------------------------- fine-tune

class FlatBatch:
  """B flattened subsets (anchored_3dgs.view_params dicts) padded to (B, Nmax, ...) leaves (padding culled by gsplat)."""

  def __init__(self, flats, device):
    self.B = len(flats)
    self.N = [len(f["offset"]) for f in flats]
    self.Nmax = Nmax = max(self.N)

    def pad(key, tail, fill):
      out = torch.full((self.B, Nmax) + tail, fill, device=device, dtype=torch.float32)
      for b, f in enumerate(flats):
        out[b, :self.N[b]] = f[key].reshape((self.N[b],) + tail)
      return out
    self.means_original = pad("means_original", (3,), 0.0)
    self.p = {"offset": pad("offset", (3,), 0.0), "scales": pad("scales", (3,), PAD_SCALE), "quats": pad("quats", (4,), 0.0),
              "opacities": pad("opacities", (), PAD_OPACITY), "sh0": pad("sh0", (1, 3), 0.0)}
    for b in range(self.B):
      self.p["quats"][b, self.N[b]:, 0] = 1.0

  def render(self, viewmats, Ks, W, H):
    p = self.p
    return rasterize(self.means_original + p["offset"], p["quats"], p["scales"], p["opacities"], p["sh0"], viewmats, Ks, W, H)

  def flat_of(self, b):
    """grid b's flat dict (view_params' layout, detached, unpadded)"""
    n = self.N[b]
    d = {k: self.p[k][b, :n].detach().clone() for k in an.PARAM_KEYS}
    d["means_original"] = self.means_original[b, :n].clone()
    return d


def finetune_b(fb, cams, cfg, scene_extent, keys, steps_fn, smooth=None, views_j=None, fast_penalty=False):
  """anchored_3dgs.finetune for a FlatBatch (in place): view b's streams from keys[b] = [seed, M, v] (camera default_rng(key)
  rng.choice per step, colour noise_generator(key)). -> photometric (steps, B) numpy."""
  background = check_background_b(cfg)
  dev = cams.gt.device
  steps = int(cfg.finetune.steps)
  views = list(range(len(cams)))
  cam_seq, bgs = [], []
  for key in keys:
    rng = np.random.default_rng(key)
    cam_seq.append([int(rng.choice(views)) for _ in range(steps)])
    bgs.append(bg_stream(background, key, steps, dev))
  CAM = torch.tensor(np.array(cam_seq, np.int64).T.copy(), device=dev).reshape(steps, fb.B)
  BG = torch.stack(bgs, 1) if steps else torch.zeros(0, fb.B, 3, device=dev)
  for k in an.PARAM_KEYS:
    fb.p[k].requires_grad_(True)
  lr = {k: float(cfg.lr[k]) for k in an.PARAM_KEYS}
  lr["offset"] *= scene_extent
  groups = [{"params": [fb.p[k]], "lr": lr[k], "weight_decay": float(cfg.lr.offset_weight_decay) if k == "offset" else 0.0}
            for k in an.PARAM_KEYS]
  opt = steps_fn.adam(groups)
  ld = float(cfg.loss.lambda_dssim)
  p0, p1 = float(cfg.finetune.pos_lr_start), float(cfg.finetune.pos_lr_end)
  photo_log = torch.zeros(steps, fb.B, device=dev)
  pen_log = torch.zeros(steps, fb.B, device=dev)
  tables = None
  if smooth is not None and fast_penalty:   # the mesh's SmoothPenalty on all B grids in one compiled call (FinetuneTables)
    (sp,), (rest,) = _split_fast([smooth])
    if sp is not None:
      import smooth_fast
      tables = smooth_fast.FinetuneTables(sp, views_j, fb.Nmax, dev)
      smooth = rest
  for it in range(1, steps + 1):
    ci = CAM[it - 1]
    rgb, alpha = fb.render(cams.viewmat[ci], cams.K[ci], cams.W, cams.H)
    photo = steps_fn.photometric(rgb, alpha, cams.gt[ci], cams.alpha[ci], BG[it - 1], ld)
    opt.param_groups[0]["lr"] = lr["offset"] * an.exp_factor(it, steps, p0, p1)
    loss = photo.sum()
    if tables is not None:
      p = fb.p
      t, parts = tables(p["opacities"], p["quats"], p["scales"], fb.means_original + p["offset"])
      loss = loss + t.sum()
      pen_log[it - 1] = t.detach()
      _fast_log([sp] * fb.B, range(fb.B), "finetune", it, views_j, t, parts, 1.0)
    if smooth is not None:   # the smoothness hook in the fine-tune: per view on its unpadded rows (anchored_3dgs.finetune's p)
      for b, j in enumerate(views_j):
        n, p = fb.N[b], fb.p
        t = an.penalty_term(smooth, {"means": fb.means_original[b, :n] + p["offset"][b, :n], "scales": p["scales"][b, :n],
                                     "quats": p["quats"][b, :n], "opacities": p["opacities"][b, :n]}, j, "finetune", it)
        if t is not None:
          loss = loss + t
          pen_log[it - 1, b] = pen_log[it - 1, b] + t.detach() if tables is not None else t.detach()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    photo_log[it - 1] = photo.detach()
  for k in an.PARAM_KEYS:
    fb.p[k] = fb.p[k].detach()
  photo = photo_log.cpu().numpy()
  fb.loss_log = photo + pen_log.cpu().numpy()   # total per step (photometric + smoothness term): the grid's final_loss
  return photo


@torch.no_grad()
def heldout_psnr_b(fb, held):
  """anchored_3dgs.heldout_psnr per grid of the batch: mean over held's views of the full-image PSNR (render clamped, over
  black) -> (B,) numpy."""
  out = []
  for i in range(len(held)):
    vm = held.viewmat[i:i + 1].expand(fb.B, -1, -1)
    K = held.K[i:i + 1].expand(fb.B, -1, -1)
    rgb, _ = fb.render(vm, K, held.W, held.H)
    out.append(-10 * torch.log10((rgb.clamp(0, 1) - held.gt[i]).pow(2).mean((1, 2, 3))))
  return torch.stack(out, 1).double().cpu().numpy().mean(1)


def batches_of(sizes, batch_size, max_gaussians):
  """indices of sizes sorted by size, cut greedily into batches of <= batch_size with B x Nmax <= max_gaussians."""
  out, cur = [], []
  for i in sorted(range(len(sizes)), key=lambda i: sizes[i]):
    if cur and (len(cur) >= batch_size or (len(cur) + 1) * sizes[i] > max_gaussians):
      out.append(cur); cur = []
    cur.append(i)
  if cur:
    out.append(cur)
  return out


# ---------------------------------------------------------------------------------------------------------------- mesh state

def state_dir(out, M):
  return os.path.join(out, "_anchored", f"mesh{M}")


def mesh_done(out, M):
  return os.path.exists(os.path.join(state_dir(out, M), DONE))


def _with_means(reg):
  reg = {k: v for k, v in reg.items() if not k.endswith("_mean")}
  for k in ("shared", "finetuned"):
    if reg.get(k):
      reg[f"{k}_mean"] = float(np.mean(list(reg[k].values())))
  return reg


def mesh_head(cfg, M):
  """fit_mesh's bookkeeping before any loading: rows, split, names, todo views (grid + regression scores). None when DONE."""
  out = str(cfg.output_dir)
  if mesh_done(out, M):
    return None
  hdf5_path = os.path.abspath(str(cfg.hdf5_path))
  regression = cfg.regression.held_views is not None
  rows = an.mesh_rows(hdf5_path, M)
  train, held = an.split_views(len(rows), cfg.val_fraction, cfg.regression.held_views)
  name = {v: f"mesh{M}_view{v}" for v in train}
  state = state_dir(out, M)
  reg_path = os.path.join(state, "regression.json")
  reg = json.load(open(reg_path)) if (regression and os.path.exists(reg_path)) else {}
  scored = lambda v, k="finetuned": not regression or str(v) in reg.get(k, {})
  todo = [v for v in train if not (an.view_done(out, name[v], bool(cfg.save_dense)) and scored(v) and scored(v, "shared"))]
  if cfg.shared_output_dir is not None:
    raise SystemExit("fit_batched: shared_output_dir is not supported (use fit_anchored.py)")
  return {"M": M, "cfg": OmegaConf.merge(cfg, {"mesh_index": int(M)}), "hdf5_path": hdf5_path, "rows": rows, "train": train,
          "held": held, "name": name, "state": state, "reg_path": reg_path, "reg": reg, "regression": regression, "todo": todo}


def _merge_job(cfg_dict, M):
  """(worker process) the merge stage of mesh M: anchors.npz, unless there (fit_anchored's fingerprint check). -> seconds."""
  logging.basicConfig(level=logging.INFO, format="%(asctime)s [merge] %(message)s")
  import fit_anchored as fa
  cfg = OmegaConf.merge(OmegaConf.create(cfg_dict), {"mesh_index": int(M)})
  hdf5_path = os.path.abspath(str(cfg.hdf5_path))
  rows = an.mesh_rows(hdf5_path, M)
  train, _ = an.split_views(len(rows), cfg.val_fraction, cfg.regression.held_views)
  state = state_dir(str(cfg.output_dir), M)
  os.makedirs(state, exist_ok=True)
  path = os.path.join(state, "anchors.npz")
  if os.path.exists(path):
    return 0.0
  t0 = time.time()
  with h5py.File(hdf5_path, "r") as f:
    views = [an.load_view(f, rows[v]) for v in train]
  anchors = an.build_anchors(views, float(cfg.merge.r), int(cfg.levels), int(cfg.merge.k), int(cfg.merge.max_rounds))
  an.save_npz_atomic(path, fingerprint=json.dumps(fa._fingerprint(cfg, hdf5_path, rows, train)), **anchors)
  return time.time() - t0


def load_mesh(h, merge_future=None):
  """(prefetch thread) the views of mesh head h + its anchors (waits for the merge worker, or merges here). Adds views,
  held_views, mesh_path, scene_extent, anchors, sec_load, sec_merge to h."""
  import fit_anchored as fa
  cfg, M = h["cfg"], h["M"]
  t0 = time.time()
  with h5py.File(h["hdf5_path"], "r") as f:
    h["views"] = [an.load_view(f, h["rows"][v]) for v in h["train"]]
    h["held_views"] = [an.load_view(f, h["rows"][v]) for v in h["held"]] if h["regression"] else []
    mp_ = ""
    if "mesh_paths" in f and 0 <= M < f["mesh_paths"].shape[0]:
      x = f["mesh_paths"][M]
      mp_ = x.decode() if isinstance(x, bytes) else str(x)
  h["mesh_path"] = mp_
  h["scene_extent"] = an.scene_extent_of(np.stack([w["pose"] for w in h["views"]]))
  h["sec_load"] = time.time() - t0
  os.makedirs(h["state"], exist_ok=True)
  path = os.path.join(h["state"], "anchors.npz")
  if merge_future is not None:
    h["sec_merge"] = merge_future.result()
  elif not os.path.exists(path):
    t0 = time.time()
    anchors = an.build_anchors(h["views"], float(cfg.merge.r), int(cfg.levels), int(cfg.merge.k), int(cfg.merge.max_rounds))
    an.save_npz_atomic(path, fingerprint=json.dumps(fa._fingerprint(cfg, h["hdf5_path"], h["rows"], h["train"])), **anchors)
    h["sec_merge"] = time.time() - t0
  else:
    h["sec_merge"] = 0.0
  z = np.load(path)
  fa._check(path, json.loads(str(z["fingerprint"])), fa._fingerprint(cfg, h["hdf5_path"], h["rows"], h["train"]))
  h["anchors"] = {k: z[k] for k in ("labels", "slot_counts", "pos", "foot", "spacing", "color", "levels")}
  sc = np.array([len(w["u"]) for w in h["views"]], np.int64)
  if not np.array_equal(h["anchors"]["slot_counts"], sc):
    raise SystemExit(f"{path}: slot counts {h['anchors']['slot_counts'].tolist()} != the h5's {sc.tolist()}")
  return h


def combined_setup(cfg):
  """fit_anchored's combined-fit fingerprint (+ batch.combined_lr_schedule when set: a fit with it is never reused as a plain one)"""
  s = {k: OmegaConf.to_container(cfg, resolve=True)[k] for k in ("levels", "init_opacity", "seed", "combined", "lr", "loss")}
  if an.check_background(cfg) == "black":
    s["loss"].pop("background", None)
  sched = batch_cfg(cfg).get("combined_lr_schedule")
  if sched:
    s["combined_lr_schedule"] = sched
  return s


class Writer:
  """jobs run in order on one thread; the first error is re-raised on the next submit / close."""

  def __init__(self):
    self.q = queue.Queue(maxsize=512)
    self.err = None
    self.sec = 0.0
    self.t = threading.Thread(target=self._run, daemon=True)
    self.t.start()

  def _run(self):
    while True:
      job = self.q.get()
      if job is None:
        return
      if self.err is None:
        try:
          t = time.perf_counter()
          job()
          self.sec += time.perf_counter() - t
        except BaseException as e:   # noqa: BLE001
          self.err = e

  def submit(self, job):
    if self.err is not None:
      raise self.err
    self.q.put(job)

  def close(self):
    self.q.put(None)
    self.t.join()
    if self.err is not None:
      raise self.err


def _sync(device):
  if device.type == "cuda":
    torch.cuda.synchronize(device)


def _timed(h, stage, sec):
  p = os.path.join(h["state"], "timing.json")
  t = json.load(open(p)) if os.path.exists(p) else {}
  t[stage] = t.get(stage, 0.0) + float(sec)
  an.write_json_atomic(p, t)


def _free_gpu(device):
  gc.collect()
  if device.type == "cuda":
    torch.cuda.empty_cache()


def split_on_oom(items, run, what, device, on_oom=None):
  """run(items); on torch.OutOfMemoryError with more than one item: free the GPU memory of the failed attempt (its frames are
  released when the except block ends: gc + empty_cache only after it), log, call on_oom(items, seconds of the failed attempt),
  then split_on_oom on each half of items, in order. A single item that OOMs re-raises (the fatal fit error)."""
  t0 = time.time()
  try:
    run(items)
    return
  except torch.OutOfMemoryError as e:
    if len(items) <= 1:
      raise
    err = str(e).split("\n")[0][:300]
  _free_gpu(device)
  k = (len(items) + 1) // 2
  parts = [list(items[:k]), list(items[k:])]
  log.warning("OOM in %s %s; retrying as %s (%s)", what, list(items), ",".join(str(x) for x in parts), err)
  if on_oom is not None:
    on_oom(items, time.time() - t0)
  for x in parts:
    split_on_oom(x, run, what, device, on_oom)


def _pen_marks(pens):
  """the in-memory penalty logs' lengths (SmoothPenalty / ScaleReg .log, .pair_log), to drop a failed attempt's entries"""
  return [(lst, len(lst)) for p in (pens or []) for lst in (getattr(p, "log", None), getattr(p, "pair_log", None))
          if isinstance(lst, list)]


def _pen_reset(marks):
  for lst, n in marks:
    del lst[n:]


# ---------------------------------------------------------------------------------------------------------------- per group

def run_group(hs, cfg, bc, steps_fn, device, writer):
  """the loaded meshes hs: combined fit (batched over the ones without combined.npz), then every mesh's fine-tunes."""
  import fit_anchored as fa
  for h in hs:
    h["setup"] = combined_setup(cfg)
    # the fit-time penalties, as fit_anchored builds them (in the setup only when on): a list for an.penalty_term
    pens, ft_pens = [], []
    if an.smooth_active(cfg):
      lams = an.smooth_lams(h["cfg"], h["train"])   # (h["cfg"]: this mesh_index, for a {M} template)
      h["setup"]["smooth"] = {**OmegaConf.to_container(cfg.smooth, resolve=True), "lams": lams}
      sp = an.SmoothPenalty(h["views"], lams, h["cfg"], device)
      pens.append(sp)
      log.info("mesh %d smoothness penalty on: lam per view %.3g..%.3g, ramp %.2f, finetune %s", h["M"], min(lams), max(lams),
               float(cfg.smooth.ramp), bool(cfg.smooth.finetune))
      if bool(cfg.smooth.finetune):
        ft_pens.append(sp)
    if an.scale_reg_active(cfg):
      h["setup"]["scale_reg"] = OmegaConf.to_container(cfg.scale_reg, resolve=True)
      sr = an.ScaleReg(h["views"], h["cfg"], device)
      pens.append(sr)
      if bool(cfg.scale_reg.finetune):
        ft_pens.append(sr)
    h["smooth"], h["ft_pens"] = pens or None, ft_pens or None
  for h in hs:
    _timed(h, "load", h["sec_load"])
    if h["sec_merge"]:
      _timed(h, "merge", h["sec_merge"])
    h["digest"] = an.labels_digest(h["anchors"]["labels"])
    h["cams"] = an.Cameras(h["views"], device)
    h["held_cams"] = an.Cameras(h["held_views"], device) if h["regression"] else None
    h["combined_path"] = os.path.join(h["state"], "combined.npz")
    if os.path.exists(h["combined_path"]):
      z = np.load(h["combined_path"])
      fa._check(h["combined_path"], {"labels_sha1": str(z["labels_sha1"]), "n_anchors": int(z["n_anchors"]),
                                     **json.loads(str(z["setup"]))},
                {"labels_sha1": h["digest"], "n_anchors": len(h["anchors"]["pos"]), **h["setup"]})
      h["params"] = {k: torch.tensor(z[k], device=device) for k in an.PARAM_KEYS}
  need = [h for h in hs if "params" not in h]
  by_m = {h["M"]: h for h in need}

  def combined(ms):
    sub = [by_m[M] for M in ms]
    marks = _pen_marks([p for h in sub for p in (h["smooth"] or [])])
    _sync(device); t0 = time.time()
    log.info("combined fit of meshes %s (anchors %s, B=%d)", ms, [len(h["anchors"]["pos"]) for h in sub], len(sub))
    try:
      res = fit_combined_b([{"anchors": h["anchors"], "cams": h["cams"]} for h in sub], cfg, [h["scene_extent"] for h in sub],
                           steps_fn, device, log_every=int(cfg.log_every), sched=bc.get("combined_lr_schedule"),
                           smooths=[h["smooth"] for h in sub], fast_penalty=bool(bc.get("fast_penalty", False)))
    except torch.OutOfMemoryError:
      _pen_reset(marks)
      raise
    _sync(device); sec = time.time() - t0
    for h, (params, photo, loss) in zip(sub, res):
      h["params"] = params
      an.save_npz_atomic(h["combined_path"], labels_sha1=h["digest"], n_anchors=len(h["anchors"]["pos"]),
                         setup=json.dumps(h["setup"]), photom=photo, loss=loss, **{k: v.cpu().numpy() for k, v in params.items()})
      with open(os.path.join(h["state"], "combined.done"), "w") as f:
        f.write(h["digest"] + "\n")
      _timed(h, "combined", sec / len(sub))
    log.info("combined fit of %d meshes: %.1f s (%.1f s / mesh)", len(sub), sec, sec / len(sub))

  def wasted(ms, sec):   # the failed attempt's GPU time, charged to its meshes' combined time
    for M in ms:
      _timed(by_m[M], "combined", sec / len(ms))

  if need:
    split_on_oom([h["M"] for h in need], combined, "combined fit of meshes", device, wasted)
  for h in hs:
    finetune_mesh(h, cfg, bc, steps_fn, device, writer)


def finetune_mesh(h, cfg, bc, steps_fn, device, writer):
  import fit_anchored as fa
  M, mcfg = h["M"], h["cfg"]
  t0 = time.time()
  pos_t = torch.tensor(h["anchors"]["pos"], device=device, dtype=torch.float32)
  counts = h["anchors"]["slot_counts"]
  labels = an.per_view(h["anchors"]["labels"], counts)
  levels = an.per_view(h["anchors"]["levels"], counts)
  n_anchor = len(h["anchors"]["pos"])
  L = int(cfg.levels)
  todo = h["todo"]
  sizes = [int(counts[h["train"].index(v)]) for v in todo]
  meta = {"mesh_index": M, "mesh_path": h["mesh_path"]}
  reg = h["reg"]

  def batch(vs):   # one fine-tune batch: GPU work first (an OOM leaves nothing written), then the regression scores + grids
    js = [h["train"].index(v) for v in vs]
    marks = _pen_marks(h["ft_pens"])
    try:
      flats = [an.view_params(h["params"], pos_t, torch.as_tensor(labels[j], device=device),
                              torch.as_tensor(levels[j], device=device)) for j in js]
      fb = FlatBatch(flats, device)
      del flats
      if h["regression"]:
        sh = heldout_psnr_b(fb, h["held_cams"])
      photo = finetune_b(fb, h["cams"], mcfg, h["scene_extent"], [[int(cfg.seed), M, v] for v in vs], steps_fn, h["ft_pens"],
                         js, fast_penalty=bool(bc.get("fast_penalty", False)))
      if h["regression"]:
        ft = heldout_psnr_b(fb, h["held_cams"])
      params_nps = [an.flat_numpy(fb.flat_of(b)) for b in range(fb.B)]
      fls = [float(fb.loss_log[-1, b]) if len(photo) else float("nan") for b in range(fb.B)]
      B_, Nmax = fb.B, fb.Nmax
      del fb
    except torch.OutOfMemoryError:
      _pen_reset(marks)
      raise
    if h["regression"]:
      for b, v in enumerate(vs):
        reg.setdefault("shared", {})[str(v)] = float(sh[b])
        reg.setdefault("finetuned", {})[str(v)] = float(ft[b])
      an.write_json_atomic(h["reg_path"], _with_means(reg))   # before the grids (a kill in between refits these views)
    for b, (v, j) in enumerate(zip(vs, js)):
      lv = torch.as_tensor(levels[j])
      extra = {"n_anchors": n_anchor, "num_slots": int(len(lv)), "scene_extent": h["scene_extent"],
               "level_counts": torch.bincount(lv, minlength=L).tolist()}
      config = fa._view_config(mcfg, h["hdf5_path"], h["rows"], h["train"], h["held"], v, "finetune",
                               int(cfg.combined.steps) + int(cfg.finetune.steps), extra)
      view = {k: h["views"][j][k] for k in ("u", "v", "layer", "valid")}   # (the views are freed before the writer gets here)
      writer.submit(lambda name=h["name"][v], view=view, params_np=params_nps[b], config=config, se=h["scene_extent"],
                    fl=fls[b]:
                    an.write_view(str(cfg.output_dir), name, params_np, view, meta, config, se, fl, bool(cfg.save_dense)))
    log.info("mesh %d views %s fine-tuned (B=%d, Nmax=%d)%s", M, vs, B_, Nmax,
             f", held-out PSNR mean {np.mean(ft):.3f}" if h["regression"] else "")

  for bi in batches_of(sizes, int(bc["finetune"]), float(bc["max_gaussians"])):
    split_on_oom([todo[i] for i in bi], batch, f"fine-tune of mesh {M} views", device)
  sec = time.time() - t0
  train, regression, reg_path, state = h["train"], h["regression"], h["reg_path"], h["state"]

  def _finish():
    _timed(h, "finetune", sec)
    if regression:
      unscored = [v for v in train if not (str(v) in reg.get("finetuned", {}) and str(v) in reg.get("shared", {}))]
      if unscored:
        raise RuntimeError(f"mesh {M}: views {unscored} have no held-out score in {reg_path}")
      an.write_json_atomic(reg_path, _with_means(reg))
    an.write_json_atomic(os.path.join(state, DONE), {"mesh_index": M, "train_views": len(train), "time": time.time(),
                                                     "driver": "fit_batched"})
    log.info("mesh %d DONE", M)
  writer.submit(_finish)   # after the mesh's grids (one writer thread: in order)


# ---------------------------------------------------------------------------------------------------------------- driver

class Prefetcher:
  """the next groups' load_mesh on one thread (depth 1 group), merges on a spawned worker process (submitted one group ahead)."""

  def __init__(self, groups, cfg, use_pool):
    self.q = queue.Queue(maxsize=1)
    self.pool = cf.ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) if use_pool else None
    self.cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    self.groups = groups
    self.futs = {}
    self.t = threading.Thread(target=self._run, daemon=True)
    self.t.start()

  def _submit(self, g):
    if self.pool is None or g >= len(self.groups):
      return
    for h in self.groups[g]:
      if h["M"] not in self.futs and not os.path.exists(os.path.join(h["state"], "anchors.npz")):
        self.futs[h["M"]] = self.pool.submit(_merge_job, self.cfg_dict, h["M"])

  def _run(self):
    try:
      self._submit(0)
      for g, hs in enumerate(self.groups):
        self._submit(g + 1)
        self.q.put(([load_mesh(h, self.futs.get(h["M"])) for h in hs], None))
      self.q.put(None)
    except BaseException as e:   # noqa: BLE001 -- re-raised in the main thread
      self.q.put((None, e))

  def __iter__(self):
    while True:
      it = self.q.get()
      if it is None:
        return
      hs, e = it
      if e is not None:
        raise e
      yield hs

  def close(self):
    if self.pool is not None:
      self.pool.shutdown(wait=True, cancel_futures=True)


def run_worker(cfg, meshes):
  """fit the not-DONE meshes of `meshes` in groups of batch.meshes (this process, one GPU)."""
  bc = batch_cfg(cfg)
  check_background_b(cfg)
  device = torch.device(str(cfg.device))
  steps_fn = Steps(bc["fast_step"], bc["compile"])
  heads = [h for h in (mesh_head(cfg, M) for M in meshes) if h is not None]
  writer = Writer()
  for h in heads:
    if not h["todo"]:   # every view done (a kill before DONE): only the marker
      os.makedirs(h["state"], exist_ok=True)
      finetune_mesh_noop(h, writer)
  heads = [h for h in heads if h["todo"]]
  B = max(1, int(bc["meshes"]))
  groups = [heads[i:i + B] for i in range(0, len(heads), B)]
  t_start, n_done, t_wait = time.time(), 0, 0.0
  pre = Prefetcher(groups, cfg, bool(bc["prefetch"]))
  try:
    tw = time.time()
    for hs in pre:
      t_wait += time.time() - tw
      log.info("=== meshes %s (waited %.1f s for data so far)", [h["M"] for h in hs], t_wait)
      run_group(hs, cfg, bc, steps_fn, device, writer)
      n_done += len(hs)
      el = time.time() - t_start
      log.info("worker: %d meshes in %.0f s (%.1f s / mesh, %.1f meshes/h)", n_done, el, el / n_done, 3600 * n_done / el)
      for h in hs:   # free the GPU tensors (the penalties hold every view's slot / pair tables) and the host anchors: `heads`
        for k in ("cams", "held_cams", "params", "views", "held_views", "smooth", "ft_pens", "anchors"):   # keeps h to the end
          h.pop(k, None)
      tw = time.time()
  finally:
    pre.close()
    writer.close()
  el = time.time() - t_start
  log.info("WORKER_DONE %d meshes, %.0f s wall, waiting for data %.0f s, writer busy %.0f s", n_done, el, t_wait, writer.sec)


def finetune_mesh_noop(h, writer):
  reg, M, train = h["reg"], h["M"], h["train"]

  def _finish():
    if h["regression"]:
      an.write_json_atomic(h["reg_path"], _with_means(reg))
    an.write_json_atomic(os.path.join(h["state"], DONE), {"mesh_index": M, "train_views": len(train), "time": time.time(),
                                                          "driver": "fit_batched"})
  writer.submit(_finish)


def _worker_main(cfg_dict, meshes, rank):
  logging.basicConfig(level=logging.INFO, format=f"%(asctime)s [w{rank}] %(message)s")
  run_worker(OmegaConf.create(cfg_dict), meshes)


def shard_meshes(cfg):
  if cfg.get("mesh_indices") is None:
    return [int(cfg.mesh_index)]
  if cfg.mesh_indices == "all":
    with h5py.File(str(cfg.hdf5_path), "r") as f:
      return [int(m) for m in np.unique(np.asarray(f["mesh_index"]))]
  return [int(m) for m in cfg.mesh_indices]


def _expected_grids(cfg, meshes):
  with h5py.File(str(cfg.hdf5_path), "r") as f:
    mesh_index = np.asarray(f["mesh_index"])
  names = set()
  for M in meshes:
    train, _ = an.split_views(int((mesh_index == M).sum()), cfg.val_fraction, cfg.regression.held_views)
    names |= {f"mesh{M}_view{v}.h5" for v in train}
  return names


def _cleanup(out, meshes):
  sparse = os.path.join(out, an.SPARSE_DIR)
  n = 0
  if os.path.isdir(sparse):
    n = len(os.listdir(sparse))
    shutil.rmtree(sparse)
  for M in meshes:
    st = state_dir(out, M)
    for p in [os.path.join(st, k) for k in INTERMEDIATES] + glob.glob(os.path.join(st, "*.tmp*")):
      if os.path.exists(p):
        os.remove(p)
  return n


def fit_shard(cfg: DictConfig) -> None:
  """dataset-builder's fit_anchored.fit_shard with the batched fit: every listed mesh (DONE ones skipped), batch.procs worker
  processes, then -- with cfg.packed -- pack and clean up. Raises on any fit error."""
  out = str(cfg.output_dir)
  meshes = shard_meshes(cfg)
  packed = None if cfg.get("packed") is None else os.path.abspath(str(cfg.packed))
  if packed is not None and os.path.exists(packed):
    not_done = [M for M in meshes if not mesh_done(out, M)]
    if not_done:
      raise SystemExit(f"{packed} exists but meshes {not_done[:20]} are not DONE (a different mesh list?)")
    tmp = packed + ".tmp"
    if os.path.exists(tmp) and os.path.samefile(packed, tmp):
      os.remove(tmp)
    n = _cleanup(out, meshes)
    log.info("%s: packed already, %d meshes DONE%s", packed, len(meshes), f" (removed {n} leftover grid files)" if n else "")
    return
  bc = batch_cfg(cfg)
  t0 = time.time()
  todo = [M for M in meshes if not mesh_done(out, M)]
  W = max(1, int(bc["procs"]))
  if W == 1 or len(todo) <= 1:
    run_worker(cfg, todo)
  else:
    ctx = mp.get_context("spawn")
    cd = OmegaConf.to_container(cfg, resolve=True)
    ps = [ctx.Process(target=_worker_main, args=(cd, todo[w::W], w)) for w in range(W)]
    for p in ps:
      p.start()
    for p in ps:
      p.join()
    bad = [w for w, p in enumerate(ps) if p.exitcode != 0]
    if bad:
      raise RuntimeError(f"fit_batched: workers {bad} failed (exit codes {[ps[w].exitcode for w in bad]})")
  not_done = [M for M in meshes if not mesh_done(out, M)]
  if not_done:
    raise RuntimeError(f"meshes {not_done[:20]} not DONE after the fit")
  log.info("all %d meshes DONE (%.0f s in this run)", len(meshes), time.time() - t0)
  if packed is None:
    return
  sparse = os.path.join(out, an.SPARSE_DIR)
  for p in glob.glob(os.path.join(sparse, "*.tmp")):
    os.remove(p)
  have = {os.path.basename(p) for p in glob.glob(os.path.join(sparse, "*.h5"))}
  want = _expected_grids(cfg, meshes)
  if have != want:
    raise SystemExit(f"{sparse}: {len(want - have)} grids missing (e.g. {sorted(want - have)[:3]}), {len(have - want)} not of "
                     f"the listed meshes (e.g. {sorted(have - want)[:3]}): not packing")
  r = grid_io.pack_dir(sparse, packed)
  log.info("packed %d grids -> %s (%.2f GB, verified, %.0f s; %d grids not one contiguous byte range)", r["n_grids"], packed,
           r["bytes"] / 1e9, r["seconds"], len(r["overlapping"]))
  n = _cleanup(out, meshes)
  log.info("removed %d per-view grid files and the fit intermediates", n)


@hydra.main(version_base=None, config_path="conf", config_name="fit_batched")
def main(cfg: DictConfig) -> None:
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
  os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
  if (cfg.get("mesh_index") is None) == (cfg.get("mesh_indices") is None):
    raise SystemExit("set exactly one of mesh_index (one mesh) and mesh_indices (a list, or all)")
  if cfg.get("mesh_index") is not None and cfg.get("packed") is not None:
    raise SystemExit("packed needs mesh_indices")
  fit_shard(cfg)


if __name__ == "__main__":
  main()
