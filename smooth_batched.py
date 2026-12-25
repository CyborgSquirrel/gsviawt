#!/usr/bin/env python3
"""Batched driver of smooth_finetune.py: the same per-grid fine-tune (smooth_finetune.one_grid's semantics, same outputs), but
several view-grids of ONE mesh optimized together in one optimizer step, the next mesh's data prefetched on a CPU thread and the
grid files written on a writer thread.

Per mesh M (this worker's meshes, sorted, [worker::num_workers]; resumable per view like smooth_finetune):
  - its 50 views loaded once (prefetch thread: h5 reads, unprojection, the todo grids' rows + their pairs), the 45 training
    views' targets uploaded once
  - the todo grids sorted by Gaussian count and cut into batches of <= batch_size grids with <= max_gaussians padded Gaussians
    (B x Nmax); a batch = padded leaf params (B, Nmax, ...) (padding: opacity logit -30, log-scale -20 -> culled by gsplat, no
    gradient), one gsplat.rasterization call per step with a batch dim (each grid its OWN camera), loss = sum_b [photo_b +
    lam_b pen_b] (grids independent: each grid's gradient is its single-grid gradient), one Adam per parameter over the padded
    tensors (elementwise, so per grid identical to the reference's own Adam)
  - every grid keeps the reference's random streams (camera rng default_rng([seed, shard, mesh, view]); the colour-background
    torch generator drawn step by step in the reference's order, up front), its lam calibration (frac x L0 / P0, L0 with the
    gen0 draws), its PSNR log, its record attr and json
All grids of a batch share the mesh: the same scene_extent (offset lr), cameras and fit config (checked per grid like one_grid).

Step functions: smooth_fast.py's fused penalty_b / photometric_b / AdamW (fast_step=true, default) or the plain batched
references in this file (fast_step=false). The batch renders unpacked: gsplat 1.5.3's packed mode is wrong for batch index > 0.
lam is calibrated with the reference photometric (as one_grid does), so it equals smooth_finetune's. A mesh's grids are batched
only with grids of the same fit config. Equivalence: bla/smooth_speed/throughput/README.md.

    python smooth_batched.py grids=<shard>/anchored_wd0.3_rbg/grids.h5 source_h5=<render.h5> \
        out_dir=<shard>/anchored_wd0.3_rbg_smooth50 shard_id=4 [batch_size=16 max_gaussians=3e6] [worker=0 num_workers=1]
    then smooth_finetune.py ... mode=pack / mode=validate (or mode=pack|validate here: the same functions)

lam_from=<a finished fine-tune's out_dir> (default null: every grid's own calibration): each grid's lam is taken from that run's
_smooth/<name>.json (stored_lam) -- for fine-tuning a slot-sorted copy (reassign_grids.py) of that run's input grids with the
lam of the unsorted grid (the slot-sort study's recipe); the own calibration is logged as lam_own.
"""

import json
import logging
import os
import queue
import threading
import time

import h5py
import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig

import grid_io
import smooth_finetune as sf

log = logging.getLogger(__name__)

KEYS = ("offset", "scales", "quats", "opacities", "sh0")
SQRT2 = float(np.sqrt(2.0))


# ---------------------------------------------------------------------------------------------------------------- batch

class Batch:
  """B grids (flat param dicts of different N, their Geo, all on one device) -> padded params p {key: (B, Nmax, ...)} +
  flattened pair indices I, J into B * Nmax with the per-pair grid id pg; per-Gaussian foot / log foot (B, Nmax), per-grid
  world -> camera rotation R (B, 3, 3), n_pairs (B,)."""

  def __init__(self, flats, geos, device):
    self.B = B = len(flats)
    self.N = [len(f["offset"]) for f in flats]
    self.Nmax = Nmax = max(self.N)

    def pad(key, tail, fill):
      out = torch.full((B, Nmax) + tail, fill, device=device, dtype=torch.float32)
      for b, f in enumerate(flats):
        out[b, :self.N[b]] = f[key].reshape((self.N[b],) + tail)
      return out
    self.means_original = pad("means_original", (3,), 0.0)
    self.p = {"offset": pad("offset", (3,), 0.0), "scales": pad("scales", (3,), -20.0), "quats": pad("quats", (4,), 0.0),
              "opacities": pad("opacities", (), -30.0), "sh0": pad("sh0", (1, 3), 0.0)}
    self.foot = torch.ones(B, Nmax, device=device)
    self.R = torch.eye(3, device=device).repeat(B, 1, 1)
    I, J, pg = [], [], []
    for b, g in enumerate(geos):
      if getattr(g, "gate", "peel") == "dist3d":
        raise ValueError("smooth_batched: the dist3d pair gate is dynamic -- only smooth_finetune.penalty has it")
      self.p["quats"][b, self.N[b]:, 0] = 1.0
      self.foot[b, :self.N[b]] = g.foot
      self.R[b] = g.R
      I.append(g.I + b * Nmax); J.append(g.J + b * Nmax)
      pg.append(torch.full((len(g.I),), b, device=device, dtype=torch.int64))
    self.I, self.J, self.pg = torch.cat(I), torch.cat(J), torch.cat(pg)
    self.n_pairs = torch.bincount(self.pg, minlength=B).float()
    self.logfoot = torch.log(self.foot)

  def flat_of(self, b):
    """grid b's flat params (detached, unpadded), smooth_finetune's layout"""
    n = self.N[b]
    d = {k: self.p[k][b, :n].detach().clone() for k in KEYS}
    d["means_original"] = self.means_original[b, :n].clone()
    return d


def render_raw(bt, viewmats, Ks, W, H):
  """-> raw (unclamped) rgb (B, H, W, 3) over black, alpha (B, H, W, 1); grid b rendered with camera viewmats[b] (B, 4, 4).
  Unpacked: gsplat 1.5.3's packed mode renders batch index > 0 wrong."""
  import gsplat
  p = bt.p
  rgb, alpha, _ = gsplat.rasterization(
    means=bt.means_original + p["offset"], quats=F.normalize(p["quats"], dim=-1), scales=torch.exp(p["scales"]),
    opacities=torch.sigmoid(p["opacities"]), colors=p["sh0"], sh_degree=0,
    viewmats=viewmats[:, None], Ks=Ks[:, None], width=W, height=H, render_mode="RGB", packed=False)
  return rgb[:, 0], alpha[:, 0]


def _photometric_b_ref(rgb, alpha, gt, gt_alpha, bg, lambda_dssim, _cache={}):
  """per image (1 - l) L1 + l D-SSIM of the render and the GT, both composited over bg (B, 3); raw rgb / alpha clamped like
  fit_3dgs.render -> (B,). (anchored_3dgs.step_target + photometric, batched.)"""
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


def _penalty_b_ref(bt, s, delta, weights, cull, log_floor=float(np.log(0.1))):
  """per grid: smooth_finetune.penalty (sum_g w_g mean_{its pairs, channels} Huber_delta(Delta_g / s_g), opacity pairs with a
  culled end dropped) -> (tot (B,), {g: (B,) detached})"""
  p, B, Nm = bt.p, bt.B, bt.Nmax
  op = p["opacities"].reshape(-1)
  q = {}
  if weights.get("opacity"):
    q["opacity"] = op.clamp(-7, 7)[:, None]
  if weights.get("shape_a"):
    ls = torch.clamp(p["scales"] - bt.logfoot[..., None], min=log_floor).reshape(-1, 3)
    Rq = sf.quat_matrix(p["quats"].reshape(-1, 4)).view(B, Nm, 3, 3)
    Rc = (bt.R[:, None, :, :, None] * Rq[:, :, None, :, :]).sum(3).reshape(-1, 3, 3)
    Lc = (Rc[:, :, None, :] * (2 * ls)[:, None, None, :] * Rc[:, None, :, :]).sum(-1)
    q["shape_a"] = torch.stack([Lc[:, 0, 0], Lc[:, 1, 1], Lc[:, 2, 2], SQRT2 * Lc[:, 0, 1], SQRT2 * Lc[:, 0, 2],
                                SQRT2 * Lc[:, 1, 2]], -1)
  if weights.get("offset"):
    q["offset"] = (torch.einsum("bnk,bjk->bnj", p["offset"], bt.R) / bt.foot[..., None]).reshape(-1, 3)
  tot, parts = op.new_zeros(B), {}
  for g, w in weights.items():
    if not w:
      continue
    v = q[g] / s[g]
    h = F.huber_loss(v[bt.I], v[bt.J], delta=delta, reduction="none").sum(1)
    if g == "opacity":
      with torch.no_grad():
        ok = ((op[bt.I] >= cull) & (op[bt.J] >= cull)).float()
      h = h * ok
      cnt = torch.zeros(B, device=h.device).index_add_(0, bt.pg, ok)
    else:
      cnt = bt.n_pairs
    hb = torch.zeros(B, device=h.device, dtype=h.dtype).index_add_(0, bt.pg, h) / (cnt.clamp_min(1) * v.shape[1])
    parts[g] = hb.detach()
    tot = tot + float(w) * hb
  return tot, parts


# the step functions: smooth_fast's fused / compiled ones (same signatures, cfg.fast_step) or the plain references above
penalty_b, photometric_b, _FAST = _penalty_b_ref, _photometric_b_ref, [False]


def use_fast(on):
  """select smooth_fast's penalty_b / photometric_b / fused AdamW (on) or the plain reference implementations (off)"""
  global penalty_b, photometric_b
  if on:
    import smooth_fast
    penalty_b, photometric_b = smooth_fast.penalty_b, smooth_fast.photometric_b
  else:
    penalty_b, photometric_b = _penalty_b_ref, _photometric_b_ref
  _FAST[0] = bool(on)


def make_opt(params, lrs, offset_wd):
  """-> (optimizers, set_lr(key, lr)): smooth_fast's one fused AdamW (use_fast), else one Adam / AdamW per key (the
  reference's make_adam)."""
  if _FAST[0]:
    import smooth_fast
    opt, gi = smooth_fast.make_fused_adamw(params, lrs, offset_wd)

    def set_lr(k, lr):
      opt.param_groups[gi[k]]["lr"] = lr
    return [opt], set_lr
  import anchored_3dgs as an
  opt = an.make_adam(params, lrs, offset_wd)

  def set_lr(k, lr):
    opt[k].param_groups[0]["lr"] = lr
  return list(opt.values()), set_lr


def draw_streams(keys, seed, n_views, steps, device):
  """per grid the reference's camera sequence (rng.choice per step) and colour draws (torch.rand(3, generator) per step) ->
  cam (steps, B) int64, bg (steps, B, 3), both on device."""
  import anchored_3dgs as an
  views = list(range(n_views))
  cams, bgs = [], []
  for key in keys:
    rng = np.random.default_rng([int(seed)] + list(key))
    cams.append([int(rng.choice(views)) for _ in range(steps)])
    gen = an.noise_generator(device, [int(seed)] + list(key))
    bgs.append(torch.stack([torch.rand(3, device=device, generator=gen) for _ in range(steps)]))
  return torch.tensor(np.array(cams).T.copy(), device=device, dtype=torch.int64), torch.stack(bgs, 1)


def lr_multiplier(sched, it, steps):
  """sched None: 1 (the reference). {boost: k, shape: linear|cos|const}: every lr x a factor going k -> 1 over the run."""
  if not sched:
    return 1.0
  k, shape = float(sched["boost"]), str(sched.get("shape", "linear"))
  x = (it - 1) / max(1, steps - 1)
  w = {"linear": 1 - x, "cos": 0.5 * (1 + np.cos(np.pi * x)), "const": 1.0}[shape]
  return 1.0 + (k - 1.0) * w


def finetune_b(bt, cams, fit, scene_extent, steps, lam, s, pc, cam_seq, bg_seq, sched=None, ckpt=None):
  """smooth_finetune.finetune for a Batch, in place on bt.p. lam (B,) tensor. sched: lr_multiplier's dict (None = the
  reference). ckpt: optional fn(it) called after step it. -> photo (steps, B), pen (steps, B) device tensors."""
  import anchored_3dgs as an
  for k in KEYS:
    bt.p[k].requires_grad_(True)
  lrs = {k: float(fit.lr[k]) for k in KEYS}
  lrs["offset"] *= scene_extent
  opts, set_lr = make_opt(bt.p, lrs, fit.lr.offset_weight_decay)
  ld = float(fit.loss.lambda_dssim)
  dev = cams.gt.device
  photo_log = torch.zeros(steps, bt.B, device=dev)
  pen_log = torch.zeros(steps, bt.B, device=dev)
  use_pen = bool((lam > 0).any())
  p0, p1 = float(fit.finetune.pos_lr_start), float(fit.finetune.pos_lr_end)
  for it in range(1, steps + 1):
    ci = cam_seq[it - 1]
    rgb, alpha = render_raw(bt, cams.viewmat[ci], cams.K[ci], cams.W, cams.H)
    photo = photometric_b(rgb, alpha, cams.gt[ci], cams.alpha[ci], bg_seq[it - 1], ld)
    m = lr_multiplier(sched, it, steps)
    for k in KEYS:
      set_lr(k, lrs[k] * m * (an.exp_factor(it, steps, p0, p1) if k == "offset" else 1.0))
    loss = photo.sum()
    if use_pen:
      pen, _ = penalty_b(bt, s, pc.delta, pc.weights, pc.cull)
      loss = loss + (lam * pen).sum()
      pen_log[it - 1] = pen.detach()
    for o in opts:
      o.zero_grad(set_to_none=True)
    loss.backward()
    for o in opts:
      o.step()
    photo_log[it - 1] = photo.detach()
    if ckpt is not None:
      ckpt(it)
  for k in KEYS:
    bt.p[k] = bt.p[k].detach()
  return photo_log, pen_log


@torch.no_grad()
def calib_b(bt, cams, keys, fit, s, pc):
  """smooth_finetune.one_grid's calibration per grid: L0 (B,) = mean over the training views of the photometric loss with the
  gen0 ([12345, shard, mesh, view]) colour draws; P0 (B,), parts0."""
  import anchored_3dgs as an
  dev = cams.gt.device
  n = len(cams)
  gens = [an.noise_generator(dev, [12345] + list(k)) for k in keys]
  bg = torch.stack([torch.stack([torch.rand(3, device=dev, generator=g) for _ in range(n)]) for g in gens], 1)  # (n, B, 3)
  L = torch.zeros(bt.B, device=dev)
  ld = float(fit.loss.lambda_dssim)
  for i in range(n):
    ci = torch.full((bt.B,), i, device=dev, dtype=torch.int64)
    rgb, alpha = render_raw(bt, cams.viewmat[ci], cams.K[ci], cams.W, cams.H)
    # always the reference photometric (one_grid's L0 uses an.photometric even with fast_step): lam identical to smooth_finetune
    L += _photometric_b_ref(rgb, alpha, cams.gt[ci], cams.alpha[ci], bg[i], ld)
  P0, parts0 = penalty_b(bt, s, pc.delta, pc.weights, pc.cull)
  return L / n, P0, parts0


@torch.no_grad()
def psnr_b(bt, cams, view_of_grid):
  """(B,) PSNR over black (render clamped) of grid b at cams view view_of_grid[b]."""
  ci = torch.as_tensor(view_of_grid, device=cams.gt.device, dtype=torch.int64)
  rgb, _ = render_raw(bt, cams.viewmat[ci], cams.K[ci], cams.W, cams.H)
  return -10 * torch.log10((rgb.clamp(0, 1) - cams.gt[ci]).pow(2).mean((1, 2, 3)))


@torch.no_grad()
def psnr_all(bt, held_cams, anchor_j, cams):
  held = torch.stack([psnr_b(bt, held_cams, [i] * bt.B) for i in range(len(held_cams))], 1)   # (B, n_held)
  return held, psnr_b(bt, cams, anchor_j)


# ---------------------------------------------------------------------------------------------------------------- data

def geo_to(geo, device):
  for k in ("anchor", "R", "foot", "I", "J"):
    setattr(geo, k, getattr(geo, k).to(device, non_blocking=True))
  return geo


def prepare_mesh(cfg, m, index, names, out, held):
  """CPU part of a mesh (runs on the prefetch thread): its views (load_mesh's reads, no upload), the todo grids' rows, fit
  configs and pairs (Geo on the CPU), with one_grid's checks. -> None when nothing is left to do."""
  import anchored_3dgs as an
  rows = an.mesh_rows(cfg.source_h5, m)
  if len(rows) != 50:
    raise RuntimeError(f"mesh {m}: {len(rows)} views")
  train, held_ = an.split_views(len(rows), 0.1, held)
  assert held_ == held
  todo = [v for v in train if rows[v] in index and not os.path.exists(os.path.join(out, "grids_sparse", names[rows[v]]))]
  if not todo:
    return None
  t = time.perf_counter()
  with h5py.File(cfg.source_h5, "r") as f:
    views = {v: an.load_view(f, rows[v]) for v in train + held}
    for v in views:
      views[v]["Kd"] = np.asarray(f["depth_intrinsics"][rows[v]]).astype(np.float64)
      views[v]["depth"] = np.asarray(f["depth_peel"][rows[v]])
  scene_extent = an.scene_extent_of(np.stack([views[v]["pose"] for v in train]))
  grids = []
  for v in todo:
    name, ref = names[rows[v]], index[rows[v]]
    g = grid_io.read_grid(ref)
    src = grid_io.packed_file(ref.path)[ref.group]
    if int(g.attrs["mesh_index"]) != m or int(g.attrs["primary_view_in_mesh"]) != v:
      raise RuntimeError(f"{name}: attrs mesh {g.attrs['mesh_index']} view {g.attrs['primary_view_in_mesh']}")
    fit = sf.fit_config(src)
    if str(fit.loss.background) != "color" or [int(x) for x in fit.regression.held_views] != held:
      raise RuntimeError(f"{name}: fit config background {fit.loss.background} held {fit.regression.held_views}")
    if abs(float(g.attrs["scene_extent"]) - scene_extent) > 1e-4 * scene_extent:
      raise RuntimeError(f"{name}: scene_extent {g.attrs['scene_extent']} != {scene_extent}")
    geo = sf.view_geo(views[v], g, cfg.k_surf, torch.device("cpu"))
    grids.append({"v": v, "name": name, "ref": ref, "grid": g, "fit": fit, "geo": geo, "row": ref.row})
  for gr in grids:   # batches never mix fit configs (batches_of groups by this key)
    gr["fit_key"] = json.dumps(sf.OmegaConf.to_container(gr["fit"]), sort_keys=True)
  return {"m": m, "rows": rows, "train": train, "views": views, "scene_extent": scene_extent, "grids": grids,
          "sec_prep": time.perf_counter() - t}


def batches_of(grids, batch_size, max_gaussians):
  """grids grouped by fit config (g["fit_key"], if present: a batch shares one config), each group sorted by Gaussian count
  and cut greedily into batches of <= batch_size grids with B x Nmax <= max_gaussians."""
  groups = {}
  for g in grids:
    groups.setdefault(g.get("fit_key"), []).append(g)
  out = []
  for key in sorted(groups, key=str):
    cur = []
    for g in sorted(groups[key], key=lambda g: len(g["grid"].idx[0])):
      n = len(g["grid"].idx[0])
      if cur and (len(cur) >= batch_size or (len(cur) + 1) * n > max_gaussians):
        out.append(cur); cur = []
      cur.append(g)
    if cur:
      out.append(cur)
  return out


class Prefetcher:
  """prepare_mesh of the next meshes on one thread, depth 1 (the next mesh is read while this one trains)."""

  def __init__(self, fn, meshes):
    self.q = queue.Queue(maxsize=1)
    self.t = threading.Thread(target=self._run, args=(fn, meshes), daemon=True)
    self.t.start()

  def _run(self, fn, meshes):
    for m in meshes:
      try:
        self.q.put((m, fn(m), None))
      except BaseException as e:   # noqa: BLE001 -- re-raised in the main thread
        self.q.put((m, None, e))
        return
    self.q.put(None)

  def __iter__(self):
    while True:
      it = self.q.get()
      if it is None:
        return
      m, d, e = it
      if e is not None:
        raise e
      yield m, d


class Writer:
  """grid files + jsons written on one thread (write_grid fsyncs and reads back); errors re-raised on the next submit / close."""

  def __init__(self):
    self.q = queue.Queue(maxsize=256)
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


def _write_one(out, src, rows, record, info, t_start):
  sf.write_grid(os.path.join(out, "grids_sparse", info["name"]), src, rows, {"smooth_finetune": json.dumps(record)})
  info["sec_total"] = time.perf_counter() - t_start
  tmp = os.path.join(out, "_smooth", info["name"][:-3] + ".json.tmp")
  with open(tmp, "w") as f:
    json.dump(info, f)
  os.replace(tmp, tmp[:-4])


# ---------------------------------------------------------------------------------------------------------------- run

def stored_lam(lam_from, g, m, L0, rtol):
  """lam_from (a finished fine-tune's out_dir): grid g's lam = that run's (its _smooth/<name>.json) instead of this grid's own
  calibration -- for a render-exact rearrangement of that run's input grid (a slot sort), whose penalty P0 differs (the pairs are
  slot neighbours) but whose photometric loss does not: the json must be the same grid (name, row, mesh, view) and its start
  photometric L0 equal this grid's to rtol."""
  p = os.path.join(lam_from, "_smooth", g["name"][:-3] + ".json")
  if not os.path.exists(p):
    raise RuntimeError(f"lam_from: {p} missing")
  with open(p) as f:
    info = json.load(f)
  for k, want in (("name", g["name"]), ("row", int(g["row"])), ("mesh", int(m)), ("view", int(g["v"]))):
    if info[k] != want:
      raise RuntimeError(f"lam_from {p}: {k} {info[k]!r} != {want!r}")
  if not abs(float(info["L0"]) - L0) <= rtol * abs(float(info["L0"])):
    raise RuntimeError(f"lam_from {p}: L0 {info['L0']:.7g} != this grid's {L0:.7g} (rtol {rtol}): not the same Gaussians?")
  return float(info["lam"])


def run_batch(cfg, sh, D, gs, cams, held_cams, s, pc, device, out, writer):
  """one batch of grids of mesh D["m"]: calibrate, fine-tune, PSNR before / after, queue the writes. -> list of info dicts"""
  t0 = time.perf_counter()
  m, B = D["m"], len(gs)
  for g in gs:
    geo_to(g["geo"], device)
  flats = [sf.from_grid(g["grid"].rows, g["geo"].anchor, device) for g in gs]
  bt = Batch(flats, [g["geo"] for g in gs], device)
  del flats
  keys = [[int(sh), int(m), int(g["v"])] for g in gs]
  fit = gs[0]["fit"]
  anchor_j = [D["train"].index(g["v"]) for g in gs]
  L0, P0, parts0 = calib_b(bt, cams, keys, fit, s, pc)
  held0, anc0 = psnr_all(bt, held_cams, anchor_j, cams)
  L0c, P0c = L0.cpu().numpy(), P0.cpu().numpy()
  lam_own = [sf.calibrate_lam(cfg.frac, float(a), float(b), cfg.min_p0) for a, b in zip(L0c, P0c)]
  lam_from = cfg.get("lam_from")
  lam_l = lam_own if not lam_from else [stored_lam(lam_from, g, m, float(L0c[b]), float(cfg.lam_from_l0_rtol))
                                        for b, g in enumerate(gs)]
  lam = torch.tensor(lam_l, device=device, dtype=torch.float32)
  steps = int(cfg.steps)
  cam_seq, bg_seq = draw_streams(keys, cfg.seed, len(cams), steps, device)
  torch.cuda.synchronize(); t1 = time.perf_counter()
  with torch.enable_grad():
    photo, pen = finetune_b(bt, cams, fit, D["scene_extent"], steps, lam, s, pc, cam_seq, bg_seq, sched=cfg.get("lr_schedule"))
  torch.cuda.synchronize(); t_loop = time.perf_counter() - t1
  P1, parts1 = penalty_b(bt, s, pc.delta, pc.weights, pc.cull)
  held1, anc1 = psnr_all(bt, held_cams, anchor_j, cams)
  c = lambda x: x.detach().cpu().numpy()
  held0, anc0, held1, anc1, P1 = c(held0), c(anc0), c(held1), c(anc1), c(P1)
  parts0 = {k: c(v) for k, v in parts0.items()}
  parts1 = {k: c(v) for k, v in parts1.items()}
  photo = c(photo)
  infos = []
  for b, g in enumerate(gs):
    rows = sf.to_rows(bt.flat_of(b))
    gr = g["grid"]
    info = {"name": g["name"], "row": g["row"], "mesh": m, "view": g["v"], "N": bt.N[b], "pairs": g["geo"].n_pairs,
            "pairs_all": g["geo"].n_pairs_all, "L0": float(L0c[b]), "P0": float(P0c[b]),
            "parts0": {k: float(v[b]) for k, v in parts0.items()}, "lam": lam_l[b], "lam_own": lam_own[b],
            "lam_source": os.path.abspath(lam_from) if lam_from else "own", "P_end": float(P1[b]),
            "parts_end": {k: float(v[b]) for k, v in parts1.items()},
            "photo_last100": float(photo[-100:, b].mean()) if len(photo) else None,
            "psnr_before": {"held": held0[b].tolist(), "anchor": float(anc0[b])},
            "psnr_after": {"held": held1[b].tolist(), "anchor": float(anc1[b])},
            "culled_before": float((gr.rows["gaussian_opacities"] < 1 / 255).mean()),
            "culled_after": float((rows["gaussian_opacities"] < 1 / 255).mean()),
            "sec_loop": t_loop / B, "ms_per_step": 1000 * t_loop / max(1, steps) / B, "sec_total": None,
            "batch": {"B": B, "Nmax": bt.Nmax, "ms_per_batch_step": 1000 * t_loop / max(1, steps)}}
    record = {"steps": steps, "frac": float(cfg.frac), "delta": pc.delta, "weights": pc.weights, "k_surf": float(cfg.k_surf),
              "cull": pc.cull, "lam": lam_l[b], "L0": float(L0c[b]), "P0": float(P0c[b]), "seed": int(cfg.seed),
              "source_grids": g["ref"].path, "code": cfg.code_tag, "driver": "smooth_batched", "batch_size": B, "fast_step": _FAST[0], "render_packed": False,
              "lr_schedule": sf.OmegaConf.to_container(cfg.lr_schedule) if cfg.get("lr_schedule") else None}
    if lam_from:   # (only then: the default run's record stays as it was)
      record.update({"lam_source": os.path.abspath(lam_from), "lam_own": lam_own[b]})
    src = grid_io.packed_file(g["ref"].path)[g["ref"].group]
    writer.submit(lambda src=src, rows=rows, record=record, info=info: _write_one(out, src, rows, record, info, t0))
    infos.append(info)
  return infos, time.perf_counter() - t0, t_loop


def run_finetune(cfg):
  device = torch.device(cfg.device)
  index, _, _ = grid_io.read_packed_index(cfg.grids)
  with h5py.File(cfg.grids, "r") as f:
    names = dict(zip(f["rows"][()].tolist(), f["names"].asstr()[()].tolist()))
  out = os.path.abspath(cfg.out_dir)
  os.makedirs(os.path.join(out, "grids_sparse"), exist_ok=True)
  os.makedirs(os.path.join(out, "_smooth"), exist_ok=True)
  mesh_index = sf.mesh_of_rows(cfg.source_h5)
  meshes = sorted({int(mesh_index[r]) for r in index})
  if cfg.meshes is not None:
    meshes = [m for m in meshes if m in set(int(x) for x in cfg.meshes)]
  mine = meshes[int(cfg.worker)::int(cfg.num_workers)]
  s = {g: torch.tensor(list(cfg.std[g]), device=device, dtype=torch.float32) for g in sf.GROUPS}
  pc = sf.PenCfg(cfg)
  held = [int(x) for x in cfg.held_views]
  deadline = float(cfg.deadline) - float(cfg.margin_s) if cfg.deadline else float("inf")
  log.info("worker %d/%d: %d of %d meshes, %d grids in %s; batch_size %d, max_gaussians %.3g", cfg.worker, cfg.num_workers,
           len(mine), len(meshes), len(index), cfg.grids, int(cfg.batch_size), float(cfg.max_gaussians))
  writer = Writer()
  done_n, t_start, t_batch_sum = 0, time.perf_counter(), 0.0
  t_wait = 0.0
  pre = Prefetcher(lambda m: prepare_mesh(cfg, m, index, names, out, held), mine)
  tw = time.perf_counter()
  for m, D in pre:
    t_wait += time.perf_counter() - tw
    if D is None:
      tw = time.perf_counter()
      continue
    import anchored_3dgs as an
    cams = an.Cameras([D["views"][v] for v in D["train"]], device)
    held_cams = an.Cameras([D["views"][v] for v in held], device)
    bs = batches_of(D["grids"], int(cfg.batch_size), float(cfg.max_gaussians))
    log.info("mesh %d: %d grids in %d batches %s, prepared in %.1f s (waited %.1f s total)", m, len(D["grids"]), len(bs),
             [len(b) for b in bs], D["sec_prep"], t_wait)
    for gs in bs:
      if time.time() > deadline:
        log.info("STOPPED_FOR_TIME in mesh %d", m)
        writer.close()
        return
      infos, sec, t_loop = run_batch(cfg, cfg.shard_id, D, gs, cams, held_cams, s, pc, device, out, writer)
      done_n += len(infos)
      t_batch_sum += sec
      dh = np.array([np.mean(i["psnr_after"]["held"]) - np.mean(i["psnr_before"]["held"]) for i in infos])
      da = np.array([i["psnr_after"]["anchor"] - i["psnr_before"]["anchor"] for i in infos])
      el = time.perf_counter() - t_start
      log.info("mesh %d batch B=%d Nmax=%d: held %+.3f dB anchor %+.3f dB (mean), %.1f ms/batch-step, %.2f s/grid in the batch; "
               "worker %d grids, %.2f s/grid wall, %.0f grids/h", m, len(infos), infos[0]["batch"]["Nmax"], dh.mean(), da.mean(),
               infos[0]["batch"]["ms_per_batch_step"], sec / len(infos), done_n, el / done_n, 3600 * done_n / el)
    del cams, held_cams, D
    tw = time.perf_counter()
  writer.close()
  el = time.perf_counter() - t_start
  log.info("WORKER_DONE %d grids, %.0f s wall (%.0f grids/h), batches %.0f s, waiting for data %.0f s, writer busy %.0f s",
           done_n, el, 3600 * done_n / max(el, 1e-9), t_batch_sum, t_wait, writer.sec)


@hydra.main(version_base=None, config_path="conf", config_name="smooth_batched")
def main(cfg: DictConfig) -> None:
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
  os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
  torch.set_num_threads(int(cfg.threads))
  use_fast(bool(cfg.fast_step))
  {"finetune": run_finetune, "pack": sf.run_pack, "validate": sf.run_validate}[str(cfg.mode)](cfg)


if __name__ == "__main__":
  main()
