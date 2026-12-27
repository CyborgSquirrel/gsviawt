"""Fast per-step kernels of smooth_finetune.py's fine-tune (bla/smooth_speed/step/README.md). Same math as the reference
(smooth_finetune.penalty / anchored_3dgs.step_target + photometric / make_adam), restructured for speed; equal to float rounding
(tests/test_smooth_finetune.py; 1000-step runs on 3 grids differ from the reference by no more than the reference from itself):
  - penalty: one fused, sync-free function (no boolean-mask indexing / len() host syncs: the opacity pair mask is a 0/1 weight and
    its count a device tensor), the three groups from one (B, N, 10) feature tensor and ONE pair gather, torch.compile'd with
    dynamic shapes (one compile per process, not per grid). Batched over B grids (padded pairs) or single (B = 1).
  - photometric: colour-background compositing + L1 + D-SSIM per image in one compiled function; D-SSIM's five 11x11 grouped
    convs as one separable (11x1, 1x11) grouped conv over the 15 stacked channels (gaussian_window is an outer product, so the
    same window)
  - optimizer: one fused AdamW over the five params (param groups; weight decay only on the offsets; AdamW with wd 0 == Adam)
  - nothing reads back to the host inside the loop except gsplat's own packed-mode allocation sizes
API: finetune(...) = smooth_finetune.finetune's loop (same arguments + packed); FastPenalty(geo, s, delta, weights, cull)(flat) ->
(total, parts (3,)); penalty_b(bt, s, delta, weights, cull) (smooth_batched's Batch) -> (tot (B,), {g: (B,)}); photometric_b /
photometric_color; make_fused_adamw. set_compile(False): eager (CPU tests)."""

import math

import torch
import torch.nn.functional as F

GROUPS = ("opacity", "shape_a", "offset")
SQRT2 = math.sqrt(2.0)
LOG_FLOOR = math.log(0.1)
_COMPILE = {"on": True}


def set_compile(on):
  _COMPILE["on"] = bool(on)


def _maybe_compile(fn, **kw):
  cache = {}

  def wrapped(*a, **k):
    if not _COMPILE["on"]:
      return fn(*a, **k)
    if "c" not in cache:
      cache["c"] = torch.compile(fn, **kw)
    return cache["c"](*a, **k)
  wrapped.eager = fn
  return wrapped


# ------------------------------------------------------------------------------------------------------------------ penalty

def _features(opac, quats, scales, offset, R, logfoot, foot, inv_s):
  """(B, N, 10) = [clamped opacity logit, 6 log-cov comps, 3 camera-frame offset / foot] * inv_s (1/s_g per column).
  opac (B,N), quats (B,N,4), scales / offset (B,N,3), R (B,3,3) per-grid world -> camera, logfoot / foot (B,N)."""
  q = F.normalize(quats, dim=-1)
  w, x, y, z = q.unbind(-1)
  q00, q01, q02 = 1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)
  q10, q11, q12 = 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)
  q20, q21, q22 = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
  Rb = R[:, None]                                            # (B,1,3,3): Rb[..., i, j] broadcasts over N
  # Rc = R Rq, Rc[i][j] = sum_k R[i,k] Rq[k,j]
  r = [[Rb[..., i, 0] * c0 + Rb[..., i, 1] * c1 + Rb[..., i, 2] * c2
        for (c0, c1, c2) in ((q00, q10, q20), (q01, q11, q21), (q02, q12, q22))] for i in range(3)]
  d = 2 * torch.clamp(scales - logfoot[..., None], min=LOG_FLOOR)
  d0, d1, d2 = d[..., 0], d[..., 1], d[..., 2]

  def L(i, j):
    return r[i][0] * d0 * r[j][0] + r[i][1] * d1 * r[j][1] + r[i][2] * d2 * r[j][2]
  o0, o1, o2 = offset[..., 0], offset[..., 1], offset[..., 2]
  oc = [(Rb[..., i, 0] * o0 + Rb[..., i, 1] * o1 + Rb[..., i, 2] * o2) / foot for i in range(3)]   # (offset @ R^T) / foot
  feat = torch.stack([opac.clamp(-7, 7), L(0, 0), L(1, 1), L(2, 2), SQRT2 * L(0, 1), SQRT2 * L(0, 2), SQRT2 * L(1, 2),
                      oc[0], oc[1], oc[2]], -1)
  return feat * inv_s


def _pair_penalty(opac, quats, scales, offset, R, logfoot, foot, inv_s, I, J, pw, inv_np, w3, delta: float, cull: float):
  """-> (total (B,), parts (B, 3)): parts = per-grid, per-group mean Huber over its pairs x channels (opacity over its pairs with
  no culled end), total = parts @ w3. I, J (B, Pmax) indices into the flattened (B*N) rows, pw (B, Pmax) 1 = a real pair /
  0 = padding, inv_np (B,) 1 / max(n_pairs, 1)."""
  B, N = opac.shape
  v = _features(opac, quats, scales, offset, R, logfoot, foot, inv_s).reshape(B * N, 10)
  dv = v[I] - v[J]                                           # (B, Pmax, 10)
  a = dv.abs()
  h = torch.where(a < delta, 0.5 * a * a, delta * (a - 0.5 * delta))
  with torch.no_grad():
    of = opac.reshape(B * N)
    ok = ((of[I] >= cull) & (of[J] >= cull)).to(h.dtype) * pw
    cnt = ok.sum(1)
  ho = (h[..., 0] * ok).sum(1) / cnt.clamp(min=1.0)          # no un-culled pair -> 0 (the sum is 0 then)
  hp = h * pw[..., None]
  hs = hp[..., 1:7].sum((1, 2)) * (inv_np / 6)
  hf = hp[..., 7:10].sum((1, 2)) * (inv_np / 3)
  parts = torch.stack([ho, hs, hf], 1)
  return (parts * w3).sum(1), parts


_pair_penalty_c = _maybe_compile(_pair_penalty, dynamic=True)


def _inv_s(s, dev):
  return torch.cat([1.0 / s["opacity"].float().reshape(1), 1.0 / s["shape_a"].float().reshape(6),
                    1.0 / s["offset"].float().reshape(3)]).to(dev)


def _w3(weights, dev):
  unknown = set(k for k, w in weights.items() if w) - set(GROUPS)
  if unknown:
    raise ValueError(f"unknown groups {sorted(unknown)} (known {GROUPS})")
  return torch.tensor([float(weights.get(g, 0.0)) for g in GROUPS], device=dev)


class FastPenalty:
  """smooth_finetune.penalty for a fixed grid (geo) and config, sync-free. __call__(flat) -> (total, parts (3,) detached: the
  unweighted per-group values in GROUPS order, computed also for a weight-0 group). == smooth_finetune.penalty to float rounding."""

  def __init__(self, geo, s, delta, weights, cull):
    if getattr(geo, "gate", "peel") == "dist3d":
      raise ValueError("FastPenalty: the dist3d pair gate is dynamic -- only smooth_finetune.penalty has it")
    dev = geo.foot.device
    self.n_pairs = int(geo.I.numel())
    self.I = geo.I.reshape(1, -1).contiguous()
    self.J = geo.J.reshape(1, -1).contiguous()
    self.pw = torch.ones(1, self.n_pairs, device=dev)
    self.inv_np = torch.tensor([1.0 / max(self.n_pairs, 1)], device=dev)
    self.R = geo.R.float().reshape(1, 3, 3).contiguous()
    self.foot = geo.foot.float().reshape(1, -1).contiguous()
    self.logfoot = torch.log(self.foot)
    self.inv_s, self.w3 = _inv_s(s, dev), _w3(weights, dev)
    self.delta, self.cull = float(delta), float(cull)

  def __call__(self, flat):
    if self.n_pairs == 0:
      z = flat["opacities"].sum() * 0
      return z, torch.zeros(3, device=z.device)
    tot, parts = _pair_penalty_c(flat["opacities"][None], flat["quats"][None], flat["scales"][None], flat["offset"][None], self.R,
                                 self.logfoot, self.foot, self.inv_s, self.I, self.J, self.pw, self.inv_np, self.w3, self.delta,
                                 self.cull)
    return tot[0], parts[0].detach()


class _BatchPairs:
  """A Batch's flattened pairs (I, J into B*Nmax, pg grid id) -> padded (B, Pmax) I, J, pw; built once per Batch."""

  def __init__(self, bt):
    dev = bt.I.device
    B = bt.B
    pg = bt.pg
    counts = torch.bincount(pg, minlength=B)
    cnt = counts.tolist()
    Pmax = max(max(cnt), 1)
    start = torch.cumsum(counts, 0) - counts
    col = torch.arange(len(pg), device=dev) - start[pg]
    self.I = torch.zeros(B, Pmax, dtype=torch.int64, device=dev)
    self.J = torch.zeros(B, Pmax, dtype=torch.int64, device=dev)
    self.pw = torch.zeros(B, Pmax, device=dev)
    self.I[pg, col] = bt.I
    self.J[pg, col] = bt.J
    self.pw[pg, col] = 1.0
    self.inv_np = 1.0 / counts.clamp(min=1).float()
    self.key = (bt.I.data_ptr(), len(pg), B)
    self.consts = {}


def penalty_b(bt, s, delta, weights, cull, log_floor=LOG_FLOOR):
  """Batched penalty, same arguments / returns as throughput's sfb.penalty_b: per grid sum_g w_g mean_{its pairs, channels}
  Huber_delta(Delta_g / s_g), opacity pairs with a culled end dropped. -> (tot (B,), {g: (B,) detached}). Reads bt.p, bt.I, bt.J,
  bt.pg, bt.R, bt.foot, bt.logfoot, bt.B. The padded pair layout is cached on bt (bt._fast_pairs)."""
  assert log_floor == LOG_FLOOR
  bp = getattr(bt, "_fast_pairs", None)
  if bp is None or bp.key != (bt.I.data_ptr(), len(bt.pg), bt.B):
    bp = bt._fast_pairs = _BatchPairs(bt)
  ck = (id(s), tuple(sorted((g, float(w)) for g, w in weights.items())))
  if ck not in bp.consts:     # (built once: a fresh small host->device tensor every step would be a copy + sync)
    bp.consts[ck] = (_inv_s(s, bt.I.device), _w3(weights, bt.I.device))
  inv_s, w3 = bp.consts[ck]
  p = bt.p
  tot, parts = _pair_penalty_c(p["opacities"], p["quats"], p["scales"], p["offset"], bt.R, bt.logfoot, bt.foot, inv_s,
                               bp.I, bp.J, bp.pw, bp.inv_np, w3, float(delta), float(cull))
  parts = parts.detach()
  return tot, {g: parts[:, i] for i, g in enumerate(GROUPS) if weights.get(g)}


# ------------------------------------------------------- anchored fit: batched pair tables (fit_batched batch.fast_penalty)
# anchored_3dgs.SmoothPenalty's per-view geometry (smooth_finetune.Geo: R, foot, depth-peel anchor, kept pairs I, J) as device
# tables, so the penalty of B meshes / grids per step is ONE compiled call with no host sync (the reference: one
# smooth_finetune.penalty per mesh / view, ~370 kernels and 2 syncs each). The pair topology is fixed (no densification), so the
# tables are built once: per group of meshes (combined fit, every view of every mesh; the step's views gathered on the device by
# the drawn subset-view index) or per fine-tune batch. Padding rows: foot 1, anchor 0 (finite features); padding pairs weight 0;
# a padding row is never in a pair, so its penalty gradient is exactly 0.

def fast_capable(sp):
  """an anchored_3dgs.SmoothPenalty whose geos have fixed pairs (gate peel / none), i.e. the tables apply"""
  return all(getattr(g, "gate", "peel") != "dist3d" for g in sp.geos)


def _consts(sp, dev):
  return _inv_s(sp.s, dev), _w3(sp.weights, dev), float(sp.delta), float(sp.cull)


def _same_cfg(sps):
  c0 = sps[0]
  for sp in sps[1:]:
    if (sp.delta, sp.cull, sp.weights) != (c0.delta, c0.cull, c0.weights) or any(
        not torch.equal(sp.s[g], c0.s[g]) for g in GROUPS):
      raise ValueError("fast penalty tables: every batched SmoothPenalty must have the same delta / cull / weights / std")


class CombinedTables:
  """The combined fit's tables of B meshes: sps[b] = mesh b's SmoothPenalty (None: no penalty on that mesh), Smax = the padded
  subset size of the group (rows of mesh b's subset = b*Smax + slot). Re-points the SmoothPenalties' geos into the tables. __call__(opac, quats, scales, means, sv) with the step's
  padded RAW subset (B, Smax, ...) (means = anchor pos + offset) and sv (B,) the drawn subset views (device) -> (lam_sv x
  penalty (B,), parts (B, 3) detached, unweighted), == per mesh SmoothPenalty.term(..., factor 1) on its unpadded rows."""

  def __init__(self, sps, Smax, dev):
    live = [sp for sp in sps if sp is not None]
    if not live:
      raise ValueError("CombinedTables: no SmoothPenalty")
    _same_cfg(live)
    self.B, self.Smax = len(sps), int(Smax)
    Vmax = max(len(sp.geos) for sp in live)
    foot, anch, pI, pJ = [], [], [], []
    rbase = torch.zeros(self.B, Vmax, dtype=torch.int64)
    rcnt = torch.zeros(self.B, Vmax, dtype=torch.int64)
    pbase = torch.zeros(self.B, Vmax, dtype=torch.int64)
    pcnt = torch.zeros(self.B, Vmax, dtype=torch.int64)
    R = torch.eye(3).repeat(self.B, Vmax, 1, 1)
    lam = torch.zeros(self.B, Vmax)
    r0 = p0 = 0
    for b, sp in enumerate(sps):
      if sp is None:
        continue
      for v, g in enumerate(sp.geos):
        n, P = int(g.foot.numel()), int(g.I.numel())
        if n > self.Smax:
          raise ValueError(f"CombinedTables: mesh {b} view {v} has {n} slots > Smax {self.Smax}")
        foot.append(g.foot.float()); anch.append(g.anchor.float())
        pI.append(g.I.to(torch.int32)); pJ.append(g.J.to(torch.int32))
        rbase[b, v], rcnt[b, v], pbase[b, v], pcnt[b, v] = r0, n, p0, P
        R[b, v] = g.R.float().cpu()
        lam[b, v] = float(sp.lams[v])
        r0 += n; p0 += P
    self.dummy = r0                                              # the padding row (foot 1, anchor 0)
    self.foot = torch.cat(foot + [torch.ones(1, device=dev)]).contiguous()
    self.logfoot = torch.log(self.foot)
    self.anchor = torch.cat(anch + [torch.zeros(1, 3, device=dev)]).contiguous()
    self.pI = torch.cat(pI + [torch.zeros(1, dtype=torch.int32, device=dev)]).contiguous()   # (+1: never empty)
    self.pJ = torch.cat(pJ + [torch.zeros(1, dtype=torch.int32, device=dev)]).contiguous()
    self.Pmax = max(int(pcnt.max()), 1)
    self.rbase, self.rcnt, self.pbase, self.pcnt = (t.to(dev) for t in (rbase, rcnt, pbase, pcnt))
    self.R, self.lam = R.to(dev).contiguous(), lam.to(dev)
    self.inv_np = 1.0 / pcnt.clamp(min=1).to(dev, torch.float32)
    self.ar_S = torch.arange(self.Smax, device=dev)
    self.ar_P = torch.arange(self.Pmax, device=dev)
    self.ar_B = torch.arange(self.B, device=dev)
    self.inv_s, self.w3, self.delta, self.cull = _consts(live[0], dev)
    # the geos now point INTO the tables (views; pairs int32), so the per-view copies are freed: the batched path holds each
    # view's rows / pairs once (pairs at half the reference's int64 bytes). Their values are unchanged (smooth_finetune.penalty
    # and FinetuneTables read them as before).
    for b, sp in enumerate(sps):
      if sp is None:
        continue
      for v, g in enumerate(sp.geos):
        r, n, p, P = (int(x) for x in (rbase[b, v], rcnt[b, v], pbase[b, v], pcnt[b, v]))
        g.foot, g.anchor = self.foot[r:r + n], self.anchor[r:r + n]
        g.I, g.J = self.pI[p:p + P], self.pJ[p:p + P]

  def __call__(self, opac, quats, scales, means, sv):
    return _combined_penalty_c(opac, quats, scales, means, sv, self.ar_B, self.ar_S, self.ar_P, self.rbase, self.rcnt,
                               self.pbase, self.pcnt, self.foot, self.logfoot, self.anchor, self.pI, self.pJ, self.R, self.lam,
                               self.inv_np, self.inv_s, self.w3, self.dummy, self.delta, self.cull)


def _combined_penalty(opac, quats, scales, means, sv, ar_B, ar_S, ar_P, rbase, rcnt, pbase, pcnt, foot_all, logfoot_all,
                      anchor_all, pI_all, pJ_all, R_all, lam_all, inv_np_all, inv_s, w3, dummy: int, delta: float, cull: float):
  B, S = opac.shape
  rb, rc = rbase[ar_B, sv], rcnt[ar_B, sv]
  gi = torch.where(ar_S[None] < rc[:, None], rb[:, None] + ar_S[None], dummy)       # (B, Smax) rows of the tables
  foot, logfoot, anchor = foot_all[gi], logfoot_all[gi], anchor_all[gi]
  pb, pc = pbase[ar_B, sv], pcnt[ar_B, sv]
  pm = ar_P[None] < pc[:, None]
  pidx = torch.where(pm, pb[:, None] + ar_P[None], 0)
  off = (ar_B * S)[:, None]                                  # local slot -> row of the flattened (B * Smax) batch
  I, J = pI_all[pidx].long() + off, pJ_all[pidx].long() + off
  tot, parts = _pair_penalty(opac, quats, scales, means - anchor, R_all[ar_B, sv], logfoot, foot, inv_s, I, J,
                             pm.to(opac.dtype), inv_np_all[ar_B, sv], w3, delta, cull)
  return tot * lam_all[ar_B, sv], parts.detach()


_combined_penalty_c = _maybe_compile(_combined_penalty, dynamic=True)


class FinetuneTables:
  """A fine-tune batch's tables: sp = the mesh's SmoothPenalty, views_j[b] = grid b's training-view index, Nmax = the padded
  grid size (rows of grid b = b*Nmax + slot). __call__(opac, quats, scales, means) with the batch's RAW (B, Nmax, ...) params
  (means = means_original + offset) -> (lam_j x penalty (B,), parts (B, 3) detached), == SmoothPenalty.term per grid."""

  def __init__(self, sp, views_j, Nmax, dev):
    self.B, self.Nmax = len(views_j), int(Nmax)
    geos = [sp.geos[j] for j in views_j]
    self.foot = torch.ones(self.B, self.Nmax, device=dev)
    self.anchor = torch.zeros(self.B, self.Nmax, 3, device=dev)
    Pmax = max(max(int(g.I.numel()) for g in geos), 1)
    self.I = torch.zeros(self.B, Pmax, dtype=torch.int64, device=dev)
    self.J = torch.zeros(self.B, Pmax, dtype=torch.int64, device=dev)
    self.pw = torch.zeros(self.B, Pmax, device=dev)
    for b, g in enumerate(geos):
      n, P = int(g.foot.numel()), int(g.I.numel())
      self.foot[b, :n] = g.foot.float()
      self.anchor[b, :n] = g.anchor.float()
      self.I[b, :P] = g.I.long() + b * self.Nmax
      self.J[b, :P] = g.J.long() + b * self.Nmax
      self.pw[b, :P] = 1.0
    self.logfoot = torch.log(self.foot)
    self.R = torch.stack([g.R.float() for g in geos]).contiguous()
    self.inv_np = torch.tensor([1.0 / max(int(g.I.numel()), 1) for g in geos], device=dev)
    self.lam = torch.tensor([float(sp.lams[j]) for j in views_j], device=dev)
    self.inv_s, self.w3, self.delta, self.cull = _consts(sp, dev)

  def __call__(self, opac, quats, scales, means):
    return _finetune_penalty_c(opac, quats, scales, means, self.anchor, self.R, self.logfoot, self.foot, self.inv_s, self.I,
                               self.J, self.pw, self.inv_np, self.w3, self.lam, self.delta, self.cull)


def _finetune_penalty(opac, quats, scales, means, anchor, R, logfoot, foot, inv_s, I, J, pw, inv_np, w3, lam, delta: float,
                      cull: float):
  tot, parts = _pair_penalty(opac, quats, scales, means - anchor, R, logfoot, foot, inv_s, I, J, pw, inv_np, w3, delta, cull)
  return tot * lam, parts.detach()


_finetune_penalty_c = _maybe_compile(_finetune_penalty, dynamic=True)


# ------------------------------------------------------------------------------------------------------------- photometric

def gaussian_1d(size=11, sigma=1.5, device="cpu"):
  c = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
  g = torch.exp(-(c ** 2) / (2 * sigma ** 2))
  return g / g.sum()


def _photometric(rgb, alpha, gt, gt_alpha, bg, g1, lambda_dssim: float):
  """step_target(color) + anchored_3dgs.photometric per image: rgb (B,H,W,3) and alpha (B,H,W,1) RAW gsplat outputs (clamped
  here, as fit_3dgs.render does), gt (B,H,W,3) premultiplied, gt_alpha (B,H,W,1), bg (B,3) -> (B,)."""
  B = rgb.shape[0]
  bgv = bg[:, None, None, :]
  x = rgb.clamp(0, 1) + (1 - alpha.clamp(0, 1)) * bgv
  y = gt + (1 - gt_alpha) * bgv
  l1 = (x - y).abs().mean((1, 2, 3))
  x = x.permute(0, 3, 1, 2)
  y = y.permute(0, 3, 1, 2)
  st = torch.cat([x, y, x * x, y * y, x * y], 1).contiguous()      # (B, 15, H, W)
  k = g1.numel()
  pad = k // 2
  wv = g1.view(1, 1, k, 1).expand(15, 1, k, 1)
  wh = g1.view(1, 1, 1, k).expand(15, 1, 1, k)
  m = F.conv2d(F.conv2d(st, wv, padding=(pad, 0), groups=15), wh, padding=(0, pad), groups=15)   # separable 11x11 window
  mu_x, mu_y, exx, eyy, exy = m[:, 0:3], m[:, 3:6], m[:, 6:9], m[:, 9:12], m[:, 12:15]
  mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
  sig_x, sig_y, sig_xy = exx - mu_x2, eyy - mu_y2, exy - mu_xy
  c1, c2 = 0.01 ** 2, 0.03 ** 2
  ssim = ((2 * mu_xy + c1) * (2 * sig_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sig_x + sig_y + c2))
  ds = (1.0 - ssim).reshape(B, -1).mean(1)
  return (1 - lambda_dssim) * l1 + lambda_dssim * ds


_photometric_c = _maybe_compile(_photometric, dynamic=False)
_G1 = {}


def _g1(dev):
  if dev not in _G1:
    _G1[dev] = gaussian_1d(device=dev)
  return _G1[dev]


def photometric_b(rgb, alpha, gt, gt_alpha, bg, lambda_dssim):
  """Batched: rgb (B,H,W,3), alpha (B,H,W,1) raw gsplat outputs, gt (B,H,W,3), gt_alpha (B,H,W,1), bg (B,3) -> (B,) per-image
  (1 - l) L1 + l D-SSIM of the render and GT composited over bg (the reference's step_target colour + photometric)."""
  if rgb.shape[0] > 1 and _COMPILE["on"]:
    # one graph for every B > 1 (dynamo would otherwise specialize each new batch size and fall back to eager after 8);
    # B == 1 stays its own specialized graph
    for t in (rgb, alpha, gt, gt_alpha, bg):
      torch._dynamo.mark_dynamic(t, 0)
  return _photometric_c(rgb, alpha, gt, gt_alpha, bg, _g1(rgb.device), float(lambda_dssim))


def photometric_color(rgb, alpha, gt, gt_alpha, bg, lambda_dssim):
  """Single image: rgb (1,H,W,3), alpha (1,H,W,1) raw, gt (H,W,3), gt_alpha (H,W,1), bg (3,) -> scalar."""
  return photometric_b(rgb, alpha, gt[None], gt_alpha[None], bg[None], lambda_dssim)[0]


# ----------------------------------------------------------------------------------------------------------------- render

def render_raw(p_offset, means_original, quats, scales, opacities, sh0, viewmat, K, W, H, packed=True):
  """fit_3dgs.render without the output clamps (they move into the compiled loss): (rgb, alpha) (1,H,W,3), (1,H,W,1)."""
  import gsplat
  rgb, alpha, _ = gsplat.rasterization(
    means=means_original + p_offset, quats=F.normalize(quats, dim=-1), scales=torch.exp(scales),
    opacities=torch.sigmoid(opacities), colors=sh0, sh_degree=0, viewmats=viewmat, Ks=K, width=W, height=H,
    render_mode="RGB", packed=packed)
  return rgb, alpha


# --------------------------------------------------------------------------------------------------------------- optimizer

def make_fused_adamw(params, lrs, offset_wd, fused=True):
  """anchored_3dgs.make_adam's five optimizers as ONE AdamW with five param groups (AdamW with weight_decay 0 == Adam; the
  offsets keep their decoupled decay). Group order = params' order; returns (opt, {key: group index})."""
  keys = list(params)
  groups = [{"params": [params[k]], "lr": float(lrs[k]), "weight_decay": float(offset_wd) if k == "offset" else 0.0}
            for k in keys]
  kw = {"fused": True} if fused else {"foreach": True}
  return torch.optim.AdamW(groups, eps=1e-15, **kw), {k: i for i, k in enumerate(keys)}


# -------------------------------------------------------------------------------------------------------------- fine-tune

def finetune(flat, cams, fit, scene_extent, steps, lam, geo, s, pc, rng, gen, packed=True, fused=True, penalty_fn=None):
  """Drop-in for smooth_finetune.finetune (same arguments, same in-place result, same returns: photometric (steps,) and penalty
  (steps,) numpy). background must be color (the production setting). pc: smooth_finetune.PenCfg (delta, cull, weights)."""
  import anchored_3dgs as an
  import numpy as np
  background = an.check_background(fit)
  if background != "color":
    raise ValueError(f"smooth_fast.finetune supports loss.background=color only, got {background}")
  dev = cams.gt.device
  params = {k: flat[k].requires_grad_(True) for k in an.PARAM_KEYS}
  lrs = {k: float(fit.lr[k]) for k in an.PARAM_KEYS}
  lrs["offset"] *= scene_extent
  opt, gi = make_fused_adamw(params, lrs, fit.lr.offset_weight_decay, fused=fused)
  og = opt.param_groups[gi["offset"]]
  pen_fn = penalty_fn if penalty_fn is not None else (FastPenalty(geo, s, pc.delta, pc.weights, pc.cull) if lam > 0 else None)
  lam_d = float(fit.loss.lambda_dssim)
  ps, pe = float(fit.finetune.pos_lr_start), float(fit.finetune.pos_lr_end)
  views = list(range(len(cams)))
  cam_seq = [int(rng.choice(views)) for _ in range(steps)]      # (the same draws, in the same order, as the reference loop)
  photo_log = torch.empty(steps, device=dev)
  pen_log = torch.empty(steps, device=dev) if pen_fn is not None else None
  mo = flat["means_original"]
  for it in range(1, steps + 1):
    cam = cam_seq[it - 1]
    rgb, alpha = render_raw(flat["offset"], mo, flat["quats"], flat["scales"], flat["opacities"], flat["sh0"],
                            cams.viewmat[cam:cam + 1], cams.K[cam:cam + 1], cams.W, cams.H, packed=packed)
    bg = torch.rand(3, device=dev, generator=gen)
    photo = photometric_color(rgb, alpha, cams.gt[cam], cams.alpha[cam], bg, lam_d)
    og["lr"] = lrs["offset"] * an.exp_factor(it, steps, ps, pe)
    loss = photo
    if pen_fn is not None:
      pen, _ = pen_fn(flat)
      loss = photo + lam * pen
      pen_log[it - 1] = pen.detach()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    photo_log[it - 1] = photo.detach()
  for k in an.PARAM_KEYS:
    flat[k] = flat[k].detach()
  return (photo_log.cpu().numpy() if steps else np.zeros(0),
          pen_log.cpu().numpy() if pen_log is not None and steps else np.zeros(0))
