"""Render-exact slot sorts of a fitted pixel-aligned grid: a permutation of the Gaussians among nearby hit slots of the SAME layer
(everything travels with the Gaussian; its mean stays where it is, so the offset is re-anchored to the new slot by encode_grid).
The production copy of the slot-reassignment study's GPU engine (bla/slot_reassign/ra_gpu.py + ms/ms_obj.py, Dec 22/23), with
the study's inputs (ra_lib.GridData) built from any (grid, source) pair instead of the study's own loader (view 0 only).

Convention: g (N,) with g[slot i] = the original row (Gaussian) now in slot i; slots = the grid's hit slots in grid.idx order.
The sorted grid = grid_io.Grid(valid, idx, {k: rows[k][g]}).

Move legality (fixed): same layer, hit slots only, Chebyshev |slot - home| <= r, same surface |z(new) - z(home)| <= KZ fp(home)
max(1, cheb) (fp = anchor z / fx: one pixel's footprint; KZ = 2).

Variants (the study's figure-legend names):
  "b_ms r=3"  multi-scale (b) sort: same-surface pairs at distance s in {1, 2, 4} (both axes), (b)'s per-pair energy
              sum_c B_WEIGHT_c huber_1((f_p - f_q) / c_s) on the std-normalised channels (opacity logit x4, log-scale px x1, colour
              x1, offset / fp(slot) x1, each group's weight split over its channels), c_s = 1, 1.30, 1.52 (alpha = 2 neutral), w_s =
              1/3, + lam 0.5 |offset| / fp; pair gate |dz| <= KZ mean fp s. Optimizer: per displacement all swaps at once, Luby
              conflict-free selection, 30 annealing sweeps (0.5 -> 0.01) then greedy to convergence; float32 + torch.compile.
  "(d) min distance"  min sum |mean - anchor(slot)| / fp(slot) over same-layer swaps among each Gaussian's 16 nearest anchors
              (cKDTree), parallel mutual-best matching per pass until no pair gains (deterministic).
"""

import time

import numpy as np
import torch
from scipy.spatial import cKDTree

KZ = 2.0
DEAD = 0.01
ENC = dict(scale_order="sorted", scale_floor_px=0.1, scale_floor_mode="max", rot_form="keep")   # the study's x0 rows (fs.ENC)
ANNEAL_B = tuple(np.geomspace(0.5, 0.01, 30))
B_WEIGHT = [4.0] + [1 / 3] * 6 + [1 / 3] * 3          # opacity 4 | log-scale 1 | colour 1 | offset 1 (split over channels)
AXES = ((1, 0), (0, 1))
VARIANTS = ("b_ms", "d", "stored")


# ------------------------------------------------------------------------------------------------------------------ inputs
class SlotInputs:
  """What the engine reads of one grid (the study's ra_lib.GridData fields): slots li / yi / xi, slot anchors anc (N, 3) float64
  (the source view's camera frame), footprints fp, fx, the x0 rows (N, 14) float64 (encode_grid, ENC), camera-frame means
  mc = offset + anchor (float64), dead (opacity < 0.01)."""

  def __init__(self, grid, source, encode_grid=None):
    if encode_grid is None:
      import gs_diffusion
      encode_grid = gs_diffusion.encode_grid
    li, yi, xi = grid.idx
    self.li, self.yi, self.xi = (np.asarray(a, np.int64) for a in (li, yi, xi))
    self.N = len(self.li)
    self.L = int(grid.valid.shape[0])
    self.fx = float(np.asarray(source["K_depth"])[0, 0])
    xyz = np.asarray(source["xyz_cam"])                                        # (L, H, W, 3)
    self.anc = xyz[self.li, self.yi, self.xi].astype(np.float64)
    self.fp = self.anc[:, 2] / self.fx
    self.rows = np.asarray(encode_grid(grid, source, rows=True, **ENC)).astype(np.float64)
    self.mc = self.rows[:, 11:14] + self.anc
    self.dead = grid.rows["gaussian_opacities"] < DEAD


def permuted_rows(rows, g):
  return {k: np.ascontiguousarray(v[g]) for k, v in rows.items()}


# ------------------------------------------------------------------------------------------------------------ objective API
def huber(x, delta=1.0):
  a = x.abs()
  return torch.where(a <= delta, 0.5 * x * x, delta * (a - 0.5 * delta))


def _medge(fi, fj, w, m, delta):
  """where(m, sum_c w_c loss(fi_c - fj_c), 0) -- one fused kernel when compiled."""
  d = fi - fj
  l = d.abs() if delta is None else huber(d, delta)
  return torch.where(m, (l * w).sum(0), 0.0)


_medge_c = None


def medge_compiled():
  global _medge_c
  if _medge_c is None:
    _medge_c = torch.compile(_medge, dynamic=True)
  return _medge_c


class PairTerm:
  """sum over slot pairs (x, x + shift) of the same layer (each once) of sum_c weight[c] * loss(f_c(x) - f_c(x + shift));
  loss = Huber_delta (None: |.|). Pair mask: both hit and (kz not None) |z(x) - z(x+shift)| <= kz cheb(shift) mean fp."""

  def __init__(self, shift, weight, delta=1.0, kz=KZ):
    self.shift, self.weight, self.delta, self.kz = (int(shift[0]), int(shift[1])), np.asarray(weight, np.float64), delta, kz
    assert self.shift != (0, 0)


class Objective:
  """features (N, nf) travelling, already normalised; offset: + the 3 slot-dependent channels (mean - anchor(slot)) / fp(slot) /
  s_off; terms [PairTerm]; lam: unary lam |mean - anchor(slot)| / fp(slot)."""

  def __init__(self, features, terms, offset=True, s_off=None, lam=0.0, skip_equal=False):
    self.features = np.asarray(features, np.float64)
    self.features = self.features[:, None] if self.features.ndim == 1 else self.features
    self.terms, self.offset, self.lam, self.skip_equal = list(terms), bool(offset), float(lam), bool(skip_equal)
    self.s_off = None if s_off is None else np.asarray(s_off, np.float64)
    nc = self.features.shape[1] + (3 if self.offset else 0)
    for t in self.terms:
      assert len(t.weight) == nc, (len(t.weight), nc)


def b_features(d):
  """(b)'s channels: opacity logit | log-scales in px units (of the Gaussian's own depth) | colour, each / its std over the grid;
  the offset std s_off. -> (features (N, 7), s_off (3,))."""
  rows = d.rows
  fpg = d.mc[:, 2] / d.fx
  feats = np.concatenate([rows[:, :1], rows[:, 1:4] - np.log(fpg)[:, None], rows[:, 8:11]], 1)
  off = rows[:, 11:14] / d.fp[:, None]
  return feats / feats.std(0), off.std(0)


def struct_fn(alpha=2.0, scales=(1, 2, 4), n=504):
  """D(s) / D(1), D(s) = E|x(p + s e_k) - x(p)|^2 of a field with 2-D RAPSD f^-alpha on the periodic n lattice."""
  f = np.fft.fftfreq(n)
  fr = np.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
  fr[0, 0] = 1
  P = fr ** (-alpha)
  P[0, 0] = 0
  D = np.array([(P * (1 - np.cos(2 * np.pi * f[None, :] * s))).sum() for s in scales])
  return D / D[0]


def objective_ms(d, lam=0.5, scales=(1, 2, 4)):
  """b_ms: w_s = 1/len(scales), c_s = sqrt(D(s)/D(1)) at alpha 2; huber_1(x / c) = huber_c(x) / c^2."""
  F, s_off = b_features(d)
  w_s = [1 / len(scales)] * len(scales)
  c_s = [float(v) for v in np.sqrt(struct_fn(2.0, scales))]
  terms = [PairTerm((s * a[0], s * a[1]), np.asarray(B_WEIGHT) * w / c ** 2, c, KZ)
           for s, w, c in zip(scales, w_s, c_s) for a in AXES]
  return Objective(F, terms, offset=True, s_off=s_off, lam=lam)


# ------------------------------------------------------------------------------------------------------------------ engine
class GpuReassigner:
  """objective: an Objective; r: Chebyshev move radius. Dense cropped lattice (layers with hits x bbox of the hits, padded)."""

  def __init__(self, d, objective, r, dev="cuda", seed=0, dtype=torch.float64, n_luby=3, compile=False):
    self.obj = ob = objective
    self.r, self.dev, self.dt, self.n_luby = int(r), torch.device(dev), dtype, n_luby
    self.me = medge_compiled() if compile else _medge
    self.thr = -1e-12
    self.lam = ob.lam
    self.N = N = d.N
    li, yi, xi = d.li, d.yi, d.xi
    layers = np.unique(li)
    lmap = -np.ones(max(int(d.L), int(li.max()) + 1), np.int64); lmap[layers] = np.arange(len(layers))
    smax = max(max(abs(t.shift[0]), abs(t.shift[1])) for t in ob.terms)
    P = self.r + smax + 1
    y0, x0 = int(yi.min()), int(xi.min())
    Hc, Wc = int(yi.max()) - y0 + 1, int(xi.max()) - x0 + 1
    self.P, self.Hc, self.Wc = P, Hc, Wc
    Lc, Hp, Wp = len(layers), Hc + 2 * P, Wc + 2 * P
    self.li_c = torch.as_tensor(lmap[li], device=self.dev)
    self.yi_c = torch.as_tensor(yi - y0 + P, device=self.dev)
    self.xi_c = torch.as_tensor(xi - x0 + P, device=self.dev)
    f64 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64)

    def dense(rows, fill=0.0, dt=None):
      rows = torch.as_tensor(rows)
      sq = rows.dim() == 1
      rows = rows[:, None] if sq else rows
      out = torch.full((rows.shape[1], Lc, Hp, Wp), fill, dtype=dt or self.dt, device=self.dev)
      out[:, self.li_c, self.yi_c, self.xi_c] = rows.T.to(self.dev, out.dtype)
      return out[0] if sq else out

    self.hit = dense(torch.ones(N, dtype=torch.bool), False, torch.bool)
    self.A = dense(f64(d.anc))
    self.sfp = dense(f64(d.fp), 1.0)
    self.sy = dense(f64(yi), -1e9, torch.float64)                   # legality inputs always float64 (exact test)
    self.sx = dense(f64(xi), -1e9, torch.float64)
    self.sz64 = dense(f64(d.anc[:, 2]), 0.0, torch.float64)
    self.tm, self.tw = [], []
    zf = dense(f64(d.anc[:, 2]), 0.0, torch.float64)
    fpf = dense(f64(d.fp), 0.0, torch.float64)
    for t in ob.terms:
      s = t.shift
      m = torch.zeros_like(self.hit)
      ok = self.sh(self.hit) & self.sh(self.hit, s)
      if t.kz is not None:
        ch = max(abs(s[0]), abs(s[1]))
        ok &= (self.sh(zf) - self.sh(zf, s)).abs() <= t.kz * ch * 0.5 * (self.sh(fpf) + self.sh(fpf, s))
      self.sh(m).copy_(ok)
      self.tm.append(m)
      self.tw.append(torch.as_tensor(t.weight, dtype=self.dt, device=self.dev).view(-1, 1, 1, 1))
    if ob.offset:
      self.s_off = torch.as_tensor(ob.s_off, dtype=self.dt, device=self.dev).view(-1, 1, 1, 1)
    self.nf = ob.features.shape[1]
    trav = torch.cat([f64(ob.features), f64(d.mc), f64(np.stack([yi, xi, d.anc[:, 2], d.fp], 1))], 1)
    self.X = dense(trav)
    self.H = dense(f64(np.stack([yi, xi, d.anc[:, 2], d.fp], 1)), 0.0, torch.float64)   # home y, x, z, fp (travels)
    self.G = dense(torch.arange(N), -1, torch.long)
    self.gen = torch.Generator(device=self.dev); self.gen.manual_seed(int(np.random.SeedSequence(seed).generate_state(1)[0]))
    self.rng = np.random.default_rng(seed)
    self.dirs = [(dy, dx) for dy in range(0, self.r + 1) for dx in range(-self.r, self.r + 1) if dy > 0 or dx > 0]
    self.hist = []

  def sh(self, T, s=(0, 0)):
    P = self.P
    return T[..., P + s[0]:P + s[0] + self.Hc, P + s[1]:P + s[1] + self.Wc]

  def feat(self, X, A, fp):
    f = X[:self.nf]
    if not self.obj.offset:
      return f
    o = (X[self.nf:self.nf + 3] - A) / fp / self.s_off
    return torch.cat([f, o], 0)

  def edge(self, k, fi, fj):
    t = self.obj.terms[k]
    d = fi - fj
    l = d.abs() if t.delta is None else huber(d, t.delta)
    return (l * self.tw[k]).sum(0)

  def unary(self, X, A, fp):
    return self.lam * ((X[self.nf:self.nf + 3] - A) / fp).norm(dim=0)

  def legal(self, H, ty, tx, tz):
    hy, hx, hz, hfp = H[0], H[1], H[2], H[3]
    ch = torch.maximum((ty - hy).abs(), (tx - hx).abs())
    return (ch <= self.r) & ((tz - hz).abs() <= KZ * hfp * ch.clamp_min(1))

  def total(self, parts=False):
    f = self.feat(self.X, self.A, self.sfp)
    out = []
    for k, t in enumerate(self.obj.terms):
      out.append(torch.where(self.sh(self.tm[k]), self.edge(k, self.sh(f), self.sh(f, t.shift)), 0.0).double().sum())
    if self.lam:
      out.append(torch.where(self.hit, self.unary(self.X, self.A, self.sfp), 0.0).double().sum())
    E = torch.stack(out).sum()
    return (E, [float(v) for v in out]) if parts else E

  def deltas(self, d):
    """the exact swap delta of every slot p with p + d (fused masked edges), and the swap's legality."""
    X, A, fp, sh = self.X, self.A, self.sfp, self.sh
    fcur = self.feat(X, A, fp)
    Xp, Xq = sh(X), sh(X, d)
    Ap, Aq, fpp, fpq = sh(A), sh(A, d), sh(fp), sh(fp, d)
    fpn = self.feat(Xq, Ap, fpp)
    fqn = self.feat(Xp, Aq, fpq)
    md = (-d[0], -d[1])
    add = lambda a, b: (a[0] + b[0], a[1] + b[1])
    delta = None
    for k, t in enumerate(self.obj.terms):
      s, m, w = t.shift, self.tm[k], self.tw[k]
      ms = (-s[0], -s[1])
      Ek = torch.zeros(m.shape, dtype=self.dt, device=self.dev)       # Ek[x] = energy of the pair (x, x + s) now
      sh(Ek).copy_(self.me(sh(fcur), sh(fcur, s), w, sh(m), t.delta))
      old = sh(Ek) + sh(Ek, ms) + sh(Ek, d) + sh(Ek, add(d, ms))
      if s == d:
        old = old - sh(Ek)
      elif s == md:
        old = old - sh(Ek, d)
      new = None
      for o, mo in ((s, (0, 0)), (ms, ms)):
        if o != d:
          e = self.me(fpn, sh(fcur, o), w, sh(m, mo), t.delta)
          new = e if new is None else new + e
        if o != md:
          e = self.me(fqn, sh(fcur, add(d, o)), w, sh(m, add(d, mo)), t.delta)
          new = e if new is None else new + e
      if s == d:
        new = new + self.me(fpn, fqn, w, sh(m), t.delta)
      elif s == md:
        new = new + self.me(fqn, fpn, w, sh(m, d), t.delta)
      delta = new - old if delta is None else delta + (new - old)
    if self.lam:
      delta += (self.unary(Xq, Ap, fpp) + self.unary(Xp, Aq, fpq) - self.unary(Xp, Ap, fpp) - self.unary(Xq, Aq, fpq))
    ok = sh(self.hit) & sh(self.hit, d)
    ok &= (self.legal(sh(self.H, d), sh(self.sy), sh(self.sx), sh(self.sz64)) &
           self.legal(sh(self.H), sh(self.sy, d), sh(self.sx, d), sh(self.sz64, d)))
    if self.obj.skip_equal:
      ok &= (Xp[:self.nf] != Xq[:self.nf]).any(0)
    return delta, ok

  def conflict_offsets(self, d):
    nb = [(0, 0)] + [t.shift for t in self.obj.terms] + [(-t.shift[0], -t.shift[1]) for t in self.obj.terms]
    O = set()
    for a in ((0, 0), d, (-d[0], -d[1])):
      for n in nb:
        O.add((a[0] + n[0], a[1] + n[1]))
    O.discard((0, 0))
    return sorted(O)

  def round(self, d, T):
    delta, ok = self.deltas(d)
    acc = ok & (delta < self.thr)
    shp = delta.shape
    if T > 0:
      u = torch.rand(shp, generator=self.gen, device=self.dev, dtype=torch.float64)
      acc = ok & (acc | (u < torch.exp(-delta.double().clamp_min(0) / T)))
      key = torch.rand(shp, generator=self.gen, device=self.dev, dtype=torch.float64)
    else:
      key = -delta.double() + 1e-9 * (1 + delta.double().abs()) * torch.rand(shp, generator=self.gen, device=self.dev,
                                                                             dtype=torch.float64)
    O = self.conflict_offsets(d)
    P = self.P
    pad = torch.full((shp[0], shp[1] + 2 * P, shp[2] + 2 * P), -np.inf, dtype=torch.float64, device=self.dev)
    padb = torch.zeros(pad.shape, dtype=torch.bool, device=self.dev)
    active, chosen = acc, torch.zeros_like(acc)
    for _ in range(self.n_luby):
      self.sh(pad).copy_(torch.where(active, key, -np.inf))
      mx = self.sh(pad, O[0])
      for o in O[1:]:
        mx = torch.maximum(mx, self.sh(pad, o))
      sel = active & (key > mx)
      chosen |= sel
      self.sh(padb).copy_(sel)
      blk = self.sh(padb, O[0])
      for o in O[1:]:
        blk = blk | self.sh(padb, o)
      active = active & ~sel & ~blk
    for T_ in (self.X, self.H, self.G):
      cp = chosen if T_.dim() == 3 else chosen[None]
      vp, vq = self.sh(T_).clone(), self.sh(T_, d).clone()
      self.sh(T_).copy_(torch.where(cp, vq, vp))
      self.sh(T_, d).copy_(torch.where(cp, vp, self.sh(T_, d)))
    return chosen.sum(), torch.where(chosen, delta, 0.0).double().sum(), ok.sum()

  def run(self, max_sweeps=300, anneal=()):
    E0 = float(self.total())
    if self.dt != torch.float64:   # float32 rounding of a delta ~ 1e-7 x local energy; accept only clear improvements
      self.thr = -max(1e-6 * abs(E0) / max(self.N, 1), 1e-9)
    self.hist = [(0, E0, 0)]
    temps = list(anneal)
    tol = 1e-6 if self.dt == torch.float64 else 1e-3
    for sw in range(1, max_sweeps + len(temps) + 1):
      T = temps[sw - 1] if sw <= len(temps) else 0.0
      nacc = torch.zeros((), dtype=torch.long, device=self.dev)
      dsum = torch.zeros((), dtype=torch.float64, device=self.dev)
      for j in self.rng.permutation(len(self.dirs)):
        na, ds, _ = self.round(self.dirs[j], T)
        nacc += na; dsum += ds
      E = float(self.total())
      nacc, dsum = int(nacc), float(dsum)
      Eprev = self.hist[-1][1]
      assert abs((E - Eprev) - dsum) <= tol * max(1.0, abs(Eprev)), (E - Eprev, dsum)
      self.hist.append((sw, E, nacc))
      if nacc == 0 and T == 0:
        break
    return self.perm()

  def perm(self):
    g = self.G[self.li_c, self.yi_c, self.xi_c].cpu().numpy()
    assert np.array_equal(np.sort(g), np.arange(self.N)), "not a permutation"
    return g


# --------------------------------------------------------------------------------------------------------------- variant d
def reassign_d(d, k=16, max_passes=500, dev="cuda", inner=8):
  """(d) min distance: cKDTree candidates (16 nearest same-layer anchors of each mean), parallel mutual-best matching."""
  t0 = time.time()
  dev = torch.device(dev)
  N = d.N
  cand = np.zeros((N, k), np.int64)
  for l in np.unique(d.li):
    s = np.flatnonzero(d.li == l)
    kk = min(k, len(s))
    _, idx = cKDTree(d.anc[s]).query(d.mc[s], k=kk, workers=-1)
    idx = np.asarray(idx).reshape(len(s), kk)
    cand[s] = s[np.pad(idx, ((0, 0), (0, k - kk)), mode="edge")]
  T = lambda a, dt=torch.float64: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)
  mc, anc, fp = T(d.mc), T(d.anc), T(d.fp)
  z, yy, xx = anc[:, 2], T(d.yi, torch.long), T(d.xi, torch.long)
  assign = torch.arange(N, device=dev)
  owner = torch.arange(N, device=dev)
  ci = torch.arange(N, device=dev).repeat_interleave(k)
  cs = T(cand.ravel(), torch.long)
  pidx = torch.arange(len(ci), device=dev)

  def ok(G, t):
    ch = torch.maximum((yy[t] - yy[G]).abs(), (xx[t] - xx[G]).abs())
    return (z[t] - z[G]).abs() <= KZ * fp[G] * ch.clamp_min(1)

  cost = lambda G, t: (mc[G] - anc[t]).norm(dim=1) / fp[t]
  hist = [float(cost(owner, torch.arange(N, device=dev)).sum())]
  passes = 0
  while passes < max_passes:
    passes += 1
    cj = owner[cs]
    ai, aj = assign[ci], assign[cj]
    gain = cost(ci, ai) + cost(cj, aj) - cost(ci, cs) - cost(cj, ai)
    good = (gain > 1e-9) & (ci != cj) & ok(ci, cs) & ok(cj, ai)
    if not bool(good.any()):
      break
    used = torch.zeros(N, dtype=torch.bool, device=dev)
    take = torch.zeros_like(good)
    for _ in range(inner):
      act = good & ~used[ci] & ~used[cj]
      key = torch.where(act, gain, -np.inf)
      best = torch.full((N,), -np.inf, dtype=torch.float64, device=dev)
      best.scatter_reduce_(0, ci, key, "amax"); best.scatter_reduce_(0, cj, key, "amax")
      top = act & (key == best[ci]) & (key == best[cj])
      big = torch.full((N,), len(ci), dtype=torch.long, device=dev)
      pi = torch.where(top, pidx, len(ci))
      big.scatter_reduce_(0, ci, pi, "amin"); big.scatter_reduce_(0, cj, pi, "amin")
      sel = top & (big[ci] == pidx) & (big[cj] == pidx)
      take |= sel
      used[ci[sel]] = True; used[cj[sel]] = True
    i, j = ci[take], cj[take]
    si, sj = assign[i], assign[j]
    assign[i], assign[j] = sj, si
    owner[sj], owner[si] = i, j
    hist.append(float(cost(owner, torch.arange(N, device=dev)).sum()))
  g = owner.cpu().numpy()
  assert np.array_equal(np.sort(g), np.arange(N))
  return g, {"E0": hist[0], "E": hist[-1], "passes": passes, "sec": time.time() - t0}


# ------------------------------------------------------------------------------------------------------------------- API
def sort_grid(d, variant, r=3, lam=0.5, scales=(1, 2, 4), seed=0, dev="cuda", dtype=torch.float32, compile=True):
  """-> (g, info). variant b_ms (r, lam, scales) | d | stored (identity)."""
  sync = torch.cuda.synchronize if torch.device(dev).type == "cuda" else (lambda: None)
  sync(); t0 = time.time()
  if variant == "stored":
    g, info = np.arange(d.N), {"E0": None, "E": None}
  elif variant == "d":
    g, info = reassign_d(d, dev=dev)
  elif variant == "b_ms":
    R = GpuReassigner(d, objective_ms(d, lam, tuple(scales)), r, dev=dev, seed=seed, dtype=dtype, compile=compile)
    g = R.run(anneal=ANNEAL_B)
    info = {"E0": R.hist[0][1], "E": R.hist[-1][1], "sweeps": len(R.hist) - 1, "E_parts": R.total(parts=True)[1]}
  else:
    raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
  sync()
  info["sec"] = time.time() - t0
  bad = check_legal(d, g, r if variant == "b_ms" else None)
  if bad:
    raise RuntimeError(f"{variant}: {bad} illegal moves")
  info["moved"] = float((g != np.arange(d.N)).mean())
  return np.asarray(g, np.int64), info


def check_legal(d, g, r):
  """number of slots whose new Gaussian breaks a constraint: same layer, Chebyshev to home <= r (None: unlimited), same surface."""
  li, yi, xi, z, fp = d.li, d.yi, d.xi, d.anc[:, 2], d.fp
  ch = np.maximum(np.abs(yi - yi[g]), np.abs(xi - xi[g]))
  ok = (li == li[g]) & (np.abs(z - z[g]) <= KZ * fp[g] * np.maximum(ch, 1))
  if r is not None:
    ok &= ch <= r
  return int((~ok).sum())
