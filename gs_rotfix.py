"""diffusion.scale_encoding.rot_form=bk: neighbour-consistent quaternion versions ("Bk", bla/encoding_test/README.md).

Every Gaussian has 8 quaternions that render identically: its 4 forms (q times 1, i, j, k = R D, D in {I, diag(1,-1,-1),
diag(-1,1,-1), diag(-1,-1,1)}; gaussians.quat_forms) and their negatives. rot_form canonical stores the form with the largest |w|
(w >= 0) -- a per-Gaussian rule. bk starts there (K) and then picks, per Gaussian, the one of its 8 that agrees best with its hit
neighbours in the same layer (gauge_fix):
  1. coarse to fine (PRAS-like): the target of every Gaussian is the masked Gaussian blur of the current field,
     blur(Q M) / blur(M), at sigma = 8, 4, 2, 1 slots; each takes the candidate with the largest dot with its target, 3 times per
     sigma;
  2. checkerboard ICM: red and black slots in turn take the best of their 8 against the sum of their 4 hit neighbours, until no
     slot changes (monotone in sum q_i . q_j over 4-neighbour hit pairs).
Ties go to candidate 0 (K itself). The picks are a deterministic function of the grid (and the encoding's sort / floor), computed
ONCE per grid by compute_rot_bk.py (float64, on any device: the same picks on the CPU and the GPU, tests/test_nn_bk_fill.py) into a
picks file next to the packed grids file (picks_path), which encode_grid applies (apply_picks: exact, a signed permutation of the
4 components). The render is unchanged (every candidate is the same Gaussian).
The training then must not undo it: encode_grid keeps the picked sign (no w >= 0), gs_fill's push-pull averages the quaternions
as stored (quat_align), the moments have their own cache (encoding_tag "rotbk"). Not with scale_order random, rot_form random,
augment.slot_shuffle, empty_opacity (normalize_encoding / GridTargetDataset refuse them)."""

import functools
import json
import os

import h5py
import numpy as np
import torch
import torch.nn.functional as F

import grid_io
from gaussians import quat_forms

SIGMAS = (8.0, 4.0, 2.0, 1.0)      # coarse-to-fine target blurs (slots)
ITERS_PER_SIGMA = 3
ICM_MAX = 60                       # (never reached on real grids: <= 7 sweeps, bla/encoding_test)
TIE = 1e-9                         # ties -> candidate 0 (K)
LAYOUT = "rot_bk"
SUFFIX = ".rotbk.h5"
ENC_KEYS = ("scale_order", "scale_floor_px", "scale_floor_mode")   # what the canonical quaternions depend on


def candidates(q):
  """(N, 4) -> (N, 8, 4): the 4 forms (q * 1, i, j, k) and their negatives; 0 = q itself, 4 = -q. numpy or torch."""
  f = quat_forms(q)
  return torch.cat([f, -f], 1) if isinstance(q, torch.Tensor) else np.concatenate([f, -f], 1)


def apply_picks(q, pick):
  """(N, 4) quaternions (rot_form canonical), (N,) picks 0..7 -> candidates(q)[pick] (exact: components permuted and negated)."""
  pick = np.asarray(pick).astype(np.int64)
  if len(pick) != len(q):
    raise ValueError(f"apply_picks: {len(pick)} picks for {len(q)} quaternions")
  if len(q) and (pick.min() < 0 or pick.max() > 7):
    raise ValueError("apply_picks: picks must be 0..7")
  out = quat_forms(q)[np.arange(len(q)), pick % 4]
  return np.where((pick >= 4)[:, None], -out, out).astype(q.dtype)


def _blur(x, sigma):
  """Separable Gaussian blur (radius ceil(3 sigma), zero padding) of x (L, C, H, W)."""
  r = int(np.ceil(3 * sigma))
  t = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
  k = torch.exp(-0.5 * (t / sigma) ** 2)
  k = k / k.sum()
  c = x.shape[1]
  x = F.conv2d(F.pad(x, (r, r, 0, 0)), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
  return F.conv2d(F.pad(x, (0, 0, r, r)), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def _nbr_sum(Qd):
  """4-neighbour sum of the dense field Qd (L, C, H, W) (zero at no-hit slots and outside)."""
  P = F.pad(Qd, (1, 1, 1, 1))
  return P[..., :-2, 1:-1] + P[..., 2:, 1:-1] + P[..., 1:-1, :-2] + P[..., 1:-1, 2:]


def pair_dot_mean(q, li, yi, xi, shape):
  """Mean q_i . q_j over the 4-neighbour hit-hit pairs of the same layer (each pair once); nan without pairs. numpy, float64."""
  slot = -np.ones(shape, np.int64)
  slot[li, yi, xi] = np.arange(len(li))
  s, n = 0.0, 0
  for dy, dx in ((1, 0), (0, 1)):
    a, b = slot[:, :shape[1] - dy, :shape[2] - dx], slot[:, dy:, dx:]
    m = (a >= 0) & (b >= 0)
    s += float((q[a[m]].astype(np.float64) * q[b[m]].astype(np.float64)).sum())
    n += int(m.sum())
  return s / n if n else float("nan")


@torch.no_grad()
def gauge_fix(q, idx, shape, device="cpu"):
  """q (N, 4) the hit Gaussians' quaternions (rot_form canonical), idx = (li, yi, xi) their slots (np.nonzero order), shape
  (L, H, W) -> (picks (N,) uint8 0..7 into candidates(q), ICM sweeps). float64 throughout on `device` (deterministic: the same
  picks on the CPU and on the GPU)."""
  dev = torch.device(device)
  N = len(q)
  if N == 0:
    return np.zeros(0, np.uint8), 0
  L, H, W = shape
  C = candidates(torch.as_tensor(np.asarray(q, np.float64), device=dev))      # (N, 8, 4)
  li, yi, xi = (torch.as_tensor(np.asarray(a, np.int64), device=dev) for a in idx)
  M = torch.zeros((L, 1, H, W), dtype=torch.float64, device=dev)
  M[li, 0, yi, xi] = 1.0
  pick = torch.zeros(N, dtype=torch.long, device=dev)
  ar = torch.arange(N, device=dev)
  bonus = torch.zeros(8, dtype=torch.float64, device=dev)
  bonus[0] = TIE

  def dense(p):
    d = torch.zeros((L, 4, H, W), dtype=torch.float64, device=dev)
    d[li, :, yi, xi] = C[ar, p]
    return d

  def choose(T, sel=None):
    new = ((C * T[:, None, :]).sum(-1) + bonus).argmax(1)
    return new if sel is None else torch.where(sel, new, pick)

  Qd = dense(pick)
  for sigma in SIGMAS:
    Mb = _blur(M, sigma).clamp_min(1e-12)
    for _ in range(ITERS_PER_SIGMA):
      pick = choose((_blur(Qd, sigma) / Mb)[li, :, yi, xi])
      Qd = dense(pick)
  par = ((yi + xi) % 2).bool()
  sweeps = 0
  for sweeps in range(1, ICM_MAX + 1):
    changed = 0
    for p in (False, True):
      new = choose(_nbr_sum(Qd)[li, :, yi, xi], par == p)
      changed += int((new != pick).sum())
      pick = new
      Qd = dense(pick)
    if changed == 0:
      break
  return pick.to(torch.uint8).cpu().numpy(), sweeps


def bk_quats(q, idx, shape, device="cpu"):
  """The bk quaternions (N, 4) of canonical ones (gauge_fix + apply_picks), and the picks."""
  pick, _ = gauge_fix(q, idx, shape, device)
  return apply_picks(np.asarray(q), pick), pick


# ---------------------------------------------------------------------------------------------------------------- picks files
def picks_path(grids_path):
  """The picks file of a packed grids file: next to it, <name without .h5>.rotbk.h5."""
  p = os.path.abspath(str(grids_path))
  return (p[:-3] if p.endswith(".h5") else p) + SUFFIX


def grids_stamp(path):
  st = os.stat(path)
  return [int(st.st_size), int(st.st_mtime_ns)]


def enc_attrs(encoding):
  """The encoding keys the picks depend on, as a JSON string (the picks file's attrs["encoding"])."""
  return json.dumps({k: encoding.get(k) for k in ENC_KEYS}, sort_keys=True)


@functools.lru_cache(maxsize=None)
def _index(path, pid):
  """(rows, offsets, counts) of a picks file, checked against its grids file's stamp (pid: one cache per process)."""
  f = grid_io.packed_file(path)
  if f.attrs.get("layout") != LAYOUT:
    raise SystemExit(f"{path}: not a rot_bk picks file")
  gp = str(f.attrs["grids_path"])
  if os.path.exists(gp) and grids_stamp(gp) != [int(v) for v in f.attrs["grids_stamp"]]:
    raise SystemExit(f"{path}: made for another version of {gp} (size / mtime differ): compute_rot_bk.py again")
  return f["rows"][()], f["offsets"][()], f["count"][()], str(f.attrs["encoding"])


def read_picks(ref, encoding, n):
  """(n,) uint8: grid ref's (a grid_io.GridRef of a packed file) bk picks, from picks_path(ref.path) (compute_rot_bk.py)."""
  if not isinstance(ref, grid_io.GridRef):
    raise SystemExit(f"rot_form bk: only for grids of packed files (picks files are keyed by row), got {ref}")
  p = picks_path(ref.path)
  if not os.path.exists(p):
    raise SystemExit(f"rot_form bk: no picks file {p} for {ref.path} (python compute_rot_bk.py grids={ref.path})")
  rows, offsets, count, enc = _index(p, os.getpid())
  if enc != enc_attrs(encoding):
    raise SystemExit(f"{p}: picks for the encoding {enc}, the run's is {enc_attrs(encoding)}")
  i = int(np.searchsorted(rows, ref.row))
  if i >= len(rows) or rows[i] != ref.row:
    raise SystemExit(f"{p}: no picks for grid row {ref.row}")
  if int(count[i]) != n:
    raise SystemExit(f"{p}: grid row {ref.row} has {int(count[i])} picks, the grid {n} Gaussians")
  return np.asarray(grid_io.packed_file(p)["picks"][int(offsets[i]):int(offsets[i + 1])], np.uint8)


def write_picks(out, grids_path, encoding, rows, picks, extra=None):
  """Writes a picks file (to out + ".tmp", verified, renamed to out): rows (n,) ascending, picks: list of (N_i,) uint8.
  extra: {name: (n,) array} per-grid diagnostics."""
  counts = np.array([len(p) for p in picks], np.int64)
  offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
  tmp = out + ".tmp"
  with h5py.File(tmp, "w") as f:
    f.create_dataset("rows", data=np.asarray(rows, np.int64))
    f.create_dataset("count", data=counts)
    f.create_dataset("offsets", data=offsets)
    allp = np.concatenate(picks).astype(np.uint8) if len(picks) else np.zeros(0, np.uint8)
    f.create_dataset("picks", data=allp, chunks=(min(max(len(allp), 1), 1 << 20),), compression="gzip", compression_opts=4)
    for k, v in (extra or {}).items():
      f.create_dataset(k, data=np.asarray(v))
    f.attrs["layout"] = LAYOUT
    f.attrs["grids_path"] = os.path.abspath(grids_path)
    f.attrs["grids_stamp"] = np.array(grids_stamp(grids_path), np.int64)
    f.attrs["encoding"] = enc_attrs(encoding)
    f.attrs["sigmas"] = np.array(SIGMAS)
    f.attrs["iters_per_sigma"] = ITERS_PER_SIGMA
  with h5py.File(tmp, "r") as f:   # verify before the rename
    assert np.array_equal(f["count"][()], counts) and int(f["offsets"][-1]) == len(f["picks"])
    for i in range(0, len(picks), max(1, len(picks) // 50)):
      assert np.array_equal(f["picks"][int(offsets[i]):int(offsets[i + 1])], picks[i])
  os.replace(tmp, out)
