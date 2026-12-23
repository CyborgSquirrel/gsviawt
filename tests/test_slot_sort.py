"""slot_sort.py (CPU, float64): the engine's dense swap deltas == brute-force objective differences for the b_ms objective,
a b_ms sort / (d) sort is a legal permutation that lowers its objective, permuted_rows."""
import types

import numpy as np
import torch

import slot_sort as ss


def toy(seed=0, L=2, H=14, W=15):
  """a SlotInputs-like grid: a tilted plane per layer (one depth jump), random x0 rows, means near their anchors."""
  rng = np.random.default_rng(seed)
  valid = rng.random((L, H, W)) < 0.85
  li, yi, xi = (np.asarray(a, np.int64) for a in np.nonzero(valid))
  n = len(li)
  fx = 100.0
  z = 2.0 + 0.3 * li + 0.002 * yi + np.where(xi > W // 2 + 3, 0.5, 0.0)
  anc = np.stack([(xi + 0.5 - W / 2) / fx * z, (yi + 0.5 - H / 2) / fx * z, z], 1)
  fp = z / fx
  rows = rng.normal(size=(n, 14))
  rows[:, 11:14] = rng.normal(0, 1.5, (n, 3)) * fp[:, None]
  d = types.SimpleNamespace(li=li, yi=yi, xi=xi, N=n, L=L, fx=fx, anc=anc, fp=fp, rows=rows, mc=rows[:, 11:14] + anc,
                            dead=rng.random(n) < 0.2)
  return d


def swap1(G, l, y, x, dd):
  P = G.P
  a, b = (l, y + P, x + P), (l, y + P + dd[0], x + P + dd[1])
  for T in (G.X, G.H, G.G):
    if T.dim() == 4:
      va, vb = T[:, a[0], a[1], a[2]].clone(), T[:, b[0], b[1], b[2]].clone()
      T[:, a[0], a[1], a[2]] = vb; T[:, b[0], b[1], b[2]] = va
    else:
      va, vb = T[a].clone(), T[b].clone()
      T[a] = vb; T[b] = va


def test_deltas_match_brute_force():
  d = toy(0)
  G = ss.GpuReassigner(d, ss.objective_ms(d, 0.5, (1, 2, 4)), 2, dev="cpu", seed=1)
  for dd in G.dirs:                 # scramble first: one annealing sweep
    G.round(dd, 0.5)
  rng = np.random.default_rng(0)
  worst, n = 0.0, 0
  for dd in G.dirs:
    delta, ok = G.deltas(dd)
    nz = torch.nonzero(ok)
    for i in rng.choice(len(nz), min(6, len(nz)), replace=False):
      l, y, x = (int(v) for v in nz[i])
      E0 = float(G.total()); swap1(G, l, y, x, dd); E1 = float(G.total()); swap1(G, l, y, x, dd)
      worst = max(worst, abs((E1 - E0) - float(delta[l, y, x]))); n += 1
  assert n > 20 and worst < 1e-9, (n, worst)


def test_sort_b_ms_legal_and_lower():
  d = toy(1)
  g, info = ss.sort_grid(d, "b_ms", r=3, seed=[0, 1], dev="cpu", dtype=torch.float64, compile=False)
  assert np.array_equal(np.sort(g), np.arange(d.N))
  assert ss.check_legal(d, g, 3) == 0
  assert info["E"] < info["E0"] and info["moved"] > 0
  # the reported objective is the objective of g (a fresh engine on the permuted grid, same objective features)
  ob = ss.objective_ms(d, 0.5, (1, 2, 4))
  R = ss.GpuReassigner(d, ob, 3, dev="cpu")
  R.X[:, R.li_c, R.yi_c, R.xi_c] = R.X[:, R.li_c[g], R.yi_c[g], R.xi_c[g]].clone()
  assert abs(float(R.total()) - info["E"]) <= 1e-9 * info["E"]


def test_sort_d_legal_and_lower():
  d = toy(2)
  g, info = ss.sort_grid(d, "d", dev="cpu")
  assert ss.check_legal(d, g, None) == 0
  cost = lambda g: float((np.linalg.norm(d.mc[g] - d.anc, axis=1) / d.fp).sum())
  assert abs(cost(g) - info["E"]) <= 1e-9 * info["E"] and info["E"] < cost(np.arange(d.N))
  g2, _ = ss.sort_grid(d, "d", dev="cpu")
  assert np.array_equal(g, g2)       # deterministic


def test_stored_is_identity_and_permuted_rows():
  d = toy(3)
  g, info = ss.sort_grid(d, "stored", dev="cpu")
  assert np.array_equal(g, np.arange(d.N)) and info["moved"] == 0
  rows = {"a": np.arange(5.0), "b": np.arange(10.0).reshape(5, 2)}
  p = ss.permuted_rows(rows, np.array([2, 0, 1, 4, 3]))
  assert p["a"].tolist() == [2, 0, 1, 4, 3] and p["b"][0].tolist() == [4, 5]
