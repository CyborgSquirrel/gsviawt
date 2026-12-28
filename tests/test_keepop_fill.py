"""diffusion.fill.freed_opacity keep: the freed slots keep their own encoded opacity logit (instead of OFF_LOGIT -7); everything else
as freed_opacity off, except the no-hit opacity, whose push-pull / NN sources now include the kept values (pass 2 reads pass 1)."""

import os
import sys
import types

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import grid_io  # noqa: E402
import gs_diffusion as gd  # noqa: E402
import gs_fill  # noqa: E402
import train_gs  # noqa: E402
from test_smooth_fill import fixture  # noqa: E402

CUDA = torch.cuda.is_available()
ENC = dict(scale_order="sorted", scale_floor_px=0.1, scale_floor_mode="max")
METHODS = ["pushpull", "nearest", "mix"]


@pytest.fixture(autouse=True)
def eager_jfa(monkeypatch):
  monkeypatch.setenv("GSVIAWT_JFA_COMPILE", "0")


def _fixture(seed, bk):
  """fixture() with dead-like opacity logits at the free slots (as the fitter leaves them: ~-5.5, all < logit(0.01)); bk: random
  quaternion signs (as rot_form bk stores them)."""
  x, hit, free = fixture(seed=seed)
  rng = np.random.default_rng(seed + 20)
  x[0] = np.where(free, rng.uniform(-7.0, -4.7, hit.shape), x[0])
  if bk:
    x[4:8] *= np.where(rng.random(hit.shape) < 0.5, -1.0, 1.0)
  return x, hit, free


def _fill(x, hit, free, method, keep, align=True, nohit=True, dev="cpu"):
  return gs_fill.fill_x0(torch.from_numpy(x).to(dev), torch.from_numpy(hit), torch.from_numpy(free), nohit, method=method,
                         align=align, mix_alpha=0.5, freed_opacity="keep" if keep else "off").cpu()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("bk", [False, True])
def test_keep_is_off_except_the_opacity(method, bk):
  x, hit, free = _fixture(seed=1, bk=bk)
  for nohit in (False, True):
    off = _fill(x, hit, free, method, False, align=not bk, nohit=nohit).numpy()
    keep = _fill(x, hit, free, method, True, align=not bk, nohit=nohit).numpy()
    np.testing.assert_array_equal(keep[1:], off[1:])                                  # the 13 other channels: everywhere
    np.testing.assert_array_equal(keep[0][hit & ~free], off[0][hit & ~free])          # opacity: kept hit slots
    assert (off[0][free] == gs_fill.OFF_LOGIT).all()
    np.testing.assert_array_equal(keep[0][free], x[0][free].astype(np.float32))       # opacity: freed = the encoded one
    if not nohit:
      np.testing.assert_array_equal(keep[0][~hit], off[0][~hit])                       # (no pass 2: the no-hit slots untouched)
  assert not np.array_equal(keep[0][~hit], off[0][~hit])   # pass 2 reads the kept values (documented)


@pytest.mark.skipif(not CUDA, reason="CUDA")
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("bk", [False, True])
def test_keep_cpu_equals_gpu(method, bk):
  x, hit, free = _fixture(seed=2, bk=bk)
  cpu = _fill(x, hit, free, method, True, align=not bk)
  gpu = _fill(x, hit, free, method, True, align=not bk, dev="cuda")
  torch.testing.assert_close(gpu, cpu, rtol=0, atol=1e-5)
  torch.testing.assert_close(gpu[0][torch.from_numpy(free)], cpu[0][torch.from_numpy(free)], rtol=0, atol=0)   # a copy: exact


def test_config_tag_and_refusals():
  f = gs_fill.normalize_fill({"mode": "on", "free": "dead"})
  assert f["freed_opacity"] == "off" and gs_fill.normalize_fill({**f, "freed_opacity": False})["freed_opacity"] == "off"
  assert gs_fill.normalize_fill(None)["freed_opacity"] == "off"   # (old checkpoints' x0_fill: off, the resume check matches)
  k = gs_fill.normalize_fill({**f, "freed_opacity": "keep"})
  assert gs_fill.fill_tag(f) == "fillnohitdead0.01" and gs_fill.fill_tag(k) == "fillnohitdead0.01keepop"
  assert gs_fill.fill_tag({**k, "method": "mix"}) == "fillnohitdead0.01mix0.5keepop"
  ds = types.SimpleNamespace(encoding=gd.normalize_encoding({**ENC, "rot_form": "bk"}), fill=k)
  assert gd.stats_tag(ds) == "sort_floor0.1px_rotbk_fillnohitdead0.01keepop"
  with pytest.raises(ValueError, match="freed_opacity"):
    gs_fill.normalize_fill({**f, "freed_opacity": "on"})
  with pytest.raises(ValueError, match="free slots"):
    gs_fill.normalize_fill({"mode": "on", "free": "none", "freed_opacity": "keep"})
  with pytest.raises(ValueError, match="freed_opacity"):
    gs_fill.fill_x0(torch.zeros(14, 1, 2, 2), torch.ones(1, 2, 2, dtype=torch.bool), freed_opacity="bad")
  cfg = OmegaConf.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "conf", "train_gs.yaml"))
  assert train_gs.x0_fill(cfg)["freed_opacity"] == "off"   # the config's default ("off" quoted: not YAML false)


def _batch(x, hit, free):
  x0h = torch.from_numpy(x.astype(np.float32)).half()
  hit2 = torch.stack([torch.from_numpy(hit), torch.from_numpy(hit).flip(-1)])
  return {"fill_pending": torch.ones(2, dtype=torch.bool), "fill_free": torch.stack([torch.from_numpy(free), torch.from_numpy(free).flip(-1)]),
          "source": {"hit": hit2}, "x0_raw": torch.stack([x0h, x0h.flip(-1)])}


@pytest.mark.parametrize("method", ["pushpull", "nearest", "mix"])
def test_fill_batch_keep_dense_and_sparse_x0(method):
  """The training's device fill (fill_batch, after speedups.sparse_x0's scatter) with keep = fill_x0 per volume; the freed opacity
  = the half-precision x0 the loader ships, exactly."""
  x, hit, free = _fixture(seed=3, bk=True)
  dev = torch.device("cuda" if CUDA else "cpu")
  dense = _batch(x, hit, free)
  b = dense["x0_raw"]
  rows = torch.cat([b[i].permute(1, 2, 3, 0)[dense["source"]["hit"][i]] for i in range(2)])
  sparse = {**_batch(x, hit, free), "x0_rows": rows}
  sparse.pop("x0_raw")
  sparse = gd.scatter_x0_rows(sparse)
  torch.testing.assert_close(sparse["x0_raw"], b, rtol=0, atol=0)
  for batch in (dense, sparse):
    free2, hit2 = batch["fill_free"].clone(), batch["source"]["hit"]
    out = train_gs.fill_batch(batch, dev, True, method, False, 0.5, freed_opacity="keep")["x0_raw"]
    for i in range(2):
      want = gs_fill.fill_x0(b[i].float().to(dev), hit2[i], free2[i], method=method, align=False, mix_alpha=0.5, freed_opacity="keep")
      torch.testing.assert_close(out[i], want, rtol=0, atol=1e-5)
      torch.testing.assert_close(out[i][0][free2[i].to(dev)], b[i][0].float().to(dev)[free2[i].to(dev)], rtol=0, atol=0)


def _grid(seed=4):
  from test_scale_encoding import synthetic
  dense, source, _, hit = synthetic(28, 28, seed=seed)
  grid = grid_io.Grid.from_dense(dense)
  grid.rows["gaussian_opacities"][::3] = 0.0039   # dead (< 0.01), ~ the fitter's frozen logit -5.54
  return grid, source, hit


@pytest.mark.parametrize("method", ["pushpull", "mix"])
def test_apply_fill_and_moments_keep(method, monkeypatch):
  """apply_fill (loader, evals' fit rows) keeps the grid's own encoded dead logit; the deferred moments (GPU) = the CPU's; keep's
  opacity moments differ from off's (hence the cache tag), the other channels' equal."""
  monkeypatch.setenv("GSVIAWT_FILL_CPU", "1")
  grid, source, hit = _grid()
  enc = gd.normalize_encoding(ENC)
  x0 = gd.encode_grid(grid, source, **enc)
  fill = gs_fill.normalize_fill({"mode": "on", "free": "dead", "method": method, "freed_opacity": "keep"})
  free = gs_fill.free_dense(grid, fill)
  assert free.any() and (free <= hit).all()
  y = gs_fill.apply_fill(x0, grid, hit, fill)
  np.testing.assert_array_equal(y[0][free], x0[0][free])
  np.testing.assert_allclose(y[0][free], np.log(0.0039 / (1 - 0.0039)), atol=1e-5)
  off = gs_fill.apply_fill(x0, grid, hit, {**fill, "freed_opacity": "off"})
  np.testing.assert_array_equal(y[1:], off[1:])
  hit_t = torch.from_numpy(hit)
  want = gd._moments_of(torch.from_numpy(gs_fill.apply_fill(x0, grid, hit, {**fill, "nohit": False})), hit_t)
  want_off = gd._moments_of(torch.from_numpy(gs_fill.apply_fill(x0, grid, hit, {**fill, "nohit": False, "freed_opacity": "off"})), hit_t)
  assert want[0][0] != want_off[0][0]
  np.testing.assert_array_equal(want[0][1:], want_off[0][1:])
  p = {"rows": gd.encode_grid(grid, source, rows=True, **enc), "idx": grid.idx, "shape": grid.valid.shape,
       "free_rows": gs_fill.free_rows(grid, fill), "method": method, "mix_alpha": 0.5, "freed_opacity": "keep", "align": True,
       "cache": None, "stamp": None}
  for dev in ["cpu"] + (["cuda"] if CUDA else []):
    got = gd.finish_moments(p, torch.device(dev))
    for a, b in zip(got, want):
      np.testing.assert_allclose(np.asarray(a, np.float64), np.asarray(b, np.float64), rtol=1e-5, atol=1e-4)
