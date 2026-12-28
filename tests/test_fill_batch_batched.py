"""fill_batch's push-pull on the whole batch at once (code review 1 #4 / 2 #3): bit for bit the per-volume loop it replaced, on
the CPU and CUDA (the mean axes / sign alignment per volume, as its own call computes them; the push-pull batched), with and
without free slots, bk-like quaternions (align off), freed_opacity off / keep, nohit on / off."""
import logging
import os
import random
import sys
import types

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gs_fill  # noqa: E402
import train_gs  # noqa: E402
from test_smooth_fill import fixture  # noqa: E402

CUDA = torch.cuda.is_available()


def per_volume_fill_batch(batch, device, nohit, method, align, freed_opacity, off=gs_fill.OFF_LOGIT):
  """train_gs.fill_batch's per-volume loop before the batching (7b58a7b), verbatim."""
  free = batch.pop("fill_free", None)
  hit = batch["source"]["hit"]
  x0 = batch["x0_raw"].to(device)
  return torch.stack([gs_fill.fill_x0(x0[i], hit[i].to(device), None if free is None else free[i].to(device), nohit,
                                      method=method, align=align, freed_opacity=freed_opacity, off=off)
                      for i in range(x0.shape[0])])


def fill_batch_fixture(free_on, bk, seed=0):
  """4 volumes (B * L = 24 maps): blob hits, one volume with a single fillable layer (eigh on one matrix), one with an empty layer
  and a layer whose hits are all freed (no source), bk-like random quaternion signs."""
  xs, hits, frees = [], [], []
  for v in range(4):
    x, hit, free = fixture(h=40, w=40, seed=seed + v)
    rng = np.random.default_rng(seed + 10 * v)
    if bk:
      x[4:8] *= np.where(rng.random(hit.shape) < 0.5, -1.0, 1.0)
    if v == 1:   # one layer with hits only
      hit[1:] = False
      x[:, 1:] = 0
      free[1:] = False
    xs.append(x)
    hits.append(hit)
    frees.append(free)
  x0 = torch.from_numpy(np.stack(xs).astype(np.float32)).half()
  batch = {"fill_pending": True, "source": {"hit": torch.from_numpy(np.stack(hits))}, "x0_raw": x0}
  if free_on:
    batch["fill_free"] = torch.from_numpy(np.stack(frees) & np.stack(hits))
  return batch


DEVICES = ["cpu"] + (["cuda"] if CUDA else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("free_on", [False, True])
@pytest.mark.parametrize("bk", [False, True])
@pytest.mark.parametrize("keep", [False, True])
def test_fill_batch_batched_pushpull_is_bit_identical(device, free_on, bk, keep):
  if keep and not free_on:
    pytest.skip("keep needs free slots")
  dev = torch.device(device)
  for nohit in ([True, False] if free_on else [True]):
    fo = "keep" if keep else "off"
    want = per_volume_fill_batch(fill_batch_fixture(free_on, bk), dev, nohit, "pushpull", not bk, fo)
    got = train_gs.fill_batch(fill_batch_fixture(free_on, bk), dev, nohit, "pushpull", not bk, 0.5, freed_opacity=fo)["x0_raw"]
    assert got.dtype == want.dtype and got.shape == want.shape
    assert torch.equal(got, want), float((got - want).abs().max())


@pytest.mark.parametrize("device", DEVICES)
def test_fill_batch_const_unchanged(device):
  b = fill_batch_fixture(False, False)
  want = per_volume_fill_batch(fill_batch_fixture(False, False), torch.device(device), True, "const", True, "off")
  assert torch.equal(train_gs.fill_batch(b, torch.device(device), True, "const", True, 0.5)["x0_raw"], want)


def test_fill_x0_groups_only_for_pushpull():
  x, hit, free = fixture(h=16, w=16)
  with pytest.raises(ValueError, match="groups"):
    gs_fill.fill_x0(torch.from_numpy(x), torch.from_numpy(hit), torch.from_numpy(free), method="mix", groups=6)
