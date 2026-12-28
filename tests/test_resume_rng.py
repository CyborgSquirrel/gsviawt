"""The global random states in checkpoints (code review 2, finding 1): on_save_checkpoint stores torch CPU / CUDA, numpy and Python
`random` states (reading them draws nothing: a fresh run is unchanged); a resume restores them before the training iterator is
built; a checkpoint without them (every run before the fix) reseeds from (torch_seed, global_step) with a warning -- a resume no
longer replays the first segment's data order, targets, timesteps and noise."""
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

import train_gs  # noqa: E402

CUDA = torch.cuda.is_available()
M = train_gs.GSLightningModule


def draws():
  """One draw of every global stream (torch CPU, numpy, random, CUDA when there is one)."""
  out = [torch.rand(3).tolist(), np.random.rand(3).tolist(), [random.random() for _ in range(3)], np.random.randn(1).tolist()]
  if CUDA:
    out.append(torch.rand(3, device="cuda").tolist())
  return out


def fake_module(seed=42, train_seed=None, enabled=False):
  cfg = OmegaConf.create({"seed": seed, "train_seed": train_seed, "diffusion": {"enabled": enabled}})
  return types.SimpleNamespace(cfg=cfg, views_seen=0, pixels_seen=0, ema=None, spike_skip=None)


# ------------------------------------------------------------------------------------------------------------- RNG in checkpoints
def test_rng_state_roundtrip_and_weights_only(tmp_path):
  torch.manual_seed(5); np.random.seed(5); random.seed(5)
  np.random.randn(1)   # (numpy's cached gaussian set)
  st = train_gs.rng_state()
  want = draws()
  torch.save({"rng_state": st}, tmp_path / "c.pt")
  st2 = torch.load(tmp_path / "c.pt", weights_only=True)["rng_state"]   # (Lightning may load with weights_only)
  train_gs.set_rng_state(st2)
  assert draws() == want


def test_save_draws_nothing_and_resume_continues_the_saved_streams():
  """on_save_checkpoint reads the states only (a fresh run's numerics are unchanged); a resume from that checkpoint continues the
  streams exactly where they were saved, whatever ran in between (model construction, main()'s manual_seed)."""
  torch.manual_seed(1); np.random.seed(1); random.seed(1)
  ref = draws()
  torch.manual_seed(1); np.random.seed(1); random.seed(1)
  ckpt = {"global_step": 77}
  M.on_save_checkpoint(fake_module(), ckpt)
  assert draws() == ref                                   # saving drew nothing
  torch.manual_seed(42); np.random.seed(0); random.seed(0); torch.randn(1000)   # segment 2's main() + model init
  M.on_load_checkpoint(fake_module(), ckpt)
  assert draws() == ref                                   # the streams continue from where they were saved


def test_old_checkpoint_reseeds_from_seed_and_step_not_the_replay(caplog):
  """A checkpoint without RNG state (every run before this fix): reseeded from (torch_seed, global_step), with a warning; the streams
  then differ from segment 1's (main()'s torch.manual_seed(torch_seed)), which a resume used to replay."""
  torch.manual_seed(42)
  replay = torch.randperm(50).tolist()                    # what segment 1 drew first (and an old resume drew again)
  with caplog.at_level(logging.WARNING, logger="train_gs"):
    M.on_load_checkpoint(fake_module(seed=42), {"global_step": 3840})
  assert "no random states" in caplog.text
  fresh = torch.randperm(50).tolist()
  assert fresh != replay
  s = train_gs.resume_seed(42, 3840)
  torch.manual_seed(s)
  assert torch.randperm(50).tolist() == fresh             # deterministic: a function of (torch_seed, global_step)
  assert s != train_gs.resume_seed(42, 3841) and s != train_gs.resume_seed(43, 3840)
  assert train_gs.resume_seed(7, 3840) == train_gs.resume_seed(**{"seed": 7, "global_step": 3840})
  M.on_load_checkpoint(fake_module(seed=42, train_seed=7), {"global_step": 3840})   # train_seed: the torch seed
  assert torch.randperm(50).tolist() == (torch.manual_seed(train_gs.resume_seed(7, 3840)), torch.randperm(50).tolist())[1]


def test_non_training_checkpoint_dict_leaves_the_rng_alone():
  torch.manual_seed(3)
  ref = torch.rand(4)
  torch.manual_seed(3)
  M.on_load_checkpoint(fake_module(), {})                 # (the hook tests' dicts: no global_step, no rng_state)
  assert torch.equal(torch.rand(4), ref)


def test_resume_draws_a_new_training_order():
  """The bug end to end: segment 1 = manual_seed(42) then the training DataLoader's first permutation; a resume used to start from
  manual_seed(42) again and draw that same permutation. With the reseed (old checkpoint) or the saved state it differs."""
  ds = list(range(64))
  torch.manual_seed(42)
  seg1 = [int(i) for i in torch.utils.data.DataLoader(ds, shuffle=True, batch_size=None)]
  ckpt = {"global_step": 10}
  M.on_save_checkpoint(fake_module(), ckpt)
  torch.manual_seed(42)                                   # segment 2's main()
  M.on_load_checkpoint(fake_module(), ckpt)
  assert [int(i) for i in torch.utils.data.DataLoader(ds, shuffle=True, batch_size=None)] != seg1
  torch.manual_seed(42)
  M.on_load_checkpoint(fake_module(), {"global_step": 10})   # an old checkpoint
  assert [int(i) for i in torch.utils.data.DataLoader(ds, shuffle=True, batch_size=None)] != seg1
