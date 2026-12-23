"""Persistent validation workers (code review 2, finding 2): each set's loader with val_loader.num_workers persistent workers
scores the same volumes in the same order with the same items as the in-process loader after the same reseed_validation(k), at
every validation (PairedRandomSampler), and leaves the training's global random stream alone."""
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

import gs_diffusion as gd  # noqa: E402
import train_gs  # noqa: E402


class Items(torch.utils.data.Dataset):
  """Items seeded per index (as the val sets' seeded / seed_targets ones), drawing from Python's global random like WTFeatureDataset's
  target picks, the global state kept."""

  def __init__(self, n):
    self.n = n

  def __len__(self):
    return self.n

  def __getitem__(self, i):
    state = random.getstate()
    random.seed(f"val_targets/{i}")
    try:
      return {"idx": torch.tensor(i), "targets": torch.tensor(random.sample(range(1000), 3))}
    finally:
      random.setstate(state)


def datamodule(workers, seed=42):
  cfg = OmegaConf.create({"seed": seed, "loader": {"batch_size": 4, "num_workers": 8}, "val_loader": {"num_workers": workers}})
  dm = types.SimpleNamespace(cfg=cfg, val_datasets={"val_views_sval": Items(37), "test_shard2": Items(21)})
  dm.lightning_runs = 0
  for m in ("validation_seed", "reseed_validation", "reseed_lightning", "val_dataloader"):
    setattr(dm, m, (lambda f: lambda *a, **k: f(dm, *a, **k))(getattr(train_gs.GSDataModule, m)))
  return dm


def run_validations(dm, loaders, caps):
  """EventValidation's pattern: reseed_validation(k), then each set's first cap batches (a partial pass), reseed_lightning after."""
  out = []
  for k, cap in enumerate(caps, start=1):
    dm.reseed_validation(k)
    for dl in loaders:
      got = []
      for j, b in enumerate(dl):
        if j == cap:
          break
        got.append((b["idx"].tolist(), b["targets"].tolist()))
      out.append(got)
    dm.reseed_lightning()
  return out


def test_val_workers_same_volumes_order_and_items_as_in_process():
  """At least three successive validations (the persistent loader draws its base seed once; PairedRandomSampler keeps the shuffle
  generator's draws as the in-process loader's), partial and full passes, in-process vs 2 persistent workers: identical; the
  global random streams untouched by the worker loaders."""
  a, b = datamodule(0), datamodule(2)
  la, lb = a.val_dataloader(), b.val_dataloader()
  assert [dl.num_workers for dl in la] == [0, 0] and [dl.num_workers for dl in lb] == [2, 2]
  assert all(dl.persistent_workers for dl in lb)
  caps = [3, 100, 2, 4]
  ref = run_validations(a, la, caps)
  torch.manual_seed(9)
  want = torch.rand(5)
  torch.manual_seed(9)
  got = run_validations(b, lb, caps)
  assert torch.equal(torch.rand(5), want)                 # the training's stream is not the workers' base seed source
  assert got == ref
  assert ref[0] != ref[4]                                 # (a different sample at the next validation)


def test_val_num_workers_capped_and_zero_for_evals():
  mk = lambda v, l: OmegaConf.create({"val_loader": {"num_workers": v}, "loader": {"num_workers": l}})
  assert train_gs.val_num_workers(mk(3, 8)) == 3 and train_gs.val_num_workers(mk(3, 2)) == 2
  assert train_gs.val_num_workers(mk(3, 0)) == 0          # eval_diffusion sets loader.num_workers 0
  assert train_gs.val_num_workers(OmegaConf.create({"loader": {"num_workers": 8}})) == 0   # (an old run config: in process)
  conf = OmegaConf.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "conf", "train_gs.yaml"))
  assert conf.val_loader.num_workers == 3 and conf.loader.num_workers == 4 and conf.loader.persistent_workers


def test_val_worker_items_equal_grid_target_dataset_in_process(monkeypatch):
  """GridTargetDataset items (seeded val set: targets + rot_form random encoding seeded per source view) loaded by workers = in the
  main process."""
  class Column(list):
    def to_list(self):
      return list(self)

  class Inner:
    volumes = types.SimpleNamespace(df={"view_idx": Column(list(range(10, 22)))})
    def __len__(self):
      return 12
    def __getitem__(self, i):
      return {"source_view": 10 + i, "targets": torch.tensor(random.sample(range(1000), 3)), "source": {}}
  monkeypatch.setattr(gd, "read_grid", lambda path: {})
  monkeypatch.setattr(gd, "grid_picks", lambda *a: None)
  monkeypatch.setattr(gd, "encode_grid", lambda grid, source, rng=None, **k: (rng.random(4) if rng is not None else np.zeros(4)).astype(np.float32))
  ds = gd.GridTargetDataset(Inner(), {v: f"{v}.h5" for v in range(10, 22)}, {"rot_form": "random"}, seeded=True)
  ref = [ds[i] for i in range(12)]
  dl = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=2, persistent_workers=True)
  for _ in range(2):
    for i, it in enumerate(dl):
      assert torch.equal(it["targets"], ref[i]["targets"]) and torch.equal(it["x0_raw"], ref[i]["x0_raw"])
