#!/usr/bin/env python3
"""rot_form bk's picks for every grid of a packed grids file (gs_rotfix): per Gaussian, which of the 8 versions of its canonical
quaternion (encode_grid rot_form canonical, with the run's scale_order / scale_floor_px / scale_floor_mode) agrees with its hit
neighbours (gs_rotfix.gauge_fix, float64). Written next to the grids file (gs_rotfix.picks_path: <grids>.rotbk.h5), where
encode_grid's callers find it; kill-safe (<out>.tmp, verified, renamed; refused when <out> exists).

    python compute_rot_bk.py grids=/scratch/.../anchored_wd0.3_rbg/grids.h5 [source_h5=...] [limit=20]

The quaternions come from the production path: the grid's source view (its row in the render file) read as the training reads it
(gs_dataset._build_item at data.depth_size), then encode_grid(rows=True, rot_form=canonical). Per grid also stored: the mean
neighbour dot q_i . q_j over 4-neighbour hit pairs, canonical vs bk (pair_dot_k / pair_dot_bk), and the ICM sweeps.
"""

import logging
import os
import time

import h5py
import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

import grid_io
import gs_dataset
import gs_diffusion as gd
import gs_rotfix

log = logging.getLogger(__name__)


class CanonicalRows(Dataset):
  """Item i: the i-th grid's canonical quaternions (N, 4) float32 in row order, its slots and shape."""

  def __init__(self, refs, source_h5, encoding, depth_size, num_layers):
    self.refs, self.source_h5, self.encoding = refs, source_h5, encoding
    self.depth_size, self.num_layers = depth_size, num_layers

  def __len__(self):
    return len(self.refs)

  def __getitem__(self, i):
    torch.set_num_threads(1)
    ref = self.refs[i]
    g = grid_io.read_grid(ref)
    with h5py.File(self.source_h5, "r") as f:
      item = gs_dataset._build_item(f, self.source_h5, ref.row, [], self.num_layers, int(g.attrs.get("mesh_index", -1)),
                                    depth_size=self.depth_size, target_depth=False)
    enc = {**self.encoding, "rot_form": "canonical"}
    rows = gd.encode_grid(g, item["source"], rows=True, **enc)
    return {"row": ref.row, "q": rows[:, gd.ROTATION], "idx": g.idx, "shape": g.valid.shape}


@hydra.main(version_base=None, config_path="conf", config_name="compute_rot_bk")
def main(cfg: DictConfig) -> None:
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
  torch.backends.cudnn.deterministic = True
  torch.backends.cudnn.benchmark = False
  grids = os.path.abspath(str(cfg.grids))
  index, src, _ = grid_io.read_packed_index(grids)
  source_h5 = str(cfg.source_h5 or src)
  out = os.path.abspath(str(cfg.out)) if cfg.out else gs_rotfix.picks_path(grids)
  if cfg.limit is None and os.path.exists(out):
    raise SystemExit(f"{out} exists (delete it by hand to compute again)")
  encoding = gd.normalize_encoding({**OmegaConf.to_container(cfg.encoding), "rot_form": "bk"})
  rows = sorted(index)
  if cfg.limit is not None:
    rows = rows[:int(cfg.limit)]
  ds = CanonicalRows([index[r] for r in rows], source_h5, encoding, cfg.depth_size, int(cfg.num_layers))
  nw = int(cfg.num_workers)
  loader = DataLoader(ds, batch_size=None, num_workers=nw, prefetch_factor=4 if nw else None)
  stamp = gs_rotfix.grids_stamp(grids)
  picks, pk, pb, sweeps = [], [], [], []
  t0, tfix = time.perf_counter(), 0.0
  for i, item in enumerate(loader):
    assert item["row"] == rows[i]
    q = np.asarray(item["q"])
    item["idx"] = tuple(np.asarray(a) for a in item["idx"])
    t1 = time.perf_counter()
    p, sw = gs_rotfix.gauge_fix(q, item["idx"], tuple(item["shape"]), cfg.device)
    if cfg.device.startswith("cuda"):
      torch.cuda.synchronize()
    tfix += time.perf_counter() - t1
    picks.append(p)
    sweeps.append(sw)
    if cfg.diagnostics:
      pk.append(gs_rotfix.pair_dot_mean(q, *item["idx"], tuple(item["shape"])))
      pb.append(gs_rotfix.pair_dot_mean(gs_rotfix.apply_picks(q, p), *item["idx"], tuple(item["shape"])))
    if (i + 1) % int(cfg.log_every) == 0 or i + 1 == len(rows):
      el = time.perf_counter() - t0
      log.info("  %d / %d grids, %.3f s/grid (gauge fix %.3f s/grid), eta %.0f min, max ICM sweeps %d%s", i + 1, len(rows),
               el / (i + 1), tfix / (i + 1), el / (i + 1) * (len(rows) - i - 1) / 60, max(sweeps),
               f", pair dot K {np.nanmean(pk):.3f} -> bk {np.nanmean(pb):.3f}" if pk else "")
  if cfg.limit is not None:
    log.info("limit=%s: timing only, nothing written (%.3f s/grid, gauge fix %.3f s/grid)", cfg.limit,
             (time.perf_counter() - t0) / len(rows), tfix / len(rows))
    return
  if gs_rotfix.grids_stamp(grids) != stamp:
    raise SystemExit(f"{grids} changed while it was read")
  extra = {"icm_sweeps": np.array(sweeps, np.int64)}
  if pk:
    extra.update(pair_dot_k=np.array(pk), pair_dot_bk=np.array(pb))
  gs_rotfix.write_picks(out, grids, encoding, rows, picks, extra)
  log.info("wrote %s: %d grids, %d Gaussians, %.1f min", out, len(rows), sum(len(p) for p in picks),
           (time.perf_counter() - t0) / 60)


if __name__ == "__main__":
  main()
