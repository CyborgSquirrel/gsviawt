#!/usr/bin/env python3
"""Per-Gaussian importance of every grid of a packed grids file, for diffusion.fill free=importance (gs_fill).

I_i = sum over the fit's training views (the grid's anchor view + views 0, 5, ..., 40 of its mesh; the held-out views 45-49 never)
of sum_pixels w_ip (gsplat's compositing weight), exact via a 1-channel colour-1 render's gradient (gs_fill.blend_weight =
bla/gaussian_importance/gi_compute.py), at the render file's image resolution and intrinsics. Per grid it stores the mask of the
round(N prune_frac) least important Gaussians (ascending, ties by row: gs_fill.low_importance; the fill frees these | the dead
ones) as packed bits in the grid's row order, its N, and checks: sum_i I_i over each view == that view's rendered alpha sum.

Kill-safe: written to <out>.tmp, closed, reopened and verified (every grid's count, the bit ranges, all rows of the grids file),
then renamed to <out> (refused when <out> exists). limit: only the first `limit` grids (timing estimate; never renamed).

    python compute_importance.py grids=/scratch/.../anchored_wd0.3_rbg/grids.h5 source_h5=/scratch/.../render.h5 \\
        out=/scratch/vc18/t26rb00/importance/shard4.h5
    -> train with diffusion.fill.free=importance diffusion.fill.masks=<out's dir>

File layout (gs_fill.IMPORTANCE_LAYOUT): /rows (n,) int64 ascending (the packed rows), /count (n,) int64 (N per grid), /offsets
(n+1,) int64 into /low_bits (uint8, np.packbits per grid), /importance_sum, /alpha_sum (n,) float64 (sums over the views),
/dead (n,) int64 (opacity < 0.01); attrs layout, grids_path, grids_stamp (size, mtime_ns), source_h5, prune_frac, views,
max_identity_rel_err.
"""

import logging
import os
import time

import h5py
import hydra
import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset

import grid_io
import gs_fill
from cameras import OPENGL_TO_OPENCV

log = logging.getLogger(__name__)


class GridCams(Dataset):
  """Item i: the i-th grid's Gaussians (activated rows) and the cameras of its importance views."""

  def __init__(self, refs, source_h5):
    self.refs, self.source_h5 = refs, source_h5
    with h5py.File(source_h5, "r") as f:
      self.mesh_index = np.asarray(f["mesh_index"])
      self.hw = tuple(int(v) for v in f["images"].shape[1:3])

  def __len__(self):
    return len(self.refs)

  def __getitem__(self, i):
    ref = self.refs[i]
    g = grid_io.read_grid(ref)
    mesh, anchor = int(g.attrs["mesh_index"]), int(g.attrs["primary_view_in_mesh"])
    mrows = np.flatnonzero(self.mesh_index == mesh)
    if mrows[anchor] != ref.row:
      raise SystemExit(f"{ref}: mesh {mesh} view {anchor} is row {mrows[anchor]} of {self.source_h5}, not {ref.row}")
    views = sorted(set(gs_fill.TRAIN_VIEWS) | {anchor})
    with h5py.File(self.source_h5, "r") as f:
      poses = np.stack([f["camera_pose"][int(mrows[v])] for v in views]).astype(np.float32)
      Ks = np.stack([f["image_intrinsics"][int(mrows[v])] for v in views]).astype(np.float32)
    vms = np.linalg.inv(poses @ OPENGL_TO_OPENCV).astype(np.float32)
    r = g.rows
    return {"row": ref.row, "means": r["gaussian_means"], "quats": r["gaussian_quats"], "scales": r["gaussian_scales"],
            "opac": np.asarray(r["gaussian_opacities"]).reshape(-1), "vms": vms, "Ks": Ks}


def importance(item, hw, device):
  """(I (N,) float64 summed over the views, alpha sum over the views, max per-view |sum I - alpha sum| / alpha sum)."""
  t = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=device, dtype=torch.float32)
  g = {k: t(item[k]) for k in ("means", "quats", "scales", "opac")}
  H, W = hw
  imp = torch.zeros(len(g["means"]), dtype=torch.float64, device=device)
  asum, rel = 0.0, 0.0
  for vm, K in zip(t(item["vms"]), t(item["Ks"])):
    I, a = gs_fill.blend_weight(g, vm, K, W, H)
    imp += I
    asum += a
    rel = max(rel, abs(float(I.sum()) - a) / max(a, 1e-9))
  return imp.cpu().numpy(), asum, rel


@hydra.main(version_base=None, config_path="conf", config_name="compute_importance")
def main(cfg: DictConfig) -> None:
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
  grids = os.path.abspath(str(cfg.grids))
  index, src, _ = grid_io.read_packed_index(grids)
  source_h5 = str(cfg.source_h5 or src)
  out = os.path.abspath(str(cfg.out))
  if os.path.exists(out):
    raise SystemExit(f"{out} exists (delete it by hand to compute again)")
  rows = sorted(index)
  if cfg.limit is not None:
    rows = rows[:int(cfg.limit)]
  frac = float(cfg.prune_frac)
  ds = GridCams([index[r] for r in rows], source_h5)
  device = torch.device(cfg.device)
  loader = DataLoader(ds, batch_size=None, num_workers=int(cfg.num_workers), prefetch_factor=4 if int(cfg.num_workers) else None)
  stamp = gs_fill.importance_stamp(grids)
  res = {"count": [], "bits": [], "isum": [], "asum": [], "dead": []}
  maxrel, t0 = 0.0, time.perf_counter()
  for i, item in enumerate(loader):
    assert item["row"] == rows[i]
    imp, asum, rel = importance(item, ds.hw, device)
    low = gs_fill.low_importance(imp, frac)
    res["count"].append(len(imp))
    res["bits"].append(np.packbits(low))
    res["isum"].append(float(imp.sum()))
    res["asum"].append(asum)
    res["dead"].append(int((item["opac"] < 0.01).sum()))
    maxrel = max(maxrel, rel)
    if (i + 1) % int(cfg.log_every) == 0 or i + 1 == len(rows):
      el = time.perf_counter() - t0
      log.info("  %d / %d grids, %.2f s/grid, eta %.0f min, max identity rel err %.1e", i + 1, len(rows), el / (i + 1),
               el / (i + 1) * (len(rows) - i - 1) / 60, maxrel)
  if cfg.limit is not None:
    log.info("limit=%s: timing only, nothing written (%.2f s/grid)", cfg.limit, (time.perf_counter() - t0) / len(rows))
    return
  if maxrel > float(cfg.max_rel_err):
    raise SystemExit(f"identity check failed: max |sum I - alpha sum| / alpha sum = {maxrel:.2e} > {cfg.max_rel_err}")
  if gs_fill.importance_stamp(grids).tolist() != stamp.tolist():
    raise SystemExit(f"{grids} changed while it was read")
  offsets = np.concatenate([[0], np.cumsum([len(b) for b in res["bits"]])]).astype(np.int64)
  tmp = out + ".tmp"
  os.makedirs(os.path.dirname(out), exist_ok=True)
  with h5py.File(tmp, "w") as f:
    f.create_dataset("rows", data=np.array(rows, np.int64))
    f.create_dataset("count", data=np.array(res["count"], np.int64))
    f.create_dataset("offsets", data=offsets)
    f.create_dataset("low_bits", data=np.concatenate(res["bits"]).astype(np.uint8))
    f.create_dataset("importance_sum", data=np.array(res["isum"]))
    f.create_dataset("alpha_sum", data=np.array(res["asum"]))
    f.create_dataset("dead", data=np.array(res["dead"], np.int64))
    f.attrs.update({"layout": gs_fill.IMPORTANCE_LAYOUT, "grids_path": grids, "grids_stamp": stamp, "source_h5": source_h5,
                    "prune_frac": frac, "views": "anchor + 0, 5, ..., 40 (local view numbers of the mesh)",
                    "max_identity_rel_err": maxrel})
  # verify: reopen, every grid's count = the grid's N (from its layer offsets), the bit ranges cover the counts
  with h5py.File(tmp, "r") as f:
    assert f["rows"][()].tolist() == sorted(index), "not every grid of the grids file"
    cnt, off = f["count"][()], f["offsets"][()]
    assert (off[1:] - off[:-1] == (cnt + 7) // 8).all() and off[-1] == len(f["low_bits"])
    for r, n in zip(rows, cnt):
      with grid_io._open(index[r]) as g:
        assert int(g["layer_offsets"][-1]) == int(n), (r, n)
    lows = [int(np.unpackbits(f["low_bits"][off[i]:off[i + 1]], count=int(cnt[i])).sum()) for i in range(len(cnt))]
    assert all(lo == int(round(n * frac)) for lo, n in zip(lows, cnt))
  os.replace(tmp, out)
  log.info("wrote %s: %d grids, %d Gaussians, max identity rel err %.1e, %.0f s", out, len(rows), int(offsets[-1]) * 8, maxrel,
           time.perf_counter() - t0)
  log.info("IMPORTANCE_OK")


if __name__ == "__main__":
  main()
