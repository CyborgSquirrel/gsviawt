#!/usr/bin/env python3
"""Render-exact slot sort of a shard's fitted grids (slot_sort.py: "b_ms r=3" multi-scale sort or "(d) min distance") into a NEW
packed grids file; the input file is only read. The slot-reassignment study's recipe (bla/slot_reassign/ms/README.md), for every
grid of the shard instead of the study's view-0 grids.

Per grid (mesh M, view V): its source view read as the training reads it (gs_dataset._build_item at depth_size), the study's
inputs (slot_sort.SlotInputs: encode_grid rows, rot keep, scale floor 0.1 px), the sort (seed [seed, shard_id, M, V, variant
code]), the permuted grid = the five fields' rows permuted (means unchanged: the offset is re-anchored by encode_grid), all attrs
of the input grid + attr slot_sort (json). Resumable per view. The permutation is kept in _sort/<name>.npz (g[slot] = the input
row now there), the sort's log in _sort/<name>.json.

Modes (one Hydra entry point):
  sort   the grids of this worker's meshes (sorted meshes [worker::num_workers]) -> <out_dir>/grids_sparse/<name>.h5
  pack   all grids present -> grid_io.pack_dir -> <out_dir>/grids.h5 (verified bit-identical), sort_summary.json, staging deleted
  check  n_check grids re-read from both packed files: rows == input rows permuted (bit for bit), the encoded x0 rows (rot keep)
         equal but the offset, the decoded means (slot anchor + offset) within float32 rounding, held-out renders of the raw and
         the decoded grids vs the input's (max |pixel difference|, PSNR) -> <out_dir>/check.json; CHECK_FAILED raises

    python reassign_grids.py grids=<shard>/anchored_wd0.3_rbg/grids.h5 source_h5=<render.h5> variant=b_ms r=3 \
        out_dir=<shard>/anchored_wd0.3_rbg_bms3 shard_id=4 [worker=0 num_workers=1] [mode=pack|check]
"""

import json
import logging
import os
import shutil
import time

import h5py
import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

import grid_io
import slot_sort as ss

log = logging.getLogger(__name__)

VARIANT_CODE = {"stored": 0, "d": 3, "b_ms": 5}   # (the study's ARRS_ALL index of d / b_ms_r3, a seed component)


def read_names(grids):
  with h5py.File(grids, "r") as f:
    return dict(zip(f["rows"][()].tolist(), f["names"].asstr()[()].tolist()))


def load_source(f, source_h5, row, mesh, cfg):
  import gs_dataset
  item = gs_dataset._build_item(f, source_h5, row, [], int(cfg.num_layers), int(mesh), depth_size=cfg.depth_size, target_depth=False)
  return item["source"]


def sort_one(cfg, f, ref, name, mesh, view, out):
  import smooth_finetune as sf
  t0 = time.perf_counter()
  g0 = grid_io.read_grid(ref)
  src = grid_io.packed_file(ref.path)[ref.group]
  if int(g0.attrs["mesh_index"]) != mesh or int(g0.attrs["primary_view_in_mesh"]) != view:
    raise RuntimeError(f"{name}: attrs mesh {g0.attrs['mesh_index']} view {g0.attrs['primary_view_in_mesh']} != {mesh} {view}")
  source = load_source(f, cfg.source_h5, ref.row, mesh, cfg)
  if not np.array_equal(source["hit"].numpy(), g0.valid):
    raise RuntimeError(f"{name}: grid slots != the source view's depth-peel hits")
  d = ss.SlotInputs(g0, source)
  t_load = time.perf_counter() - t0
  seed = [int(cfg.seed), int(cfg.shard_id), int(mesh), int(view), VARIANT_CODE[cfg.variant]]
  g, info = ss.sort_grid(d, cfg.variant, r=int(cfg.r), lam=float(cfg.lam), scales=tuple(int(s) for s in cfg.scales), seed=seed,
                         dev=cfg.device)
  rows = ss.permuted_rows(g0.rows, g)
  record = {"variant": cfg.variant, "r": int(cfg.r) if cfg.variant == "b_ms" else None,
            "lam": float(cfg.lam) if cfg.variant == "b_ms" else None,
            "scales": list(cfg.scales) if cfg.variant == "b_ms" else None, "seed": seed, "encoding": ss.ENC, "KZ": ss.KZ,
            "E0": info["E0"], "E": info["E"], "moved": info["moved"], "source_grids": ref.path, "code": cfg.code_tag}
  pp = os.path.join(out, "_sort", name[:-3] + ".npz")
  np.savez_compressed(pp + ".tmp.npz", g=g.astype(np.int32))
  os.replace(pp + ".tmp.npz", pp)          # (before the grid: a view counts as done when its grid exists)
  sf.write_grid(os.path.join(out, "grids_sparse", name), src, rows, {"slot_sort": json.dumps(record)})
  info.update({"name": name, "row": ref.row, "mesh": mesh, "view": view, "N": d.N, "sec_load": t_load,
               "sec_total": time.perf_counter() - t0})
  tmp = os.path.join(out, "_sort", name[:-3] + ".json.tmp")
  with open(tmp, "w") as fj:
    json.dump(info, fj, default=float)
  os.replace(tmp, tmp[:-4])
  return info


def run_sort(cfg):
  import anchored_3dgs as an
  import smooth_finetune as sf
  index, _, _ = grid_io.read_packed_index(cfg.grids)
  names = read_names(cfg.grids)
  out = os.path.abspath(cfg.out_dir)
  for sub in ("grids_sparse", "_sort"):
    os.makedirs(os.path.join(out, sub), exist_ok=True)
  mesh_index = sf.mesh_of_rows(cfg.source_h5)
  meshes = sorted({int(mesh_index[r]) for r in index})
  if cfg.meshes is not None:
    meshes = [m for m in meshes if m in set(int(x) for x in cfg.meshes)]
  mine = meshes[int(cfg.worker)::int(cfg.num_workers)]
  views = None if cfg.views is None else set(int(v) for v in cfg.views)
  deadline = float(cfg.deadline) - float(cfg.margin_s) if cfg.deadline else float("inf")
  log.info("worker %d/%d: %d of %d meshes, %d grids in %s; variant %s r %s", cfg.worker, cfg.num_workers, len(mine), len(meshes),
           len(index), cfg.grids, cfg.variant, cfg.r)
  done, t_start = 0, time.perf_counter()
  with h5py.File(cfg.source_h5, "r") as f:
    for m in mine:
      rows = an.mesh_rows(cfg.source_h5, m)
      todo = [(v, r) for v, r in enumerate(rows) if r in index and (views is None or v in views)
              and not os.path.exists(os.path.join(out, "grids_sparse", names[r]))]
      for v, r in todo:
        if time.time() > deadline:
          log.info("STOPPED_FOR_TIME in mesh %d", m)
          return
        info = sort_one(cfg, f, index[r], names[r], m, v, out)
        done += 1
        el = time.perf_counter() - t_start
        log.info("%s N=%d E %.4g -> %.4g moved %.3f sort %.2f s load %.2f s; worker %d grids, %.2f s/grid, %.0f grids/h", names[r],
                 info["N"], info["E0"] or 0, info["E"] or 0, info["moved"], info["sec"], info["sec_load"], done, el / done,
                 3600 * done / el)
  log.info("WORKER_DONE %d grids, %.0f s", done, time.perf_counter() - t_start)


def selected(cfg, index):
  """the input rows this run covers: every row of the grids file, or those of cfg.meshes / cfg.views (a subset run)."""
  if cfg.meshes is None and cfg.views is None:
    return dict(index)
  import smooth_finetune as sf
  mesh_index = sf.mesh_of_rows(cfg.source_h5)
  meshes = None if cfg.meshes is None else set(int(x) for x in cfg.meshes)
  views = None if cfg.views is None else set(int(x) for x in cfg.views)
  seen, view_of = {}, {}
  for r in range(len(mesh_index)):            # view v of mesh m = its v-th row (an.mesh_rows' order)
    m = int(mesh_index[r])
    view_of[r] = seen.get(m, 0)
    seen[m] = view_of[r] + 1
  return {r: ref for r, ref in index.items() if (meshes is None or int(mesh_index[r]) in meshes)
          and (views is None or view_of[r] in views)}


def summarize(out, index, names):
  infos = [json.load(open(os.path.join(out, "_sort", names[r][:-3] + ".json"))) for r in sorted(index)]
  mean = lambda k: float(np.mean([i[k] for i in infos if i.get(k) is not None])) if any(i.get(k) is not None for i in infos) else None
  ratio = [i["E"] / i["E0"] for i in infos if i.get("E0")]
  return {"n": len(infos), "moved_mean": mean("moved"), "sec_sort_mean": mean("sec"), "sec_load_mean": mean("sec_load"),
          "sec_total_mean": mean("sec_total"), "E_over_E0_median": float(np.median(ratio)) if ratio else None,
          "N_mean": mean("N")}


def run_pack(cfg):
  index, _, _ = grid_io.read_packed_index(cfg.grids)
  index = selected(cfg, index)
  names = {r: n for r, n in read_names(cfg.grids).items() if r in index}
  out = os.path.abspath(cfg.out_dir)
  packed = os.path.join(out, "grids.h5")
  staging = os.path.join(out, "grids_sparse")
  if not os.path.exists(packed):
    missing = [names[r] for r in index if not os.path.exists(os.path.join(staging, names[r]))]
    if missing:
      raise SystemExit(f"{len(missing)} of {len(index)} grids not sorted yet, e.g. {missing[:3]}")
    for p in os.listdir(staging):
      if p.endswith(".tmp"):
        os.remove(os.path.join(staging, p))
    t = time.perf_counter()
    r = grid_io.pack_dir(staging, packed, progress=lambda i, n: (i % 500 == 0 or i == n) and log.info("  packed %d / %d", i, n))
    log.info("packed %d grids -> %s, %.2f GB, %.0f s, %d not contiguous", r["n_grids"], packed, r["bytes"] / 1e9,
             time.perf_counter() - t, len(r["overlapping"]))
  idx2, _, _ = grid_io.read_packed_index(packed)
  if sorted(idx2) != sorted(index) or read_names(packed) != names:
    raise SystemExit(f"{packed}: rows / names differ from {cfg.grids}")
  summ = summarize(out, index, names)
  with open(os.path.join(out, "sort_summary.json"), "w") as f:
    json.dump(summ, f, indent=1)
  log.info("summary: %s", json.dumps(summ))
  if cfg.delete_staging and os.path.isdir(staging):
    shutil.rmtree(staging)
    log.info("deleted the staging dir %s", staging)
  log.info("PACK_DONE")


def _world(means_cam, pose_gl):
  from cameras import OPENGL_TO_OPENCV
  c2w = np.asarray(pose_gl, np.float64) @ OPENGL_TO_OPENCV
  return (np.asarray(means_cam, np.float64) @ c2w[:3, :3].T + c2w[:3, 3]).astype(np.float32)


def run_check(cfg):
  """render-exactness of the packed sorted grids against the input grids (n_check grids)."""
  import anchored_3dgs as an
  import gs_diffusion as gd
  import smooth_finetune as sf
  device = torch.device(cfg.device)
  out = os.path.abspath(cfg.out_dir)
  idx0, _, _ = grid_io.read_packed_index(cfg.grids)
  idx1, _, _ = grid_io.read_packed_index(cfg.check_grids or os.path.join(out, "grids.h5"))
  names = read_names(cfg.grids)
  mesh_index = sf.mesh_of_rows(cfg.source_h5)
  rng = np.random.default_rng([int(cfg.shard_id), 778])
  pick = sorted(rng.choice(sorted(idx1), size=min(int(cfg.n_check), len(idx1)), replace=False).tolist())
  held = [int(x) for x in cfg.held_views]
  res, bad = [], []
  with h5py.File(cfg.source_h5, "r") as f:
    for r in pick:
      m = int(mesh_index[r])
      rows = an.mesh_rows(cfg.source_h5, m)
      v = rows.index(r)
      views, _, held_cams, _ = sf.load_mesh(cfg.source_h5, rows, [v], held, device)
      g0, g1 = grid_io.read_grid(idx0[r]), grid_io.read_grid(idx1[r])
      g = np.load(os.path.join(out, "_sort", names[r][:-3] + ".npz"))["g"].astype(np.int64)
      e = {"row": r, "mesh": m, "view": v, "N": len(g), "moved": float((g != np.arange(len(g))).mean())}
      e["rows_permuted_exact"] = bool(np.array_equal(g0.valid, g1.valid) and all(np.array_equal(a, b) for a, b in zip(g0.idx, g1.idx))
                                      and all(np.array_equal(g1.rows[k], g0.rows[k][g]) for k in grid_io.FIELD_NAMES))
      source = load_source(f, cfg.source_h5, r, m, cfg)
      x0 = gd.encode_grid(g0, source, rows=True, **ss.ENC)
      x1 = gd.encode_grid(g1, source, rows=True, **ss.ENC)
      off = gd.OFFSET
      keep = np.ones(x0.shape[1], bool); keep[off] = False
      e["x0_non_offset_exact"] = bool(np.array_equal(x1[:, keep], x0[g][:, keep]))
      li, yi, xi = g0.idx
      anc = source["xyz_cam"].numpy()[li, yi, xi]
      fp = anc[:, 2].astype(np.float64) / float(source["K_depth"][0, 0])
      mc0, mc1 = anc + x0[:, off], anc + x1[:, off]          # the decoded camera-frame means (float32, as a decode)
      e["decoded_mean_err_fp"] = float((np.abs(mc1.astype(np.float64) - mc0[g]).max(1) / fp[g]).max())
      ps = {}
      for tag, gr, mc in (("orig", g0, mc0), ("sorted", g1, mc1)):
        for form in ("raw", "decoded"):
          rws = dict(gr.rows)
          if form == "decoded":
            rws["gaussian_means"] = _world(mc, source["pose_gl"].numpy())
          geo = sf.view_geo(views[v], gr, cfg.k_surf, device)
          with torch.no_grad():
            p = an.flat_render_params(sf.from_grid(rws, geo.anchor, device))
            ps[(tag, form)] = [held_cams.render(p, i)[0].clamp(0, 1) for i in range(len(held_cams))]
      for form in ("raw", "decoded"):
        dif = max(float((a - b).abs().max()) for a, b in zip(ps[("orig", form)], ps[("sorted", form)]))
        psnr = lambda imgs: float(np.mean([float(-10 * torch.log10((im - held_cams.gt[i]).pow(2).mean())) for i, im in enumerate(imgs)]))
        e[f"render_{form}_max_abs_diff"] = dif
        e[f"render_{form}_mean_abs_diff"] = float(np.mean([float((a - b).abs().mean()) for a, b in zip(ps[("orig", form)],
                                                                                                   ps[("sorted", form)])]))
        e[f"psnr_{form}"] = [psnr(ps[("orig", form)]), psnr(ps[("sorted", form)])]
      ok = (e["rows_permuted_exact"] and e["x0_non_offset_exact"] and e["decoded_mean_err_fp"] <= float(cfg.mean_tol_fp)
            and all(e[f"render_{f}_max_abs_diff"] <= float(cfg.render_tol) and e[f"render_{f}_mean_abs_diff"] <=
                    float(cfg.render_mean_tol) and abs(e[f"psnr_{f}"][1] - e[f"psnr_{f}"][0]) <=
                    float(cfg.psnr_tol_db) for f in ("raw", "decoded")))
      e["ok"] = bool(ok)
      res.append(e)
      if not ok:
        bad.append(r)
      log.info("row %d (mesh %d view %d) N=%d moved %.3f: rows exact %s, x0 exact %s, decoded mean err %.2g fp, render max |diff| "
               "raw %.2g decoded %.2g (mean %.2g / %.2g), held PSNR orig %.4f sorted %.4f (decoded %.4f / %.4f) %s", r, m, v, e["N"], e["moved"],
               e["rows_permuted_exact"], e["x0_non_offset_exact"], e["decoded_mean_err_fp"], e["render_raw_max_abs_diff"],
               e["render_decoded_max_abs_diff"], e["render_raw_mean_abs_diff"], e["render_decoded_mean_abs_diff"], *e["psnr_raw"], *e["psnr_decoded"], "OK" if ok else "FAILED")
  with open(os.path.join(out, "check.json"), "w") as fj:
    json.dump({"grids": res, "n": len(res), "failed": bad, "render_tol": float(cfg.render_tol), "render_mean_tol": float(cfg.render_mean_tol), "psnr_tol_db": float(cfg.psnr_tol_db), "mean_tol_fp": float(cfg.mean_tol_fp)},
              fj, indent=1)
  if bad:
    raise RuntimeError(f"CHECK_FAILED rows {bad}")
  log.info("CHECK_OK %d grids", len(res))


@hydra.main(version_base=None, config_path="conf", config_name="reassign_grids")
def main(cfg: DictConfig) -> None:
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
  os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
  torch.set_num_threads(int(cfg.threads))
  torch.set_grad_enabled(False)
  if cfg.variant not in VARIANT_CODE:
    raise SystemExit(f"variant must be one of {sorted(VARIANT_CODE)}, got {cfg.variant!r}")
  log.info("config: %s", json.dumps(OmegaConf.to_container(cfg)))
  {"sort": run_sort, "pack": run_pack, "check": run_check}[str(cfg.mode)](cfg)


if __name__ == "__main__":
  main()
