#!/usr/bin/env python3
"""Train a point-cloud-anchored 3D Gaussian Splatting prediction model on
cached World Tracing decoder tokens.

Input is a wt_features.py output h5 (the (layers, patches, dim) token volume
World Tracing's decoder produced for one view, from a noised GT layered
point cloud). A per-patch linear layer (gs_decoder.PatchGaussianHead)
maps each token to per-pixel per-layer Gaussian appearance/shape parameters
(opacity, scale, rotation, SH color), with the same activations/init as the
Flash3D-style decoder this script used to train. Gaussian positions are
anchored to the source view's own depth-peel point cloud (see gs_dataset.py's
dense_unproject_camera); with model.predict_mean_offset the head also
predicts a residual offset on top of that anchor (see flatten_gaussians).

data.item picks the rows of the features h5 the datasets hold (one row, a
list of rows, or null for all of them; gs_dataset.WTFeatureDataset), split
into train/val by data.mesh_split / data.view_split. With model/backbone set
(data.input=image) the head's input is the source image instead of cached
features, and with diffusion.enabled the model is gs_diffusion.py's
diffusion model over fitted layered 3DGS grids.

Training objective (Flash3D's cross-view photometric setup): decode the
source view's Gaussians, render them into the source view itself
(self-reconstruction) plus other views of the same mesh, and supervise with
L1 + D-SSIM against the real renders. Rendering uses gsplat, with all
geometry kept in the source camera's own frame (see
gs_dataset.relative_viewmats) -- no world coordinates involved.

Usage:
    docker exec -w /app gsviawt-app-gpu-1 /home/user/venv/bin/python train_gs.py \\
        data.features_h5=/app/bla/porsche_250views.wt_features.5views10seeds.h5 \\
        data.item=0 trainer.max_epochs=1000

    # Resume from an earlier run's checkpoint (model/optimizer/scheduler +
    # epoch/step state; continues into a fresh output_dir):
    docker exec -w /app gsviawt-app-gpu-1 /home/user/venv/bin/python train_gs.py \\
        ckpt_path=/app/outputs/3dgs-model-2026-09-01_12-00-00/final.ckpt

gsplat JIT-compiles CUDA kernels on first import; the CUDA toolchain
it needs is set up at the image level (see Dockerfile).
"""

import contextlib as ctl
import functools as ft
import json
import logging
import math
import os
import random
import time
import sys
import typing

import gsplat
import h5py
import hydra
import lightning.pytorch as pl
import numpy as np
import polars
import torch
import torch.nn as nn
import torch.utils.checkpoint
from einops import pack, rearrange
from omegaconf import DictConfig, OmegaConf, open_dict
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler

import wandb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E402
from gs_dataset import (OPENGL_TO_OPENCV, WTFeatureDataset, _EmptyDataset,  # noqa: E402
                        render_catalog, rotate_quats_wxyz, sample_matching_sources)
from gs_decoder import PatchGaussianHead  # noqa: E402
import gs_diffusion  # noqa: E402
import gs_fill  # noqa: E402
import gs_pointdrop  # noqa: E402
from module import (DSSIMLoss, Events, ProgressWandbLogger, SameDirCheckpointIO, TrainClock, _completed_steps,  # noqa: E402
                    make_scheduler, needs_clock)
from util import collate_with_batch_size, pipe, set_mode, timed  # noqa: E402

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def premultiplied(views, idx):
  """The GT colour of views idx premultiplied by its alpha (B, V, 3, H, W), i.e. over black like a gsplat render. The render h5
  stores STRAIGHT alpha (rgb is the surface colour even where alpha ~ 0), so the raw views["rgb"] is NOT comparable with a render;
  views["rgb"][:, 0] stays straight as the encoder's input image."""
  return views["rgb"][:, idx] * views["alpha"][:, idx]


def image_quality(pred_rgb, gt_rgb, gt_alpha):
  """Per view (B, V), in fp32 and without a graph: psnr, fg_psnr (over the target silhouette, gt_alpha > 0.5; 100 dB for a view
  without one) and bg_l1 (the L1 outside it) -- eval_diffusion.metrics' definitions. pred_rgb / gt_rgb (B, V, 3, H, W), gt_alpha
  (B, V, [1,] H, W)."""
  with torch.no_grad(), torch.autocast(device_type=pred_rgb.device.type, enabled=False):
    diff = pred_rgb.detach().float() - gt_rgb.float()
    sq, ab = diff.square().mean(2), diff.abs().mean(2)                                 # (B, V, H, W)
    fg = (gt_alpha.float().reshape(sq.shape) > 0.5).float()
    nf, nb = fg.flatten(2).sum(2).clamp_min(1), (1 - fg).flatten(2).sum(2).clamp_min(1)
    return {
      "psnr": -10 * torch.log10(sq.flatten(2).mean(2).clamp_min(1e-10)),
      "fg_psnr": -10 * torch.log10(((sq * fg).flatten(2).sum(2) / nf).clamp_min(1e-10)),
      "bg_l1": (ab * (1 - fg)).flatten(2).sum(2) / nb,
    }


def x0_encoding(cfg):
  """cfg.diffusion.scale_encoding, completed with the defaults of a config without it (sort off, no floor: runs before it existed)."""
  enc = OmegaConf.select(cfg, "diffusion.scale_encoding", default=None)
  return gs_diffusion.normalize_encoding(OmegaConf.to_container(enc) if enc is not None else None)


def dead_slots(cfg):
  """cfg.diffusion.dead_slots, completed with the defaults (a config without it: off)."""
  d = OmegaConf.select(cfg, "diffusion.dead_slots", default=None)
  return gs_diffusion.normalize_dead_slots(OmegaConf.to_container(d) if d is not None else None)


def x0_fill(cfg):
  """cfg.diffusion.fill, completed with the defaults (a config without it: off)."""
  f = OmegaConf.select(cfg, "diffusion.fill", default=None)
  return gs_fill.normalize_fill(OmegaConf.to_container(f) if f is not None else None)


def fill_batch(batch, device, nohit, method="pushpull", align=True, mix_alpha=0.5, freed_opacity="off", off=gs_fill.OFF_LOGIT):
  """diffusion.fill on the device: a batch whose items the loader left unfilled ("fill_pending": GridTargetDataset with
  fill_in_loader False) gets its x0_raw filled here (gs_fill.fill_x0 of each volume, on the half-precision x0 the loader ships ->
  float32) from its hit mask and "fill_free" masks; those two keys are removed. Any other batch: unchanged. All volumes' maps go
  into one fill_x0 call: method nearest / mix (every map is filled on its own: the per-volume result); method pushpull with
  groups=L (the mean axes and sign alignment per volume, as its own call makes them; the push-pull batched): the per-volume
  result bit for bit; const: nothing to fill. align: gs_fill.quat_align. freed_opacity: diffusion.fill.freed_opacity (fill_x0's).
  off: gs_fill.off_value."""
  if "fill_pending" not in batch:
    return batch
  batch.pop("fill_pending")
  free = batch.pop("fill_free", None)
  hit = batch["source"]["hit"]
  x0 = batch["x0_raw"].to(device)
  b, c, l, h, w = x0.shape
  flat = lambda m: m.to(device).reshape(b * l, h, w)
  out = gs_fill.fill_x0(x0.transpose(0, 1).reshape(c, b * l, h, w), flat(hit), None if free is None else flat(free), nohit,
                        method=method, align=align, mix_alpha=mix_alpha, freed_opacity=freed_opacity, off=off,
                        groups=l if method == "pushpull" else None)
  batch["x0_raw"] = out.reshape(c, b, l, h, w).transpose(0, 1).contiguous()
  return batch


def point_drop_cfg(cfg):
  """cfg.diffusion.point_drop, completed with the defaults (a config without it: off)."""
  d = OmegaConf.select(cfg, "diffusion.point_drop", default=None)
  return gs_pointdrop.normalize_point_drop(OmegaConf.to_container(d) if d is not None else None)


def fill_args(cfg):
  """fill_batch's arguments after (batch, device) for this config's diffusion.fill and encoding."""
  f = x0_fill(cfg)
  return f["nohit"], f["method"], gs_fill.quat_align(x0_encoding(cfg)), f["mix_alpha"]


def fill_on_device(dm):
  """diffusion.fill: the loaders Lightning trains / validates with (GSDataModule's) leave the fill to the device
  (GSLightningModule.on_after_batch_transfer: the loader can't push-pull ~15 grids/s). It sets fill_in_loader False on the
  datamodule's own train / val dataset objects, so the previews, which read those same objects directly (_preview_datasets),
  get UNFILLED x0_raw (with "fill_pending") once a loader was made -- harmless as long as they only sample from (image, hit) and
  never render x0_raw (the diffusion previews do not); eval_diffusion's datasets fill themselves (no loader is made)."""
  for ds in [getattr(dm, "train_ds", None), *(getattr(dm, "val_datasets", None) or {}).values()]:
    if isinstance(ds, gs_diffusion.GridTargetDataset):
      ds.fill_in_loader = False


class PairedRandomSampler(RandomSampler):
  """The shuffle of a validation loader with worker processes: RandomSampler's order from `generator`, after one int64 drawn from
  that generator first -- the draw a DataLoader's iterator makes from its generator for the base seed. A loader in the main
  process (num_workers 0) makes it at every validation (a new iterator each time); one that keeps its workers (persistent) makes it
  only once, from its own generator. With this sampler the generator sees the same draws in the same order either way, so after
  the same reseed_validation(k) both score the same volumes in the same order (paired with every run so far)."""

  def __iter__(self):
    torch.empty((), dtype=torch.int64).random_(generator=self.generator)
    yield from super().__iter__()


def val_num_workers(cfg):
  """The worker processes of each validation set's loader (persistent): val_loader.num_workers, at most loader.num_workers (a run /
  an eval with loader.num_workers 0: 0, the main process as before)."""
  n = OmegaConf.select(cfg, "val_loader.num_workers", default=0)
  return max(0, min(int(n or 0), int(OmegaConf.select(cfg, "loader.num_workers", default=0) or 0)))


RNG_STATE_KEY = "rng_state"   # the checkpoint's global random states (GSLightningModule.on_save_checkpoint)


def rng_state():
  """The process's global random states -- torch's CPU generator, every CUDA device's, numpy's legacy one, Python's `random` -- as
  tensors and numbers (a checkpoint entry torch.load reads with weights_only too)."""
  _, keys, pos, has_gauss, gauss = np.random.get_state()
  version, mt, py_gauss = random.getstate()
  return {"torch": torch.get_rng_state(),
          "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
          "numpy": {"keys": torch.from_numpy(np.asarray(keys, np.int64)), "pos": int(pos), "has_gauss": int(has_gauss),
                    "cached_gaussian": float(gauss)},
          "python": {"version": int(version), "state": torch.tensor(mt, dtype=torch.int64), "gauss": py_gauss}}


def set_rng_state(state):
  """Restores rng_state()'s states (CUDA: the devices both have; the others' stay as they are)."""
  torch.set_rng_state(state["torch"])
  cuda = list(state.get("cuda") or [])
  if cuda and torch.cuda.is_available():
    for i in range(min(len(cuda), torch.cuda.device_count())):
      torch.cuda.set_rng_state(cuda[i], i)
  n = state["numpy"]
  np.random.set_state(("MT19937", n["keys"].numpy().astype(np.uint32), int(n["pos"]), int(n["has_gauss"]), float(n["cached_gaussian"])))
  p = state["python"]
  random.setstate((int(p["version"]), tuple(int(v) for v in p["state"].tolist()), p["gauss"]))


def resume_seed(seed, global_step):
  """The seed a resume from a checkpoint without RNG state reseeds torch / numpy / random with: a function of the run's torch seed
  (torch_seed) and the checkpoint's global step -- a new stream for every resumed step, never the first segment's (which started
  from torch.manual_seed(seed) itself)."""
  return int(np.random.SeedSequence([int(seed) & 0xFFFFFFFF, int(global_step), 0x726E67]).generate_state(1)[0])


def reseed_all(seed):
  torch.manual_seed(seed)   # (also every CUDA device's)
  np.random.seed(seed)
  random.seed(seed)


def restore_rng(cfg, checkpoint):
  """A resumed run's global random states (GSLightningModule.on_load_checkpoint: before Lightning builds the training iterator, whose
  sampler permutation and workers' base seed come from torch's global generator): the checkpoint's own (rng_state), or for a
  checkpoint written before they were saved, torch / numpy / random reseeded from (torch_seed, its global_step) with a warning --
  never the first segment's streams again (main() seeds torch with torch_seed alone, so without this a resume replays segment 1's
  data order, targets, timesteps and noise). A dict without "global_step" (not a Lightning training checkpoint): nothing."""
  state = checkpoint.get(RNG_STATE_KEY)
  if state is not None:
    set_rng_state(state)
    log.info("resume: the checkpoint's random states restored (torch, %d CUDA, numpy, random)", len(state.get("cuda") or []))
    return
  if "global_step" not in checkpoint:
    return
  seed = resume_seed(torch_seed(cfg), checkpoint["global_step"])
  reseed_all(seed)
  log.warning("resume: the checkpoint has no random states (written before they were saved): torch / numpy / random reseeded "
              "with %d = f(torch_seed %d, global_step %d) -- a fresh stream, not the first segment's draws again", seed,
              torch_seed(cfg), int(checkpoint["global_step"]))


def dead_kw(cfg, batch, device):
  """GSDiffusionModel.training_loss's dead= of diffusion.dead_slots unoccupied ({} when off: the call exactly as before)."""
  if gs_diffusion.dead_threshold(dead_slots(cfg)) is None:
    return {}
  if "dead" not in batch:
    raise RuntimeError("diffusion.dead_slots unoccupied: the batch has no 'dead' mask (GridTargetDataset(dead_opacity=...))")
  return {"dead": batch["dead"].to(device)}


def prune_dead(cfg, batch, gauss):
  """The decoded Gaussians with the dead slots' opacity 0 (diffusion.dead_slots unoccupied: the training's rendering loss renders
  the prediction as pruned -- the pruning study: opacity < 0.01 removed at 0.00 dB held-out PSNR); off: gauss itself."""
  if gs_diffusion.dead_threshold(dead_slots(cfg)) is None:
    return gauss
  kw = dead_kw(cfg, batch, gauss["opacity"].device)
  live = (~kw["dead"])[:, :, None].to(gauss["opacity"].dtype)                       # (B, L, 1, H, W)
  return {**gauss, "opacity": gauss["opacity"] * live}


SPEEDUP_DEFAULTS = gs_diffusion.SPEEDUP_DEFAULTS   # = conf/speedups/all.yaml: a config without the group gets all seven on
speedup = gs_diffusion.speedup                     # cfg.speedups.<name>, SPEEDUP_DEFAULTS without the key


def diffusion_enabled(cfg):
  """cfg.diffusion.enabled; configs without the block (older ones) are not diffusion runs."""
  return bool(OmegaConf.select(cfg, "diffusion.enabled", default=False))


def probe_config(cfg):
  """cfg.diffusion.probe (the x_t reliance probe of the validations, GSDiffusionModel.xt_probe) when it is enabled, else None. A
  config without the key (a run from before the probe) has it off: its validations, logged keys and cost stay as they were."""
  p = OmegaConf.select(cfg, "diffusion.probe", default=None)
  return p if p is not None and bool(p.get("enabled", False)) else None


CATALOG_ROW = "__catalog_row"   # the row-index column catalog_transform's expression must keep


def check_corrector_state(model, state_dict, what):
  """A diffusion.corrector model must not be loaded from a state_dict without the corrector's weights (a checkpoint trained without
  it: the corrector would silently stay at its init), nor a model without it from one with them. state_dict: the Lightning module's
  (keys model.*)."""
  has = any(k.startswith("model.corrector.") for k in state_dict)
  want = bool(getattr(model, "has_corrector", False))
  if want and not has:
    raise SystemExit(f"{what} has no corrector weights (model.corrector.*): it was trained without diffusion.corrector; this "
                     "config has diffusion.corrector.enabled=true")
  if has and not want:
    raise SystemExit(f"{what} has corrector weights (model.corrector.*), this config has no diffusion.corrector: use the run's "
                     "own config (diffusion.corrector.enabled=true)")


def check_opacity_in_state(model, state_dict, what):
  """A diffusion.split_branches model must not be loaded from a state_dict of another split_branches.opacity_in (the parameters
  have the same shapes: the load itself would go through, with heads that mean other things). The opacity_in of a state_dict: its
  buffer <head>.opacity_in_mask (none: the default, every opacity branch). state_dict: the Lightning module's (keys model.*)."""
  for name in ("head", "corrector"):
    head = getattr(model, name, None) if name in getattr(model, "_modules", {}) else None
    if not isinstance(head, gs_diffusion.SplitBranchHead):
      continue
    mask = state_dict.get(f"model.{name}.opacity_in_mask")
    saved = gs_diffusion.SPLIT_OPACITY_BRANCHES if mask is None else tuple(
      n for n, m in zip(gs_diffusion.SPLIT_OPACITY_BRANCHES, mask.tolist()) if m)
    if saved != head.opacity_in:
      raise SystemExit(f"{what} was trained with diffusion.split_branches.opacity_in={list(saved)}, this config has "
                       f"{list(head.opacity_in)}: use the run's own config")


def catalog_transform_keys(df, expr):
  """The (mesh_id, view_idx) keys of the catalogue rows data.catalog_transform keeps: `expr` is a Python expression evaluated with
  `df` (the catalogue dataframe, plus a row-index column CATALOG_ROW) and `pl` (polars) in scope, which must return a DataFrame of
  some of df's rows (still carrying CATALOG_ROW), e.g. 'df.filter(pl.col("mesh_id") == 13).filter(pl.col("view_idx") == 12)'."""
  indexed = df.with_row_index(CATALOG_ROW)
  try:
    out = eval(expr, {"df": indexed, "pl": polars})
  except Exception as e:
    raise SystemExit(f"data.catalog_transform {expr!r} failed: {type(e).__name__}: {e}") from e
  if isinstance(out, polars.LazyFrame):
    out = out.collect()
  if not isinstance(out, polars.DataFrame):
    raise SystemExit(f"data.catalog_transform {expr!r} must return a polars DataFrame, got {type(out).__name__}")
  if CATALOG_ROW not in out.columns:
    raise SystemExit(f"data.catalog_transform {expr!r}: the result lost the {CATALOG_ROW!r} column (filter df's rows, don't "
                     "select columns away)")
  kept = sorted(set(out[CATALOG_ROW].to_list()))
  if kept and not 0 <= kept[0] <= kept[-1] < len(df):
    raise SystemExit(f"data.catalog_transform {expr!r}: {CATALOG_ROW} values out of range")
  sub = df[kept]
  return set(zip(sub["mesh_id"].to_list(), sub["view_idx"].to_list()))


def check_val_targets(ds, name, cfg):
  """A validation set whose volumes have no target view to render (loss.photom.for has no "source") would make gsplat render zero
  cameras and crash, e.g. when a mesh has too few grid views left after the view split."""
  if "source" in cfg.loss.photom["for"]:
    return
  inner = ds.inner
  bad = []
  for row in inner.volumes.df.iter_rows(named=True):
    pool = inner.pool_sets[row["mesh_id"]]
    n = len(pool) if inner.allow_source_as_target else len(pool - {row["view_idx"]})
    if n == 0:
      bad.append((row["mesh_id"], row["view_idx"]))
  if bad:
    raise SystemExit(
      f"validation set {name}: {len(bad)} volumes have no target view to render (mesh, source view) {bad[:5]}...: a mesh has too few "
      "grid views for data.view_split / data.num_views, or put 'source' in loss.photom.for")


class GSModel(nn.Module):
  """Per-patch head (a linear layer, optionally behind a transformer trunk --
  cfg.model.transformer.num_blocks) over cached World Tracing decoder tokens: maps the
  (B, L, P, D) token volume of the source view to per-pixel per-layer
  Gaussian appearance/shape parameters. Positions are anchored to the input
  point cloud (gs_dataset.dense_unproject_camera); with
  cfg.model.predict_mean_offset the output also carries a residual
  camera-space "offset" on top of that anchor -- see flatten_gaussians below."""

  def __init__(self, cfg):
    super().__init__()
    self.num_layers = int(cfg.data.num_layers)
    self.max_sh_degree = int(cfg.model.max_sh_degree)
    self.min_scale_mult = float(cfg.model.min_scale_mult)
    self.feature_dim = int(cfg.model.feature_dim)

    self.head = PatchGaussianHead(
      feature_dim=self.feature_dim,
      num_layers=self.num_layers,
      max_sh_degree=self.max_sh_degree,
      patch_size=int(cfg.model.patch_size),
      opacity_scale=cfg.model.opacity_scale, opacity_bias=cfg.model.opacity_bias,
      scale_scale=cfg.model.scale_scale, scale_bias=cfg.model.scale_bias,
      sh_scale=cfg.model.sh_scale, scale_lambda=cfg.model.scale_lambda,
      zero_init_last_conv=cfg.model.zero_init_last_conv,
      predict_mean_offset=cfg.model.predict_mean_offset,
      num_blocks=int(cfg.model.transformer.num_blocks),
      num_heads=int(cfg.model.transformer.num_heads),
      mlp_ratio=float(cfg.model.transformer.mlp_ratio),
      layer_scale_init=float(cfg.model.transformer.layer_scale_init),
      checkpoint_activations=bool(cfg.model.transformer.get("checkpoint_activations", False)),
      layer_embed_dim=cfg.model.layer_embed_dim,
      input_proj_dim=cfg.model.get("input_proj_dim"),
      input_proj_identity_init=bool(cfg.model.get("input_proj_identity_init")),
    )

    # model/backbone selected: the encoder is part of the model and trained with the head (the batch carries the
    # source "image" instead of cached "features"); Hydra builds it from the config group's _target_
    backbone = cfg.model.get("backbone")
    self.backbone = None if backbone is None else hydra.utils.instantiate(backbone)
    self.input_key = "features" if self.backbone is None else "image"

    # model.rgb_patch: every patch token gets its own 14x14x3 RGB pixels concatenated (in [-1, 1],
    # the same patch for all L layers); feature_dim is then the cached feature dim + 3 * patch_size^2
    self.rgb_patch = bool(cfg.model.get("rgb_patch"))
    # model.rgb_patch_noise: only Gaussian layer 0 gets the RGB patch; layers 1.. get N(0, 1) noise
    # of the same shape, freshly sampled on every forward (train and eval)
    self.rgb_patch_noise = bool(cfg.model.get("rgb_patch_noise"))
    if self.rgb_patch_noise and not self.rgb_patch:
      raise ValueError("model.rgb_patch_noise needs model.rgb_patch")
    self.patch_size = int(cfg.model.patch_size)

  def inputs(self, batch, device):
    """The model input of a collated batch: cached features, the source image, or
    (model.rgb_patch) both."""
    if self.rgb_patch:
      return batch["features"].to(device), batch["image"].to(device)
    return batch[self.input_key].to(device)

  def forward(self, x):
    """x: cached features (B, L, P, D), or with a backbone the source image (B, 3, S, S);
    -> dict of (B, L, C, H, W) Gaussian parameters, H = W = sqrt(P) * patch_size."""
    if self.rgb_patch:
      features, image = x
      patches = rearrange(
        image * 2 - 1, "b c (h py) (w px) -> b 1 (h w) (py px c)", py=self.patch_size, px=self.patch_size)
      patches = patches.expand(-1, features.shape[1], -1, -1)
      if self.rgb_patch_noise:
        patches = torch.cat([patches[:, :1], torch.randn_like(patches[:, 1:])], dim=1)
      features = torch.cat([features, patches.to(features.dtype)], dim=-1)
    else:
      features = x if self.backbone is None else self.backbone(x)
    if features.shape[-1] != self.feature_dim:
      raise ValueError(
        f"features have dim {features.shape[-1]}, model.feature_dim={self.feature_dim}")
    return self.head(features)


def model_inputs(model, batch, device):
  """What model.forward takes: a diffusion model's full_inputs (diffusion.geo_desc's descriptors included), else inputs()."""
  return model.full_inputs(batch, device) if hasattr(model, "full_inputs") else model.inputs(batch, device)


def geo_inputs(model, batch, device, hit):
  """diffusion.geo_desc's descriptors of the batch (GSDiffusionModel.geo_inputs), or None (off, or a model without them)."""
  return model.geo_inputs(batch, device, hit=hit) if hasattr(model, "geo_inputs") else None


def _check_grid(gauss, xyz_cam):
  """The head's pixel grid must be exactly the depth-peel grid -- everything
  downstream indexes gauss and xyz_cam/hit pixel-for-pixel."""
  gh, gw = gauss["opacity"].shape[-2:]
  _, _, dh, dw, _ = xyz_cam.shape
  if (gh, gw) != (dh, dw):
    raise ValueError(
      f"head output grid {gh}x{gw} != depth-peel grid {dh}x{dw}; the features "
      "must come from a render at the model's input size (504x504 for r75b)")


def model_forward(
  model,
  batch,
  *,
  need_render: bool=False,
  render_view_idx = None,
  bg_colors = None,
  gauss = None,
  device,
):
  """gauss: the Gaussian dict to render instead of the model's own prediction (diffusion.photom renders the diffusion model's x0
  prediction; the model is not called then)."""
  if render_view_idx is None:
    render_view_idx = slice(None)

  B = batch["batch_size"]

  out = {}
  out["gauss"] = model(model_inputs(model, batch, device)) if gauss is None else gauss
  _check_grid(out["gauss"], batch["source"]["xyz_cam"])

  # render 3DGS if necessary
  if need_render:
    rvi = render_view_idx

    pred_rgb = []
    pred_alpha = []

    # bg_colors: (B,3) or None -- one background color per BATCH item (not
    # per view; every view of a given item composites onto the same color),
    # used only by _step's train-stage bg-compositing option (see
    # loss.background). None (default): unchanged behavior, no background
    # passed to gsplat (whatever it renders against internally).
    bg_iter = bg_colors if bg_colors is not None else [None] * B

    for (
      bg,
      x_viewmats,
      x_Ks,
      x_gauss_flat,
    ) in zip(
      bg_iter,
      batch["views"]["viewmat"][:,rvi].to(device), # (B,V,N,M)
      batch["views"]["K_image"][:,rvi].to(device), # (B,V,N,M)
      flatten_gaussians(
        B,
        out["gauss"],
        batch["source"]["xyz_cam"].to(device),
        batch["source"]["hit"].to(device),
      ),
    ):
      _b, _v, _c, ih, iw = batch["views"]["rgb"].shape

      def rasterize(means, quats, scales, opacities, colors, viewmats, Ks, bg=bg, iw=iw, ih=ih):
        return gsplat.rasterization(
          means=means, quats=quats, scales=scales, opacities=opacities, colors=colors,
          viewmats=viewmats, Ks=Ks,
          width=int(iw),
          height=int(ih),
          sh_degree=model.max_sh_degree,
          render_mode="RGB",
          packed=True,
          # packed=True (always, here) -> gsplat's low-level rasterizer wants
          # backgrounds shaped just (channels,), shared across every view in
          # this call, not one per view -- which is exactly the granularity
          # we want (one call per batch item already).
          backgrounds=bg if bg is not None else None,
        )

      render_args = (
        x_gauss_flat["means"], x_gauss_flat["quats"], x_gauss_flat["scales"],
        x_gauss_flat["opacities"], x_gauss_flat["colors"], x_viewmats, x_Ks)
      if model.backbone is not None and torch.is_grad_enabled():
        # a trainable backbone leaves little GPU memory for the renderer's activations:
        # recompute each batch item's render in the backward pass instead of keeping all of them
        x_pred_rgb, x_pred_alpha, _ = torch.utils.checkpoint.checkpoint(rasterize, *render_args, use_reentrant=False)
      else:
        x_pred_rgb, x_pred_alpha, _ = rasterize(*render_args)

      x_pred_rgb   = rearrange(x_pred_rgb, "v h w c -> v c h w")
      x_pred_alpha = rearrange(x_pred_alpha, "v h w c -> v c h w")

      pred_rgb.append(x_pred_rgb)
      pred_alpha.append(x_pred_alpha)

    pred_rgb = torch.stack(pred_rgb).clamp(0.0, 1.0)
    pred_alpha = torch.stack(pred_alpha).clamp(0.0, 1.0)

    out["rgb"] = pred_rgb
    out["alpha"] = pred_alpha

  return out


class PhotomX0(typing.NamedTuple):
  """The diffusion model's x0 prediction (B, L, C, H, W, normalized) handed to GSLightningModule._photom_per_volume in place of a
  decoded Gaussian dict: speedups.batched_photom renders it with render_x0_batched."""
  x0_hat: torch.Tensor
  dead: typing.Optional[torch.Tensor] = None   # diffusion.dead_slots unoccupied's (B, L, H, W) mask: prune_dead, in the batched render


def render_x0_batched(model, batch, x0_hat, rvi, device, dead=None):
  """speedups.batched_photom: the views rvi of every batch item rendered from the x0 prediction x0_hat (B, L, C, H, W, normalized)
  -> rgb (B, len(rvi), 3, H, W) clamped to [0, 1], what model_forward(need_render=True, gauss=model.decode(x0_hat)) returns as "rgb".
  Only the hit slots are gathered (B, Nmax rows, in each item's (l, h, w) order: flatten_gaussians' Gaussians in its order) and
  decoded (decode_x0 is per slot: the same values as the dense decode's), then ONE gsplat call over the batch, packed=False (gsplat
  1.5.3 renders every item after the first wrong with packed=True batched), the padding rows zero (no gradient) at opacity 0, and no
  activation checkpoint around it. dead (B, L, H, W) bool (diffusion.dead_slots unoccupied; None: none): those slots rendered at
  opacity 0, as prune_dead does to the dense decode."""
  hit = batch["source"]["hit"].to(device)
  B, L, H, W = hit.shape
  flat = hit.reshape(B, -1)
  counts = flat.sum(1)
  nz = flat.nonzero()                                                                # (M, 2): (item, slot), row-major
  nmax = int(counts.max()) if B else 0
  pos = torch.arange(nz.shape[0], device=device) - (torch.cumsum(counts, 0) - counts)[nz[:, 0]]
  slot = torch.zeros(B, nmax, dtype=torch.long, device=device)
  live = torch.zeros(B, nmax, dtype=torch.bool, device=device)
  slot[nz[:, 0], pos] = nz[:, 1]
  live[nz[:, 0], pos] = True
  bi = torch.arange(B, device=device)[:, None].expand(B, nmax)
  li, yi, xi = slot // (H * W), (slot // W) % H, slot % W
  rows = torch.where(live[..., None], x0_hat[bi, li, :, yi, xi].float(), 0.0)       # (B, Nmax, C)
  floor = model.floor_context(batch, device)
  if floor is not None:
    floor = {**floor, "anchor_z": floor["anchor_z"][bi, li, yi, xi][:, None, :, None]}
  g = gs_diffusion.decode_x0(rows.transpose(1, 2)[:, None, :, :, None], model.x0_mean, model.x0_std, model.x0_lo, model.x0_hi,
                             clamp=model.decode_clamp, floor=floor, opacity_form=model.opacity_form, opacity_eps=model.opacity_eps)
  g = {k: v[:, 0, :, :, 0].transpose(1, 2) for k, v in g.items()}                 # (B, Nmax, c)
  if "sh_rest" in g:
    raise ValueError("speedups.batched_photom: only max_sh_degree 0 (the diffusion decode has no sh_rest)")
  xyz = batch["source"]["xyz_cam"].to(device)[bi, li, yi, xi]                       # (B, Nmax, 3), NaN only at the padding
  means = torch.where(live[..., None], xyz + g["offset"], 0.0)
  shown = live if dead is None else live & ~dead.to(device, torch.bool)[bi, li, yi, xi]   # prune_dead: dead slots at opacity 0
  ih, iw = batch["views"]["rgb"].shape[-2:]
  rgb, _, _ = gsplat.rasterization(
    means=means, quats=g["rotation"], scales=g["scale"], opacities=g["opacity"][..., 0] * shown.to(g["opacity"].dtype),
    colors=g["sh_dc"][:, :, None], viewmats=batch["views"]["viewmat"][:, rvi].to(device), Ks=batch["views"]["K_image"][:, rvi].to(device),
    width=int(iw), height=int(ih), sh_degree=model.max_sh_degree, render_mode="RGB", packed=False)
  return rearrange(rgb, "b v h w c -> b v c h w").clamp(0.0, 1.0)


def flatten_gaussians(b, gauss, xyz_cam, hit):
  """
  xyz_cam: (B,L,H,W,3) f32 camera-space positions (NaN where invalid)
  same layer/pixel order as `hit` and every entry of `gauss` (each (L,C,H,W)).
  Filters to valid entries and returns gsplat.rasterization-ready tensors.
  """

  # NOTE(andrei): There are different ways one could go about flattening the
  # Gaussians with our setup. We could put the entire batch of Gaussians into
  # arrays, since gsplat.rasterize() does support this kind of batched
  # rendering.
  #
  # However in this case it would be necessary to set the opacity of the invalid
  # Gaussians to zero to prevent them from showing up.
  #
  # The alternative is to just call gsplat.rasterize() in a for loop which is
  # what I went with. We have a lot of invalid Gaussians so I think this makes
  # more sense.

  for idx in range(b):
    means_flat = rearrange(xyz_cam[idx], "l h w c -> (l h w) c")
    if "offset" in gauss:
      # model.predict_mean_offset: means = depth-peel position (frozen
      # anchor, no grad) + predicted residual offset. The one place the two
      # get resolved -- every render/preview goes through here.
      means_flat = means_flat + rearrange(gauss["offset"][idx], "l c h w -> (l h w) c")
    valid_flat = rearrange(hit[idx], "l h w -> (l h w)")

    opacity_flat  = rearrange(gauss["opacity"] [idx], "l c h w -> (l h w c)") * valid_flat.to(gauss["opacity"].dtype)
    scale_flat    = rearrange(gauss["scale"]   [idx], "l c h w -> (l h w) c")
    rotation_flat = rearrange(gauss["rotation"][idx], "l c h w -> (l h w) c")
    colors_flat   = rearrange(gauss["sh_dc"]   [idx], "l c h w -> (l h w) 1 c")
    if "sh_rest" in gauss:   # max_sh_degree > 0: (N, 1 + K, 3), the DC band first
      colors_flat, _ = pack(
        [
          colors_flat,
          rearrange(gauss["sh_rest"][idx], "l (k c) h w -> (l h w) k c", c=3)
        ],
        "n * c",
      )

    keep = valid_flat
    yield {
      "means": means_flat[keep],
      "quats": rotation_flat[keep],
      "scales": scale_flat[keep],
      "opacities": opacity_flat[keep],
      "colors": colors_flat[keep],
    }


# ---------------------------------------------------------------------------
# training loop
# ---------------------------------------------------------------------------

def write_split(path, cfg, catalog, train_meshes, val_meshes, train_views, val_views, shards, sizes):
  """The run's actual split, by mesh name, to `path` (<output_dir>/split.json, written at set-up): the held-out meshes
  (data.mesh_split), every training mesh's held-out and training view numbers (data.view_split; the views with a grid), each mesh's
  shard and id in the (corpus) render file, the shards (data.shards; one entry for a single render file) and the sets' volume
  counts. Returns the dict."""
  src = str(catalog.df["path"][0]) if len(catalog) else None
  shards = shards or [{"source_h5": src, "grids_dir": cfg.diffusion.get("grids_dir"), "row_offset": 0}]
  offsets = [int(s["row_offset"]) for s in shards]
  meshes = {}
  for key, cat in (("train_views", train_views), ("val_views", val_views), ("views", val_meshes)):
    for name, mid, row, num in cat.df.select(["mesh_name", "mesh_id", "view_idx", "view_num"]).iter_rows():
      m = meshes.setdefault(name, {"shard": int(np.searchsorted(offsets, int(row), side="right") - 1), "mesh_id": int(mid),
                                   "held_out": cat is val_meshes})
      m.setdefault(key, []).append(int(num))
  for m in meshes.values():
    for k in ("train_views", "val_views", "views"):
      if k in m:
        m[k] = sorted(m[k])
  out = {"seed": int(cfg.seed), "mesh_split": OmegaConf.to_container(cfg.data.mesh_split, resolve=True),
         "view_split": OmegaConf.to_container(cfg.data.view_split, resolve=True), "shards": shards, "volumes": sizes,
         "held_out_meshes": sorted(n for n, m in meshes.items() if m["held_out"]),
         "held_out_views": {n: m["val_views"] for n, m in sorted(meshes.items()) if m.get("val_views")},
         "meshes": dict(sorted(meshes.items()))}
  tmp = f"{path}.{os.getpid()}.tmp"
  with open(tmp, "w") as f:
    json.dump(out, f, indent=1)
  os.replace(tmp, path)
  log.info("split: %d meshes (%d held out), %d with held-out views -> %s", len(meshes), len(out["held_out_meshes"]),
           len(out["held_out_views"]), path)
  return out


class GSDataModule(pl.LightningDataModule):
  """Train/val over cached feature volumes (data.item: one row, a list of rows, or null for all of them),
  split with master's two stages on the render catalog the volumes' source views are rows of:
    data/mesh_split: all meshes -> train_meshes + val_meshes
    data/view_split: the train meshes' views -> train_views + val_views
  (see conf/data/mesh_split/*.yaml and conf/data/view_split/*.yaml). A volume goes where its SOURCE view is,
  and samples its data.num_views supervision views from the views of that half:
    train:            volumes whose source is a train view (targets from the train views)
    val_meshes:       volumes of the held-out meshes (targets from their views)
    val_views_strain: volumes with a train-view source, as many per mesh as it has val views (see
                      gs_dataset.sample_matching_sources); targets from the val views
    val_views_sval:   volumes with a val-view source, targets from the val views
    val_train:        (data.val_train) the training volumes themselves, targets from the train views
    <extra set>:      (data.extra_val_sets) volumes of other render files (gs_diffusion.extra_dataset), after the sets above
  data.shards: several render files + grids as one corpus (gs_dataset.render_corpus), split as one (by mesh name); the split is
  written to <output_dir>/split.json (write_split).
  data.catalog_transform (a polars expression, see catalog_transform_keys) then cuts the training set and every validation
  set down to the volumes of the catalogue rows it keeps; the splits, pools and x0 stats stay the full catalogue's.
  Every validation set is complete (the empty ones are dropped); how much of it a validation scores is
  that validation's own choice (module.EventValidation volumes; trainer.limit_val_batches for Lightning's own
  ones, which a run with an at_end validation doesn't have): the val dataloaders shuffle, so each validation scores a fresh random sample. The datasets are in
  self.val_datasets, in that order, one val dataloader each. self.validation names the validation running
  (module.EventValidation sets it; "lightning" is Lightning's own), it is part of the logged metric names."""

  def __init__(self, cfg):
    super().__init__()
    self.cfg = cfg
    self.train_ds = None
    self.val_datasets = None
    self.shards = None   # data.shards: the corpus's per-shard rows (gs_diffusion.build_shard_index)
    self.split = None    # the split as written to <output_dir>/split.json (write_split)
    self.validation = "lightning"
    self.lightning_runs = 0   # Lightning's own validations so far (kept in checkpoints: state_dict)
    # eval_diffusion with real checkpoints only: placeholder x0 statistics (load_state_dict puts the checkpoint's in), no pass over
    # the training grids
    self.stats_from_checkpoint = False

  def setup(self, stage=None):
    if self.train_ds is not None:
      return
    cfg = self.cfg
    d = cfg.data
    self.diffusion_stats = None
    grid_index = None
    if not diffusion_enabled(cfg):
      features_h5 = d.features_h5
    else:
      # diffusion mode: the volumes are the fitted grids (one per source view), listed in a features-less listing file
      if d.input != "image":
        raise SystemExit("diffusion mode needs data.input=image")
      ph = cfg.diffusion.get("photom")
      if float(cfg.diffusion.get("x0_weight", 1.0)) == 0 and (ph is None or not ph.enabled):
        raise SystemExit("diffusion.x0_weight=0 without diffusion.photom: nothing would train the model")
      if ph is not None and ph.enabled:
        if "target" in cfg.loss.photom["for"] and int(d.num_views) < 1:
          raise SystemExit("diffusion.photom renders the target views: it needs data.num_views >= 1 (target views per volume)")
        if cfg.loss.background is not None:
          raise SystemExit("diffusion.photom compares with the images as rendered (over black): loss.background must be null")
      if d.item is not None:
        log.warning("data.item=%s: the diffusion run trains on that one listed grid only (data.item=null: all of them)", d.item)
      if d.depth_size not in (None, d.image_size):
        raise SystemExit("diffusion mode needs data.depth_size=null (or the grids' own size): the grids are at the depth peel's own resolution")
      os.makedirs(cfg.output_dir, exist_ok=True)   # the module makes it too, but later
      if d.get("shards"):
        # data.shards: several render files + their grids as one corpus (gs_dataset.render_corpus: one virtual render file in
        # output_dir, shard k's rows / meshes at its offsets), so everything below runs as for one render file
        if cfg.diffusion.get("grids_dir") is not None or cfg.diffusion.get("source_h5") is not None:
          raise SystemExit("data.shards replaces diffusion.grids_dir / diffusion.source_h5: set those to null")
        grid_index, grids_source, self.shards = gs_diffusion.build_shard_index(d.shards, cfg.output_dir)
      else:
        grid_index, grids_source = gs_diffusion.build_grid_index(cfg.diffusion.grids_dir, cfg.diffusion.get("source_h5"))
        self.shards = None
      gs_diffusion.check_grids(grid_index, int(d.image_size), int(cfg.model.patch_size), int(d.num_layers))
      features_h5 = gs_diffusion.make_listing(grid_index, grids_source, os.path.join(cfg.output_dir, "listing.h5"))
    with h5py.File(features_h5, "r") as f:
      source_h5 = str(f.attrs.get("source_h5", f.attrs["input"]))
      volume_views, volume_meshes = f["view_indices"][:], f["mesh_index"][:]
    catalog = render_catalog(source_h5)
    full_catalog = catalog
    if grid_index is not None:
      # the splits and the supervision views of the validation sets are over the views that have a grid
      views_with_grid = set(grid_index)
      catalog = catalog.take([pos for pos, v in enumerate(catalog.df["view_idx"].to_list()) if v in views_with_grid])
    rows = np.arange(len(volume_views)) if d.item is None else np.array(
      [d.item] if isinstance(d.item, int) else list(d.item))
    kwargs = dict(
      num_layers=d.num_layers, num_views=d.num_views,
      allow_source_as_target=d.allow_source_as_target, depth_size=d.depth_size,
      image_size=d.image_size if d.input in ("image", "features_image") else None,
      read_features=d.input != "image",
    )

    # the split of master's two stages (conf/data/mesh_split, conf/data/view_split) on the render catalog;
    # a volume goes where its SOURCE view is, and samples its supervision views from the half's views
    train_meshes, val_meshes = hydra.utils.instantiate(d.mesh_split)(catalog, seed=cfg.seed)
    train_views, val_views = hydra.utils.instantiate(d.view_split)(train_meshes, seed=cfg.seed)
    volume_keys = list(zip(volume_meshes[rows].tolist(), volume_views[rows].tolist()))

    def rows_in(half):
      keys = set(zip(half.df["mesh_id"].to_list(), half.df["view_idx"].to_list()))
      return [r for r, k in zip(rows, volume_keys) if k in keys]

    train_rows = rows_in(train_views)
    if not train_rows:
      raise SystemExit("no training volumes: check data.item / data.mesh_split / data.view_split")
    # val_meshes:       every view of the held-out meshes (source and targets)
    # val_views_strain: train meshes, sources = train views (as many per mesh as it has val views),
    #                   targets = val views
    # val_views_sval:   train meshes, sources and targets = val views
    sets = {}
    if len(val_meshes):
      sets["val_meshes"] = (val_meshes, rows_in(val_meshes))
    if len(val_views):
      sets["val_views_strain"] = (val_views, rows_in(sample_matching_sources(train_views, val_views, seed=cfg.seed)))
      sets["val_views_sval"] = (val_views, rows_in(val_views))
    # data.catalog_transform: the splits, the supervision-view pools and the x0 stats (below) are the full catalogue's; the
    # transform only picks which of their volumes (source views) are trained / validated on
    stats_rows = train_rows
    transform = d.get("catalog_transform")
    if transform is not None:
      keys = catalog_transform_keys(catalog.df, str(transform))
      key_of = dict(zip(rows.tolist(), volume_keys))
      kept = lambda rs: [r for r in rs if key_of[r] in keys]
      before = {"train": len(train_rows), **{n: len(r) for n, (_, r) in sets.items()}}
      train_rows = kept(train_rows)
      sets = {n: (v, kept(r)) for n, (v, r) in sets.items()}
      after = {"train": len(train_rows), **{n: len(r) for n, (_, r) in sets.items()}}
      log.info("data.catalog_transform %r keeps %d of %d catalogue rows; volumes kept (of): %s", transform, len(keys),
               len(catalog), {n: f"{after[n]} ({before[n]})" for n in before})
      if not train_rows:
        raise SystemExit(
          f"data.catalog_transform {transform!r} leaves no training volume (kept per set: {after}): its rows are not training "
          "source views -- e.g. a held-out mesh of data.mesh_split or a held-out view of data.view_split, or no volume of the data")
    repeat = d.get("repeat", 1)
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
      raise SystemExit(f"data.repeat must be a whole number >= 1, got {repeat!r}")
    train_pool = train_views
    if grid_index is not None and cfg.diffusion.get("train_targets", "grid") == "all":
      # diffusion.train_targets=all: the training volumes' supervision views are ALL renders of their mesh except the held-out
      # (validation) grid views -- the views without a grid are never a source and never validated
      held_out = set(zip(val_views.df["mesh_id"].to_list(), val_views.df["view_idx"].to_list()))
      train_mesh_ids = set(train_views.df["mesh_id"].to_list())
      train_pool = full_catalog.take([
        pos for pos, (m, v) in enumerate(zip(full_catalog.df["mesh_id"].to_list(), full_catalog.df["view_idx"].to_list()))
        if m in train_mesh_ids and (m, v) not in held_out])
    elif cfg.diffusion.get("train_targets", "grid") not in ("grid", "all"):
      raise SystemExit(f"diffusion.train_targets must be grid or all, got {cfg.diffusion.train_targets!r}")
    if d.get("val_train", False):
      # val_train: the training volumes themselves (after data.catalog_transform), targets from the training views' pool
      sets["val_train"] = (train_pool, train_rows)
    self.train_ds = WTFeatureDataset(features_h5, train_pool, rows=train_rows, **kwargs)
    self.val_datasets = {
      name: WTFeatureDataset(features_h5, v, rows=r, **kwargs) for name, (v, r) in sets.items() if len(r)}
    if grid_index is not None:
      enc = x0_encoding(cfg)
      dead = gs_diffusion.dead_threshold(dead_slots(cfg))   # diffusion.dead_slots unoccupied: the items' "dead" masks; None: off
      fill = x0_fill(cfg)   # diffusion.fill (gs_fill): the targets filled
      augment = cfg.diffusion.get("augment")
      self.train_ds = gs_diffusion.GridTargetDataset(
        self.train_ds, grid_index, enc, augment=OmegaConf.to_container(augment) if augment is not None else None, dead_opacity=dead,
        fill=fill, point_drop=point_drop_cfg(cfg))
      self.val_datasets = {n: gs_diffusion.GridTargetDataset(ds, grid_index, enc, seeded=True, dead_opacity=dead, fill=fill)
                           for n, ds in self.val_datasets.items()}
      for name, spec in (d.get("extra_val_sets") or {}).items():
        # data.extra_val_sets: validation sets from other render files (eval_diffusion's extra_sets, the same builder), seeded like
        # the sets above (paired across runs and validations); their x0 normalization is the run's (below)
        if name in self.val_datasets or name in ("train", "val"):
          raise SystemExit(f"data.extra_val_sets.{name}: the run has a set of that name")
        if spec.get("grids_dir") is None:
          raise SystemExit(f"data.extra_val_sets.{name}: grids_dir is required (the validation losses need the fitted grids)")
        ds = gs_diffusion.extra_dataset(name, spec, self.train_ds, enc, cfg.model.patch_size, cfg.output_dir, dead_opacity=dead,
                                        fill=fill)
        ds.seed_targets = True
        self.val_datasets[name] = ds
      for name, ds in self.val_datasets.items():
        check_val_targets(ds, name, cfg)
      # normalization of the x0 channels: the valid slots of the TRAIN grids (moments cached per grid, next to the grids) -- all of
      # them, also under data.catalog_transform, so a run on a few volumes sees them normalized like a run on all; data.shards: the
      # whole corpus's, each grid's moments cached in its own shard's grids dir (moments are sums: the totals are exact)
      stats_ds = self.train_ds if stats_rows == train_rows else gs_diffusion.GridTargetDataset(
        WTFeatureDataset(features_h5, train_pool, rows=stats_rows, **kwargs), grid_index, enc, dead_opacity=dead, fill=fill)
      # (moments_cache_dir: <grids dir>/.x0_moments for grid files -- for diffusion.grids_dir the same dir as always --, <the packed
      # file's dir>/.x0_moments/<its name>/ for a packed file's grids)
      if self.stats_from_checkpoint:
        c = gs_diffusion.CHANNELS
        self.diffusion_stats = (torch.zeros(c), torch.ones(c), torch.full((c,), -1.0), torch.ones(c))
        log.info("x0 statistics: placeholders (stats_from_checkpoint: the checkpoint's are loaded)")
      else:
        self.diffusion_stats = gs_diffusion.compute_stats(stats_ds, grid_index, gs_diffusion.moments_cache_dir)
      self.split = write_split(os.path.join(cfg.output_dir, "split.json"), cfg, catalog, train_meshes, val_meshes, train_views,
                               val_views, self.shards, {"train": len(self.train_ds), **{n: len(v) for n, v in self.val_datasets.items()}})
    log.info(
      "volumes: %d train, validation sets %s", len(self.train_ds),
      {n: len(ds) for n, ds in self.val_datasets.items()})
    if not self.val_datasets:
      self.val_datasets = {"val": _EmptyDataset()}

  def train_dataloader(self):
    fill_on_device(self)
    # data.repeat: an epoch is that many passes over the training volumes (each access draws its own targets, t and noise);
    # self.train_ds itself (the previews' "train" stage) is not repeated
    repeat = int(self.cfg.data.get("repeat", 1))
    ds, collate = self.train_ds, collate_with_batch_size
    if speedup(self.cfg, "sparse_x0") and diffusion_enabled(self.cfg):   # x0 as its valid rows; GSLightningModule scatters them
      if getattr(ds, "augment", None):   # (the default since the smooth-fill merge: slot-shuffle recipes keep running, dense)
        log.warning("speedups.sparse_x0 off: incompatible with diffusion.augment.slot_shuffle (the training loader stays dense)")
      else:
        ds, collate = gs_diffusion.SparseX0Dataset(ds), gs_diffusion.collate_sparse_x0
    return DataLoader(
      ds if repeat == 1 else ConcatDataset([ds] * repeat),
      shuffle=True,
      collate_fn=collate,
      **OmegaConf.to_container(self.cfg.loader, resolve=True),
    )

  def validation_seed(self, index, name):
    """The shuffle seed of validation set `name` at the index-th validation (module.EventValidation counts them): a function of
    cfg.seed, the index and the set only -- so at the same validation every run scores the same volumes (paired comparisons), and
    each validation a different random sample."""
    words = [ord(c) for c in name]   # (name: the set's; "lightning/<set>" for Lightning's own validations)
    return int(np.random.SeedSequence([int(self.cfg.seed), int(index), *words]).generate_state(1)[0])

  def reseed_validation(self, index, kind=None):
    """Seeds every val dataloader's shuffle for the index-th validation (called by module.EventValidation before it runs);
    kind="lightning": for the index-th of Lightning's own validations (their own seeds). The seeds stay in self.validation_seeds
    (per set) for the validation's other draws (GSLightningModule's val_t bags)."""
    gens = getattr(self, "_val_generators", {})
    self.validation_seeds = {name: self.validation_seed(index, name if kind is None else f"{kind}/{name}") for name in gens}
    for name, g in gens.items():
      g.manual_seed(self.validation_seeds[name])

  def reseed_lightning(self):
    """Seeds the val dataloaders for Lightning's NEXT own validation. Lightning builds a validation's iterator (and fetches its
    first batch) before any hook runs, so the generators are kept in this state whenever no EventValidation is running: after
    val_dataloader, after every EventValidation and after every Lightning validation (GSLightningModule.on_validation_end)."""
    self.reseed_validation(self.lightning_runs + 1, kind="lightning")

  def state_dict(self):
    return {"lightning_runs": self.lightning_runs}

  def load_state_dict(self, state):
    self.lightning_runs = int(state.get("lightning_runs", 0))
    self.reseed_lightning()

  def val_dataloader(self):
    fill_on_device(self)
    self._val_generators = {name: torch.Generator() for name in self.val_datasets}
    self.reseed_lightning()
    workers = val_num_workers(self.cfg)
    if workers == 0:   # (val_loader.num_workers 0: in the main process, as before)
      return [
        DataLoader(
          ds,
          shuffle=True,   # every validation iterates it afresh: a new random order, so a partial one is a random sample
          generator=self._val_generators[name],   # seeded per validation by reseed_validation (paired across runs)
          collate_fn=collate_with_batch_size,
          num_workers=0,
          batch_size=self.cfg.loader.batch_size,
          drop_last=False,
        )
        for name, ds in self.val_datasets.items()
      ]
    # val_loader.num_workers > 0: each set's items loaded by its own persistent workers (they start at the set's first validation).
    # The order: PairedRandomSampler on the set's generator, the same volumes in the same order as the in-process loader after the
    # same reseed; the workers' base seed from a generator of their own (not the shuffle's, not the global one: the training's
    # random stream is untouched). The items are seeded per volume (seeded / seed_targets), so a worker loads what the main process
    # would.
    log.info("validation loaders: %d persistent workers per set (%d sets)", workers, len(self.val_datasets))
    return [
      DataLoader(
        ds,
        sampler=PairedRandomSampler(ds, generator=self._val_generators[name]),
        generator=torch.Generator().manual_seed(int(self.validation_seed(0, f"workers/{name}"))),
        collate_fn=collate_with_batch_size,
        num_workers=workers,
        persistent_workers=True,
        batch_size=self.cfg.loader.batch_size,
        drop_last=False,
      )
      for name, ds in self.val_datasets.items()
    ]


class GSLightningModule(pl.LightningModule):
  def __init__(self, cfg, diffusion_stats=None):
    super().__init__()
    self.cfg = cfg
    self.clock = None   # a module.TrainClock, set by main() for time-driven LR schedulers
    self.views_seen = 0
    self.pixels_seen = 0  # pixels of the supervised target images seen so far (views x H x W)

    self.ema = None
    self._ema_fresh = True    # false once an EMA is restored from a checkpoint
    self.spike_skip = None
    self._accepted_since_step = False   # a loss went into the gradients the next optimizer step applies
    with timed("build_model"):
      if diffusion_enabled(cfg):
        self.model = gs_diffusion.GSDiffusionModel(cfg, diffusion_stats)
        self.ema = gs_diffusion.EMAWeights(self.model, cfg.diffusion.ema.decay, foreach=speedup(cfg, "foreach_ema"))
        spike = cfg.diffusion.spike_skip
        self.spike_skip = gs_diffusion.SpikeSkip(spike.factor, spike.decay, spike.warmup_steps)
      else:
        self.model = GSModel(cfg)
    self.dssim = DSSIMLoss(reduction="none")

    # One directory for everything this run produces (currently just
    # checkpoints, but named generically for whatever else lands here later
    # -- orbit videos/panels are wandb-only right now).
    # Defaults to the Unix timestamp at startup, so back-to-back runs never
    # share a directory unless cfg.output_dir is set explicitly.
    self.output_dir = cfg.output_dir
    os.makedirs(self.output_dir, exist_ok=True)

  def configure_optimizers(self):
    out = {}

    # optim_groups: per-module optimizer settings (e.g. the pretrained backbone's own learning rate); the head
    # and everything else use `optim`'s
    groups = OmegaConf.to_container(self.cfg.get("optim_groups") or {}, resolve=True)
    modules = {name: getattr(self.model, name, None) for name in groups}
    modules = {name: module for name, module in modules.items() if module is not None}
    if not modules:
      params = self.model.parameters()
    else:
      corrector = getattr(self.model, "has_corrector", False)   # diffusion.corrector: its head trains with the head's settings
      params = [
        {"params": [*self.model.head.parameters(), *(self.model.corrector.parameters() if corrector else ())]},
        *({"params": [p for p in module.parameters() if p.requires_grad], **groups[name]} for name, module in modules.items()),
      ]
    fused = {"fused": True} if speedup(self.cfg, "fused_adamw") else {}   # speedups.fused_adamw (see configure_gradient_clipping)
    out["optimizer"] = hydra.utils.instantiate(self.cfg.optim)(params, **fused)
    if OmegaConf.select(self.cfg, "sched") is not None:
      out["lr_scheduler"] = {
        "scheduler": make_scheduler(hydra.utils.instantiate(self.cfg.sched), out["optimizer"], self.clock),
        "interval": "step",
      }

    return out

  def on_save_checkpoint(self, checkpoint):
    # views_seen is a plain Python int, not part of state_dict() -- persist
    # it explicitly so it keeps climbing (not resetting to 0) across resume.
    checkpoint["views_seen"] = self.views_seen
    checkpoint["pixels_seen"] = self.pixels_seen
    # the global random states (data order, the workers' seeds, timesteps, noise, condition dropout, ...): a resume continues them
    # instead of starting the first segment's streams again (on_load_checkpoint). Reading them draws nothing.
    checkpoint[RNG_STATE_KEY] = rng_state()
    if diffusion_enabled(self.cfg):
      checkpoint["x0_encoding"] = x0_encoding(self.cfg)   # the x0 statistics in state_dict are this encoding's
      checkpoint["x0_dead_slots"] = dead_slots(self.cfg)   # ... and over these slots (diffusion.dead_slots)
      if x0_fill(self.cfg)["mode"] != "off":   # ... of these filled grids (diffusion.fill; off: no key, the checkpoint as before)
        checkpoint["x0_fill"] = x0_fill(self.cfg)
    if self.ema is not None:
      checkpoint["ema"] = self.ema.state_dict()   # chained resumes must not restart the average from the raw weights
      for name, live in self.ema.stash.items():   # saved while the average is swapped in (an EMA validation): hold the live weights
        checkpoint["state_dict"][f"model.{name}"] = live.detach()
    if self.spike_skip is not None:
      checkpoint["spike_skip"] = self.spike_skip.state_dict()   # nor the loss average and its warmup

  def on_load_checkpoint(self, checkpoint):
    # .get: checkpoints written before this hook existed have no such key.
    self.views_seen = checkpoint.get("views_seen", 0)
    self.pixels_seen = checkpoint.get("pixels_seen", 0)
    if diffusion_enabled(self.cfg):
      # checkpoints from before x0_encoding was saved were all trained without the scale encoding
      # (keys a checkpoint predates mean their defaults, as in a config without them)
      saved = gs_diffusion.normalize_encoding(checkpoint.get("x0_encoding"))
      now = x0_encoding(self.cfg)
      if saved != now:
        raise SystemExit(
          f"the checkpoint was trained with diffusion.scale_encoding={saved}, this config has {now}: its x0 statistics and targets "
          f"would not match. Resume with the checkpoint's own encoding, e.g. diffusion.scale_encoding.scale_order="
          f"{saved['scale_order']} diffusion.scale_encoding.scale_floor_px={saved['scale_floor_px'] if saved['scale_floor_px'] is not None else 'null'}"
          f" diffusion.scale_encoding.scale_floor_mode={saved['scale_floor_mode']} diffusion.scale_encoding.rot_form={saved['rot_form']}"
          f" diffusion.scale_encoding.empty_opacity={saved['empty_opacity'] if saved['empty_opacity'] is not None else 'null'}"
          f" diffusion.scale_encoding.empty_form={saved['empty_form']} diffusion.scale_encoding.opacity_form={saved['opacity_form']}"
          f" diffusion.scale_encoding.opacity_eps={saved['opacity_eps']}")
      saved_d = gs_diffusion.normalize_dead_slots(checkpoint.get("x0_dead_slots"))   # (checkpoints before it: off)
      now_d = dead_slots(self.cfg)
      if saved_d != now_d:
        raise SystemExit(
          f"the checkpoint was trained with diffusion.dead_slots={saved_d}, this config has {now_d}: its x0 statistics and loss "
          f"masks would not match. Resume with diffusion.dead_slots.mode={saved_d['mode']} diffusion.dead_slots.opacity={saved_d['opacity']}")
      saved_f = gs_fill.normalize_fill(checkpoint.get("x0_fill"))   # (checkpoints before it: off)
      now_f = x0_fill(self.cfg)
      if saved_f != now_f:
        raise SystemExit(
          f"the checkpoint was trained with diffusion.fill={saved_f}, this config has {now_f}: its x0 statistics, targets and loss "
          "masks would not match. Resume with the checkpoint's diffusion.fill")
      if "state_dict" in checkpoint:   # before the EMA (which only warns)
        check_corrector_state(self.model, checkpoint["state_dict"], "the checkpoint")
        check_opacity_in_state(self.model, checkpoint["state_dict"], "the checkpoint")
    if self.ema is not None and "ema" in checkpoint:
      self.ema.load_state_dict(checkpoint["ema"])
      self._ema_fresh = False
    if self.spike_skip is not None and "spike_skip" in checkpoint:   # without: a fresh filter, warming up from zero
      self.spike_skip.load_state_dict(checkpoint["spike_skip"])
    if self.cfg.get("reset_scheduler"):
      checkpoint["lr_schedulers"] = []   # Lightning then restores no scheduler state: the config's scheduler stays as built
    restore_rng(self.cfg, checkpoint)

  def on_fit_start(self):
    if point_drop_cfg(self.cfg)["mode"] == "on" and int(self.trainer.accumulate_grad_batches) > 1:
      # (its generator is a function of (seed, global_step): every micro-batch of a step would draw the same field)
      raise ValueError("diffusion.point_drop with trainer.accumulate_grad_batches > 1: not supported (refused)")
    if self.spike_skip is not None and self.spike_skip.factor is not None and self.trainer.world_size > 1:
      raise ValueError(
        "diffusion.spike_skip skips a step by returning None from training_step, which Lightning does not support with "
        f"world_size > 1 (here {self.trainer.world_size}): set diffusion.spike_skip.factor=null")

  def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
    """speedups.fused_adamw: Lightning's own clipping (LightningModule.clip_gradients -> the precision plugin's clip_gradients:
    clip_grad_norm_ / clip_grad_value_ over the optimizer's parameters, the same call) without MixedPrecision's refusal of a fused
    optimizer, which is about gradients a GradScaler would leave scaled: bf16-mixed (and fp32) has none. With a scaler (16-mixed) it
    still refuses. Without the speed-up: Lightning's, unchanged."""
    if not speedup(self.cfg, "fused_adamw"):
      return super().configure_gradient_clipping(optimizer, gradient_clip_val, gradient_clip_algorithm)
    from lightning.pytorch.plugins.precision import Precision
    from lightning.pytorch.utilities import GradClipAlgorithmType
    plugin = self.trainer.precision_plugin
    if getattr(plugin, "scaler", None) is not None:
      raise RuntimeError("speedups.fused_adamw with gradient clipping needs a precision without a GradScaler (bf16-mixed, 32)")
    clip_val = gradient_clip_val if gradient_clip_val is not None else (self.trainer.gradient_clip_val or 0.0)
    algorithm = GradClipAlgorithmType((gradient_clip_algorithm or self.trainer.gradient_clip_algorithm or "norm").lower())
    Precision.clip_gradients(plugin, optimizer, clip_val, algorithm)

  def _set_fused(self):
    """speedups.fused_adamw after Lightning restored the optimizer from a checkpoint: torch's load_state_dict takes the SAVED param
    groups' fused / foreach (a foreach checkpoint resumed fused would silently step foreach again, and a fused one resumed without the
    speed-up stay fused), so every group is set to this run's choice, and each parameter's "step" put where that implementation
    keeps it (fused: the parameter's device; foreach / for-loop without capturable: the CPU -- Lightning leaves "step" where the load
    put it)."""
    fused = bool(speedup(self.cfg, "fused_adamw"))
    for opt in self.trainer.optimizers:
      if not isinstance(opt, (torch.optim.AdamW, torch.optim.Adam)):
        if fused:
          raise ValueError(f"speedups.fused_adamw: the optimizer must be torch.optim.AdamW / Adam, got {type(opt).__name__}")
        continue
      for group in opt.param_groups:
        if fused:
          group["fused"], group["foreach"] = True, None
        elif group.get("fused"):
          group["fused"] = None
        for p in group["params"]:
          state = opt.state.get(p)
          if state and torch.is_tensor(state.get("step")):
            if fused:
              state["step"] = state["step"].to(p.device, torch.float32)
            elif not group.get("capturable"):
              state["step"] = state["step"].to("cpu")
      if fused:
        steps = sorted({str(s["step"].device) for s in opt.state.values() if torch.is_tensor(s.get("step"))})
        log.info("speedups.fused_adamw: %s param groups fused=%s, foreach=%s, state step on %s (%d restored states)",
                 type(opt).__name__, [g["fused"] for g in opt.param_groups], [g["foreach"] for g in opt.param_groups],
                 steps or "-", len(opt.state))

  def on_train_start(self):
    self._set_fused()
    if self.ema is not None and self._ema_fresh:
      self.ema = gs_diffusion.EMAWeights(self.model, self.cfg.diffusion.ema.decay,   # from the weights training starts with
                                         foreach=speedup(self.cfg, "foreach_ema"))

  def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
    super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)   # the closure runs training_step + backward
    # Right after the optimizer step (before on_train_batch_end, so validations there see the current average); not
    # after a step whose loss was skipped, which left the weights as they were.
    if self.ema is not None and self._accepted_since_step:
      self.ema.update(self.model)
    self._accepted_since_step = False

  def on_after_batch_transfer(self, batch, dataloader_idx):
    """speedups.sparse_x0: the training batch's x0 rows scattered into the dense x0_raw, on the device; then diffusion.fill: the
    loader's unfilled x0 (dense or just scattered) filled on the device (fill_batch); any other batch unchanged."""
    if isinstance(batch, dict) and "x0_rows" in batch:   # first: the fill reads the dense x0_raw
      batch = gs_diffusion.scatter_x0_rows(batch)
    timing = bool(os.environ.get("GSVIAWT_FILL_TIMING")) and isinstance(batch, dict) and (
      "fill_pending" in batch or "point_drop" in batch)
    if timing:   # GSVIAWT_FILL_TIMING=1 (profiling only: the synchronizes stall the pipeline): point drop + fill GPU time
      torch.cuda.synchronize()
      t0 = time.perf_counter()
    if isinstance(batch, dict) and batch.pop("point_drop", None) is not None:   # diffusion.point_drop (training items only): before
      seed = self.cfg.get("train_seed") if self.cfg.get("train_seed") is not None else (self.cfg.get("seed") or 0)
      gen = gs_pointdrop.generator_for(self.device, seed, self.global_step)                          # the fill (the removed slots
      batch = gs_pointdrop.point_drop_batch(batch, point_drop_cfg(self.cfg), gen)                     # are filled as no-hit ones)
    if isinstance(batch, dict) and "fill_pending" in batch:
      batch = fill_batch(batch, self.device, *fill_args(self.cfg), freed_opacity=x0_fill(self.cfg)["freed_opacity"],
                         off=gs_fill.off_value(x0_encoding(self.cfg)))
    if timing:   # logged every 200 batches
      torch.cuda.synchronize()
      self._fill_t = getattr(self, "_fill_t", []) + [time.perf_counter() - t0]
      if len(self._fill_t) % 200 == 0:
        log.info("FILLTIME %d batches: mean %.1f ms / batch (last 200 %.1f ms; point drop + fill)", len(self._fill_t),
                 1e3 * np.mean(self._fill_t), 1e3 * np.mean(self._fill_t[-200:]))
    return batch

  def training_step(self, batch, batch_idx):
    if diffusion_enabled(self.cfg):
      return self._diffusion_train_step(batch)
    return self._step("train", batch, batch_idx)

  def validation_step(self, batch, batch_idx, dataloader_idx=0):
    # dataloader_idx: Lightning omits it with a single val loader, hence the default.
    stage = list(self.trainer.datamodule.val_datasets)[dataloader_idx]
    # the sampled Gaussians, rendered and compared with the views; diffusion: the full sample, as loss/photom_full (loss/photom is
    # the training's rendering term, see _diffusion_val_loss)
    out = self._step(stage, batch, batch_idx, photom_key="loss/photom_full" if diffusion_enabled(self.cfg) else "loss/photom")
    if diffusion_enabled(self.cfg):
      self._diffusion_val_loss(stage, batch)
    return out

  def _log_metric(self, stage, key, value, batch_size):
    name = f"{stage}/{key}" if stage == "train" else f"{stage}/{self.trainer.datamodule.validation}/{key}"
    self.log(name, value, batch_size=batch_size, add_dataloader_idx=False)

  def _diffusion_losses(self, batch, seeded=False):
    """(loss, parts, counts, x0_hat, t); seeded: the timesteps and noise of each volume are a function of the volume (validation).
    diffusion.corrector: a sixth element, the corrector's loss dict (GSDiffusionModel.training_loss(corrector=True))."""
    image, hit, seeds, _ = self.model.inputs(batch, self.device)
    geo = geo_inputs(self.model, batch, self.device, hit)   # diffusion.geo_desc (off: None)
    x0_in = batch.get("x0_input_raw")   # augment.slot_shuffle_target canonical (training items only): the shuffled grid, noised
    corr = {"corrector": True} if getattr(self.model, "has_corrector", False) else {}
    corr.update(dead_kw(self.cfg, batch, self.device))
    if geo is not None:   # diffusion.geo_desc (off: the call as before)
      corr["geo"] = geo
    return self.model.training_loss(image, hit, batch["x0_raw"].to(self.device), seeds=seeds if seeded else None, return_pred=True,
                                    x0_input_raw=None if x0_in is None else x0_in.to(self.device), **corr)

  def _photom_active(self):
    """diffusion.photom is on, and the train clock is past its start_seconds."""
    p = self.cfg.diffusion.get("photom")
    if p is None or not p.enabled:
      return False
    seconds = self.clock.seconds() if self.clock is not None else 0.0
    return seconds >= float(p.start_seconds)

  def _diffusion_photom(self, stage, batch, x0_hat, t, log=None, cond_drop=None, key="loss/photom"):
    """The photometric loss of the diffusion model's x0 prediction (at the timesteps t), rendered: per volume, only the volumes
    whose timestep, reduced over the layers by diffusion.photom.t_reduce (max: the noisiest layer, mean, layer0), is in
    diffusion.photom.t_range count (a mean over them; zero when there is none). Logs <prefix>/photom[_l1|_dssim] (over the
    volumes that count) and photom_frac (the fraction of volumes that count); the validations log it the same way, so
    train/loss/photom and <set>/<name>/loss/photom are one quantity. log: called instead of _log_metric (the train step holds
    its logs until the step is accepted). Returns the loss (with its graph). cond_drop: the (B,) mask of the samples trained with
    the null image condition (diffusion.cond_dropout): the same renders' loss is also logged over the conditioned / dropped
    volumes that count, as <prefix>/photom_cond[_<term>] / photom_uncond[_<term>] (the loss itself is unchanged). key: the logged
    names' stem (loss/photom; diffusion.corrector's prediction: loss/photom_corr, its _frac, _cond, ... alike)."""
    log = log or self._log_metric
    lo, hi = self.cfg.diffusion.photom.t_range
    reduce = self.cfg.diffusion.photom.t_reduce
    tv = {"max": lambda: t.amax(dim=1), "mean": lambda: t.mean(dim=1), "layer0": lambda: t[:, 0]}[reduce]()   # (B,)
    keep = ((tv >= float(lo)) & (tv <= float(hi))).float()
    log(stage, f"{key}_frac", keep.mean(), batch["batch_size"])
    if stage == "train" and speedup(self.cfg, "batched_photom"):   # decoded and rendered in _photom_per_volume (render_x0_batched)
      gauss = PhotomX0(x0_hat, dead_kw(self.cfg, batch, self.device).get("dead"))   # (prune_dead there, on the gathered rows)
    else:
      gauss = prune_dead(self.cfg, batch, self.model.decode(x0_hat, self.model.floor_context(batch, self.device)))
    if cond_drop is None:
      return self._render_photom(stage, batch, gauss, keep, key, log)
    if keep.sum() == 0:
      return torch.zeros((), device=self.device)
    per = self._photom_per_volume(batch, gauss)
    dropped = cond_drop.to(keep.device, keep.dtype)
    self._log_photom(stage, per, keep * (1 - dropped), f"{key}_cond", log)
    self._log_photom(stage, per, keep * dropped, f"{key}_uncond", log)
    return self._log_photom(stage, per, keep, key, log)

  def _render_photom(self, stage, batch, gauss, keep, key, log=None):
    """loss.photom (L1 + D-SSIM on the views of loss.photom.for, against the dataset's rendered images) of the Gaussian dict gauss,
    rendered, over the volumes with keep (B,) = 1. Logs <key>[_l1|_dssim|_psnr|_fg_psnr|_bg_l1]; returns the loss (with its graph)."""
    if keep.sum() == 0:
      return torch.zeros((), device=self.device)
    return self._log_photom(stage, self._photom_per_volume(batch, gauss), keep, key, log)

  def _photom_per_volume(self, batch, gauss):
    """{"l1", "dssim" (the terms with a weight), "total", and the image_quality metrics (no graph)}: per volume (B,), of gauss
    rendered; the image metrics are means over the volume's views of the per-view values, as in eval_diffusion."""
    cfg, device, B = self.cfg, self.device, batch["batch_size"]
    V = batch["views"]["rgb"].shape[1]
    rvi = ([0] if "source" in cfg.loss.photom["for"] else []) + (list(range(1, V)) if "target" in cfg.loss.photom["for"] else [])
    if isinstance(gauss, PhotomX0):   # speedups.batched_photom
      pred_rgb = render_x0_batched(self.model, batch, gauss.x0_hat, rvi, device, dead=gauss.dead)
    else:
      pred = model_forward(self.model, batch, need_render=True, render_view_idx=rvi, gauss=gauss, device=device)
      pred_rgb = pred["rgb"]                                                            # (B, RV, 3, H, W)
    gt_rgb = premultiplied(batch["views"], rvi).to(device)
    per = {}
    if cfg.loss.photom.l1_weight > 0:
      per["l1"] = (pred_rgb - gt_rgb).abs().flatten(1).mean(1)                          # (B,)
    if cfg.loss.photom.dssim_weight > 0:
      per["dssim"] = self.dssim(pred_rgb.flatten(0, 1), gt_rgb.flatten(0, 1)).reshape(B, -1).mean(1)
    per["total"] = cfg.loss.photom.l1_weight * per.get("l1", 0) + cfg.loss.photom.dssim_weight * per.get("dssim", 0)
    for name, v in image_quality(pred_rgb, gt_rgb, batch["views"]["alpha"][:, rvi].to(device)).items():
      per[name] = v.mean(1)
    return per

  def _log_photom(self, stage, per, keep, key, log=None):
    """Logs the mean of _photom_per_volume's terms over the volumes with keep = 1 as <key>[_<term>]; returns the total's."""
    log = log or self._log_metric
    n = keep.sum()
    if n == 0:
      return torch.zeros((), device=self.device)
    loss = (keep * per["total"]).sum() / n
    count = (lambda n=int(n): n) if speedup(self.cfg, "fast_loss_parts") else (lambda: int(n))   # (fast: one host sync)
    for name, v in per.items():
      if name != "total":
        log(stage, f"{key}_{name}", ((keep * v).sum() / n).detach(), count())
    log(stage, key, loss.detach(), count())
    return loss

  def _log_parts(self, stage, prefix, parts, counts):
    """Per-field / per-t-bucket losses, each weighted by its number of valid slots (epoch means are then slot means); a bucket
    that no slot fell in is not a mean of anything and is not logged. speedups.fast_loss_parts: every count read in ONE host sync."""
    if speedup(self.cfg, "fast_loss_parts") and parts:
      ns = torch.stack([torch.as_tensor(counts[name], dtype=torch.float32, device=self.device).reshape(()) for name in parts]).tolist()
      for (name, v), n in zip(parts.items(), ns):
        if int(n):
          self._log_metric(stage, f"{prefix}/{name}", v, int(n))
      return
    for name, v in parts.items():
      n = int(counts[name])
      if n:
        self._log_metric(stage, f"{prefix}/{name}", v, n)

  def _diffusion_train_step(self, batch):
    """WT's loss: the squared distance of the predicted x0 to x0 on the valid slots. A loss above `factor` times its running
    average is skipped (no optimizer step), as in WT's recipe, and so is a non-finite one (gs_diffusion.SpikeSkip)."""
    B = batch["batch_size"]
    for k, v in (batch.pop("point_drop_stats", None) or {}).items():   # diffusion.point_drop: what this step removed
      self._log_metric("train", f"point_drop/{k}", v, B)
    loss, parts, counts, x0_hat, t, *corr = self._diffusion_losses(batch)
    corr = corr[0] if corr else None   # diffusion.corrector: the corrector's loss dict
    # diffusion.cond_dropout (p > 0 only): the (B,) mask of the samples whose image condition was the null this step
    cond_drop = parts.pop("cond_drop", None)
    x0_loss = loss.detach()
    x0_weight = float(self.cfg.diffusion.get("x0_weight", 1.0))
    loss = x0_weight * loss   # 0: the x0 loss is only logged (diffusion.photom alone trains)
    held = []   # the rendering loss's logs: like train/loss and the x0 loss's, accepted steps only
    hold = lambda *a: held.append(a)
    cd = {"cond_drop": cond_drop} if cond_drop is not None else {}
    # diffusion.corrector.photom: both (the rendering loss on the denoiser's AND the corrector's prediction) | corrector (on the
    # corrector's only: the denoiser trains on its x0 loss alone)
    photom_d = corr is None or self.model.corrector_cfg["photom"] == "both"
    if self._photom_active() and photom_d:
      loss = loss + float(self.cfg.diffusion.photom.weight) * self._diffusion_photom("train", batch, x0_hat, t, log=hold, **cd)
    if corr is not None:   # Correction Training: + lambda_corr (1) x (the corrector's x0 loss [+ its rendering loss])
      loss = loss + x0_weight * corr["loss"]
      if self._photom_active():
        loss = loss + float(self.cfg.diffusion.photom.weight) * self._diffusion_photom(
          "train", batch, corr["x0_hat"], t, log=hold, key="loss/photom_corr", **cd)
    value = float(loss.detach())
    skipped = self.spike_skip.check(value)
    self._log_metric("train", "skipped", float(skipped), B)
    self._log_metric("train", "nonfinite", float(not math.isfinite(value)), B)
    if self.spike_skip.average is not None:
      self._log_metric("train", "loss_ema", self.spike_skip.average, B)
    if skipped:
      return None
    self._accepted_since_step = True
    self.views_seen += B
    self.pixels_seen += B * int(np.prod(batch["x0_raw"].shape[-2:]))
    self._log_metric("train", "loss", loss.detach(), B)
    self._log_metric("train", "loss/x0", x0_loss, B)   # like train/loss and its parts: accepted steps only
    self._log_parts("train", "loss/x0", parts, counts)   # the validations' keys: <set>/<name>/loss/x0/<part>
    if corr is not None:   # the corrector's x0 loss (loss/x0 stays the denoiser's)
      self._log_metric("train", "loss/x0_corr", corr["loss"].detach(), B)
      self._log_parts("train", "loss/x0_corr", corr["parts"], corr["counts"])
    if cond_drop is not None:
      self._log_metric("train", "cond_dropped", cond_drop.float().mean(), B)   # the realized fraction of null-condition samples
    for a in held:
      self._log_metric(*a)
    return loss

  @torch.no_grad()
  def _diffusion_val_loss(self, stage, batch):
    """The same loss on a validation batch. The timesteps and noise of a volume are a function of the volume (its source view and
    diffusion.eval_seed), so every validation scores each volume at the same noise levels, whatever the subset or the order."""
    loss, parts, counts, x0_hat, t, *corr = self._diffusion_losses(batch, seeded=True)
    self._log_metric(stage, "loss/x0", loss.detach(), batch["batch_size"])
    self._log_parts(stage, "loss/x0", parts, counts)
    if corr:   # diffusion.corrector: its x0 loss, and below its rendering term (on the same seeded timesteps and noise)
      self._log_metric(stage, "loss/x0_corr", corr[0]["loss"].detach(), batch["batch_size"])
      self._log_parts(stage, "loss/x0_corr", corr[0]["parts"], corr[0]["counts"])
    if self.cfg.diffusion.photom.enabled and self.cfg.diffusion.photom.validate:
      self._diffusion_photom(stage, batch, x0_hat, t)   # the training's own rendering term, gated the same way
      if corr:
        self._diffusion_photom(stage, batch, corr[0]["x0_hat"], t, key="loss/photom_corr")
    if self.cfg.diffusion.get("val_t"):
      self._diffusion_val_t(stage, batch)
    if probe_config(self.cfg) is not None:
      self._diffusion_probe(stage, batch)

  @torch.no_grad()
  def _diffusion_probe(self, stage, batch):
    """diffusion.probe: GSDiffusionModel.xt_probe on the validation set's first diffusion.probe.volumes volumes in the validation's
    own (seeded) order -- the first batches it scores, so no other draw and no other volume -- collected per set, logged once per
    validation by on_validation_epoch_end. Not in Lightning's sanity check (its logs are thrown away)."""
    p = probe_config(self.cfg)
    if p is None or self.trainer.sanity_checking:
      return
    probe = self.__dict__.setdefault("_probe", {})
    rows = probe.setdefault(stage, [])
    k = min(int(p.volumes) - sum(int(r["n"]) for r in rows), int(batch["batch_size"]))
    if k <= 0:
      return
    image, hit, seeds, _ = self.model.inputs(batch, self.device)
    geo = geo_inputs(self.model, batch, self.device, hit)
    vals = self.model.xt_probe(image[:k], hit[:k], batch["x0_raw"][:k], seeds[:k], [float(t) for t in p.ts], float(p.gain_delta),
                               **({} if geo is None else {"geo": geo[:k]}))
    rows.append({"n": k, "vals": vals})

  def _log_probe(self):
    """Logs every set's collected probe values (_diffusion_probe) as <set>/<name>/probe/t<t>/{err_model, err_copy, ratio, gain}:
    err_model, err_copy, gain the means over the probed volumes (those with a valid slot), ratio = mean err_model / mean err_copy;
    and <set>/<name>/probe/n_volumes, how many volumes they are a mean over."""
    probe, self._probe = self.__dict__.get("_probe") or {}, {}
    for stage, rows in probe.items():
      count = None
      for t in rows[0]["vals"]:
        v = {k: torch.cat([r["vals"][t][k] for r in rows]) for k in ("err_model", "err_copy", "gain", "valid")}
        ok = v["valid"] > 0
        count = int(ok.sum())
        if not count:
          continue
        m = {k: float(v[k][ok].mean()) for k in ("err_model", "err_copy", "gain")}
        m["ratio"] = m["err_model"] / m["err_copy"] if m["err_copy"] > 0 else float("nan")
        for k, value in m.items():
          self._log_metric(stage, f"probe/t{t:g}/{k}", value, count)
      if count is not None:
        self._log_metric(stage, "probe/n_volumes", float(count), 1)

  def on_validation_end(self):
    dm = getattr(self.trainer, "datamodule", None)
    if dm is not None and getattr(dm, "validation", None) == "lightning" and hasattr(dm, "reseed_lightning"):
      if not self.trainer.sanity_checking:   # the sanity check doesn't count: the first real one gets the same sample
        dm.lightning_runs += 1
      dm.reseed_lightning()

  def on_validation_epoch_start(self):
    # a fresh bag per validation set at every validation (each splits its volumes evenly over diffusion.val_t), shuffled by an RNG
    # of this validation and set
    self._val_t_bags, self._val_t_rngs = {}, {}
    self._probe = {}   # diffusion.probe: this validation's values per set (_diffusion_probe)

  def on_validation_epoch_end(self):
    if self.__dict__.get("_probe"):
      self._log_probe()

  def _pop_val_t(self, stage):
    """The next timestep of the validation set's bag of diffusion.val_t (refilled, shuffled, when empty). The shuffles of a
    validation are seeded by diffusion.eval_seed and the set's validation seed (GSDataModule.reseed_validation: cfg.seed, the
    validation's index, the set), so at its k-th validation every run -- and a resumed one -- gives each volume the same t."""
    bags = self.__dict__.setdefault("_val_t_bags", {})
    if not bags.get(stage):
      rngs = self.__dict__.setdefault("_val_t_rngs", {})
      if stage not in rngs:
        seed = self.trainer.datamodule.validation_seeds[stage]
        rngs[stage] = np.random.default_rng([int(self.cfg.diffusion.eval_seed), int(seed)])
      bags[stage] = [float(v) for v in rngs[stage].permutation(list(self.cfg.diffusion.val_t))]
    return bags[stage].pop()

  @torch.no_grad()
  def _diffusion_val_t(self, stage, batch):
    """The rendering loss of the x0 prediction at a SHARED timestep per volume (every layer at the same t, as in the sampler), one
    t per volume from the validation set's bag of diffusion.val_t: logs loss/photom_t<t>[_l1|_dssim] over the volumes that got that
    t (t = 1: the 1-step sample, the x0 prediction from pure noise). One forward and one render for the whole batch."""
    B = batch["batch_size"]
    tv = torch.tensor([self._pop_val_t(stage) for _ in range(B)], device=self.device)   # (B,)
    image, hit, seeds, floor = self.model.inputs(batch, self.device)
    geo = geo_inputs(self.model, batch, self.device, hit)
    L = hit.shape[1]
    x0_hat = self.model.training_loss(image, hit, batch["x0_raw"].to(self.device), seeds=seeds, return_pred=True,
                                      t=tv[:, None].expand(B, L), **dead_kw(self.cfg, batch, self.device),
                                      **({} if geo is None else {"geo": geo}))[3]
    per = self._photom_per_volume(batch, prune_dead(self.cfg, batch, self.model.decode(x0_hat, floor)))
    for v in sorted(set(tv.tolist())):
      self._log_photom(stage, per, (tv == v).float(), f"loss/photom_t{v:g}")

  def _step(self, stage, batch, batch_idx, photom_key="loss/photom"):
    B = batch["batch_size"]
    _, V, *_ = batch["views"]["rgb"].shape
    H, W = batch["views"]["rgb"].shape[-2:]

    @ft.wraps(self.log)
    def _log(key, *args, **kwargs):
      name = f"{stage}/{key}" if stage == "train" else f"{stage}/{self.trainer.datamodule.validation}/{key}"
      self.log(name, *args, **kwargs, batch_size=B, add_dataloader_idx=False)

    cfg = self.cfg
    device = self.device

    source_view_idx = 0
    target_view_idx = list(range(1, V))

    # figure out which views we'll render
    render_view_idx = []

    render_source_view_idx = None
    if "source" in cfg.loss.photom["for"]:
      render_source_view_idx = len(render_view_idx)
      render_view_idx += [source_view_idx]

    render_target_view_idx = None
    if "target" in cfg.loss.photom["for"]:
      render_target_view_idx = list(range(len(render_view_idx), len(render_view_idx) + len(target_view_idx)))
      render_view_idx += target_view_idx

    need_render = (
      cfg.loss.photom.l1_weight > 0
      or cfg.loss.photom.dssim_weight > 0
      # or cfg.loss.photom.mask_weight > 0
    )

    if stage == "train":
      self.views_seen += B * len(render_view_idx)
      self.pixels_seen += B * len(render_view_idx) * H * W

    # Per-item background compositing (loss.background): train-stage only,
    # and only affects this render/loss computation -- _preview_entry
    # (panels/orbit videos) never calls model_forward, so visualizations are
    # unaffected regardless of this setting.
    bg_colors = None
    if stage == "train" and cfg.loss.background == "random":
      bg_colors = torch.rand(B, 3, device=device)
    elif stage == "train" and cfg.loss.background == "white":
      bg_colors = torch.ones(B, 3, device=device)

    # forward pass
    model_pred = model_forward(
      self.model,
      batch,
      need_render=need_render,
      render_view_idx=render_view_idx,
      bg_colors=bg_colors,
      device=device,
    )
    pred_rgb = model_pred["rgb"]

    # loss
    loss = torch.zeros((), device=device)
    out = {}

    # photometric losses
    gt_rgb = premultiplied(batch["views"], render_view_idx)
    gt_alpha = batch["views"]["alpha"][:, render_view_idx]
    if bg_colors is not None:
      # gt_rgb is premultiplied now (like the render), so recompositing onto a
      # different background is just += bg*(1-alpha). Same bg_colors the pred
      # render above used, so pred/gt are compared on a matching background.
      gt_rgb = gt_rgb + bg_colors[:, None, :, None, None] * (1.0 - gt_alpha)

    def _splatter_metric(metric_name, metric_full):
      """
      metric_full: (B,V,...)
      """
      _log(f"{metric_name}", metric_full.mean().detach())
      if render_source_view_idx is not None:
        _log(
          f"{metric_name}/source",
          metric_full[:,render_source_view_idx].mean().detach(),
        )
      if render_target_view_idx is not None:
        _log(
          f"{metric_name}/targets",
          metric_full[:,render_target_view_idx].mean().detach(),
        )

    RV = len(render_view_idx)

    def f(a):
      return rearrange(a, "b v ... -> (b v) ...")
    def g(a):
      return rearrange(a, "(b v) ... -> b v ...", b=B, v=RV)

    # TODO: Maybe integrate alpha into the loss function somehow? Maybe not?

    # TODO: LPIPS loss.

    ## L1 loss
    photom_loss = torch.zeros((), device=device)
    if cfg.loss.photom.l1_weight > 0:
      _photom_l1 = g((f(pred_rgb) - f(gt_rgb)).abs()) # (B,V,C,H,W)
      _splatter_metric(f"{photom_key}_l1", _photom_l1)
      photom_loss = photom_loss + cfg.loss.photom.l1_weight * _photom_l1.mean()

    ## D-SSIM Loss
    if cfg.loss.photom.dssim_weight > 0:
      _photom_dssim = g(self.dssim(f(pred_rgb), f(gt_rgb))) # (B,V,C,H,W)
      _splatter_metric(f"{photom_key}_dssim", _photom_dssim)
      photom_loss = photom_loss + cfg.loss.photom.dssim_weight * _photom_dssim.mean()

    for name, v in image_quality(pred_rgb, gt_rgb, gt_alpha).items():   # (B, V): psnr, fg_psnr, bg_l1
      _splatter_metric(f"{photom_key}_{name}", v)
    _log(photom_key, photom_loss.detach())
    loss = loss + photom_loss

    # regularization

    ## scale regularization
    scale_reg = torch.zeros((), device=device)
    if cfg.loss.scale_reg_weight > 0:
      scale_reg = pipe(
        model_pred["gauss"]["scale"],
        lambda a: rearrange(a, "b ... -> b (...)"),
        lambda a: a[a > cfg.loss.scale_reg_thresh],
        lambda a: a.mean() if a.numel() > 0 else torch.zeros((), device=device),
      )

      loss = loss + cfg.loss.scale_reg_weight * scale_reg
      _log("loss/scale_reg", scale_reg.detach())

    ## mean offset regularization
    # L2 penalty on the predicted offset itself (not the resolved position),
    # pulling Gaussians back toward their depth-peel anchor -- same term as
    # 3dgs-paper-repro's fit_3dgs.py mean_offset_reg_weight. Train stage
    # only, like there. Averaged over valid (hit) Gaussians only, so the
    # weight doesn't get diluted by the (many) empty pixels/layers.
    if (
      stage == "train"
      and "offset" in model_pred["gauss"]
      and cfg.loss.mean_offset_reg_weight > 0
    ):
      hit = batch["source"]["hit"].to(device) # (B,L,H,W)
      offset_sq = model_pred["gauss"]["offset"].pow(2).sum(dim=2) # (B,L,H,W)
      mean_offset_reg = offset_sq[hit].mean() if hit.any() else torch.zeros((), device=device)
      loss = loss + cfg.loss.mean_offset_reg_weight * mean_offset_reg
      _log("loss/mean_offset_reg", mean_offset_reg.detach())

    _log("loss", loss.detach())
    out["loss"] = loss

    return out

  def _preview_entry(self, item, with_layers=True):
    """One stage's {"gauss","scene_scale","views"} entry for
    preview_entries() below, computed from a SINGLE fixed dataset item
    (a fixed dataset item of the stage) via this model's own
    forward pass -- in true WORLD space, for module.PanelCallback's
    [GT | render | |diff|] panel and module.OrbitCallback's turntable
    video.

    The model's own Gaussians are natively predicted in the source view's
    own camera frame (see gs_dataset.py's module docstring -- there's no
    Blender world frame available to the model itself, by design, since it
    has to work from a single image with no other scene context). But THIS
    item is a real dataset row with a real recorded camera pose
    (source.pose_gl), so -- purely for this preview/orbit purpose, not
    anything the model itself relies on -- everything below is transformed
    into true Blender world space using that one known pose:
      - Gaussian means: gs_dataset._check_ground_truth_consistency's own
        reprojection formula (already proven there against real ground
        truth, ~1e-5 error).
      - Gaussian quats: gs_dataset.rotate_quats_wxyz, the inverse direction
        of what _load_ground_truth uses (that rotates world->camera; this
        is camera->world).
      - The whole supervision-set viewmats: recovered algebraically from
        that same pose and the existing source-relative viewmats
        (gs_dataset.relative_viewmats) -- world_viewmat[i] == viewmat[i] @
        inv(source_c2w_cv) -- no change to gs_dataset.py needed, target
        views' raw poses were never stored and don't need to be.
    This is what lets module.OrbitCallback stay fully generic: it never
    has to know this source-camera-frame-vs-world distinction exists.

    NOTE(andrei): Not sure if setting model to eval is the right move here,
    but gonna do it for now."""
    batch = collate_with_batch_size([item])
    device = self.device
    with set_mode(self.model, "eval"), torch.no_grad():
      gauss = self.model(model_inputs(self.model, batch, device))
      flat = next(flatten_gaussians(
        batch["batch_size"], gauss,
        batch["source"]["xyz_cam"].to(device), batch["source"]["hit"].to(device),
      ))
    flat["sh_degree"] = self.model.max_sh_degree

    # Unflattened (pre-flatten_gaussians) per-layer snapshot, for
    # module.ScaleLayersCallback -- `gauss` here is still the raw decoder
    # output (batch dim intact, one layer axis per Gaussian field), never
    # mutated by the flatten/world-space-transform steps below. batch dim
    # is 1 (single fixed preview item), so index it out: each field is
    # (L,C,H,W), matching flatten_gaussians' own per-item slicing.
    # (with_layers=False: left out, it is ~120 MB per object -- only ScaleLayersCallback reads it, and only
    # for the first object of a stage)
    gauss_layers = None
    if with_layers:
      gauss_layers = {k: v[0].detach() for k, v in gauss.items()}
      gauss_layers["hit"] = batch["source"]["hit"][0]

    # world <- source-camera-frame, from this item's own known real pose.
    pose_gl_np = batch["source"]["pose_gl"][0].numpy()
    c2w_cv = pose_gl_np @ OPENGL_TO_OPENCV

    means_np = flat["means"].detach().cpu().numpy()
    means_h = np.concatenate([means_np, np.ones((len(means_np), 1), np.float32)], axis=-1)
    flat["means"] = torch.from_numpy((means_h @ c2w_cv.T)[:, :3].astype(np.float32)).to(device)

    quats_np = flat["quats"].detach().cpu().numpy()
    quats_world = rotate_quats_wxyz(quats_np, c2w_cv[:3, :3])
    flat["quats"] = torch.from_numpy(quats_world.astype(np.float32)).to(device)

    v = batch["views"]
    viewmat_np = v["viewmat"][0].numpy()               # (V,4,4), source-relative
    world_viewmat = viewmat_np @ np.linalg.inv(c2w_cv)  # (V,4,4), true world-to-camera

    return {
      "mesh_index": int(item["mesh_index"]) if "mesh_index" in item else None,   # for the orbit grid's caption
      "gauss": flat,
      **({"gauss_layers": gauss_layers} if gauss_layers is not None else {}),
      # scene_scale: the source camera's own real distance from the world
      # origin -- module.OrbitCallback's orbit radius (matches
      # the deleted fit_gsplat.py's scene_scale: norm of a capture camera's
      # own world position).
      "scene_scale": float(np.linalg.norm(pose_gl_np[:3, 3])) or 1.0,
      "views": {
        "viewmat": torch.from_numpy(world_viewmat.astype(np.float32)).to(device),
        "K": v["K_image"][0].to(device),
        "width": v["rgb"].shape[-1],
        "height": v["rgb"].shape[-2],
        "gt_rgb": v["rgb"][0].to(device),
      },
    }

  def _preview_indices(self, ds):
    """Dataset indices of the preview objects, in a fixed order: ds[0] first (what the single-object preview
    has always used), then the first view of every OTHER mesh in the order the meshes first appear -- so the
    objects of a grid are distinct meshes, and any prefix of the list is the same whatever its length."""
    df = getattr(getattr(ds, "volumes", None), "df", None)
    if df is not None and {"mesh_id", "view_idx"} <= set(df.columns):
      mesh, view = df["mesh_id"].to_list(), df["view_idx"].to_list()
      best = {}
      for i, (m, v) in enumerate(zip(mesh, view)):
        if m not in best or v < best[m][0]:
          best[m] = (v, i)
      return [0] + [best[m][1] for m in dict.fromkeys(mesh) if m != mesh[0]]
    return list(range(len(ds)))

  def _preview_datasets(self):
    dm = self.trainer.datamodule
    return {stage: ds for stage, ds in {"train": dm.train_ds, **dm.val_datasets}.items() if len(ds) > 0}

  def preview_stages(self):
    """The stages that have preview objects: "train", then each val set. See module.py's comment block
    for the contract."""
    return list(self._preview_datasets())

  def preview_entries(self, stage, count=1, with_layers=False):
    """A generator of up to `count` entries of a stage -- distinct meshes (see _preview_indices), each its own
    _preview_entry() call, made when the generator reaches it and kept by nothing here: the consumer holds at
    most the one it is working on. Nothing is cached between calls. with_layers: the first entry also carries
    gauss_layers (module.ScaleLayersCallback), which is ~120 MB."""
    ds = self._preview_datasets()[stage]
    for rank, i in enumerate(self._preview_indices(ds)[:count]):
      yield self._preview_entry(ds[i], with_layers=with_layers and rank == 0)


def torch_seed(cfg):
  """The torch seed: train_seed -- the training randomness alone (weights init, noise, data order), a replicate of a run on the
  same splits -- or, when it is null or absent, seed (which the train/val splits always use)."""
  train_seed = OmegaConf.select(cfg, "train_seed", default=None)
  return int(cfg.seed if train_seed is None else train_seed)


@hydra.main(version_base=None, config_path="conf", config_name="train_gs")
def main(cfg: DictConfig) -> None:
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
  torch.manual_seed(torch_seed(cfg))
  torch.autograd.set_detect_anomaly(cfg.torch_detect_anomaly)

  # The run's events by name (module.Events): fired by cfg.events' cadences and the scheduler's
  # trough_event, read by the callbacks with a trigger_event. Set first: everything that names an event
  # registers itself with it as it is built.
  events = Events(OmegaConf.to_container(cfg.events, resolve=True))
  events.make_current()

  datamodule = GSDataModule(cfg)
  datamodule.setup()
  if OmegaConf.select(cfg, "stats_only", default=False):
    log.info("stats_only: the datasets and the x0 statistics are built, exiting")
    return

  with open_dict(cfg):
    # TODO: Grad accum logic
    cfg.total_steps = len(datamodule.train_dataloader()) * cfg.trainer.max_epochs

  model = GSLightningModule(cfg, datamodule.diffusion_stats)

  # Stashed into cfg (not just logged) so it lands in wandb's persisted run
  # config below (OmegaConf.to_container(cfg, ...)) -- unlike the console-only
  # "Total params" line from Lightning's own ModelSummary table, this is
  # queryable after the fact. open_dict since Hydra's cfg is struct-locked by
  # default (adding a key not in the yaml schema would otherwise raise
  # ConfigAttributeError).
  with open_dict(cfg):
    cfg.model.num_params = sum(p.numel() for p in model.parameters())

  # A TrainClock stops the run after max_seconds of training time; a time-driven LR scheduler
  # (sched=time_wsd, module.TimeWSD) reads the same clock, which configure_optimizers hands it; so do
  # triggers with an every_n_seconds cadence (the clock then only counts, if max_seconds is null)
  clock = None
  if cfg.sched is not None and needs_clock(hydra.utils.instantiate(cfg.sched)) and cfg.max_seconds is None:
    raise SystemExit("this LR scheduler is driven by the training time: set max_seconds")
  specs = [OmegaConf.select(cb, "trigger_event") for cb in cfg.callbacks.values() if cb is not None] + list(cfg.events.values())
  seconds_cadence = any(isinstance(spec, DictConfig) and spec.get("every_n_seconds") is not None for spec in specs)
  if cfg.max_seconds is not None or seconds_cadence:   # no max_seconds: the clock only counts
    clock = TrainClock(max_seconds=cfg.max_seconds, sync=speedup(cfg, "clock_sync"))
  model.clock = clock

  logger = False
  if cfg.wandb.mode != "disabled":
    tags: list[str] = OmegaConf.to_container(cfg.wandb.tags, resolve=True)

    # NOTE(andrei): Ensure that there's a tag to easily distinguish these runs
    # from others, and that it's the first tag that shows up.
    tag = "3dgs-model"
    with ctl.suppress(ValueError):
      tags.remove(tag)
    tags = [tag, *tags]

    resume = cfg.wandb.get("resume")
    wandb_run = wandb.init(
      project=cfg.wandb.project,
      mode=cfg.wandb.mode,
      tags=tags,
      name=cfg.wandb.name,
      id=cfg.wandb.get("id"),
      resume=resume,
      # a resumed run's config already has values: it is updated below, allowing changes
      config=None if resume else OmegaConf.to_container(cfg, resolve=True),
    )
    if resume:   # the resumed run's config takes this segment's values (e.g. the extended max_seconds, ckpt_path)
      wandb_run.config.update(OmegaConf.to_container(cfg, resolve=True), allow_val_change=True)
    logger = ProgressWandbLogger(
      experiment=wandb_run,
      progress_fn=lambda: {
        "views_seen": model.views_seen, "pixels_seen": model.pixels_seen,
        **({} if clock is None else {"train_seconds": clock.seconds()}),
      },
      step_fn=lambda: _completed_steps(model.trainer, model),
    )

  callbacks = list(hydra.utils.instantiate(cfg.callbacks).values())
  callbacks = [events, *callbacks]   # before every consumer: see module.Events
  if clock is not None:
    callbacks = [clock, *callbacks, clock.tail()]   # first and last: see module.TrainClock

  trainer = pl.Trainer(
    **OmegaConf.to_container(cfg.trainer, resolve=True),
    logger=logger,
    callbacks=callbacks,
    plugins=[SameDirCheckpointIO()],   # checkpoints written next to their destination, not through /tmp
  )
  with timed("train"):
    trainer.fit(model, datamodule=datamodule, ckpt_path=cfg.ckpt_path)


if __name__ == "__main__":
  main()
