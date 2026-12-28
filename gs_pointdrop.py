"""diffusion.point_drop: a training regularizer -- every training step, points of the source point cloud (depth-peel hit slots) are
removed, so the model can't tie its Gaussians to one exact point cloud. Not masked modelling: a removed point is gone (no hit:
the network input there is what a no-hit slot gets, the diffusion.fill fill included, it is not rendered, token packing follows
the new hit mask); the photometric target image is unchanged. Validation / sampling: nothing removed.

Depth-peel consistency (layer k at a pixel = the k-th surface along the ray):
  truncate  the selected slot at layer k AND every deeper slot of that pixel go (the ray stops early);
  repeel    only the selected slot goes; the deeper slots of the pixel move up one layer (k+1 -> k, ...; the last becomes no-hit):
            the depth peel of the cloud without that point (the surface beyond the peel's last layer is not known). Everything
            moves with its point: the hit mask, the anchors (xyz_cam), the x0 target (offsets are relative to their own anchor:
            unchanged), the fill's free mask.
Selection:
  all   every hit slot can be a seed; rate = the fraction of the sample's hit slots actually REMOVED (truncate: the cascaded deeper
        slots counted): per sample a uniform u per hit slot, v = u (repeel) or the running minimum of u down the column
        (truncate: a slot goes iff some slot at or above it is a seed), and the round(rate N) smallest v go (ties: a whole
        cascade, so slightly more) -- the seed probability calibrated per sample, exactly;
  dead  seeds = each dead slot (fitted opacity < opacity_threshold) with probability rate; truncate also removes the visible slots
        behind them (logged).
On the device, after the sparse-x0 scatter and BEFORE the fill (on_after_batch_transfer); a seeded generator per global step."""

import numpy as np
import torch

POINT_DROP_DEFAULTS = dict(mode="off", select="all", rule="truncate", rate=0.1, opacity_threshold=0.01)
SELECTS = ("all", "dead")
RULES = ("truncate", "repeel")


def normalize_point_drop(d):
  d = {**POINT_DROP_DEFAULTS, **dict(d or {})}
  unknown = sorted(set(d) - set(POINT_DROP_DEFAULTS))
  if unknown:
    raise ValueError(f"diffusion.point_drop: unknown keys {unknown}")
  d["mode"] = "off" if d["mode"] in (False, None) else ("on" if d["mode"] is True else str(d["mode"]))
  if d["mode"] not in ("off", "on"):
    raise ValueError(f"diffusion.point_drop.mode must be off or on, got {d['mode']!r}")
  if d["select"] not in SELECTS:
    raise ValueError(f"diffusion.point_drop.select must be one of {SELECTS}, got {d['select']!r}")
  if d["rule"] not in RULES:
    raise ValueError(f"diffusion.point_drop.rule must be one of {RULES}, got {d['rule']!r}")
  d["rate"], d["opacity_threshold"] = float(d["rate"]), float(d["opacity_threshold"])
  if not 0 < d["rate"] < 1:
    raise ValueError(f"diffusion.point_drop.rate must be in (0, 1), got {d['rate']}")
  return d


def point_drop_on(d):
  return normalize_point_drop(d)["mode"] == "on"


def removed_mask(hit, pd, generator, dead=None):
  """hit (B, L, H, W) bool -> (removed (B, L, H, W) bool: the slots that stop being hits, seeds (B, L, H, W) bool). dead: the dead
  slots (select dead)."""
  b, l = hit.shape[:2]
  if pd["select"] == "dead":
    if dead is None:
      raise ValueError("point_drop select dead: the batch has no dead mask (drop_dead)")
    seeds = dead & hit & (torch.rand(hit.shape, device=hit.device, generator=generator) < pd["rate"])
    removed = (torch.cumsum(seeds.int(), 1) > 0) & hit if pd["rule"] == "truncate" else seeds
    return removed, seeds
  u = torch.where(hit, torch.rand(hit.shape, device=hit.device, generator=generator), torch.full(hit.shape, 2.0, device=hit.device))
  v = torch.cummin(u, 1).values if pd["rule"] == "truncate" else u
  v = torch.where(hit, v, torch.full_like(v, 2.0))                   # (no-hit slots under a seed: not counted, not removed)
  n = hit.reshape(b, -1).sum(1)
  k = torch.round(n.double() * pd["rate"]).long()
  vf = v.reshape(b, -1)
  srt = torch.sort(vf, 1).values
  thr = srt.gather(1, (k - 1).clamp_min(0)[:, None])                  # the k-th smallest v of the sample
  removed = hit & (v <= thr.view(b, 1, 1, 1)) & (k > 0).view(b, 1, 1, 1)
  seeds = removed & (u <= thr.view(b, 1, 1, 1))
  return removed, seeds


def _repeel_field(t, keep, dim, fill):
  """t with its layer axis `dim` compacted: per pixel the kept slots moved up in order (keep (B, L, H, W) broadcast to t at dim),
  the freed layers at the bottom `fill`."""
  l = keep.shape[1]
  pos = torch.where(keep, torch.cumsum(keep.long(), 1) - 1, l)       # (B, L, H, W): each kept slot's new layer, the rest -> l
  shape = list(t.shape)
  shape[dim] = l + 1
  out = torch.full(shape, fill, dtype=t.dtype, device=t.device)
  idx = pos
  if dim == 2:                       # (B, C, L, H, W)
    idx = pos[:, None].expand(t.shape[0], t.shape[1], *pos.shape[1:])
  elif t.dim() == 5:                 # (B, L, H, W, C)
    idx = pos[..., None].expand(*pos.shape, t.shape[-1])
  out.scatter_(dim, idx, t)          # (the dropped slots all write into the extra layer l: discarded)
  return out.narrow(dim, 0, l)


def apply_drop(batch, removed, rule):
  """The batch with its removed slots gone (in place on the batch dict, also returned): hit, xyz_cam (NaN at no-hit), x0_raw (0 at
  no-hit: the encoding's, so the fill sees a plain no-hit slot), fill_free; repeel: the deeper slots moved up."""
  src = batch["source"]
  hit = src["hit"]
  if rule == "truncate":
    keep = hit & ~removed
    src["hit"] = keep
    src["xyz_cam"] = torch.where(removed[..., None], torch.full_like(src["xyz_cam"], float("nan")), src["xyz_cam"])
    if "x0_raw" in batch:
      batch["x0_raw"] = torch.where(removed[:, None], torch.zeros_like(batch["x0_raw"]), batch["x0_raw"])
    if "fill_free" in batch:
      batch["fill_free"] = batch["fill_free"] & keep
    return batch
  keep = hit & ~removed
  src["hit"] = _repeel_field(keep, keep, 1, False)
  src["xyz_cam"] = _repeel_field(src["xyz_cam"], keep, 1, float("nan"))
  if "x0_raw" in batch:
    batch["x0_raw"] = _repeel_field(batch["x0_raw"], keep, 2, 0)
  if "fill_free" in batch:
    batch["fill_free"] = _repeel_field(batch["fill_free"] & keep, keep, 1, False)
  return batch


def generator_for(device, seed, step):
  """The step's seeded generator (a function of the run's seed and the global step: reproducible)."""
  g = torch.Generator(device=device)
  g.manual_seed(int(np.random.SeedSequence([int(seed) & 0xFFFFFFFF, int(step), 0x7064]).generate_state(1)[0]))
  return g


def point_drop_batch(batch, pd, generator):
  """Removes points from a training batch (on its device) -> the batch, with "point_drop_stats" {name: tensor}: the realized removed
  fraction of the hit slots (overall and per layer, of the layer's original hits), the seed fraction, and (select dead) the
  removed visible (non-dead) slots' fraction of all hits."""
  dead = batch.pop("drop_dead", None)
  hit = batch["source"]["hit"]
  if dead is not None:
    dead = dead.to(hit.device, torch.bool)
  removed, seeds = removed_mask(hit, pd, generator, dead)
  n = hit.sum().clamp_min(1).float()
  stats = {"removed_frac": removed.sum() / n, "seed_frac": seeds.sum() / n}
  for k in range(hit.shape[1]):
    stats[f"removed_frac_L{k}"] = removed[:, k].sum() / hit[:, k].sum().clamp_min(1).float()
  if dead is not None:
    stats["dead_frac"] = (dead & hit).sum() / n
    stats["visible_removed_frac"] = (removed & ~dead).sum() / n
  apply_drop(batch, removed, pd["rule"])
  batch["point_drop_stats"] = {k: v.detach().float() for k, v in stats.items()}
  return batch
