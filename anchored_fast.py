"""Fast per-step loop of anchored_3dgs.py's combined fit and per-view fine-tune (fit_anchored.py fast_step, default true, with
render_packed default false, since the validation in bla/fit_speed/step/README.md). The same math as the reference loops (anchored_3dgs.fit_combined / finetune), restructured for
speed; equal to float rounding (tests/test_anchored_fast.py; full fits differ from the reference by no more than the reference
from its own rerun, gsplat's backward being nondeterministic):
  - gather: a view's subset by index_select on flat views of the per-anchor params (scales (A,L,3) -> (A*L,3) at idx*L+lev,
    opacities (A,L) -> (A*L,)); the anchors' positions of each view gathered once up front. A view's slots hit distinct anchors
    (collision-free merge), so the backward (index_add into zeros) is bit-identical to the reference's index_put(accumulate).
  - render: gsplat.rasterization on the activated subset without the output clamps and without the shN concat (sh_degree 0);
    the clamps move into the compiled loss
  - photometric: smooth_fast.photometric_color (background compositing + clamps + 0.8 L1 + 0.2 separable D-SSIM, one compiled
    graph; the render is (1,H,W,3) every step, so it never recompiles across views of different subset size)
  - optimizer: ONE fused AdamW with five param groups (smooth_fast.make_fused_adamw; weight decay only on the offsets) instead of
    five optimizers; dense over every anchor, as the reference (unvisited anchors' moments decay the same way)
  - draws: the (subset view, camera) pairs of every step drawn up front from the same numpy rng in the same order; the colour
    background one torch.rand(3) per step from the same generator, as the reference; losses into preallocated device tensors
  - host syncs per step: only gsplat's own (tile-intersection count; + nnz in packed mode)
loss.background black | color (noise: use the reference loop). The fit-time smoothness hook (anchored_3dgs.SmoothPenalty, config
`smooth`; also anchored_3dgs.ScaleReg / a list of penalties, via anchored_3dgs.penalty_term) is supported: its term is computed on the same raw subset and added at the same point of the step as in the reference.
API: CombinedStep / FinetuneStep (one optimizer step each), fit_combined / finetune (drop-ins for anchored_3dgs's), view_index,
gather_raw / activate / gather_view, rasterize."""

import numpy as np
import torch
import torch.nn.functional as F

import anchored_3dgs as an
import smooth_fast as sfast

BACKGROUNDS = ("black", "color")


def _background(cfg):
  bg = an.check_background(cfg)
  if bg not in BACKGROUNDS:
    raise ValueError(f"fast_step supports loss.background {BACKGROUNDS}, got {bg!r} (set fast_step=false)")
  return bg


def _packed(cfg, packed):
  return bool(cfg.get("render_packed", False)) if packed is None else bool(packed)


def view_index(anchors_t, n_levels):
  """Per training view (anchors_t's order): (idx (N_v,) anchor of each slot, lidx (N_v,) = idx * n_levels + level, its row in the
  flattened (A * n_levels) leveled params, pos (N_v, 3) the anchors' positions, a constant)."""
  out = []
  for idx, lev in zip(anchors_t["labels"], anchors_t["levels"]):
    idx = idx.long().contiguous()
    out.append((idx, (idx * int(n_levels) + lev.long()).contiguous(), anchors_t["pos"].index_select(0, idx).contiguous()))
  return out


def gather_raw(params, idx, lidx, pos):
  """One view's subset from the per-anchor params, unactivated: (means, quats, log-scales, opacity logits, sh0 (N,1,3)) =
  anchored_3dgs.gather's values, by index_select (see the module docstring)."""
  return (pos + params["offset"].index_select(0, idx), params["quats"].index_select(0, idx),
          params["scales"].view(-1, 3).index_select(0, lidx), params["opacities"].view(-1).index_select(0, lidx),
          params["sh0"].index_select(0, idx))


def activate(means, quats, scales, opac, sh0):
  """fit_3dgs.render's activations: (means, unit quats, exp scales, sigmoid opacities, sh0 colours)"""
  return means, F.normalize(quats, dim=-1), torch.exp(scales), torch.sigmoid(opac), sh0


def gather_view(params, idx, lidx, pos):
  """One view's activated render inputs: activate(*gather_raw(...))."""
  return activate(*gather_raw(params, idx, lidx, pos))


def _pen_params(raw):
  """the raw subset as the render-params dict anchored_3dgs.SmoothPenalty.term reads (means, quats, scales, opacities)"""
  return {"means": raw[0], "quats": raw[1], "scales": raw[2], "opacities": raw[3]}


def flat_raw(flat):
  """A flattened subset's (anchored_3dgs.view_params dict) unactivated render inputs (anchored_3dgs.flat_render_params' values)."""
  return flat["means_original"] + flat["offset"], flat["quats"], flat["scales"], flat["opacities"], flat["sh0"]


def flat_inputs(flat):
  return activate(*flat_raw(flat))


def rasterize(means, quats, scales, opac, colors, viewmat, K, W, H, packed=True):
  """gsplat.rasterization of activated inputs, sh_degree 0, RAW outputs (no clamps): (rgb (1,H,W,3) over black, alpha (1,H,W,1))."""
  import gsplat
  rgb, alpha, _ = gsplat.rasterization(means=means, quats=quats, scales=scales, opacities=opac, colors=colors, sh_degree=0,
                                       viewmats=viewmat, Ks=K, width=W, height=H, render_mode="RGB", packed=packed)
  return rgb, alpha


class _Step:
  """Shared: fused AdamW over params (dict, PARAM_KEYS order), the offset lr schedule, the photometric step."""

  def __init__(self, params, cams, cfg, scene_extent, steps, lr_start, lr_end, packed=None, fused=True):
    self.params, self.cams = params, cams
    self.background = _background(cfg)
    self.packed = _packed(cfg, packed)
    self.lam = float(cfg.loss.lambda_dssim)
    lrs = {k: float(cfg.lr[k]) for k in an.PARAM_KEYS}
    lrs["offset"] *= scene_extent
    self.offset_lr = lrs["offset"]
    self.steps, self.lr_start, self.lr_end = int(steps), float(lr_start), float(lr_end)
    self.opt, gi = sfast.make_fused_adamw({k: params[k] for k in an.PARAM_KEYS}, lrs, cfg.lr.offset_weight_decay, fused=fused)
    self.og = self.opt.param_groups[gi["offset"]]
    self.black = torch.zeros(3, device=cams.gt.device)

  def draw_bg(self, gen):
    """The step's background: one torch.rand(3) from gen (color, as the reference's step_target), zeros (black, no draw)."""
    if self.background == "black":
      return self.black
    return torch.rand(3, device=self.cams.gt.device, generator=gen)

  def _optimize(self, raw, it, cam, bg, extra=None):
    """-> (photometric, total loss), detached. extra: a callable -> an additional loss term or None (the smoothness hook), called
    where the reference adds it (after the photometric loss and the lr update)."""
    c = self.cams
    rgb, alpha = rasterize(*activate(*raw), c.viewmat[cam:cam + 1], c.K[cam:cam + 1], c.W, c.H, packed=self.packed)
    photo = sfast.photometric_color(rgb, alpha, c.gt[cam], c.alpha[cam], bg, self.lam)
    self.og["lr"] = self.offset_lr * an.exp_factor(it, self.steps, self.lr_start, self.lr_end)
    loss = photo
    t = extra() if extra is not None else None
    if t is not None:
      loss = photo + t
    self.opt.zero_grad(set_to_none=True)
    loss.backward()
    self.opt.step()
    return photo.detach(), loss.detach()


class CombinedStep(_Step):
  """One optimizer step of the combined fit: step(it, sv, cam, bg, smooth=None) renders view sv's subset into camera cam over
  background bg (3,), takes the photometric loss (+ the smoothness hook's term when smooth, an anchored_3dgs.SmoothPenalty, is
  given), sets the offset lr of 1-indexed step it and steps the fused AdamW. -> (photometric, total loss) (detached 0-d device
  tensors). params: per-anchor (anchored_3dgs.init_params, requires_grad), updated in place."""

  def __init__(self, params, anchors_t, cams, cfg, scene_extent, packed=None, fused=True):
    super().__init__(params, cams, cfg, scene_extent, cfg.combined.steps, cfg.combined.offset_lr_start,
                     cfg.combined.offset_lr_end, packed, fused)
    self.views = view_index(anchors_t, params["scales"].shape[1])

  def step(self, it, sv, cam, bg, smooth=None):
    raw = gather_raw(self.params, *self.views[sv])
    extra = None if smooth is None else (lambda: an.penalty_term(smooth, _pen_params(raw), sv, "combined", it, self.steps))
    return self._optimize(raw, it, cam, bg, extra)


class FinetuneStep(_Step):
  """One optimizer step of a view's fine-tune: step(it, cam, bg, smooth=None, view=None) (smooth: the hook, on training view
  `view`'s slots). flat: anchored_3dgs.view_params's dict, its PARAM_KEYS tensors
  set to requires_grad here and updated in place (means_original frozen)."""

  def __init__(self, flat, cams, cfg, scene_extent, packed=None, fused=True):
    for k in an.PARAM_KEYS:
      flat[k].requires_grad_(True)
    super().__init__(flat, cams, cfg, scene_extent, cfg.finetune.steps, cfg.finetune.pos_lr_start, cfg.finetune.pos_lr_end,
                     packed, fused)

  def step(self, it, cam, bg, smooth=None, view=None):
    raw = flat_raw(self.params)
    extra = None if smooth is None else (lambda: an.penalty_term(smooth, _pen_params(raw), view, "finetune", it))
    return self._optimize(raw, it, cam, bg, extra)


def _logs(steps, dev):
  return torch.empty(int(steps), device=dev)


def fit_combined(params, anchors_t, cams, cfg, scene_extent, rng, log_step=None, gen=None, smooth=None, packed=None):
  """Drop-in for anchored_3dgs.fit_combined (same arguments, in-place result, returns)."""
  st = CombinedStep(params, anchors_t, cams, cfg, scene_extent, packed)
  views = list(range(len(cams)))
  draws = [(int(rng.choice(views)), int(rng.choice(views))) for _ in range(st.steps)]   # the reference's order: sv, cam, sv, ...
  photo_log, loss_log = _logs(st.steps, cams.gt.device), _logs(st.steps, cams.gt.device)
  for it, (sv, cam) in enumerate(draws, 1):
    photo, loss = st.step(it, sv, cam, st.draw_bg(gen), smooth)
    photo_log[it - 1], loss_log[it - 1] = photo, loss
    if log_step is not None:
      log_step(it, photo, loss)
  return photo_log.cpu().numpy(), loss_log.cpu().numpy()


def finetune(flat, cams, cfg, scene_extent, rng, log_step=None, gen=None, smooth=None, view=None, packed=None):
  """Drop-in for anchored_3dgs.finetune (same arguments, in-place result, returns)."""
  st = FinetuneStep(flat, cams, cfg, scene_extent, packed)
  views = list(range(len(cams)))
  draws = [int(rng.choice(views)) for _ in range(st.steps)]
  photo_log, loss_log = _logs(st.steps, cams.gt.device), _logs(st.steps, cams.gt.device)
  for it, cam in enumerate(draws, 1):
    photo, loss = st.step(it, cam, st.draw_bg(gen), smooth, view)
    photo_log[it - 1], loss_log[it - 1] = photo, loss
    if log_step is not None:
      log_step(it, photo, loss)
  for k in an.PARAM_KEYS:
    flat[k] = flat[k].detach()
  return photo_log.cpu().numpy(), loss_log.cpu().numpy()
