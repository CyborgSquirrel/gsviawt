"""Fast per-step loop of anchored_3dgs.py's combined fit and per-view fine-tune (fit_anchored.py with fast_step=true;
bla/fit_speed/step/README.md). The same math as the reference loops (anchored_3dgs.fit_combined / finetune), restructured for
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
loss.background black | color (noise: use the reference loop). API: CombinedStep / FinetuneStep (one optimizer step each),
fit_combined / finetune (drop-ins for anchored_3dgs's), view_index, gather_view, rasterize."""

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
  return bool(cfg.get("render_packed", True)) if packed is None else bool(packed)


def view_index(anchors_t, n_levels):
  """Per training view (anchors_t's order): (idx (N_v,) anchor of each slot, lidx (N_v,) = idx * n_levels + level, its row in the
  flattened (A * n_levels) leveled params, pos (N_v, 3) the anchors' positions, a constant)."""
  out = []
  for idx, lev in zip(anchors_t["labels"], anchors_t["levels"]):
    idx = idx.long().contiguous()
    out.append((idx, (idx * int(n_levels) + lev.long()).contiguous(), anchors_t["pos"].index_select(0, idx).contiguous()))
  return out


def gather_view(params, idx, lidx, pos):
  """One view's activated render inputs from the per-anchor params: (means, unit quats, scales, opacities, sh0 colours (N,1,3)) =
  anchored_3dgs.gather + fit_3dgs.render's activations, by index_select (see the module docstring)."""
  means = pos + params["offset"].index_select(0, idx)
  quats = F.normalize(params["quats"].index_select(0, idx), dim=-1)
  scales = torch.exp(params["scales"].view(-1, 3).index_select(0, lidx))
  opac = torch.sigmoid(params["opacities"].view(-1).index_select(0, lidx))
  return means, quats, scales, opac, params["sh0"].index_select(0, idx)


def flat_inputs(flat):
  """A flattened subset's (anchored_3dgs.view_params dict) activated render inputs, as fit_3dgs.render computes them."""
  return (flat["means_original"] + flat["offset"], F.normalize(flat["quats"], dim=-1), torch.exp(flat["scales"]),
          torch.sigmoid(flat["opacities"]), flat["sh0"])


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

  def _optimize(self, inputs, it, cam, bg):
    c = self.cams
    rgb, alpha = rasterize(*inputs, c.viewmat[cam:cam + 1], c.K[cam:cam + 1], c.W, c.H, packed=self.packed)
    photo = sfast.photometric_color(rgb, alpha, c.gt[cam], c.alpha[cam], bg, self.lam)
    self.og["lr"] = self.offset_lr * an.exp_factor(it, self.steps, self.lr_start, self.lr_end)
    self.opt.zero_grad(set_to_none=True)
    photo.backward()
    self.opt.step()
    return photo.detach()


class CombinedStep(_Step):
  """One optimizer step of the combined fit: step(it, sv, cam, bg) renders view sv's subset into camera cam over background bg
  (3,), takes the photometric loss, sets the offset lr of 1-indexed step it and steps the fused AdamW. -> photometric (detached
  0-d device tensor). params: per-anchor (anchored_3dgs.init_params, requires_grad), updated in place."""

  def __init__(self, params, anchors_t, cams, cfg, scene_extent, packed=None, fused=True):
    super().__init__(params, cams, cfg, scene_extent, cfg.combined.steps, cfg.combined.offset_lr_start,
                     cfg.combined.offset_lr_end, packed, fused)
    self.views = view_index(anchors_t, params["scales"].shape[1])

  def step(self, it, sv, cam, bg):
    return self._optimize(gather_view(self.params, *self.views[sv]), it, cam, bg)


class FinetuneStep(_Step):
  """One optimizer step of a view's fine-tune: step(it, cam, bg). flat: anchored_3dgs.view_params's dict, its PARAM_KEYS tensors
  set to requires_grad here and updated in place (means_original frozen)."""

  def __init__(self, flat, cams, cfg, scene_extent, packed=None, fused=True):
    for k in an.PARAM_KEYS:
      flat[k].requires_grad_(True)
    super().__init__(flat, cams, cfg, scene_extent, cfg.finetune.steps, cfg.finetune.pos_lr_start, cfg.finetune.pos_lr_end,
                     packed, fused)

  def step(self, it, cam, bg):
    return self._optimize(flat_inputs(self.params), it, cam, bg)


def _logs(steps, dev):
  return torch.empty(int(steps), device=dev)


def fit_combined(params, anchors_t, cams, cfg, scene_extent, rng, log_step=None, gen=None, packed=None):
  """Drop-in for anchored_3dgs.fit_combined (same arguments, in-place result, returns)."""
  st = CombinedStep(params, anchors_t, cams, cfg, scene_extent, packed)
  views = list(range(len(cams)))
  draws = [(int(rng.choice(views)), int(rng.choice(views))) for _ in range(st.steps)]   # the reference's order: sv, cam, sv, ...
  photo_log = _logs(st.steps, cams.gt.device)
  for it, (sv, cam) in enumerate(draws, 1):
    photo = st.step(it, sv, cam, st.draw_bg(gen))
    photo_log[it - 1] = photo
    if log_step is not None:
      log_step(it, photo, photo)
  p = photo_log.cpu().numpy()
  return p, p.copy()


def finetune(flat, cams, cfg, scene_extent, rng, log_step=None, gen=None, packed=None):
  """Drop-in for anchored_3dgs.finetune (same arguments, in-place result, returns)."""
  st = FinetuneStep(flat, cams, cfg, scene_extent, packed)
  views = list(range(len(cams)))
  draws = [int(rng.choice(views)) for _ in range(st.steps)]
  photo_log = _logs(st.steps, cams.gt.device)
  for it, cam in enumerate(draws, 1):
    photo = st.step(it, cam, st.draw_bg(gen))
    photo_log[it - 1] = photo
    if log_step is not None:
      log_step(it, photo, photo)
  for k in an.PARAM_KEYS:
    flat[k] = flat[k].detach()
  p = photo_log.cpu().numpy()
  return p, p.copy()
