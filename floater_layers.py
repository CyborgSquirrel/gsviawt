"""Which depth-peel layer a diffusion sample's floaters come from (conf/floater_layers.yaml).

Reads eval_diffusion.py +save_gaussians=true outputs: per volume <eval>/steps<N>/gaussians/<set>_<volume>.npz holds the fit's
(the decoded target grid) and the sample's Gaussians in the SOURCE camera's frame, flattened over the source's hit slots in
np.nonzero(hit) order (train_gs.flatten_gaussians: (l h w)), so a Gaussian's layer is its slot's depth-peel layer (layer 0 = the
visible surface). "Layer" is the slot's layer, not where the Gaussian ended up: the means are anchor + a predicted offset, so a
hidden-slot Gaussian can sit in front of the surface. The hit mask, the anchors and the views come from gs_dataset._build_item on
the render h5 the eval read the set from (the views' cameras relative to the source camera, as the eval's), with the eval's source
and target views (volumes.csv) plus extra_view_nums of the same mesh (held-out views 45-49).

Per run, set, volume and method (fit; sample at every step count), one jsonl row with, per layer l = 0..5:
  count, opacity (sum), lum (opacity-weighted mean luminance of the RGB colours), front_same_pixel (fraction of the layer's
  Gaussians whose depth is below layer 0's Gaussian at the same pixel, source frame)
and per view (kinds: source / target / extra) and background (white, black), error_shares split by layer:
  share_in, share_out (summed per layer; signed), share_in_pos, share_out_pos (each Gaussian clipped at 0 first), background,
  total, total_in, total_out
and per view, rendering one layer ALONE (alone[0..5]) and all of them (alone[6]):
  alpha_out  sum of the rendered alpha over the pixels outside the GT silhouette dilated by dilate_px (pixel units)
  alpha_in   sum of the rendered alpha inside the GT silhouette
and per view, all Gaussians rendered together with one-hot layer colours (the blending weight each layer gets in the composite):
  weight_in, weight_out  per layer, inside the GT silhouette / outside the dilated silhouette
and per view, the depth test (layer 0 rendered alone gives the surface depth; the surface = its alpha > 0.5 inside the GT
silhouette): the layer 1-5 Gaussians whose centre projects onto the surface and lies in front of it by > front_rel_tol:
  front_count, front_opacity per layer; front_cover (their render alone: mean alpha over the surface pixels), front_lum (their
  render's alpha-weighted mean luminance there), front_share_in (their share_in over white), surface_px
plus top<k>_layers: the layer histogram of the top-k Gaussians by share_out over white summed over all views, and the check:
  fg_psnr of the target views (rendered as eval_diffusion.render does, over black, premultiplied GT) against volumes.csv.
Then pictures/<set>_<volume>.png for a few volumes (the largest share_out): GT, render, layer 0 alone, layers 1-5 alone, the top-k
share_out Gaussians alone and the render without them, all over white."""
import csv
import json
import os
import time

import gsplat
import h5py
import hydra
import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

import gs_dataset
from error_shares import composite_gt, error_shares, render, sh_dc_to_rgb

KEYS = ("means", "quats", "scales", "opacities", "colors")
BGS = {"white": [1.0, 1.0, 1.0], "black": [0.0, 0.0, 0.0]}
LUMA = (0.299, 0.587, 0.114)


def read_volumes(path, limit):
  """volumes.csv -> {set: [{volume, mesh, source_view, target_views, fit, sample (metric dicts)}]} in file order."""
  out = {}
  with open(path) as f:
    for r in csv.DictReader(f):
      lst = out.setdefault(r["set"], [])
      v = next((x for x in lst if x["volume"] == int(r["volume"])), None)
      if v is None:
        v = dict(volume=int(r["volume"]), mesh=int(r["mesh"]), source_view=int(r["source_view"]),
                 target_views=[int(t) for t in r["target_views"].split()])
        lst.append(v)
      v[r["method"]] = {k: float(r[k]) for k in ("fg_psnr", "psnr", "bg_l1")}
  if limit is not None:
    out = {s: v[:int(limit)] for s, v in out.items()}
  return out


def load_npz(path, dev):
  with np.load(path) as f:
    assert int(f["sh_degree"]) == 0, path
    methods = sorted({k[:-len("_means")] for k in f.files if k.endswith("_means")})
    out = {}
    for m in methods:
      g = {k: torch.as_tensor(np.ascontiguousarray(f[f"{m}_{k}"])).float().to(dev) for k in KEYS}
      g["sh"] = g["colors"].reshape(-1, 1, 3)
      g["colors"] = sh_dc_to_rgb(g["colors"])
      g["quats"] = F.normalize(g["quats"], dim=-1)
      out[m] = g
  return out


def sub(g, keep):
  return {k: v[keep] for k, v in g.items()}


def rend(g, views, v, colors=None, mode="RGB"):
  """(rgb-or-channels (H, W, C), alpha (H, W, 1)) of g at view v (error_shares' rasterization settings)."""
  h, w = views["gt_rgb"].shape[1:3]
  c = g["colors"] if colors is None else colors
  if len(g["means"]) == 0:
    nc = c.shape[1] + (1 if mode == "RGB+ED" else 0)
    z = torch.zeros(h, w, nc, device=views["gt_rgb"].device)
    return z, z[..., :1]
  rgb, alpha = render(g["means"], g["quats"], g["scales"], g["opacities"], c, views["viewmats"][v:v + 1], views["Ks"][v:v + 1],
                      w, h, render_mode=mode)
  return rgb[0], alpha[0]


def eval_fg_psnr(g, views, v):
  """eval_diffusion.render + metrics' fg_psnr: sh_degree 0, clamp, over black, GT premultiplied, fg = GT alpha > 0.5."""
  h, w = views["gt_rgb"].shape[1:3]
  out, _, _ = gsplat.rasterization(means=g["means"], quats=g["quats"], scales=g["scales"], opacities=g["opacities"],
                                   colors=g["sh"], viewmats=views["viewmats"][v:v + 1], Ks=views["Ks"][v:v + 1], width=w, height=h,
                                   sh_degree=0, render_mode="RGB+ED", packed=True)
  pred = out[0, ..., :3].clamp(0, 1)
  ga = views["gt_alpha"][v]
  gt = views["gt_rgb"][v] * ga
  fg = (ga > 0.5).float()
  mse = ((pred - gt).square().mean(-1, keepdim=True) * fg).sum() / fg.sum().clamp_min(1)
  return float(-10 * torch.log10(mse.clamp_min(1e-10)))


def luminance(c):
  return (c * torch.tensor(LUMA, device=c.device)).sum(-1)


class Volume:
  """One volume's views (source, targets, extras; cameras relative to the source camera), hit mask, anchors."""

  def __init__(self, f, path, cat, vol, cfg, dev):
    extra = cat.filter((pl.col("mesh_id") == vol["mesh"]) & pl.col("view_num").is_in(list(cfg.extra_view_nums)))
    extra = sorted(int(r) for r in extra["view_idx"].to_list() if int(r) not in [vol["source_view"], *vol["target_views"]])
    self.kinds = ["source"] + ["target"] * len(vol["target_views"]) + ["extra"] * len(extra)
    self.rows = [vol["source_view"], *vol["target_views"], *extra]
    item = gs_dataset._build_item(f, path, vol["source_view"], vol["target_views"] + extra, int(cfg.num_layers), vol["mesh"])
    v = item["views"]
    assert v["rgb"].shape[0] == len(self.kinds), (v["rgb"].shape, self.kinds)
    self.views = dict(gt_rgb=v["rgb"].permute(0, 2, 3, 1).float().to(dev), gt_alpha=v["alpha"].permute(0, 2, 3, 1).float().to(dev),
                      viewmats=v["viewmat"].float().to(dev), Ks=v["K_image"].float().to(dev))
    hit = item["source"]["hit"].numpy()
    idx = np.nonzero(hit.reshape(-1))[0]
    hw = hit.shape[1] * hit.shape[2]
    self.layer = torch.as_tensor(idx // hw, device=dev)
    self.pixel = torch.as_tensor(idx % hw, device=dev)
    self.hw = hw
    self.anchor = item["source"]["xyz_cam"].numpy().reshape(-1, 3)[idx]
    self.n = len(idx)
    inside = (self.views["gt_alpha"] > 0.5).float()                                    # (V, H, W, 1)
    k = 2 * int(cfg.dilate_px) + 1
    dil = F.max_pool2d(inside.permute(0, 3, 1, 2), k, stride=1, padding=int(cfg.dilate_px)).permute(0, 2, 3, 1)
    self.inside, self.outside_dil = inside[..., 0] > 0, dil[..., 0] == 0


def analyse(g, vol, cfg, dev):
  """The row (see the module docstring) of Gaussians g in Volume vol."""
  L = int(cfg.num_layers)
  layer = vol.layer
  views = vol.views
  nv = len(vol.kinds)
  assert len(g["means"]) == vol.n, (len(g["means"]), vol.n)
  row = {"kinds": vol.kinds, "rows": vol.rows}
  op = g["opacities"].double()
  row["count"] = torch.bincount(layer, minlength=L).tolist()
  row["opacity"] = torch.bincount(layer, op, minlength=L).tolist()
  lum = luminance(g["colors"]).double()
  row["lum"] = (torch.bincount(layer, op * lum, minlength=L) / torch.bincount(layer, op, minlength=L).clamp_min(1e-12)).tolist()
  # source frame: the layer-k Gaussian vs the layer-0 Gaussian of the same pixel
  z = g["means"][:, 2]
  z0 = torch.full((vol.hw,), float("nan"), device=dev)
  z0[vol.pixel[layer == 0]] = z[layer == 0]
  zz = z0[vol.pixel]
  front = (z < zz) & torch.isfinite(zz)
  row["front_same_pixel"] = (torch.bincount(layer, front.double(), minlength=L) /
                             torch.bincount(layer, minlength=L).clamp_min(1)).tolist()
  row["offset_median"] = [float(np.median(np.linalg.norm(g["means"][(layer == l)].cpu().numpy() - vol.anchor[(layer == l).cpu().numpy()], axis=1)))
                          if int((layer == l).sum()) else float("nan") for l in range(L)]

  for bgname, bg in BGS.items():
    per = {k: [] for k in ("share_in", "share_out", "share_in_pos", "share_out_pos", "background", "total", "total_in", "total_out")}
    acc_out = torch.zeros(vol.n, dtype=torch.float64, device=dev)
    for v in range(nv):
      one = {k: t[v:v + 1] for k, t in views.items()}
      o = error_shares(g["means"], g["quats"], g["scales"], g["opacities"], g["colors"], one["viewmats"], one["Ks"],
                       one["gt_rgb"].shape[2], one["gt_rgb"].shape[1], one["gt_rgb"], one["gt_alpha"],
                       torch.tensor(bg, device=dev))
      si, so = o["share_in"], o["share_out"]
      acc_out += so
      per["share_in"].append(torch.bincount(layer, si, minlength=L).tolist())
      per["share_out"].append(torch.bincount(layer, so, minlength=L).tolist())
      per["share_in_pos"].append(torch.bincount(layer, si.clamp_min(0), minlength=L).tolist())
      per["share_out_pos"].append(torch.bincount(layer, so.clamp_min(0), minlength=L).tolist())
      for k in ("background", "total_sq_error", "total_sq_error_in", "total_sq_error_out"):
        per[k.replace("_sq_error", "") if k != "background" else k].append(float(o[k][0]))
      if bgname == "white":
        per.setdefault("_share_in_gauss", []).append(si)
    if bgname == "white":
      share_in_white = per.pop("_share_in_gauss")
      order = torch.argsort(acc_out, descending=True)
      for k in cfg.topk:
        row[f"top{k}_layers"] = torch.bincount(layer[order[:int(k)]], minlength=L).tolist()
    row[bgname] = per

  ones = torch.ones(vol.n, 1, device=dev)
  a_out, a_in = [], []
  front_rows = {k: [] for k in ("front_count", "front_opacity", "front_cover", "front_lum", "front_share_in", "surface_px")}
  for v in range(nv):
    ao, ai = [], []
    for l in list(range(L)) + [None]:
      keep = (layer == l) if l is not None else torch.ones_like(layer, dtype=torch.bool)
      if l == 0:
        ch, alpha = rend(sub(g, keep), views, v, ones[keep], mode="RGB+ED")
        ed0, a0 = ch[..., 1], alpha[..., 0]
      else:
        _, alpha = rend(sub(g, keep), views, v, ones[keep])
      ao.append(float(alpha[..., 0][vol.outside_dil[v]].sum()))
      ai.append(float(alpha[..., 0][vol.inside[v]].sum()))
    a_out.append(ao)
    a_in.append(ai)
    # depth test against layer 0's rendered surface
    surface = (a0 > 0.5) & vol.inside[v]
    vm, K = views["viewmats"][v], views["Ks"][v]
    pc = g["means"] @ vm[:3, :3].T + vm[:3, 3]
    zc = pc[:, 2]
    h, w = surface.shape
    u = torch.floor(K[0, 0] * pc[:, 0] / zc.clamp_min(1e-6) + K[0, 2]).long()
    vv = torch.floor(K[1, 1] * pc[:, 1] / zc.clamp_min(1e-6) + K[1, 2]).long()
    ok = (layer > 0) & (zc > 1e-3) & (u >= 0) & (u < w) & (vv >= 0) & (vv < h)
    uc, vc = u.clamp(0, w - 1), vv.clamp(0, h - 1)
    ok &= surface[vc, uc]
    ok &= zc < ed0[vc, uc] * (1 - float(cfg.front_rel_tol))
    front_rows["front_count"].append(torch.bincount(layer[ok], minlength=L).tolist())
    front_rows["front_opacity"].append(torch.bincount(layer[ok], op[ok], minlength=L).tolist())
    rgb, alpha = rend(sub(g, ok), views, v)
    s = surface.float()
    npx = float(s.sum())
    front_rows["surface_px"].append(npx)
    front_rows["front_cover"].append(float((alpha[..., 0] * s).sum() / max(npx, 1)))
    am = float((alpha[..., 0] * s).sum())
    front_rows["front_lum"].append(float((luminance(rgb) * s).sum() / am) if am > 1e-6 else float("nan"))
    front_rows["front_share_in"].append(float(share_in_white[v][ok].sum()))
  row["alpha_out"], row["alpha_in"] = a_out, a_in
  row |= front_rows

  oh = F.one_hot(layer, L).float()
  w_in, w_out = [], []
  for v in range(nv):
    wts, _ = rend(g, views, v, oh)
    w_in.append(wts[vol.inside[v]].sum(0).tolist())
    w_out.append(wts[vol.outside_dil[v]].sum(0).tolist())
  row["weight_in"], row["weight_out"] = w_in, w_out
  row["fg_psnr_targets"] = [eval_fg_psnr(g, views, v) for v in range(nv) if vol.kinds[v] == "target"]
  return row


def picture(gs, vol, cfg, dev, title, path):
  """gs: [(label, g, share_out_white)] -> rows of panels at the source and the first target view, over white."""
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  views = vol.views
  L = int(cfg.num_layers)
  k = int(cfg.pictures.topk)
  cols = ["GT", "render", "layer 0 alone", "layers 1-5 alone", f"top {k} by share_out alone", f"render without top {k}"]
  vsel = [0, vol.kinds.index("target")]
  fig, axs = plt.subplots(len(gs) * len(vsel), len(cols), figsize=(2.3 * len(cols), 2.4 * len(gs) * len(vsel)))
  wb = 1.0

  def img(g, v, keep=None):
    if keep is not None:
      g = sub(g, keep)
    rgb, alpha = rend(g, views, v)
    return (rgb + (1 - alpha) * wb).clamp(0, 1).cpu().numpy()

  r = 0
  for label, g, so in gs:
    order = torch.argsort(so, descending=True)
    top = torch.zeros(vol.n, dtype=torch.bool, device=dev)
    top[order[:k]] = True
    hist = torch.bincount(vol.layer[top], minlength=L).tolist()
    for v in vsel:
      gt = composite_gt(views["gt_rgb"][v], views["gt_alpha"][v], torch.ones(3, device=dev)).cpu().numpy()
      ims = [gt, img(g, v), img(g, v, vol.layer == 0), img(g, v, vol.layer > 0), img(g, v, top), img(g, v, ~top)]
      for c, im in enumerate(ims):
        ax = axs[r, c]
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        if r == 0:
          ax.set_title(cols[c], fontsize=8)
      axs[r, 0].set_ylabel(f"{label}\n{vol.kinds[v]} view", fontsize=8)
      axs[r, 4].set_xlabel("layers of the top: " + " ".join(str(x) for x in hist), fontsize=6)
      r += 1
  fig.suptitle(title, fontsize=9)
  fig.tight_layout()
  fig.savefig(path, dpi=110)
  plt.close(fig)


@hydra.main(version_base=None, config_path="conf", config_name="floater_layers")
def main(cfg):
  dev = torch.device("cuda")
  os.makedirs(cfg.out, exist_ok=True)
  steps = [int(s) for s in cfg.steps]
  files = {s: h5py.File(str(p), "r") for s, p in cfg.sets.items()}
  cats = {s: gs_dataset.render_catalog(str(p)).df for s, p in cfg.sets.items()}
  checks = []
  for label, edir in cfg.runs.items():
    vols = {n: read_volumes(os.path.join(edir, f"steps{n}", "volumes.csv"), cfg.volume_limit) for n in steps}
    out_path = os.path.join(cfg.out, f"rows_{label}.jsonl")
    done = set()
    if os.path.exists(out_path):
      with open(out_path) as f:
        for line in f:
          r = json.loads(line)
          done.add((r["set"], r["volume"], r["method"]))
    with open(out_path, "a") as fo:
      for set_name, vlist in vols[steps[0]].items():
        if set_name not in files:
          print(f"skip set {set_name} (no render h5 given)", flush=True)
          continue
        for vi, vol in enumerate(vlist):
          for n in steps:
            other = vols[n][set_name][vi]
            assert (other["volume"], other["source_view"], other["target_views"]) == (vol["volume"], vol["source_view"], vol["target_views"])
          todo = [("fit", int(cfg.fit_steps))] + [(f"N={n}", n) for n in steps]
          if all((set_name, vol["volume"], m) in done for m, _ in todo):
            continue
          t0 = time.time()
          V = Volume(files[set_name], str(cfg.sets[set_name]), cats[set_name], vol, cfg, dev)
          fits = {}
          for method, n in todo:
            gfile = load_npz(os.path.join(edir, f"steps{n}", "gaussians", f"{set_name}_{vol['volume']}.npz"), dev)
            fits[n] = gfile["fit"]
            if (set_name, vol["volume"], method) in done:
              continue
            g = gfile["fit"] if method == "fit" else gfile["sample"]
            ref = vols[n][set_name][vi]["fit" if method == "fit" else "sample"]["fg_psnr"]
            row = analyse(g, V, cfg, dev)
            mine = float(np.mean(row["fg_psnr_targets"]))
            row["fg_psnr_eval"] = ref
            checks.append(abs(mine - ref))
            if abs(mine - ref) > float(cfg.check_psnr_tol):
              print(f"CHECK FAILED {label} {set_name} {vol['volume']} {method}: fg_psnr {mine:.4f} vs eval {ref:.4f}", flush=True)
            fo.write(json.dumps({"run": label, "set": set_name, "volume": vol["volume"], "mesh": vol["mesh"], "method": method,
                                 **row}) + "\n")
            fo.flush()
          # the fit is the same in every step count's file
          ref_fit = fits[int(cfg.fit_steps)]
          for n, gf in fits.items():
            for k in KEYS:
              if not torch.equal(gf[k], ref_fit[k]):
                print(f"NOTE {label} {set_name} {vol['volume']}: fit {k} differs between steps{cfg.fit_steps} and steps{n}: "
                      f"max {float((gf[k] - ref_fit[k]).abs().max()):.3g}", flush=True)
          print(label, set_name, vol["volume"], f"({vi + 1}/{len(vlist)}) {time.time() - t0:.1f} s", flush=True)
  if checks:
    print(f"fg_psnr check: {len(checks)} rows, max |diff| {max(checks):.5f} dB, median {np.median(checks):.5f}", flush=True)

  pc = cfg.pictures
  prun = list(cfg.runs) if pc.runs is None else list(pc.runs)
  prun = prun[:1] if pc.runs is None else prun
  if not prun:
    return
  os.makedirs(os.path.join(cfg.out, "pictures"), exist_ok=True)
  picks = [tuple(x) for x in pc.extra]
  for label in prun:
    rows = [json.loads(l) for l in open(os.path.join(cfg.out, f"rows_{label}.jsonl"))]
    for set_name in cfg.sets:
      cand = sorted((r for r in rows if r["set"] == set_name and r["method"] == f"N={int(pc.steps)}"),
                    key=lambda r: -sum(map(sum, r["white"]["share_out_pos"])))
      picks += [(set_name, r["volume"]) for r in cand[:int(pc.per_set)]]
  seen = []
  for set_name, volume in picks:
    if (set_name, volume) in seen:
      continue
    seen.append((set_name, volume))
    gs = []
    V = None
    for label, edir in cfg.runs.items():
      vlist = read_volumes(os.path.join(edir, f"steps{int(cfg.fit_steps)}", "volumes.csv"), None)[set_name]
      vol = next(v for v in vlist if v["volume"] == int(volume))
      if V is None:
        V = Volume(files[set_name], str(cfg.sets[set_name]), cats[set_name], vol, cfg, dev)
        f0 = load_npz(os.path.join(edir, f"steps{int(cfg.fit_steps)}", "gaussians", f"{set_name}_{volume}.npz"), dev)["fit"]
        _, so = analyse_shares(f0, V, dev)
        gs.append(("fit", f0, so))
      for n in pc.show_steps:
        g = load_npz(os.path.join(edir, f"steps{int(n)}", "gaussians", f"{set_name}_{volume}.npz"), dev)["sample"]
        _, so = analyse_shares(g, V, dev)
        gs.append((f"{label} N={int(n)}", g, so))
    picture(gs, V, cfg, dev, f"{set_name} volume {volume}: over white; the top-k by share_out summed over the {len(V.kinds)} views",
            os.path.join(cfg.out, "pictures", f"{set_name}_{volume}.png"))
    print("picture", set_name, volume, flush=True)


def analyse_shares(g, vol, dev):
  """(share_in, share_out) per Gaussian over white, summed over all of the volume's views."""
  v = vol.views
  o = error_shares(g["means"], g["quats"], g["scales"], g["opacities"], g["colors"], v["viewmats"], v["Ks"], v["gt_rgb"].shape[2],
                   v["gt_rgb"].shape[1], v["gt_rgb"], v["gt_alpha"], torch.tensor(BGS["white"], device=dev))
  return o["share_in"], o["share_out"]


if __name__ == "__main__":
  main()
