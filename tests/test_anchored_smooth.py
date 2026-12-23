"""anchored_3dgs.SmoothPenalty (fit_anchored.yaml `smooth`, off by default): smooth_finetune.py's pair (a) penalty during the
combined fit / fine-tune. Off by default; on a view's slots it equals smooth_finetune.penalty on that view's grid with the offset
taken from the view's own depth-peel points (whatever the merged anchor); per-view lam and the ramp; culled pairs dropped."""
import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import anchored_3dgs as an
import smooth_finetune as sf

CPU = torch.device("cpu")
H, W, L = 9, 11, 2


def cfg_default():
  cfg = OmegaConf.load(f"{an.__file__.rsplit('/', 1)[0]}/conf/fit_anchored.yaml")
  for k in ("defaults", "hydra"):
    cfg.pop(k, None)
  return cfg


def render_h5(path, n_rows=2, seed=0):
  """a tiny render file with what load_view reads: a slanted-plane depth peel (layer 0 dense, layer 1 sparse)"""
  rng = np.random.default_rng(seed)
  depth = np.full((n_rows, H, W, L), np.nan, np.float32)
  yy, xx = np.mgrid[0:H, 0:W]
  for r in range(n_rows):
    depth[r, :, :, 0] = 2.0 + 0.002 * xx + 0.001 * yy + r * 0.01
    back = rng.random((H, W)) < 0.5
    depth[r, :, :, 1] = np.where(back, 2.5 + 0.002 * xx, np.nan)
  K = np.array([[600.0, 0, W / 2], [0, 600.0, H / 2], [0, 0, 1]], np.float32)
  pose = np.stack([np.eye(4, dtype=np.float32) for _ in range(n_rows)])
  pose[:, :3, 3] = rng.normal(size=(n_rows, 3))
  with h5py.File(path, "w") as f:
    f["depth_peel"] = depth
    f["depth_intrinsics"] = np.stack([K] * n_rows)
    f["image_intrinsics"] = np.stack([K] * n_rows)
    f["camera_pose"] = pose
    f["images"] = rng.integers(0, 255, (n_rows, H, W, 4), dtype=np.uint8)
  return path


def views_of(tmp_path, n_rows=2):
  p = render_h5(str(tmp_path / "r.h5"), n_rows)
  with h5py.File(p, "r") as f:
    return [an.load_view(f, r) for r in range(n_rows)]


def smooth_cfg(**kw):
  cfg = cfg_default()
  for k, v in kw.items():
    OmegaConf.update(cfg, f"smooth.{k}", v)
  return cfg


def rand_render_params(rng, view, jitter=0.05):
  n = len(view["u"])
  pts = torch.tensor(view["points"], dtype=torch.float32)
  return {"means": pts + torch.tensor(rng.normal(0, jitter, (n, 3)) * view["foot"][:, None], dtype=torch.float32),
          "scales": torch.tensor(rng.normal(-6, 1, (n, 3)), dtype=torch.float32),
          "quats": torch.tensor(rng.normal(size=(n, 4)), dtype=torch.float32),
          "opacities": torch.tensor(rng.normal(0, 3, n), dtype=torch.float32)}


def test_off_by_default():
  cfg = cfg_default()
  assert not an.smooth_active(cfg)
  assert float(cfg.smooth.lam) == 0.0 and cfg.smooth.lam_views is None
  # the penalty's constants are smooth_finetune's
  sfc = OmegaConf.load(f"{an.__file__.rsplit('/', 1)[0]}/conf/smooth_finetune.yaml")
  for k in ("delta", "k_surf", "cull"):
    assert float(cfg.smooth[k]) == float(sfc[k])
  assert OmegaConf.to_container(cfg.smooth.weights) == OmegaConf.to_container(sfc.weights)
  assert OmegaConf.to_container(cfg.smooth.std) == OmegaConf.to_container(sfc.std)
  # a config without the block (an old one) is off too
  cfg.pop("smooth")
  assert not an.smooth_active(cfg)


def test_lams_per_view(tmp_path):
  cfg = smooth_cfg(lam=0.002, lam_views={3: 0.005})
  assert an.smooth_active(cfg)
  assert an.smooth_lams(cfg, [0, 3, 7]) == [0.002, 0.005, 0.002]
  p = tmp_path / "lams.json"
  p.write_text('{"0": 0.001, "7": 0.004}')
  cfg = smooth_cfg(lam_views=str(p))
  assert an.smooth_active(cfg)
  assert an.smooth_lams(cfg, [0, 3, 7]) == [0.001, 0.0, 0.004]


def test_lams_per_mesh_template(tmp_path):
  (tmp_path / "lam_mesh5.json").write_text('{"0": 0.001, "3": 0.002, "7": 0.004}')
  (tmp_path / "lam_mesh6.json").write_text('{"0": 0.01, "7": 0.03}')
  tpl = str(tmp_path / "lam_mesh{M}.json")
  cfg = smooth_cfg(lam_views=tpl)
  assert an.smooth_active(cfg)
  OmegaConf.update(cfg, "mesh_index", 5, force_add=True)
  assert an.smooth_lams(cfg, [0, 3, 7]) == [0.001, 0.002, 0.004]
  # a template file must list every training view (no silent fallback to smooth.lam)
  OmegaConf.update(cfg, "mesh_index", 6, force_add=True)
  with pytest.raises(SystemExit, match="no lam for training views"):
    an.smooth_lams(cfg, [0, 3, 7])
  assert an.smooth_lams(cfg, [0, 7]) == [0.01, 0.03]
  OmegaConf.update(cfg, "mesh_index", None, force_add=True)
  with pytest.raises(SystemExit, match="mesh_index is not set"):
    an.smooth_lams(cfg, [0, 7])
  # the command-line form (quoted, so Hydra's grammar keeps the braces) gives the same string
  import os
  from hydra import compose, initialize_config_dir
  with initialize_config_dir(version_base=None, config_dir=os.path.join(os.path.dirname(an.__file__), "conf")):
    c = compose("fit_batched", overrides=[f'smooth.lam_views="{tpl}"', "hdf5_path=x", "output_dir=y", "mesh_indices=all"])
  assert c.smooth.lam_views == tpl


def test_ramp_factor(tmp_path):
  views = views_of(tmp_path, 1)
  sp = an.SmoothPenalty(views, [1.0], smooth_cfg(lam=1.0, ramp=0.3), CPU)
  steps = 1000
  assert sp.factor(1, steps) == pytest.approx(1 / 300)
  assert sp.factor(150, steps) == pytest.approx(0.5)
  assert sp.factor(300, steps) == 1.0 and sp.factor(1000, steps) == 1.0
  sp0 = an.SmoothPenalty(views, [1.0], smooth_cfg(lam=1.0), CPU)
  assert sp0.factor(1, steps) == 1.0
  # lam 0 for a view: no term at all (the plain loss)
  spz = an.SmoothPenalty(views, [0.0], smooth_cfg(lam=1.0), CPU)
  p = rand_render_params(np.random.default_rng(0), views[0])
  assert spz.term(p, 0, "combined", 1) is None


def test_equals_smooth_finetune_on_the_views_grid(tmp_path):
  """the combined-fit term on view j == smooth_finetune.penalty on view j's grid (grid row order, view_geo from the depth peel,
  offset = mean - the view's depth-peel point), for means built from an arbitrary anchor + offset."""
  views = views_of(tmp_path, 2)
  rng = np.random.default_rng(4)
  cfg = smooth_cfg(lam=1.0)
  sp = an.SmoothPenalty(views, [1.0, 1.0], cfg, CPU)
  for j, w in enumerate(views):
    p = rand_render_params(rng, w)
    p["opacities"][:5] = -8.0                               # some culled Gaussians
    got, parts = sp.value(p, j)
    # smooth_finetune's view: the grid (layer, y, x) order from the depth peel
    valid = w["valid"].transpose(2, 0, 1)
    idx = np.nonzero(valid)
    grid = type("G", (), {"valid": valid, "idx": idx})()
    with h5py.File(str(tmp_path / "r.h5"), "r") as f:
      view = {**w, "depth": np.asarray(f["depth_peel"][j])}
    geo = sf.view_geo(view, grid, float(cfg.smooth.k_surf), CPU)
    # load_view order -> grid order
    slot = -np.ones((L, H, W), np.int64)
    slot[w["layer"], w["v"].astype(np.int64), w["u"].astype(np.int64)] = np.arange(len(w["u"]))
    perm = torch.tensor(slot[idx])
    anchor = torch.tensor(rng.normal(size=(len(perm), 3)), dtype=torch.float32)   # any merged anchor
    means = p["means"][perm]
    flat = {"means_original": anchor, "offset": means - anchor, "scales": p["scales"][perm], "quats": p["quats"][perm],
            "opacities": p["opacities"][perm], "sh0": torch.zeros(len(perm), 1, 3)}
    # smooth_finetune's offset is the mean minus ITS anchor (= the depth-peel point): rebase like the grid it would read
    ref_flat = {**flat, "offset": means - geo.anchor}
    want, wparts = sf.penalty(ref_flat, geo, sp.s, 1.0, sp.weights, -5.54)
    assert geo.n_pairs == sp.geos[j].n_pairs > 0
    assert float(got) == pytest.approx(float(want), rel=1e-5)
    for g in wparts:
      assert float(parts[g]) == pytest.approx(float(wparts[g]), rel=1e-5)


def test_offset_term_from_the_views_own_points(tmp_path):
  views = views_of(tmp_path, 1)
  sp = an.SmoothPenalty(views, [1.0], smooth_cfg(lam=1.0, weights={"offset": 1.0}), CPU)
  p = rand_render_params(np.random.default_rng(1), views[0], jitter=0.0)   # means exactly on the depth-peel points
  _, parts = sp.value(p, 0)
  assert float(parts["offset"]) == pytest.approx(0.0, abs=1e-6)
  p["means"] = p["means"] + torch.tensor([0.01, 0.0, 0.0])                # a common shift: still no neighbour difference
  _, parts = sp.value(p, 0)
  assert float(parts["offset"]) < 1e-6


def test_culled_pairs_get_no_gradient(tmp_path):
  views = views_of(tmp_path, 1)
  sp = an.SmoothPenalty(views, [0.7], smooth_cfg(lam=0.7), CPU, log_every=1)
  p = rand_render_params(np.random.default_rng(2), views[0])
  culled = int(sp.geos[0].I[0])
  p["opacities"][culled] = -9.0
  op = p["opacities"].clone().requires_grad_(True)
  t = sp.term({**p, "opacities": op}, 0, "combined", 1, factor=0.5)
  t.backward()
  assert float(op.grad[culled]) == 0.0 and float(op.grad.abs().sum()) > 0
  pen, _ = sp.value(p, 0)
  assert float(t) == pytest.approx(0.35 * float(pen), rel=1e-6)
  assert sp.log[-1][:4] == ("combined", 1, 0, 0.35)


@pytest.mark.cuda
def test_fit_combined_lowers_the_penalty(tmp_path):
  """a short combined fit (+ fine-tune) with the penalty ends with a smaller penalty than the plain fit, same seeds"""
  if not torch.cuda.is_available():
    pytest.skip("no CUDA")
  dev = torch.device("cuda")
  views = views_of(tmp_path, 2)
  cfg = smooth_cfg(lam=0.05)
  OmegaConf.update(cfg, "combined.steps", 60)
  OmegaConf.update(cfg, "finetune.steps", 20)
  anchors = an.build_anchors(views, 1.0, 3)
  sc = anchors["slot_counts"]
  anchors_t = {"pos": torch.tensor(anchors["pos"], device=dev, dtype=torch.float32),
               "labels": [torch.tensor(x, device=dev) for x in an.per_view(anchors["labels"], sc)],
               "levels": [torch.tensor(x, device=dev) for x in an.per_view(anchors["levels"], sc)]}
  cams = an.Cameras(views, dev)
  ends = {}
  for tag in ("off", "on"):
    sp = an.SmoothPenalty(views, an.smooth_lams(cfg, [0, 1]), cfg, dev) if tag == "on" else None
    torch.manual_seed(0)
    params = {k: v.requires_grad_(True) for k, v in an.init_params(anchors, 3, 0.1, dev).items()}
    photo, loss = an.fit_combined(params, anchors_t, cams, cfg, 1.0, np.random.default_rng(0), None, an.noise_generator(dev, 0),
                                  smooth=sp)
    params = {k: v.detach() for k, v in params.items()}
    if tag == "off":
      assert np.array_equal(photo, loss)
    else:
      assert (loss >= photo).all() and (loss > photo).any()
    flat = an.view_params(params, anchors_t["pos"], anchors_t["labels"][0], anchors_t["levels"][0])
    an.finetune(flat, cams, cfg, 1.0, np.random.default_rng(1), None, an.noise_generator(dev, 1), smooth=sp, view=0)
    ref = an.SmoothPenalty(views, [1.0, 1.0], cfg, dev)
    ends[tag] = float(ref.value(an.flat_render_params(flat), 0)[0])
  assert ends["on"] < ends["off"]
