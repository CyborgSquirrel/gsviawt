"""anchored_3dgs.ScaleReg (fit_anchored.yaml `scale_reg`, off by default): scale regularization of the rendered Gaussians'
log-scales in slot footprints during the combined fit / fine-tune. Off by default; each kind equals its formula (the floor
included); no gradient below the floor (quad / aniso) or below k (hinge); penalty_term sums a list of penalties and a single
SmoothPenalty in it is unchanged; the fast loop (fast_step) gives the reference loop's result."""
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import anchored_3dgs as an
from test_anchored_smooth import CPU, cfg_default, rand_render_params, smooth_cfg, views_of


def sr_cfg(terms, **kw):
  cfg = cfg_default()
  OmegaConf.update(cfg, "scale_reg.terms", terms)
  for k, v in kw.items():
    OmegaConf.update(cfg, f"scale_reg.{k}", v)
  return cfg


def scales_in_foot(view, x):
  """render params whose log-scales are x (N,3) footprints of the view's slots"""
  p = rand_render_params(np.random.default_rng(0), view)
  p["scales"] = torch.tensor(x + np.log(view["foot"])[:, None], dtype=torch.float32)
  return p


def test_off_by_default():
  cfg = cfg_default()
  assert not an.scale_reg_active(cfg)
  assert list(cfg.scale_reg.terms) == [] and float(cfg.scale_reg.floor) == 0.1
  assert not an.scale_reg_active(sr_cfg([{"kind": "quad", "k": 1.0, "lam": 0.0}]))
  assert an.scale_reg_active(sr_cfg([{"kind": "hinge", "k": 2.0, "lam": 0.1}]))
  cfg.pop("scale_reg")                                  # an old config without the block
  assert not an.scale_reg_active(cfg)
  with pytest.raises(SystemExit):
    an.ScaleReg([], sr_cfg([{"kind": "huber", "k": 1.0, "lam": 1.0}]), CPU)


def test_formulas(tmp_path):
  views = views_of(tmp_path, 2)
  terms = [{"kind": "quad", "k": 2.0, "lam": 0.3}, {"kind": "hinge", "k": 4.0, "lam": 0.5}, {"kind": "l1", "lam": 0.7},
           {"kind": "aniso", "k": 10.0, "lam": 0.11}]
  sr = an.ScaleReg(views, sr_cfg(terms), CPU)
  rng = np.random.default_rng(3)
  for j, w in enumerate(views):
    x = rng.normal(0, 2, (len(w["u"]), 3))
    pen, parts = sr.value(scales_in_foot(w, x), j)
    xf = np.maximum(x, np.log(0.1))
    want = {"quad_2": ((xf - np.log(2)) ** 2).mean(), "hinge_4": (np.maximum(0, x - np.log(4)) ** 2).mean(),
            "l1": np.exp(x).mean(), "aniso_10": (np.maximum(0, x.max(1) - xf.min(1) - np.log(10)) ** 2).mean()}
    assert set(parts) == set(want)
    for k in want:
      assert float(parts[k]) == pytest.approx(want[k], rel=1e-4)
    assert float(pen) == pytest.approx(0.3 * want["quad_2"] + 0.5 * want["hinge_4"] + 0.7 * want["l1"] + 0.11 * want["aniso_10"],
                                       rel=1e-4)


def test_footprint_units(tmp_path):
  """Gaussians exactly k footprints wide (isotropic) cost nothing in quad k / hinge k / aniso, whatever their depth"""
  views = views_of(tmp_path, 1)
  w = views[0]
  sr = an.ScaleReg(views, sr_cfg([{"kind": "quad", "k": 2.0, "lam": 1.0}, {"kind": "hinge", "k": 2.0, "lam": 1.0},
                                  {"kind": "aniso", "k": 4.0, "lam": 1.0}]), CPU)
  _, parts = sr.value(scales_in_foot(w, np.full((len(w["u"]), 3), np.log(2.0))), 0)
  for v in parts.values():
    assert float(v) == pytest.approx(0.0, abs=1e-10)


def test_gradients_respect_floor_and_hinge(tmp_path):
  views = views_of(tmp_path, 1)
  w = views[0]
  n = len(w["u"])
  x = np.zeros((n, 3))
  x[0] = [np.log(0.01), 0.0, 0.0]          # a flat Gaussian: thin axis below the 0.1 floor
  x[1] = [np.log(20.0), 0.0, 0.0]          # a giant axis
  x[2] = [np.log(0.5), np.log(0.5), np.log(0.5)]
  for kind, k in (("quad", 1.0), ("hinge", 2.0), ("aniso", 4.0), ("l1", 1.0)):
    sr = an.ScaleReg(views, sr_cfg([{"kind": kind, "k": k, "lam": 1.0}]), CPU)
    p = scales_in_foot(w, x)
    s = p["scales"].clone().requires_grad_(True)
    sr.term({**p, "scales": s}, 0, "combined", 1).backward()
    g = s.grad.numpy()
    if kind in ("quad", "aniso"):
      assert g[0, 0] == 0.0                # below the floor: no gradient (not inflated)
    if kind == "hinge":
      assert (g[2] == 0).all() and (g[0] == 0).all() and g[1, 0] > 0   # only the axis above k
    if kind == "aniso":
      assert g[1, 0] > 0 and (g[2] == 0).all()                         # ratio 20 > 4 pulled in; isotropic free
    if kind == "quad":
      assert g[1, 0] > 0 and (g[2] < 0).all()                          # both sides toward k
    if kind == "l1":
      assert (g > 0).all()


def test_ramp_log_and_penalty_term(tmp_path):
  views = views_of(tmp_path, 2)
  sp = an.SmoothPenalty(views, [0.4, 0.4], smooth_cfg(lam=0.4), CPU)
  sr = an.ScaleReg(views, sr_cfg([{"kind": "hinge", "k": 1.0, "lam": 0.2}], ramp=0.5), CPU, log_every=10)
  assert sr.factor(250, 1000) == pytest.approx(0.5) and sr.factor(600, 1000) == 1.0
  p = rand_render_params(np.random.default_rng(5), views[1])
  # a single SmoothPenalty, bare or in a list: exactly its own term
  t_sp = sp.term(p, 1, "combined", 7, sp.factor(7, 100))
  assert torch.equal(an.penalty_term(sp, p, 1, "combined", 7, 100), t_sp)
  assert torch.equal(an.penalty_term([sp], p, 1, "combined", 7, 100), t_sp)
  # a list sums; the scale term carries its own ramp
  both = an.penalty_term([sp, sr], p, 1, "combined", 10, 100)
  assert float(both) == pytest.approx(float(t_sp) + 10 / 50 * float(sr.value(p, 1)[0]), rel=1e-6)
  assert sr.log[-1][:4] == ("combined", 10, 1, pytest.approx(0.2))
  # fine-tune (steps None): no ramp
  assert float(an.penalty_term([sr], p, 1, "finetune", 3)) == pytest.approx(float(sr.value(p, 1)[0]), rel=1e-6)
  # every lam 0: no term
  sr0 = an.ScaleReg(views, sr_cfg([{"kind": "l1", "lam": 0.0}]), CPU)
  assert an.penalty_term([sr0], p, 1, "combined", 3, 100) is None


def test_fast_loop_equals_reference(monkeypatch, tmp_path):
  """ScaleReg together with SmoothPenalty (a list) in the fast loop (anchored_fast) == in the reference loop, combined + fine-tune
  (test_anchored_fast's toy rasterizer: gsplat has no CPU path)"""
  import anchored_fast as af
  import smooth_fast as sfast
  import test_anchored_fast as taf
  monkeypatch.setattr(an, "render", taf.toy_render)
  monkeypatch.setattr(af, "rasterize", taf.toy_raster)
  sfast.set_compile(False)
  try:
    views = views_of(tmp_path, 3)
    anchors = an.build_anchors(views, 1.0, 3)
    sc = anchors["slot_counts"]
    anchors_t = {"pos": torch.tensor(anchors["pos"], dtype=torch.float32),
                 "labels": [torch.tensor(x) for x in an.per_view(anchors["labels"], sc)],
                 "levels": [torch.tensor(x) for x in an.per_view(anchors["levels"], sc)]}
    cams = an.Cameras(views, CPU)
    out = {}
    for fast in (False, True):
      cfg = sr_cfg([{"kind": "hinge", "k": 0.5, "lam": 0.3}, {"kind": "quad", "k": 1.0, "lam": 0.1}], ramp=0.2)
      OmegaConf.update(cfg, "smooth.lam", 0.05)
      for k, v in (("combined.steps", 20), ("finetune.steps", 10), ("loss.background", "color"), ("fast_step", fast)):
        OmegaConf.update(cfg, k, v)
      pens = [an.SmoothPenalty(views, an.smooth_lams(cfg, [0, 1, 2]), cfg, CPU), an.ScaleReg(views, cfg, CPU, log_every=5)]
      torch.manual_seed(0)
      p = {k: v.requires_grad_(True) for k, v in an.init_params(anchors, 3, 0.1, CPU).items()}
      photo, loss = an.fit_combined(p, anchors_t, cams, cfg, 1.0, np.random.default_rng(0), None, an.noise_generator("cpu", 0),
                                    smooth=pens)
      assert (loss > photo).all()
      p = {k: v.detach() for k, v in p.items()}
      flat = an.view_params(p, anchors_t["pos"], anchors_t["labels"][1], anchors_t["levels"][1])
      fphoto, floss = an.finetune(flat, cams, cfg, 1.0, np.random.default_rng(1), None, an.noise_generator("cpu", 1),
                                  smooth=pens, view=1)
      out[fast] = (p, photo, loss, flat, fphoto, floss, [x[:3] for x in pens[1].log])
    r, f = out[False], out[True]
    for a, b in ((r[1], f[1]), (r[2], f[2]), (r[4], f[4]), (r[5], f[5])):
      np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-7)
    assert r[6] == f[6] and len(r[6]) > 0
    for k in an.PARAM_KEYS:
      assert (f[0][k] - r[0][k]).norm() <= 1e-3 * r[0][k].norm() + 1e-7, k
      assert (f[3][k] - r[3][k]).norm() <= 1e-3 * r[3][k].norm() + 1e-7, k
  finally:
    sfast.set_compile(True)


@pytest.mark.cuda
def test_fit_combined_shrinks_giants(tmp_path):
  """a short combined fit + fine-tune with hinge k=1 ends with a smaller hinge value than the plain fit, same seeds; off is the
  plain fit (photometric == total loss)"""
  if not torch.cuda.is_available():
    pytest.skip("no CUDA")
  dev = torch.device("cuda")
  views = views_of(tmp_path, 2)
  cfg = sr_cfg([{"kind": "hinge", "k": 1.0, "lam": 1.0}])
  OmegaConf.update(cfg, "combined.steps", 60)
  OmegaConf.update(cfg, "finetune.steps", 20)
  anchors = an.build_anchors(views, 1.0, 3)
  sc = anchors["slot_counts"]
  anchors_t = {"pos": torch.tensor(anchors["pos"], device=dev, dtype=torch.float32),
               "labels": [torch.tensor(x, device=dev) for x in an.per_view(anchors["labels"], sc)],
               "levels": [torch.tensor(x, device=dev) for x in an.per_view(anchors["levels"], sc)]}
  cams = an.Cameras(views, dev)
  ref = an.ScaleReg(views, cfg, dev)
  ends = {}
  for tag in ("off", "on"):
    pen = [an.ScaleReg(views, cfg, dev)] if tag == "on" else None
    torch.manual_seed(0)
    params = {k: v.requires_grad_(True) for k, v in an.init_params(anchors, 3, 0.1, dev).items()}
    with torch.no_grad():
      params["scales"] += 2.0                                         # start too big
    photo, loss = an.fit_combined(params, anchors_t, cams, cfg, 1.0, np.random.default_rng(0), None, an.noise_generator(dev, 0),
                                  smooth=pen)
    params = {k: v.detach() for k, v in params.items()}
    assert np.array_equal(photo, loss) if tag == "off" else (loss > photo).all()
    flat = an.view_params(params, anchors_t["pos"], anchors_t["labels"][0], anchors_t["levels"][0])
    an.finetune(flat, cams, cfg, 1.0, np.random.default_rng(1), None, an.noise_generator(dev, 1), smooth=pen, view=0)
    ends[tag] = float(ref.value(an.flat_render_params(flat), 0)[1]["hinge_1"])
  assert ends["on"] < ends["off"]


def test_fit_batched_applies_penalties():
  """fit_batched now applies the fit-time penalties (smooth / scale_reg) per mesh / view through an.penalty_term, instead of
  refusing them; equality with fit_anchored.py end to end: tests/test_fit_batched.py::test_e2e_driver_equals_fit_anchored."""
  import inspect
  import fit_batched
  src = inspect.getsource(fit_batched)
  assert "an.ScaleReg(" in src and "an.SmoothPenalty(" in src and src.count("an.penalty_term(") == 2
  assert "not batched; use fit_anchored.py\")" not in src.split("def main")[1]
