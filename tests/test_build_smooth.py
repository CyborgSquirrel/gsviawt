"""The dataset builder fits with the full-fit smoothness penalty (bla/smooth_fullfit run C, constant lam 6e-4 from
bla/smooth_lambda): build_dataset.yaml's fit block composes to an active `smooth` block (no ramp, on in the fine-tune), the
per-shard fit config the builder hands fit_batched keeps it, and every grid's config_json carries the explicit provenance
marker (smooth_fullfit / smooth_lam) -- false / 0.0 for an unsmoothed fit."""
import os

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import anchored_3dgs as an
import build_dataset as bd
import fit_anchored as fa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAM = 6.0e-4


def build_cfg(overrides=()):
  with initialize_config_dir(version_base=None, config_dir=os.path.join(ROOT, "conf")):
    return compose(config_name="build_dataset", overrides=list(overrides))


def view_config(cfg, v=0):
  train, held = list(range(45)), [45, 46, 47, 48, 49]
  return fa._view_config(cfg, "/x/render.h5", list(range(100, 150)), train, held, v, "finetune", 30300, {})


def test_build_config_has_the_fullfit_penalty_on():
  cfg = build_cfg()
  sc = cfg.fit.smooth
  assert an.smooth_active(cfg.fit)
  assert float(sc.lam) == LAM and sc.lam_views is None and float(sc.ramp) == 0.0 and bool(sc.finetune) is True
  assert an.smooth_lams(cfg.fit, list(range(45))) == [LAM] * 45
  # the penalty's constants stay fit_anchored.yaml's (= smooth_finetune's), the default pair gate (no gate key = peel)
  base = OmegaConf.load(os.path.join(ROOT, "conf", "fit_anchored.yaml")).smooth
  for k in ("delta", "k_surf", "cull"):
    assert float(sc[k]) == float(base[k])
  assert OmegaConf.to_container(sc.weights) == OmegaConf.to_container(base.weights)
  assert OmegaConf.to_container(sc.std) == OmegaConf.to_container(base.std)
  assert sc.get("gate", "peel") == "peel"


def test_shard_fit_config_keeps_the_penalty(tmp_path):
  cfg = build_cfg([f"out_root={tmp_path}"])
  b = bd.Builder(cfg, bd.Dataset(cfg))
  fc = b.fit_cfg(7)
  assert an.smooth_active(fc) and float(fc.smooth.lam) == LAM and bool(fc.smooth.finetune)
  assert fc.packed == os.path.join(str(tmp_path), "shard7", "grids.h5")


def test_provenance_marker_smoothed():
  cfg = build_cfg().fit
  c = view_config(cfg, v=3)
  assert c["smooth_fullfit"] is True and c["smooth_lam"] == LAM
  assert c["anchored"]["smooth"]["lam"] == LAM and c["anchored"]["view_in_mesh"] == 3


def test_provenance_marker_unsmoothed():
  cfg = build_cfg(["fit.smooth.lam=0.0"]).fit
  assert not an.smooth_active(cfg)
  c = view_config(cfg)
  assert c["smooth_fullfit"] is False and c["smooth_lam"] == 0.0
  # fit_anchored.yaml alone (the standalone fitter) stays off
  base = OmegaConf.load(os.path.join(ROOT, "conf", "fit_anchored.yaml"))
  for k in ("defaults", "hydra"):
    base.pop(k, None)
  assert view_config(base)["smooth_fullfit"] is False


def test_provenance_marker_per_view_lams():
  cfg = build_cfg(["fit.smooth.lam=0.0", "fit.smooth.lam_views={2:0.001}"]).fit
  assert view_config(cfg, v=2)["smooth_lam"] == 0.001
  assert view_config(cfg, v=0)["smooth_lam"] == 0.0 and view_config(cfg, v=0)["smooth_fullfit"] is True
