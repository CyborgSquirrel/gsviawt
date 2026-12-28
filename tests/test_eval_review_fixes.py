"""The Dec 23 code-review fixes of the eval tooling (bla/code_review/3): eval_diffusion checks the checkpoint's x0 encoding / dead
slots / fill against the run config (RISK-1), refuses hidden_shift <= 0 and kid with several (checkpoint, weights) before any work,
writes a mesh-clustered SE (additive, the existing columns unchanged); kid_compare pairs on source_view too."""
import os
import sys

import numpy as np
import pytest
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import eval_diffusion  # noqa: E402
import gs_fill  # noqa: E402
import kid_compare as kc  # noqa: E402
import train_gs  # noqa: E402


@pytest.mark.parametrize("alpha", [0, 0.0, -1.0])
def test_eval_refuses_hidden_shift_alpha_le_0(alpha):
  with pytest.raises(SystemExit, match="hidden_shift"):
    eval_diffusion.check_eval_args(OmegaConf.create({"hidden_shift": alpha, "checkpoints": ["a"], "weights": ["ema"]}))
  eval_diffusion.check_eval_args(OmegaConf.create({"hidden_shift": 32, "checkpoints": ["a"], "weights": ["ema"]}))


def test_eval_checks_the_checkpoint_config():
  run = OmegaConf.create({"diffusion": {"enabled": True, "scale_encoding": {"rot_form": "bk"},
                                        "fill": {"mode": "on", "free": "dead", "freed_opacity": "keep"}}})
  ckpt = {"x0_encoding": train_gs.x0_encoding(run), "x0_dead_slots": train_gs.dead_slots(run), "x0_fill": train_gs.x0_fill(run)}
  eval_diffusion.check_checkpoint_config(ckpt, run, "c.ckpt")
  with pytest.raises(SystemExit, match="diffusion.fill"):
    eval_diffusion.check_checkpoint_config({**ckpt, "x0_fill": gs_fill.normalize_fill({"mode": "on", "free": "dead"})}, run, "c")
  with pytest.raises(SystemExit, match="scale_encoding"):
    eval_diffusion.check_checkpoint_config({**ckpt, "x0_encoding": None}, run, "c")
  plain = OmegaConf.create({"diffusion": {"enabled": True}})
  eval_diffusion.check_checkpoint_config({}, plain, "old.ckpt")   # an old checkpoint (no keys) of a run without them: passes
  with pytest.raises(SystemExit, match="dead_slots"):
    eval_diffusion.check_checkpoint_config({"x0_dead_slots": {"mode": "unoccupied"}}, plain, "c")


def test_eval_refuses_kid_with_several_checkpoints_or_weights():
  ok = OmegaConf.create({"kid": {"enabled": True}, "checkpoints": ["a"], "weights": ["ema"]})
  eval_diffusion.check_eval_args(ok)
  for bad in ({"checkpoints": ["a", "b"]}, {"weights": ["raw", "ema"]}):
    with pytest.raises(SystemExit, match="kid"):
      eval_diffusion.check_eval_args(OmegaConf.merge(ok, bad))
  eval_diffusion.check_eval_args(OmegaConf.create({"kid": {"enabled": False}, "checkpoints": ["a", "b"], "weights": ["raw", "ema"]}))


def test_mesh_clustered_se_additive(tmp_path):
  rows = []
  for mesh, vals in ((0, [1.0, 1.0, 1.0]), (1, [3.0]), (2, [2.0, 4.0])):
    for k, v in enumerate(vals):
      rows.append({"checkpoint": "c", "weights": "ema", "set": "s", "volume": len(rows), "mesh": mesh, "source_view": k,
                   "target_views": "1 2", "method": "sample", **{m: v for m in eval_diffusion.METRICS}})
  cfg = OmegaConf.create({"x": 1})
  eval_diffusion.write_outputs(cfg, str(tmp_path), rows, [{"a": 1}])
  import json
  r = json.load(open(tmp_path / "summary.json"))
  e = r["results"][0]
  v = np.array([1, 1, 1, 3, 2, 4], float)
  assert e["n_volumes"] == 6 and e["n_meshes"] == 3
  assert np.isclose(e["psnr"], v.mean()) and np.isclose(e["psnr_se"], v.std(ddof=1) / np.sqrt(6))   # (unchanged columns)
  per = np.array([1.0, 3.0, 3.0])
  assert np.isclose(e["psnr_se_mesh"], per.std(ddof=1) / np.sqrt(3))
  assert "mesh-clustered" in r["notes"] and r["config"] == {"x": 1}


def test_kid_pairing_checks_source_view():
  from test_kid import clustered, feature_file
  rng = np.random.default_rng(2)
  gen, gt, mesh = clustered(rng, 6, 4, 8)
  view = np.tile(np.arange(4), 6)
  a = {**feature_file(gen, gt, mesh, view), "source_view": mesh * 10}
  kc.compare(a, {**a, "gen": gen + 0.1})
  with pytest.raises(SystemExit, match="source views"):
    kc.compare(a, {**a, "source_view": mesh * 10 + 1})
  kc.compare(feature_file(gen, gt, mesh, view), feature_file(gen, gt, mesh, view))   # (files without source_view: as before)
