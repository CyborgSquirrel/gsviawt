"""The Dec 23 code-review fixes (bla/code_review/1-3) besides the RNG (test_resume_rng.py), the validation workers
(test_val_workers.py) and the batched fill (test_fill_batch_batched.py): the moments cache's side-file stamp, lock + inject,
hidden_shift's alpha, the bk + repeel refusal, seeded random encodings, the dense PackIndex cache, the point-drop / accumulation
refusal (the eval's: test_eval_review_fixes.py)."""
import logging
import os
import random
import sys
import types

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import grid_io  # noqa: E402
import gs_diffusion as gd  # noqa: E402
import gs_fill  # noqa: E402
import gs_rotfix  # noqa: E402
import train_gs  # noqa: E402
from test_sample_inject import B, H, L, W, shell  # noqa: E402

M = train_gs.GSLightningModule


# ------------------------------------------------------------------------------------------------- moments cache: side files
def _moments_setup(tmp_path, monkeypatch, encoding):
  packed = tmp_path / "grids.h5"
  packed.write_bytes(b"packed")
  picks = gs_rotfix.picks_path(str(packed))
  with open(picks, "wb") as f:
    f.write(b"picks v1")
  hit = torch.zeros(6, 4, 4, dtype=torch.bool)
  hit[0, :2] = True
  calls = []

  def encode(g, source, rng=None, **kw):
    calls.append(1)
    x = np.zeros((gd.CHANNELS, 6, 4, 4), np.float32)
    x[:, 0, :2] = len(calls)
    return x

  monkeypatch.setattr(gd, "read_grid", lambda path: None)
  monkeypatch.setattr(gd, "grid_picks", lambda *a: None)
  monkeypatch.setattr(gd, "encode_grid", encode)
  ds = types.SimpleNamespace(encoding=gd.normalize_encoding(encoding), inner=[{"source": {"hit": hit}, "source_view": 3}])
  return ds, grid_io.GridRef(str(packed), "grids/7"), str(tmp_path / ".x0_moments"), calls, picks


def _bump(path, data):
  st = os.stat(path)
  with open(path, "wb") as f:
    f.write(data)
  os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))


def test_moments_stamp_includes_the_bk_picks_file(tmp_path, monkeypatch):
  ds, ref, cache_dir, calls, picks = _moments_setup(tmp_path, monkeypatch, {"rot_form": "bk"})
  gd._grid_moments(ds, 0, ref, cache_dir)
  gd._grid_moments(ds, 0, ref, cache_dir)
  assert len(calls) == 1                                  # cached
  entry = gd._moments_entry(ref, os.path.join(cache_dir, gd.stats_tag(ds)))[0]
  with np.load(entry) as z:
    assert z["stamp"].tolist() == gd._moments_entry(ref, None)[1].tolist()   # the grid's stamp as before (older copies read it)
    assert "picks" in str(z["side"]) or "rotbk" in str(z["side"])
  _bump(picks, b"picks v2 (compute_rot_bk.py again)")
  gd._grid_moments(ds, 0, ref, cache_dir)
  assert len(calls) == 2                                  # recomputed: the picks changed


def test_moments_legacy_entry_without_side_stamp(tmp_path, monkeypatch):
  """An entry from code before the side stamp: current if written after the side file's last change, recomputed otherwise."""
  ds, ref, cache_dir, calls, picks = _moments_setup(tmp_path, monkeypatch, {"rot_form": "bk"})
  entry, stamp = gd._moments_entry(ref, os.path.join(cache_dir, gd.stats_tag(ds)))
  os.makedirs(os.path.dirname(entry))
  z = np.zeros(gd.CHANNELS)
  np.savez(entry, stamp=stamp, s=z, s2=z, n=8, lo=z, hi=z)   # (the old writer: no "side")
  os.utime(picks, ns=(os.stat(entry).st_mtime_ns - 10 ** 9,) * 2)
  gd._grid_moments(ds, 0, ref, cache_dir)
  assert len(calls) == 0                                  # older picks: the legacy entry is current
  os.utime(picks, ns=(os.stat(entry).st_mtime_ns + 10 ** 9,) * 2)
  gd._grid_moments(ds, 0, ref, cache_dir)
  assert len(calls) == 1                                  # picks newer than the entry: recomputed


def test_moments_without_side_files_as_before(tmp_path, monkeypatch):
  ds, ref, cache_dir, calls, picks = _moments_setup(tmp_path, monkeypatch, None)
  assert gd.moments_side_files(ds, ref) == []
  gd._grid_moments(ds, 0, ref, cache_dir)
  _bump(picks, b"unrelated")
  gd._grid_moments(ds, 0, ref, cache_dir)
  assert len(calls) == 1
  with np.load(gd._moments_entry(ref, cache_dir)[0]) as z:
    assert "side" not in z.files and sorted(z.files) == ["hi", "lo", "n", "s", "s2", "stamp"]


def test_moments_side_files_importance(tmp_path, monkeypatch):
  ds = types.SimpleNamespace(encoding=gd.normalize_encoding(None),
                             fill=gs_fill.normalize_fill({"mode": "on", "free": "importance", "masks": str(tmp_path)}))
  monkeypatch.setattr(gs_fill, "importance_file", lambda masks, path: os.path.join(masks, "imp.h5"))
  assert gd.moments_side_files(ds, grid_io.GridRef("/x/grids.h5", "grids/0")) == [os.path.join(str(tmp_path), "imp.h5")]
  assert gd.moments_side_files(ds, "/x/mesh0_view3.h5") == []   # (per-file grids: neither side file applies)


# ---------------------------------------------------------------------------------------------------------- sampler fixes
def test_inject_skips_locked_layers():
  """lock [0] + inject sh_dc: the locked layer stays the clean lock x0 in every model input and in the output (it used to get the
  injected field noised to its schedule t); the free layers still get the injection."""
  hit = torch.ones(B, L, H, W, dtype=torch.bool)
  lock_x0 = torch.randn(B, L, gd.CHANNELS, H, W)
  inj_x0 = torch.randn(B, L, gd.CHANNELS, H, W)
  m, calls = shell()
  out = m.sample(torch.zeros(B, 3, 4, 4), hit, seeds=[7, 8], steps=4, lock=(lock_x0, [0]), inject=(inj_x0, ["sh_dc"]))
  col = gd.X0_SLICES["sh_dc"]
  for xn, _ in calls:
    assert torch.equal(xn[:, 0], lock_x0[:, 0])
  m2, calls2 = shell()
  m2.sample(torch.zeros(B, 3, 4, 4), hit, seeds=[7, 8], steps=4, inject=(inj_x0, ["sh_dc"]))
  for (xn, _), (xn2, _) in zip(calls, calls2):
    torch.testing.assert_close(xn[:, 1:, col], xn2[:, 1:, col])   # the free layers' injected channels: as without the lock
  ref = gd.decode_x0(lock_x0.float(), m.x0_mean, m.x0_std, m.x0_lo, m.x0_hi)
  torch.testing.assert_close(out["sh_dc"][:, 0], ref["sh_dc"][:, 0])


@pytest.mark.parametrize("alpha", [0, 0.0, -1.0])
def test_hidden_shift_alpha_must_be_positive(alpha):
  m, _ = shell()
  with pytest.raises(ValueError, match="hidden_shift"):
    m.sample(torch.zeros(B, 3, 4, 4), torch.ones(B, L, H, W, dtype=torch.bool), seeds=[1, 2], steps=2, hidden_shift=alpha)
  m.sample(torch.zeros(B, 3, 4, 4), torch.ones(B, L, H, W, dtype=torch.bool), seeds=[1, 2], steps=2, hidden_shift=32)


class _Col(list):
  def to_list(self):
    return list(self)


class _Inner:
  volumes = types.SimpleNamespace(df={"view_idx": _Col([5, 6])})

  def __len__(self):
    return 2

  def __getitem__(self, i):
    return {"source_view": [5, 6][i], "source": {}}


def test_bk_with_repeel_refused_truncate_allowed():
  with pytest.raises(ValueError, match="repeel"):
    gd.GridTargetDataset(_Inner(), {5: "a", 6: "b"}, {"rot_form": "bk"}, point_drop={"mode": "on", "rule": "repeel"})
  gd.GridTargetDataset(_Inner(), {5: "a", 6: "b"}, {"rot_form": "bk"}, point_drop={"mode": "on", "rule": "truncate"})
  gd.GridTargetDataset(_Inner(), {5: "a", 6: "b"}, {"rot_form": "keep"}, point_drop={"mode": "on", "rule": "repeel"})


def test_random_encodings_follow_torch_seed_and_default_draws_nothing(monkeypatch):
  seen = []
  monkeypatch.setattr(gd, "read_grid", lambda path: {})
  monkeypatch.setattr(gd, "grid_picks", lambda *a: None)

  def encode(grid, source, rng=None, **k):
    seen.append(None if rng is None else int(rng.integers(1 << 30)))
    return np.zeros((gd.CHANNELS, 1, 1, 1), np.float32)
  monkeypatch.setattr(gd, "encode_grid", encode)
  ds = gd.GridTargetDataset(_Inner(), {5: "a", 6: "b"}, {"rot_form": "random"})
  torch.manual_seed(3); ds[0]; torch.manual_seed(3); ds[0]; torch.manual_seed(4); ds[0]
  assert seen[0] == seen[1] != seen[2]                    # reproducible under the (worker's) torch seed
  plain = gd.GridTargetDataset(_Inner(), {5: "a", 6: "b"}, None)
  torch.manual_seed(3)
  want = torch.rand(2)
  torch.manual_seed(3)
  plain[0]
  assert torch.equal(torch.rand(2), want) and seen[-1] is None   # the default encoding: no draw, no rng (as before)


def test_dense_pack_cached_and_equal_to_a_fresh_one():
  a, b = gd.dense_pack(2, 3, 5, "cpu"), gd.dense_pack(2, 3, 5, torch.device("cpu"))
  assert a is b
  fresh = gd.PackIndex(torch.ones(2, 3, 5, dtype=torch.bool))
  for k in ("flat", "b", "l", "p", "frame", "cu_frame", "cu_global", "ray_table", "ray_col"):
    assert torch.equal(getattr(a, k), getattr(fresh, k)), k
  assert (a.max_frame, a.max_global, a.T) == (fresh.max_frame, fresh.max_global, fresh.T)


def test_point_drop_with_accumulation_refused():
  cfg = OmegaConf.create({"diffusion": {"enabled": True, "point_drop": {"mode": "on"}}})
  fake = types.SimpleNamespace(cfg=cfg, spike_skip=None, trainer=types.SimpleNamespace(accumulate_grad_batches=2, world_size=1))
  with pytest.raises(ValueError, match="accumulate_grad_batches"):
    M.on_fit_start(fake)
  fake.trainer.accumulate_grad_batches = 1
  M.on_fit_start(fake)
