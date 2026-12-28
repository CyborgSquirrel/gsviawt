"""fit_batched.py: the reference's random streams, the fine-tune batching, and (CUDA) the batched combined fit / fine-tune ==
anchored_3dgs.fit_combined / finetune per mesh / view on small synthetic scenes (to gsplat's nondeterministic-backward noise),
padding never changes, the per-mesh offset lr (scene_extent) is honoured."""
import json
import numpy as np
import torch.nn.functional as F
import pytest
import torch
from omegaconf import OmegaConf

import anchored_3dgs as an
import fit_batched as fb

CPU = torch.device("cpu")


def _cfg(background="color", combined_steps=40, finetune_steps=30):
  c = OmegaConf.load(fb.__file__.replace("fit_batched.py", "conf/fit_anchored.yaml"))
  c = OmegaConf.merge(c, {"loss": {"background": background}, "combined": {"steps": combined_steps},
                          "finetune": {"steps": finetune_steps}, "hdf5_path": "x", "mesh_index": 0, "output_dir": "y",
                          "fast_step": False})   # the reference loops (their toy renderer is patched into an.render)
  return c


def test_combined_streams_match_the_reference_order():
  sv, cam, bg = fb.combined_streams(0, 7, 50, "color", CPU)
  rng = np.random.default_rng(0)
  views = list(range(7))
  gen = an.noise_generator(CPU, 0)
  for i in range(50):
    assert sv[i] == int(rng.choice(views)) and cam[i] == int(rng.choice(views))
    assert torch.equal(bg[i], torch.rand(3, generator=gen))
  _, _, bgb = fb.combined_streams(0, 7, 5, "black", CPU)
  assert not bgb.any()


def test_bg_stream_seed_list():
  g = an.noise_generator(CPU, [0, 3, 11])
  ref = torch.stack([torch.rand(3, generator=g) for _ in range(9)])
  assert torch.equal(fb.bg_stream("color", [0, 3, 11], 9, CPU), ref)


def test_batches_of():
  sizes = [50, 10, 40, 30, 20, 60, 70]
  bs = fb.batches_of(sizes, 3, 130)
  assert sorted(i for b in bs for i in b) == list(range(7))
  for b in bs:
    ns = [sizes[i] for i in b]
    assert len(b) <= 3 and (len(b) == 1 or len(b) * max(ns) <= 130) and ns == sorted(ns)


def _flat(rng, n):
  return {"means_original": torch.tensor(rng.normal(size=(n, 3)), dtype=torch.float32),
          "offset": torch.tensor(rng.normal(size=(n, 3)) * 0.01, dtype=torch.float32),
          "scales": torch.tensor(rng.normal(size=(n, 3)) - 3, dtype=torch.float32),
          "quats": torch.tensor(rng.normal(size=(n, 4)), dtype=torch.float32),
          "opacities": torch.tensor(rng.normal(size=n), dtype=torch.float32),
          "sh0": torch.tensor(rng.normal(size=(n, 1, 3)), dtype=torch.float32)}


def test_flat_batch_round_trip_and_padding():
  rng = np.random.default_rng(0)
  flats = [_flat(rng, n) for n in (5, 9, 2)]
  b = fb.FlatBatch(flats, CPU)
  assert b.Nmax == 9
  for i, f in enumerate(flats):
    g = b.flat_of(i)
    for k in f:
      assert torch.equal(g[k], f[k])
  assert (b.p["opacities"][2, 2:] == fb.PAD_OPACITY).all() and (b.p["scales"][0, 5:] == fb.PAD_SCALE).all()


# ------------------------------------------------------------------------------------------------------------------ CUDA

def _scene(rng, n_anchor, n_views, hw=48, levels=3):
  """synthetic anchors (build_anchors' dict) + views (load_view's camera / target keys) on a small sphere of cameras."""
  pos = rng.uniform(-0.5, 0.5, size=(n_anchor, 3))
  views, labels, levs, counts = [], [], [], []
  for v in range(n_views):
    th = 2 * np.pi * v / n_views
    eye = np.array([2.5 * np.cos(th), 2.5 * np.sin(th), 0.6])
    f = -eye / np.linalg.norm(eye)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    w2c = np.eye(4); w2c[:3, :3] = np.stack([r, -u, f]); w2c[:3, 3] = -w2c[:3, :3] @ eye
    K = np.array([[hw * 1.2, 0, hw / 2], [0, hw * 1.2, hw / 2], [0, 0, 1]], np.float32)
    img = rng.uniform(0, 1, size=(hw, hw, 3)).astype(np.float32)
    alpha = (rng.uniform(size=(hw, hw, 1)) > 0.3).astype(np.float32)
    views.append({"gt": img * alpha, "alpha": alpha, "viewmat": w2c.astype(np.float32), "K": K})
    sub = np.sort(rng.choice(n_anchor, size=int(rng.integers(n_anchor // 3, n_anchor // 2)), replace=False))
    labels.append(sub); levs.append(rng.integers(0, levels, size=len(sub))); counts.append(len(sub))
  anchors = {"pos": pos, "foot": rng.uniform(0.02, 0.05, size=n_anchor), "color": rng.uniform(size=(n_anchor, 3)),
             "labels": np.concatenate(labels), "levels": np.concatenate(levs), "slot_counts": np.array(counts, np.int64)}
  return anchors, views


def _ref_combined(anchors, views, cfg, se, dev):
  cams = an.Cameras(views, dev)
  anchors_t = {"pos": torch.tensor(anchors["pos"], device=dev, dtype=torch.float32),
               "labels": [torch.tensor(x, device=dev) for x in an.per_view(anchors["labels"], anchors["slot_counts"])],
               "levels": [torch.tensor(x, device=dev) for x in an.per_view(anchors["levels"], anchors["slot_counts"])]}
  params = {k: v.requires_grad_(True) for k, v in an.init_params(anchors, int(cfg.levels), float(cfg.init_opacity), dev).items()}
  photo, _ = an.fit_combined(params, anchors_t, cams, cfg, se, np.random.default_rng(int(cfg.seed)),
                             gen=an.noise_generator(dev, int(cfg.seed)))
  return {k: v.detach() for k, v in params.items()}, photo


def _q(a, b, x):
  return float(torch.quantile((a - b).abs().flatten().double().cpu(), x))


@pytest.mark.cuda
@pytest.mark.parametrize("background", ["color", "black"])
@pytest.mark.parametrize("fast", [False, True])
def test_combined_batched_equals_per_mesh(background, fast):
  """(a) batching is exact up to gsplat noise: 3 meshes in one batch == each alone through the same code (B = 1);
  (b) the batched path vs the reference loop: within a loose absolute band. The reference (packed render, tiny scene) is nearly
  deterministic (reruns differ by ~1e-7); the unpacked render / fast step reassociate floats, which grows to ~1e-3 (quaternions,
  p99) over 40 steps (bla/fit_speed/throughput/band_check.py); the full-fit equivalence is judged on real meshes (val_fit.py)."""
  if not torch.cuda.is_available():
    pytest.skip("no CUDA")
  dev = torch.device("cuda")
  cfg = _cfg(background, combined_steps=40)
  rng = np.random.default_rng(1)
  scenes = [_scene(rng, n, 6) for n in (300, 180, 420)]
  ses = [1.3, 2.2, 0.7]   # different scene_extents: the offset lr differs per mesh
  st = fb.Steps(fast, compile_=False)
  jobs = [{"anchors": a, "cams": an.Cameras(v, dev)} for a, v in scenes]
  res = fb.fit_combined_b(jobs, cfg, ses, st, dev, log_every=0)
  for (a, v), se, j, (p, photo, _) in zip(scenes, ses, jobs, res):
    p1, photo1, _ = fb.fit_combined_b([j], cfg, [se], st, dev, log_every=0)[0]
    ref, ref_photo = _ref_combined(a, v, cfg, se, dev)
    for k in an.PARAM_KEYS:
      assert p[k].shape == ref[k].shape
      assert _q(p[k], p1[k], 0.99) < 2e-3 and _q(p[k], p1[k], 1.0) < 1e-2, (k, "batched vs B=1")
      assert _q(p[k], ref[k], 0.99) < 3e-3 and _q(p[k], ref[k], 1.0) < 2e-2, (k, "vs reference")
    assert np.allclose(photo, ref_photo, rtol=5e-3, atol=1e-5)
    assert np.allclose(photo, photo1, rtol=5e-3, atol=1e-5)


def _ref_finetune(flat, views, cfg, se, key, dev):
  cams = an.Cameras(views, dev)
  f = {k: v.clone().to(dev) for k, v in flat.items()}
  photo, _ = an.finetune(f, cams, cfg, se, np.random.default_rng(key), gen=an.noise_generator(dev, key))
  return f, photo


@pytest.mark.cuda
@pytest.mark.parametrize("fast", [False, True])
def test_finetune_batched_equals_per_view(fast):
  if not torch.cuda.is_available():
    pytest.skip("no CUDA")
  dev = torch.device("cuda")
  cfg = _cfg("color", finetune_steps=30)
  rng = np.random.default_rng(2)
  anchors, views = _scene(rng, 400, 6)
  params = an.init_params(anchors, 3, 0.1, dev)
  params["offset"] += 0.01 * torch.randn_like(params["offset"])
  pos = torch.tensor(anchors["pos"], device=dev, dtype=torch.float32)
  labels = an.per_view(anchors["labels"], anchors["slot_counts"])
  levels = an.per_view(anchors["levels"], anchors["slot_counts"])
  js = [0, 3, 5]
  flats = [an.view_params(params, pos, torch.tensor(labels[j], device=dev), torch.tensor(levels[j], device=dev)) for j in js]
  b = fb.FlatBatch([{k: v.clone() for k, v in f.items()} for f in flats], dev)
  cams = an.Cameras(views, dev)
  photo = fb.finetune_b(b, cams, cfg, 1.7, [[0, 9, j] for j in js], fb.Steps(fast, compile_=False))
  for i, (j, f) in enumerate(zip(js, flats)):
    ref, ref_photo = _ref_finetune(f, views, cfg, 1.7, [0, 9, j], dev)
    got = b.flat_of(i)
    for k in an.PARAM_KEYS:
      d = (got[k] - ref[k]).abs().max().item()
      assert d < 2e-3, (k, d)
    assert np.allclose(photo[:, i], ref_photo, rtol=2e-3, atol=1e-5)
  for k, fill in (("opacities", fb.PAD_OPACITY), ("scales", fb.PAD_SCALE)):
    for i in range(b.B):
      assert (b.p[k][i, b.N[i]:] == fill).all(), k


@pytest.mark.cuda
def test_heldout_psnr_b_equals_reference():
  if not torch.cuda.is_available():
    pytest.skip("no CUDA")
  dev = torch.device("cuda")
  rng = np.random.default_rng(3)
  anchors, views = _scene(rng, 300, 5)
  params = an.init_params(anchors, 3, 0.5, dev)
  pos = torch.tensor(anchors["pos"], device=dev, dtype=torch.float32)
  labels = an.per_view(anchors["labels"], anchors["slot_counts"])
  levels = an.per_view(anchors["levels"], anchors["slot_counts"])
  flats = [an.view_params(params, pos, torch.tensor(labels[j], device=dev), torch.tensor(levels[j], device=dev)) for j in (1, 2)]
  held = an.Cameras(views[3:], dev)
  got = fb.heldout_psnr_b(fb.FlatBatch(flats, dev), held)
  for i, f in enumerate(flats):
    assert abs(got[i] - an.heldout_psnr(an.flat_render_params(f), held)) < 1e-3


# ------------------------------------------------------------------------------------------------- CPU, toy rasterizer
# gsplat has no CPU path: both the reference loops (anchored_3dgs.render) and the batched ones (fit_batched.rasterize) render with
# the same toy differentiable rasterizer (the activations / clamps of each path are kept)

def _toy_raster(means, quats, scales, opac, colors, viewmat, K, W_, H_):
  R, t = viewmat[:3, :3], viewmat[:3, 3]
  cam = means @ R.T + t
  uv = cam[:, :2] / cam[:, 2:].abs().clamp(min=0.5) * K[0, 0] + K[:2, 2]
  ys, xs = torch.meshgrid(torch.arange(H_, dtype=means.dtype), torch.arange(W_, dtype=means.dtype), indexing="ij")
  pix = torch.stack([xs.reshape(-1), ys.reshape(-1)], -1)
  d2 = ((pix[None] - uv[:, None]) ** 2).sum(-1)
  w = opac[:, None] * torch.exp(-d2 / (2.0 + 50 * scales.prod(-1)[:, None])) * (1 + quats[:, :1] ** 2)
  col = an.SH_C0 * colors[:, 0] + 0.5
  den = w.sum(0)
  return ((w.T @ col) / (1 + den)[:, None]).reshape(H_, W_, 3), (den / (1 + den)).reshape(H_, W_, 1)


def _toy_render(p, sh, viewmats, Ks, width, height, packed=True, backgrounds=None):
  rgb, alpha = _toy_raster(p["means"], F.normalize(p["quats"], dim=-1), torch.exp(p["scales"]), torch.sigmoid(p["opacities"]),
                           p["sh0"], viewmats[0], Ks[0], width, height)
  return rgb[None].clamp(0, 1), alpha[None].clamp(0, 1), {}


def _toy_rasterize_b(means, quats, scales, opacities, sh0, viewmats, Ks, W, H):
  outs = [_toy_raster(means[b], F.normalize(quats[b], dim=-1), torch.exp(scales[b]), torch.sigmoid(opacities[b]), sh0[b],
                      viewmats[b], Ks[b], W, H) for b in range(len(means))]
  return torch.stack([o[0] for o in outs]), torch.stack([o[1] for o in outs])


@pytest.fixture
def toy(monkeypatch):
  import smooth_fast
  monkeypatch.setattr(an, "render", _toy_render)
  monkeypatch.setattr(fb, "rasterize", _toy_rasterize_b)
  smooth_fast.set_compile(False)
  yield
  smooth_fast.set_compile(True)


def _toy_scene(rng, n_anchor, n_views, hw=12):
  pos = rng.normal(0, 0.5, size=(n_anchor, 3))
  views, labels, levs, counts = [], [], [], []
  for v in range(n_views):
    ang = 2 * np.pi * v / n_views
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = [3 * np.sin(ang), 0.2 * v, 3 * np.cos(ang)]
    img = rng.random((hw, hw, 3)).astype(np.float32)
    alpha = (rng.random((hw, hw, 1)) > 0.3).astype(np.float32)
    views.append({"gt": img * alpha, "alpha": alpha, "viewmat": np.linalg.inv(pose).astype(np.float32),
                  "K": np.array([[8, 0, hw / 2], [0, 8, hw / 2], [0, 0, 1]], np.float32)})
    sub = rng.permutation(n_anchor)[:rng.integers(n_anchor // 2, n_anchor)]
    labels.append(sub); levs.append(rng.integers(0, 3, len(sub))); counts.append(len(sub))
  anchors = {"pos": pos, "foot": rng.uniform(0.02, 0.1, n_anchor), "color": rng.random((n_anchor, 3)),
             "labels": np.concatenate(labels), "levels": np.concatenate(levs), "slot_counts": np.array(counts, np.int64)}
  return anchors, views


@pytest.mark.parametrize("background", ["color", "black"])
@pytest.mark.parametrize("fast", [False, True])
def test_toy_combined_batched_equals_per_mesh(toy, background, fast):
  cfg = _cfg(background, combined_steps=25)
  rng = np.random.default_rng(4)
  scenes = [_toy_scene(rng, n, nv) for n, nv in ((60, 4), (40, 5), (75, 4))]   # different anchor and view counts
  ses = [1.3, 2.2, 0.7]
  jobs = [{"anchors": a, "cams": an.Cameras(v, CPU)} for a, v in scenes]
  res = fb.fit_combined_b(jobs, cfg, ses, fb.Steps(fast, compile_=False), CPU, log_every=0)
  for (a, v), se, (p, photo, _) in zip(scenes, ses, res):
    ref, ref_photo = _ref_combined(a, v, cfg, se, CPU)
    for k in an.PARAM_KEYS:
      moved = (ref[k] - an.init_params(a, 3, 0.1, CPU)[k]).abs().max().item()
      assert torch.allclose(p[k], ref[k], atol=1e-4 * max(moved, 1e-6) + 1e-6), (k, (p[k] - ref[k]).abs().max().item(), moved)
    assert np.allclose(photo, ref_photo, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("fast", [False, True])
def test_toy_finetune_batched_equals_per_view(toy, fast):
  cfg = _cfg("color", finetune_steps=20)
  rng = np.random.default_rng(5)
  anchors, views = _toy_scene(rng, 70, 5)
  params = an.init_params(anchors, 3, 0.1, CPU)
  params["offset"] += 0.05 * torch.randn(params["offset"].shape, generator=torch.Generator().manual_seed(1))
  pos = torch.tensor(anchors["pos"], dtype=torch.float32)
  labels = an.per_view(anchors["labels"], anchors["slot_counts"])
  levels = an.per_view(anchors["levels"], anchors["slot_counts"])
  js = [0, 2, 4]
  flats = [an.view_params(params, pos, torch.tensor(labels[j]), torch.tensor(levels[j])) for j in js]
  b = fb.FlatBatch([{k: v.clone() for k, v in f.items()} for f in flats], CPU)
  photo = fb.finetune_b(b, an.Cameras(views, CPU), cfg, 1.7, [[0, 9, j] for j in js], fb.Steps(fast, compile_=False))
  for i, (j, f) in enumerate(zip(js, flats)):
    ref, ref_photo = _ref_finetune(f, views, cfg, 1.7, [0, 9, j], CPU)
    got = b.flat_of(i)
    for k in an.PARAM_KEYS:
      assert torch.allclose(got[k], ref[k], atol=1e-5), (k, (got[k] - ref[k]).abs().max().item())
    assert np.allclose(photo[:, i], ref_photo, rtol=1e-4, atol=1e-7)


# ----------------------------------------------------------------------------------------- end to end (CPU, toy rasterizer)

def _synthetic_h5(path, n_mesh=3, n_views=6, hw=12, L=2, seed=0):
  """a tiny render_objaverse-style h5: depth peel of a noisy sphere seen from n_views cameras per mesh, RGBA images, normals"""
  import h5py
  g = np.random.default_rng(seed)
  rows = {k: [] for k in ("depth_peel", "depth_peel_normals", "depth_intrinsics", "camera_pose", "images", "image_intrinsics",
                         "mesh_index")}
  K = np.array([[10, 0, hw / 2], [0, 10, hw / 2], [0, 0, 1]], np.float32)
  for m in range(n_mesh):
    for v in range(n_views):
      ang = 2 * np.pi * v / n_views
      eye = np.array([3 * np.sin(ang), 0.3 * m, 3 * np.cos(ang)], np.float32)
      z = -eye / np.linalg.norm(eye); x = np.cross([0, 1, 0], -z); x /= np.linalg.norm(x); y = np.cross(-z, x)
      pose = np.eye(4, dtype=np.float32); pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = x, y, -z, eye
      d = np.full((hw, hw, L), np.nan, np.float32)
      mask = g.random((hw, hw)) > 0.2
      d[..., 0][mask] = 2.5 + 0.05 * g.random(mask.sum())
      m2 = mask & (g.random((hw, hw)) > 0.6)
      d[..., 1][m2] = 3.2 + 0.05 * g.random(m2.sum())
      n = g.normal(size=(hw, hw, L, 3)).astype(np.float32)
      img = np.concatenate([g.integers(0, 256, (hw, hw, 3)), np.where(mask, 255, 0)[..., None]], -1).astype(np.uint8)
      for k, val in (("depth_peel", d), ("depth_peel_normals", n), ("depth_intrinsics", K), ("camera_pose", pose),
                     ("images", img), ("image_intrinsics", K), ("mesh_index", m)):
        rows[k].append(val)
  with h5py.File(path, "w") as f:
    for k, val in rows.items():
      f.create_dataset(k, data=np.stack(rows[k]) if k != "mesh_index" else np.array(val, np.int64))
    f.create_dataset("mesh_paths", data=np.array([f"/x/mesh{m}.glb" for m in range(n_mesh)], dtype=object),
                     dtype=h5py.string_dtype())


def _e2e_cfg(h5, out, **kw):
  import os
  here = os.path.dirname(fb.__file__)
  base = OmegaConf.load(os.path.join(here, "conf/fit_anchored.yaml"))
  mine = OmegaConf.load(os.path.join(here, "conf/fit_batched.yaml"))
  mine.pop("defaults")
  base.pop("defaults", None)
  base.pop("hydra", None)
  cfg = OmegaConf.merge(base, mine, {"hdf5_path": str(h5), "output_dir": str(out), "device": "cpu", "loss": {"background": "color"},
                                     "regression": {"held_views": [4, 5]}, "combined": {"steps": 12}, "finetune": {"steps": 6},
                                     "log_every": 1000, "fast_step": False})   # fit_anchored's reference loops (toy an.render)
  return OmegaConf.merge(cfg, kw)


@pytest.mark.parametrize("fast,smooth,fastpen", [(False, 0.0, False), (True, 0.0, False), (False, 0.5, False), (True, 0.5, False),
                                                 (False, "scale", False), (False, "per_mesh", False),
                                                 (True, 0.5, True), (False, "scale", True), (True, "per_mesh", True)])
def test_e2e_driver_equals_fit_anchored(toy, tmp_path, fast, smooth, fastpen):
  """fit_batched.fit_shard (2 meshes per combined batch, 2 views per fine-tune batch, merge in a worker process, pack) writes the
  grids fit_anchored.py writes (toy rasterizer, CPU: deterministic), the regression scores, DONE markers, then packs + cleans."""
  import glob
  import os
  import fit_anchored as fa
  import grid_io
  h5 = tmp_path / "render.h5"
  _synthetic_h5(h5)
  ref_root, bat_root = tmp_path / "ref", tmp_path / "bat"
  # the fit-time penalty hooks: smooth (off at lam 0), or smooth + scale_reg together
  sm = ({"smooth": {"lam": 0.5, "ramp": 0.3}, "scale_reg": {"terms": [{"kind": "quad", "k": 1.0, "lam": 0.1}], "ramp": 0.2}}
        if smooth == "scale" else {"smooth": {"lam": smooth, "ramp": 0.3}} if smooth != "per_mesh" else {})
  # per_mesh: every mesh its own per-view lams through the {M} template (shard mode); the reference gets each mesh's table as an
  # explicit lam_views mapping, so a batched mesh using another mesh's lams would show
  lam_of = {M: {v: 0.2 * (M + 1) + 0.05 * v for v in range(4)} for M in range(3)}
  if smooth == "per_mesh":
    for M in range(3):
      (tmp_path / f"lam_mesh{M}.json").write_text(json.dumps({str(v): x for v, x in lam_of[M].items()}))
  for M in range(3):
    ref_sm = {"smooth": {"lam_views": lam_of[M]}} if smooth == "per_mesh" else sm
    c = _e2e_cfg(h5, ref_root, mesh_index=M, **ref_sm)
    c.pop("batch")   # (mesh_indices / packed stay null: fit_anchored's single-mesh mode)
    fa.main.__wrapped__(c)
  cfg = _e2e_cfg(h5, bat_root, mesh_indices="all", packed=str(tmp_path / "grids.h5"),
                 batch={"meshes": 2, "finetune": 2, "fast_step": fast, "compile": False, "prefetch": True, "fast_penalty": fastpen},
                 **({"smooth": {"lam_views": str(tmp_path / "lam_mesh{M}.json")}} if smooth == "per_mesh" else sm))
  fb.fit_shard(cfg)
  assert os.path.exists(tmp_path / "grids.h5") and not os.path.exists(bat_root / "grids_sparse")
  idx, _, _ = grid_io.read_packed_index(str(tmp_path / "grids.h5"))
  assert len(idx) == 3 * 4
  for M in range(3):
    st = bat_root / "_anchored" / f"mesh{M}"
    assert (st / "DONE").exists() and not (st / "combined.npz").exists() and not (st / "anchors.npz").exists()
    rb = json.load(open(st / "regression.json"))
    rr = json.load(open(ref_root / "_anchored" / f"mesh{M}" / "regression.json"))
    for k in ("shared", "finetuned"):
      assert sorted(rb[k]) == sorted(rr[k])
      for v in rr[k]:
        assert abs(rb[k][v] - rr[k][v]) < 1e-3, (M, k, v, rb[k][v], rr[k][v])
    for v in range(4):
      ref = grid_io.read_grid(str(ref_root / "grids_sparse" / f"mesh{M}_view{v}.h5"))
      row = int(ref.attrs["primary_view_row"])
      got = grid_io.read_grid(idx[row])
      assert np.array_equal(got.valid, ref.valid)
      for k in ref.rows:
        # with the smoothness term, the toy's near-isotropic Gaussians leave the quaternion a near-null direction of the loss:
        # Adam (eps 1e-15) turns 1e-9 float-order differences there into +-lr steps (losses and the other fields still agree)
        # (fast_penalty: the same, its other fields agree to ~1e-6; its quaternions differ from fast_penalty off by up to 3e-2)
        tol = (5e-2 if fastpen else 2e-2) if (smooth and k == "gaussian_quats") else 2e-4
        assert np.allclose(got.rows[k], ref.rows[k], atol=tol), (M, v, k, np.abs(got.rows[k] - ref.rows[k]).max())
      for a in ("mesh_index", "primary_view_in_mesh", "num_gaussians", "scene_extent", "source_h5", "supervision_views_rows"):
        assert got.attrs[a] == ref.attrs[a], a
  # rerun on the packed shard: a no-op
  fb.fit_shard(cfg)


def test_e2e_resume_mixed_state(toy, tmp_path):
  """a shard where one mesh is DONE, one has its combined fit + some views, one nothing: the driver finishes all three."""
  import os
  import shutil
  import fit_anchored as fa
  h5 = tmp_path / "render.h5"
  _synthetic_h5(h5)
  root = tmp_path / "fit"
  cfg = _e2e_cfg(h5, root, mesh_indices=[0, 1], batch={"meshes": 2, "finetune": 3, "fast_step": False, "compile": False,
                                                       "prefetch": False})
  fb.fit_shard(cfg)                                     # meshes 0, 1 DONE
  os.remove(root / "_anchored" / "mesh1" / "DONE")      # mesh 1: killed before its DONE, one grid lost
  os.remove(root / "grids_sparse" / "mesh1_view2.h5")
  before = {p: os.path.getmtime(p) for p in (root / "grids_sparse").glob("mesh0_*.h5")}
  cfg2 = _e2e_cfg(h5, root, mesh_indices="all", batch={"meshes": 2, "finetune": 3, "fast_step": False, "compile": False,
                                                       "prefetch": True})
  fb.fit_shard(cfg2)
  for M in range(3):
    assert (root / "_anchored" / f"mesh{M}" / "DONE").exists()
  assert (root / "grids_sparse" / "mesh1_view2.h5").exists()
  assert all(os.path.getmtime(p) == t for p, t in before.items())   # DONE mesh untouched


# ------------------------------------------------------------------------------------- OOM retry (CPU, toy, injected OOMs)

class _FakeOOM:
  """injects torch.OutOfMemoryError into the batched fits: a rasterize call with more than `combined_max` meshes (combined fit)
  / `finetune_max` grids (fine-tune, held-out PSNR) raises, after `after` calls of that attempt went through (mid-fit). Keeps
  weakrefs to the failed attempt's tensors (checked dead at the next attempt: the retry freed them) and the B of every attempt.
  kill(stage, B, meshes) -> True: raise a non-OOM error at that attempt's start (a preemption)."""

  def __init__(self, monkeypatch, combined_max=None, finetune_max=None, after=2, kill=None):
    import weakref
    self.combined_max, self.finetune_max, self.after, self.kill = combined_max, finetune_max, after, kill
    self.stage, self.calls, self.refs, self.attempts, self.ooms = None, 0, [], [], 0
    orig_c, orig_f, orig_h, orig_r = fb.fit_combined_b, fb.finetune_b, fb.heldout_psnr_b, fb.rasterize

    def enter(stage, B, meshes=None):
      import gc
      gc.collect()
      assert all(r() is None for r in self.refs), "the failed attempt's tensors are still alive"
      self.stage, self.calls = stage, 0
      if stage != "heldout":
        self.attempts.append((stage, B))
      if self.kill is not None and self.kill(stage, B, meshes):
        raise RuntimeError("killed (injected)")

    def c(jobs, *a, **k):
      enter("combined", len(jobs), [j["anchors"]["mesh"] for j in jobs])
      return orig_c(jobs, *a, **k)

    def f(batch, *a, **k):
      enter("finetune", batch.B)
      return orig_f(batch, *a, **k)

    def h(batch, *a, **k):
      enter("heldout", batch.B)
      return orig_h(batch, *a, **k)

    def r(means, *a):
      self.calls += 1
      lim = self.combined_max if self.stage == "combined" else self.finetune_max
      if lim is not None and means.shape[0] > lim and self.calls > self.after:
        self.refs.append(weakref.ref(means))
        self.ooms += 1
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB (injected)")
      return orig_r(means, *a)

    monkeypatch.setattr(fb, "fit_combined_b", c)
    monkeypatch.setattr(fb, "finetune_b", f)
    monkeypatch.setattr(fb, "heldout_psnr_b", h)
    monkeypatch.setattr(fb, "rasterize", r)
    orig_load = fb.load_mesh

    def load(hd, fut=None):   # tag the anchors with their mesh (for kill)
      hd = orig_load(hd, fut)
      hd["anchors"]["mesh"] = hd["M"]
      return hd
    monkeypatch.setattr(fb, "load_mesh", load)


def _oom_cfg(h5, out, n_mesh, smooth=0.0, fastpen=False, **kw):
  return _e2e_cfg(h5, out, mesh_indices=list(range(n_mesh)), smooth={"lam": smooth, "ramp": 0.3},
                  batch={"meshes": 4, "finetune": 4, "fast_step": True, "compile": False, "prefetch": False,
                         "fast_penalty": fastpen}, **kw)


def _assert_same_fit(root_a, root_b, meshes, smooth):
  import grid_io
  for M in meshes:
    sa, sb = root_a / "_anchored" / f"mesh{M}", root_b / "_anchored" / f"mesh{M}"
    assert (sa / "DONE").exists() and (sb / "DONE").exists()
    ra, rb = json.load(open(sa / "regression.json")), json.load(open(sb / "regression.json"))
    for k in ("shared", "finetuned"):
      assert sorted(ra[k]) == sorted(rb[k])
      for v in ra[k]:
        assert abs(ra[k][v] - rb[k][v]) < 1e-3, (M, k, v, ra[k][v], rb[k][v])
    assert sorted(json.load(open(sa / "timing.json"))) == sorted(json.load(open(sb / "timing.json")))
    for v in range(4):
      ga = grid_io.read_grid(str(root_a / "grids_sparse" / f"mesh{M}_view{v}.h5"))
      gb = grid_io.read_grid(str(root_b / "grids_sparse" / f"mesh{M}_view{v}.h5"))
      assert np.array_equal(ga.valid, gb.valid)
      for k in ga.rows:
        tol = 5e-2 if (smooth and k == "gaussian_quats") else 2e-4   # (see test_e2e_driver_equals_fit_anchored)
        assert np.allclose(ga.rows[k], gb.rows[k], atol=tol), (M, v, k, np.abs(ga.rows[k] - gb.rows[k]).max())


@pytest.mark.parametrize("smooth,fastpen", [(0.0, False), (0.5, True), (0.5, False)])
def test_oom_retry_splits_to_single_and_equals_a_normal_fit(toy, tmp_path, monkeypatch, caplog, smooth, fastpen):
  """every attempt with more than one mesh / grid OOMs mid-fit: the combined fit goes 4 -> 2+2 -> 1 each, every fine-tune batch
  4 -> 2+2 -> 1 each; the failed attempts' tensors are freed before each retry, every mesh ends DONE, and the grids, scores and
  timing keys are those of the same fit without OOMs."""
  import logging
  import re
  h5 = tmp_path / "render.h5"
  _synthetic_h5(h5, n_mesh=4)
  fb.fit_shard(_oom_cfg(h5, tmp_path / "ref", 4, smooth, fastpen))
  inj = _FakeOOM(monkeypatch, combined_max=1, finetune_max=1)
  with caplog.at_level(logging.INFO, logger="fit_batched"):
    fb.fit_shard(_oom_cfg(h5, tmp_path / "oom", 4, smooth, fastpen))
  msgs = [r.getMessage() for r in caplog.records]
  for m in ("OOM in combined fit of meshes [0, 1, 2, 3]; retrying as [0, 1],[2, 3]",
            "OOM in combined fit of meshes [0, 1]; retrying as [0],[1]",
            "OOM in combined fit of meshes [2, 3]; retrying as [2],[3]"):
    assert any(x.startswith(m) for x in msgs), m
  for M in range(4):
    first = [re.match(rf"OOM in fine-tune of mesh {M} views \[(\d), (\d), (\d), (\d)\]; retrying as \[(\d), (\d)\],\[(\d), (\d)\]",
                      x) for x in msgs]
    first = [m.groups() for m in first if m]
    assert len(first) == 1 and first[0][:4] == first[0][4:] and sorted(first[0][:4]) == list("0123")   # (views by size)
    assert sum(x.startswith(f"OOM in fine-tune of mesh {M} views") for x in msgs) == 3
    assert sum(x.startswith(f"mesh {M} views") and "fine-tuned (B=1" in x for x in msgs) == 4
  comb = [B for s, B in inj.attempts if s == "combined"]
  assert comb == [4, 2, 1, 1, 2, 1, 1]
  assert inj.ooms == 3 + 4 * 3 and len(inj.refs) == inj.ooms
  import gc
  gc.collect()
  assert all(r() is None for r in inj.refs)
  _assert_same_fit(tmp_path / "ref", tmp_path / "oom", range(4), smooth)


def _group_starts(tmp_path, monkeypatch, fastpen, device="cpu"):
  """fit_shard over 8 meshes in 4 groups of 2 (smoothness on); at the start of every group (run_group): the live
  SmoothPenalty / CombinedTables / FinetuneTables instances, the live tensors (count, storage bytes) and CUDA allocated bytes.
  -> (that per group, the mesh heads seen)"""
  import gc
  import weakref
  import smooth_fast
  h5 = tmp_path / "render.h5"
  _synthetic_h5(h5, n_mesh=8)
  refs = []
  for mod, name in ((an, "SmoothPenalty"), (smooth_fast, "CombinedTables"), (smooth_fast, "FinetuneTables")):
    cls = getattr(mod, name)
    init = (lambda c: lambda self, *a, **k: (c.__init__(self, *a, **k), refs.append(weakref.ref(self)))[0])(cls)
    monkeypatch.setattr(mod, name, type(name, (cls,), {"__init__": init}))
  seen, heads, orig = [], [], fb.run_group

  def run_group(hs, *a, **k):
    gc.collect()
    ts = [o for o in gc.get_objects() if torch.is_tensor(o)]
    seen.append({"alive": sum(r() is not None for r in refs), "tensors": len(ts),
                 "bytes": sum(t.untyped_storage().nbytes() for t in ts),
                 "cuda": torch.cuda.memory_allocated() if device == "cuda" else 0})
    del ts
    heads.extend(hs)
    return orig(hs, *a, **k)
  monkeypatch.setattr(fb, "run_group", run_group)
  fb.fit_shard(_e2e_cfg(h5, tmp_path / "fit", mesh_indices="all", device=device, smooth={"lam": 0.5, "ramp": 0.3},
                        batch={"meshes": 2, "finetune": 2, "fast_step": True, "compile": False, "prefetch": False,
                               "fast_penalty": fastpen}))
  assert len(seen) == 4 and len(refs) >= 8
  return seen, heads


@pytest.mark.parametrize("fastpen", [False, True])
def test_no_state_kept_across_groups(toy, tmp_path, monkeypatch, fastpen):
  """a finished group leaves nothing behind (the Dec 27 builder leak: every mesh's SmoothPenalty -- its per-view slot / pair
  tables on the GPU -- stayed referenced from the worker's mesh heads until the shard ended, + the anchors on the host): at the
  start of each group no penalty / fast-penalty table of an earlier group is alive and the heads hold no fit state; the live
  tensors don't grow from group to group. (What is left, ~15 small tensors: the last fine-tune batch's grids waiting in the
  writer -- numpy views of CPU tensors on CPU, host copies on a GPU.) Before the fix: alive 0, 2, 4, 6; tensors 1, 61, 107, 153."""
  seen, heads = _group_starts(tmp_path, monkeypatch, fastpen)
  assert [s["alive"] for s in seen] == [0, 0, 0, 0], seen
  assert all(k not in h for h in heads for k in ("smooth", "ft_pens", "anchors", "params", "cams", "views"))
  assert seen[3]["tensors"] <= seen[1]["tensors"] and seen[3]["bytes"] <= 1.25 * seen[1]["bytes"], seen


@pytest.mark.cuda
@pytest.mark.parametrize("fastpen", [False, True])
def test_no_gpu_memory_growth_across_groups(tmp_path, monkeypatch, fastpen):
  """the same on the GPU with gsplat: CUDA allocated memory at the start of groups 2, 3, 4 is the same (nothing of a finished
  group stays on the device)"""
  if not torch.cuda.is_available():
    pytest.skip("needs CUDA")
  seen, _ = _group_starts(tmp_path, monkeypatch, fastpen, device="cuda")
  assert [s["alive"] for s in seen] == [0, 0, 0, 0], seen
  assert seen[1]["cuda"] == seen[2]["cuda"] == seen[3]["cuda"], seen


def test_oom_single_mesh_still_raises(toy, tmp_path, monkeypatch, caplog):
  """a mesh that OOMs alone is the fatal fit error (as before): it propagates, no mesh of the group gets a combined fit"""
  import logging
  import os
  h5 = tmp_path / "render.h5"
  _synthetic_h5(h5, n_mesh=2)
  _FakeOOM(monkeypatch, combined_max=0)
  with caplog.at_level(logging.INFO, logger="fit_batched"), pytest.raises(torch.OutOfMemoryError):
    fb.fit_shard(_oom_cfg(h5, tmp_path / "fit", 2))
  assert any(r.getMessage().startswith("OOM in combined fit of meshes [0, 1]; retrying as [0],[1]") for r in caplog.records)
  for M in range(2):
    st = tmp_path / "fit" / "_anchored" / f"mesh{M}"
    assert not (st / "DONE").exists() and not (st / "combined.npz").exists()
  assert not os.path.isdir(tmp_path / "fit" / "grids_sparse") or not os.listdir(tmp_path / "fit" / "grids_sparse")


def test_oom_retry_kill_mid_retry_resumes(toy, tmp_path, monkeypatch):
  """killed during the retry (mesh 0's half done, mesh 1's running): the rerun reuses mesh 0's combined.npz, fits only mesh 1's
  combined, and the result equals an undisturbed fit; likewise a kill in a fine-tune retry."""
  import os
  h5 = tmp_path / "render.h5"
  _synthetic_h5(h5, n_mesh=2)
  fb.fit_shard(_oom_cfg(h5, tmp_path / "ref", 2))
  root = tmp_path / "fit"
  with monkeypatch.context() as mp_:
    _FakeOOM(mp_, combined_max=1, kill=lambda s, B, ms: s == "combined" and ms == [1])
    with pytest.raises(RuntimeError, match="killed"):
      fb.fit_shard(_oom_cfg(h5, root, 2))
  st0, st1 = root / "_anchored" / "mesh0", root / "_anchored" / "mesh1"
  assert (st0 / "combined.npz").exists() and (st0 / "combined.done").exists() and not (st1 / "combined.npz").exists()
  t0 = os.path.getmtime(st0 / "combined.npz")
  # rerun: OOM again above 1 grid in the fine-tune, killed in the second half of mesh 0's first fine-tune retry
  n = {"ft": 0}

  def kill_ft(s, B, ms):
    if s == "finetune":
      n["ft"] += 1
    return s == "finetune" and n["ft"] == 4   # mesh 0: 4 views (OOM), 2 (OOM), 1 ok, 1 -> killed
  with monkeypatch.context() as mp_:
    inj = _FakeOOM(mp_, finetune_max=1, kill=kill_ft)
    with pytest.raises(RuntimeError, match="killed"):
      fb.fit_shard(_oom_cfg(h5, root, 2))
  assert [B for s, B in inj.attempts if s == "combined"] == [1]   # only mesh 1's combined fit
  assert os.path.getmtime(st0 / "combined.npz") == t0
  assert not (st0 / "DONE").exists() and len(list((root / "grids_sparse").glob("mesh0_view*.h5"))) == 1
  inj = _FakeOOM(monkeypatch)   # no OOMs: the rerun finishes
  fb.fit_shard(_oom_cfg(h5, root, 2))
  assert [B for s, B in inj.attempts if s == "combined"] == []
  _assert_same_fit(tmp_path / "ref", root, range(2), 0.0)
