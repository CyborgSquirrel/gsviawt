"""diffusion.fill (gs_fill): the x0 maps push-pull filled as bla/fill_split_spectra/fs_compute.py's T1 + whole-layer passes (its own
functions, run here, are the reference); filled free slots off (-7), kept hit slots unchanged; the loss mask / network input at the
no-hit slots of kept tokens (training and sampling); the render of a filled grid = the render without the freed Gaussians; the
importance = the brute-force blending weight; off = the golden outputs bit for bit."""
import ast
import math
import os
import sys
import types

import h5py
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

import grid_io
import gs_diffusion as gd
import gs_fill
import train_gs
import eval_diffusion

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden"))
import make_corrector_off_golden as golden  # noqa: E402
from test_corrector import assert_same, no_tf32  # noqa: E402,F401
from test_scale_encoding import synthetic  # noqa: E402

GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden")
FS = "/app/bla/fill_split_spectra/fs_compute.py"
CUDA = torch.cuda.is_available()


def fs_functions():
  """fs_compute.py's push_pull / fill_layer / fill (only those defs, exec'd: importing the script would put another checkout on
  sys.path)."""
  if not os.path.exists(FS):
    pytest.skip(f"{FS} not here")
  tree = ast.parse(open(FS).read())
  defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("push_pull", "fill_layer", "fill")]
  ns = {"np": np, "torch": torch, "F": F, "math": math, "QUAT": slice(4, 8), "L": 6}
  exec(compile(ast.Module(defs, []), FS, "exec"), ns)
  return ns


def fixture(h=56, w=56, seed=0):
  """A raw x0 (14, 6, h, w) float64 with blob-shaped hit masks (layer l: fewer hits, layer 5 empty), unit quaternions w >= 0,
  zero where no hit (as encode_grid), a free mask inside the hits."""
  rng = np.random.default_rng(seed)
  yy, xx = np.mgrid[0:h, 0:w]
  hit = np.zeros((6, h, w), bool)
  for l in range(5):
    cy, cx, r = rng.uniform(0.3, 0.7) * h, rng.uniform(0.3, 0.7) * w, (0.4 - 0.06 * l) * h
    hit[l] = ((yy - cy) ** 2 + (xx - cx) ** 2 < r * r) & (rng.random((h, w)) < 0.9)
  x = rng.normal(size=(14, 6, h, w))
  q = rng.normal(size=(4, 6, h, w))
  q /= np.linalg.norm(q, axis=0, keepdims=True)
  x[4:8] = np.where(q[:1] < 0, -q, q)
  x[:, ~hit] = 0
  free = hit & (rng.random(hit.shape) < 0.4)
  free[4] = hit[4]                        # a layer with every hit freed: no source for its T1 pass
  return x, hit, free


def fs_reference(ns, x, hit, free):
  """fs_compute.run_one: x1 = fill(keep -> free), opacity -7 at free; then fill(hit -> no hit) (free None: the second only)."""
  x = x.copy()
  if free is not None:
    ns["fill"](x, hit & ~free, free)
    x[0][free] = -7.0
  ns["fill"](x, hit, ~hit)
  return x


# ---------------------------------------------------------------- config


def test_normalize_fill_and_tag():
  assert gs_fill.normalize_fill(None)["mode"] == "off" and gs_fill.normalize_fill({"mode": False})["mode"] == "off"
  assert gs_fill.fill_tag(None) == "" and gs_fill.fill_tag({"mode": "off", "free": "dead"}) == ""
  assert gs_fill.fill_tag({"mode": "on"}) == "fillnohit"
  assert gs_fill.fill_tag({"mode": "on", "free": "dead"}) == "fillnohitdead0.01"
  assert gs_fill.fill_tag({"mode": "on", "free": "importance", "masks": "/x"}) == "fillnohitimp0.5dead0.01"
  for bad in ({"mode": "yes"}, {"free": "all"}, {"prune_frac": 1.0}, {"opacity_threshold": 0}, {"x": 1},
              {"mode": "on", "nohit": False}, {"mode": "on", "free": "importance"}):
    with pytest.raises(ValueError):
      gs_fill.normalize_fill(bad)
  root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
  conf = OmegaConf.load(os.path.join(root, "conf", "train_gs.yaml"))
  assert train_gs.x0_fill(conf)["mode"] == "off"
  assert train_gs.x0_fill(OmegaConf.create({"diffusion": {}}))["mode"] == "off"
  ds = types.SimpleNamespace(encoding=gd.normalize_encoding({"scale_order": "sorted"}), fill={"mode": "on", "free": "dead"})
  assert gd.stats_tag(ds) == "sort_fillnohitdead0.01"
  assert gd.stats_tag(types.SimpleNamespace(encoding=ds.encoding, fill=gs_fill.normalize_fill(None))) == "sort"


# ---------------------------------------------------------------- the fill = fs_compute's


@pytest.mark.parametrize("seed", [0, 1])
def test_fill_equals_fs_compute(seed):
  ns = fs_functions()
  x, hit, free = fixture(seed=seed)
  for fr in (None, free):
    ref = fs_reference(ns, x, hit, fr)
    got = gs_fill.fill_x0(torch.from_numpy(x), torch.from_numpy(hit), None if fr is None else torch.from_numpy(fr))
    assert got.dtype == torch.float32
    np.testing.assert_allclose(got.numpy(), ref.astype(np.float32), rtol=0, atol=1e-5)          # float32 (the default)
    exact = gs_fill.fill_x0(torch.from_numpy(x), torch.from_numpy(hit), None if fr is None else torch.from_numpy(fr),
                            dtype=torch.float64)
    np.testing.assert_allclose(exact.numpy(), ref.astype(np.float32), rtol=0, atol=1e-6)        # float64: fs_compute's arithmetic
    if CUDA:
      gc = gs_fill.fill_x0(torch.from_numpy(x).cuda(), torch.from_numpy(hit), None if fr is None else torch.from_numpy(fr))
      np.testing.assert_allclose(gc.cpu().numpy(), ref.astype(np.float32), rtol=0, atol=1e-5)


def test_push_pull_equals_fs_compute_non_square():
  ns = fs_functions()
  rng = np.random.default_rng(3)
  v, w = rng.normal(size=(3, 37, 50)), rng.random((37, 50)) < 0.2
  np.testing.assert_array_equal(gs_fill.push_pull(torch.from_numpy(v)[None], torch.from_numpy(w)[None])[0].numpy(),
                                ns["push_pull"](v, w))


def test_filled_slots_off_kept_unchanged():
  x, hit, free = fixture(seed=2)
  y = gs_fill.fill_x0(torch.from_numpy(x), torch.from_numpy(hit), torch.from_numpy(free)).numpy()
  keep = hit & ~free
  np.testing.assert_array_equal(y[:, keep], x[:, keep].astype(np.float32))         # kept hit slots: as encoded
  assert (y[0][free] == -7).all()                                                   # freed: off
  nh = ~hit & hit.reshape(6, -1).any(1)[:, None, None]
  assert not (y[0][nh] == -7).all() and np.isfinite(y).all()                         # no-hit: the filled opacity (fs_compute)
  assert (y[1:, 4][:, free[4]] == 0).all()                                           # all hits of layer 4 freed: no source, 0
  part = (free | nh).copy()
  part[4] = False
  q = y[4:8][:, part]
  np.testing.assert_allclose(np.linalg.norm(q, axis=0), 1, atol=1e-5)
  assert (q[0] >= 0).all()
  assert (y[:, 5] == 0).all()                                                       # a layer without hits: 0
  only = gs_fill.fill_x0(torch.from_numpy(x), torch.from_numpy(hit), torch.from_numpy(free), nohit=False).numpy()
  assert (only[:, ~hit] == 0).all()


def test_real_grid_equals_fs_compute():
  """A real grid (local dataset; skipped elsewhere): apply_fill on encode_grid's x0 = fs_compute's passes, both variants."""
  ns = fs_functions()
  path = "/mnt/hdd/gsviawt_dataset/shard4/grids.h5"
  if not os.path.exists(path):
    pytest.skip("no local dataset")
  index, src, _ = grid_io.read_packed_index(path)
  row = min(index)
  grid = grid_io.read_grid(index[row])
  with h5py.File(src, "r") as f:
    dp, Kd, pose = f["depth_peel"][row].astype(np.float32), f["depth_intrinsics"][row].astype(np.float32), f["camera_pose"][row]
  from cameras import dense_unproject_camera
  xyz, hit = dense_unproject_camera(dp, Kd)
  source = {"xyz_cam": torch.from_numpy(np.ascontiguousarray(xyz.transpose(2, 0, 1, 3))),
            "hit": torch.from_numpy(np.ascontiguousarray(hit.transpose(2, 0, 1))), "K_depth": torch.from_numpy(Kd),
            "pose_gl": torch.from_numpy(pose.astype(np.float32))}
  enc = dict(scale_order="sorted", scale_floor_px=0.1, scale_floor_mode="max", rot_form="keep")
  x0 = gd.encode_grid(grid, source, **enc)
  h = source["hit"].numpy()
  fill = {"mode": "on", "free": "dead"}
  free = gs_fill.free_dense(grid, fill)
  got = gs_fill.apply_fill(x0, grid, h, fill)
  np.testing.assert_allclose(got, fs_reference(ns, x0.astype(np.float64), h, free).astype(np.float32), rtol=0, atol=1e-5)


# ---------------------------------------------------------------- dataset: free masks, the importance file


def test_free_rows_dead_and_importance(tmp_path):
  grid = grid_io.Grid.from_dense(synthetic(8, 8)[0])
  n = len(grid.idx[0])
  grid.rows["gaussian_opacities"][:5] = 0.001
  dead = gs_fill.free_rows(grid, {"mode": "on", "free": "dead"})
  assert dead.sum() == 5 and dead[:5].all()
  imp = np.random.default_rng(0).random(n)
  imp[7] = imp[8]                                                                 # a tie: by row
  low = gs_fill.low_importance(imp, 0.5)
  order = np.lexsort((np.arange(n), imp))
  assert low.sum() == int(round(n * 0.5)) and low[order[:low.sum()]].all() and not low[order[low.sum():]].any()
  # an importance file (compute_importance.py's layout) for a fake packed grids file
  grids = tmp_path / "grids.h5"
  grids.write_bytes(b"x")
  bits = np.packbits(low)
  (tmp_path / "masks").mkdir()
  with h5py.File(tmp_path / "masks" / "imp.h5", "w") as f:
    f["rows"] = np.array([3, 17], np.int64)
    f["count"] = np.array([10, n], np.int64)
    f["offsets"] = np.array([0, 2, 2 + len(bits)], np.int64)
    f["low_bits"] = np.concatenate([np.packbits(np.zeros(10, bool)), bits])
    f.attrs.update({"layout": gs_fill.IMPORTANCE_LAYOUT, "grids_path": str(grids), "prune_frac": 0.5})
  ref = grid_io.GridRef(str(grids), grid_io.group_name(17))
  fill = {"mode": "on", "free": "importance", "masks": str(tmp_path / "masks")}
  np.testing.assert_array_equal(gs_fill.free_rows(grid, fill, ref), dead | low)
  with pytest.raises(SystemExit):
    gs_fill.free_rows(grid, {**fill, "prune_frac": 0.25}, ref)
  with pytest.raises(SystemExit):
    gs_fill.free_rows(grid, fill, grid_io.GridRef(str(grids), grid_io.group_name(4)))


# ---------------------------------------------------------------- model: the loss mask, the network input, the sampler


def nohit_model():
  m, _ = golden.build("empty", fill={"mode": "on", "nohit": True, "free": "none"})
  return m


def test_input_mask_is_hit_plus_kept_tokens():
  m = nohit_model()
  _, hit, _, _, _ = golden.data()
  mask = m.input_mask(hit)
  b, l, h, w = hit.shape
  p = golden.PS
  tok = hit.reshape(b, l, h // p, p, w // p, p).any(5).any(3)
  want = tok[:, :, :, None, :, None].expand(b, l, h // p, p, w // p, p).reshape(b, l, h, w)
  assert torch.equal(mask, want) and (mask | ~hit).all() and (mask & ~hit).any()
  off, _ = golden.build("empty")
  assert off.input_mask(hit) is hit


def test_training_loss_mask_and_input():
  m = nohit_model()
  feats, hit, x0_raw, _, _ = golden.data()
  seen = {}
  head = m._head
  m._head = lambda f, x_net, *a, **k: seen.setdefault("x", x_net.clone()) is not None and head(f, x_net, *a, **k)
  seeds = [5, 6, 7]
  loss, parts, counts, x0_hat, t = m.training_loss(feats, hit, x0_raw, seeds=seeds, return_pred=True)
  x0 = m.normalize(x0_raw)
  te, eps = m.eval_noise(seeds, x0.shape, x0.device)
  a = m.input_mask(hit)[:, :, None].to(x0.dtype)
  t5 = te[:, :, None, None, None]
  torch.testing.assert_close(seen["x"], a * ((1 - t5) * x0 + t5 * eps) + (1 - a) * eps)
  torch.testing.assert_close(loss, ((x0_hat.float() - x0).square() * a).sum() / (a.sum() * gd.CHANNELS))
  ah = hit[:, :, None].to(x0.dtype)
  torch.testing.assert_close(parts["x0_hit"], ((x0_hat.float() - x0).square() * ah).sum() / (ah.sum() * gd.CHANNELS))


def test_sampler_feeds_back_kept_no_hit_slots():
  m = nohit_model()
  feats, hit, _, _, _ = golden.data()
  xs, nets = [], []
  head = m._head
  m._head = lambda f, x_net, *a, **k: nets.append(x_net.clone()) or head(f, x_net, *a, **k)
  m.sample(feats, hit, seeds=[1, 2, 3], steps=3, trajectory=lambda step, t, x, x0_hat: xs.append(x.clone()))
  _, eps = m.eval_noise([1, 2, 3], xs[0].shape, xs[0].device)
  a = m.input_mask(hit)[:, :, None]
  for k in range(3):
    torch.testing.assert_close(nets[k], torch.where(a, xs[k], eps))
  assert not torch.equal(nets[2][a.expand_as(nets[2]) & ~hit[:, :, None].expand_as(nets[2])],
                         eps[a.expand_as(eps) & ~hit[:, :, None].expand_as(eps)])


def test_off_is_golden_bit_for_bit():
  ref = torch.load(os.path.join(GOLDEN, "corrector_off_28dd842.pt"), weights_only=False)["empty"]
  m, _ = golden.build("empty", fill={"mode": "off", "free": "dead"})
  feats, hit, x0_raw, _, _ = golden.data()
  torch.manual_seed(7)
  loss, parts, counts, x0_hat, tt = m.training_loss(feats, hit, x0_raw, return_pred=True)
  loss.backward()
  assert_same({"loss": loss.detach(), "parts": parts, "x0_hat": x0_hat.detach(), "t": tt, "rng": torch.get_rng_state()},
              {k: ref[k] for k in ("loss", "parts", "x0_hat", "t", "rng")})


def test_fill_batch_on_device_equals_loader_fill():
  x, hit, free = fixture(h=28, w=28, seed=4)
  x0h = torch.from_numpy(x.astype(np.float32)).half()
  batch = {"fill_pending": torch.ones(2, dtype=torch.bool), "fill_free": torch.from_numpy(free)[None].repeat(2, 1, 1, 1),
           "source": {"hit": torch.from_numpy(hit)[None].repeat(2, 1, 1, 1)}, "x0_raw": x0h[None].repeat(2, 1, 1, 1, 1)}
  dev = torch.device("cuda" if CUDA else "cpu")
  out = train_gs.fill_batch(batch, dev, True)
  assert "fill_pending" not in out and "fill_free" not in out
  want = gs_fill.fill_x0(x0h.float(), torch.from_numpy(hit), torch.from_numpy(free))
  torch.testing.assert_close(out["x0_raw"][1].cpu(), want, rtol=0, atol=1e-5)
  plain = {"x0_raw": x0h[None]}
  assert train_gs.fill_batch(plain, dev, True) is plain


# ---------------------------------------------------------------- render: filled = without the freed Gaussians


@pytest.mark.skipif(not CUDA, reason="gsplat needs CUDA")
def test_render_of_filled_grid_equals_render_without_freed():
  h = w = 24
  dense, source, xyz, hit = synthetic(h, w, seed=3)
  rng = np.random.default_rng(5)
  dense["gaussian_scales"] = np.full_like(dense["gaussian_scales"], 0.02)
  dense["gaussian_opacities"] = rng.uniform(0.2, 0.9, dense["gaussian_opacities"].shape).astype(np.float32)
  grid = grid_io.Grid.from_dense(dense)
  grid.rows["gaussian_opacities"][::4] = 0.005                                    # dead
  fill = {"mode": "on", "free": "dead"}
  x0 = gd.encode_grid(grid, source)
  filled = gs_fill.apply_fill(x0, grid, hit, fill)
  free = gs_fill.free_dense(grid, fill)
  dev = torch.device("cuda")
  model = types.SimpleNamespace(max_sh_degree=0)
  K = torch.tensor([[40.0, 0, 32], [0, 40.0, 32], [0, 0, 1]])
  vm = torch.eye(4)
  batch = {"source": {"xyz_cam": source["xyz_cam"][None], "hit": source["hit"][None]},
           "views": {"rgb": torch.zeros(1, 1, 3, 64, 64), "viewmat": vm[None, None], "K_image": K[None, None]}}
  dec = lambda x: gd.decode_x0(torch.from_numpy(x).permute(1, 0, 2, 3)[None].to(dev), torch.zeros(14, device=dev),
                               torch.ones(14, device=dev))
  g_fill = dec(filled)
  g_pruned = dec(x0)
  g_pruned["opacity"] = g_pruned["opacity"] * torch.from_numpy(~free)[None, :, None].to(dev)
  a = eval_diffusion.render(model, batch, g_fill, [0], dev)
  b = eval_diffusion.render(model, batch, g_pruned, [0], dev)
  assert b[1].sum() > 1                                                           # something is rendered
  torch.testing.assert_close(a[0], b[0], rtol=0, atol=1e-6)
  torch.testing.assert_close(a[1], b[1], rtol=0, atol=1e-6)


# ---------------------------------------------------------------- importance = brute force


@pytest.mark.skipif(not CUDA, reason="gsplat needs CUDA")
def test_blend_weight_equals_brute_force():
  """gi_compute.toy(): one-hot colours over n channels make channel i of the render w_ip per pixel."""
  import gsplat
  dev = torch.device("cuda")
  torch.manual_seed(0)
  n, W, H = 16, 64, 48
  g = {"means": torch.randn(n, 3, device=dev) * 0.3 + torch.tensor([0, 0, 3.0], device=dev),
       "quats": F.normalize(torch.randn(n, 4, device=dev), dim=-1),
       "scales": torch.rand(n, 3, device=dev) * 0.3 + 0.05, "opac": torch.rand(n, device=dev) * 0.9 + 0.05}
  vm = torch.eye(4, device=dev)
  K = torch.tensor([[60.0, 0, 32], [0, 60.0, 24], [0, 0, 1]], device=dev)
  I, asum = gs_fill.blend_weight(g, vm, K, W, H)
  rgb, _, _ = gsplat.rasterization(means=g["means"], quats=g["quats"], scales=g["scales"], opacities=g["opac"],
                                   colors=torch.eye(n, device=dev), viewmats=vm[None], Ks=K[None], width=W, height=H,
                                   sh_degree=None, packed=True, render_mode="RGB")
  torch.testing.assert_close(I, rgb[0].double().sum((0, 1)), rtol=1e-5, atol=1e-4)
  assert abs(float(I.sum()) - asum) / asum < 1e-5 and I.max() > 1


# ---------------------------------------------------------------- checkpoint


def test_checkpoint_fill_check():
  cfg = OmegaConf.create({"diffusion": {"enabled": True, "fill": {"mode": "on", "free": "dead"}}})
  saved = {"x0_fill": gs_fill.normalize_fill({"mode": "on", "free": "dead"})}
  assert gs_fill.normalize_fill(saved["x0_fill"]) == train_gs.x0_fill(cfg)
  assert gs_fill.normalize_fill(None) != train_gs.x0_fill(cfg)                  # an old (fill-less) checkpoint: refused with fill on
