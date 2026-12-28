"""diffusion.fill method nearest (gs_fill.nearest_index: jump flooding), diffusion.fill loss hit (the x0 loss over the hit slots,
the filled slots input only) and diffusion.scale_encoding.rot_form bk (gs_rotfix: neighbour-consistent quaternion versions).
  nearest: = brute force (ties: the smallest row-major index) on fixtures, CPU = GPU exactly, freed slots -7, kept slots unchanged,
           the batched device fill = the per-volume loader fill; on a real grid the JFA error rate is measured.
  loss hit: the loss = the hit-masked MSE on the same (filled) input, zero gradient at the no-hit slots, fast = full sums.
  bk: the 8 versions are one covariance, render = A's on a real grid (gsplat), gauge fix CPU = GPU and deterministic, neighbour
      agreement up vs canonical, the push-pull (align False) keeps it, the picks file round trip, the refusals."""
import os
import sys
import types

import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import grid_io
import gs_diffusion as gd
import gs_fill
import gs_rotfix
import train_gs
import eval_diffusion

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden"))
import make_corrector_off_golden as base  # noqa: E402
import make_corrector_split_golden as sg  # noqa: E402
from test_smooth_fill import fixture  # noqa: E402

CUDA = torch.cuda.is_available()
LOCAL = "/mnt/hdd/gsviawt_dataset/shard4/grids.h5"
ENC = dict(scale_order="sorted", scale_floor_px=0.1, scale_floor_mode="max")


def brute_nearest(src):
  """(N, H, W) bool -> (N, H, W) int64: argmin over the sources of (d2, row-major index); -1 without sources."""
  n, h, w = src.shape
  out = torch.full((n, h, w), -1, dtype=torch.long)
  yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
  for i in range(n):
    s = torch.nonzero(src[i].reshape(-1))[:, 0]
    if len(s):
      d2 = (yy.reshape(-1, 1) - s // w) ** 2 + (xx.reshape(-1, 1) - s % w) ** 2
      out[i] = s[(d2 * (1 << 20) + s).argmin(1)].view(h, w)
  return out


@pytest.fixture(autouse=True)
def eager_jfa(monkeypatch):
  """The eager JFA step on the GPU too (the compiled one = eager: test_nearest_compiled_equals_eager; compiling every fixture
  shape would take minutes)."""
  monkeypatch.setenv("GSVIAWT_JFA_COMPILE", "0")


# ---------------------------------------------------------------- nearest: jump flooding = brute force


def test_jfa_steps():
  assert gs_fill.jfa_steps(504, 504) == [1, 256, 128, 64, 32, 16, 8, 4, 2, 1, 2, 1]
  assert gs_fill.jfa_steps(28, 20) == [1, 16, 8, 4, 2, 1, 2, 1]


@pytest.mark.parametrize("seed", range(4))
def test_nearest_index_equals_brute_force(seed):
  rng = np.random.default_rng(seed)
  for trial in range(12):
    h, w = (int(v) for v in rng.integers(5, 70, 2))
    p = float(rng.choice([0.001, 0.01, 0.05, 0.3, 0.9]))
    src = torch.from_numpy(rng.random((3, h, w)) < p)
    src[1] = False                                    # a map without any source: -1
    if trial % 3 == 0:                                # blobs (the real masks' shape)
      yy, xx = np.mgrid[0:h, 0:w]
      src[2] = torch.from_numpy((yy - h / 2) ** 2 + (xx - w / 3) ** 2 < (min(h, w) / 4) ** 2)
    got = gs_fill.nearest_index(src)
    assert torch.equal(got, brute_nearest(src)), (seed, trial)
    assert (got[1] == -1).all()
    if CUDA:
      assert torch.equal(gs_fill.nearest_index(src.cuda()).cpu(), got)


def test_nearest_ties_smallest_index():
  src = torch.zeros(1, 9, 9, dtype=torch.bool)
  src[0, 4, 1] = src[0, 4, 7] = src[0, 1, 4] = src[0, 7, 4] = True   # the centre: 4 sources at distance 3
  got = gs_fill.nearest_index(src)
  assert int(got[0, 4, 4]) == 1 * 9 + 4                               # the smallest row-major index
  assert torch.equal(got, brute_nearest(src))
  if CUDA:
    assert torch.equal(gs_fill.nearest_index(src.cuda()).cpu(), got)


def test_nearest_compiled_equals_eager(monkeypatch):
  if not CUDA:
    pytest.skip("CUDA")
  src = torch.rand(6, 64, 80, generator=torch.Generator().manual_seed(1)) < 0.02
  monkeypatch.setenv("GSVIAWT_JFA_COMPILE", "1")
  comp = gs_fill.nearest_index(src.cuda())
  assert "fn" in gs_fill._JFA_COMPILED and os.environ["GSVIAWT_JFA_COMPILE"] == "1"   # (compiled: no fallback)
  monkeypatch.setenv("GSVIAWT_JFA_COMPILE", "0")
  assert torch.equal(gs_fill.nearest_index(src.cuda()), comp)


# ---------------------------------------------------------------- nearest: the fill


def reference_nearest_fill(x, hit, free):
  """The two passes by brute force: freed <- nearest kept (all channels), opacity -7; no-hit <- nearest hit (freed at -7)."""
  x = torch.from_numpy(x).float().transpose(0, 1).clone()               # (L, C, H, W)
  hit, free = torch.from_numpy(hit), None if free is None else torch.from_numpy(free)
  l, c, h, w = x.shape

  def copy(dst, src):
    s = brute_nearest(src)
    g = x.reshape(l, c, h * w).gather(2, s.clamp_min(0).reshape(l, 1, -1).expand(l, c, -1)).view_as(x)
    g = torch.where((s >= 0)[:, None], g, torch.zeros_like(g))
    return torch.where(dst[:, None], g, x)

  if free is not None:
    x = copy(free, hit & ~free)
    x[:, 0][free] = -7.0
  x = copy(~hit, hit)
  return x.transpose(0, 1).contiguous()


@pytest.mark.parametrize("seed", [0, 1])
def test_nearest_fill_equals_reference(seed):
  x, hit, free = fixture(seed=seed)
  for fr in (None, free):
    got = gs_fill.fill_x0(torch.from_numpy(x), torch.from_numpy(hit), None if fr is None else torch.from_numpy(fr), method="nearest")
    assert torch.equal(got, reference_nearest_fill(x, hit, fr))
    if CUDA:
      gc = gs_fill.fill_x0(torch.from_numpy(x).cuda(), torch.from_numpy(hit), None if fr is None else torch.from_numpy(fr),
                           method="nearest")
      assert torch.equal(gc.cpu(), got)


def test_nearest_fill_freed_off_kept_unchanged_values_copied():
  x, hit, free = fixture(seed=2)
  y = gs_fill.fill_x0(torch.from_numpy(x), torch.from_numpy(hit), torch.from_numpy(free), method="nearest").numpy()
  keep = hit & ~free
  np.testing.assert_array_equal(y[:, keep], x[:, keep].astype(np.float32))         # kept hit slots: bit for bit
  assert (y[0][free] == -7).all()                                                   # freed: off
  assert (y[1:, 4][:, free[4]] == 0).all()                                           # layer 4 all freed: no source, 0
  assert (y[:, 5] == 0).all()                                                       # a layer without hits: 0
  # every filled value is one of the layer's source rows (a copy: the quaternions unit, as stored)
  for l in range(4):
    src_rows = {tuple(v) for v in y[1:, l][:, hit[l]].T.round(6)}
    filled = y[1:, l][:, ~hit[l]].T.round(6)
    assert all(tuple(v) in src_rows for v in filled[:200])
  only = gs_fill.fill_x0(torch.from_numpy(x), torch.from_numpy(hit), torch.from_numpy(free), nohit=False, method="nearest").numpy()
  assert (only[:, ~hit] == 0).all()


def test_fill_batch_nearest_equals_per_volume():
  x, hit, free = fixture(h=28, w=28, seed=4)
  x0h = torch.from_numpy(x.astype(np.float32)).half()
  x2 = torch.stack([x0h, x0h.flip(-1)])
  hit2, free2 = torch.stack([torch.from_numpy(hit), torch.from_numpy(hit).flip(-1)]), torch.stack([torch.from_numpy(free), torch.from_numpy(free).flip(-1)])
  dev = torch.device("cuda" if CUDA else "cpu")
  batch = {"fill_pending": torch.ones(2, dtype=torch.bool), "fill_free": free2, "source": {"hit": hit2}, "x0_raw": x2}
  out = train_gs.fill_batch(batch, dev, True, "nearest")
  for i in range(2):
    want = gs_fill.fill_x0(x2[i].float(), hit2[i], free2[i], method="nearest")
    assert torch.equal(out["x0_raw"][i].cpu(), want)


def test_fill_config_and_tags():
  f = gs_fill.normalize_fill({"mode": "on", "free": "dead", "method": "nearest"})
  assert f["method"] == "nearest" and f["loss"] == "dense"
  assert gs_fill.fill_tag(f) == "fillnohitdead0.01nn"
  assert gs_fill.fill_tag({"mode": "on", "loss": "hit"}) == "fillnohit"                # the loss mask: not the statistics
  assert gs_fill.fill_tag({"mode": "on", "free": "dead"}) == "fillnohitdead0.01"       # pushpull: the old tags
  for bad in ({"method": "jfa"}, {"loss": "all"}):
    with pytest.raises(ValueError):
      gs_fill.normalize_fill({"mode": "on", **bad})
  root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
  conf = OmegaConf.load(os.path.join(root, "conf", "train_gs.yaml"))
  assert train_gs.x0_fill(conf) == gs_fill.normalize_fill(None)                         # the yaml's defaults = the code's
  ds = types.SimpleNamespace(encoding=gd.normalize_encoding({**ENC, "rot_form": "bk"}), fill=f)
  assert gd.stats_tag(ds) == "sort_floor0.1px_rotbk_fillnohitdead0.01nn"


# ---------------------------------------------------------------- loss hit


LOSSHIT = {"mode": "on", "nohit": True, "free": "none", "loss": "hit"}


def _model(kind, **diffusion):
  m, _ = (sg.build_split if kind == "split" else base.build)("empty", **diffusion)
  return m


@pytest.mark.parametrize("kind", ["trunk", "split"])
@pytest.mark.parametrize("fast", [False, True])
def test_loss_hit_is_the_hit_masked_loss(kind, fast):
  feats, hit, x0_raw, _, _ = base.data(b=3)
  seeds = [5, 6, 7]
  out = {}
  for fill in ({**LOSSHIT, "loss": "dense"}, LOSSHIT):
    m = _model(kind, fill=fill)
    m.fast_parts = fast
    assert m.fill_loss_hit == (fill["loss"] == "hit")
    seen = {}
    m.head.register_forward_pre_hook(lambda mod, args, kwargs: seen.update(x=args[1].clone()), with_kwargs=True)
    loss, parts, counts, x0_hat, t = m.training_loss(feats, hit, x0_raw, seeds=seeds, return_pred=True)
    out[fill["loss"]] = (loss, parts, counts, x0_hat, seen["x"], m)
  ld, pd, cd, xd, nd, md = out["dense"]
  lh, ph, ch, xh, nh, mh = out["hit"]
  assert torch.equal(nd, nh)                                                # the same network input (the filled slots kept)
  x0 = mh.normalize(x0_raw)
  ah = hit[:, :, None].to(x0.dtype)
  if kind == "trunk":
    torch.testing.assert_close(lh, ((xh.float() - x0).square() * ah).sum() / (ah.sum() * gd.CHANNELS), rtol=2e-6, atol=0)
  assert float(ch["opacity"]) == float(hit.sum()) < float(cd["opacity"])     # every part over the hit slots
  torch.testing.assert_close(ph["merged" if kind == "split" else "rotation"], ph["merged" if kind == "split" else "rotation"])
  torch.testing.assert_close(ph["x0_hit"], (ph["merged"] if kind == "split" else
                                            sum(ph[f] * (s.stop - s.start) for f, s in gd.X0_SLICES.items()) / gd.CHANNELS),
                             rtol=1e-5, atol=0)
  torch.testing.assert_close(ph["x0_hit"], pd["x0_hit"], rtol=1e-5, atol=0)   # same prediction, same hit-only part


def test_loss_hit_zero_gradient_at_no_hit_slots():
  feats, hit, x0_raw, _, _ = base.data(b=3)
  for fast in (False, True):
    m = _model("trunk", fill=LOSSHIT)
    m.fast_parts = fast
    loss, _, _, x0_hat, _ = m.training_loss(feats, hit, x0_raw, seeds=[1, 2, 3], return_pred=True)
    x0_hat.retain_grad()
    loss.backward()
    g = x0_hat.grad.abs().sum(2)                                            # (B, L, H, W)
    assert (g[~hit] == 0).all() and (g[hit] > 0).all()
    md = _model("trunk", fill={**LOSSHIT, "loss": "dense"})
    md.fast_parts = fast
    ld, _, _, xd, _ = md.training_loss(feats, hit, x0_raw, seeds=[1, 2, 3], return_pred=True)
    xd.retain_grad()
    ld.backward()
    assert (xd.grad.abs().sum(2)[md.input_mask(hit) & ~hit] > 0).any()      # dense: the filled slots do get a gradient


def test_loss_hit_corrector():
  feats, hit, x0_raw, _, _ = base.data(b=3)
  corr = {"enabled": True, "num_blocks": 2, "photom": "both", "residual": False}
  for fast in (False, True):
    m = _model("trunk", fill=LOSSHIT, corrector=corr)
    m.fast_parts = fast
    loss, parts, counts, x0_hat, t, c = m.training_loss(feats, hit, x0_raw, seeds=[1, 2, 3], return_pred=True, corrector=True)
    x0 = m.normalize(x0_raw)
    ah = hit[:, :, None].to(x0.dtype)
    torch.testing.assert_close(c["loss"], ((c["x0_hat"].float() - x0).square() * ah).sum() / (ah.sum() * gd.CHANNELS),
                               rtol=2e-6, atol=0)
    assert float(c["counts"]["opacity"]) == float(hit.sum())


# ---------------------------------------------------------------- bk: encoding, refusals, picks file


def test_bk_refusals_and_tag():
  with pytest.raises(ValueError, match="random"):
    gd.normalize_encoding({"scale_order": "random", "rot_form": "bk"})
  with pytest.raises(ValueError, match="empty_opacity"):
    gd.normalize_encoding({**ENC, "rot_form": "bk", "empty_opacity": 0.01})
  with pytest.raises(ValueError, match="picks"):
    gd.set_rot_form(np.array([[1.0, 0, 0, 0]]), "bk")
  with pytest.raises(NotImplementedError):
    gd.format_projection(torch.zeros(14), torch.ones(14), torch.ones(1, 1, 2, 2, dtype=torch.bool), torch.ones(1, 2, 2), 1.0,
                         rot_form="bk", **ENC)
  assert gd.encoding_tag({**ENC, "rot_form": "bk"}) == "sort_floor0.1px_rotbk"
  assert gs_fill.quat_align({"rot_form": "bk"}) is False and gs_fill.quat_align({"rot_form": "keep"}) is True


def test_versions_are_one_covariance():
  rng = np.random.default_rng(0)
  q = rng.normal(size=(64, 4))
  q /= np.linalg.norm(q, axis=1, keepdims=True)
  s = np.exp(rng.normal(size=(64, 3)))
  R = lambda q: gd.quat_to_matrix(torch.from_numpy(q)).numpy()
  sig = lambda q: np.einsum("nij,nj,nkj->nik", R(q), s * s, R(q))
  for p in range(8):
    np.testing.assert_allclose(sig(gs_rotfix.apply_picks(q, np.full(64, p))), sig(q), rtol=0, atol=1e-10)
  np.testing.assert_array_equal(gs_rotfix.apply_picks(q, np.zeros(64)), q)
  np.testing.assert_array_equal(gs_rotfix.apply_picks(q, np.full(64, 4)), -q)


def test_gauge_fix_synthetic_domains():
  """A smooth field written with random versions: the gauge fix recovers one consistent version per connected piece."""
  rng = np.random.default_rng(1)
  L, H, W = 2, 40, 40
  yy, xx = np.mgrid[0:H, 0:W]
  ang = 0.02 * (yy + xx)
  base_q = np.stack([np.cos(ang), np.sin(ang), 0 * ang, 0 * ang], -1)          # (H, W, 4) a slowly turning rotation
  valid = np.zeros((L, H, W), bool)
  valid[0, 5:35, 5:35] = True
  valid[1, 10:20, 2:38] = True
  li, yi, xi = np.nonzero(valid)
  q = base_q[yi, xi]
  scramble = rng.integers(0, 8, len(q))
  qs = gs_rotfix.apply_picks(q, scramble)
  pick, sweeps = gs_rotfix.gauge_fix(qs, (li, yi, xi), (L, H, W))
  qf = gs_rotfix.apply_picks(qs, pick)
  before, after = gs_rotfix.pair_dot_mean(qs, li, yi, xi, (L, H, W)), gs_rotfix.pair_dot_mean(qf, li, yi, xi, (L, H, W))
  # (a few domain walls survive the blur + ICM -- the algorithm as specified: 0.983 here, 1 would be seam-free)
  assert before < 0.3 and after > 0.97, (before, after)
  assert sweeps <= 10


def test_picks_file_round_trip(tmp_path):
  grids = tmp_path / "grids.h5"
  grids.write_bytes(b"x")
  enc = gd.normalize_encoding({**ENC, "rot_form": "bk"})
  picks = [np.array([0, 3, 7], np.uint8), np.array([], np.uint8), np.array([5] * 10, np.uint8)]
  out = gs_rotfix.picks_path(str(grids))
  assert out == str(tmp_path / "grids.rotbk.h5")
  gs_rotfix.write_picks(out, str(grids), enc, [2, 9, 40], picks, {"icm_sweeps": [1, 0, 2]})
  ref = lambda r: grid_io.GridRef(str(grids), grid_io.group_name(r))
  np.testing.assert_array_equal(gs_rotfix.read_picks(ref(40), enc, 10), picks[2])
  np.testing.assert_array_equal(gs_rotfix.read_picks(ref(2), enc, 3), picks[0])
  with pytest.raises(SystemExit, match="Gaussians"):
    gs_rotfix.read_picks(ref(2), enc, 4)
  with pytest.raises(SystemExit, match="row 5"):
    gs_rotfix.read_picks(ref(5), enc, 3)
  with pytest.raises(SystemExit, match="encoding"):
    gs_rotfix.read_picks(ref(2), {**enc, "scale_floor_px": None}, 3)
  with pytest.raises(SystemExit, match="packed"):
    gs_rotfix.read_picks(str(grids), enc, 3)


def test_bk_fill_averages_as_stored():
  """align False: sources all -q (w < 0) -> the filled slots are -q (align True: the w >= 0 version q)."""
  h = w = 16
  q = np.array([-0.6, 0.48, 0.64, 0.0])
  x = np.zeros((14, 1, h, w))
  hit = np.zeros((1, h, w), bool)
  hit[0, 4:9, 4:9] = True
  x[4:8, 0][:, hit[0]] = q[:, None]
  for align, want in ((True, -q), (False, q)):
    y = gs_fill.fill_x0(torch.from_numpy(x), torch.from_numpy(hit), align=align).numpy()
    np.testing.assert_allclose(y[4:8, 0][:, ~hit[0]], np.repeat(want[:, None], (~hit[0]).sum(), 1), atol=1e-6)
  # a cancelling average: the Markley axis (not 0), unit
  x[4:8, 0, 4:9, 4:6] = -q[:, None, None]
  y = gs_fill.fill_x0(torch.from_numpy(x), torch.from_numpy(hit), align=False).numpy()
  np.testing.assert_allclose(np.linalg.norm(y[4:8, 0], axis=0)[~hit[0]], 1, atol=1e-5)


# ---------------------------------------------------------------- bk on a real grid


def real_grid(row=None):
  if not os.path.exists(LOCAL):
    pytest.skip("no local dataset")
  index, src, _ = grid_io.read_packed_index(LOCAL)
  row = min(index) if row is None else row
  grid = grid_io.read_grid(index[row])
  with h5py.File(src, "r") as f:
    dp, Kd, pose = f["depth_peel"][row].astype(np.float32), f["depth_intrinsics"][row].astype(np.float32), f["camera_pose"][row]
  from cameras import dense_unproject_camera
  xyz, hit = dense_unproject_camera(dp, Kd)
  source = {"xyz_cam": torch.from_numpy(np.ascontiguousarray(xyz.transpose(2, 0, 1, 3))),
            "hit": torch.from_numpy(np.ascontiguousarray(hit.transpose(2, 0, 1))), "K_depth": torch.from_numpy(Kd),
            "pose_gl": torch.from_numpy(pose.astype(np.float32))}
  return grid, source


def test_bk_real_grid_cpu_gpu_deterministic_and_better():
  grid, source = real_grid()
  rows = gd.encode_grid(grid, source, rows=True, rot_form="canonical", **ENC)
  q = rows[:, gd.ROTATION]
  shape = grid.valid.shape
  p_cpu, sweeps = gs_rotfix.gauge_fix(q, grid.idx, shape, "cpu")
  assert np.array_equal(p_cpu, gs_rotfix.gauge_fix(q, grid.idx, shape, "cpu")[0])           # deterministic
  if CUDA:
    assert np.array_equal(p_cpu, gs_rotfix.gauge_fix(q, grid.idx, shape, "cuda")[0])      # CPU = GPU
  assert sweeps <= 10
  qb = gs_rotfix.apply_picks(q, p_cpu)
  dk, db = gs_rotfix.pair_dot_mean(q, *grid.idx, shape), gs_rotfix.pair_dot_mean(qb, *grid.idx, shape)
  assert db > dk + 0.05, (dk, db)
  # encode_grid bk = canonical with the picks; every other channel identical; the sign as picked (some w < 0)
  xb = gd.encode_grid(grid, source, rows=True, rot_form="bk", rot_pick=p_cpu, **ENC)
  np.testing.assert_array_equal(xb[:, gd.ROTATION], qb)
  keep = np.ones(gd.CHANNELS, bool)
  keep[gd.ROTATION] = False
  np.testing.assert_array_equal(xb[:, keep], rows[:, keep])
  assert (qb[:, 0] < 0).any()
  with pytest.raises(ValueError, match="rot_pick"):
    gd.encode_grid(grid, source, rows=True, rot_form="bk", **ENC)
  # the push-pull fill (align False, as the training's for bk) keeps the hit slots and fills consistently
  x0 = gd.encode_grid(grid, source, rot_form="bk", rot_pick=p_cpu, **ENC)
  h = source["hit"].numpy()
  filled = gs_fill.fill_x0(torch.from_numpy(x0), torch.from_numpy(h), align=False).numpy()
  np.testing.assert_array_equal(filled[:, h], x0[:, h])
  L_, H_, W_ = h.shape
  tok = h.reshape(L_, H_ // 14, 14, W_ // 14, 14).any((2, 4))                # the kept tokens (token_drop empty)
  kept = tok.repeat(14, 1).repeat(14, 2)
  li, yi, xi = np.nonzero(kept)
  dot = lambda f: gs_rotfix.pair_dot_mean(np.moveaxis(f[gd.ROTATION][:, li, yi, xi], 0, 1), li, yi, xi, h.shape)
  aligned = gs_fill.fill_x0(torch.from_numpy(x0), torch.from_numpy(h), align=True).numpy()
  assert dot(filled) > dot(aligned)                                       # the old sign handling would undo it at the seams


@pytest.mark.skipif(not CUDA, reason="gsplat needs CUDA")
def test_bk_render_equals_a():
  """gsplat render of the bk-encoded real grid = the render of the current encoding (rot_form keep), to float rounding."""
  grid, source = real_grid()
  q = gd.encode_grid(grid, source, rows=True, rot_form="canonical", **ENC)[:, gd.ROTATION]
  pick, _ = gs_rotfix.gauge_fix(q, grid.idx, grid.valid.shape, "cpu")
  xa = gd.encode_grid(grid, source, rot_form="keep", **ENC)
  xb = gd.encode_grid(grid, source, rot_form="bk", rot_pick=pick, **ENC)
  assert not np.array_equal(xa, xb)
  dev = torch.device("cuda")
  model = types.SimpleNamespace(max_sh_degree=0)
  K = source["K_depth"]
  hw = source["hit"].shape[-2:]
  batch = {"source": {"xyz_cam": torch.nan_to_num(source["xyz_cam"])[None], "hit": source["hit"][None]},
           "views": {"rgb": torch.zeros(1, 1, 3, *hw), "viewmat": torch.eye(4)[None, None], "K_image": K[None, None]}}
  dec = lambda x: gd.decode_x0(torch.from_numpy(x).permute(1, 0, 2, 3)[None].to(dev), torch.zeros(14, device=dev),
                               torch.ones(14, device=dev))
  a = eval_diffusion.render(model, batch, dec(xa), [0], dev)
  b = eval_diffusion.render(model, batch, dec(xb), [0], dev)
  assert b[1].sum() > 100
  d = (a[0] - b[0]).abs()
  psnr = -10 * torch.log10(d.square().mean().clamp_min(1e-20))
  assert psnr > 100 and float((d > 1e-4).float().mean()) < 1e-4, (float(psnr), float(d.max()))
  torch.testing.assert_close(a[1], b[1], rtol=0, atol=2e-3)


def test_nearest_real_grid_vs_brute_force():
  """The JFA on a real grid's masks: the chosen source's distance = the brute-force minimum on (almost) every hole."""
  grid, source = real_grid()
  hit = source["hit"]
  got = gs_fill.nearest_index(hit)
  rng = np.random.default_rng(0)
  bad = tot = 0
  w = hit.shape[-1]
  for l in range(hit.shape[0]):
    if not hit[l].any():
      continue
    holes = torch.nonzero(~hit[l])
    holes = holes[torch.from_numpy(rng.choice(len(holes), min(3000, len(holes)), replace=False))]
    s = torch.nonzero(hit[l].reshape(-1))[:, 0]
    d2 = (holes[:, :1] - s // w) ** 2 + (holes[:, 1:] - s % w) ** 2
    want = s[(d2 * (1 << 20) + s).argmin(1)]
    g = got[l, holes[:, 0], holes[:, 1]]
    bad += int((g != want).sum())
    tot += len(holes)
  assert bad / tot < 1e-3, (bad, tot)


# ---------------------------------------------------------------- method const


CONST = {"mode": "on", "nohit": True, "free": "none", "method": "const"}


def test_const_config_and_data_noop():
  assert gs_fill.fill_tag(CONST) == "fillnohit"                                       # the hit-only statistics: shared cache
  for bad in ({"free": "dead"}, {"nohit": False, "free": "dead"}):
    with pytest.raises(ValueError, match="const"):
      gs_fill.normalize_fill({**CONST, **bad})
  x, hit, _ = fixture(seed=0)
  y = gs_fill.fill_x0(torch.from_numpy(x), torch.from_numpy(hit), method="const")
  assert torch.equal(y, torch.from_numpy(x).float())                                  # no fill in the data path


@pytest.mark.parametrize("fast", [False, True])
def test_const_targets_zero_normalized_and_in_the_loss(fast):
  feats, hit, x0_raw, _, _ = base.data(b=3)
  m, _ = base.build("empty", fill=CONST)
  m.x0_mean = torch.linspace(-1, 1, gd.CHANNELS)
  m.x0_std = torch.linspace(0.5, 2, gd.CHANNELS)
  m.fast_parts = fast
  assert m.fill_const and m.fill_nohit and not m.fill_loss_hit
  seen = {}
  m.head.register_forward_pre_hook(lambda mod, args, kwargs: seen.update(x=args[1].clone()), with_kwargs=True)
  seeds = [5, 6, 7]
  loss, parts, counts, x0_hat, t = m.training_loss(feats, hit, x0_raw, seeds=seeds, return_pred=True)
  x0 = m.targets(x0_raw, hit)
  assert (x0.permute(0, 1, 3, 4, 2)[~hit] == 0).all()
  torch.testing.assert_close(x0.permute(0, 1, 3, 4, 2)[hit], m.normalize(x0_raw).permute(0, 1, 3, 4, 2)[hit])
  a = m.input_mask(hit)[:, :, None].to(x0.dtype)
  te, eps = m.eval_noise(seeds, x0.shape, x0.device)
  t5 = te[:, :, None, None, None]
  torch.testing.assert_close(seen["x"], a * ((1 - t5) * x0 + t5 * eps) + (1 - a) * eps)   # no-hit kept slots: t eps (x0 = 0)
  torch.testing.assert_close(loss, ((x0_hat.float() - x0).square() * a).sum() / (a.sum() * gd.CHANNELS), rtol=2e-6, atol=0)
  assert float(counts["opacity"]) == float(a.sum()) > float(hit.sum())


# ---------------------------------------------------------------- nearest on the GPU outside training (moments, evals)


def test_fill_device(monkeypatch):
  assert gs_fill.fill_device("pushpull").type == "cpu"
  assert gs_fill.fill_device("nearest").type == ("cuda" if CUDA else "cpu")
  monkeypatch.setenv("GSVIAWT_FILL_CPU", "1")
  assert gs_fill.fill_device("nearest").type == "cpu"


def test_deferred_moments_equal_cpu_moments(monkeypatch):
  """compute_stats' deferred path (rows from the worker, the free pass filled here: finish_moments) = _grid_moments' own (CPU)."""
  from test_scale_encoding import synthetic
  dense, source, _, hit = synthetic(28, 28, seed=4)
  grid = grid_io.Grid.from_dense(dense)
  grid.rows["gaussian_opacities"][::3] = 0.005
  fill = gs_fill.normalize_fill({"mode": "on", "free": "dead", "method": "nearest"})
  enc = gd.normalize_encoding(ENC)
  monkeypatch.setenv("GSVIAWT_FILL_CPU", "1")
  x0 = gd.encode_grid(grid, source, **enc)
  want = gd._moments_of(torch.from_numpy(gs_fill.apply_fill(x0, grid, hit, {**fill, "nohit": False})), torch.from_numpy(hit))
  p = {"rows": gd.encode_grid(grid, source, rows=True, **enc), "idx": grid.idx, "shape": grid.valid.shape,
       "free_rows": gs_fill.free_rows(grid, fill), "method": "nearest", "align": True, "cache": None, "stamp": None}
  for dev in ["cpu"] + (["cuda"] if CUDA else []):
    got = gd.finish_moments(p, torch.device(dev))
    for a, b in zip(got, want):
      np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
  monkeypatch.delenv("GSVIAWT_FILL_CPU")
  if CUDA:   # apply_fill in a main process with CUDA: on the GPU, the same values
    np.testing.assert_array_equal(gs_fill.apply_fill(x0, grid, hit, fill),
                                  gs_fill.fill_x0(torch.from_numpy(x0), torch.from_numpy(hit),
                                                  torch.from_numpy(gs_fill.free_dense(grid, fill)), method="nearest").numpy())


# ---------------------------------------------------------------- method mix: alpha NN + (1 - alpha) push-pull


def _mix(x, hit, free, alpha, align=True, nohit=True, dev="cpu"):
  return gs_fill.fill_x0(torch.from_numpy(x).to(dev), torch.from_numpy(hit), None if free is None else torch.from_numpy(free),
                         nohit, method="mix", mix_alpha=alpha, align=align).cpu()


def _bk_fixture(seed):
  """fixture() with the quaternions' signs random (as bk stores them: some w < 0)."""
  x, hit, free = fixture(seed=seed)
  sign = np.where(np.random.default_rng(seed + 10).random(hit.shape) < 0.5, -1.0, 1.0)
  x[4:8] *= sign
  return x, hit, free


def _unit_axis_sign(q):
  return np.where(q[:1] < 0, -q, q)


@pytest.mark.parametrize("align", [True, False])
def test_mix_alpha0_is_pushpull_alpha1_is_nearest(align):
  x, hit, free = (fixture if align else _bk_fixture)(seed=0)
  keep = np.ones(14, bool)
  keep[4:8] = False
  for fr in (None, free):
    pp = gs_fill.fill_x0(torch.from_numpy(x), torch.from_numpy(hit), None if fr is None else torch.from_numpy(fr), align=align)
    nn = gs_fill.fill_x0(torch.from_numpy(x), torch.from_numpy(hit), None if fr is None else torch.from_numpy(fr), method="nearest")
    m0, m1 = _mix(x, hit, fr, 0.0, align), _mix(x, hit, fr, 1.0, align)
    assert torch.equal(m0[keep], pp[keep]) and torch.equal(m1[keep], nn[keep])          # non-quaternion channels: bit for bit
    torch.testing.assert_close(m0[4:8], pp[4:8], rtol=0, atol=1e-6)                       # quaternions: a unit one renormalized
    # quaternions of alpha 1: nearest's (layers 0-3; layer 4 with free: every hit freed, pass 1 leaves 0 quaternions there, pass 2's
    # mix of zeros falls back to the layer axis as the push-pull does, nearest copies the zeros)
    q1, qn = m1[4:8, :4].numpy(), nn[4:8, :4].numpy()
    if align:   # (align: the NN copy of the sign-aligned values, then w >= 0 -- nearest copies as stored: equal up to the sign)
      q1, qn = _unit_axis_sign(q1), _unit_axis_sign(qn)
    np.testing.assert_allclose(q1, qn, rtol=0, atol=1e-6)
    if fr is not None:
      np.testing.assert_allclose(m1[4:8, 4].norm(dim=0)[torch.from_numpy(~hit[4])].numpy(), 1, atol=1e-6)


@pytest.mark.parametrize("align", [True, False])
def test_mix_half_is_the_average_per_pass(align):
  """One pass at a time (pass 2 of the two-pass mix reads the freed slots' MIXED values, so the whole chain is not the average of
  the two chains): non-quaternion channels = (NN + PP) / 2 exactly, quaternions = the renormalized average (bk: as stored)."""
  x, hit, free = (fixture if align else _bk_fixture)(seed=1)
  keep = np.ones(14, bool)
  keep[4:8] = False
  for fr, nohit in ((None, True), (free, False)):
    kw = dict(nohit=nohit)
    t = lambda m: None if m is None else torch.from_numpy(m)
    pp = gs_fill.fill_x0(torch.from_numpy(x), torch.from_numpy(hit), t(fr), align=align, **kw)
    nn = gs_fill.fill_x0(torch.from_numpy(x), torch.from_numpy(hit), t(fr), method="nearest", **kw)
    got = _mix(x, hit, fr, 0.5, align, nohit)
    want = 0.5 * nn + 0.5 * pp
    filled = torch.from_numpy(~hit if fr is None else fr)
    if fr is not None:
      want[0][filled] = -7.0
    assert torch.equal(got[keep], torch.where(filled, want, torch.from_numpy(x).float())[keep])
    if not align:   # bk: the stored quaternions averaged, renormalized
      q, g = want[4:8, :4], got[4:8, :4]   # (layers 0-3: sources in both passes)
      torch.testing.assert_close(g, torch.where(filled[:4], q / q.norm(dim=0, keepdim=True), g), rtol=0, atol=1e-6)
    assert torch.allclose(got[4:8, :4].norm(dim=0)[filled[:4]], torch.tensor(1.0), atol=1e-5)   # (layers 0-3: sources in both passes)


def test_mix_bk_stored_signs_and_cancelling_axis():
  """bk (align False): sources all -q -> filled -q (no w >= 0); align True: q. NN and push-pull of opposite signs cancel: the axis."""
  h = w = 16
  q = np.array([-0.6, 0.48, 0.64, 0.0])
  x = np.zeros((14, 1, h, w))
  hit = np.zeros((1, h, w), bool)
  hit[0, 4:9, 4:9] = True
  x[4:8, 0][:, hit[0]] = q[:, None]
  for align, want in ((True, -q), (False, q)):
    y = _mix(x, hit, None, 0.5, align).numpy()
    np.testing.assert_allclose(y[4:8, 0][:, ~hit[0]], np.repeat(want[:, None], (~hit[0]).sum(), 1), atol=1e-6)
  x[4:8, 0, 4:9, 4:6] = -q[:, None, None]
  y = _mix(x, hit, None, 0.5, False).numpy()
  np.testing.assert_allclose(np.linalg.norm(y[4:8, 0], axis=0)[~hit[0]], 1, atol=1e-5)


@pytest.mark.parametrize("align", [True, False])
def test_mix_hit_untouched_freed_off_empty_zero(align):
  x, hit, free = (fixture if align else _bk_fixture)(seed=2)
  y = _mix(x, hit, free, 0.5, align).numpy()
  keep = hit & ~free
  np.testing.assert_array_equal(y[:, keep], x[:, keep].astype(np.float32))         # kept hit slots: bit for bit
  assert (y[0][free] == -7).all()                                                   # freed: off
  assert (y[1:, 4][:, free[4]] == 0).all()                                           # layer 4 all freed: no source, 0
  assert (y[:, 5] == 0).all()                                                       # a layer without hits: 0
  only = _mix(x, hit, free, 0.5, align, nohit=False).numpy()
  assert (only[:, ~hit] == 0).all()


@pytest.mark.skipif(not CUDA, reason="CUDA")
@pytest.mark.parametrize("align", [True, False])
def test_mix_cpu_equals_gpu(align, monkeypatch):
  """The GPU fill (training, moments, evals) = the CPU's: the NN part exactly (integer JFA), the push-pull to float32 rounding
  (as test_smooth_fill's push-pull CPU / GPU tolerance); the compiled JFA too."""
  x, hit, free = (fixture if align else _bk_fixture)(seed=3)
  for fr in (None, free):
    cpu = _mix(x, hit, fr, 0.5, align)
    torch.testing.assert_close(_mix(x, hit, fr, 0.5, align, dev="cuda"), cpu, rtol=0, atol=1e-5)
  monkeypatch.setenv("GSVIAWT_JFA_COMPILE", "1")
  torch.testing.assert_close(_mix(x, hit, free, 0.5, align, dev="cuda"), cpu, rtol=0, atol=1e-5)


def test_fill_batch_mix_equals_per_volume():
  x, hit, free = _bk_fixture(seed=4)
  x0h = torch.from_numpy(x.astype(np.float32)).half()
  x2 = torch.stack([x0h, x0h.flip(-1)])
  hit2, free2 = torch.stack([torch.from_numpy(hit), torch.from_numpy(hit).flip(-1)]), torch.stack([torch.from_numpy(free), torch.from_numpy(free).flip(-1)])
  dev = torch.device("cuda" if CUDA else "cpu")
  for align in (True, False):
    batch = {"fill_pending": torch.ones(2, dtype=torch.bool), "fill_free": free2, "source": {"hit": hit2}, "x0_raw": x2}
    out = train_gs.fill_batch(batch, dev, True, "mix", align, 0.5)
    for i in range(2):
      want = gs_fill.fill_x0(x2[i].float().to(dev), hit2[i], free2[i], method="mix", align=align, mix_alpha=0.5)
      torch.testing.assert_close(out["x0_raw"][i], want, rtol=0, atol=1e-5)


def test_mix_config_tags_and_args():
  f = gs_fill.normalize_fill({"mode": "on", "free": "dead", "method": "mix", "mix_alpha": 0.5})
  assert gs_fill.fill_tag(f) == "fillnohitdead0.01mix0.5"
  assert gs_fill.fill_tag({**f, "mix_alpha": 0.25}) == "fillnohitdead0.01mix0.25"
  assert gs_fill.fill_tag({"mode": "on", "free": "dead", "mix_alpha": 0.25}) == "fillnohitdead0.01"   # pushpull: no alpha tag
  for bad in (-0.1, 1.5):
    with pytest.raises(ValueError, match="mix_alpha"):
      gs_fill.normalize_fill({"mode": "on", "method": "mix", "mix_alpha": bad})
  ds = types.SimpleNamespace(encoding=gd.normalize_encoding({**ENC, "rot_form": "bk"}), fill=f)
  assert gd.stats_tag(ds) == "sort_floor0.1px_rotbk_fillnohitdead0.01mix0.5"
  cfg = OmegaConf.create({"diffusion": {"fill": f, "scale_encoding": {**ENC, "rot_form": "bk"}}})
  assert train_gs.fill_args(cfg) == (True, "mix", False, 0.5)
  assert gs_fill.fill_device("mix").type == ("cuda" if CUDA else "cpu")


def test_deferred_moments_mix_equal_cpu_moments(monkeypatch):
  from test_scale_encoding import synthetic
  dense, source, _, hit = synthetic(28, 28, seed=4)
  grid = grid_io.Grid.from_dense(dense)
  grid.rows["gaussian_opacities"][::3] = 0.005
  fill = gs_fill.normalize_fill({"mode": "on", "free": "dead", "method": "mix", "mix_alpha": 0.5})
  enc = gd.normalize_encoding(ENC)
  monkeypatch.setenv("GSVIAWT_FILL_CPU", "1")
  x0 = gd.encode_grid(grid, source, **enc)
  want = gd._moments_of(torch.from_numpy(gs_fill.apply_fill(x0, grid, hit, {**fill, "nohit": False})), torch.from_numpy(hit))
  p = {"rows": gd.encode_grid(grid, source, rows=True, **enc), "idx": grid.idx, "shape": grid.valid.shape,
       "free_rows": gs_fill.free_rows(grid, fill), "method": "mix", "mix_alpha": 0.5, "align": True, "cache": None, "stamp": None}
  got = gd.finish_moments(p, torch.device("cpu"))
  for a, b in zip(got, want):
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
  if CUDA:
    got = gd.finish_moments(p, torch.device("cuda"))
    for a, b in zip(got, want):
      np.testing.assert_allclose(np.asarray(a, np.float64), np.asarray(b, np.float64), rtol=1e-5, atol=1e-4)


@pytest.mark.skipif(not CUDA, reason="CUDA")
@pytest.mark.parametrize("method", ["pushpull", "nearest", "mix"])
def test_fill_under_bf16_autocast(method):
  """eval_diffusion reads its volumes (apply_fill on CUDA for nearest / mix) under bf16 autocast: the fill runs in float32 anyway
  (the mix's / push-pull's eigh has no bf16 CUDA kernel) and gives the same values."""
  x, hit, free = _bk_fixture(seed=5)
  run = lambda: gs_fill.fill_x0(torch.from_numpy(x).cuda(), torch.from_numpy(hit), torch.from_numpy(free), method=method, align=False)
  want = run()
  with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    got = run()
  assert got.dtype == torch.float32 and torch.equal(got, want)
