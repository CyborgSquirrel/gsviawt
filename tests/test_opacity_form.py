"""diffusion.scale_encoding.opacity_form: the x0 opacity channel as logit (the default, bit for bit as before) | sqrt (sqrt(a)) |
softlogit (logit(eps + (1 - 2 eps) a)) -- encode_grid, decode_x0 (and its clamp), the moments cache tag, the fills' "off" value
(freed_opacity off / keep), the training's device fill, the rendering loss's gradient, CPU = GPU."""

import os
import sys
import types

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gaussians  # noqa: E402
import grid_io  # noqa: E402
import gs_diffusion as gd  # noqa: E402
import gs_fill  # noqa: E402
import train_gs  # noqa: E402
from test_keepop_fill import _fixture  # noqa: E402
from test_scale_encoding import synthetic  # noqa: E402

CUDA = torch.cuda.is_available()
ENC = dict(scale_order="sorted", scale_floor_px=0.1, scale_floor_mode="max")
FORMS = [("sqrt", 0.02), ("softlogit", 0.02), ("softlogit", 0.05)]
OFF_A = 1.0 / (1.0 + np.exp(7.0))   # sigmoid(-7): "off"
DEVICES = ["cpu"] + (["cuda"] if CUDA else [])


@pytest.fixture(autouse=True)
def eager_jfa(monkeypatch):
  monkeypatch.setenv("GSVIAWT_JFA_COMPILE", "0")


def _grid(seed=4, h=28, w=28):
  dense, source, _, hit = synthetic(h, w, seed=seed)
  grid = grid_io.Grid.from_dense(dense)
  ops = grid.rows["gaussian_opacities"]
  ops[::3] = 0.0039          # dead (< 0.01), ~ the fitter's frozen logit -5.54
  ops[1::7] = 1e-7           # below the logit clamp (-7)
  ops[2::11] = 1 - 1e-7      # above it (+7)
  return grid, source, hit


def _alpha_of_grid(grid):
  """The opacities every form stores: sigmoid of encode_grid's clamped logit (float64)."""
  a = np.clip(np.asarray(grid.rows["gaussian_opacities"], np.float64).reshape(-1), 1e-6, 1 - 1e-6)
  lg = np.clip(np.log(a / (1 - a)), -7, 7)
  return 1 / (1 + np.exp(-lg))


# ------------------------------------------------------------------------------------------------------------------ the forms
@pytest.mark.parametrize("form,eps", FORMS)
@pytest.mark.parametrize("dev", DEVICES)
def test_round_trip(form, eps, dev):
  lg = np.linspace(-7, 7, 20001).astype(np.float32)
  a = 1 / (1 + np.exp(-lg.astype(np.float64)))
  x = gaussians.opacity_from_logit(lg, form, eps)
  assert x.dtype == np.float32 and np.isfinite(x).all()
  assert (np.diff(x) > 0).all()                                                    # monotone: the order of opacities kept
  back = gaussians.opacity_decode(torch.from_numpy(x).to(dev), form, eps).double().cpu().numpy()
  np.testing.assert_allclose(back, a, rtol=2e-6, atol=2e-7)                        # float32 round trip
  back64 = gaussians.opacity_decode(torch.from_numpy(gaussians.opacity_from_logit(lg.astype(np.float64), form, eps)), form, eps)
  np.testing.assert_allclose(back64.numpy(), a, rtol=1e-12, atol=1e-14)            # exact up to float64
  off = gaussians.opacity_off_value(form, eps)
  assert abs(float(gaussians.opacity_decode(torch.tensor(off, dtype=torch.float64), form, eps)) - OFF_A) < 1e-12
  if form == "sqrt":
    np.testing.assert_allclose(x, np.sqrt(a), rtol=1e-6)
  else:
    np.testing.assert_allclose(x, np.log((eps + (1 - 2 * eps) * a) / (1 - eps - (1 - 2 * eps) * a)), rtol=1e-5, atol=1e-6)


def test_logit_form_is_the_identity_and_off_is_minus_7():
  lg = np.linspace(-7, 7, 11).astype(np.float32)
  assert gaussians.opacity_from_logit(lg, "logit", 0.02) is lg
  assert gaussians.opacity_off_value("logit", 0.02) == gs_fill.OFF_LOGIT == -7.0
  x = torch.randn(1000) * 5
  assert torch.equal(gaussians.opacity_decode(x, "logit", 0.02), torch.sigmoid(x))
  # the offline numbers (bla/opacity_clipfill/README.md enc_): sqrt(off) ~ 0.030, softlogit(0.02) off ~ -3.85
  assert abs(gaussians.opacity_off_value("sqrt", 0.02) - np.sqrt(OFF_A)) < 1e-12
  assert abs(gaussians.opacity_off_value("softlogit", 0.02) - (-3.8486)) < 1e-3


# ------------------------------------------------------------------------------------------------------- encode_grid / config
def test_default_encoding_bit_identical():
  grid, source, hit = _grid()
  enc = gd.normalize_encoding(ENC)
  assert enc["opacity_form"] == "logit" and enc["opacity_eps"] == 0.02
  a = gd.encode_grid(grid, source, **enc)
  b = gd.encode_grid(grid, source, **{k: v for k, v in enc.items() if k not in ("opacity_form", "opacity_eps")})
  assert np.array_equal(a, b)
  # the opacity channel: the old formula, bit for bit
  op = np.clip(grid.rows["gaussian_opacities"], 1e-6, 1 - 1e-6)
  old = np.clip(np.log(op / (1 - op)), -gd.OPACITY_LOGIT_CLAMP, gd.OPACITY_LOGIT_CLAMP)
  li, yi, xi = grid.idx
  assert np.array_equal(a[0, li, yi, xi], old.reshape(-1).astype(np.float32))
  # decode: sigmoid, bit for bit
  x = torch.randn(1, 2, gd.CHANNELS, 3, 4)
  m, s = torch.zeros(gd.CHANNELS), torch.ones(gd.CHANNELS)
  assert torch.equal(gd.decode_x0(x, m, s)["opacity"], torch.sigmoid(x[:, :, :1]))
  assert torch.equal(gd.decode_x0(x, m, s)["opacity"], gd.decode_x0(x, m, s, opacity_form="logit", opacity_eps=0.3)["opacity"])


@pytest.mark.parametrize("form,eps", FORMS)
def test_encode_grid_forms(form, eps):
  """Only the opacity channel changes; it decodes to the logit form's (clamped) opacities; rows = the dense values."""
  grid, source, hit = _grid()
  enc = gd.normalize_encoding({**ENC, "rot_form": "keep"})
  base = gd.encode_grid(grid, source, **enc)
  x = gd.encode_grid(grid, source, **{**enc, "opacity_form": form, "opacity_eps": eps})
  np.testing.assert_array_equal(x[1:], base[1:])
  assert (x[:, ~hit] == 0).all()
  li, yi, xi = grid.idx
  got = gaussians.opacity_decode(torch.from_numpy(x[0, li, yi, xi]).double(), form, eps).numpy()
  np.testing.assert_allclose(got, _alpha_of_grid(grid), rtol=2e-6, atol=2e-7)
  rows = gd.encode_grid(grid, source, rows=True, **{**enc, "opacity_form": form, "opacity_eps": eps})
  np.testing.assert_array_equal(rows, x[:, li, yi, xi].T)
  # the clamp: below -7 / above +7 stored as -7 / +7's opacity (as the logit form)
  lo = np.asarray(grid.rows["gaussian_opacities"]).reshape(-1) < 1e-6
  assert lo.any() and np.allclose(x[0, li[lo], yi[lo], xi[lo]], gaussians.opacity_off_value(form, eps), atol=1e-6)


def test_config_tags_and_refusals():
  assert gd.encoding_tag({}) == "" and gd.encoding_tag({"opacity_form": "logit", "opacity_eps": 0.1}) == ""   # the old caches
  assert gd.encoding_tag({"opacity_form": "sqrt"}) == "opsqrt"
  assert gd.encoding_tag({"opacity_form": "softlogit"}) == "opsoft0.02"
  assert gd.encoding_tag({"opacity_form": "softlogit", "opacity_eps": 0.05}) == "opsoft0.05"
  enc = gd.normalize_encoding({**ENC, "rot_form": "bk", "opacity_form": "softlogit"})
  fill = gs_fill.normalize_fill({"mode": "on", "free": "dead", "freed_opacity": "keep"})
  assert gd.stats_tag(types.SimpleNamespace(encoding=enc, fill=fill)) == "sort_floor0.1px_rotbk_opsoft0.02_fillnohitdead0.01keepop"
  assert gd.stats_tag(types.SimpleNamespace(encoding=gd.normalize_encoding({**ENC, "rot_form": "bk"}), fill=fill)) == \
    "sort_floor0.1px_rotbk_fillnohitdead0.01keepop"   # (the keep-opacity run's: unchanged)
  for bad, match in (({"opacity_form": "exp"}, "opacity_form"), ({"opacity_form": "softlogit", "opacity_eps": 0.5}, "opacity_eps"),
                     ({"opacity_eps": 0.0}, "opacity_eps"), ({"opacity_form": "sqrt", "empty_opacity": 0.01}, "empty_opacity")):
    with pytest.raises(ValueError, match=match):
      gd.normalize_encoding(bad)
  grid, source, _ = _grid()
  with pytest.raises(ValueError, match="empty_opacity"):
    gd.encode_grid(grid, source, opacity_form="sqrt", empty_opacity=0.01)
  # the rot_bk picks do not depend on it (existing picks files stay valid)
  import gs_rotfix
  assert gs_rotfix.enc_attrs(enc) == gs_rotfix.enc_attrs(gd.normalize_encoding({**ENC, "rot_form": "bk"}))
  # conf/train_gs.yaml: logit by default; checkpoints before the key: logit; another form refused on resume
  cfg = OmegaConf.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "conf", "train_gs.yaml"))
  assert train_gs.x0_encoding(cfg)["opacity_form"] == "logit"

  def module(e):
    return types.SimpleNamespace(cfg=OmegaConf.create({"diffusion": {"enabled": True, "scale_encoding": e}}), views_seen=0,
                                 pixels_seen=0, ema=None, spike_skip=None)
  old = {"scale_sort": True, "scale_floor_px": 0.1}
  train_gs.GSLightningModule.on_load_checkpoint(module({**old, "opacity_form": "logit"}), {"x0_encoding": dict(old)})
  with pytest.raises(SystemExit, match="opacity_form=logit"):
    train_gs.GSLightningModule.on_load_checkpoint(module({**old, "opacity_form": "sqrt"}), {"x0_encoding": dict(old)})


def test_moments_cache_dir_is_tagged(tmp_path, monkeypatch):
  grid = tmp_path / "mesh0_view3.h5"
  grid.write_bytes(b"grid")
  hit = torch.zeros(6, 4, 4, dtype=torch.bool)
  hit[0, :2] = True
  seen = []

  def encode(g, source, rng=None, **kw):
    seen.append(kw["opacity_form"])
    x = np.zeros((gd.CHANNELS, 6, 4, 4), np.float32)
    x[:, 0, :2] = 1.0
    return x
  monkeypatch.setattr(gd, "read_grid", lambda path: None)
  monkeypatch.setattr(gd, "encode_grid", encode)
  for form in ("logit", "sqrt", "softlogit"):
    ds = types.SimpleNamespace(encoding=gd.normalize_encoding({"opacity_form": form}), inner=[{"source": {"hit": hit}, "source_view": 3}])
    gd._grid_moments(ds, 0, str(grid), str(tmp_path / ".x0_moments"))
  assert seen == ["logit", "sqrt", "softlogit"]   # each computed: no form reads another's cache
  assert sorted(os.listdir(tmp_path / ".x0_moments")) == ["mesh0_view3.h5.npz", "opsoft0.02", "opsqrt"]


# ---------------------------------------------------------------------------------------------------------------- decode_x0
@pytest.mark.parametrize("form,eps", FORMS)
def test_decode_clamp(form, eps):
  """channel: the opacity clamped into its training range IN THE ENCODED SPACE, then decoded (so into the training opacities'
  range); scale (opacity unclamped): still an opacity in [0, 1]; a wild value is no NaN."""
  lg = np.array([-7.0, -5.5, 0.0, 3.0, 7.0])
  enc = gaussians.opacity_from_logit(lg, form, eps)
  lo, hi = torch.full((gd.CHANNELS,), -10.0), torch.full((gd.CHANNELS,), 10.0)
  lo[0], hi[0] = float(enc.min()), float(enc.max())
  x = torch.zeros(1, 1, gd.CHANNELS, 1, 5)
  x[0, 0, 0, 0] = torch.tensor([-100.0, -1.0, 0.1, 1.0, 100.0])
  m, s = torch.zeros(gd.CHANNELS), torch.ones(gd.CHANNELS)
  a = gd.decode_x0(x, m, s, lo, hi, opacity_form=form, opacity_eps=eps)["opacity"][0, 0, 0, 0]
  amin, amax = 1 / (1 + np.exp(7.0)), 1 / (1 + np.exp(-7.0))
  assert float(a.min()) >= amin - 1e-6 and float(a.max()) <= amax + 1e-6
  assert abs(float(a[0]) - amin) < 1e-6 and abs(float(a[-1]) - amax) < 1e-6        # the extremes land on the range's ends
  b = gd.decode_x0(x, m, s, lo, hi, clamp="scale", opacity_form=form, opacity_eps=eps)["opacity"][0, 0, 0, 0]
  assert torch.isfinite(b).all() and float(b.min()) == 0.0 and float(b.max()) == 1.0
  # inside the range: the encoded value's own opacity, with a gradient
  xi = torch.from_numpy(enc).float()[None, None, None, None].expand(1, 1, 1, 1, 5).clone()
  xg = torch.zeros(1, 1, gd.CHANNELS, 1, 5)
  xg[:, :, :1] = xi
  xg = xg.requires_grad_(True)
  out = gd.decode_x0(xg, m, s, lo, hi, opacity_form=form, opacity_eps=eps)["opacity"]
  np.testing.assert_allclose(out[0, 0, 0, 0].detach().double().numpy(), 1 / (1 + np.exp(-lg)), rtol=1e-5, atol=1e-7)
  out.sum().backward()
  assert (xg.grad[0, 0, 0, 0, 1:4] > 0).all()   # the interior points (the ends sit on the clamp: no gradient, as any channel)


@pytest.mark.parametrize("form,eps", [("logit", 0.02)] + FORMS)
def test_model_decode_uses_the_encoding(form, eps):
  m = object.__new__(gd.GSDiffusionModel)
  torch.nn.Module.__init__(m)
  for n, v in (("x0_mean", 0.0), ("x0_std", 1.0), ("x0_lo", -10.0), ("x0_hi", 10.0)):
    m.register_buffer(n, torch.full((gd.CHANNELS,), v))
  assert m.opacity_form == "logit"   # the class default (models built before the key)
  m.opacity_form, m.opacity_eps = form, eps
  x = torch.rand(1, 2, gd.CHANNELS, 3, 3) * 0.9 + 0.05
  want = gaussians.opacity_decode(x[:, :, :1], form, eps)
  torch.testing.assert_close(m.decode(x)["opacity"], want, rtol=0, atol=0)


# ------------------------------------------------------------------------------------------------------------------------ fills
@pytest.mark.parametrize("form,eps", FORMS)
@pytest.mark.parametrize("method", ["pushpull", "nearest", "mix"])
def test_fill_off_and_keep(form, eps, method):
  """off: the freed slots' opacity = the form's value of sigmoid(-7) (it decodes to "off"); keep: their own encoded value; the
  13 other channels as the logit form's fill; the push-pull fills the encoded channel (the no-hit opacity in the form's units)."""
  x, hit, free = _fixture(seed=1, bk=False)
  xf = x.copy()
  xf[0] = np.where(hit, gaussians.opacity_from_logit(np.clip(x[0], -7, 7), form, eps), 0.0)
  off = gaussians.opacity_off_value(form, eps)
  fx = lambda x, keep, o: gs_fill.fill_x0(torch.from_numpy(x), torch.from_numpy(hit), torch.from_numpy(free), method=method,
                                          freed_opacity="keep" if keep else "off", off=o).numpy()
  y_off, y_keep, y_logit = fx(xf, False, off), fx(xf, True, off), fx(x, False, gs_fill.OFF_LOGIT)
  assert np.allclose(y_off[0][free], off, rtol=0, atol=0) and (y_off[0][free] == np.float32(off)).all()
  a = gaussians.opacity_decode(torch.from_numpy(y_off[0][free]).double(), form, eps).numpy()
  np.testing.assert_allclose(a, OFF_A, rtol=1e-5)   # (the float32 off value)
  np.testing.assert_array_equal(y_keep[0][free], xf[0][free].astype(np.float32))
  np.testing.assert_array_equal(y_off[1:], y_logit[1:])
  np.testing.assert_array_equal(y_keep[1:], y_logit[1:])
  np.testing.assert_array_equal(y_off[0][hit & ~free], xf[0][hit & ~free].astype(np.float32))
  # the no-hit opacity is the fill of the encoded channel: inside the encoded values' range
  src = y_off[0][hit]
  holes = ~hit & hit.any(axis=(1, 2))[:, None, None]   # (a layer without any hit: its holes 0, gs_fill.fill_layers)
  assert y_off[0][holes].min() >= src.min() - 1e-5 and y_off[0][holes].max() <= src.max() + 1e-5
  if CUDA:   # GPU = CPU
    g = gs_fill.fill_x0(torch.from_numpy(xf).cuda(), torch.from_numpy(hit), torch.from_numpy(free), method=method, off=off).cpu()
    torch.testing.assert_close(g, torch.from_numpy(y_off), rtol=0, atol=1e-5)
    assert torch.equal(g[0][torch.from_numpy(free)], torch.from_numpy(y_off[0][free]))


@pytest.mark.parametrize("form,eps", FORMS)
@pytest.mark.parametrize("keep", [False, True])
def test_dataset_fill_moments_and_device_fill(form, eps, keep, monkeypatch):
  """apply_fill (the loader / evals' fit rows), the deferred moments (finish_moments, its payload's "off") and the training's
  device fill (fill_batch with gs_fill.off_value) agree; off = the form's off value."""
  monkeypatch.setenv("GSVIAWT_FILL_CPU", "1")
  grid, source, hit = _grid()
  enc = gd.normalize_encoding({**ENC, "opacity_form": form, "opacity_eps": eps})
  o = gs_fill.off_value(enc)
  assert o == gaussians.opacity_off_value(form, eps) and gs_fill.off_value(None) == gs_fill.OFF_LOGIT
  x0 = gd.encode_grid(grid, source, **enc)
  fill = gs_fill.normalize_fill({"mode": "on", "free": "dead", "method": "pushpull", "freed_opacity": "keep" if keep else "off"})
  free = gs_fill.free_dense(grid, fill)
  y = gs_fill.apply_fill(x0, grid, hit, fill, off=o)
  np.testing.assert_array_equal(y[0][free], x0[0][free] if keep else np.float32(o))
  # GridTargetDataset's loader fill passes the encoding's off value
  ds = types.SimpleNamespace(encoding=enc, fill=fill, dead_opacity=None,
                             inner=[{"source": source, "source_view": 3}])
  monkeypatch.setattr(gd, "read_grid", lambda path: grid)
  monkeypatch.setattr(gd, "_moments_entry", lambda path, cache_dir: (None, None))
  p = gd._grid_moments(ds, 0, "x.h5", None, defer=True)
  assert p["off"] == o
  want = gd._moments_of(torch.from_numpy(gs_fill.apply_fill(x0, grid, hit, {**fill, "nohit": False}, off=o)), torch.from_numpy(hit))
  direct = gd._grid_moments(ds, 0, "x.h5", None)
  for dev in DEVICES:
    got = gd.finish_moments(p, torch.device(dev))
    for a, b, c in zip(got, want, direct):
      np.testing.assert_allclose(np.asarray(a, np.float64), np.asarray(b, np.float64), rtol=1e-5, atol=1e-4)
      np.testing.assert_allclose(np.asarray(c, np.float64), np.asarray(b, np.float64), rtol=1e-6, atol=1e-6)
  # the training's device fill
  x0h = torch.from_numpy(x0).half()
  batch = {"fill_pending": True, "fill_free": torch.from_numpy(free)[None], "source": {"hit": torch.from_numpy(hit)[None]},
           "x0_raw": x0h[None]}
  dev = torch.device("cuda" if CUDA else "cpu")
  out = train_gs.fill_batch(batch, dev, True, "pushpull", True, 0.5, freed_opacity=fill["freed_opacity"], off=o)["x0_raw"][0]
  ref = gs_fill.fill_x0(x0h.float().to(dev), torch.from_numpy(hit).to(dev), torch.from_numpy(free).to(dev),
                        freed_opacity=fill["freed_opacity"], off=o)
  torch.testing.assert_close(out, ref, rtol=0, atol=0)
  if not keep:
    assert (out[0][torch.from_numpy(free).to(dev)] == np.float32(o)).all()


def test_on_after_batch_transfer_passes_the_off_value(monkeypatch):
  seen = {}
  monkeypatch.setattr(train_gs, "fill_batch", lambda batch, device, *a, **kw: seen.update(kw) or batch)
  cfg = OmegaConf.create({"diffusion": {"enabled": True, "scale_encoding": {"opacity_form": "sqrt"},
                                        "fill": {"mode": "on", "free": "dead"}}})
  fake = types.SimpleNamespace(cfg=cfg, device=torch.device("cpu"))
  train_gs.GSLightningModule.on_after_batch_transfer(fake, {"fill_pending": True}, 0)
  assert seen["off"] == gaussians.opacity_off_value("sqrt", 0.02)


# --------------------------------------------------------------------------------------------- the rendering loss (real grids)
@pytest.mark.cuda
@pytest.mark.data
@pytest.mark.parametrize("form,eps", FORMS)
def test_photom_gradient_and_same_gaussians(data_dir, form, eps):
  """The rendering loss of the fitted x0 is the logit form's (the same Gaussians: the same images) on both photom paths, and its
  gradient reaches the opacity channel (batched render = per-item render)."""
  from test_speedups import _photom_fake
  t = None
  res = {}
  for name, enc, batched in (("logit", None, False), ("form", {"opacity_form": form, "opacity_eps": eps}, False),
                             ("form_batched", {"opacity_form": form, "opacity_eps": eps}, True)):
    fake, batch, x0, logged = _photom_fake(data_dir, batched, enc=enc)
    if t is None:
      t = torch.full((x0.shape[0], 6), 0.1, device="cuda")
    x0 = x0.clone().requires_grad_(True)
    loss = train_gs.GSLightningModule._diffusion_photom(fake, "train", batch, x0, t)
    loss.backward()
    res[name] = (float(loss), x0.grad, batch["source"]["hit"])
  la, lb, lc = res["logit"][0], res["form"][0], res["form_batched"][0]
  assert la > 0 and abs(lb - la) <= 1e-4 * la and abs(lc - lb) <= 1e-4 * lb
  for name in ("form", "form_batched"):
    g, hit = res[name][1], res[name][2]
    go = g[:, :, 0][hit]
    assert torch.isfinite(g).all() and float(go.abs().max()) > 0 and float((go != 0).float().mean()) > 0.2
    assert float((g.abs().sum(2) * ~hit).max()) == 0
