"""diffusion.geo_desc: a hand-made per-token GEOMETRY DESCRIPTOR of each token's (one depth layer's 14 x 14 patch's) depth-peel hit
points, fed into the attention's q / k (gs_diffusion.DiTBlock / SplitBlock), so attention can route by point-cloud SHAPE similarity
(e.g. a hidden roof patch to visible roof-like patches) rather than by position.

The points are the source view's camera-space depth-peel hits (the dataset item's source.xyz_cam, NaN where there is no hit): clean
input at every t, in training and in sampling alike. Per token, from its patch's points (camera space, OpenCV axes):
    linearity    (l1 - l2) / l1      l1 >= l2 >= l3 the eigenvalues of the points' covariance
    planarity    (l2 - l3) / l1
    scattering   l3 / l1
    curvature    l3 / (l1 + l2 + l3)
    tilt_up      |n . up|            n = the smallest eigenvector (the normal), sign-disambiguated toward the camera; up = the
                                     camera's up (-y in OpenCV axes)
    tilt_view    |n . r|             r = the unit ray to the points' centroid
    extent       sqrt(l1) / footprint   footprint = the patch's width at the centroid's depth, patch_size * z / fx (scale-normalized:
                                     a fully hit fronto-parallel patch has 1 / sqrt(12) ~ 0.29)
    hit_frac     real hits / patch_size^2
    fill_frac    forward-filled points / patch_size^2 (source ffill; 0 with hits)
    valid        1 when the token has >= max(3, min_hits) points, else 0 -- then the seven shape features (the first seven) are 0
                 after the normalization (the dataset mean), only hit_frac / fill_frac / valid speak
The shape features are pose / position invariant except the two tilts. Every feature but `valid` is z-scored with fixed dataset
statistics (GEO_STATS, from the data check bla/geo_desc/: 300 training volumes of the 4-shard full-fit-smoothed data), so they
are O(1).

kind pointnet (instead of the 10 numbers): a LEARNED descriptor -- the token's points canonicalized (canonical_points: centred,
in footprints, in their covariance eigenframe; translation / scale / rotation invariant) -> PointNetDesc (a shared per-point MLP
4 -> 64 -> 128, masked max-pool, LayerNorm) ++ 5 explicit extras (tilt_up, tilt_view, hit_frac, fill_frac, too_few) = 133 numbers;
the PointNet lives in the head (head.geo_net), runs on the kept tokens once per forward (head_features), and the sampler embeds
once per sample and reuses it at every step.

source (which points): hits = the token's real hits only | ffill = World Tracing's forward-fill rule (wt_infer_layers
dedupe_forward_fill undoes it): a pixel without a hit at layer l takes its layer l - 1 point (recursively: the pixel's deepest hit
at or above l); a pixel without a layer-0 hit stays empty. Layer 0 is the same either way. (Literally the code keeps a real hit
at l even without one above it; depth peels are nested -- 0 violations in the 300 data-check volumes -- so that never occurs.)

The ungated PointNet variant (min_hits null / 0, point_valid_input false, too_few false; defaults = the above): every kept token
(>= 1 real hit, so >= 1 point) is canonicalized (_robust_frame: a deterministic frame for 1-2 point / collinear sets) and pooled by
the PointNet on its canonical xyz only (3 -> 64 -> 128, LayerNorm), ++ tilt_up, tilt_view, hit_frac, fill_frac (132 numbers). A
pixel with no point (no hit at that layer or above it, source ffill; no hit there, source hits) is not a point: it never enters
the per-point MLP or the max-pool -- the only use of the validity bits."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

GEO_FEATURES = ("linearity", "planarity", "scattering", "curvature", "tilt_up", "tilt_view", "extent", "hit_frac", "fill_frac",
                "valid")
GEO_DIM = len(GEO_FEATURES)
N_SHAPE = 7          # the first seven: zeroed (after the normalization) on a degenerate token
GEO_SOURCES = ("hits", "ffill")
GEO_DESC_DEFAULTS = dict(enabled=False, kind="hand", source="hits", min_hits=8, dim=8, heads="all", mode="concat",
                         blocks="all", inject="qk", point_valid_input=True, too_few=True)   # diffusion.geo_desc without the key: off
# kind pointnet only (bla/geo_desc ffill variant; the defaults = the PointNet as before): min_hits null / 0 = NO gating (every kept
# token -- every token with >= 1 point -- is canonicalized and pooled, however few points it has; degenerate point sets get the
# deterministic fallback frame of _robust_frame); point_valid_input false = the per-point MLP reads only the canonical xyz
# (3 -> 64 -> 128, no validity channel; the points that do not exist are still left out of the max-pool); too_few false = the
# too_few extra dropped (4 extras: tilt_up, tilt_view, hit_frac, fill_frac -> 132 numbers).
# mode: concat = the channels appended to q / k (head dim 64 + dim: the flash kernel's 96 bucket) | add = added into the last `dim`
# channels of q / k (head dim stays 64; both maps zero-initialized). blocks: which blocks get them (geo_block_mask).
GEO_MODES = ("concat", "add", "reserve")
# mode reserve (split heads only; dim 8, heads all): head dim stays 64 and 8 of each head's 64 q / k channels are RESERVED for the
# descriptor -- the content q / k live on the other 56 (the QK-norm over those 56, RoPE on the full layout), the reserved channels
# carry q = W_q g + b_q, k = W_k g (replaced, not added; not rotated, not normalized; init as concat's: W_q, b_q zero, W_k default),
# softmax scale 1 / 8: logit = content(56) . / 8 + q_g . k_g / 8. The reserved channels (gs_diffusion.GEO_RESERVE_CHANNELS) are the
# two lowest-frequency RoPE pairs of each 32-wide half (row i = 14, 15 and column i = 14, 15: channels 14, 30 | 15, 31 | 46, 62 |
# 47, 63, so every pair is closed under RoPE); those 4 RoPE pairs are given up, the content keeps pairs i = 0..13 per half.
# inject: where the descriptor goes -- qk (the q / k channels above) | residual (x <- x + W_g g before each block's norm, a
# zero-initialized per-block (per-branch) Linear(G, width) with bias: feeds q, k, v and the MLP; no q / k channels) | both
GEO_INJECTS = ("qk", "residual", "both")
GEO_BLOCKS = ("all", "mid", "branch")
CAMERA_UP = (0.0, -1.0, 0.0)   # OpenCV camera axes: y down (tilt_up = |n . up| = |n_y|, the same float: no up vector on the device)

# per source: (mean, std) of the raw features over the kept tokens (>= 1 real hit) of 300 training volumes (75 per shard of the
# 4-shard full-fit-smoothed data, bla/geo_desc/data_check.py), the shape features over the valid tokens at min_hits 8;
# `valid` is not normalized (mean 0, std 1). fill_frac with hits: identically 0 (mean 0, std 1).
GEO_STATS = {
  "hits": ((0.7054, 0.2593, 0.0353, 0.0237, 0.5414, 0.4335, 0.8271, 0.635, 0.0, 0.0),
           (0.2682, 0.2624, 0.0673, 0.0378, 0.3125, 0.3063, 0.9171, 0.391, 1.0, 1.0)),
  "ffill": ((0.6938, 0.2628, 0.0434, 0.0287, 0.547, 0.4314, 0.9085, 0.635, 0.2029, 0.0),
            (0.2748, 0.2685, 0.0774, 0.0423, 0.3107, 0.299, 0.967, 0.391, 0.32, 1.0)),
}


def normalize_geo_desc(g):
  """diffusion.geo_desc (None or missing keys: the defaults, off) -> {"enabled", "kind" (hand | pointnet), "source", "min_hits", "dim", "heads"} (heads: "all"
  or a positive int, the number of each block's heads that get the channels, the first ones) + "mode" / "blocks" / "inject"
  when not at their defaults (concat / all / qk)."""
  g = {**GEO_DESC_DEFAULTS, **dict(g or {})}
  unknown = sorted(set(g) - set(GEO_DESC_DEFAULTS))
  if unknown:
    raise ValueError(f"diffusion.geo_desc: unknown keys {unknown}")
  out = {"enabled": bool(g["enabled"]), "kind": str(g["kind"]), "source": str(g["source"]),
         "min_hits": 0 if g["min_hits"] is None else int(g["min_hits"]), "dim": int(g["dim"])}
  if out["kind"] not in ("hand", "pointnet"):
    raise ValueError(f"diffusion.geo_desc.kind must be hand or pointnet, got {out['kind']!r}")
  if out["source"] not in GEO_SOURCES:
    raise ValueError(f"diffusion.geo_desc.source must be one of {GEO_SOURCES}, got {out['source']!r}")
  if out["min_hits"] == 0:
    if out["kind"] != "pointnet":
      raise ValueError("diffusion.geo_desc.min_hits null / 0 (no gating): kind pointnet only (the hand features need >= 3 points)")
  elif out["min_hits"] < 3:
    raise ValueError(f"diffusion.geo_desc.min_hits must be >= 3 (a covariance needs 3 points) or null / 0 (off), got {out['min_hits']}")
  if out["dim"] < 1:
    raise ValueError(f"diffusion.geo_desc.dim must be >= 1, got {out['dim']}")
  heads = g["heads"]
  if heads != "all":
    heads = int(heads)
    if heads < 1:
      raise ValueError(f"diffusion.geo_desc.heads must be 'all' or >= 1, got {g['heads']!r}")
  out["heads"] = heads
  # the speed variants (bla/geo_desc/speed): a key at its default is left out of the result, so the dict (and a config saved
  # with it) is the one before them
  mode = str(g["mode"])
  if mode not in GEO_MODES:
    raise ValueError(f"diffusion.geo_desc.mode must be one of {GEO_MODES}, got {mode!r}")
  if mode != "concat":
    out["mode"] = mode
  if mode == "reserve" and (out["dim"] != 8 or heads != "all"):
    raise ValueError(f"diffusion.geo_desc.mode reserve: dim 8 and heads all (the 8 reserved channels of every head), got dim "
                     f"{out['dim']}, heads {heads!r}")
  blocks = g["blocks"]
  if isinstance(blocks, str):
    if blocks not in GEO_BLOCKS:
      raise ValueError(f"diffusion.geo_desc.blocks must be one of {GEO_BLOCKS} or a list of block indices, got {blocks!r}")
  else:
    blocks = sorted({int(i) for i in blocks})
    if not blocks or blocks[0] < 0:
      raise ValueError(f"diffusion.geo_desc.blocks: a non-empty list of block indices >= 0, got {g['blocks']!r}")
  if blocks != "all":
    out["blocks"] = blocks
  inject = str(g["inject"])
  if inject not in GEO_INJECTS:
    raise ValueError(f"diffusion.geo_desc.inject must be one of {GEO_INJECTS}, got {inject!r}")
  if inject != "qk":
    out["inject"] = inject
  for key in ("point_valid_input", "too_few"):   # (kind pointnet only; at the default left out, as above)
    v = g[key]
    if not isinstance(v, bool):
      raise ValueError(f"diffusion.geo_desc.{key} must be true or false, got {v!r}")
    if v is not GEO_DESC_DEFAULTS[key]:
      if out["kind"] != "pointnet":
        raise ValueError(f"diffusion.geo_desc.{key}: kind pointnet only")
      out[key] = v
  return out


def injects(gd):
  """(q / k channels?, residual?) of a normalize_geo_desc dict."""
  inj = gd.get("inject", "qk")
  return inj in ("qk", "both"), inj in ("residual", "both")


def geo_block_mask(blocks, n_branch, n_mid=0):
  """diffusion.geo_desc.blocks -> per block (the trunk's blocks; a split head's branch blocks, then its middle blocks) True = it
  gets the geometry channels. all: every one | mid / branch: a split head's middle / branch blocks only | a list of indices into
  that order."""
  n = n_branch + n_mid
  if blocks == "all":
    return [True] * n
  if blocks in ("mid", "branch"):
    if n_mid == 0:
      raise ValueError(f"diffusion.geo_desc.blocks {blocks}: only for a split head with a middle (split_branches.mid)")
    return [(i >= n_branch) == (blocks == "mid") for i in range(n)]
  if max(blocks) >= n:
    raise ValueError(f"diffusion.geo_desc.blocks: index {max(blocks)} out of range ({n} blocks)")
  return [i in blocks for i in range(n)]


def forward_fill(xyz, hit):
  """World Tracing's forward fill of a per-pixel layer stack: xyz (..., L, H, W, 3) (NaN where no hit), hit (..., L, H, W) bool ->
  (xyz_ff, have): at a pixel without a hit at layer l, layer l - 1's (already filled) point; layer 0 unchanged (a pixel without a
  layer-0 hit stays empty at every layer). have (..., L, H, W) bool: the pixel has a (real or filled) point there."""
  layers, have = [xyz[..., 0, :, :, :]], [hit[..., 0, :, :]]
  for l in range(1, xyz.shape[-4]):
    h = hit[..., l, :, :]
    layers.append(torch.where(h[..., None], xyz[..., l, :, :, :], layers[-1]))
    have.append(h | have[-1])
  return torch.stack(layers, -4), torch.stack(have, -3)


def patch_rows(z, flat, patch_size):
  """z (B, L, H, W, ...) per-pixel -> the patches of the tokens at the flat (b, l, p) indices `flat` (T,) (PackIndex.flat's order):
  (T, patch_size^2, ...), the pixels in (py px) order -- rearrange's "b l (gh gw) (py px)" rows, gathered without splitting the
  whole grid."""
  b, l, hh, ww = z.shape[:4]
  gh, gw = hh // patch_size, ww // patch_size
  v = z.reshape(b, l, gh, patch_size, gw, patch_size, *z.shape[4:])
  bi, li, pi = flat // (l * gh * gw), (flat // (gh * gw)) % l, flat % (gh * gw)
  return v[bi, li, pi // gw, :, pi % gw].reshape(len(flat), patch_size * patch_size, *z.shape[4:])


def _patch_geometry(xyz_cam, hit, K, patch_size, source, min_hits, flat=None):
  """Per token (B, L, P) of the source's points (see raw_descriptor): a dict of pts (B, L, P, S, 3) (0 off the points), ok
  (B, L, P, S) bool, y (the points centred on their centroid, in patch footprints at its depth, 0 off the points), n / n_real
  (points / real hits), c (the centroid), valid (n >= max(3, min_hits)), evals (ascending: l3, l2, l1), evecs (columns, the same
  order; evecs[..., 0] the normal, sign-disambiguated toward the camera), tilt_up / tilt_view. fp32.
  flat (T,) long: only the tokens at these flat (b, l, p) indices (a PackIndex's flat), every (B, L, P) above (T,) instead: the
  same per-token numbers (each token's own points only), without the work on the dropped ones."""
  if source not in GEO_SOURCES:
    raise ValueError(f"geo_desc source must be one of {GEO_SOURCES}, got {source!r}")
  xyz = xyz_cam.float()
  hit = hit.bool() & torch.isfinite(xyz).all(-1)
  real = hit
  if source == "ffill":
    xyz, hit = forward_fill(xyz, hit)
  if flat is None:
    split = lambda z: rearrange(z, "b l (gh py) (gw px) ... -> b l (gh gw) (py px) ...", py=patch_size, px=patch_size)
  else:
    flat = flat.to(xyz.device)
    split = lambda z: patch_rows(z, flat, patch_size)
  pts, ok, ok_real = split(xyz), split(hit), split(real)                                  # (B, L, P, S, 3), (B, L, P, S)
  w = ok.float()
  n = w.sum(-1)                                                                           # (B, L, P)
  n_real = ok_real.float().sum(-1)
  pts = torch.where(ok[..., None], pts, 0.0)
  c = (pts * w[..., None]).sum(-2) / n.clamp_min(1)[..., None]                            # (B, L, P, 3) the centroid
  fx = K[:, 0, 0].float().to(xyz.device)
  b, l, hh, ww = hit.shape[:4]
  fx = fx[:, None, None] if flat is None else fx[flat // (l * (hh // patch_size) * (ww // patch_size))]   # (B, 1, 1) | (T,)
  fp = (patch_size * c[..., 2].clamp_min(1e-6) / fx)                                      # (B, L, P) the footprint at the centroid
  y = (pts - c[..., None, :]) / fp[..., None, None] * w[..., None]                        # centred, in footprints, 0 off the points
  cov = torch.einsum("...si,...sj->...ij", y, y) / n.clamp_min(1)[..., None, None]        # (B, L, P, 3, 3)
  robust = int(min_hits) == 0   # diffusion.geo_desc.min_hits null / 0: no gating, every token with >= 1 point (_robust_frame)
  valid = n >= (1 if robust else max(3, int(min_hits)))
  cov = torch.where(valid[..., None, None], cov, torch.eye(3, device=cov.device))         # (eigh of a well-posed matrix everywhere)
  evals, evecs = torch.linalg.eigh(cov)                                                   # ascending: l3, l2, l1
  normal = evecs[..., :, 0]
  flip = ((normal * c).sum(-1) > 0)[..., None]                                            # toward the camera (at the origin)
  evecs = torch.cat([torch.where(flip, -normal, normal)[..., None], evecs[..., 1:]], dim=-1)
  if robust:
    evecs = _robust_frame(evals, evecs, c)
  normal = evecs[..., :, 0]
  ray = c / c.norm(dim=-1, keepdim=True).clamp_min(1e-12)
  return {"pts": pts, "ok": ok, "y": y, "n": n, "n_real": n_real, "c": c, "valid": valid, "evals": evals, "evecs": evecs,
          "tilt_up": normal[..., 1].abs(), "tilt_view": (normal * ray).sum(-1).abs()}


EPS_POINT = 1e-10   # _robust_frame: l1 (footprints^2) at or below this = a point (rms spread <= 1e-5 footprints): 1 point, coincident
EPS_LINE = 1e-4     # l2 / l1 at or below this = collinear (width <= 1 % of the length): 2 points, one pixel row of a plane, ...


def _unit_perp(u, a, *fallbacks):
  """u minus its component along the unit a, normalized; when that is (nearly) 0 (u parallel to a), the next fallback (each (3,))
  likewise. u, a (..., 3)."""
  out = bad = None
  for f in (u, *fallbacks):
    f = f.expand_as(a)
    w = f - (f * a).sum(-1, keepdim=True) * a
    nw = w.norm(dim=-1, keepdim=True)
    w, small = w / nw.clamp_min(1e-12), nw < 1e-6
    if out is None:
      out, bad = w, small
    else:
      out, bad = torch.where(bad, w, out), bad & small
  return out


def _robust_frame(evals, evecs, c):
  """min_hits null / 0 (no gating): the canonical frame of EVERY point set, degenerate ones included, deterministic -- evecs'
  columns (normal, middle, major) replaced by rank (the covariance's eigenvalues l3 <= l2 <= l1, in footprints^2):
    point  (l1 <= EPS_POINT: 1 point, or coincident points): normal = the unit ray from the centroid to the camera (-c / |c|),
           major = the camera's +x with its normal component removed (fallback +y);
    line   (l2 <= EPS_LINE l1: 2 points, collinear points): major = the line direction (the largest eigenvector), normal = the
           camera direction with its major component removed (the plane through the line facing the camera; a line along the
           ray: the camera's +y / +x instead);
    else   the eigenframe as before (normal = the smallest eigenvector toward the camera, major the largest);
  middle = normal x major. The scale needs no fallback: the points are in patch footprints at the centroid's depth, a function of
  the depth only (never of the points' spread), so 1-2 point sets stay O(1) (a single point: all zeros). The major axis' sign:
  canonical_points (the third moment, with a camera tie-break)."""
  l1, l2 = evals[..., 2].clamp_min(0), evals[..., 1].clamp_min(0)
  point = (l1 <= EPS_POINT)[..., None]
  line = ~point & (l2 <= EPS_LINE * l1)[..., None]
  dev = c.device
  ex, ey, ez = torch.eye(3, device=dev)
  cn = c.norm(dim=-1, keepdim=True)
  view = torch.where(cn > 1e-12, -c / cn.clamp_min(1e-12), -ez)                          # toward the camera (no point: -z, unread)
  major_e, normal_e = evecs[..., :, 2], evecs[..., :, 0]
  n_line = _unit_perp(view, major_e, ey, ex)
  a_pt = _unit_perp(ex, view, ey)
  normal = torch.where(point, view, torch.where(line, n_line, normal_e))
  major = torch.where(point, a_pt, major_e)
  return torch.stack([normal, torch.linalg.cross(normal, major), major], dim=-1)


@torch.no_grad()
def raw_descriptor(xyz_cam, hit, K, patch_size, source="hits", min_hits=8, flat=None):
  """The raw (unnormalized) per-token descriptor: xyz_cam (B, L, H, W, 3) camera-space hit points (NaN where none), hit (B, L, H, W)
  bool, K (B, 3, 3) the depth camera's intrinsics -> (B, L, P, GEO_DIM) float32 in GEO_FEATURES' order, P = (H / patch)(W / patch)
  in the tokens' row-major (h w) order. A degenerate token (fewer than max(3, min_hits) points): its shape features 0, valid 0.
  fp32, autocast off, no gradient. flat: only those tokens (T, GEO_DIM) (see _patch_geometry)."""
  with torch.autocast(device_type=xyz_cam.device.type, enabled=False):
    g = _patch_geometry(xyz_cam, hit, K, patch_size, source, min_hits, flat)
    s2 = patch_size * patch_size
    ev = g["evals"]
    l3, l2, l1 = ev[..., 0].clamp_min(0), ev[..., 1].clamp_min(0), ev[..., 2].clamp_min(0)
    l1s = l1.clamp_min(1e-12)
    valid = g["valid"]
    feats = torch.stack([
      (l1 - l2) / l1s, (l2 - l3) / l1s, l3 / l1s, l3 / (l1 + l2 + l3).clamp_min(1e-12),
      g["tilt_up"], g["tilt_view"], l1.sqrt(),
      g["n_real"] / s2, (g["n"] - g["n_real"]) / s2, valid.float()], dim=-1)
    shape = torch.zeros(GEO_DIM, dtype=torch.bool, device=feats.device)
    shape[:N_SHAPE] = True
    return torch.where(shape & ~valid[..., None], 0.0, feats)


# ---------------------------------------------------------------- kind pointnet: a learned descriptor of the canonicalized points

POINTNET_EXTRAS = ("tilt_up", "tilt_view", "hit_frac", "fill_frac", "too_few")
POINTNET_WIDTH = 128


class GeoPoints:
  """diffusion.geo_desc kind pointnet's per-token input (clean: computed once per batch, outside the graph): pts (B, L, P, S, 4) the
  canonicalized points (x, y, z in the patch's eigenframe, in footprints) + their validity (1 / 0; 0 everywhere at an invalid
  point, and every point of a too-few token invalid), extras (B, L, P, 5) in POINTNET_EXTRAS' order. Slices / expands along the
  batch like a tensor (the callers' geo[:k], geo[i:i + 1], geo.expand(K, *geo.shape[1:])).
  GeoPoints.lazy (GSDiffusionModel.geo_inputs): holds the source points instead and computes canonical_points only when read --
  rows(flat) for the kept tokens only (what the heads read: head_rows), pts / extras for every token (once, cached)."""

  def __init__(self, pts, extras):
    self._pts, self._extras, self._src = pts, extras, None

  @classmethod
  def lazy(cls, xyz_cam, hit, K, patch_size, source="hits", min_hits=8):
    g = cls(None, None)
    g._src = (xyz_cam, hit, K, patch_size, source, min_hits)
    return g

  def _full(self):
    if self._pts is None:
      full = canonical_points(*self._src)
      self._pts, self._extras = full._pts, full._extras
    return self

  @property
  def pts(self):
    return self._full()._pts

  @property
  def extras(self):
    return self._full()._extras

  def rows(self, flat):
    """(pts (T, S, 4), extras (T, 5)) of the tokens at the flat (b, l, p) indices flat (T,): canonical_points of those tokens only
    when lazy (the same numbers), else the stored rows gathered."""
    if self._pts is None:
      r = canonical_points(*self._src[:4], source=self._src[4], min_hits=self._src[5], flat=flat)
      return r._pts, r._extras
    n = self._extras.shape[:3].numel()
    return (self._pts.reshape(n, *self._pts.shape[3:])[flat], self._extras.reshape(n, -1)[flat])

  @property
  def shape(self):
    if self._pts is None:
      hit, ps = self._src[1], self._src[3]
      return torch.Size((*hit.shape[:2], (hit.shape[2] // ps) * (hit.shape[3] // ps), len(POINTNET_EXTRAS)))
    return self._extras.shape

  def _map(self, f):
    if self._pts is None:
      xyz, hit, K = (f(z) for z in self._src[:3])
      return GeoPoints.lazy(xyz, hit, K, *self._src[3:])
    return GeoPoints(f(self._pts), f(self._extras))

  def __getitem__(self, idx):
    return self._map(lambda z: z[idx])

  def expand(self, b, *rest):
    return self._map(lambda z: z.expand(b, *z.shape[1:]))

  def to(self, device):
    return self._map(lambda z: z.to(device))


@torch.no_grad()
def canonical_points(xyz_cam, hit, K, patch_size, source="hits", min_hits=8, flat=None):
  """kind pointnet's input (a GeoPoints): per token its points centred on their centroid, divided by the patch footprint at the
  centroid's depth, rotated into the points' covariance eigenframe -- x the largest axis, z the normal (toward the camera), y =
  z cross x (right-handed). The largest axis' sign: the points' third moment along it >= 0 (deterministic; a symmetric patch has
  no preferred sign, either is then as good). Translation (at a fixed depth), scale (about the camera) and rotation (about the
  centroid, the normal staying toward the camera) invariant. A token with fewer than max(3, min_hits) points: every point
  invalid, too_few 1. fp32, autocast off, no gradient. flat: only those tokens, GeoPoints of (T, S, 4) / (T, 5) (see
  _patch_geometry)."""
  with torch.autocast(device_type=xyz_cam.device.type, enabled=False):
    g = _patch_geometry(xyz_cam, hit, K, patch_size, source, min_hits, flat)
    e = g["evecs"]
    nrm, ax = e[..., :, 0], e[..., :, 2]                                                  # (B, L, P, 3) each
    proj = torch.einsum("...si,...i->...s", g["y"], ax)
    third = (proj ** 3).sum(-1)                                                           # (off the points y is 0)
    neg = third < 0
    if int(min_hits) == 0:   # no gating: a (near-)zero third moment (1 or 2 points, symmetric sets) -> the camera tie-break, ax . +x >= 0
      tie = third.abs() <= 1e-6 * (proj.abs() ** 3).sum(-1)                              # (also 0 <= 0: a single point)
      ref = torch.where(ax[..., 0].abs() > 1e-6, ax[..., 0], torch.where(ax[..., 1].abs() > 1e-6, ax[..., 1], ax[..., 2]))
      neg = torch.where(tie, ref < 0, neg)
    ax = torch.where(neg[..., None], -ax, ax)
    frame = torch.stack([ax, torch.linalg.cross(nrm, ax), nrm], dim=-1)                  # columns x, y, z
    local = torch.einsum("...si,...ij->...sj", g["y"], frame)                            # (B, L, P, S, 3)
    ok = g["ok"] & g["valid"][..., None]
    pts = torch.cat([torch.where(ok[..., None], local, 0.0), ok[..., None].float()], dim=-1)
    s2 = patch_size * patch_size
    extras = torch.stack([g["tilt_up"], g["tilt_view"], g["n_real"] / s2, (g["n"] - g["n_real"]) / s2,
                          (~g["valid"]).float()], dim=-1)
    extras = torch.where(g["valid"][..., None] | (torch.arange(5, device=extras.device) >= 2), extras, 0.0)   # (no tilt: 0)
    return GeoPoints(pts, extras)


class PointNetDesc(nn.Module):
  """kind pointnet's learned descriptor: a shared per-point MLP Linear(4, 64) -> ReLU -> Linear(64, 128) -> ReLU over every point
  of every token (one batched matmul), a masked max-pool over the token's valid points (an invalid point never wins), LayerNorm
  (no affine) -> 128; a too-few token's 128 are 0; then the 5 extras concatenated -> (..., 133) = GEO_DIM_POINTNET."""

  def __init__(self, width=POINTNET_WIDTH, point_valid_input=True, too_few=True):
    """point_valid_input false (diffusion.geo_desc.point_valid_input): the per-point MLP reads the canonical xyz only, Linear(3, 64)
    (the validity channel is still the max-pool's mask: a point that does not exist never enters); too_few false: the too_few
    extra dropped (width + 4 out)."""
    super().__init__()
    self.point_valid_input, self.too_few = bool(point_valid_input), bool(too_few)
    self.mlp = nn.Sequential(nn.Linear(4 if self.point_valid_input else 3, 64), nn.ReLU(), nn.Linear(64, width), nn.ReLU())
    self.width = width

  def forward(self, pts, extras):
    """pts (..., S, 4), extras (..., 5) -> (..., width + 5) float32 (too_few false: width + 4)."""
    ok = pts[..., 3] > 0.5                                                                # (..., S)
    x = pts if self.point_valid_input else pts[..., :3]
    f = self.mlp(x.to(self.mlp[0].weight.dtype))                                          # (..., S, width)
    f = f.masked_fill(~ok[..., None], float("-inf")).amax(-2)
    has = ok.any(-1, keepdim=True)
    f = torch.where(has, f, 0.0).float()
    f = torch.where(has, F.layer_norm(f, (self.width,)), 0.0)
    if not self.too_few:
      extras = extras[..., :POINTNET_EXTRAS.index("too_few")]
    return torch.cat([f, extras.float()], dim=-1)


GEO_KINDS = ("hand", "pointnet")
GEO_DIM_POINTNET = POINTNET_WIDTH + len(POINTNET_EXTRAS)


def kind_dim(kind):
  """The descriptor width the q / k maps read: hand GEO_DIM (10), pointnet 133 (too_few false: 132). kind: the kind name or a
  normalize_geo_desc dict."""
  if isinstance(kind, dict):
    if kind["kind"] == "pointnet" and not kind.get("too_few", True):
      return GEO_DIM_POINTNET - 1
    kind = kind["kind"]
  return GEO_DIM if kind == "hand" else GEO_DIM_POINTNET


def point_net(gd):
  """The head's PointNetDesc of a normalize_geo_desc dict (kind pointnet)."""
  return PointNetDesc(point_valid_input=gd.get("point_valid_input", True), too_few=gd.get("too_few", True))


def head_features(head, geo, pack=None):
  """A head's descriptor rows: geo a hand descriptor tensor (B, L, P, G) -> itself; a GeoPoints (kind pointnet) -> head.geo_net's
  output on the kept tokens of pack (None: every token), scattered back to (B, L, P, 133) (0 at the dropped tokens: never read).
  Already-embedded (B, L, P, 133) tensors (the sampler's once-per-sample cache) pass through."""
  if not isinstance(geo, GeoPoints):
    return geo
  if pack is None:
    return head.geo_net(geo.pts, geo.extras)
  return pack.scatter(head.geo_net(*geo.rows(pack.flat)))


def head_rows(head, geo, pack=None):
  """What the head's blocks read: pack None -> head_features (B, L, P, G); else the kept tokens' rows (T, G) directly -- a tensor
  gathered, a GeoPoints through head.geo_net on its kept rows only (lazy: canonicalized for those tokens only). The same numbers as
  pack.gather(head_features(head, geo, pack)), without the scatter / gather round trip."""
  if pack is None:
    return head_features(head, geo)
  if isinstance(geo, GeoPoints):
    return head.geo_net(*geo.rows(pack.flat))
  return pack.gather(geo)


Z_CLAMP = 5.0   # the z-scores' range: the data check's 99.9th percentiles of |z| are <= 8 (scattering, extent), the maxima 13


def normalize_descriptor(raw, mean, std):
  """raw (..., GEO_DIM) -> z-scored with (mean, std) (GEO_DIM,) each, clamped to +-Z_CLAMP (the long tails of scattering /
  curvature / extent: tokens across a depth edge); `valid` kept as is; a degenerate token's shape features 0."""
  mean, std = torch.as_tensor(mean, dtype=raw.dtype, device=raw.device), torch.as_tensor(std, dtype=raw.dtype, device=raw.device)
  z = ((raw - mean) / std).clamp(-Z_CLAMP, Z_CLAMP)
  valid = raw[..., GEO_DIM - 1:] > 0.5
  shape = torch.zeros(GEO_DIM, dtype=torch.bool, device=raw.device)
  shape[:N_SHAPE] = True
  z = torch.where(shape & ~valid, 0.0, z)
  return torch.cat([z[..., :GEO_DIM - 1], raw[..., GEO_DIM - 1:]], dim=-1)


def stats_of(source):
  """GEO_STATS[source] as two (GEO_DIM,) float32 tensors."""
  mean, std = GEO_STATS[source]
  return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)


def descriptor(xyz_cam, hit, K, patch_size, source="hits", min_hits=8, kind="hand", lazy=False):
  """The model's input: kind hand: raw_descriptor, z-scored with GEO_STATS[source] -> (B, L, P, GEO_DIM) float32; kind pointnet:
  canonical_points' GeoPoints (the learned part runs in the head); lazy (pointnet): GeoPoints.lazy, canonicalized when read (the
  heads: their kept tokens only)."""
  if kind == "pointnet":
    if lazy:
      return GeoPoints.lazy(xyz_cam, hit, K, patch_size, source, min_hits)
    return canonical_points(xyz_cam, hit, K, patch_size, source, min_hits)
  mean, std = stats_of(source)
  return normalize_descriptor(raw_descriptor(xyz_cam, hit, K, patch_size, source, min_hits), mean, std)
