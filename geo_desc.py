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
at or above l); a pixel without a layer-0 hit stays empty. Layer 0 is the same either way."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

GEO_FEATURES = ("linearity", "planarity", "scattering", "curvature", "tilt_up", "tilt_view", "extent", "hit_frac", "fill_frac",
                "valid")
GEO_DIM = len(GEO_FEATURES)
N_SHAPE = 7          # the first seven: zeroed (after the normalization) on a degenerate token
GEO_SOURCES = ("hits", "ffill")
GEO_DESC_DEFAULTS = dict(enabled=False, kind="hand", source="hits", min_hits=8, dim=8, heads="all")   # diffusion.geo_desc without the key: off
CAMERA_UP = (0.0, -1.0, 0.0)   # OpenCV camera axes: y down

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
  or a positive int, the number of each block's heads that get the channels, the first ones)."""
  g = {**GEO_DESC_DEFAULTS, **dict(g or {})}
  unknown = sorted(set(g) - set(GEO_DESC_DEFAULTS))
  if unknown:
    raise ValueError(f"diffusion.geo_desc: unknown keys {unknown}")
  out = {"enabled": bool(g["enabled"]), "kind": str(g["kind"]), "source": str(g["source"]), "min_hits": int(g["min_hits"]),
         "dim": int(g["dim"])}
  if out["kind"] not in ("hand", "pointnet"):
    raise ValueError(f"diffusion.geo_desc.kind must be hand or pointnet, got {out['kind']!r}")
  if out["source"] not in GEO_SOURCES:
    raise ValueError(f"diffusion.geo_desc.source must be one of {GEO_SOURCES}, got {out['source']!r}")
  if out["min_hits"] < 3:
    raise ValueError(f"diffusion.geo_desc.min_hits must be >= 3 (a covariance needs 3 points), got {out['min_hits']}")
  if out["dim"] < 1:
    raise ValueError(f"diffusion.geo_desc.dim must be >= 1, got {out['dim']}")
  heads = g["heads"]
  if heads != "all":
    heads = int(heads)
    if heads < 1:
      raise ValueError(f"diffusion.geo_desc.heads must be 'all' or >= 1, got {g['heads']!r}")
  out["heads"] = heads
  return out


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


def _patch_geometry(xyz_cam, hit, K, patch_size, source, min_hits):
  """Per token (B, L, P) of the source's points (see raw_descriptor): a dict of pts (B, L, P, S, 3) (0 off the points), ok
  (B, L, P, S) bool, y (the points centred on their centroid, in patch footprints at its depth, 0 off the points), n / n_real
  (points / real hits), c (the centroid), valid (n >= max(3, min_hits)), evals (ascending: l3, l2, l1), evecs (columns, the same
  order; evecs[..., 0] the normal, sign-disambiguated toward the camera), tilt_up / tilt_view. fp32."""
  if source not in GEO_SOURCES:
    raise ValueError(f"geo_desc source must be one of {GEO_SOURCES}, got {source!r}")
  xyz = xyz_cam.float()
  hit = hit.bool() & torch.isfinite(xyz).all(-1)
  real = hit
  if source == "ffill":
    xyz, hit = forward_fill(xyz, hit)
  split = lambda z: rearrange(z, "b l (gh py) (gw px) ... -> b l (gh gw) (py px) ...", py=patch_size, px=patch_size)
  pts, ok, ok_real = split(xyz), split(hit), split(real)                                  # (B, L, P, S, 3), (B, L, P, S)
  w = ok.float()
  n = w.sum(-1)                                                                           # (B, L, P)
  n_real = ok_real.float().sum(-1)
  pts = torch.where(ok[..., None], pts, 0.0)
  c = (pts * w[..., None]).sum(-2) / n.clamp_min(1)[..., None]                            # (B, L, P, 3) the centroid
  fx = K[:, 0, 0].float().to(xyz.device)[:, None, None]                                   # (B, 1, 1)
  fp = (patch_size * c[..., 2].clamp_min(1e-6) / fx)                                      # (B, L, P) the footprint at the centroid
  y = (pts - c[..., None, :]) / fp[..., None, None] * w[..., None]                        # centred, in footprints, 0 off the points
  cov = torch.einsum("...si,...sj->...ij", y, y) / n.clamp_min(1)[..., None, None]        # (B, L, P, 3, 3)
  valid = n >= max(3, int(min_hits))
  cov = torch.where(valid[..., None, None], cov, torch.eye(3, device=cov.device))         # (eigh of a well-posed matrix everywhere)
  evals, evecs = torch.linalg.eigh(cov)                                                   # ascending: l3, l2, l1
  normal = evecs[..., :, 0]
  flip = ((normal * c).sum(-1) > 0)[..., None]                                            # toward the camera (at the origin)
  evecs = torch.cat([torch.where(flip, -normal, normal)[..., None], evecs[..., 1:]], dim=-1)
  normal = evecs[..., :, 0]
  up = torch.tensor(CAMERA_UP, device=normal.device)
  ray = c / c.norm(dim=-1, keepdim=True).clamp_min(1e-12)
  return {"pts": pts, "ok": ok, "y": y, "n": n, "n_real": n_real, "c": c, "valid": valid, "evals": evals, "evecs": evecs,
          "tilt_up": (normal * up).sum(-1).abs(), "tilt_view": (normal * ray).sum(-1).abs()}


@torch.no_grad()
def raw_descriptor(xyz_cam, hit, K, patch_size, source="hits", min_hits=8):
  """The raw (unnormalized) per-token descriptor: xyz_cam (B, L, H, W, 3) camera-space hit points (NaN where none), hit (B, L, H, W)
  bool, K (B, 3, 3) the depth camera's intrinsics -> (B, L, P, GEO_DIM) float32 in GEO_FEATURES' order, P = (H / patch)(W / patch)
  in the tokens' row-major (h w) order. A degenerate token (fewer than max(3, min_hits) points): its shape features 0, valid 0.
  fp32, autocast off, no gradient."""
  with torch.autocast(device_type=xyz_cam.device.type, enabled=False):
    g = _patch_geometry(xyz_cam, hit, K, patch_size, source, min_hits)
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
  batch like a tensor (the callers' geo[:k], geo[i:i + 1], geo.expand(K, *geo.shape[1:]))."""

  def __init__(self, pts, extras):
    self.pts, self.extras = pts, extras

  @property
  def shape(self):
    return self.extras.shape

  def __getitem__(self, idx):
    return GeoPoints(self.pts[idx], self.extras[idx])

  def expand(self, b, *rest):
    return GeoPoints(self.pts.expand(b, *self.pts.shape[1:]), self.extras.expand(b, *self.extras.shape[1:]))

  def to(self, device):
    return GeoPoints(self.pts.to(device), self.extras.to(device))


@torch.no_grad()
def canonical_points(xyz_cam, hit, K, patch_size, source="hits", min_hits=8):
  """kind pointnet's input (a GeoPoints): per token its points centred on their centroid, divided by the patch footprint at the
  centroid's depth, rotated into the points' covariance eigenframe -- x the largest axis, z the normal (toward the camera), y =
  z cross x (right-handed). The largest axis' sign: the points' third moment along it >= 0 (deterministic; a symmetric patch has
  no preferred sign, either is then as good). Translation (at a fixed depth), scale (about the camera) and rotation (about the
  centroid, the normal staying toward the camera) invariant. A token with fewer than max(3, min_hits) points: every point
  invalid, too_few 1. fp32, autocast off, no gradient."""
  with torch.autocast(device_type=xyz_cam.device.type, enabled=False):
    g = _patch_geometry(xyz_cam, hit, K, patch_size, source, min_hits)
    e = g["evecs"]
    nrm, ax = e[..., :, 0], e[..., :, 2]                                                  # (B, L, P, 3) each
    third = (torch.einsum("...si,...i->...s", g["y"], ax) ** 3).sum(-1)                  # (off the points y is 0)
    ax = torch.where((third < 0)[..., None], -ax, ax)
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

  def __init__(self, width=POINTNET_WIDTH):
    super().__init__()
    self.mlp = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, width), nn.ReLU())
    self.width = width

  def forward(self, pts, extras):
    """pts (..., S, 4), extras (..., 5) -> (..., width + 5) float32."""
    ok = pts[..., 3] > 0.5                                                                # (..., S)
    f = self.mlp(pts.to(self.mlp[0].weight.dtype))                                        # (..., S, width)
    f = f.masked_fill(~ok[..., None], float("-inf")).amax(-2)
    has = ok.any(-1, keepdim=True)
    f = torch.where(has, f, 0.0).float()
    f = torch.where(has, F.layer_norm(f, (self.width,)), 0.0)
    return torch.cat([f, extras.float()], dim=-1)


GEO_KINDS = ("hand", "pointnet")
GEO_DIM_POINTNET = POINTNET_WIDTH + len(POINTNET_EXTRAS)


def kind_dim(kind):
  """The descriptor width the q / k maps read: hand GEO_DIM (10), pointnet 133."""
  return GEO_DIM if kind == "hand" else GEO_DIM_POINTNET


def head_features(head, geo, pack=None):
  """A head's descriptor rows: geo a hand descriptor tensor (B, L, P, G) -> itself; a GeoPoints (kind pointnet) -> head.geo_net's
  output on the kept tokens of pack (None: every token), scattered back to (B, L, P, 133) (0 at the dropped tokens: never read).
  Already-embedded (B, L, P, 133) tensors (the sampler's once-per-sample cache) pass through."""
  if not isinstance(geo, GeoPoints):
    return geo
  if pack is None:
    return head.geo_net(geo.pts, geo.extras)
  return pack.scatter(head.geo_net(pack.gather(geo.pts), pack.gather(geo.extras)))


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


def descriptor(xyz_cam, hit, K, patch_size, source="hits", min_hits=8, kind="hand"):
  """The model's input: kind hand: raw_descriptor, z-scored with GEO_STATS[source] -> (B, L, P, GEO_DIM) float32; kind pointnet:
  canonical_points' GeoPoints (the learned part runs in the head)."""
  if kind == "pointnet":
    return canonical_points(xyz_cam, hit, K, patch_size, source, min_hits)
  mean, std = stats_of(source)
  return normalize_descriptor(raw_descriptor(xyz_cam, hit, K, patch_size, source, min_hits), mean, std)
