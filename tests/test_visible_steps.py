"""GSDiffusionModel.sample's visible_steps (eval_diffusion.visible_steps): layer 0 (visible) linear from t = 1 to 0 over the first V of
the N steps and then locked (its state kept exactly, the model given it at t = 0), layers 1.. linear over all N steps."""
import pytest
import torch

import gs_diffusion as gd
from diffusion_schedule import LayerAwareSchedule

B, L, H, W = 2, 6, 8, 8


def shell(pred=None):
  m = object.__new__(gd.GSDiffusionModel)
  torch.nn.Module.__init__(m)
  m.schedule, m.num_layers, m.steps, m.eval_seed = LayerAwareSchedule(L), L, 1, 0
  m.register_buffer("x0_mean", torch.zeros(gd.CHANNELS))
  m.register_buffer("x0_std", torch.ones(gd.CHANNELS))
  m.register_buffer("x0_lo", torch.full((gd.CHANNELS,), -10.0))
  m.register_buffer("x0_hi", torch.full((gd.CHANNELS,), 10.0))
  calls = []

  class Head(torch.nn.Module):
    def forward(self, feats, x_net, t):
      calls.append(t.clone())
      return torch.full_like(x_net, 0.25) if pred is None else pred(x_net, t)
  m.head = Head()
  m._feats = lambda image: None
  return m, calls


# a state- and t-dependent head that keeps changing its prediction (also for layer 0 after it is locked)
PRED = lambda x, t: 0.5 * x[:, :, :gd.CHANNELS] + 0.1 * t[:, :, None, None, None] + 0.05


def run(steps, hit=None, pred=PRED, **kw):
  """(sample, per-step (t, x, x0_hat) from the trajectory hook, the t the model was given)."""
  hit = torch.ones(B, L, H, W, dtype=torch.bool) if hit is None else hit
  m, calls = shell(pred)
  seen = []
  g = m.sample(torch.zeros(B, 3, 4, 4), hit, seeds=[3, 4], steps=steps,
               trajectory=lambda step, t, x, x0_hat: seen.append((t.clone(), x.clone(), None if x0_hat is None else x0_hat.clone())),
               **kw)
  return g, seen, calls


def spec(v, n):
  """The user's spec: t0 after step k = max(0, 1 - k / V), t_hidden = 1 - k / N."""
  k = torch.arange(n + 1, dtype=torch.float64)
  return (1 - k / v).clamp(min=0).float(), (1 - k / n).float()


@pytest.mark.parametrize("v,n", [(5, 50), (1, 1), (1, 4), (2, 3), (3, 7), (4, 4), (5, 20)])
def test_per_layer_t_matches_the_spec(v, n):
  _, seen, calls = run(n, visible_steps=v)
  ts = torch.stack([s[0] for s in seen])                       # (n + 1, L)
  t0, th = spec(v, n)
  torch.testing.assert_close(ts[:, 0], t0, rtol=0, atol=1e-6)
  torch.testing.assert_close(ts[:, 1:], th[:, None].expand(n + 1, L - 1), rtol=0, atol=1e-6)
  assert torch.all(ts[0] == 1) and torch.all(ts[-1] == 0)       # endpoints exact: pure noise -> clean
  assert torch.all(ts[v:, 0] == 0) and torch.all(ts[:v, 0] > 0)  # layer 0 clean from step V on, exactly 0
  assert len(calls) == n
  for i, t in enumerate(calls):                                  # the model is given the per-layer t (layer 0 at 0 once locked)
    assert torch.equal(t, ts[i][None].expand(B, L))


def test_five_of_fifty_values():
  _, seen, _ = run(50, visible_steps=5)
  ts = torch.stack([s[0] for s in seen])
  assert [round(float(x), 6) for x in ts[:7, 0]] == [1.0, 0.8, 0.6, 0.4, 0.2, 0.0, 0.0]
  assert abs(float(ts[5, 1]) - 0.9) < 1e-6 and abs(float(ts[25, 3]) - 0.5) < 1e-6


@pytest.mark.parametrize("v,n", [(5, 50), (2, 6), (1, 3)])
def test_layer0_frozen_after_step_v(v, n):
  hit = torch.rand(B, L, H, W, generator=torch.Generator().manual_seed(0)) > 0.3
  g, seen, _ = run(n, hit=hit, visible_steps=v)
  xs = torch.stack([s[1] for s in seen])                        # (n + 1, B, L, C, H, W)
  for k in range(v + 1, n + 1):
    assert torch.equal(xs[k][:, 0], xs[v][:, 0])                # bit-identical to the state after step V
  for k in range(v, n):                                         # although the head keeps predicting something else for it
    assert not torch.equal(seen[k][2][:, 0], xs[v][:, 0])
  torch.testing.assert_close(xs[v][:, 0], seen[v - 1][2][:, 0])  # step V landed on that step's prediction
  ref = shell()[0].decode(xs[n])
  for key in g:
    assert torch.equal(g[key], ref[key])
  assert all(torch.isfinite(x).all() for x in xs)               # no 0/0 from layer 0's t = 0


def test_hidden_layers_take_the_exact_euler_step():
  _, seen, _ = run(10, visible_steps=3)
  for k in range(10):
    t, x, x0 = seen[k]
    nt, nx = seen[k + 1][0], seen[k + 1][1]
    dt = (t - nt)[1:][None, :, None, None, None]
    torch.testing.assert_close(nx[:, 1:], x[:, 1:] - dt * (x[:, 1:] - x0[:, 1:]) / t[1:][None, :, None, None, None])
  torch.testing.assert_close(seen[-1][1][:, 1:], seen[-2][2][:, 1:])   # the hidden layers land on the last prediction


def test_v_equals_n_is_lockstep():
  hit = torch.rand(B, L, H, W, generator=torch.Generator().manual_seed(1)) > 0.3
  for n in (1, 3, 7, 50):
    a, sa, _ = run(n, hit=hit)
    b, sb, _ = run(n, hit=hit, visible_steps=n)
    for k in a:
      assert torch.equal(a[k], b[k]), (n, k)
    for (ta, xa, _), (tb, xb, _) in zip(sa, sb):
      assert torch.equal(ta, tb) and torch.equal(xa, xb)


def test_default_unchanged():
  hit = torch.rand(B, L, H, W, generator=torch.Generator().manual_seed(2)) > 0.3
  a = shell(PRED)[0].sample(torch.zeros(B, 3, 4, 4), hit, seeds=[3, 4], steps=6)
  b = shell(PRED)[0].sample(torch.zeros(B, 3, 4, 4), hit, seeds=[3, 4], steps=6, visible_steps=None)
  c = shell(PRED)[0].sample(torch.zeros(B, 3, 4, 4), hit, seeds=[3, 4], steps=6, visible_steps=2)
  for k in a:
    assert torch.equal(a[k], b[k])
  assert any(not torch.equal(a[k], c[k]) for k in a)


def test_with_lock_layer0_stays_at_the_lock():
  hit = torch.ones(B, L, H, W, dtype=torch.bool)
  x0 = torch.randn(B, L, gd.CHANNELS, H, W, generator=torch.Generator().manual_seed(3))
  _, seen, calls = run(6, hit=hit, visible_steps=2, lock=(x0, [0, 2]))
  for t, x, _ in seen:
    assert torch.equal(x[:, 0], x0[:, 0]) and torch.equal(x[:, 2], x0[:, 2])
  for t in calls:
    assert torch.all(t[:, [0, 2]] == 0)


@pytest.mark.parametrize("kw", [{"visible_steps": 6}, {"visible_steps": 0}, {"visible_steps": -1}, {"visible_steps": 2.5},
                                {"visible_steps": 2, "hidden_shift": 32.0},
                                {"visible_steps": 2, "hidden_shift": 32.0, "hidden_shift_grid": "hidden"}])
def test_errors(kw):
  with pytest.raises(ValueError, match="visible_steps"):
    shell()[0].sample(torch.zeros(B, 3, 4, 4), torch.ones(B, L, H, W, dtype=torch.bool), seeds=[3, 4], steps=5, **kw)


def test_error_with_colour_separate():
  m = shell()[0]
  m.colour_separate = True
  with pytest.raises(ValueError, match="visible_steps"):
    m.sample(torch.zeros(B, 3, 4, 4), torch.ones(B, L, H, W, dtype=torch.bool), seeds=[3, 4], steps=5, visible_steps=2)
