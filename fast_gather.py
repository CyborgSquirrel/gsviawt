"""speedups.fast_gather: two index gathers of the training step with a cheaper backward, bit-identical to torch's (bla/profile_block/
gather_speed.md). The forwards are the same torch indexing; only the gradient is computed differently, in the same arithmetic:

  segment_rows  the AdaLN modulation rows m[:, seg] (m (K, N, D), seg (T,) with few distinct values: N = B samples or B * L
                (sample, layer) frames over thousands of rows; SplitBlock, DiTBlock.forward_packed) and the FiLM rows (gamma /
                beta (K, L, D) at pack.l; SplitBranchHead, DiTTrunk.forward_packed). torch's backward (index_put_ accumulate on
                CUDA: a stable sort of seg, then ONE warp per distinct index walks its duplicates serially, a global
                read-modify-write per row) serializes on the few segments. Here: a Triton kernel with one program per (k,
                segment, 32 features) that sums the segment's rows in the same order (seg's stable sort order = row order), in
                fp32 from +0.0, each row added once: the same additions in the same order, so the same bits. bf16 m: torch
                (2.14) rounds to bf16 after every row for D > 32 (the generic kernel stores its running sum) and once at the end
                for D <= 32 (the small-stride kernel); done the same here.
  live_rows     the photometric loss's slot gather x[bi, li, :, yi, xi] (x (B, L, C, H, W)) in render_x0_batched, whose padding
                rows (live False) are zeroed right after (torch.where). torch's backward (sort-based index_put_ accumulate, the
                small-stride kernel, x permuted to put the indexed dims first and copied back) costs ~19 ms per step. The live
                rows' positions are distinct (one hit slot each), so their gradient is a plain non-accumulating write; torch's
                accumulate adds each live row's gradient to +0.0 (and the padding rows' zeros), which only turns -0.0 into +0.0:
                done here with `+ 0.0`.

Both fall back to the plain torch indexing on the CPU, without gradients, or for other dtypes (the same result by definition);
segment_rows also for D = 1 (torch's stride-1 kernel reduces a segment in another order).
`enabled=False` (speedups.fast_gather false) is the plain indexing everywhere: the old path, kept for the equivalence tests."""
import typing

import torch

_KERNEL = {}
BLOCK_D, UNROLL = 32, 16   # (lab 5090, T = 3000, D = 1024: 0.025 ms per (4, 4, 1024) row vs 0.31 ms for torch's backward)


def _kernel():
  """The Triton segment-sum kernel (compiled on first use; triton imported only then)."""
  if "k" not in _KERNEL:
    import triton
    import triton.language as tl

    @triton.jit
    def segsum(g_ptr, perm_ptr, off_ptr, out_ptr, N, D, s_gk, s_gt, s_ok, s_on, ROUND_BF16: tl.constexpr, BLOCK: tl.constexpr,
               UNR: tl.constexpr):
      # out[k, n, d] = (((+0 + g[k, perm[a], d]) + g[k, perm[a + 1], d]) + ...) for the rows a .. e - 1 of segment n (off[n], off[n + 1])
      kn = tl.program_id(0)
      k, n = kn // N, kn % N
      d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
      dm = d < D
      start = tl.load(off_ptr + n)
      end = tl.load(off_ptr + n + 1)
      acc = tl.zeros([BLOCK], dtype=tl.float32)
      base = g_ptr + k.to(tl.int64) * s_gk + d
      for j0 in range(start, end, UNR):
        for r in tl.static_range(UNR):   # (unrolled: the loads are independent of acc and issued ahead; the adds stay in order)
          j = j0 + r
          ok = j < end
          row = tl.load(perm_ptr + j, mask=ok, other=0)
          v = tl.load(base + row.to(tl.int64) * s_gt, mask=dm & ok, other=0.0).to(tl.float32)
          acc = acc + v   # (masked rows add +0.0: acc is never -0.0 (it starts at +0.0), so acc + 0.0 == acc)
          if ROUND_BF16:
            acc = acc.to(tl.bfloat16).to(tl.float32)
      tl.store(out_ptr + k.to(tl.int64) * s_ok + n.to(tl.int64) * s_on + d, acc.to(out_ptr.dtype.element_ty), mask=dm)

    _KERNEL["k"], _KERNEL["cdiv"] = segsum, triton.cdiv
  return _KERNEL["k"], _KERNEL["cdiv"]


class SegmentIndex(typing.NamedTuple):
  """seg (T,) int64 in [0, n), its stable sort permutation perm (T,) and the segments' bounds off (n + 1,) in perm: computed once
  per block forward and shared by the block's six rows (no host sync: searchsorted, not bincount)."""
  seg: torch.Tensor
  perm: torch.Tensor
  off: torch.Tensor
  n: int


def segment_index(seg, n):
  sv, perm = torch.sort(seg, stable=True)
  off = torch.searchsorted(sv, torch.arange(n + 1, device=seg.device, dtype=sv.dtype))
  return SegmentIndex(seg, perm, off, int(n))


def segment_sum(g, index, dtype):
  """g (K, T, D) -> (K, n, D) of `dtype` (float32 | bfloat16): row t of g added into segment seg[t], in row order (see the kernel;
  bf16: rounded after every row for D > 32, once for D <= 32, as torch's index backward)."""
  kk, _, d = g.shape
  g = g if g.stride(2) == 1 else g.contiguous()
  out = torch.empty(kk, index.n, d, dtype=dtype, device=g.device)
  if kk == 0 or index.n == 0 or d == 0:
    return out.zero_()
  kern, cdiv = _kernel()
  kern[(kk * index.n, cdiv(d, BLOCK_D))](g, index.perm, index.off, out, index.n, d, g.stride(0), g.stride(1), out.stride(0),
                                         out.stride(1), ROUND_BF16=dtype == torch.bfloat16 and d > 32, BLOCK=BLOCK_D, UNR=UNROLL,
                                         num_warps=1)
  return out


class _SegmentRows(torch.autograd.Function):
  @staticmethod
  def forward(ctx, m, seg, perm, off):
    ctx.save_for_backward(perm, off)
    ctx.n, ctx.dtype = m.shape[1], m.dtype
    return m[:, seg]

  @staticmethod
  def backward(ctx, g):
    perm, off = ctx.saved_tensors
    return segment_sum(g, SegmentIndex(None, perm, off, ctx.n), ctx.dtype), None, None, None


def _fast(t):
  """(D = 1: torch's stride-1 kernel sums a segment as a warp reduction, another order: left to torch)"""
  return (t.is_cuda and t.dtype in (torch.float32, torch.bfloat16) and t.shape[-1] > 1 and t.requires_grad
          and torch.is_grad_enabled())


def segment_rows(seg, n, enabled=True):
  """-> rows(m): m (K, n, D) -> m[:, seg] (K, T, D), with the fast backward when enabled (see the module docstring). The index
  tables are built on the first call that needs them and shared by later calls (one block's six rows)."""
  index = []

  def rows(m):
    if not (enabled and _fast(m)):
      return m[:, seg]
    if not index:
      index.append(segment_index(seg, n))
    return _SegmentRows.apply(m, seg, index[0].perm, index[0].off)

  return rows


class _LiveRows(torch.autograd.Function):
  @staticmethod
  def forward(ctx, x, bi, li, yi, xi, live):
    ctx.save_for_backward(bi, li, yi, xi, live)
    ctx.shape = x.shape
    return x[bi, li, :, yi, xi]

  @staticmethod
  def backward(ctx, g):
    bi, li, yi, xi, live = ctx.saved_tensors
    b, l, c, h, w = ctx.shape
    out = g.new_zeros(b * l + 1, c, h * w)                    # one spare (sample, layer) plane: the padding rows' writes go there
    out[torch.where(live, bi * l + li, b * l), :, yi * w + xi] = g + 0.0   # (+ 0.0: -0.0 -> +0.0, as torch's accumulate from 0)
    return out[:b * l].view(b, l, c, h, w), None, None, None, None, None


def live_rows(x, bi, li, yi, xi, live, enabled=True):
  """x (B, L, C, H, W), bi / li / yi / xi / live (B, Nmax) -> x[bi, li, :, yi, xi] (B, Nmax, C). Fast backward (enabled, CUDA): the
  gradient of the live rows only, written to their (distinct!) positions; the padding rows' (live False) gradient is DROPPED, so
  the caller must zero those rows after the gather (render_x0_batched's torch.where) -- then it is torch's gradient bit for bit."""
  if not (enabled and x.is_cuda and x.requires_grad and torch.is_grad_enabled()):
    return x[bi, li, :, yi, xi]
  return _LiveRows.apply(x, bi, li, yi, xi, live)
