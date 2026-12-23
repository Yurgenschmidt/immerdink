// imd_permute_chunk (EXPERIMENTAL, docs/NOTES-PERMUTE.md): copy one strided FP64 chunk to its
// place in a destination with other strides. One kernel, not tuned.
#include "permute.hpp"

#include <algorithm>
#include <new>

#include "host/checked.hpp"
#include "host/permute.hpp"
#include "immerdink/immerdink_experimental.h"

namespace imd::detail {
namespace {

constexpr int kThreads = 256, kTile = 1024, kPerThread = kTile / kThreads;

struct PermuteArgs {
  const double* src = nullptr;
  double* dst = nullptr;
  // The tile: td elements along mode d (the destination's fastest) by tq along mode q (the source's
  // fastest if that is another mode, else the next one); powers of two, td * tq <= kTile.
  int64_t ed = 1, eq = 1, sd = 0, sq = 0, dd = 0, dq = 0;  // extents, source / destination strides
  int32_t lg_td = 0, lg_tq = 0;
  bool transpose = false;  // q is the source's fastest mode: read along q, write along d
  int64_t d_tiles = 1, q_tiles = 1, units = 1;
  int32_t outer = 0;  // the other modes
  int64_t e[IMD_CHUNK_MAX_MODES] = {}, s[IMD_CHUNK_MAX_MODES] = {}, t[IMD_CHUNK_MAX_MODES] = {};
};

__global__ void __launch_bounds__(kThreads) permute_chunk(const __grid_constant__ PermuteArgs a) {
  __shared__ double tile[kTile + 64];
  const int tid = threadIdx.x, td = 1 << a.lg_td, tq = 1 << a.lg_tq;
  const int pitch = td + (tq <= 64 ? 1 : 0);  // odd pitch: fewer bank conflicts along q
  for (int64_t u = blockIdx.x; u < a.units; u += gridDim.x) {
    int64_t rest = u / a.d_tiles;
    const int64_t d0 = (u - rest * a.d_tiles) << a.lg_td;
    int64_t next = rest / a.q_tiles;
    const int64_t q0 = (rest - next * a.q_tiles) << a.lg_tq;
    rest = next;
    int64_t so = d0 * a.sd + q0 * a.sq, to = d0 * a.dd + q0 * a.dq;
    for (int m = 0; m < a.outer; ++m) {
      next = rest / a.e[m];
      const int64_t i = rest - next * a.e[m];
      so += i * a.s[m], to += i * a.t[m];
      rest = next;
    }
    const double* const src = a.src + so;
    double* const dst = a.dst + to;
    const int64_t d_left = a.ed - d0, q_left = a.eq - q0;
    if (!a.transpose) {
#pragma unroll
      for (int k = 0; k < kPerThread; ++k) {
        const int x = tid + k * kThreads, d = x & (td - 1), q = x >> a.lg_td;
        if (q < tq && d < d_left && q < q_left) dst[d * a.dd + q * a.dq] = src[d * a.sd + q * a.sq];
      }
      continue;
    }
#pragma unroll
    for (int k = 0; k < kPerThread; ++k) {  // read: neighbouring threads along q
      const int x = tid + k * kThreads, q = x & (tq - 1), d = x >> a.lg_tq;
      if (d < td && d < d_left && q < q_left) tile[q * pitch + d] = src[d * a.sd + q * a.sq];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kPerThread; ++k) {  // write: neighbouring threads along d
      const int x = tid + k * kThreads, d = x & (td - 1), q = x >> a.lg_td;
      if (q < tq && d < d_left && q < q_left) dst[d * a.dd + q * a.dq] = tile[q * pitch + d];
    }
    __syncthreads();
  }
}

int lg_ceil(int64_t x, int cap) {  // min(cap, ceil(log2 x)), x >= 1
  int lg = 0;
  while (lg < cap && (int64_t{1} << lg) < x) ++lg;
  return lg;
}

PermuteArgs make_args(const ChunkLowered& c) {
  PermuteArgs a;
  const size_t n = c.modes.size();
  size_t q = n;  // index of mode q; n: none
  if (n > 1) {
    q = 0;  // the source's fastest mode; a stride of 0 (a repeated element) does not count
    for (size_t i = 1; i < n; ++i) {
      const uint64_t s = abs_u64(c.modes[i].src), best = abs_u64(c.modes[q].src);
      if (s != 0 && (best == 0 || s < best)) q = i;
    }
    a.transpose = q != 0;
    if (q == 0) q = 1;
  }
  if (n > 0) a.ed = c.modes[0].extent, a.sd = c.modes[0].src, a.dd = c.modes[0].dst;
  if (q < n) a.eq = c.modes[q].extent, a.sq = c.modes[q].src, a.dq = c.modes[q].dst;
  // 32 x 32 where both modes are long enough, else the longer one takes the rest of the tile
  constexpr int kLgTile = 10;
  a.lg_tq = lg_ceil(a.eq, 5);
  a.lg_td = lg_ceil(a.ed, kLgTile - a.lg_tq);
  a.lg_tq = lg_ceil(a.eq, kLgTile - a.lg_td);
  a.d_tiles = ((a.ed - 1) >> a.lg_td) + 1;
  a.q_tiles = ((a.eq - 1) >> a.lg_tq) + 1;
  a.units = a.d_tiles * a.q_tiles;  // all products below are <= the element count
  for (size_t i = 1; i < n; ++i) {
    if (i == q) continue;
    a.e[a.outer] = c.modes[i].extent, a.s[a.outer] = c.modes[i].src, a.t[a.outer] = c.modes[i].dst;
    a.units *= c.modes[i].extent;
    ++a.outer;
  }
  return a;
}

// [p + 8 lo, p + 8 hi + 8)
bool overlap(const double* X, int64_t xl, int64_t xh, const double* Y, int64_t yl, int64_t yh) {
  const i128 x = static_cast<i128>(reinterpret_cast<uintptr_t>(X)),
             y = static_cast<i128>(reinterpret_cast<uintptr_t>(Y));
  return x + i128{8} * xl < y + i128{8} * yh + 8 && y + i128{8} * yl < x + i128{8} * xh + 8;
}

cudaError_t versions_of(void (*kernel)(PermuteArgs), int32_t* binary, int32_t* ptx) {
  cudaFuncAttributes a{};
  const cudaError_t e = cudaFuncGetAttributes(&a, reinterpret_cast<const void*>(kernel));
  if (e == cudaSuccess) *binary = a.binaryVersion, *ptx = a.ptxVersion;
  return e;
}

}  // namespace

cudaError_t permute_kernel_versions(int32_t* binary, int32_t* ptx) {
  return versions_of(permute_chunk, binary, ptx);
}

}  // namespace imd::detail

imd_status_t imd_permute_chunk(const imd_tensor_t* dst, const imd_piece_t* chunk, const double* X,
                               double* Y, cudaStream_t stream) {
  using namespace imd::detail;
  try {
    ChunkLowered c;
    const imd_status_t st = chunk_lower(dst, chunk, &c);
    if (st != IMD_STATUS_SUCCESS) return st;
    if (c.elements == 0) return IMD_STATUS_SUCCESS;
    if (X == nullptr || Y == nullptr) return IMD_STATUS_INVALID_VALUE;
    if (overlap(X, c.src_lo, c.src_hi, Y, c.dst_lo, c.dst_hi)) return IMD_STATUS_ALIASING;
    if (reinterpret_cast<uintptr_t>(X) % 8 != 0 || reinterpret_cast<uintptr_t>(Y) % 8 != 0)
      return IMD_STATUS_MISALIGNED;
    PermuteArgs a = make_args(c);
    a.src = X, a.dst = Y + c.dst_first;
    const unsigned grid = static_cast<unsigned>(std::min<int64_t>(a.units, 65535 * 8));
    permute_chunk<<<grid, kThreads, 0, stream>>>(a);
    return cudaPeekAtLastError() == cudaSuccess ? IMD_STATUS_SUCCESS : IMD_STATUS_CUDA_ERROR;
  } catch (const std::bad_alloc&) {
    return IMD_STATUS_ALLOC_FAILED;
  } catch (...) {
    return IMD_STATUS_CUDA_ERROR;
  }
}
