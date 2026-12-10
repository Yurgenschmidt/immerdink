// IMD_HWGEMM dispatcher (DESIGN §6i): normalize C to row-major, pick the arch's kernels and
// the tile, chunk, launch. See hwgemm.hpp.
#include "hwgemm.hpp"

#include <algorithm>
#include <utility>

#include "hwgemm/hw_gemm.cuh"

namespace imd::detail {
namespace {

struct DevInfo {
  int device = -1, major = 0, sms = 0;
};

// The current device's compute capability and SM count, cached per host thread and device.
bool dev_info(DevInfo* out) {
  thread_local DevInfo cache;
  int d = 0;
  if (cudaGetDevice(&d) != cudaSuccess) return false;
  if (cache.device != d) {
    DevInfo x;
    x.device = d;
    if (cudaDeviceGetAttribute(&x.major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
        cudaDeviceGetAttribute(&x.sms, cudaDevAttrMultiProcessorCount, d) != cudaSuccess)
      return false;
    cache = x;
  }
  *out = cache;
  return true;
}

int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

// Whether this device runs the Sm90 family: compute capability 9.x and kernels built for it.
// The launches, the plan's tile (api.cpp) and the occupancy query must agree (PR #100: on sm_120
// the Sm90 tiles do not fit).
bool sm90_here(const DevInfo& di) { return hw_sm90_class(di.major) && hw_sm90_usable(); }

}  // namespace

int& hw_tile_override() {
  static int v = -1;
  return v;
}
int& hw_narrow_override() {
  static int v = -1;
  return v;
}

namespace {

__global__ void __launch_bounds__(256) hw_beta_kernel(double* C, int64_t m, int64_t n, int64_t b,
                                                      int64_t ldc, bool row, int64_t cbs,
                                                      double beta) {
  const int64_t total = b * m * n;
  for (int64_t idx = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; idx < total;
       idx += int64_t{gridDim.x} * blockDim.x) {
    const int64_t j = idx % n, t = idx / n, i = t % m, lam = t / m;
    double* c = C + lam * cbs + (row ? i * ldc + j : i + j * ldc);
    *c = beta == 0.0 ? 0.0 : __dmul_rn(beta, *c);
  }
}

// §6i.2 FP64 pack, in the order it writes: h fastest, then the row r, then the batch lambda
// (coalesced writes; the source reads follow the operand's own strides). What limits a pack is
// instructions, not memory: an SM can spend about 100 per copied element before it falls behind
// HBM, and one 64-bit division costs tens. So a thread divides once, for its first element, and
// then steps through (lambda, r, h) by 256 elements at a time with the precomputed digits `step`.
// U elements per thread are in flight at once: all offsets are read, then all values, then all
// are stored. U = 1 for a pack so small that all its blocks run together: there latency counts.
// The K tail [k, k_hat) gets `pad` (the load there repeats the last k: in bounds).
constexpr int kPackU = 8, kPackThreads = 256;
struct HwPackLinear {
  HwPackCall c;
  int64_t total;         // b * rows * k_hat
  int64_t iters;         // passes of U * kPackThreads elements per block (consecutive elements)
  int64_t step_l;        // kPackThreads in the mixed radix (k_hat, rows)
  uint32_t step_h, step_r;
};
template <int U>
__global__ void __launch_bounds__(kPackThreads) hw_pack_kernel(HwPackLinear a) {
  constexpr int kIter = U * kPackThreads;
  const HwPackCall& c = a.c;
  const uint32_t k = static_cast<uint32_t>(c.k), k_hat = static_cast<uint32_t>(c.k_hat),
                 rows = static_cast<uint32_t>(c.rows);
  int64_t idx = blockIdx.x * (a.iters * kIter) + threadIdx.x;
  if (idx >= a.total) return;
  const int64_t t = idx / k_hat;
  uint32_t h = static_cast<uint32_t>(idx - t * k_hat);
  int64_t lam = t / rows;
  uint32_t r = static_cast<uint32_t>(t - lam * rows);
  // the source offset of the current element; then one step of kPackThreads elements. `live`:
  // false past the pack's last element, where lambda may be out of range (offset 0 instead)
  const auto next = [&](bool live, bool* in) {
    *in = h < k;
    const int64_t off = live ? c.bat[lam] + c.row[r] + c.kk[*in ? h : k - 1] : 0;
    h += a.step_h;  // < 2 k_hat < 2^32; likewise r < 2 rows
    const bool ch = h >= k_hat;
    h -= ch ? k_hat : 0;
    r += a.step_r + ch;
    const bool cr = r >= rows;
    r -= cr ? rows : 0;
    lam += a.step_l + cr;
    return off;
  };
  for (int64_t it = 0; it < a.iters && idx < a.total; ++it, idx += kIter) {
    int64_t off[U];
    bool in[U];
    double v[U];
    if (idx - threadIdx.x + kIter <= a.total) {
#pragma unroll
      for (int u = 0; u < U; ++u) off[u] = next(true, &in[u]);
#pragma unroll
      for (int u = 0; u < U; ++u) v[u] = c.src[off[u]];
#pragma unroll
      for (int u = 0; u < U; ++u) c.dst[idx + u * kPackThreads] = in[u] ? v[u] : c.pad;
    } else {  // the pack's last pass, partly filled: the same, only for elements below `total`
      const int64_t left = a.total - idx;
#pragma unroll
      for (int u = 0; u < U; ++u) off[u] = next(u * kPackThreads < left, &in[u]);
#pragma unroll
      for (int u = 0; u < U; ++u) v[u] = u * kPackThreads < left ? c.src[off[u]] : 0.0;
#pragma unroll
      for (int u = 0; u < U; ++u)
        if (u * kPackThreads < left) c.dst[idx + u * kPackThreads] = in[u] ? v[u] : c.pad;
    }
  }
}

// The same pack when the source's fastest index runs along the rows (HwPackCall::along_rows):
// tiles of tq x th <= 1024 elements, of rows rho = inner + radix * q (tq consecutive q) and th
// consecutive h. Warps read along q (the source's fast index), the tile is transposed through
// shared memory, and warps write along h (dst rows are k_hat contiguous). hw_pack_tile fits the
// tile to the pack: with 2 batches as the fast index it is 2 x 512, not a 32 x 32 tile of which
// 1/16 is used. A block keeps its rows and walks up to `per_block` tiles along h, so it divides
// once. Same values as hw_pack_kernel (a copy), only the access order differs.
// PIPE (issue 75 J2, hook hw_pack_pipe, off by default): a thread's loads of the next h tile are
// issued before the barrier and the write-out of the current one, so 2 x kPackTileU loads are in
// flight instead of kPackTileU (J1: the pack waits on load latency, long scoreboard 55-59 %).
constexpr int kPackTileU = kHwPackTile / kPackThreads;
struct HwPackTiled {
  HwPackCall c;
  int64_t Q, q_tiles, h_tiles, groups, per_block;  // groups = ceil(h_tiles / per_block)
  int64_t dq;                                      // radix * k_hat: from row q to q + 1 in dst
  int32_t lg_tq, lg_th;
};
template <bool PIPE>
__global__ void __launch_bounds__(kPackThreads) hw_pack_rows_kernel(HwPackTiled a) {
  const HwPackCall& c = a.c;
  __shared__ double tile[kHwPackTile + 64];  // tq <= 64 rows of th + 1: no bank conflicts along q
  const int tid = threadIdx.x, tq = 1 << a.lg_tq, th = 1 << a.lg_th, pitch = th + 1;
  const int area = tq * th;
  const int64_t units = c.radix * a.q_tiles * a.groups;
  for (int64_t t = blockIdx.x; t < units; t += gridDim.x) {
    const int64_t rest = t / a.groups, hg = t - rest * a.groups;
    const int64_t inner = rest / a.q_tiles, q0 = (rest - inner * a.q_tiles) << a.lg_tq;
    // read: thread tid holds one q (its elements are 256 apart, a multiple of tq)
    const int rq = tid & (tq - 1);
    const bool row_in = q0 + rq < a.Q && tid < area;
    int64_t base = 0;
    if (row_in) {
      const int64_t rho = inner + c.radix * (q0 + rq), lam = rho / c.rows;
      base = c.bat[lam] + c.row[rho - lam * c.rows];
    }
    const int64_t ht0 = hg * a.per_block, ht1 = min((hg + 1) * a.per_block, a.h_tiles);
    const int64_t q_left = a.Q - q0;
    double* const dst = c.dst + (inner + c.radix * q0) * c.k_hat;
    // this thread's kPackTileU values of h tile ht (pad past k)
    const auto load = [&](int64_t ht, double (&v)[kPackTileU]) {
      const int64_t h0 = ht << a.lg_th, k_left = c.k - h0;
#pragma unroll
      for (int u = 0; u < kPackTileU; ++u) {
        const int y = (tid + u * kPackThreads) >> a.lg_tq;
        v[u] = c.pad;
        if (y < th && y < k_left) v[u] = c.src[base + c.kk[h0 + y]];
      }
    };
    double v[kPackTileU], vn[kPackTileU];
    if (PIPE && row_in && ht0 < ht1) load(ht0, v);
    for (int64_t ht = ht0; ht < ht1; ++ht) {
      const int64_t h0 = ht << a.lg_th;
      if (row_in) {
        if (!PIPE) load(ht, v);
#pragma unroll
        for (int u = 0; u < kPackTileU; ++u) {
          const int y = (tid + u * kPackThreads) >> a.lg_tq;
          if (y < th) tile[rq * pitch + y] = v[u];
        }
        if (PIPE && ht + 1 < ht1) load(ht + 1, vn);  // in flight during the barrier and the write-out
      }
      __syncthreads();
      const int64_t h_left = c.k_hat - h0;
#pragma unroll
      for (int u = 0; u < kPackTileU; ++u) {  // write: neighbouring threads along h
        const int e = tid + u * kPackThreads, y = e & (th - 1), q = e >> a.lg_th;
        if (q < tq && q < q_left && y < h_left) dst[q * a.dq + h0 + y] = tile[q * pitch + y];
      }
      __syncthreads();
      if (PIPE) {
#pragma unroll
        for (int u = 0; u < kPackTileU; ++u) v[u] = vn[u];
      }
    }
  }
}

// §6i.2 staged C: PC -> C (hwgemm_copy_c), copy v2. C's fastest index is the batch, so a warp
// takes 16 batches (lane & 15) x 4 columns (2 per half-warp): each 8-byte store instruction writes
// 2 x 16 neighbouring batches, whole 128-byte lines of C when the group is line-matched
// (hw_stage_group); each thread reads its two columns of PC as one 16-byte load (n even). A block is
// 8 warps = 16 batches x 32 columns; grid.x runs over (batch tiles) x (column tiles), columns
// fastest, one division per block. Rows: grid.y, 4 rows per step with all loads (PC, c_row, and C
// when beta != 0) issued before any store. Same operations as store_out after the GEMM's E.
constexpr int kCopyRows = 4;
__global__ void __launch_bounds__(256) hw_copy_c_kernel(HwCopyCall a) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int64_t ctiles = (a.n + 31) / 32;
  const int64_t x = blockIdx.x, bt = x / ctiles, ct = x - bt * ctiles;
  const int64_t q = bt * 16 + (lane & 15), j = ct * 32 + warp * 4 + (lane >> 4) * 2;
  if (q >= a.g || j >= a.n) return;
  const bool two = j + 1 < a.n;
  const int64_t lam = a.z0 + q;
  const int64_t cb = a.c_bat ? a.c_bat[lam] : lam * a.c_bstride;
  const int64_t cj0 = cb + a.c_col[j], cj1 = two ? cb + a.c_col[j + 1] : 0;
  const double* __restrict__ src = a.src + q * a.m * a.n + j;
  double* __restrict__ C = a.C;
  const bool vec = (a.n & 1) == 0;  // then src + i n is 16-byte aligned (PC is 256-aligned, j even)
  const int64_t step = int64_t{gridDim.y} * kCopyRows;
  for (int64_t i0 = int64_t{blockIdx.y} * kCopyRows; i0 < a.m; i0 += step) {
    double e0[kCopyRows], e1[kCopyRows], c0[kCopyRows], c1[kCopyRows];
    int64_t cr[kCopyRows];
#pragma unroll
    for (int r = 0; r < kCopyRows; ++r) {
      const int64_t i = i0 + r;
      if (i >= a.m) continue;
      const double* s2 = src + i * a.n;
      if (vec) {
        const double2 v = *reinterpret_cast<const double2*>(s2);
        e0[r] = v.x, e1[r] = v.y;
      } else {
        e0[r] = s2[0], e1[r] = two ? s2[1] : 0.0;
      }
      cr[r] = a.c_row[a.r0 + i];
    }
    if (a.beta != 0.0) {
#pragma unroll
      for (int r = 0; r < kCopyRows; ++r) {
        if (i0 + r >= a.m) continue;
        c0[r] = C[cj0 + cr[r]];
        if (two) c1[r] = C[cj1 + cr[r]];
      }
    }
#pragma unroll
    for (int r = 0; r < kCopyRows; ++r) {
      if (i0 + r >= a.m) continue;
      C[cj0 + cr[r]] = a.beta == 0.0 ? e0[r] : __fma_rn(a.beta, c0[r], e0[r]);
      if (two) C[cj1 + cr[r]] = a.beta == 0.0 ? e1[r] : __fma_rn(a.beta, c1[r], e1[r]);
    }
  }
}

template <class Kernel>
cudaError_t versions_of(Kernel kernel, int32_t* binary, int32_t* ptx) {
  cudaFuncAttributes a{};
  const cudaError_t e = cudaFuncGetAttributes(&a, reinterpret_cast<const void*>(kernel));
  if (e == cudaSuccess) *binary = a.binaryVersion, *ptx = a.ptxVersion;
  return e;
}

}  // namespace

cudaError_t hw_kernel_versions(int32_t index, int32_t* binary, int32_t* ptx) {
  switch (index) {
    case 0: return versions_of(hw_beta_kernel, binary, ptx);
    case 1: return hw_sm80_versions(binary, ptx);
    case 2: return hw_sm90_versions(binary, ptx);
    case 3: return versions_of(hw_pack_kernel<kPackU>, binary, ptx);
    case 4: return hw_own_sm80_versions(binary, ptx);
    case 5: return hw_own_sm90_versions(binary, ptx);
    case 6: return versions_of(hw_pack_rows_kernel<false>, binary, ptx);
    case 7: return versions_of(hw_copy_c_kernel, binary, ptx);
    default: return cudaErrorInvalidValue;
  }
}

namespace {
template <class Kernel>
cudaError_t plain_occupancy(Kernel kernel, int threads, int32_t* out, int32_t* binary,
                            int32_t* ptx) {
  cudaFuncAttributes a{};
  cudaError_t e = cudaFuncGetAttributes(&a, reinterpret_cast<const void*>(kernel));
  if (e != cudaSuccess) return e;
  *binary = a.binaryVersion, *ptx = a.ptxVersion;
  int r = 0;
  e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r, kernel, threads, 0);
  if (e != cudaSuccess) return e;
  out[0] = r, out[1] = a.numRegs, out[2] = static_cast<int32_t>(a.sharedSizeBytes);
  out[3] = threads;
  return cudaSuccess;
}
}  // namespace

cudaError_t hw_kernel_occupancy(int32_t index, int32_t* out, int32_t* binary, int32_t* ptx) {
  switch (index) {
    case 0: return plain_occupancy(hw_pack_kernel<kPackU>, kPackThreads, out, binary, ptx);
    case 1: return plain_occupancy(hw_pack_rows_kernel<false>, kPackThreads, out, binary, ptx);
    case 2 + kHw128x128: case 2 + kHw64x128: case 2 + kHw64x64: {
      // Without the Sm90 family (sm90_here) only the Sm80 64x64 tile runs (hw_tile_rule): every
      // tile reports its row (the Sm90 128-row tiles need more shared memory than sm_8x / sm_12x have).
      const int32_t tile = index - 2;
      DevInfo di;
      if (!dev_info(&di)) return cudaErrorInvalidDevice;
      if (!sm90_here(di)) return hw_own_sm80_occupancy(out, binary, ptx);
      return hw_own_sm90_occupancy(tile, out, binary, ptx);
    }
    default: return cudaErrorInvalidValue;
  }
}

imd_status_t hwgemm_beta(const HwGemmCall& c, cudaStream_t stream) {
  const int64_t total = c.b * c.m * c.n;
  if (total == 0) return IMD_STATUS_SUCCESS;
  const int64_t blocks = ceil_div(total, 256);
  const unsigned grid = static_cast<unsigned>(blocks < 65535 * 8 ? blocks : 65535 * 8);
  hw_beta_kernel<<<grid, 256, 0, stream>>>(c.C, c.m, c.n, c.b, c.ldc, c.c_j_contig, c.c_bstride,
                                           c.beta);
  return cudaPeekAtLastError() == cudaSuccess ? IMD_STATUS_SUCCESS : IMD_STATUS_CUDA_ERROR;
}

imd_status_t hwgemm_enqueue(const HwGemmCall& call, cudaStream_t stream) {
  if (call.b == 0 || call.m == 0 || call.n == 0) return IMD_STATUS_SUCCESS;
  DevInfo di;
  if (!dev_info(&di)) return IMD_STATUS_CUDA_ERROR;
  const bool sm90 = sm90_here(di);
  if (!sm90 && di.major < 8) return IMD_STATUS_NOT_SUPPORTED;
  HwNorm c{call.m, call.n, call.k, call.b, call.A, call.B, call.C, call.ldc, call.c_bstride,
           call.alpha, call.beta, call.tile};
  if (!call.c_j_contig) {  // C^T = B^T A^T: row-major C^T, same K order
    std::swap(c.m, c.n);
    std::swap(c.A, c.B);
  }
  if (c.tile < 0) c.tile = hw_tile_rule(c.m, c.n, c.b, sm90, di.sms);
  if (!sm90 && c.tile != kHw64x64) return IMD_STATUS_INVALID_VALUE;
  const int64_t r = call.narrow >= 0 ? call.narrow : hw_narrow_rule(c.m, c.n, c.b, c.tile, di.sms);
  if (!hw_narrow_ok(c.n, r)) return IMD_STATUS_INVALID_VALUE;
  const auto run = [&](const HwNorm& x) { return sm90 ? hw_sm90_run(x, stream) : hw_sm80_run(x, stream); };
  if (r == 0) return run(c);
  // §6i.7: columns [0, n - r) with the plan's tile, then [n - r, n) with 64x64 (disjoint columns,
  // the same K order: the same bits)
  HwNorm w = c;
  w.n = c.n - r;
  if (const imd_status_t st = run(w); st != IMD_STATUS_SUCCESS) return st;
  w.n = r, w.tile = kHw64x64;
  w.B.base += (c.n - r) * (c.B.k_contig ? c.B.ld : 1);
  w.C += c.n - r;
  return run(w);
}

int64_t& hw_route_kmin() {
  static int64_t v = kHwRouteKmin;
  return v;
}
int& hw_own_override() {
  static int v = 0;
  return v;
}
bool& hw_own_vec2() {
  static bool v = true;
  return v;
}
bool& hw_k8() {
  static bool v = true;
  return v;
}
bool& hw_k8_ps() {
  static bool v = false;
  return v;
}
bool& hw_pack_pipe() {
  static bool v = false;
  return v;
}

imd_status_t hwgemm_pack(const HwPackCall& c, cudaStream_t stream) {
  const int64_t total = c.b * c.rows * c.k_hat;
  if (total == 0) return IMD_STATUS_SUCCESS;
  constexpr int64_t kMaxGrid = 65535 * 8;
  if (hw_pack_tiled(c.along_rows, c.radix, c.b, c.rows)) {
    HwPackTiled a{};
    a.c = c;
    a.Q = c.b * c.rows / c.radix;  // radix is a prefix product of b * rows
    const HwPackTile tile = hw_pack_tile(a.Q, c.k_hat);
    a.lg_tq = tile.lg_q, a.lg_th = tile.lg_h;
    a.q_tiles = ceil_div(a.Q, int64_t{1} << a.lg_tq);
    a.h_tiles = ceil_div(c.k_hat, int64_t{1} << a.lg_th);
    a.per_block = 4;  // of 1, 4, 8 and 32 the best on H100 and H200; more leave the SMs uneven
    a.groups = ceil_div(a.h_tiles, a.per_block);
    a.dq = c.radix * c.k_hat;
    const int64_t units = c.radix * a.q_tiles * a.groups;
    const unsigned grid = static_cast<unsigned>(units < kMaxGrid ? units : kMaxGrid);
    if (hw_pack_pipe())
      hw_pack_rows_kernel<true><<<grid, kPackThreads, 0, stream>>>(a);
    else
      hw_pack_rows_kernel<false><<<grid, kPackThreads, 0, stream>>>(a);
    return cudaPeekAtLastError() == cudaSuccess ? IMD_STATUS_SUCCESS : IMD_STATUS_CUDA_ERROR;
  }
  DevInfo di;
  if (!dev_info(&di)) return IMD_STATUS_CUDA_ERROR;
  HwPackLinear a{};
  a.c = c;
  a.total = total;
  const int64_t carry = kPackThreads / c.k_hat;
  a.step_h = static_cast<uint32_t>(kPackThreads % c.k_hat);
  a.step_r = static_cast<uint32_t>(carry % c.rows), a.step_l = carry / c.rows;
  a.iters = 1;
  const int64_t blocks = ceil_div(total, kPackThreads);  // with one element per thread
  if (blocks <= int64_t{8} * di.sms) {
    hw_pack_kernel<1><<<static_cast<unsigned>(blocks), kPackThreads, 0, stream>>>(a);
    return cudaPeekAtLastError() == cudaSuccess ? IMD_STATUS_SUCCESS : IMD_STATUS_CUDA_ERROR;
  }
  // Longer blocks share the divisions among more elements; 16 blocks per SM keep the SMs even.
  const int64_t passes = ceil_div(total, int64_t{kPackU} * kPackThreads);
  a.iters = passes / (int64_t{16} * di.sms);
  a.iters = a.iters < 1 ? 1 : a.iters > 8 ? 8 : a.iters;
  if (ceil_div(passes, a.iters) > kMaxGrid) a.iters = ceil_div(passes, kMaxGrid);
  hw_pack_kernel<kPackU><<<static_cast<unsigned>(ceil_div(passes, a.iters)), kPackThreads, 0,
                           stream>>>(a);
  return cudaPeekAtLastError() == cudaSuccess ? IMD_STATUS_SUCCESS : IMD_STATUS_CUDA_ERROR;
}

imd_status_t hwgemm_copy_c(const HwCopyCall& c, cudaStream_t stream) {
  if (c.g == 0 || c.m == 0 || c.n == 0) return IMD_STATUS_SUCCESS;
  const int64_t blocks = (c.g + 15) / 16 * ((c.n + 31) / 32);  // g <= 65520, n < 2^31: fits
  if (blocks > INT32_MAX) return IMD_STATUS_INVALID_VALUE;
  // grid.y over the rows (4 per step): about 8192 blocks in all (several waves), at most 65535
  const int64_t rows = std::min<int64_t>({(c.m + kCopyRows - 1) / kCopyRows, (8192 + blocks - 1) / blocks, 65535});
  const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(rows));
  hw_copy_c_kernel<<<grid, 256, 0, stream>>>(c);
  return cudaPeekAtLastError() == cudaSuccess ? IMD_STATUS_SUCCESS : IMD_STATUS_CUDA_ERROR;
}

imd_status_t hwgemm_own_enqueue(const HwOwnCall& call, cudaStream_t stream) {
  if (call.b == 0 || call.m == 0 || call.n == 0) return IMD_STATUS_SUCCESS;
  DevInfo di;
  if (!dev_info(&di)) return IMD_STATUS_CUDA_ERROR;
  const bool sm90 = sm90_here(di);
  if (!sm90 && di.major < 8) return IMD_STATUS_NOT_SUPPORTED;
  HwOwnCall c = call;
  if (c.tile < 0) c.tile = hw_tile_rule(c.m, c.n, c.b, sm90, di.sms);
  if (!sm90 && c.tile != kHw64x64) return IMD_STATUS_INVALID_VALUE;
  const int64_t r = c.narrow >= 0 ? c.narrow : hw_narrow_rule(c.m, c.n, c.b, c.tile, di.sms);
  if (c.j_begin != 0 || !hw_narrow_ok(c.n, r)) return IMD_STATUS_INVALID_VALUE;
  const auto run = [&](const HwOwnCall& x) {
    return sm90 ? hw_own_sm90_run(x, stream) : hw_own_sm80_run(x, stream);
  };
  if (r == 0) return run(c);
  // §6i.7: as hwgemm_enqueue; the own kernel takes the column range [j_begin, n) itself
  HwOwnCall w = c;
  w.n = c.n - r;
  if (const imd_status_t st = run(w); st != IMD_STATUS_SUCCESS) return st;
  w.n = c.n, w.j_begin = c.n - r, w.tile = kHw64x64;
  return run(w);
}

}  // namespace imd::detail
