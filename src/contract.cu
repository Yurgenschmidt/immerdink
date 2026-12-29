// K0-K5 and the DIRECT kernel (DESIGN §3, §4). One stream, in order:
//   K0 vec    kernel: the scatter vectors -> ws.vec from the plan's fused-mode descriptor
//             (a kernel argument); skipped with IMD_VEC_RESIDENT (the plan's device copy)
//   K1 scale  A rows, B cols: non-finite flags and shifts sigma / tau (int16)
//   per residue group G:  K2 / K3 pack A, B -> int8 residues;  K4 GEMMs (gemm_k4.cu)
//   K5 crt    per (lambda, i, j): flagged ? native fma dot : exact CRT, one rounding; alpha/beta
//   k5_nan    only with a packed operand: NaN where K5 lacked the FP64 data (DESIGN §6b.12)
// Fused variants (chosen at plan time, analysis.hpp): KF (v1.4, k_hat <= 1024) = K0 + K1 +
// group 1's packs in one launch; KL (v1.6, per operand, k_hat > 1024) = K1 + group 1's pack
// of that operand in one launch (one DRAM read of the operand instead of two).
// alpha = 0 or k = 0: only K0 and K5 in beta-only mode. DIRECT path (mode DIRECT or K-empty):
// K0 + the native kernel. Every operand access goes through the int64 additive scatter
// vectors off = v_bat[lambda] + v_row[i] + v_k[h], so arbitrary strides work.
//
// K2/K3 gather through a shared-memory tile, coalesced along the operand's smallest-|stride|
// mode, and write K-contiguous 16-byte vectors; residues by byte weights (dp4a). K1 reads
// over the same row tiles when the pack reads along rows, else one block per row. K5 takes
// 4 consecutive j-bar per thread; when C's fastest label is a batch label it stages a
// lambda x j-bar tile in shared memory and writes C lambda-fastest. Every launch choice
// here (tile shapes, grids, thread mappings) leaves the results bitwise unchanged.
// M4 measurements and the remaining gaps: docs/NOTES-M4.md.
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include <cuda_runtime.h>

#include "device/constants.cuh"
#include "host/analysis.hpp"  // kFusedKHatMax
#include "host/seq_config.hpp"
#include "hwgemm.hpp"
#include "permute.hpp"
#include "kernels/numerics.cuh"
#include "kernels/pack_emitter.cuh"
#include "kernels/to_pack.cuh"
#include "plan.hpp"
#include "profile.hpp"

namespace imd::detail {
namespace {

using imd::device::c_tables;
using namespace imd::kernels;

constexpr int kThreads = kLaunchThreads;            // host/analysis.hpp (shared launch rules)

// v1.10: host/analysis.hpp launch_blocks is the one rule (the performance model uses it too).
unsigned blocks_for(int64_t work, int per_block = kThreads) {
  return static_cast<unsigned>(launch_blocks(work, per_block));
}

// q = a / b, r = a % b for a >= 0, b > 0: 32-bit division when both fit (the common case;
// a 64-bit division is a ~70-instruction subroutine, a 32-bit one ~20 instructions).
__device__ __forceinline__ void divmod(int64_t a, int64_t b, int64_t* q, int64_t* r) {
  if (((static_cast<uint64_t>(a) | static_cast<uint64_t>(b)) >> 32) == 0) {
    const uint32_t q32 = static_cast<uint32_t>(a) / static_cast<uint32_t>(b);
    *q = q32;
    *r = a - int64_t{q32} * b;
  } else {
    *q = a / b;
    *r = a - *q * b;
  }
}

// A strided operand seen as `rows` vectors of length k per batch:
// element (lambda, r, h) at X[v_bat[lambda] + v_row[r] + v_k[h]].
struct Operand {
  const double* X;
  const int64_t* v_bat;
  const int64_t* v_row;
  const int64_t* v_k;
  int64_t rows;
};

// ---- K1: §3.1 non-finite flags and §3.2 exact-integer shifts --------------------------

struct ScaleArgs {
  Operand op;
  int64_t b, k;
  int16_t* sigma;  // [lambda][rows]
  uint8_t* flag;   // [lambda][rows]
  uint64_t rhs[4];
  int rhs_bits, lhs_shift;
  int reverse;  // k1_scale: pass 2 walks each row backwards (launch choice, launch_k1)
};

__device__ __forceinline__ u128 shfl_down_u128(u128 v, int d) {
  const auto lo = __shfl_down_sync(0xffffffffu, static_cast<unsigned long long>(v), d);
  const auto hi = __shfl_down_sync(0xffffffffu, static_cast<unsigned long long>(v >> 64), d);
  return (static_cast<u128>(hi) << 64) | lo;
}

// Reductions over a full warp: all 32 lanes call them and every lane gets the result. The toolkit has the
// one-instruction form from sm_80 on (crt/sm_80_rt.h, the same condition); below it (the test build, DESIGN
// §6h.7) five xor shuffles, as in the KF / KL kernels.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
__device__ __forceinline__ int warp_max(int v) {
  for (int d = 16; d > 0; d /= 2) v = max(v, __shfl_xor_sync(0xffffffffu, v, d));
  return v;
}
__device__ __forceinline__ int warp_min(int v) {
  for (int d = 16; d > 0; d /= 2) v = min(v, __shfl_xor_sync(0xffffffffu, v, d));
  return v;
}
__device__ __forceinline__ unsigned warp_or(unsigned v) {
  for (int d = 16; d > 0; d /= 2) v |= __shfl_xor_sync(0xffffffffu, v, d);
  return v;
}
#else
__device__ __forceinline__ int warp_max(int v) { return __reduce_max_sync(0xffffffffu, v); }
__device__ __forceinline__ int warp_min(int v) { return __reduce_min_sync(0xffffffffu, v); }
__device__ __forceinline__ unsigned warp_or(unsigned v) { return __reduce_or_sync(0xffffffffu, v); }
#endif

// One block of T threads per row (T = 1024 for long or few rows: more loads in flight per
// row while few rows are resident, so the second pass re-reads from L2).
template <int T>
__global__ void __launch_bounds__(T) k1_scale(ScaleArgs a) {
  constexpr int kW = T / 32;
  __shared__ int s_max[kW];
  __shared__ int s_flag[kW];
  __shared__ u128 s_sum[kW];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int64_t total = a.b * a.op.rows;
  for (int64_t r = blockIdx.x; r < total; r += gridDim.x) {
    const int64_t lam = r / a.op.rows, i = r % a.op.rows;
    const double* X = a.op.X + (a.op.v_bat[lam] + a.op.v_row[i]);
    // pass 1: flag and gamma = max ilogb over finite nonzero entries
    int gmax = INT_MIN, flag = 0;
#pragma unroll 4
    for (int64_t h = threadIdx.x; h < a.k; h += blockDim.x) {
      const uint64_t bits = to_bits(X[a.op.v_k[h]]);
      if (non_finite(bits)) flag = 1;
      else if (finite_nonzero(bits)) gmax = max(gmax, ilogb_bits(bits));
    }
    gmax = warp_max(gmax);
    flag = warp_or(static_cast<unsigned>(flag));
    if (lane == 0) {
      s_max[warp] = gmax;
      s_flag[warp] = flag;
    }
    __syncthreads();
    gmax = INT_MIN;
    flag = 0;
    for (int w = 0; w < kW; ++w) {
      gmax = max(gmax, s_max[w]);
      flag |= s_flag[w];
    }
    // pass 2: S = sum ceil(m_h^2 2^(2(e_h - gamma) + F)), exact (order-independent).
    // A3: with a.reverse (rows in flight larger than the L2 budget, launch_k1), backwards
    // along the row, so the part pass 1 read last (the part most likely still in L2) is
    // re-read first; S is an exact u128 sum, so the order does not change it.
    u128 S = 0;
    if (gmax != INT_MIN && a.reverse) {
      if (static_cast<int64_t>(threadIdx.x) < a.k) {
        const int64_t steps = (a.k - 1 - threadIdx.x) / blockDim.x;  // this thread's last h
#pragma unroll 4
        for (int64_t h = threadIdx.x + steps * blockDim.x; h >= 0; h -= blockDim.x) {
          const uint64_t bits = to_bits(X[a.op.v_k[h]]);
          if (finite_nonzero(bits)) S += square_term_n(bits, gmax);
        }
      }
    } else if (gmax != INT_MIN) {
#pragma unroll 4
      for (int64_t h = threadIdx.x; h < a.k; h += blockDim.x) {
        const uint64_t bits = to_bits(X[a.op.v_k[h]]);
        if (finite_nonzero(bits)) S += square_term_n(bits, gmax);
      }
    }
    if (gmax != INT_MIN) {
      for (int d = 16; d > 0; d /= 2) S += shfl_down_u128(S, d);
      if (lane == 0) s_sum[warp] = S;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int sigma = 0;  // zero row (all entries zero or non-finite): sigma := 0
      if (gmax != INT_MIN) {
        u128 tot = 0;
        for (int w = 0; w < kW; ++w) tot += s_sum[w];
        sigma = largest_u(tot, a.lhs_shift, a.rhs, a.rhs_bits) - gmax;
      }
      a.sigma[r] = static_cast<int16_t>(sigma);  // range certified (cert_shift_range)
      a.flag[r] = static_cast<uint8_t>(flag);
    }
    __syncthreads();  // shared arrays are reused by the next row
  }
}

// ---- K2 / K3: gather, §3.3 quantization and §3.4 residues -------------------------------
//
// A tiled gather-transpose (TBLIS style). The operand's rows are enumerated as
// rho = r + rows * lambda (index_map.hpp pack_pivot); a tile is th rows
// rho = lo + radix * d, d in [d0, d0 + th), by tk = 4096 / th consecutive k-bar.
//   1. row info: the gather base v_bat[lambda] + v_row[r], sigma, the output row; v_k[h];
//   2. read: raw binary64 bits into shared memory. A warp reads along d (along_rows: X's
//      smallest-|stride| mode is the row / batch mode at `radix`) or along k-bar, so global
//      reads are coalesced along that mode whichever axis of X is fastest;
//   3. write: each thread converts 16 consecutive k-bar of one row and stores them as one
//      16-byte vector per modulus of the group, K-contiguous; h in [k, k_hat) is zero.
// Tile shape: th = 64 when reading along k-bar; along rows th = the power of two >= D (the
// number of rows along the pivot), clamped to [8, 64], so a short pivot mode (e.g. a
// stride-1 batch label of extent 16) does not leave most tile rows empty (NOTES-M2M3 #6):
// the tile is wider in k-bar instead. Shared memory holds row dl, k-bar hl at
// dl * pitch + hl + hl / 16 (one pad word per 16: the 16-wide conversion reads of a warp
// hit distinct banks; pitch is odd, so the along-d reads do too).
// The tile is generic in what it emits: `PackEmitterT` converts 16 values for one modulus
// (an Ozaki-I slice mode would emit slices here and reuse the gather unchanged).
// B rows n..n_hat-1 (zero) are written by k23_zero_rows.

constexpr int kTileElems = 4096;  // th * tk; kTileElems / 16 == kThreads
static_assert(kTileElems == 1 << kPackTileLgElems, "host/analysis.hpp pack tile");
constexpr int kTileRowsMax = 64, kTileRowsMin = 8;
constexpr int kTileKMax = kTileElems / kTileRowsMin;  // 512
constexpr int kVec = 16;          // int8 per 16-byte store
constexpr int kTileSmem = kTileElems + kTileElems / kVec + kTileRowsMax;  // padded words
static_assert(kTileElems / kVec == kThreads, "one 16-byte chunk per thread");

// log2 of the pack tile height (see above): host/analysis.hpp pack_tile_lg_rows (v1.10: shared
// with the performance model, as pack_launch).

// K1 over the pack's row tiles (NOTES-M2M3 #5), used when the pack reads along rows (the
// operand's smallest-|stride| mode is a row / batch mode, so reading one row along k-bar
// would be strided). A block takes th rows rho = lo + radix * d, d in [d0, d0 + th), over
// all of k-bar (the pack's row enumeration; th = 8 here, see the launch); thread tid always
// works on row dl = tid mod th, so a warp reads th rows side by side (coalesced along the
// pivot) and 32 / th consecutive k-bar. Same two passes
// and the same exact integers as k1_scale: gamma (and the flag) per row, then S per row;
// the per-thread partial results are combined in shared memory (max, or, u128 sum: exact
// and order-independent).
template <int T>
__global__ void __launch_bounds__(T) k1_tiled(ScaleArgs a, int64_t radix, int lg_th) {
  __shared__ int s_max[T];
  __shared__ int s_flag[T];
  __shared__ u128 s_sum[T];
  __shared__ int64_t s_base[kTileRowsMax];
  __shared__ bool s_valid[kTileRowsMax];
  __shared__ int s_gamma[kTileRowsMax];
  __shared__ int s_rflag[kTileRowsMax];
  const int tid = threadIdx.x, th = 1 << lg_th, dl = tid & (th - 1);
  const int h_first = tid >> lg_th, h_step = T >> lg_th, per_row = T >> lg_th;
  const int64_t rows = a.op.rows, D = a.b * rows / radix, n_d = (D + th - 1) >> lg_th;
  const int64_t tiles = radix * n_d;
  for (int64_t t = blockIdx.x; t < tiles; t += gridDim.x) {
    const int64_t dt = t % n_d, lo = t / n_d;
    if (tid < th) {
      const int64_t d = (dt << lg_th) + tid;
      s_valid[tid] = d < D;
      if (d < D) {
        const int64_t rho = lo + radix * d, lam = rho / rows, r = rho % rows;
        s_base[tid] = a.op.v_bat[lam] + a.op.v_row[r];
      }
    }
    __syncthreads();
    const bool valid = s_valid[dl];
    const double* X = a.op.X + (valid ? s_base[dl] : 0);
    // pass 1: flag and gamma
    int gmax = INT_MIN, flag = 0;
    if (valid) {
#pragma unroll 4
      for (int64_t h = h_first; h < a.k; h += h_step) {
        const uint64_t bits = to_bits(X[a.op.v_k[h]]);
        if (non_finite(bits)) flag = 1;
        else if (finite_nonzero(bits)) gmax = max(gmax, ilogb_bits(bits));
      }
    }
    s_max[tid] = gmax;
    s_flag[tid] = flag;
    __syncthreads();
    if (tid < th) {
      int g = INT_MIN, f = 0;
      for (int u = 0; u < per_row; ++u) {
        g = max(g, s_max[tid + (u << lg_th)]);
        f |= s_flag[tid + (u << lg_th)];
      }
      s_gamma[tid] = g;
      s_rflag[tid] = f;
    }
    __syncthreads();
    // pass 2: S
    gmax = s_gamma[dl];
    u128 S = 0;
    if (valid && gmax != INT_MIN) {
#pragma unroll 4
      for (int64_t h = h_first; h < a.k; h += h_step) {
        const uint64_t bits = to_bits(X[a.op.v_k[h]]);
        if (finite_nonzero(bits)) S += square_term_n(bits, gmax);
      }
    }
    s_sum[tid] = S;
    __syncthreads();
    if (tid < th && s_valid[tid]) {
      const int64_t rho = lo + radix * ((dt << lg_th) + tid);
      const int g = s_gamma[tid];
      int sigma = 0;  // zero row: sigma := 0
      if (g != INT_MIN) {
        u128 tot = 0;
        for (int u = 0; u < per_row; ++u) tot += s_sum[tid + (u << lg_th)];
        sigma = largest_u(tot, a.lhs_shift, a.rhs, a.rhs_bits) - g;
      }
      a.sigma[rho] = static_cast<int16_t>(sigma);
      a.flag[rho] = static_cast<uint8_t>(s_rflag[tid]);
    }
    __syncthreads();  // shared arrays are reused by the next tile
  }
}

// Blocks for a two-pass kernel whose blocks each re-read `bytes_per_block`: enough to fill
// the GPU, but few enough that the rows in flight (about 40 MB) stay in the 72 MB L2 for
// the second pass. `sms` is the plan's SM count (read at plan creation).
// When the grid is capped (fewer blocks than work items) and the blocks will be 1024 threads
// wide (fewer than 2 per SM: one resident per SM), the cap is rounded down to a multiple of
// the SM count: a grid-strided block runs until all its rows are done, so the blocks beyond
// the first wave would start only when a resident block finishes all its rows, nearly
// doubling the time (A4: r_bigk, 2048 rows of 256 KB, had 160 blocks on 128 SMs).
// L2 budget for K1's rows in flight (about the 72 MB L2 less what the rest of the GPU keeps
// there), so that pass 2 re-reads from L2 (launch_k1, A3): the two-blocks-per-SM long-row
// variant only while 2 x SMs rows fit (r_bigk's 256 x 256 KB do, r_mm's 256 x 400 KB do not);
// beyond it, one 1024-thread block per SM walks pass 2 backwards.
// Issue 21: both budgets are fractions of the card's L2 (host/analysis.hpp k1_l2_budget_bytes, k1_l2_fit_bytes: the old constants on the 4090).
unsigned k1_blocks(int64_t work_items, double bytes_per_block, int sms, int64_t l2_bytes) {
  const double fit = imd::detail::k1_l2_fit_bytes(l2_bytes) / std::max(1.0, bytes_per_block);
  int64_t cap = std::max<int64_t>(sms, static_cast<int64_t>(fit));
  if (work_items > cap && cap < 2 * int64_t{sms}) cap = cap / sms * sms;
  return blocks_for(std::min(work_items, cap), 1);
}

struct PackArgs {
  Operand op;
  int64_t rows_pad, b, k, k_hat;  // rows_pad = m (A) or n_hat (B)
  int64_t k_store;                // k-bar < k_store are stored: k_hat (pad_mutation: test only)
  const int16_t* sigma;           // [lambda][rows] = [rho]
  int g0, gsize;
  bool trunc;
  int8_t* R;          // [s][lambda][rows_pad][k_hat]
  int64_t radix;      // rho = lo + radix * d
  bool along_rows;    // read phase: warp lanes along d (else along k-bar)
  int lg_th;          // tile height th = 2^lg_th rows, tk = kTileElems / th k-bar
};

// Issue 21 (host/seq_config.hpp): the instruction-sequence set of a launch (the plan's, or the hooks' override)
// and the pack kernels' template value S for it. f(std::integral_constant<int, S>{}) launches the instance.
inline int seq_bits(const ExecPlan& p) {
  return seq_effective(p.seq, seq_override().load(std::memory_order_relaxed));
}
template <int W, class F>
void with_pack_seq(const ExecPlan& p, F&& f) {
  switch (seq_pack_s(seq_bits(p), W)) {
    case 0: f(std::integral_constant<int, 0>{}); break;
    case 1: f(std::integral_constant<int, 1>{}); break;
    case 3:
      if constexpr (W == 2 && (kSeqSupported & kSeqQuant) != 0) f(std::integral_constant<int, 3>{});
      else f(std::integral_constant<int, 1>{});
      break;
    // O1 (issue 21, task 17): seq_pack_s gives 5 / 7 at W = 2 only
    case 5:
      if constexpr (W == 2 && (kSeqSupported & kSeqOffset) != 0) f(std::integral_constant<int, 5>{});
      else f(std::integral_constant<int, 1>{});
      break;
    case 7:
      if constexpr (W == 2 && (kSeqSupported & kSeqOffset) != 0 && (kSeqSupported & kSeqQuant) != 0) f(std::integral_constant<int, 7>{});
      else f(std::integral_constant<int, 1>{});
      break;
    // FQ (issue 21, task 18): seq_pack_s gives 13 / 15 at W = 2 only (FQ needs O1)
    case 13:
      if constexpr (W == 2 && (kSeqSupported & kSeqFloatQ) != 0) f(std::integral_constant<int, 13>{});
      else f(std::integral_constant<int, 1>{});
      break;
    case 15:
      if constexpr (W == 2 && (kSeqSupported & kSeqFloatQ) != 0 && (kSeqSupported & kSeqQuant) != 0) f(std::integral_constant<int, 15>{});
      else f(std::integral_constant<int, 1>{});
      break;
    default: f(std::integral_constant<int, 1>{});  // seq_pack_s gives 0, 1, 3, 5, 7, 13, 15 only (test_seq_table); never a set nobody asked for
  }
}

// §3.3 + §3.4 for one row's E consecutive k-bar: quantize once, then residues per modulus:
// PackEmitterT<E, W> (kernels/pack_emitter.cuh, v1.14 §3.4.1: |a'| as W = pack_words(N) u32
// words, branch-free). Every pack kernel is instantiated for W = 2 and 3; the launch picks W
// from the plan's N.

// k23_pack's body, shared by the kernels below. The baseline kernel keeps its original launch bounds; the E1 W = 2 instance is
// held to 4 resident CTAs (64 registers) like the baseline, because left alone it takes 80 registers and so 3 CTAs per SM
// (E1 + Q1: 94 registers, 2 CTAs; capping that one spills 128 B, so it is not capped; docs/NOTES-21.md).
template <int W, int Seq>  // v1.14 §3.4.1: pack_words(N); Seq: the instruction-sequence set (kernels/pack_emitter.cuh)
__device__ __forceinline__ void k23_pack_body(PackArgs a) {
  __shared__ uint64_t tile[kTileSmem];
  __shared__ int64_t s_base[kTileRowsMax];  // v_bat[lambda] + v_row[r]
  __shared__ int64_t s_out[kTileRowsMax];   // (lambda rows_pad + r) k_hat
  __shared__ int s_sigma[kTileRowsMax];
  __shared__ bool s_valid[kTileRowsMax];
  __shared__ int64_t s_vk[kTileKMax];
  const int tid = threadIdx.x;
  const int lg_th = a.lg_th, th = 1 << lg_th, lg_tk = 12 - lg_th, tk = 1 << lg_tk;
  const int pitch = tk + tk / kVec + 1;
  const int64_t rows = a.op.rows, D = a.b * rows / a.radix;
  const int64_t n_d = (D + th - 1) >> lg_th, n_h = (a.k_hat + tk - 1) >> lg_tk;
  const int64_t tiles = a.radix * n_d * n_h, plane = a.b * a.rows_pad * a.k_hat;
  for (int64_t t = blockIdx.x; t < tiles; t += gridDim.x) {
    const int64_t ht = t % n_h, rest = t / n_h, dt = rest % n_d, lo = rest / n_d;
    const int64_t h0 = ht << lg_tk, d0 = dt << lg_th;
    // 1. row and column info
    if (tid < th) {
      const int64_t d = d0 + tid;
      const bool valid = d < D;
      s_valid[tid] = valid;
      if (valid) {
        const int64_t rho = lo + a.radix * d, lam = rho / rows, r = rho % rows;
        s_base[tid] = a.op.v_bat[lam] + a.op.v_row[r];
        s_out[tid] = (lam * a.rows_pad + r) * a.k_hat;
        s_sigma[tid] = a.sigma[rho];
      }
    }
    for (int hl = tid; hl < tk; hl += kThreads) {
      const int64_t h = h0 + hl;
      s_vk[hl] = h < a.k ? a.op.v_k[h] : 0;
    }
    __syncthreads();
    // 2. coalesced read into shared memory (zero outside the operand)
    const int64_t h_end = a.k - h0;  // valid k-bar in this tile: hl < h_end
#pragma unroll 4
    for (int it = 0; it < kTileElems / kThreads; ++it) {
      const int q = tid + it * kThreads;
      const int dl = a.along_rows ? (q & (th - 1)) : (q >> lg_tk);
      const int hl = a.along_rows ? (q >> lg_th) : (q & (tk - 1));
      tile[dl * pitch + hl + hl / kVec] =
          s_valid[dl] && hl < h_end ? to_bits(a.op.X[s_base[dl] + s_vk[hl]]) : 0;
    }
    __syncthreads();
    // 3. convert and store 16 K-contiguous int8 per modulus
    const int dl = tid >> (lg_tk - 4), hl = (tid & ((tk >> 4) - 1)) * kVec;
    if (s_valid[dl] && h0 + hl < a.k_store) {  // k_store = k_hat, a multiple of 16
      uint64_t bits[kVec];
      const uint64_t* src = tile + dl * pitch + hl + hl / kVec;
#pragma unroll
      for (int e = 0; e < kVec; ++e) bits[e] = src[e];
      PackEmitterT<kVec, W, Seq> em;
      em.load(bits, s_sigma[dl], a.trunc);
      int8_t* dst = a.R + s_out[dl] + h0 + hl;
      // Block row y of the grid emits the slots [y gsize / ny, (y + 1) gsize / ny): a small
      // operand is spread over more blocks (each re-reads its tile; same values).
      const int s_lo = int(blockIdx.y) * a.gsize / int(gridDim.y);
      const int s_hi = (int(blockIdx.y) + 1) * a.gsize / int(gridDim.y);
      store_slots(em, a.g0, s_lo, s_hi, dst, plane);
    }
    __syncthreads();  // shared arrays are reused by the next tile
  }
}

template <int W, int Seq = 0>
__global__ void __launch_bounds__(kThreads) k23_pack(PackArgs a) {
  k23_pack_body<W, Seq>(a);
}
template <int W, int Seq>
__global__ void __launch_bounds__(kThreads, 4) k23_pack_cap(PackArgs a) {
  k23_pack_body<W, Seq>(a);
}

// gridDim.y of a pack launch: with fewer tiles than 2 per SM, split the group's moduli over
// up to gsize block rows so that about 2 blocks per SM run (a launch choice only).
// (host/analysis.hpp pack_moduli_parts: the one rule, also used by the performance model.)
inline unsigned pack_split(int64_t tiles, int gsize, int sms) {
  return static_cast<unsigned>(pack_moduli_parts(tiles, gsize, sms));
}

// Zero rows [rows, rows_pad) of every (slot, lambda): the n_hat padding of RB.
__global__ void __launch_bounds__(kThreads) k23_zero_rows(int8_t* R, int64_t rows,
                                                          int64_t rows_pad, int64_t b,
                                                          int64_t k_hat, int gsize) {
  const int64_t pad_vecs = (rows_pad - rows) * k_hat / kVec;  // per (slot, lambda)
  const int64_t total = int64_t{gsize} * b * pad_vecs;
  for (int64_t idx = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; idx < total;
       idx += int64_t{gridDim.x} * blockDim.x) {
    const int64_t v = idx % pad_vecs, sl = idx / pad_vecs;  // sl = s * b + lambda
    *reinterpret_cast<uint4*>(R + (sl * rows_pad + rows) * k_hat + v * kVec) =
        make_uint4(0, 0, 0, 0);
  }
}

// ---- K5 and DIRECT: §3.6 CRT, §3.7 output -----------------------------------------------

struct OutArgs {
  const double* A;
  const double* B;
  double* C;
  const int64_t *a_row, *a_k, *a_bat, *b_k, *b_col, *b_bat, *c_row, *c_col, *c_bat;
  int64_t m, n, k, b, n_hat;
  const int16_t* sA;
  const int16_t* sB;
  const uint8_t* fA;
  const uint8_t* fB;
  const uint8_t* W;  // [l][lambda][m][n_hat]
  int N;
  double alpha, beta;
};

// §3.7 native path: acc = +0; acc = fma(a_h, b_h, acc) in canonical k-bar order.
__device__ __forceinline__ double native_dot(const OutArgs& a, int64_t lam, int64_t i, int64_t j) {
  const double* A = a.A + (a.a_bat[lam] + a.a_row[i]);
  const double* B = a.B + (a.b_bat[lam] + a.b_col[j]);
  double acc = 0.0;
  for (int64_t h = 0; h < a.k; ++h) acc = __fma_rn(A[a.a_k[h]], B[a.b_k[h]], acc);
  return acc;
}

// §3.7 scaling: E = alpha == 1 ? D : RN(alpha D); C = beta == 0 ? E : fma(beta, C, E).
__device__ __forceinline__ void store_out(const OutArgs& a, int64_t off, double D) {
  const double E = a.alpha == 1.0 ? D : __dmul_rn(a.alpha, D);
  a.C[off] = a.beta == 0.0 ? E : __fma_rn(a.beta, a.C[off], E);  // C not read when beta = 0
}

// Largest N whose CRT word has L limbs (DESIGN §2 L_w), checked against the table.
constexpr int k5_max_n(int L) { return L == 1 ? 3 : L == 2 ? 7 : L == 3 ? 12 : L == 4 ? 16 : 20; }
constexpr bool k5_max_n_ok() {
  for (int N = imd::constants::kNMin; N <= imd::constants::kNMax; ++N)
    if (N > k5_max_n(imd::constants::kTables.L32[N])) return false;
  return true;
}
static_assert(k5_max_n_ok(), "k5_max_n must cover every N of its limb count");

// ---- K5, one kernel per N (A5, docs/NOTES-A5.md §2) ---------------------------------------
// The §3.6 running CRT (numerics.cuh crt_step) with N a template parameter: the plane loop,
// the plane addresses and every constant of a step (p_l, qs_l, the 32-bit magic, M_l, P, H)
// are compile-time, so a step is its arithmetic only (no runtime-indexed constant loads, no
// per-step branches on l < N or p = 256, no predicated addresses for unused planes). Until
// A5 one kernel per limb count L took N as an argument (780 instructions per output at N = 8
// against ~120 for the steps themselves). Same integers in the same order as crt_step /
// crt_finish / round_scaled: bit-identical.
template <int N, int L, int l>
__device__ __forceinline__ void crt_step_n(uint32_t (&x)[L], uint32_t Wl) {
  constexpr uint32_t p = imd::constants::kTables.moduli[l];
  constexpr uint32_t q = imd::constants::kTables.qs[N][l];   // of the stored byte W_l = v 2^-32 mod p_l (§3.5)
  constexpr uint32_t m32 = imd::device::kMagic32.m[l];
  const uint32_t y = imd::device::mod_p_small32(q * Wl, p, m32);
  uint32_t M[L], P[L];  // constant-bank operands: every index is compile-time after unrolling
#pragma unroll
  for (int w = 0; w < L; ++w) {
    M[w] = c_tables.M[N][l][w];
    P[w] = c_tables.P[N][w];
  }
  crt_mac_sub<L>(x, M, y, P);
}
// Issue 21 (docs/NOTES-21.md, spec/crt_f64.py): the CRT of element e of the packed planes wv with the sums in binary64 limbs. The same integer x in [0, P) as crt_planes_n
// (so crt_finish and round_scaled follow unchanged and the result is bit-identical): s_j = sum_l W_l k_lj by fma (exact), the quotient t = floor(fl(S) / P - 2^-30)
// (never above the true quotient, at most one below), r_j = s_j - t P_j (exact), the limbs r_j carried into 32-bit words, one conditional subtraction of P.
// Mut is a compile-time test knob (default 0 = the shipped code, no other value is instantiated outside IMD_BUILD_TEST_HOOKS builds): tests/test_crt_f64_unit.py
// instantiates the mutations to show that the device-level test sees them: 1 bias 0, 2 bias 2^-40, 3 limb constant k[N][N-1][0] + 1, 4 Pj[0] + 1,
// 5 the carry out of the bottom limb dropped, 6 the bottom limb's carry by a logical shift (wrong for a negative r_0), 7 R == P not reduced, 8 bias 2^-46.
template <int N, int L, int Mut = 0, bool Fin = false>
__device__ __forceinline__ void crt_f64_elem(const uint32_t (&wv)[N], int e, uint32_t (&x)[L]) {
  constexpr int J = imd::constants::kF64Crt.J[N];
  constexpr int Wb = imd::constants::kF64LimbBits;
  double s[J];
#pragma unroll
  for (int j = 0; j < J; ++j) s[j] = 0.0;
#pragma unroll
  for (int l = 0; l < N; ++l) {
    const double Wd = __uint2double_rn((wv[l] >> (8 * e)) & 255u);
#pragma unroll
    for (int j = 0; j < J; ++j) {
      double kc = imd::device::c_f64crt.k[N][l][j];
      if constexpr (Mut == 3) kc += (l == N - 1 && j == 0) ? 1.0 : 0.0;
      s[j] = __fma_rn(Wd, kc, s[j]);
    }
  }
  double Sd = s[J - 1];
#pragma unroll
  for (int j = J - 2; j >= 0; --j) Sd = __fma_rn(Sd, 1099511627776.0, s[j]);   // 2^40 = 2^kF64LimbBits
  static_assert(Wb == 40, "the Horner base above is 2^40");
  constexpr double bias = Mut == 1 ? 0.0 : Mut == 2 ? 0x1p-40 : Mut == 8 ? 0x1p-46 : 0x1p-30;
  const int t = __double2int_rd(__fma_rn(Sd, imd::device::c_f64crt.Pinv[N], -bias));      // floor(fl(S) Pinv - 2^-30): the product is fused with the bias, one rounding fewer
  const double td = static_cast<double>(t);
  long long carry = 0;
  uint64_t limb[J];
#pragma unroll
  for (int j = 0; j < J; ++j) {
    double Pjd = imd::device::c_f64crt.Pj[N][j];
    if constexpr (Mut == 4) Pjd += (j == 0) ? 1.0 : 0.0;
    const long long a = __double2ll_rn(__fma_rn(-td, Pjd, s[j])) + carry;   // r_j: an exact integer below 2^53
    limb[j] = static_cast<uint64_t>(a) & ((uint64_t{1} << Wb) - 1);
    carry = a >> Wb;
    if constexpr (Mut == 5) { if (j == 0) carry = 0; }
    if constexpr (Mut == 6) { if (j == 0) carry = static_cast<long long>(static_cast<uint64_t>(a) >> Wb); }
  }
  // the carry out of the top limb is zero: R < P (1 + 2^-29) < 2^(40 J) (cert_crt_f64)
#pragma unroll
  for (int k = 0; k < L; ++k) {
    const int bit = 32 * k, j0 = bit / Wb, off = bit % Wb;
    uint64_t v = j0 < J ? limb[j0] >> off : 0;
    if (j0 + 1 < J) v |= limb[j0 + 1] << (Wb - off);
    x[k] = static_cast<uint32_t>(v);
  }
  // R in [0, P (1 + 2^-29)): subtract P once if R >= P
  uint32_t d[L];
  uint32_t borrow = 0;
  if constexpr (Fin && L >= 2 && L <= 5) {   // k5fin (seq bit 128): d = x - P by one PTX carry chain (numerics.cuh sub_limbs: one IADD3 per limb), the same integers as the 64-bit loop below
    uint32_t pl[L];
#pragma unroll
    for (int k = 0; k < L; ++k) pl[k] = c_tables.P[N][k];
    borrow = imd::kernels::sub_limbs<L>(d, x, pl) != 0 ? 1u : 0u;
  } else {
#pragma unroll
  for (int k = 0; k < L; ++k) {
    const uint64_t diff = static_cast<uint64_t>(x[k]) - c_tables.P[N][k] - borrow;
    d[k] = static_cast<uint32_t>(diff);
    borrow = static_cast<uint32_t>(diff >> 63);
  }
  }
  if constexpr (Mut == 7) {   // R == P (d == 0) is left as it is
    uint32_t any = 0;
#pragma unroll
    for (int k = 0; k < L; ++k) any |= d[k];
    if (any == 0) borrow = 1;
  }
#pragma unroll
  for (int k = 0; k < L; ++k) x[k] = borrow ? x[k] : d[k];
}

#ifndef IMD_NO_SEQ_TWINS
// Issue 21 'k5ro' (seq bit 8192; spec issue 21 comment 6750980047; model, lemmas 1-7 and gate 1: spec/crt_f64_ro.py, spec/test_crt_f64_ro.py): the K5 exact
// FP64 finish. From the same limb sums s_j as crt_f64_elem, D = RN(z 2^e) without leaving the FP64 pipe:
//   t = fma(Sd, Pinv, C) - C, C = 1.5 2^52   the CENTRED quotient RN(Sd Pinv) (lemma 2; no F2I), so R = S - t P is z itself unless t misrounds (lemma 4)
//   r_j = fma(-t, P_j, s_j)                   exact integers below 2^53 (the cert_crt_f64 bounds, 0 <= t <= tmax); r'_j = r_j 2^(40 j) by an exact DMUL
//   z~ = RN(sum_j r'_j)                       J = 3: Boldo-Melquiond (TwoSum, TwoSum, round-to-odd emulated by RN + TwoSum error + a parity nudge, RN);
//                                             J = 4 (N = 16, 17): r'_3 + r'_2 is exact first (lemma 6); J = 2 one add; J = 1 exact
//   |z~| >= thr (the centring window, lemma 5), or z~ 2^e not a normal double (tested on z~'s exponent, lemma 7): false (the caller takes the
//   integer finish); else D = z~ 2^e by an add to the exponent field (z~ = 0 gives +0).
// Sd is the shipped Horner value (RN commutes with the power-of-two scalings: the model's folded DADD chain gives the same double, scaled).
// The adds are explicit _rn intrinsics: no contraction into FMAs and no reassociation may touch TwoSum.
__device__ __forceinline__ void ro_two_sum(double a, double b, double& s, double& err) {
  s = __dadd_rn(a, b);
  const double bb = __dsub_rn(s, a);
  err = __dadd_rn(__dsub_rn(a, __dsub_rn(s, bb)), __dsub_rn(b, bb));
}
// RO(a + b): RN, and when the TwoSum error is nonzero and the last significand bit is 0, one step of the bit pattern toward the error (s != 0 then:
// a nonzero error needs |a + b| >= 2^53 for these integer limbs).
__device__ __forceinline__ double ro_add(double a, double b) {
  double s, err;
  ro_two_sum(a, b, s, err);
  const long long bs = __double_as_longlong(s);
  const bool nudge = err != 0.0 && (bs & 1) == 0;
  const long long step = (err > 0.0) == (s > 0.0) ? 1 : -1;
  return __longlong_as_double(nudge ? bs + step : bs);
}
template <int N>
constexpr int kRoJ = imd::constants::kF64Crt.J[N];
// The limb sums s_j of E elements (element i: byte eb0 + i of the plane words) at once. sm_90 FP64 instructions take no constant-bank operand, so every
// multiplier k[l][j] is an LDC.64 into a register (an MIO instruction): one load feeds the E elements' FMAs (k16 H200 ncu: v1 summed one element at a time,
// 42 LDC per output at N = 14, MIO-throttle and short-scoreboard stalls, issue 75 -> 61 %).
template <int N, int E>
__device__ __forceinline__ void crt_ro_sums(const uint32_t (&wv)[N], int eb0, double (&s)[E][kRoJ<N>]) {
  constexpr int J = kRoJ<N>;
  static_assert(J >= 1 && J <= 4 && imd::constants::kF64Crt.thr[N] > 0.0, "k5ro covers N <= 17 (spec/params.py cert_crt_f64_ro)");
#pragma unroll
  for (int i = 0; i < E; ++i)
#pragma unroll
    for (int j = 0; j < J; ++j) s[i][j] = 0.0;
#pragma unroll
  for (int l = 0; l < N; ++l) {
    double Wd[E];
#pragma unroll
    for (int i = 0; i < E; ++i) Wd[i] = __uint2double_rn((wv[l] >> (8 * (eb0 + i))) & 255u);
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const double c = imd::device::c_f64crt.k[N][l][j];
#pragma unroll
      for (int i = 0; i < E; ++i) s[i][j] = __fma_rn(Wd[i], c, s[i][j]);
    }
  }
}
// The finish of one element from its limb sums: true and *out = D, or false (the caller takes the integer finish).
template <int N>
__device__ __forceinline__ bool crt_ro_fin(const double (&s)[kRoJ<N>], int e, double* out) {
  constexpr int J = kRoJ<N>;
  static_assert(imd::constants::kF64LimbBits == 40, "the scalings below are 2^(40 j)");
  double Sd = s[J - 1];
#pragma unroll
  for (int j = J - 2; j >= 0; --j) Sd = __fma_rn(Sd, 1099511627776.0, s[j]);
  constexpr double C = 6755399441055744.0;   // 1.5 2^52
  const double t = __dsub_rn(__fma_rn(Sd, imd::device::c_f64crt.Pinv[N], C), C);
  constexpr double kScale[4] = {1.0, 0x1p40, 0x1p80, 0x1p120};
  double r[J];
#pragma unroll
  for (int j = 0; j < J; ++j) {
    r[j] = __fma_rn(-t, imd::device::c_f64crt.Pj[N][j], s[j]);
    if (j > 0) r[j] = __dmul_rn(r[j], kScale[j]);
  }
  double z;
  if constexpr (J == 1) {
    z = r[0];
  } else if constexpr (J == 2) {
    z = __dadd_rn(r[1], r[0]);
  } else {
    const double top = J == 4 ? __dadd_rn(r[J - 1], r[2]) : r[2];   // J = 4: exact (lemma 6)
    double uh, ul, th, tl;
    ro_two_sum(r[1], r[0], uh, ul);
    ro_two_sum(top, uh, th, tl);
    z = __dadd_rn(th, ro_add(tl, ul));
  }
  if (fabs(z) >= imd::device::c_f64crt.thr[N]) return false;   // the centring window (lemma 5)
  const int hi = __double2hiint(z);
  if (z == 0.0) {
    *out = 0.0;
    return true;
  }
  const int be = (hi >> 20) & 0x7FF;
  if (static_cast<unsigned>(be + e - 1) >= 2046u) return false;   // z~ 2^e subnormal or overflowing (lemma 7: tested on z~, before any scaling)
  *out = __hiloint2double(hi + static_cast<int>(static_cast<unsigned>(e) << 20), __double2loint(z));
  return true;
}
template <int N>
__device__ __forceinline__ bool crt_ro_try(const uint32_t (&wv)[N], int eb, int e, double* out) {   // one element (the test hook)
  double s[1][kRoJ<N>];
  crt_ro_sums<N, 1>(wv, eb, s);
  return crt_ro_fin<N>(s[0], e, out);
}
#endif  // IMD_NO_SEQ_TWINS

// Planes l .. N-1 for E elements (interleaved: E independent chains per step).
template <int N, int L, int E, int l = 0>
__device__ __forceinline__ void crt_planes_n(uint32_t (&x)[E][L], const uint32_t (&wv)[N]) {
  if constexpr (l < N) {
#pragma unroll
    for (int e = 0; e < E; ++e) crt_step_n<N, L, l>(x[e], (wv[l] >> (8 * e)) & 255u);
    crt_planes_n<N, L, E, l + 1>(x, wv);
  }
}

// K5 core: the D values of the E consecutive j-bar j0..j0+E-1 of row (lambda, i), E = 1, 2
// or 4. j0 is a multiple of E, so each plane's E bytes are one aligned load (n_hat is a
// multiple of 16). Elements with j >= n are not computed (D[e] unspecified). Every index into
// x / D / wv is static after unrolling (no local memory).
template <int N, int E, bool F64 = false, bool F1 = false>
__device__ __forceinline__ void k5_elems_n(const OutArgs& a, int64_t lam, int64_t i, int64_t j0,
                                           double (&D)[E]) {
  static_assert(E == 1 || E == 2 || E == 4, "K5 takes 1, 2 or 4 consecutive j-bar per thread");
  constexpr int L = imd::constants::kTables.L32[N];
  const int64_t plane = a.b * a.m * a.n_hat, row = lam * a.m + i;
  const uint8_t* W = a.W + row * a.n_hat + j0;
  uint32_t wv[N];
#pragma unroll
  for (int l = 0; l < N; ++l) {
    if constexpr (E == 4) wv[l] = __ldg(reinterpret_cast<const uint32_t*>(W + l * plane));
    else if constexpr (E == 2) wv[l] = __ldg(reinterpret_cast<const uint16_t*>(W + l * plane));
    else wv[l] = __ldg(W + l * plane);
  }
  uint32_t x[E][L];
#pragma unroll
  for (int e = 0; e < E; ++e)
#pragma unroll
    for (int w = 0; w < L; ++w) x[e][w] = 0;
  if constexpr (F64) {
#pragma unroll
    for (int e = 0; e < E; ++e) crt_f64_elem<N, L>(wv, e, x[e]);
  } else {
    crt_planes_n<N, L, E>(x, wv);
  }
  const bool fa = a.fA[row] != 0;
  const int sa = a.sA[row];
#pragma unroll
  for (int e = 0; e < E; ++e) {
    const int64_t j = j0 + e;
    if (j < a.n) {
      if (fa || a.fB[lam * a.n + j] != 0) {
        D[e] = native_dot(a, lam, i, j);
      } else {
        D[e] = crt_round<L, N, F1>(x[e], -(sa + int{a.sB[lam * a.n + j]}));  // crt_finish + round_scaled, or F1
      }
    }
  }
}

// K5, j-bar fastest (C's fastest label is in J): thread = E consecutive j-bar of one row,
// items (lambda, i, j-bar group) in flattened order, so the W reads of a warp are 32 E
// contiguous bytes per plane. E = 1: thread t stores its own element (consecutive threads,
// consecutive j-bar). E = 4: a warp's 128 results are transposed through shared memory so
// that store r of lane writes slot lane + 32 r (consecutive lanes, consecutive j-bar: C
// stores and c_col loads are coalesced along C's fastest label). Each element is still
// written exactly once with the same value; only the thread that writes it changes.
// E = 2: each thread stores its own two elements. Shared slot of result s (= 4 item + e of the warp's 32 items): s + s / 16, which makes
// both the writes (stride 4 per lane) and the reads (stride 1) bank-conflict free.
constexpr int kK5WarpSlots = 128 + 8;
template <int N, int E, bool F64 = false, bool F1 = false>
__global__ void __launch_bounds__(kThreads) k5_crt_n(OutArgs a) {
  __shared__ double sD[E == 4 ? (kThreads / 32) * kK5WarpSlots : 1];
  const int64_t ng = (a.n + E - 1) / E, total = a.b * a.m * ng;
  const int lane = threadIdx.x & 31;
  double* wD = sD + (E == 4 ? (threadIdx.x / 32) * kK5WarpSlots : 0);
  for (int64_t base = blockIdx.x * int64_t{blockDim.x}; base < total;
       base += int64_t{gridDim.x} * blockDim.x) {
    const int64_t idx = base + threadIdx.x;
    const bool live = idx < total;
    int64_t jg = 0, cbase = 0;
    double D[E];
#pragma unroll
    for (int e = 0; e < E; ++e) D[e] = 0.0;
    if (live) {
      int64_t t, i, lam;
      divmod(idx, ng, &t, &jg);
      divmod(t, a.m, &lam, &i);
      k5_elems_n<N, E, F64, F1>(a, lam, i, E * jg, D);
      cbase = a.c_bat[lam] + a.c_row[i];
    }
    if constexpr (E != 4) {
      if (live) {
#pragma unroll
        for (int e = 0; e < E; ++e)
          if (E * jg + e < a.n) store_out(a, cbase + a.c_col[E * jg + e], D[e]);
      }
    } else {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int s = 4 * lane + e;
        wD[s + s / 16] = D[e];
      }
      __syncwarp();
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int s = lane + 32 * r, src = s / 4;
        const int64_t cb = __shfl_sync(0xffffffffu, cbase, src);
        const int64_t j = 4 * __shfl_sync(0xffffffffu, jg, src) + (s & 3);
        const bool ok = __shfl_sync(0xffffffffu, live ? 1 : 0, src) != 0;
        if (ok && j < a.n) store_out(a, cb + a.c_col[j], wD[s + s / 16]);
      }
      __syncwarp();  // wD is rewritten by the next iteration
    }
  }
}

// K5, lambda fastest (C's fastest label is a batch label, NOTES-M2M3 #4): a block takes a
// tile of TL lambda x TJ j-bar of one row i (TL * TJ = 1024). It computes with j-bar
// fastest (coalesced W reads), stages D in shared memory and writes C with lambda fastest
// (coalesced C writes). TL = 2^lg_tl in [2, 32].
template <int N, bool F64 = false, bool F1 = false>
__global__ void __launch_bounds__(kThreads) k5_crt_bfast(OutArgs a, int lg_tl) {
  constexpr int kTile = 1024;
  __shared__ double sD[kTile + 32];
  const int tl = 1 << lg_tl, lg_tj = 10 - lg_tl, tj = 1 << lg_tj, pitch = tj + 1;
  const int64_t n_lt = (a.b + tl - 1) >> lg_tl, n_jt = (a.n + tj - 1) >> lg_tj;
  const int64_t tiles = a.m * n_lt * n_jt;
  const int tid = threadIdx.x;
  for (int64_t t = blockIdx.x; t < tiles; t += gridDim.x) {
    const int64_t jt = t % n_jt, rest = t / n_jt, lt = rest % n_lt, i = rest / n_lt;
    const int64_t lam0 = lt << lg_tl, j00 = jt << lg_tj;
    {  // compute: thread = (lambda_l, 4 consecutive j-bar), j-bar fastest
      const int jq = tid & ((tj >> 2) - 1), ll = tid >> (lg_tj - 2);
      const int64_t lam = lam0 + ll, j0 = j00 + 4 * jq;
      if (lam < a.b && j0 < a.n) {
        double D[4] = {0, 0, 0, 0};
        k5_elems_n<N, 4, F64, F1>(a, lam, i, j0, D);
#pragma unroll
        for (int e = 0; e < 4; ++e) sD[ll * pitch + 4 * jq + e] = D[e];
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < kTile / kThreads; ++it) {  // store: lambda fastest
      const int q = tid + it * kThreads, ll = q & (tl - 1), jl = q >> lg_tl;
      const int64_t lam = lam0 + ll, j = j00 + jl;
      if (lam < a.b && j < a.n)
        store_out(a, a.c_bat[lam] + a.c_row[i] + a.c_col[j], sD[ll * pitch + jl]);
    }
    __syncthreads();
  }
}

#ifndef IMD_NO_SEQ_TWINS   // the k5fin kernels exist only in a build with the sequence twins (the -Werror build would flag the unused helpers)
// ---- K5 'k5fin' (seq-set bit 128, docs/NOTES-23-k5.md) ------------------------------------------
// Instruction-count cuts of the limb-CRT + F1 K5 kernels (the sm_90 default set), same integers, same doubles, same stores as k5_crt_n / k5_crt_bfast
// with F64 = F1 = true. They are separate kernels, so the shipped kernels are untouched (their SASS does not change with the bit off):
//   * 32-bit index arithmetic (the host checks that the item count and the launch stride fit in 32 bits, else the shipped kernel runs);
//   * the metadata of 4 consecutive j-bar read as one 32-bit load of fB and one 64-bit load of sB when n % 4 == 0 and the pointers are aligned,
//     and a group of 4 elements without a native one (fA, fB all zero: the usual case) is finished without per-element branches;
//   * alpha == 1 and beta == 0 tested once per thread, not once per store;
//   * E = 4: when the 32 items of a warp are 32 consecutive j-bar groups of one row (every lane live, no row change) the 4 stores of a lane need no
//     shuffles: its j are 4 jg0 + lane + 32 r;
//   * the final "subtract P once" of the limb CRT as one carry chain (crt_f64_elem Fin).
#ifndef IMD_K5RO_MINB
#define IMD_K5RO_MINB 4   // issue 21 k5ro: the FP64 finish's kernels at the shipped K5's 64 registers (4 blocks per SM); its fallback is cold
#endif
__device__ __forceinline__ bool k5f_vmeta(const OutArgs& a) {   // 4 consecutive fB / sB entries are one aligned 32- / 64-bit load
  return (a.n & 3) == 0 && ((reinterpret_cast<uintptr_t>(a.fB) & 3) | (reinterpret_cast<uintptr_t>(a.sB) & 7)) == 0;
}
__device__ __forceinline__ bool k5f_alpha1(const OutArgs& a) { return __double_as_longlong(a.alpha) == 0x3FF0000000000000LL; }   // alpha == 1.0, by bits
__device__ __forceinline__ bool k5f_beta0(const OutArgs& a) { return (__double_as_longlong(a.beta) << 1) == 0; }                  // beta == +-0.0, by bits
__device__ __forceinline__ void k5f_store(const OutArgs& a, bool a1, bool b0, int64_t off, double D) {
  const double E = a1 ? D : __dmul_rn(a.alpha, D);   // = store_out (same operations), the two tests hoisted by the caller
  a.C[off] = b0 ? E : __fma_rn(a.beta, a.C[off], E);
}

// K5 core of the k5fin kernels: the D values of the E consecutive j-bar j0..j0+E-1 of row t = lambda m + i (j0 < n; with vmeta, n % 4 == 0 and E = 4: all of them valid).
// One finish of the k5fin kernels for element eb of wv with exponent e: k5ro first when Ro (seq bit 8192), else / on its fallback the limb CRT +
// crt_round_fin. (Ro = false never calls this: its kernels keep the shipped order, the CRT of every element before the metadata loads.)
template <int N, int L>
__device__ __forceinline__ double k5f_finish_int(const uint32_t (&wv)[N], int eb, int e) {   // the integer finish (k5ro fallback)
  uint32_t x[L];
#pragma unroll
  for (int w = 0; w < L; ++w) x[w] = 0;
  crt_f64_elem<N, L, 0, true>(wv, eb, x);
  return crt_round_fin<L, N>(x, e);
}
template <int N, int L>
__device__ __forceinline__ double k5f_finish_ro(const uint32_t (&wv)[N], int eb, int e) {
  double d;
  if (crt_ro_try<N>(wv, eb, e, &d)) return d;
  return k5f_finish_int<N, L>(wv, eb, e);
}
// k5ro in the kernels: the finish of element eb from its precomputed limb sums, the integer finish on the fallback.
template <int N, int L>
__device__ __forceinline__ double k5f_finish_ro_s(const uint32_t (&wv)[N], int eb, const double (&s)[kRoJ<N>], int e) {
  double d;
  if (crt_ro_fin<N>(s, e, &d)) return d;
  return k5f_finish_int<N, L>(wv, eb, e);
}

template <int N, int E, bool Ro = false>
__device__ __forceinline__ void k5f_elems(const OutArgs& a, uint32_t t, uint32_t lam, uint32_t j0, bool vmeta, double (&D)[E]) {
  static_assert(E == 1 || E == 2 || E == 4, "K5 takes 1, 2 or 4 consecutive j-bar per thread");
  constexpr int L = imd::constants::kTables.L32[N];
  const int64_t plane = a.b * a.m * a.n_hat;
  const uint8_t* W = a.W + int64_t{t} * a.n_hat + j0;
  uint32_t wv[N];
#pragma unroll
  for (int l = 0; l < N; ++l) {
    if constexpr (E == 4) wv[l] = __ldg(reinterpret_cast<const uint32_t*>(W + l * plane));
    else if constexpr (E == 2) wv[l] = __ldg(reinterpret_cast<const uint16_t*>(W + l * plane));
    else wv[l] = __ldg(W + l * plane);
  }
  uint32_t x[Ro ? 1 : E][L];
  [[maybe_unused]] double rs[E][Ro ? kRoJ<Ro ? N : 2> : 1];   // k5ro: the limb sums of the E elements, one LDC per constant (crt_ro_sums)
  if constexpr (Ro) crt_ro_sums<N, E>(wv, 0, rs);
  if constexpr (!Ro) {
#pragma unroll
    for (int e = 0; e < E; ++e) {
#pragma unroll
      for (int w = 0; w < L; ++w) x[e][w] = 0;
      crt_f64_elem<N, L, 0, true>(wv, e, x[e]);
    }
  }
  const bool fa = a.fA[t] != 0;
  const int sa = a.sA[t];
  const int64_t bo = int64_t{lam} * a.n + j0;
  if constexpr (E == 4) {
    if (vmeta) {
      const uint32_t fb = __ldg(reinterpret_cast<const uint32_t*>(a.fB + bo));
      if (!fa && fb == 0) {   // no native element in the group: the 4 finishes are straight-line
        const uint2 sb = __ldg(reinterpret_cast<const uint2*>(a.sB + bo));
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const uint32_t w = e < 2 ? sb.x : sb.y;
          const int sbe = static_cast<int16_t>(static_cast<uint16_t>(w >> (16 * (e & 1))));
          if constexpr (Ro) D[e] = k5f_finish_ro_s<N, L>(wv, e, rs[e], -(sa + sbe));
          else D[e] = crt_round_fin<L, N>(x[e], -(sa + sbe));
        }
        return;
      }
    }
  }
#pragma unroll
  for (int e = 0; e < E; ++e) {
    const int64_t j = int64_t{j0} + e;
    if (j < a.n) {
      if (fa || a.fB[bo + e] != 0) {
        D[e] = native_dot(a, lam, t - lam * static_cast<uint32_t>(a.m), j);
      } else if constexpr (Ro) {
        D[e] = k5f_finish_ro_s<N, L>(wv, e, rs[e], -(sa + int{a.sB[bo + e]}));
      } else {
        D[e] = crt_round_fin<L, N>(x[e], -(sa + int{a.sB[bo + e]}));
      }
    }
  }
}

// k5fin launch check: the 32-bit index arithmetic must not overflow (items + one grid stride below 2^32; every extent below 2^32; b m below 2^32).
inline bool k5f_fits(const K5Launch& L, const OutArgs& out) {
  const int64_t lim = int64_t{1} << 32, stride = L.grid * kThreads;
  return L.work > 0 && L.work + stride < lim && out.n >= 1 && out.m >= 1 && out.b >= 1 && out.n < lim && out.m < lim && out.b < lim && out.b * out.m < lim;
}

// The body of the k5fin kernel k5f_crt_n (Ro = false) and of its k5ro twin k5r_crt_n (Ro = true): separate __global__ functions because the twin takes a
// minimum-blocks launch bound (IMD_K5RO_MINB) and the shipped kernel must keep its own (a bound of 1 already changes ptxas's allocation).
template <int N, int E, bool Ro>
__device__ __forceinline__ void k5f_crt_n_body(const OutArgs& a) {
  __shared__ double sD[E == 4 ? (kThreads / 32) * kK5WarpSlots : 1];
  const uint32_t m32 = static_cast<uint32_t>(a.m), nn = static_cast<uint32_t>(a.n);
  const uint32_t ng = (nn + E - 1) / E, total = static_cast<uint32_t>(a.b) * m32 * ng;
  const uint32_t stride = gridDim.x * kThreads;
  const int lane = threadIdx.x & 31;
  const bool a1 = k5f_alpha1(a), b0 = k5f_beta0(a), vmeta = k5f_vmeta(a);
  double* wD = sD + (E == 4 ? (threadIdx.x / 32) * kK5WarpSlots : 0);
  for (uint32_t base = blockIdx.x * kThreads; base < total; base += stride) {
    const uint32_t idx = base + threadIdx.x;
    const bool live = idx < total;
    uint32_t jg = 0;
    int64_t cbase = 0;
    double D[E];
#pragma unroll
    for (int e = 0; e < E; ++e) D[e] = 0.0;
    if (live) {
      const uint32_t t = idx / ng, lam = t / m32;
      jg = idx - t * ng;
      k5f_elems<N, E, Ro>(a, t, lam, E * jg, vmeta, D);
      cbase = a.c_bat[lam] + a.c_row[t - lam * m32];
    }
    if constexpr (E != 4) {
      if (live) {
#pragma unroll
        for (int e = 0; e < E; ++e)
          if (E * jg + e < nn) k5f_store(a, a1, b0, cbase + a.c_col[E * jg + e], D[e]);
      }
    } else {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int s = 4 * lane + e;
        wD[s + s / 16] = D[e];
      }
      __syncwarp();
      // the warp's 32 items are consecutive j-bar groups of one row (all live, no row change): lane's store r is j = 4 jg0 + lane + 32 r, and every lane has the row offset cbase
      const uint32_t jg_first = __shfl_sync(0xffffffffu, jg, 0);   // (outside the && below: every lane of the full mask must execute the shuffle)
      const bool run = live && jg == jg_first + lane;
      if (__all_sync(0xffffffffu, run)) {
        const uint32_t j00 = 4 * (jg - lane);
        const bool n4 = (nn & 3) == 0;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int s = lane + 32 * r;
          const uint32_t j = j00 + s;
          if (n4 || j < nn) k5f_store(a, a1, b0, cbase + a.c_col[j], wD[s + s / 16]);   // n % 4 == 0: 4 jg0 + 127 <= n - 1 in a run
        }
      } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int s = lane + 32 * r, src = s / 4;
          const int64_t cb = __shfl_sync(0xffffffffu, cbase, src);
          const uint32_t j = 4 * __shfl_sync(0xffffffffu, jg, src) + (s & 3);
          const bool ok = __shfl_sync(0xffffffffu, live ? 1 : 0, src) != 0;
          if (ok && j < nn) k5f_store(a, a1, b0, cb + a.c_col[j], wD[s + s / 16]);
        }
      }
      __syncwarp();  // wD is rewritten by the next iteration
    }
  }
}

template <int N, int E>
__global__ void __launch_bounds__(kThreads) k5f_crt_n(OutArgs a) { k5f_crt_n_body<N, E, false>(a); }
template <int N, int E>
__global__ void __launch_bounds__(kThreads, IMD_K5RO_MINB) k5r_crt_n(OutArgs a) { k5f_crt_n_body<N, E, true>(a); }

template <int N, bool Ro>
__device__ __forceinline__ void k5f_crt_bfast_body(const OutArgs& a, int lg_tl) {
  constexpr int kTile = 1024;
  __shared__ double sD[kTile + 32];
  const int tl = 1 << lg_tl, lg_tj = 10 - lg_tl, tj = 1 << lg_tj, pitch = tj + 1;
  const uint32_t nn = static_cast<uint32_t>(a.n), bb = static_cast<uint32_t>(a.b), m32 = static_cast<uint32_t>(a.m);
  const uint32_t n_lt = (bb + tl - 1) >> lg_tl, n_jt = (nn + tj - 1) >> lg_tj;
  const uint32_t tiles = m32 * n_lt * n_jt;
  const bool a1 = k5f_alpha1(a), b0 = k5f_beta0(a), vmeta = k5f_vmeta(a);
  const int tid = threadIdx.x;
  for (uint32_t t = blockIdx.x; t < tiles; t += gridDim.x) {
    const uint32_t jt = t % n_jt, rest = t / n_jt, lt = rest % n_lt, i = rest / n_lt;
    const uint32_t lam0 = lt << lg_tl, j00 = jt << lg_tj;
    {  // compute: thread = (lambda_l, 4 consecutive j-bar), j-bar fastest
      const int jq = tid & ((tj >> 2) - 1), ll = tid >> (lg_tj - 2);
      const uint32_t lam = lam0 + ll, j0 = j00 + 4 * jq;
      if (lam < bb && j0 < nn) {
        double D[4] = {0, 0, 0, 0};
        k5f_elems<N, 4, Ro>(a, lam * m32 + i, lam, j0, vmeta, D);
#pragma unroll
        for (int e = 0; e < 4; ++e) sD[ll * pitch + 4 * jq + e] = D[e];
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < kTile / kThreads; ++it) {  // store: lambda fastest
      const int q = tid + it * kThreads, ll = q & (tl - 1), jl = q >> lg_tl;
      const uint32_t lam = lam0 + ll, j = j00 + jl;
      if (lam < bb && j < nn)
        k5f_store(a, a1, b0, a.c_bat[lam] + a.c_row[i] + a.c_col[j], sD[ll * pitch + jl]);
    }
    __syncthreads();
  }
}
template <int N>
__global__ void __launch_bounds__(kThreads) k5f_crt_bfast(OutArgs a, int lg_tl) { k5f_crt_bfast_body<N, false>(a, lg_tl); }
template <int N>
__global__ void __launch_bounds__(kThreads, IMD_K5RO_MINB) k5r_crt_bfast(OutArgs a, int lg_tl) { k5f_crt_bfast_body<N, true>(a, lg_tl); }
#endif  // IMD_NO_SEQ_TWINS

__global__ void __launch_bounds__(kThreads) k_direct(OutArgs a) {
  const int64_t total = a.b * a.m * a.n;
  for (int64_t idx = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; idx < total;
       idx += int64_t{gridDim.x} * blockDim.x) {
    const int64_t j = idx % a.n, t = idx / a.n, i = t % a.m, lam = t / a.m;
    store_out(a, a.c_bat[lam] + a.c_row[i] + a.c_col[j], native_dot(a, lam, i, j));
  }
}

// §6b.12: NaN for the outputs of every A row and B column whose flag has a bit of `mask`; runs
// after K5, in calls with a packed operand. A row's flag byte: 0 finite, 1 holds Inf or NaN, 2
// begun but never packed. mask = 2: the native path has served the rows with flag 1; mask = 3: it
// could not, an operand's FP64 data is missing (K5 was given k = 0, so it read none and wrote a
// placeholder). A NaN product makes C NaN whatever alpha (not 0 here) and beta are, so C is not
// read. This is a kernel of its own because K5's speed is sensitive to any change of its code (the
// compiler orders its plane loads differently: up to 36 % slower on the RTX 4090).
// A block takes 256 rows at a time, b m rows of A and then b n of B, and writes a hit row with all
// its threads. An output with both rows hit is written twice, with the same value.
constexpr unsigned kFlagNonFinite = 1, kFlagNeverPacked = 2;
__global__ void __launch_bounds__(kThreads) k5_nan(OutArgs a, unsigned mask) {
  __shared__ bool s_hit[kThreads];
  const int64_t rows_a = a.b * a.m, rows = rows_a + a.b * a.n;
  const double nan = __longlong_as_double(0x7FF8000000000000LL);
  for (int64_t t0 = blockIdx.x * int64_t{kThreads}; t0 < rows; t0 += int64_t{gridDim.x} * kThreads) {
    const int64_t t = t0 + threadIdx.x;
    const unsigned f = t >= rows ? 0u : t < rows_a ? a.fA[t] : a.fB[t - rows_a];
    const bool hit = (f & mask) != 0;
    s_hit[threadIdx.x] = hit;
    if (__syncthreads_or(hit) == 0) continue;  // the usual case
    for (int r = 0; r < kThreads; ++r) {
      if (!s_hit[r]) continue;
      const bool is_a = t0 + r < rows_a;
      const int64_t q = is_a ? t0 + r : t0 + r - rows_a, len = is_a ? a.m : a.n;
      const int64_t lam = q / len, x = q % len, other = is_a ? a.n : a.m;
      const int64_t base = a.c_bat[lam] + (is_a ? a.c_row[x] : a.c_col[x]);
      const int64_t* v = is_a ? a.c_col : a.c_row;
      for (int64_t y = threadIdx.x; y < other; y += kThreads) a.C[base + v[y]] = nan;
    }
    __syncthreads();  // s_hit is rewritten by the next iteration
  }
}

// §3.7 alpha = 0 or k = 0: C <- beta == 0 ? +0 : RN(beta C); A, B not read.
__global__ void __launch_bounds__(kThreads) k5_beta_only(OutArgs a) {
  const int64_t total = a.b * a.m * a.n;
  for (int64_t idx = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; idx < total;
       idx += int64_t{gridDim.x} * blockDim.x) {
    const int64_t j = idx % a.n, t = idx / a.n, i = t % a.m, lam = t / a.m;
    const int64_t off = a.c_bat[lam] + a.c_row[i] + a.c_col[j];
    a.C[off] = a.beta == 0.0 ? 0.0 : __dmul_rn(a.beta, a.C[off]);
  }
}

#ifdef IMD_BUILD_TEST_HOOKS
// Test only (tests/test_crt_f64_unit.py, hook imd_test_crt_elem): the CRT word x in [0, P) of one residue vector per thread, before crt_finish and round_scaled, by
// the REAL crt_f64_elem<N, L, Mut> (F64) or the REAL integer running CRT (crt_planes_n) of this file. The residue of plane l sits in byte e of the plane's
// 32-bit word, the other three bytes hold unrelated data (the f64 CRT and the integer CRT must both ignore them, as K5 does for E = 4).
constexpr int kTestCrtWords = 5;   // the largest L32 (N = 17..20)
template <int N, int Mut, bool F64, bool Fin = false>
__global__ void __launch_bounds__(kThreads) test_crt_elem_kernel(const uint8_t* W, uint32_t* out, int64_t count, int e) {
  const int64_t idx = blockIdx.x * int64_t{blockDim.x} + threadIdx.x;
  if (idx >= count) return;
  constexpr int L = imd::constants::kTables.L32[N];
  uint32_t wv[N];
#pragma unroll
  for (int l = 0; l < N; ++l) {
    uint32_t g = static_cast<uint32_t>(idx) * 2654435761u + static_cast<uint32_t>(l) * 40503u + 12345u;
    g ^= g >> 15;
    g *= 2246822519u;
    g ^= g >> 13;
    g &= ~(255u << (8 * e));
    wv[l] = g | (uint32_t{W[l * count + idx]} << (8 * e));
  }
  uint32_t x[1][L];
#pragma unroll
  for (int w = 0; w < L; ++w) x[0][w] = 0;
  if constexpr (F64) {
    crt_f64_elem<N, L, Mut, Fin>(wv, e, x[0]);
  } else {
#pragma unroll
    for (int l = 0; l < N; ++l) wv[l] >>= 8 * e;   // crt_planes_n reads byte 0 of element 0
    crt_planes_n<N, L, 1>(x, wv);
  }
#pragma unroll
  for (int w = 0; w < kTestCrtWords; ++w) out[idx * kTestCrtWords + w] = w < L ? x[0][w] : 0u;
}
#ifndef IMD_NO_SEQ_TWINS
// Test only (tests/test_crt_f64_ro_gpu.py, hook imd_test_crt_elem variant 11): the REAL k5ro finish of one residue vector per thread. The unscaling exponent
// comes IN as int32 out[idx][0]; out[idx][0..1] = the k5fin-kernel result k5f_finish_ro (the low / high word of the double: crt_ro_try, or the integer
// finish on its fallback), out[idx][2] = 1 when crt_ro_try took the fast path, out[idx][3..4] = crt_ro_try's double (0 on a fallback).
template <int N>
__global__ void __launch_bounds__(kThreads) test_crt_ro_kernel(const uint8_t* W, uint32_t* out, int64_t count, int eb) {
  const int64_t idx = blockIdx.x * int64_t{blockDim.x} + threadIdx.x;
  if (idx >= count) return;
  constexpr int L = imd::constants::kTables.L32[N];
  uint32_t wv[N];
#pragma unroll
  for (int l = 0; l < N; ++l) {
    uint32_t g = static_cast<uint32_t>(idx) * 2654435761u + static_cast<uint32_t>(l) * 40503u + 12345u;
    g ^= g >> 15;
    g *= 2246822519u;
    g ^= g >> 13;
    g &= ~(255u << (8 * eb));
    wv[l] = g | (uint32_t{W[l * count + idx]} << (8 * eb));
  }
  uint32_t* o = out + idx * kTestCrtWords;
  const int e = static_cast<int>(o[0]);
  double fast = 0.0;
  const bool ok = crt_ro_try<N>(wv, eb, e, &fast);
  const double D = k5f_finish_ro<N, L>(wv, eb, e);
  o[0] = static_cast<uint32_t>(__double2loint(D));
  o[1] = static_cast<uint32_t>(__double2hiint(D));
  o[2] = ok ? 1u : 0u;
  o[3] = static_cast<uint32_t>(__double2loint(ok ? fast : 0.0));
  o[4] = static_cast<uint32_t>(__double2hiint(ok ? fast : 0.0));
}
#endif
#endif

// K5 j-bar fastest, elements per thread (a launch choice; the results do not depend on it):
// 1 while b m n <= k5_one_elem_per_sm() / 2 per SM, 2 while b m n <= 8 k5_one_elem_per_sm()
// per SM, else 4 (A5, NOTES-A5 §2: nsys K5 times, 1 / 2 / 4 per thread, 16 K to 16 M
// outputs). The test hooks: imd_test_set_k5_one_elem (0: always 4) and imd_test_set_k5_elems
// (force 1, 2 or 4).
// (kK5OneElemPerSm: host/analysis.hpp.)

// v1.10: the variant and grid are host/analysis.hpp k5_launch (shared with the performance
// model), with this library's test hooks.
template <int N, bool F64, bool F1>
void launch_k5_v(const K5Launch& L, const OutArgs& out, cudaStream_t stream) {
  const unsigned grid = static_cast<unsigned>(L.grid);
  if (L.variant == 3)
    k5_crt_bfast<N, F64, F1><<<grid, kThreads, 0, stream>>>(out, L.lg_tl);
  else if (L.elems == 1)
    k5_crt_n<N, 1, F64, F1><<<grid, kThreads, 0, stream>>>(out);
  else if (L.elems == 2)
    k5_crt_n<N, 2, F64, F1><<<grid, kThreads, 0, stream>>>(out);
  else
    k5_crt_n<N, 4, F64, F1><<<grid, kThreads, 0, stream>>>(out);
}

#ifndef IMD_NO_SEQ_TWINS
template <int N>
void launch_k5f_v(const K5Launch& L, const OutArgs& out, cudaStream_t stream) {
  const unsigned grid = static_cast<unsigned>(L.grid);
  if (L.variant == 3)
    k5f_crt_bfast<N><<<grid, kThreads, 0, stream>>>(out, L.lg_tl);
  else if (L.elems == 1)
    k5f_crt_n<N, 1><<<grid, kThreads, 0, stream>>>(out);
  else if (L.elems == 2)
    k5f_crt_n<N, 2><<<grid, kThreads, 0, stream>>>(out);
  else
    k5f_crt_n<N, 4><<<grid, kThreads, 0, stream>>>(out);
}
template <int N>
void launch_k5r_v(const K5Launch& L, const OutArgs& out, cudaStream_t stream) {   // issue 21 k5ro: the same choice of variant, the k5ro kernels
  const unsigned grid = static_cast<unsigned>(L.grid);
  if (L.variant == 3)
    k5r_crt_bfast<N><<<grid, kThreads, 0, stream>>>(out, L.lg_tl);
  else if (L.elems == 1)
    k5r_crt_n<N, 1><<<grid, kThreads, 0, stream>>>(out);
  else if (L.elems == 2)
    k5r_crt_n<N, 2><<<grid, kThreads, 0, stream>>>(out);
  else
    k5r_crt_n<N, 4><<<grid, kThreads, 0, stream>>>(out);
}
#endif  // IMD_NO_SEQ_TWINS

template <int N>
void launch_k5(const ExecPlan& p, const OutArgs& out, cudaStream_t stream) {
  const K5Launch L = k5_launch(p.k5_batch_fast, p.b, p.m, p.n, p.sms, k5_one_elem_per_sm(),
                               k5_elems_override());
  const bool f64 = k5_limb_crt(p);   // read once: both re-read relaxed atomics (the hooks), and the counter must agree with the kernel launched
  const int seq = seq_bits(p);
#ifdef IMD_BUILD_TEST_HOOKS
  test_note_k5_launch(f64, L.variant);   // host-side count for tests/test_crt_f64_gpu.py (no device code)
#endif
  // issue 21: the sums in binary64 limbs (the class set's kSeqLimbCrt bit unless the K5 hook forces a CRT), and the F1 finish (host/seq_config.hpp)
  const bool f1 = (seq & kSeqFinish) != 0;
  // issue 23: k5fin (bit 128) is the limb CRT + F1 kernels with fewer instructions: only for that combination, and only when its 32-bit index arithmetic fits
#ifndef IMD_NO_SEQ_TWINS
  if constexpr ((kSeqSupported & kSeqK5Fin) != 0) {
    if (f64 && f1 && (seq & kSeqK5Fin) != 0 && k5f_fits(L, out)) {
      // issue 21 'k5ro' (bit 8192): the k5fin kernels with the FP64 finish, for the N it covers (spec/params.py cert_crt_f64_ro: N <= 17)
      if constexpr (imd::constants::kF64Crt.thr[N] > 0.0) {
        if ((seq & kSeqK5Ro) != 0) {
#ifdef IMD_BUILD_TEST_HOOKS
          test_note_k5_fin_launch(L.variant);       // a k5fin kernel (the counts of bit 128 keep their meaning)
          test_note_k5_fin_launch(L.variant + 4);   // and its k5ro twin
#endif
          launch_k5r_v<N>(L, out, stream);
          return;
        }
      }
#ifdef IMD_BUILD_TEST_HOOKS
      test_note_k5_fin_launch(L.variant);
#endif
      launch_k5f_v<N>(L, out, stream);
      return;
    }
  }
#endif
  if (f64) {
    if constexpr ((kSeqSupported & kSeqFinish) != 0) {
      if (f1) { launch_k5_v<N, true, true>(L, out, stream); return; }
    }
    launch_k5_v<N, true, false>(L, out, stream);
  } else {
    if constexpr ((kSeqSupported & kSeqFinish) != 0) {
      if (f1) { launch_k5_v<N, false, true>(L, out, stream); return; }
    }
    launch_k5_v<N, false, false>(L, out, stream);
  }
}

// K5 for the plan's N: the run-time N picks its kernel (false: N outside [kNMin, kNMax]).
template <int N = imd::constants::kNMin>
bool launch_k5_for(const ExecPlan& p, const OutArgs& out, cudaStream_t stream) {
  if (p.N == N) {
    launch_k5<N>(p, out, stream);
    return true;
  }
  if constexpr (N < imd::constants::kNMax) return launch_k5_for<N + 1>(p, out, stream);
  else return false;
}

// ---- K0: §5 step 10 scatter vectors from the fused-mode descriptor (DESIGN v1.2 §4) -------
//
// The nine vectors in §4a order, each over one class's fused modes (first fastest) with one
// tensor's strides: entry q of a vector is sum_t stride_X(mode_t) digit_t(q), the mixed-radix
// digits of q (index_map.cpp radix_vec computes the same integers incrementally). The
// descriptor is the kernel argument (by value): no host or plan memory is read on the GPU.
// Two capacities keep the argument small for the usual few modes; a class has at most 62
// fused modes (extents >= 2, product < 2^63), so 4 * 62 <= kK0MaxModes.
constexpr int kK0SmallModes = 8, kK0MaxModes = kMaxVecModes;
// Sub-vector v: its class (LabelClass order I, J, K, L) and tensor (A, B, C).
constexpr int8_t kVecClass[9] = {0, 2, 3, 2, 1, 3, 0, 1, 3};
constexpr int8_t kVecTensor[9] = {0, 0, 0, 1, 1, 1, 2, 2, 2};

template <int Cap>
struct K0Args {
  int64_t start[10];  // sub-vector v covers entries [start[v], start[v + 1])
  int8_t cls[9], tensor[9];
  int32_t first[4], count[4];
  int64_t extent[Cap];
  int64_t stride[Cap][3];
  int64_t* out;
};

// Entry r of class c's vector for tensor x: sum_t stride_x(mode_t) digit_t(r).
template <int Cap>
__device__ __forceinline__ int64_t k0_offset(const K0Args<Cap>& a, int c, int x, int64_t r) {
  int64_t off = 0;
  for (int t = a.first[c]; t < a.first[c] + a.count[c]; ++t) {
    int64_t q, d;
    divmod(r, a.extent[t], &q, &d);
    off += a.stride[t][x] * d;
    r = q;
  }
  return off;
}

// Entry q of the vec region (§4a order).
template <int Cap>
__device__ __forceinline__ int64_t k0_entry(const K0Args<Cap>& a, int64_t q) {
  int v = 0;
  while (q >= a.start[v + 1]) ++v;  // empty sub-vectors are skipped
  return k0_offset(a, a.cls[v], a.tensor[v], q - a.start[v]);
}

template <int Cap>
__global__ void __launch_bounds__(kThreads) k0_vec(const __grid_constant__ K0Args<Cap> a) {
  const int64_t total = a.start[9];
  for (int64_t q = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; q < total;
       q += int64_t{gridDim.x} * blockDim.x)
    a.out[q] = k0_entry(a, q);
}

// The K0 descriptor argument (the plan's fused modes; Cap >= their count). out = vec.
template <int Cap>
K0Args<Cap> k0_args(const ExecPlan& p, int64_t* vec) {
  K0Args<Cap> a{};
  const VecOffsets o = vec_offsets(p);
  const int64_t starts[10] = {o.a_row, o.a_k, o.a_bat, o.b_k, o.b_col,
                              o.b_bat, o.c_row, o.c_col, o.c_bat, p.vec_count};
  for (int v = 0; v < 10; ++v) a.start[v] = starts[v];
  for (int v = 0; v < 9; ++v) a.cls[v] = kVecClass[v], a.tensor[v] = kVecTensor[v];
  for (int c = 0; c < 4; ++c) a.first[c] = p.vec_desc.first[c], a.count[c] = p.vec_desc.count[c];
  for (size_t t = 0; t < p.vec_desc.modes.size(); ++t) {
    a.extent[t] = p.vec_desc.modes[t].extent;
    for (int x = 0; x < 3; ++x) a.stride[t][x] = p.vec_desc.modes[t].stride[x];
  }
  a.out = vec;
  return a;
}

template <int Cap>
imd_status_t launch_k0(const ExecPlan& p, int64_t* vec, cudaStream_t stream) {
  k0_vec<Cap><<<blocks_for(p.vec_count), kThreads, 0, stream>>>(k0_args<Cap>(p, vec));
  return cudaPeekAtLastError() == cudaSuccess ? IMD_STATUS_SUCCESS : IMD_STATUS_CUDA_ERROR;
}

template <class T>
T* region(void* ws, const ExecPlan& p, Region r) {
  return reinterpret_cast<T*>(static_cast<unsigned char*>(ws) +
                              p.layout.offset[static_cast<int>(r)]);
}

// ---- KF: K0 + K1 + group 1's K2 / K3 in one launch (DESIGN v1.4 §4) ----------------------
//
// Chosen at plan time when k_hat <= kKfKMax = 1024 (analysis.hpp fused_path; 512 until A3).
// A block of 256 threads takes a tile of th rows by tk = pow2 >= k_hat columns (tk >= 16),
// th tk = 256 E: whole rows. Each thread converts E consecutive k-bar of one row (E = 16, or
// E = 4 for small operands: 4x the blocks and a 4x shorter chain per thread); a row's tk / E
// threads are consecutive lanes, of one warp or (tk / E > 32) of consecutive warps, whose
// partial results are combined in shared memory. A block (tile t, part y):
//   1. row bases v_bat[lambda] + v_row[r] and v_k[h] computed from the descriptor (kernel
//      argument), never read from the vec region (which this launch writes);
//   2. the tile read into shared memory as in k23_pack (coalesced along the pivot);
//   3. per row, the §3.1/§3.2 K1 integers over its lanes by warp shuffles: the flag (or),
//      gamma (max ilogb), S (exact u128 sum of the same terms, order-independent), then
//      sigma = largest_u(S) - gamma (by the row's first lane), exactly K1's value; zero
//      rows sigma = 0;
//   4. part 0 stores sigma and the flag (sA / fA, sB / fB) for the later kernels;
//   5. §3.3/§3.4 residues of the slots [y gsize / ny, (y + 1) gsize / ny) of group 1, as K2/K3.
// Blocks of part 0 then zero the B rows n..n_hat-1 of group 1 and (generate mode) write the
// vec region, grid-strided: the later packs and K5 read them after this launch retires.
// Every part recomputes sigma from the tile (identical integers), so no block reads another
// block's output (spec: Pipeline neg_fused_shared_sigma, neg_fused_reads_vec).

constexpr int kKfKMax = 1024;  // the largest tk: one row of a 4096-value tile per 4 rows
static_assert(kKfKMax == kFusedKHatMax, "KF tiles must hold whole rows of every fused plan");

template <int Cap>
struct FusedArgs {
  K0Args<Cap> d;          // descriptor; d.out = the vec region, or null (resident vectors)
  const double* X[2];     // the GEMM's A and B
  int16_t* sigma[2];
  uint8_t* flag[2];
  int8_t* R[2];
  int64_t rows[2], rows_pad[2], radix[2], tiles[2];
  int along_rows[2];
  int64_t b, k, k_hat;
  int lg_tk, gsize, trunc;
  uint64_t rhs[4];
  int rhs_bits, lhs_shift;
};

__device__ __forceinline__ u128 shfl_xor_u128(u128 v, int d) {
  const auto lo = __shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(v), d);
  const auto hi = __shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(v >> 64), d);
  return (static_cast<u128>(hi) << 64) | lo;
}

// KF's minimum blocks per SM for ptxas (issue 21 task 25). sm_90: 4 (64 registers, 4 blocks per SM, 196 KB carveout). k16 H200 job 15566591: KF -28 % at
// r_lowk, t_batch 1.17x, sq1024 1.10x, no shape slower, bit-identical C; KF is latency-bound there (issue 43 % at 2 blocks), and its 76/116 B of spill
// are 0.7 % of the executed instructions, mostly L1 hits. Other architectures: no bound (an explicit bound of 1 is NOT the same as none: sm_90 KF
// 107 registers unbounded, 137 with a bound of 1). -DIMD_KF_MINB=n overrides it on every architecture (experiments; 0 = no bound, the pre-k16 code).
#if defined(IMD_KF_MINB) && IMD_KF_MINB > 0
#define IMD_KF_BOUNDS __launch_bounds__(kThreads, IMD_KF_MINB)
#elif defined(IMD_KF_MINB)
#define IMD_KF_BOUNDS __launch_bounds__(kThreads)
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#define IMD_KF_BOUNDS __launch_bounds__(kThreads, 4)
#else
#define IMD_KF_BOUNDS __launch_bounds__(kThreads)
#endif
// Issue 21 task 28: KF's fixed-part bits (template value Kf; host/seq_config.hpp seq_kf):
//   kKfF64 'kff64' (sm_90): klf64's sigma for KF: gamma from the high words, S as a binary64 sum decided by the rigorous filter
//                    numerics.cuh largest_u_filtered (docs/NOTES-21-klf64.md: the proof does not depend on the summation order or on
//                    where the row lives), and the exact K1 integers below for a tile with an undecided, non-finite or subnormal row
//                    (block-uniform). Same sigma and flag, so the same bytes.
//   kKfAff 'kfaff': a K class of one fused mode (the usual GEMM) gives the k offsets as h * stride: no per-tile table of k0_offset
//                    divisions (step 1) and no shared-memory lookup per element (step 2). Integer identity, same loads.
constexpr int kKfF64 = 1, kKfAff = 2;
template <int Cap, int E, int W, int Seq = 0, int Kf = 0>  // W: v1.14 §3.4.1 pack_words(N); Seq: sequence set; Kf: the bits above
__global__ void IMD_KF_BOUNDS kf_scale_pack(const __grid_constant__ FusedArgs<Cap> a) {
  constexpr bool kF64 = (Kf & kKfF64) != 0, kAff = (Kf & kKfAff) != 0;
  constexpr int kLgE = E == 16 ? 4 : 2, kTE = kThreads * E, kLgTE = 8 + kLgE;
  constexpr int kRowsMax = kTE / 16;  // th for tk = 16
  // 47.5 KB of static shared memory with E = 16 (the 48 KB limit): the output row offsets are
  // recomputed per thread in step 5 instead of being kept per row here.
  __shared__ uint64_t tile[kTE + kTE / kVec + kRowsMax];
  __shared__ int64_t s_base[kRowsMax];
  __shared__ bool s_valid[kRowsMax];
  __shared__ int64_t s_vk[kKfKMax];
  __shared__ int s_wg[kThreads / 32];
  __shared__ unsigned s_wf[kThreads / 32];
  __shared__ u128 s_ws[kThreads / 32];
  __shared__ double s_wd[kF64 ? kThreads / 32 : 1];  // kff64: per warp square sums
  const int tid = threadIdx.x;
  const int lg_tk = a.lg_tk, tk = 1 << lg_tk, lg_th = kLgTE - lg_tk, th = 1 << lg_th;
  const int pitch = tk + tk / kVec + 1, G = tk / E;  // G lanes per row: G | 32 or 32 | G
  const int s_lo = int(blockIdx.y) * a.gsize / int(gridDim.y);
  const int s_hi = (int(blockIdx.y) + 1) * a.gsize / int(gridDim.y);
  const int64_t total = a.tiles[0] + a.tiles[1];
  for (int64_t t = blockIdx.x; t < total; t += gridDim.x) {  // block-uniform
    const int x = t < a.tiles[0] ? 0 : 1;
    const int64_t tt = x == 0 ? t : t - a.tiles[0];
    const int64_t rows = a.rows[x], radix = a.radix[x], D = a.b * rows / radix;
    const int64_t n_d = (D + th - 1) >> lg_th, dt = tt % n_d, lo = tt / n_d, d0 = dt << lg_th;
    // 1. row and column info from the descriptor (class I / J = x, K = 2, L = 3)
    if (tid < th) {
      const int64_t d = d0 + tid;
      const bool valid = d < D;
      s_valid[tid] = valid;
      if (valid) {
        const int64_t rho = lo + radix * d;
        int64_t lam, r;
        divmod(rho, rows, &lam, &r);
        s_base[tid] = k0_offset(a.d, 3, x, lam) + k0_offset(a.d, x, x, r);
      }
    }
    // kfaff: one K mode, v_k[h] = h * stride (block-uniform; k0_offset of a single mode is exactly this for h < k)
    const bool aff = kAff && a.d.count[2] == 1;
    const int64_t kst = aff ? a.d.stride[a.d.first[2]][x] : 0;
    if (!aff)
      for (int hl = tid; hl < tk; hl += kThreads) s_vk[hl] = hl < a.k ? k0_offset(a.d, 2, x, hl) : 0;
    __syncthreads();
    // 2. coalesced read into shared memory (zero outside the operand)
    const double* X = a.X[x];
    const bool along = a.along_rows[x] != 0;
#pragma unroll 4
    for (int it = 0; it < E; ++it) {
      const int q = tid + it * kThreads;
      const int dl = along ? (q & (th - 1)) : (q >> lg_tk);
      const int hl = along ? (q >> lg_th) : (q & (tk - 1));
      tile[dl * pitch + hl + hl / kVec] =
          s_valid[dl] && hl < a.k ? to_bits(X[s_base[dl] + (kAff && aff ? hl * kst : s_vk[hl])]) : 0;
    }
    __syncthreads();
    // 3. K1 per row over its G lanes
    const int dl = tid >> (lg_tk - kLgE), hl = (tid & (G - 1)) * E;
    uint64_t bits[E];
    const uint64_t* src = tile + dl * pitch + hl + hl / kVec;  // E <= 16: no pad inside
#pragma unroll
    for (int e = 0; e < E; ++e) bits[e] = src[e];
    int gmax = INT_MIN;
    unsigned fl = 0;
    int sigma = 0;
    const int Gw = G < 32 ? G : 32, warp = tid / 32, lane = tid & 31;
    const int w0 = (dl * G) / 32, nw = G / 32;  // the row's warps (G > 32)
    bool exact = true;  // block-uniform: the exact K1 integers below run (always without kff64)
    if constexpr (kF64) {
      // kff64 (as KL's klf64): max |high word| (sign masked) and the OR of the low words: a non-finite entry has |hi| >= 0x7FF00000, a
      // finite one less, so fl is exact; when the max is a normal number's, gamma is its exponent field - 1023.
      uint32_t ghi = 0, lor = 0;
#pragma unroll
      for (int e = 0; e < E; ++e) {
        ghi = max(ghi, static_cast<uint32_t>(bits[e] >> 32) & 0x7FFFFFFFu);
        lor |= static_cast<uint32_t>(bits[e]);
      }
      for (int o = Gw / 2; o > 0; o /= 2) {
        ghi = max(ghi, __shfl_xor_sync(0xffffffffu, ghi, o));
        lor |= __shfl_xor_sync(0xffffffffu, lor, o);
      }
      if (G > 32) {  // block-uniform; every warp of the row combines the row's warps in the same order
        if (lane == 0) s_wg[warp] = static_cast<int>(ghi), s_wf[warp] = lor;
        __syncthreads();
        for (int w = w0; w < w0 + nw; ++w) ghi = max(ghi, static_cast<uint32_t>(s_wg[w])), lor |= s_wf[w];
      }
      // Row classes: normal max -> filtered; all entries +-0 (and the invalid rows, zero in the tile) -> sigma 0, as the exact path;
      // otherwise (a non-finite entry, or the largest finite entry subnormal: [5e-324] has hi = 0) -> the exact path.
      fl = ghi >= 0x7FF00000u ? 1u : 0u;
      const bool normal = fl == 0 && ghi >= 0x00100000u;
      bool need = !normal && (ghi != 0 || lor != 0);
      if (normal) gmax = static_cast<int>(ghi >> 20) - 1023;
      // y = x 2^(30 - gamma) by two exact power-of-two multiplies (s1, s2 in [-497, 526]), acc = fma(y, y, acc); every op _rn
      const int s = normal ? 30 - gmax : 0, s1 = s >> 1;
      const double f1 = pow2_double(s1), f2 = pow2_double(s - s1);
      double acc = 0.0;
      if (normal) {
#pragma unroll
        for (int e = 0; e < E; ++e) {
          const double y = __dmul_rn(__dmul_rn(__longlong_as_double(static_cast<long long>(bits[e])), f1), f2);
          acc = __fma_rn(y, y, acc);
        }
      }
      // xor butterflies: both partners add the same two doubles (commutative), so every lane of a row piece ends with the same bits
      for (int o = Gw / 2; o > 0; o /= 2) acc = __dadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
      if (G > 32) {  // s_wd is not s_wg / s_wf: no barrier needed between the two combines
        if (lane == 0) s_wd[warp] = acc;
        __syncthreads();
        acc = 0.0;
        for (int w = w0; w < w0 + nw; ++w) acc = __dadd_rn(acc, s_wd[w]);
      }
      int u = 0;
      if ((lane & (Gw - 1)) == 0 && normal && !largest_u_filtered(acc, a.k_hat, a.lhs_shift, a.rhs, a.rhs_bits, &u)) need = true;
      sigma = __shfl_sync(0xffffffffu, normal ? u - gmax : 0, lane & ~(Gw - 1));
      // also the barrier between the reads of s_wg / s_wf / s_wd above and the exact path's writes
      exact = __syncthreads_or(need) != 0;
    }
    if (exact) {  // block-uniform
    gmax = INT_MIN, fl = 0;
#pragma unroll
    for (int e = 0; e < E; ++e) {
      if (non_finite(bits[e])) fl = 1;
      else if (finite_nonzero(bits[e])) gmax = max(gmax, ilogb_bits(bits[e]));
    }
    // Reduce over the row's lanes: within the warp (Gw = min(G, 32) lanes), then, for rows
    // wider than a warp (G = 64 .. 256: E = 4 with tk >= 256, E = 16 with tk = 1024), over the row's warps in
    // shared memory, combined by every thread in the same order (max, or, exact u128 sum).
    for (int o = Gw / 2; o > 0; o /= 2) {
      gmax = max(gmax, __shfl_xor_sync(0xffffffffu, gmax, o));
      fl |= __shfl_xor_sync(0xffffffffu, fl, o);
    }
    if (G > 32) {
      if (lane == 0) s_wg[warp] = gmax, s_wf[warp] = fl;
      __syncthreads();
      for (int w = w0; w < w0 + nw; ++w) gmax = max(gmax, s_wg[w]), fl |= s_wf[w];
    }
    u128 S = 0;
    if (gmax != INT_MIN) {
#pragma unroll
      for (int e = 0; e < E; ++e)
        if (finite_nonzero(bits[e])) S += square_term_n(bits[e], gmax);
    }
    for (int o = Gw / 2; o > 0; o /= 2) S += shfl_xor_u128(S, o);
    if (G > 32) {
      if (lane == 0) s_ws[warp] = S;
      __syncthreads();
      S = 0;
      for (int w = w0; w < w0 + nw; ++w) S += s_ws[w];
    }
    // sigma by the first lane of the row's piece in this warp (the 256-bit compare once per
    // row and warp), then broadcast within the warp.
    sigma = 0;
    if ((lane & (Gw - 1)) == 0 && gmax != INT_MIN)
      sigma = largest_u(S, a.lhs_shift, a.rhs, a.rhs_bits) - gmax;
    sigma = __shfl_sync(0xffffffffu, sigma, lane & ~(Gw - 1));
    }  // exact
    const bool valid = s_valid[dl];
    // 4. part 0 stores sigma and the flag (range certified, cert_shift_range)
    if (valid && blockIdx.y == 0 && (tid & (G - 1)) == 0) {
      const int64_t rho = lo + radix * (d0 + dl);
      a.sigma[x][rho] = static_cast<int16_t>(sigma);
      a.flag[x][rho] = static_cast<uint8_t>(fl);
    }
    // 5. residues of this part's slots (K padding h in [k, k_hat) is zero in the tile)
    if (valid && hl < a.k_hat) {
      PackEmitterT<E, W, Seq> em;
      em.load(bits, sigma, a.trunc != 0);
      const int64_t plane = a.b * a.rows_pad[x] * a.k_hat;
      int64_t lam, r;
      divmod(lo + radix * (d0 + dl), rows, &lam, &r);
      int8_t* dst = a.R[x] + (lam * a.rows_pad[x] + r) * a.k_hat + hl;
      store_slots(em, 0, s_lo, s_hi, dst, plane);  // group 1: modulus = slot
    }
    __syncthreads();  // shared arrays are reused by the next tile
  }
  if (blockIdx.y != 0) return;
  const int64_t gt = blockIdx.x * int64_t{kThreads} + tid, gs = int64_t{gridDim.x} * kThreads;
  // B rows n..n_hat-1 of every (slot, lambda) of group 1: zero (as k23_zero_rows)
  const int64_t pad_vecs = (a.rows_pad[1] - a.rows[1]) * a.k_hat / kVec;
  for (int64_t idx = gt; idx < int64_t{a.gsize} * a.b * pad_vecs; idx += gs) {
    const int64_t v = idx % pad_vecs, sl = idx / pad_vecs;
    *reinterpret_cast<uint4*>(a.R[1] + (sl * a.rows_pad[1] + a.rows[1]) * a.k_hat + v * kVec) =
        make_uint4(0, 0, 0, 0);
  }
  // the vec region (IMD_VEC_GENERATE): K0's job
  if (a.d.out != nullptr)
    for (int64_t q = gt; q < a.d.start[9]; q += gs) a.d.out[q] = k0_entry(a.d, q);
}

// KF with E = 4 when the E = 16 grid would have fewer than kKfSmallBlocksPerSm blocks per SM
// even with every modulus of the group in its own block row (4x the blocks, a 4x shorter
// chain per thread; its 14 KB of shared memory allow more blocks per SM, so its moduli split
// targets 4 blocks per SM).
// (kKfSmallBlocksPerSm, kf_lg_tk, kf_operand_tiles, kf_small: host/analysis.hpp, shared with
// the performance model.)
template <int Cap>
imd_status_t launch_kf(const ExecPlan& p, const double* A, const double* B, void* ws,
                       int64_t* vec_out, cudaStream_t stream) {
  FusedArgs<Cap> a{};
  a.d = k0_args<Cap>(p, vec_out);
  a.X[0] = A, a.X[1] = B;
  a.sigma[0] = region<int16_t>(ws, p, Region::sA), a.sigma[1] = region<int16_t>(ws, p, Region::sB);
  a.flag[0] = region<uint8_t>(ws, p, Region::fA), a.flag[1] = region<uint8_t>(ws, p, Region::fB);
  a.R[0] = region<int8_t>(ws, p, Region::RA), a.R[1] = region<int8_t>(ws, p, Region::RB);
  a.b = p.b, a.k = p.k, a.k_hat = p.k_hat;
  // k_hat <= kKfKMax: lg_tk <= 10. v1.13 §4b.5: one tile row covers the whole padded row (KF
  // writes the zeros [k, k_hat)); plan_data checks this at plan time.
  const int lg_tk = kf_lg_tk(p.k_hat);
  a.lg_tk = lg_tk;
  a.gsize = std::min(p.g, p.N);
  a.trunc = p.trunc ? 1 : 0;
  for (int w = 0; w < 4; ++w) a.rhs[w] = p.rhs[w];
  a.rhs_bits = p.rhs_bits, a.lhs_shift = p.lhs_shift;
  const auto tiles_for = [&](int lg_te) {
    int64_t total = 0;
    for (int x = 0; x < 2; ++x) {
      a.rows[x] = x == 0 ? p.m : p.n;
      a.rows_pad[x] = x == 0 ? p.m : p.n_hat;
      a.radix[x] = p.pack_radix[x];
      a.along_rows[x] = p.pack_along_rows[x] ? 1 : 0;
      if (p.packed & (1 << x)) {  // v1.7: a packed operand has no tiles (and no RB rows)
        a.tiles[x] = 0;
        a.rows_pad[x] = a.rows[x];
        continue;
      }
      a.tiles[x] = kf_operand_tiles(lg_te, lg_tk, p.b, a.rows[x], a.radix[x]);
      total += a.tiles[x];
    }
    return total;
  };
  int64_t tiles = tiles_for(12);
  // (k5_one_elem_per_sm() == 0, test hook only: no small-problem variants anywhere.)
  const bool small = kf_small(tiles, a.gsize, p.sms) && k5_one_elem_per_sm() != 0;
  if (small) tiles = tiles_for(10);
  const dim3 grid(blocks_for(tiles, 1), pack_split(tiles, a.gsize, p.sms));
  const bool w2 = pack_words(p.N) == 2;  // v1.14 §3.4.1
  // Issue 21 task 28: the KF twins (kff64, kfaff) for the sm_90 emitter sets and the small descriptor capacity only (seq_kf_twin)
  const int kf = (kSeqSupported & (kSeqKfF64 | kSeqKfAff)) != 0 && Cap == kK0SmallModes ? seq_kf(seq_bits(p)) : 0;
  const auto run = [&](auto E, auto W) {
    with_pack_seq<decltype(W)::value>(p, [&](auto S) {
      constexpr int kE = decltype(E)::value, kW = decltype(W)::value, kS = decltype(S)::value;
      [[maybe_unused]] const int ran = seq_kf_twin(kW, kS) ? kf : 0;
#ifdef IMD_BUILD_TEST_HOOKS
      test_note_kf_launch(kE, ran);
#endif
      if constexpr (seq_kf_twin(kW, kS) && Cap == kK0SmallModes && (kSeqSupported & (kSeqKfF64 | kSeqKfAff)) != 0) {
        switch (kf) {
          case 1: kf_scale_pack<Cap, kE, kW, kS, 1><<<grid, kThreads, 0, stream>>>(a); return;
          case 2: kf_scale_pack<Cap, kE, kW, kS, 2><<<grid, kThreads, 0, stream>>>(a); return;
          case 3: kf_scale_pack<Cap, kE, kW, kS, 3><<<grid, kThreads, 0, stream>>>(a); return;
          default: break;
        }
      }
      kf_scale_pack<Cap, kE, kW, kS><<<grid, kThreads, 0, stream>>>(a);
    });
  };
  using I4 = std::integral_constant<int, 4>;
  using I16 = std::integral_constant<int, 16>;
  using I2 = std::integral_constant<int, 2>;
  using I3 = std::integral_constant<int, 3>;
  if (small) {
    if (w2) run(I4{}, I2{});
    else run(I4{}, I3{});
  } else {
    if (w2) run(I16{}, I2{});
    else run(I16{}, I3{});
  }
  return cudaPeekAtLastError() == cudaSuccess ? IMD_STATUS_SUCCESS : IMD_STATUS_CUDA_ERROR;
}

// ---- KL: K1 + group 1's K2 / K3 of ONE operand in one launch (DESIGN v1.6 §4) ------------
//
// For plans without KF (k_hat > kKfKMax), per operand with its fused_large bit (analysis.hpp
// fused_large). A block of 4096 / E threads owns whole rows: a tile of th rows by tk k-bar
// (th tk = kTileElems, the k23_pack tile, shared-memory layout and read phase; reading along
// k-bar tk = pow2 >= k_hat up to 4096, reading along rows th = 8), and a row of k_hat spans
// nc = ceil(k_hat / tk) chunks of tk. In every chunk each thread works on E consecutive k-bar
// of one row (E = 8, or 4 for rows of more than two chunks; a row's tk / E threads are
// consecutive lanes, of one warp or of consecutive warps). Per tile:
//   pass 1  chunks 0 .. nc-1 gathered into shared memory: the flag and gamma (max ilogb);
//           chunk 0 is kept in registers, chunk nc-1 stays in shared memory;
//   reduce  per row over its threads (warp shuffles, a shared-memory combine across warps);
//   pass 2  S over chunk 0 (registers), chunk nc-1 (shared memory), then chunks nc-2 .. 1
//           re-read, most recently read first (L2); sigma = largest_u(S) - gamma: exactly
//           K1's integers (max, or, exact u128 sum: order-independent);
//   pass 3  the residues of every slot of group 1, as K2 / K3: chunk 0 (registers), chunk 1
//           (in shared memory after pass 2, or the last chunk if nc = 2), then chunks
//           2 .. nc-1 re-read;
//   sigma and the flag are stored by the row's first thread.
// Offsets: v_bat / v_row from the vec region (written by K0, which has retired: KL is its own
// launch, spec Pipeline neg_large_with_k0), and v_k likewise, or h * stride when the operand's
// K modes form one run (host/analysis.hpp k_affine_of). One CTA computes, uses and stores a
// row's sigma: no block reads what another block of this launch writes (neg_large_row_split).
// KL_B then zeroes RB rows n..n_hat-1 of group 1, grid-strided (as k23_zero_rows).

struct LargeArgs {
  Operand op;                      // vectors: the vec region or the plan's resident copy
  int64_t b, k, k_hat, rows_pad, radix;
  int64_t k_stride;                // k_affine: v_k[h] = h * k_stride
  int k_affine, along_rows, lg_th, gsize, trunc;
  int16_t* sigma;                  // [lambda][rows]
  uint8_t* flag;                   // [lambda][rows]
  int8_t* R;                       // [s][lambda][rows_pad][k_hat], group 1: modulus = slot s
  uint64_t rhs[4];
  int rhs_bits, lhs_shift;
  // Issue 23 (kSeqKlWarp): the launch-invariant 64-bit scalars the kernel derives from the arguments (host: kl_launch), appended so that no
  // earlier field moves (the kernels without the bit ignore them). D = b rows / radix, n_d = ceil(D / th), tiles = radix n_d, nc = ceil(k_hat / tk).
  int64_t D, n_d, tiles, nc;
  int64_t plane;  // issue 21 (klwarp + E1): b rows_pad k_hat, the distance between two moduli's planes of R
};

__device__ __forceinline__ void scan_bits(uint64_t bits, int& gmax, unsigned& fl) {
  if (non_finite(bits)) fl = 1;
  else if (finite_nonzero(bits)) gmax = max(gmax, ilogb_bits(bits));
}

// ---- Issue 23: KL fixed-part variants (host/seq_config.hpp kSeqKlWarp / kSeqKlLoad / kSeqKlShape, docs/NOTES-23.md) ----
// Kb (template value of kl_scale_pack): bit 0 klwarp, bit 1 klload; Kb = 0 is the original kernel (its SASS is unchanged:
// tools/sass_ident.sh). klshape is the launch's E (16 values per thread).
constexpr int kKlWarp = 1, kKlLoad = 2, kKlF64 = 4;  // kKlF64 (issue 21 'klf64', sm_90): gamma from the high words, S filtered in binary64
// Issue 21 task 20 (memory-level parallelism, sm_90 long rows): kKlCs, R stored evict-first (st.global.cs), so the rows stay in L2 for passes 2 / 3.
// The launch keeps it only on Kb 7 with E = 4, W = 2. (An L2 prefetch of pass 1, 'klpf', was measured and dropped: H200 job 15526028, pass 1 is
// bandwidth-bound across the SMs, not latency-bound per SM; immerdink-eval analysis/20261110-k15/findings.md.)
constexpr int kKlCs = 8;

// Section timers (compile-time knob IMD_KL_TIMERS = 1 / 2, CMake IMMERDINK_KL_TIMERS; OFF by default and then nothing below exists in any kernel).
// Lane 0 of every warp stamps clock64() at the section boundaries and adds the elapsed cycles of the section to a shared counter; thread 0 adds a CTA's
// counters to g_kl_timers at its end. The numbers are SUMS over warps (warp-cycles), so section / sum of sections is the split of a warp's
// time (barrier waits are inside the section that ends at the barrier); kKltLife is the sum of the CTAs' lifetimes (thread 0).
// Level 2 also times the modulus loop's emit and its store separately (two stamps per modulus: perturbs that loop).
#ifdef IMD_KL_TIMERS
enum KlSec { kKltSetup, kKltLoad, kKltRed1, kKltSsum, kKltRed2, kKltSigma, kKltReload, kKltQuant, kKltEmit, kKltStore, kKltTail,
             kKltWarpTiles, kKltCtas, kKltLife, kKltSlots = 16 };
__device__ unsigned long long g_kl_timers[kKltSlots];
#define KLT_DECL() \
  __shared__ unsigned long long s_tm[kKltSlots]; \
  long long t_prev = 0, t_life = 0
#define KLT_INIT() \
  do { if (tid < kKltSlots) s_tm[tid] = 0; t_life = clock64(); __syncthreads(); } while (0)
#define KLT_BEGIN() do { t_prev = clock64(); } while (0)
#define KLT(sec) \
  do { if (lane == 0) { const long long t_now = clock64(); atomicAdd(&s_tm[sec], static_cast<unsigned long long>(t_now - t_prev)); t_prev = t_now; } } while (0)
#define KLT_TILE() do { if (lane == 0) atomicAdd(&s_tm[kKltWarpTiles], 1ull); } while (0)
#define KLT_END() \
  do { __syncthreads(); if (tid == 0) { s_tm[kKltCtas] = 1; s_tm[kKltLife] = static_cast<unsigned long long>(clock64() - t_life); } \
       __syncthreads(); if (tid < kKltSlots) atomicAdd(&g_kl_timers[tid], s_tm[tid]); } while (0)
#else
#define KLT_DECL() static_assert(true, "")
#define KLT_INIT() do {} while (0)
#define KLT_BEGIN() do {} while (0)
#define KLT(sec) do {} while (0)
#define KLT_TILE() do {} while (0)
#define KLT_END() do {} while (0)
#endif

template <int E, int W, int Seq = 0, int Kb = 0>  // values per thread: 8 (512 threads, 2 CTAs per SM) or 4 (1024
                         // threads), or 16 (256 threads; klshape); W: v1.14 §3.4.1 pack_words(N); Seq: sequence set; Kb: the fixed-part cuts
__global__ void __launch_bounds__(kTileElems / E, E == 4 ? 1 : 2)
    kl_scale_pack(const __grid_constant__ LargeArgs a) {
  constexpr int T = kTileElems / E, kLgE = E == 16 ? 4 : E == 8 ? 3 : 2;
  constexpr bool kWarp = (Kb & kKlWarp) != 0, kDirect = (Kb & kKlLoad) != 0, kF64 = (Kb & kKlF64) != 0;
  constexpr bool kCs = (Kb & kKlCs) != 0;
  static_assert(!kF64 || kWarp, "klf64 takes the per-row sigma of klwarp");
  __shared__ uint64_t tile[kDirect ? 1 : kTileSmem];  // kDirect: no gather tile
  __shared__ double s_wd[kF64 ? T / 32 : 1];          // klf64: per warp square sums
  __shared__ int64_t s_base[kTileRowsMax];  // v_bat[lambda] + v_row[r]
  __shared__ bool s_valid[kTileRowsMax];
  __shared__ int s_wg[T / 32];
  __shared__ unsigned s_wf[T / 32];
  __shared__ u128 s_ws[T / 32];
  __shared__ int64_t s_rho[kWarp ? kTileRowsMax : 1];  // kWarp: per row rho and the output offset of its first element, computed once per tile
  __shared__ int64_t s_dst[kWarp ? kTileRowsMax : 1];
  __shared__ int s_sigma[kWarp ? kTileRowsMax : 1];    // kWarp: sigma of the row, from one warp
  KLT_DECL();
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  KLT_INIT();
  const int lg_th = a.lg_th, th = 1 << lg_th, lg_tk = 12 - lg_th, tk = 1 << lg_tk;
  const int pitch = tk + tk / kVec + 1;
  const int G = tk / E, Gw = G < 32 ? G : 32;  // threads per row; G | 32 or 32 | G
  const int nw = G > 32 ? G / 32 : 1, w0 = warp & ~(nw - 1);  // the row's warps (G > 32)
  const int dl = tid >> (lg_tk - kLgE), hl = (tid & (G - 1)) * E;  // this thread: row, k-bar
  const uint64_t* mine = tile + dl * pitch + hl + hl / kVec;
  int64_t rows = a.op.rows, D, n_d, tiles, nc;
  if constexpr (kWarp) {  // from the host (LargeArgs): no per-thread 64-bit divisions
    D = a.D, n_d = a.n_d, tiles = a.tiles, nc = a.nc;
  } else {
    D = a.b * rows / a.radix;
    n_d = (D + th - 1) >> lg_th, tiles = a.radix * n_d;
    nc = (a.k_hat + tk - 1) >> lg_tk;
  }
  const int64_t plane = a.b * a.rows_pad * a.k_hat;
  for (int64_t t = blockIdx.x; t < tiles; t += gridDim.x) {  // block-uniform
    KLT_BEGIN();
    KLT_TILE();
    [[maybe_unused]] int64_t lo = 0, d0 = 0;
    if constexpr (!kWarp) {
      const int64_t dt = t % n_d;
      lo = t / n_d, d0 = dt << lg_th;
    }
    if (tid < th) {
      if constexpr (kWarp) {  // the row info once per row (th threads), including everything the stores need
        int64_t dt, lam, r;
        divmod(t, n_d, &lo, &dt);
        const int64_t d = (dt << lg_th) + tid;
        const bool valid = d < D;
        s_valid[tid] = valid;
        if (valid) {
          const int64_t rho = lo + a.radix * d;
          divmod(rho, rows, &lam, &r);
          s_base[tid] = a.op.v_bat[lam] + a.op.v_row[r];
          s_rho[tid] = rho;
          s_dst[tid] = (lam * a.rows_pad + r) * a.k_hat;
        }
      } else {
        const int64_t d = d0 + tid;
        const bool valid = d < D;
        s_valid[tid] = valid;
        if (valid) {
          int64_t lam, r;
          divmod(lo + a.radix * d, rows, &lam, &r);
          s_base[tid] = a.op.v_bat[lam] + a.op.v_row[r];
        }
      }
    }
    __syncthreads();
    KLT(kKltSetup);
    // kDirect (unit-stride k, host-checked): this thread's E consecutive k-bar of chunk c straight from global memory into registers,
    // 16-byte loads when the address is aligned and the E values are inside the row, else per element (zero outside the operand as the gather)
    [[maybe_unused]] const bool row_ok = s_valid[dl];
    [[maybe_unused]] const double* const row_p = row_ok ? a.op.X + s_base[dl] : nullptr;
    const auto fetch = [&](int64_t c, uint64_t (&bits)[E]) {
      const int64_t h = (c << lg_tk) + hl;
      if (!row_ok) {
#pragma unroll
        for (int e = 0; e < E; ++e) bits[e] = 0;
        return;
      }
      const double* p = row_p + h;
      if (h + E <= a.k && (reinterpret_cast<uintptr_t>(p) & 15) == 0) {
#pragma unroll
        for (int j = 0; j < E / 2; ++j) {
          const double2 v = *reinterpret_cast<const double2*>(p + 2 * j);
          bits[2 * j] = to_bits(v.x), bits[2 * j + 1] = to_bits(v.y);
        }
      } else {
#pragma unroll
        for (int e = 0; e < E; ++e) bits[e] = h + e < a.k ? to_bits(p[e]) : 0;
      }
    };
    // Gather chunk c into the tile (zero outside the operand), coalesced as in k23_pack.
    const auto load = [&](int64_t c) {
      const int64_t h0 = c << lg_tk, h_end = a.k - h0;
#pragma unroll 4
      for (int it = 0; it < E; ++it) {
        const int q = tid + it * T;
        const int ql = a.along_rows ? (q & (th - 1)) : (q >> lg_tk);
        const int qh = a.along_rows ? (q >> lg_th) : (q & (tk - 1));
        uint64_t v = 0;
        if (s_valid[ql] && qh < h_end) {
          const int64_t h = h0 + qh;
          v = to_bits(a.op.X[s_base[ql] + (a.k_affine ? h * a.k_stride : a.op.v_k[h])]);
        }
        tile[ql * pitch + qh + qh / kVec] = v;
      }
    };
    uint64_t r0[E];
    int gmax = INT_MIN;
    unsigned fl = 0;
    int sigma = 0;  // zero row (all entries zero or non-finite): sigma := 0
    bool exact = true;  // block-uniform: the exact passes below run (always without klf64)
    if constexpr (kF64) {
      // klf64 (issue 21, sm_90; numerics.cuh largest_u_filtered): the same loads in the same order as the exact passes (so pass 3 finds r0
      // and the tile as they leave them), with cheap bodies. Pass 1: the max |high word| and the OR of the low words. A non-finite entry has
      // |hi| >= 0x7FF00000, a finite one less, so fl is exact; when the max is a normal number's, gamma is its exponent field - 1023.
      uint32_t ghi = 0, lor = 0;
      const auto scan_hw = [&](const uint64_t (&bb)[E]) {
#pragma unroll
        for (int e = 0; e < E; ++e) {
          ghi = max(ghi, static_cast<uint32_t>(bb[e] >> 32) & 0x7FFFFFFFu);
          lor |= static_cast<uint32_t>(bb[e]);
        }
      };
      if constexpr (kDirect) {
        fetch(0, r0);
      } else {
        load(0);
        __syncthreads();
#pragma unroll
        for (int e = 0; e < E; ++e) r0[e] = mine[e];
      }
      scan_hw(r0);
      for (int64_t c = 1; c < nc; ++c) {
        uint64_t bits[E];
        if constexpr (kDirect) {
          fetch(c, bits);
        } else {
          __syncthreads();  // every thread has taken chunk c - 1
          load(c);
          __syncthreads();
#pragma unroll
          for (int e = 0; e < E; ++e) bits[e] = mine[e];
        }
        scan_hw(bits);
      }
      KLT(kKltLoad);
      for (int o = Gw / 2; o > 0; o /= 2) {
        ghi = max(ghi, __shfl_xor_sync(0xffffffffu, ghi, o));
        lor |= __shfl_xor_sync(0xffffffffu, lor, o);
      }
      if (G > 32) {  // block-uniform
        if (lane == 0) s_wg[warp] = static_cast<int>(ghi), s_wf[warp] = lor;
        __syncthreads();
        uint32_t g2 = lane < nw ? static_cast<uint32_t>(s_wg[w0 + lane]) : 0u, f2 = lane < nw ? s_wf[w0 + lane] : 0u;
        for (int o = nw >> 1; o > 0; o >>= 1) {
          g2 = max(g2, __shfl_xor_sync(0xffffffffu, g2, o));
          f2 |= __shfl_xor_sync(0xffffffffu, f2, o);
        }
        ghi = __shfl_sync(0xffffffffu, g2, 0), lor = __shfl_sync(0xffffffffu, f2, 0);
      }
      KLT(kKltRed1);
      // Row classes (row-uniform values): normal max -> filtered; all entries +-0 -> zero row (sigma 0, as the exact path); otherwise
      // (a non-finite entry, or the largest finite entry subnormal: then the low words decide, [5e-324] has hi = 0) -> the exact path.
      fl = ghi >= 0x7FF00000u ? 1u : 0u;
      const bool normal = fl == 0 && ghi >= 0x00100000u;
      bool need = !normal && (ghi != 0 || lor != 0);
      if (normal) gmax = static_cast<int>(ghi >> 20) - 1023;
      // pass 2: y = x 2^(30 - gamma) by two exact power-of-two multiplies (s1, s2 in [-497, 526]), acc = fma(y, y, acc); every op _rn
      const int s = normal ? 30 - gmax : 0, s1 = s >> 1;
      const double f1 = pow2_double(s1), f2 = pow2_double(s - s1);
      double acc = 0.0;
      const auto sq_hw = [&](const uint64_t (&bb)[E]) {
        if (normal) {
#pragma unroll
          for (int e = 0; e < E; ++e) {
            const double y = __dmul_rn(__dmul_rn(__longlong_as_double(static_cast<long long>(bb[e])), f1), f2);
            acc = __fma_rn(y, y, acc);
          }
        }
      };
      sq_hw(r0);
      if (nc > 1) {
        if constexpr (kDirect) {  // chunks re-read from global memory (L1 / L2), the last one first
          for (int64_t c = nc - 1; c >= 1; --c) {
            uint64_t bits[E];
            fetch(c, bits);
            sq_hw(bits);
          }
        } else {
          for (int64_t c = nc - 1; c >= 1; --c) {  // chunk nc - 1 is still in shared memory
            if (c < nc - 1) {
              __syncthreads();
              load(c);
              __syncthreads();
            }
            uint64_t bits[E];
#pragma unroll
            for (int e = 0; e < E; ++e) bits[e] = mine[e];
            sq_hw(bits);
          }
        }
      }
      KLT(kKltSsum);
      // xor butterflies: both partners add the same two doubles (commutative), so every lane of a row ends with the same bits
      for (int o = Gw / 2; o > 0; o /= 2) acc = __dadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
      int u = 0;
      if (G > 32) {
        if (lane == 0) s_wd[warp] = acc;
        __syncthreads();
        KLT(kKltRed2);
        if (warp == w0) {  // the row's first warp: one filter per row
          double v = lane < nw ? s_wd[w0 + lane] : 0.0;
          for (int o = nw >> 1; o > 0; o >>= 1) v = __dadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
          if (lane == 0) {
            if (normal && !largest_u_filtered(v, a.k_hat, a.lhs_shift, a.rhs, a.rhs_bits, &u)) need = true;
            s_sigma[dl] = normal ? u - gmax : 0;
          }
        }
      } else {
        KLT(kKltRed2);
        if ((lane & (Gw - 1)) == 0 && normal && !largest_u_filtered(acc, a.k_hat, a.lhs_shift, a.rhs, a.rhs_bits, &u)) need = true;
        sigma = __shfl_sync(0xffffffffu, normal ? u - gmax : 0, lane & ~(Gw - 1));
      }
      exact = __syncthreads_or(need) != 0;  // also the barrier after s_sigma
      if (G > 32) sigma = s_sigma[dl];
      KLT(kKltSigma);
    }
    if (exact) {  // block-uniform
    gmax = INT_MIN, fl = 0, sigma = 0;
    // pass 1: flag and gamma; chunk 0 into registers
    if constexpr (kDirect) {
      fetch(0, r0);
    } else {
      load(0);
      __syncthreads();
#pragma unroll
      for (int e = 0; e < E; ++e) r0[e] = mine[e];
    }
#pragma unroll
    for (int e = 0; e < E; ++e) scan_bits(r0[e], gmax, fl);
    for (int64_t c = 1; c < nc; ++c) {
      if constexpr (kDirect) {
        uint64_t bits[E];
        fetch(c, bits);
#pragma unroll
        for (int e = 0; e < E; ++e) scan_bits(bits[e], gmax, fl);
      } else {
        __syncthreads();  // every thread has taken chunk c - 1
        load(c);
        __syncthreads();
#pragma unroll
        for (int e = 0; e < E; ++e) scan_bits(mine[e], gmax, fl);
      }
    }
    KLT(kKltLoad);
    for (int o = Gw / 2; o > 0; o /= 2) {
      gmax = max(gmax, __shfl_xor_sync(0xffffffffu, gmax, o));
      fl |= __shfl_xor_sync(0xffffffffu, fl, o);
    }
    if (G > 32) {  // block-uniform
      if (lane == 0) s_wg[warp] = gmax, s_wf[warp] = fl;
      __syncthreads();
      if constexpr (kWarp) {  // lane l of every warp takes the row's warp l, then a shuffle reduction over the nw lanes
        int g2 = lane < nw ? s_wg[w0 + lane] : INT_MIN;
        unsigned f2 = lane < nw ? s_wf[w0 + lane] : 0u;
        for (int o = nw >> 1; o > 0; o >>= 1) {
          g2 = max(g2, __shfl_xor_sync(0xffffffffu, g2, o));
          f2 |= __shfl_xor_sync(0xffffffffu, f2, o);
        }
        gmax = __shfl_sync(0xffffffffu, g2, 0), fl = __shfl_sync(0xffffffffu, f2, 0);
      } else {
        for (int w = w0; w < w0 + nw; ++w) gmax = max(gmax, s_wg[w]), fl |= s_wf[w];
      }
    }
    KLT(kKltRed1);
    // pass 2: S (exact, order-independent) from registers, shared memory, then L2
    const bool live = gmax != INT_MIN;  // the row has a finite nonzero entry
    u128 S = 0;
    if (live) {
#pragma unroll
      for (int e = 0; e < E; ++e)
        if (finite_nonzero(r0[e])) S += square_term_n(r0[e], gmax);
    }
    if (nc > 1) {
      if constexpr (kDirect) {  // chunks re-read from global memory (L1 / L2), the last one first
        for (int64_t c = nc - 1; c >= 1; --c) {
          uint64_t bits[E];
          fetch(c, bits);
          if (live) {
#pragma unroll
            for (int e = 0; e < E; ++e)
              if (finite_nonzero(bits[e])) S += square_term_n(bits[e], gmax);
          }
        }
      } else {
        if (live) {  // chunk nc - 1, still in shared memory
#pragma unroll
          for (int e = 0; e < E; ++e) {
            const uint64_t bits = mine[e];
            if (finite_nonzero(bits)) S += square_term_n(bits, gmax);
          }
        }
        for (int64_t c = nc - 2; c >= 1; --c) {
          __syncthreads();
          load(c);
          __syncthreads();
          if (live) {
#pragma unroll
            for (int e = 0; e < E; ++e) {
              const uint64_t bits = mine[e];
              if (finite_nonzero(bits)) S += square_term_n(bits, gmax);
            }
          }
        }
      }
    }
    KLT(kKltSsum);
    for (int o = Gw / 2; o > 0; o /= 2) S += shfl_xor_u128(S, o);
    if constexpr (kWarp) {
      if (G > 32) {
        if (lane == 0) s_ws[warp] = S;
        __syncthreads();
        KLT(kKltRed2);
        if (warp == w0) {  // the row's first warp: lane l takes warp l's S, shuffle reduction, ONE largest_u per row, to shared memory
          u128 v = lane < nw ? s_ws[w0 + lane] : 0;
          for (int o = nw >> 1; o > 0; o >>= 1) v += shfl_xor_u128(v, o);
          if (lane == 0) s_sigma[dl] = live ? largest_u(v, a.lhs_shift, a.rhs, a.rhs_bits) - gmax : 0;
        }
        __syncthreads();
        sigma = s_sigma[dl];
      } else {
        KLT(kKltRed2);
        if ((lane & (Gw - 1)) == 0 && live) sigma = largest_u(S, a.lhs_shift, a.rhs, a.rhs_bits) - gmax;
        sigma = __shfl_sync(0xffffffffu, sigma, lane & ~(Gw - 1));
      }
    } else {
      if (G > 32) {
        if (lane == 0) s_ws[warp] = S;
        __syncthreads();
        S = 0;
        for (int w = w0; w < w0 + nw; ++w) S += s_ws[w];
      }
      KLT(kKltRed2);
      // sigma by the first lane of the row's piece in this warp, broadcast within the warp
      if ((lane & (Gw - 1)) == 0 && live) sigma = largest_u(S, a.lhs_shift, a.rhs, a.rhs_bits) - gmax;
      sigma = __shfl_sync(0xffffffffu, sigma, lane & ~(Gw - 1));
    }
    }  // exact
    const bool valid = s_valid[dl];
    int64_t dst_off = 0;  // (lambda rows_pad + r) k_hat + hl
    if (valid) {
      if constexpr (kWarp) {
        if ((tid & (G - 1)) == 0) {  // range certified (cert_shift_range)
          const int64_t rho = s_rho[dl];
          a.sigma[rho] = static_cast<int16_t>(sigma);
          a.flag[rho] = static_cast<uint8_t>(fl);
        }
        dst_off = s_dst[dl] + hl;
      } else {
        const int64_t rho = lo + a.radix * (d0 + dl);
        if ((tid & (G - 1)) == 0) {  // range certified (cert_shift_range)
          a.sigma[rho] = static_cast<int16_t>(sigma);
          a.flag[rho] = static_cast<uint8_t>(fl);
        }
        int64_t lam, r;
        divmod(rho, rows, &lam, &r);
        dst_off = (lam * a.rows_pad + r) * a.k_hat + hl;
      }
    }
    KLT(kKltSigma);
    // pass 3: residues of every slot of group 1 (K padding h in [k, k_hat) is zero)
    const auto emit = [&](const uint64_t (&bits)[E], int64_t c) {
      KLT(kKltReload);
      if (valid && (c << lg_tk) + hl < a.k_hat) {  // k_hat is a multiple of 16
        PackEmitterT<E, W, Seq> em;
        em.load(bits, sigma, a.trunc != 0);
        KLT(kKltQuant);
        int8_t* dst = a.R + dst_off + (c << lg_tk);
#if defined(IMD_KL_TIMERS) && IMD_KL_TIMERS >= 2
        {  // the loop of store_slots with a stamp between the emit and its store
          int8_t* d = dst;
          for (int s = 0; s < a.gsize; ++s, d += plane) {
            uint32_t w[E / 4];
            em.emit(s, w);
            KLT(kKltEmit);
            if constexpr (E == 16) *reinterpret_cast<uint4*>(d) = make_uint4(w[0], w[1], w[2], w[3]);
            else if constexpr (E == 8) *reinterpret_cast<uint2*>(d) = make_uint2(w[0], w[1]);
            else *reinterpret_cast<uint32_t*>(d) = w[0];
            KLT(kKltStore);
          }
        }
#else
        if constexpr (kWarp && PackEmitterT<E, W, Seq>::kE1) store_slots_stepped<PackEmitterT<E, W, Seq>, kCs>(em, a.gsize, dst, a.plane);  // issue 21: plane from the host
        else store_slots(em, 0, 0, a.gsize, dst, plane);
        KLT(kKltEmit);
#endif
      }
    };
    emit(r0, 0);
    for (int64_t c = 1; c < nc; ++c) {
      uint64_t bits[E];
      if constexpr (kDirect) {
        fetch(c, bits);
      } else {
        if (c > 1) {  // chunk 1 is in shared memory after pass 2
          __syncthreads();
          load(c);
          __syncthreads();
        }
#pragma unroll
        for (int e = 0; e < E; ++e) bits[e] = mine[e];
      }
      emit(bits, c);
    }
    if constexpr (kWarp) {
      if (t + int64_t{gridDim.x} < tiles) __syncthreads();  // the tile and the row info are reused by the next tile (none after the last)
    } else {
      __syncthreads();  // the tile and the row info are reused by the next tile
    }
    KLT(kKltTail);
  }
  KLT_END();
  // B rows n..n_hat-1 of every (slot, lambda) of group 1: zero (as k23_zero_rows)
  if (a.rows_pad > rows) {
    const int64_t gt = blockIdx.x * int64_t{T} + tid, gs = int64_t{gridDim.x} * T;
    const int64_t pad_vecs = (a.rows_pad - rows) * a.k_hat / kVec;
    for (int64_t idx = gt; idx < int64_t{a.gsize} * a.b * pad_vecs; idx += gs) {
      const int64_t v = idx % pad_vecs, sl = idx / pad_vecs;
      *reinterpret_cast<uint4*>(a.R + (sl * a.rows_pad + rows) * a.k_hat + v * kVec) =
          make_uint4(0, 0, 0, 0);
    }
  }
}

// kl_scale_pack's Kb for a launch (kb: bit 0 klwarp, bit 1 the direct loads: klload for E = 8 / 16, kllong for E = 4, decided by the host).
template <int E, int W, int S>
void launch_kl_kb(int kb, unsigned grid, cudaStream_t stream, const LargeArgs& a) {
  constexpr unsigned T = kTileElems / E;
  if ((kb & kKlWarp) == 0) kb &= ~kKlF64;  // klf64 takes klwarp's per-row sigma
  // klcs (issue 21 task 20): only the sm_90 long-row kernel with klwarp + the direct loads + klf64 has the twin
  if (!(E == 4 && W == 2) || (kb & 7) != (kKlWarp | kKlLoad | kKlF64)) kb &= 7;
  if constexpr ((kSeqSupported & kSeqKl) == 0) kb &= kKlWarp;  // only a piece of a pack asks for it there (KlPiece)
#ifdef IMD_BUILD_TEST_HOOKS
  test_note_kl_launch(E, kb);
#endif
  if constexpr ((kSeqSupported & kSeqKl) != 0) {
    switch (kb) {
      case 1: kl_scale_pack<E, W, S, 1><<<grid, T, 0, stream>>>(a); return;
      case 2: kl_scale_pack<E, W, S, 2><<<grid, T, 0, stream>>>(a); return;
      case 3: kl_scale_pack<E, W, S, 3><<<grid, T, 0, stream>>>(a); return;
      // klf64 (bit 2) only with klwarp (seq_kl_kb never sets it alone)
      case 5: kl_scale_pack<E, W, S, 5><<<grid, T, 0, stream>>>(a); return;
      case 7: kl_scale_pack<E, W, S, 7><<<grid, T, 0, stream>>>(a); return;
      default: break;
    }
    if constexpr (E == 4 && W == 2) {  // klcs (8) on Kb 7
      if (kb == 15) { kl_scale_pack<E, W, S, 15><<<grid, T, 0, stream>>>(a); return; }
    }
  } else if (kb == kKlWarp) {
    kl_scale_pack<E, W, S, 1><<<grid, T, 0, stream>>>(a);
    return;
  }
  kl_scale_pack<E, W, S, 0><<<grid, T, 0, stream>>>(a);
}

// Issue 82 (DESIGN §6b.12): KL on a piece of a pack. The klwarp kernels take the launch's row and tile
// counts from the host (D, n_d, tiles, nc), so b and rows_pad only give them the distance between
// planes, b rows_pad k_hat, and the place of row (lambda, r), lambda rows_pad + r; and they zero rows
// only if rows_pad > rows. With these two values both are the whole pack's, and no kernel is new.
// A legal piece has one batch (lambda = 0), or all rows of each of its batches.
struct KlPiece {
  int64_t b, rows_pad;
};
KlPiece kl_piece(const ExecPlan& whole, const ExecPlan& p) {
  return p.b == 1 ? KlPiece{whole.b * whole.m, 1} : KlPiece{whole.b, whole.m};
}

// KL for operand x of the plan (DESIGN v1.6 §4): tile height and grid. piece: see KlPiece.
imd_status_t launch_kl(const ExecPlan& p, int x, const Operand& op, int16_t* sigma, uint8_t* flag,
                       int8_t* R, cudaStream_t stream, const KlPiece* piece = nullptr) {
  LargeArgs a{};
  a.op = op;
  a.b = p.b, a.k = p.k, a.k_hat = p.k_hat;
  a.rows_pad = x == 0 ? p.m : p.n_hat;
  a.radix = p.pack_radix[x];
  a.along_rows = p.pack_along_rows[x] ? 1 : 0;
  a.gsize = std::min(p.g, p.N);
  a.trunc = p.trunc ? 1 : 0;
  a.sigma = sigma, a.flag = flag, a.R = R;
  for (int w = 0; w < 4; ++w) a.rhs[w] = p.rhs[w];
  a.rhs_bits = p.rhs_bits, a.lhs_shift = p.lhs_shift;
  // This operand's K indices form one run: v_k[h] = h * stride (no vector load per element), whatever the other operand's storage order.
  if (const KAffine ka = k_affine_of(p.vec_desc, x); ka.affine) {
    a.k_affine = 1;
    a.k_stride = ka.stride;
  }
  // Tile: along rows 8 rows side by side (64-byte segments); along k-bar tk = pow2 >= k_hat,
  // at most the whole tile (th = 1). The test hook forces 64-row tiles (many chunks per row).
  // (host/analysis.hpp kl_tile_lg_k: the one rule, also used by the performance model.)
  // v1.10: the launch shape is host/analysis.hpp kl_launch (shared with the performance model).
  const KlLaunch L = kl_launch(a.along_rows != 0, p.kl_lg_rows, p.k_hat, p.b, op.rows, a.radix);
  a.lg_th = L.lg_th;
  // Threads per CTA (NOTES-D4 §2): rows held on chip (nc <= 2): 8 values per thread, 512
  // threads, two CTAs per SM; longer rows (chunks re-read from L2): 4 values per thread, 1024
  // threads, one CTA per SM, which also keeps the rows in flight at SMs x th x 8 k_hat bytes
  // (r_bigk 32 MB, r_mm 51 MB: inside the L2 budget of K1, A3).
  const unsigned grid = static_cast<unsigned>(L.grid);
  const bool w2 = pack_words(p.N) == 2;  // v1.14 §3.4.1 (imd_pack: the pack's N)
  // Issue 23 (docs/NOTES-23.md): the fixed-part cuts of the plan's set. klwarp: the kernel takes the launch-invariant 64-bit scalars from here.
  // klload: unit-stride k (this operand's K modes form one run of stride 1, read along k-bar), the rows held on chip (nc <= 2; kllong: longer rows) and a 16-byte aligned operand base;
  // the kernel still checks every thread's address (an odd row offset falls back to per-element loads). klshape: 16 values per thread (256 threads)
  // for the rows held on chip. A bit that does not apply to this operand is simply not taken (the gather / 8 values per thread run).
  int kb = 0;
  bool shape16 = false;
  if constexpr ((kSeqSupported & kSeqKl) != 0) {
    const int sb = seq_bits(p);
    kb = seq_kl_kb(sb) & ~kKlLoad;
    // the direct loads: klload (bit 32) for the rows held on chip, kllong (bit 512, issue 21) for nc > 2 chunks (every pass re-reads the chunks
    // from L1 / L2 there, gather or not, so the direct loads move the same bytes with about a tenth of the gather's instructions)
    if (seq_kl_direct(sb, L.nc) && a.along_rows == 0 && a.k_affine == 1 && a.k_stride == 1 && (reinterpret_cast<uintptr_t>(op.X) & 15) == 0)
      kb |= kKlLoad;
    // klf64: the filter's constants are exact doubles for k_hat < 2^50 (numerics.cuh largest_u_filtered); beyond, the exact passes
    if ((kb & kKlF64) != 0 && p.k_hat >= (int64_t{1} << 50)) kb &= ~kKlF64;
    shape16 = seq_kl_shape(sb) && L.values == 8;
  }
  if (piece != nullptr) {
    kb |= kKlWarp;
    a.b = piece->b, a.rows_pad = piece->rows_pad;
  }
  a.D = p.b * op.rows / a.radix, a.nc = L.nc, a.tiles = L.tiles, a.n_d = L.tiles / a.radix;
  a.plane = a.b * a.rows_pad * a.k_hat;
  const auto run = [&](auto E, auto W) {
    with_pack_seq<decltype(W)::value>(p, [&](auto S) {
      launch_kl_kb<decltype(E)::value, decltype(W)::value, decltype(S)::value>(kb, grid, stream, a);
    });
  };
  using I2 = std::integral_constant<int, 2>;
  using I3 = std::integral_constant<int, 3>;
  if (L.values == 4) {
    if (w2) run(std::integral_constant<int, 4>{}, I2{});
    else run(std::integral_constant<int, 4>{}, I3{});
  } else if (shape16) {
    if (w2) run(std::integral_constant<int, 16>{}, I2{});
    else run(std::integral_constant<int, 16>{}, I3{});
  } else {
    if (w2) run(std::integral_constant<int, 8>{}, I2{});
    else run(std::integral_constant<int, 8>{}, I3{});
  }
  return cudaPeekAtLastError() == cudaSuccess ? IMD_STATUS_SUCCESS : IMD_STATUS_CUDA_ERROR;
}

}  // namespace

// K1 of operand x (0 = A, 1 = B): flags and sigma / tau.
static void launch_k1(const ExecPlan& p, int x, const Operand& op, int16_t* sigma, uint8_t* flag,
                      cudaStream_t stream) {
  ScaleArgs sa{};
  sa.b = p.b, sa.k = p.k, sa.rhs_bits = p.rhs_bits, sa.lhs_shift = p.lhs_shift;
  for (int w = 0; w < 4; ++w) sa.rhs[w] = p.rhs[w];
  sa.op = op;
  sa.sigma = sigma;
  sa.flag = flag;
  const int64_t rows = p.b * sa.op.rows;
  if (p.pack_along_rows[x]) {  // rows are read side by side: tiles as in the pack
    const int64_t radix = p.pack_radix[x], D = rows / radix;
    // 8 rows side by side (64-byte segments, whole sectors) keep the per-block re-read
    // footprint small, so more rows fit in L2 for the second pass.
    const int lg_th = 3;
    const int64_t tiles = radix * ((D + (int64_t{1} << lg_th) - 1) >> lg_th);
    const unsigned blocks =
        k1_blocks(tiles, 8.0 * double(p.k) * double(int64_t{1} << lg_th), p.sms, p.l2_bytes);
    if (int64_t{blocks} < 2 * int64_t{p.sms})
      k1_tiled<1024><<<blocks, 1024, 0, stream>>>(sa, radix, lg_th);
    else
      k1_tiled<kThreads><<<blocks, kThreads, 0, stream>>>(sa, radix, lg_th);
  } else {
    const unsigned blocks = k1_blocks(rows, 8.0 * double(p.k), p.sms, p.l2_bytes);
    if (int64_t{blocks} < 2 * int64_t{p.sms} && rows > int64_t{blocks} && blocks >= unsigned(p.sms) &&
        2.0 * p.sms * 8.0 * double(p.k) <= k1_l2_budget_bytes(p.l2_bytes))
      // Long rows, capped grid: two 512-thread blocks per SM, so one block streams a row
      // while the other is in its reductions / sigma tail (A4, r_bigk). A3: only while the
      // 2 x SMs rows in flight fit the L2 budget; beyond it (r_mm: 400 KB rows, 102 MB in
      // flight) the second pass missed L2 and K1 read the operand twice from DRAM.
      k1_scale<512><<<2 * p.sms, 512, 0, stream>>>(sa);
    else if (int64_t{blocks} < 2 * int64_t{p.sms}) {
      // A3: rows in flight beyond the L2 budget (x300_100k: 128 rows of 800 KB): walk
      // pass 2 backwards (NOTES-A3 §4; forward is faster while the rows fit: r_mm).
      sa.reverse = double(std::min<int64_t>(blocks, rows)) * 8.0 * double(p.k) > k1_l2_budget_bytes(p.l2_bytes);
      k1_scale<1024><<<blocks, 1024, 0, stream>>>(sa);
      sa.reverse = 0;
    }
    else
      k1_scale<kThreads><<<blocks, kThreads, 0, stream>>>(sa);
  }
  IMD_PROF(stream, x == 0 ? "K1 scale A" : "K1 scale B");
}

int& to_pack_mark_all() {
  static int v = 0;  // only the test hook changes it (K6 marks every row: K6X writes them all)
  return v;
}

int& to_pack_small() {
  static int v = 0;  // only the test hook changes it (which row kernel serves which N)
  return v;
}

int& to_pack_force_tv() {
  static int v = 0;  // only the test hook changes it (K6 reads tv even where the records tg fit)
  return v;
}

int64_t& k5_one_elem_per_sm() {
  static int64_t v = kK5OneElemPerSm;  // only the test hook changes it
  return v;
}

int& k5_elems_override() {
  static int v = 0;  // only the test and benchmark hooks change it
  return v;
}

std::atomic<int>& seq_override() {
  static std::atomic<int> v{-1};  // -1: the plan's set; only the hooks change it
  return v;
}

std::atomic<int>& k5_crt_override() {
  static std::atomic<int> v{-1};  // -1: follow the plan's set (kSeqLimbCrt, host/seq_config.hpp; default), 0: force the integer running CRT, 1: force the sums in binary64 limbs (issue 21); only the hooks change it, relaxed is enough
  return v;
}

#ifdef IMD_BUILD_TEST_HOOKS
namespace {
std::atomic<int64_t> g_k5_fin_launches[8];   // issue 23: launches of the k5fin kernels, [variant]; issue 21: [4 + variant] those of them with k5ro
std::atomic<int64_t> g_k5_launches[2][4];   // [limb CRT?][variant: 0 / 1 / 2 = 1 / 2 / 4 elements per thread, 3 = batch fastest]
template <int N, int Mut>
cudaError_t test_crt_launch(int variant, int e, int64_t count, const uint8_t* W, uint32_t* out) {
  const unsigned grid = static_cast<unsigned>((count + kThreads - 1) / kThreads);
  if (variant == 0) test_crt_elem_kernel<N, 0, false><<<grid, kThreads>>>(W, out, count, e);
  else if (variant == 10) test_crt_elem_kernel<N, 0, true, true><<<grid, kThreads>>>(W, out, count, e);   // the k5fin tail (one carry chain for the final subtraction)
  else if (variant == 11) {   // issue 21 k5ro: the FP64 finish, N <= 17 in a build with the sequence twins
#ifndef IMD_NO_SEQ_TWINS
    if constexpr (imd::constants::kF64Crt.thr[N] > 0.0) test_crt_ro_kernel<N><<<grid, kThreads>>>(W, out, count, e);
    else return cudaErrorInvalidValue;
#else
    return cudaErrorInvalidValue;
#endif
  } else test_crt_elem_kernel<N, Mut, true><<<grid, kThreads>>>(W, out, count, e);
  return cudaGetLastError();
}
template <int N>
cudaError_t test_crt_dispatch(int n, int variant, int e, int64_t count, const uint8_t* W, uint32_t* out) {
  if (n == N) {
    switch (variant) {
      case 0: case 1: case 10: case 11: return test_crt_launch<N, 0>(variant, e, count, W, out);
      case 2: return test_crt_launch<N, 1>(variant, e, count, W, out);
      case 3: return test_crt_launch<N, 2>(variant, e, count, W, out);
      case 4: return test_crt_launch<N, 3>(variant, e, count, W, out);
      case 5: return test_crt_launch<N, 4>(variant, e, count, W, out);
      case 6: return test_crt_launch<N, 5>(variant, e, count, W, out);
      case 7: return test_crt_launch<N, 6>(variant, e, count, W, out);
      case 8: return test_crt_launch<N, 7>(variant, e, count, W, out);
      default: return test_crt_launch<N, 8>(variant, e, count, W, out);
    }
  }
  if constexpr (N < imd::constants::kNMax) return test_crt_dispatch<N + 1>(n, variant, e, count, W, out);
  else return cudaErrorInvalidValue;
}
}  // namespace

cudaError_t test_crt_elem(int N, int variant, int e, int64_t count, const uint8_t* W, uint32_t* out) {
  if (N < imd::constants::kNMin || N > imd::constants::kNMax || variant < 0 || variant > 11 || e < 0 || e > 3 || count < 0)
    return cudaErrorInvalidValue;
  if (count == 0) return cudaSuccess;
  return test_crt_dispatch<imd::constants::kNMin>(N, variant, e, count, W, out);
}

void test_note_k5_launch(bool limb_crt, int variant) {
  g_k5_launches[limb_crt ? 1 : 0][variant].fetch_add(1, std::memory_order_relaxed);
}

void test_note_k5_fin_launch(int variant) { g_k5_fin_launches[variant].fetch_add(1, std::memory_order_relaxed); }

void test_k5_fin_counts(bool reset, int64_t* out) {
  for (int v = 0; v < 8; ++v) out[v] = reset ? g_k5_fin_launches[v].exchange(0) : g_k5_fin_launches[v].load();
}

void test_k5_launch_counts(bool reset, int64_t* out) {
  for (int c = 0; c < 2; ++c)
    for (int v = 0; v < 4; ++v) out[4 * c + v] = reset ? g_k5_launches[c][v].exchange(0) : g_k5_launches[c][v].load();
}

// Issue 23: KL launches by [E = 4 / 8 / 16][Kb 0..15: bit 0 klwarp, bit 1 klload, bit 2 klf64, bit 3 klcs (issue 21)], counted in test builds (a forced bit
// that ran the baseline kernel must be visible).
static std::atomic<int64_t> g_kl_launches[3][16];
void test_note_kl_launch(int E, int kb) { g_kl_launches[E == 4 ? 0 : E == 8 ? 1 : 2][kb & 15].fetch_add(1, std::memory_order_relaxed); }
void test_kl_launch_counts(bool reset, int64_t* out) {
  for (int e = 0; e < 3; ++e)
    for (int k = 0; k < 16; ++k) out[16 * e + k] = reset ? g_kl_launches[e][k].exchange(0) : g_kl_launches[e][k].load();
}
// Issue 21 task 28: KF launches by [E = 4 / 16][Kf 0..3: bit 0 kff64, bit 1 kfaff], counted in test builds (a forced bit that ran the shipped KF shows as Kf 0).
static std::atomic<int64_t> g_kf_launches[2][4];
static std::atomic<int64_t> g_k6_launches[3][2];  // §6j: [load: Byte, Word, Shift][index: tv, tg]
void test_note_k6_launch(int load, bool group) { g_k6_launches[load][group ? 1 : 0].fetch_add(1, std::memory_order_relaxed); }
void test_k6_launch_counts(bool reset, int64_t* out) {
  for (int l = 0; l < 3; ++l)
    for (int g = 0; g < 2; ++g) out[2 * l + g] = reset ? g_k6_launches[l][g].exchange(0) : g_k6_launches[l][g].load();
}
static std::atomic<int64_t> g_k6s_launches;  // §6j "Small N": those of them that ran K6S
void test_note_k6s_launch() { g_k6s_launches.fetch_add(1, std::memory_order_relaxed); }
int64_t test_k6s_launch_count(bool reset) { return reset ? g_k6s_launches.exchange(0) : g_k6s_launches.load(); }
void test_note_kf_launch(int E, int kf) { g_kf_launches[E == 4 ? 0 : 1][kf & 3].fetch_add(1, std::memory_order_relaxed); }
void test_kf_launch_counts(bool reset, int64_t* out) {
  for (int e = 0; e < 2; ++e)
    for (int k = 0; k < 4; ++k) out[4 * e + k] = reset ? g_kf_launches[e][k].exchange(0) : g_kf_launches[e][k].load();
}
// The section timers (IMD_KL_TIMERS, see kl_scale_pack): copies the device sums to out[0..n) (n <= kKltSlots) and optionally zeroes them. Returns the slot count,
// or -1 in a build without the knob.
int test_kl_timers(bool reset, unsigned long long* out, int n) {
#ifdef IMD_KL_TIMERS
  if (cudaDeviceSynchronize() != cudaSuccess) return -2;
  unsigned long long h[kKltSlots];
  if (cudaMemcpyFromSymbol(h, g_kl_timers, sizeof(h)) != cudaSuccess) return -2;
  for (int i = 0; i < n && i < kKltSlots; ++i) out[i] = h[i];
  if (reset) {
    unsigned long long z[kKltSlots] = {};
    if (cudaMemcpyToSymbol(g_kl_timers, z, sizeof(z)) != cudaSuccess) return -2;
  }
  return kKltSlots;
#else
  (void)reset, (void)out, (void)n;
  return -1;
#endif
}
#endif

std::atomic<int>& pad_mutation() {
  static std::atomic<int> v{-1};  // only the test hook imd_test_set_pad_mutation changes it
  return v;
}

imd_status_t k0_generate(const ExecPlan& p, int64_t* vec, cudaStream_t stream) {
  if (p.vec_count == 0) return IMD_STATUS_SUCCESS;
  if (p.vec_desc.modes.size() <= static_cast<size_t>(kK0SmallModes))
    return launch_k0<kK0SmallModes>(p, vec, stream);
  if (p.vec_desc.modes.size() <= static_cast<size_t>(kK0MaxModes))
    return launch_k0<kK0MaxModes>(p, vec, stream);
  return IMD_STATUS_CUDA_ERROR;  // unreachable: at most 4 * 62 fused modes
}

namespace {

// The K4 operands of an emulated call: RA / RB (the workspace's slots, or v1.7 a packed
// operand's residue planes), the W planes, the K4 batch strides (0: the workspace's; a
// packed operand's r k_hat, §6b.4: the B role reads blocks at the pack's stride) and the
// offset per modulus of a residue group's first plane (a packed operand: b batch; the
// workspace's slots: 0, every group reuses them). enqueue_contract's launches and its
// pointer-check pre-pass (k4_check_call) both use this one computation.
struct K4Operands {
  int8_t* R[2] = {nullptr, nullptr};
  uint8_t* W = nullptr;
  int64_t batch[2] = {0, 0};
  int64_t group[2] = {0, 0};
};
K4Operands k4_operands(const ExecPlan& p, void* ws, const void* const* packed) {
  K4Operands o;
  o.R[0] = region<int8_t>(ws, p, Region::RA);
  o.R[1] = region<int8_t>(ws, p, Region::RB);
  o.W = region<uint8_t>(ws, p, Region::W);
  for (int x = 0; x < 2; ++x) {
    if (!(p.packed & (1 << x))) continue;
    auto* base = static_cast<unsigned char*>(const_cast<void*>(packed[x]));
    o.R[x] = reinterpret_cast<int8_t*>(base + p.pack_off[x][kPackRes]);
    o.batch[x] = (x == 0 ? p.m : p.n) * p.k_hat;
    o.group[x] = p.b * o.batch[x];
  }
  return o;
}

// v1.21 §6i.2 stage 2: HWGEMM calls that are not fully affine (and, under the test hook
// imd_test_set_hw_own, fully affine ones too). Sequence (spec/HwGemmPipeline.tla, unslabbed):
// K0 when the vectors are needed and not resident; the FP64 pack of each packed operand (its
// K tail padded: A -0.0, B +0.0); the own GEMM (hw_own.cuh) on k_hat when both operands are
// packed (the pads are read: exact, §6i.4), else on k. alpha = 0: the beta-only kernel.
imd_status_t enqueue_hwgemm_own(const ExecPlan& p, double alpha, const double* A, const double* B,
                                double beta, double* C, void* ws, cudaStream_t stream) {
  IMD_PROF(stream, "begin");
  const HwView& v = p.hw;
  const bool vec_on = v.need_vec;
  int64_t* vec = nullptr;
  if (vec_on) {
    vec = p.vec_resident ? p.vec_dev : region<int64_t>(ws, p, Region::vec);
    if (!p.vec_resident) {
      if (const imd_status_t st = k0_generate(p, vec, stream); st != IMD_STATUS_SUCCESS) return st;
      IMD_PROF(stream, "K0 vec");
    }
  }
  const VecOffsets vo = vec_on ? vec_offsets(p) : VecOffsets{};
  const auto at = [&](int64_t off) -> const int64_t* { return vec_on ? vec + off : nullptr; };

  if (alpha == 0.0) {  // §3.7 beta-only
    if (!vec_on) {  // fully affine (test hook): the strided beta-only kernel
      HwGemmCall hc;
      hc.m = p.m, hc.n = p.n, hc.b = p.b, hc.C = C, hc.ldc = v.acc[2].ld;
      hc.c_j_contig = v.acc[2].row, hc.c_bstride = v.bstride[2], hc.beta = beta;
      return hwgemm_beta(hc, stream);
    }
    OutArgs out{};
    out.C = C, out.c_row = at(vo.c_row), out.c_col = at(vo.c_col), out.c_bat = at(vo.c_bat);
    out.m = p.m, out.n = p.n, out.k = p.k, out.b = p.b, out.alpha = alpha, out.beta = beta;
    k5_beta_only<<<blocks_for(p.b * p.m * p.n), kThreads, 0, stream>>>(out);
    return cudaPeekAtLastError() == cudaSuccess ? IMD_STATUS_SUCCESS : IMD_STATUS_CUDA_ERROR;
  }

  // §6i.3 (spec/HwGemmPipeline.tla SlabSeq): slab s covers K positions [s L, min((s+1) L, k));
  // its packs (into the same PA / PB, sized by one slab, ordered after slab s-1's GEMM on the
  // one stream) then its GEMM, with the caller's beta on slab 0 and beta = 1 after.
  const bool pack[2] = {!v.acc[0].affine, !v.acc[1].affine};
  const int64_t L = p.hw_slab > 0 && p.hw_slab < p.k ? p.hw_slab : p.k;
  for (int64_t h0 = 0; h0 < p.k; h0 += L) {
    const int64_t len = std::min(L, p.k - h0);
    const int64_t k_hat = (len + kHwQ - 1) / kHwQ * kHwQ;
    HwOwnOperand op[2];
    for (int x = 0; x < 2; ++x) {
      const double* src = x == 0 ? A : B;
      const int64_t rows = x == 0 ? p.m : p.n;
      const int64_t* bat = at(x == 0 ? vo.a_bat : vo.b_bat);
      if (pack[x]) {
        HwPackCall pc;
        pc.src = src, pc.bat = bat;
        pc.row = at(x == 0 ? vo.a_row : vo.b_col);
        pc.kk = at(x == 0 ? vo.a_k : vo.b_k) + h0;  // the slab's K offsets
        pc.rows = rows, pc.k = len, pc.k_hat = k_hat;
        pc.b = v.batches[x];  // the first batches[x] entries of bat are all of its offsets
        pc.pad = x == 0 ? -0.0 : 0.0;
        pc.along_rows = p.pack_along_rows[x], pc.radix = p.pack_radix[x];
        pc.dst = region<double>(ws, p, x == 0 ? Region::PA : Region::PB);
        if (const imd_status_t st = hwgemm_pack(pc, stream); st != IMD_STATUS_SUCCESS) return st;
        IMD_PROF(stream, x == 0 ? "HWGEMM pack A" : "HWGEMM pack B");
        op[x] = {pc.dst, k_hat, true, rows * k_hat, nullptr, false, pc.b < p.b ? pc.b : 0};
      } else {
        // in place, from the slab's first K position; a multi-mode batch reads its per-lambda
        // offsets from the vectors
        const int64_t k_step = v.acc[x].row ? 1 : v.acc[x].ld;
        op[x] = {src + h0 * k_step, v.acc[x].ld, v.acc[x].row, v.bstride[x],
                 v.batch_affine ? nullptr : bat, v.bat_even[x], 0};
      }
    }
    HwOwnCall oc;
    oc.m = p.m, oc.n = p.n, oc.b = p.b;
    oc.k = pack[0] && pack[1] ? k_hat : len;
    oc.A = op[0], oc.B = op[1];
    oc.C = C;
    if (v.acc[2].affine) {
      oc.c_si = v.acc[2].row ? v.acc[2].ld : 1;
      oc.c_sj = v.acc[2].row ? 1 : v.acc[2].ld;
    } else {
      oc.c_row = at(vo.c_row), oc.c_col = at(vo.c_col);
    }
    oc.c_bstride = v.bstride[2], oc.c_pair = v.c_pair;
    if (!v.batch_affine) oc.c_bat = at(vo.c_bat);
    oc.alpha = alpha, oc.beta = h0 == 0 ? beta : 1.0;
    oc.tile = p.hw_tile, oc.narrow = p.hw_narrow;
    if (v.stage == 0) {
      const imd_status_t st = hwgemm_own_enqueue(oc, stream);
      IMD_PROF(stream, "HWGEMM gemm");  // the host model's phase name (IMD_PERF_PHASE_HW_GEMM), as stage 1
      if (st != IMD_STATUS_SUCCESS) return st;
      continue;
    }
    // §6i.2 staged C (spec/HwGemmPipeline.tla CStage): per group of v.stage batches the GEMM writes
    // E = RN(alpha D) into PC (dense, batch slowest, beta 0), then the copy stores PC into C with
    // this slab's beta; the next group's GEMM follows the copy on the one stream.
    double* const pc = region<double>(ws, p, Region::PC);
    const int64_t R = v.stage_rows;  // rows per group (copy v2: groups are batches x row blocks)
    for (int64_t z0 = 0; z0 < p.b; z0 += v.stage) {
      for (int64_t r0 = 0; r0 < p.m; r0 += R) {
        const int64_t g = std::min(v.stage, p.b - z0), rr = std::min(R, p.m - r0);
        HwOwnCall gc = oc;
        gc.b = z0 + g, gc.z_begin = z0, gc.c_lam0 = z0;
        gc.m = r0 + rr, gc.i_begin = r0, gc.c_i0 = r0;
        gc.C = pc, gc.c_si = p.n, gc.c_sj = 1, gc.c_bstride = rr * p.n;
        gc.c_row = gc.c_col = gc.c_bat = nullptr, gc.c_pair = true;
        gc.beta = 0.0;
        if (const imd_status_t st = hwgemm_own_enqueue(gc, stream); st != IMD_STATUS_SUCCESS) return st;
        IMD_PROF(stream, "HWGEMM gemm");
        HwCopyCall cc;
        cc.src = pc, cc.m = rr, cc.n = p.n, cc.g = g, cc.z0 = z0, cc.r0 = r0;
        cc.C = C, cc.c_row = at(vo.c_row), cc.c_col = at(vo.c_col), cc.c_bat = at(vo.c_bat);
        cc.c_bstride = v.bstride[2], cc.beta = oc.beta;
        if (const imd_status_t st = hwgemm_copy_c(cc, stream); st != IMD_STATUS_SUCCESS) return st;
        IMD_PROF(stream, "HWGEMM copy C");
      }
    }
  }
  return IMD_STATUS_SUCCESS;
}

// enqueue_contract in two halves (issue 135), so that imd_contract_to_pack can run the front
// half and then write a reader's pack from W in place of the finish. The front half queues
// everything up to the product's residues W in the workspace: K0, K1 / KL / KF, and K2 to K4
// per residue group. It sets `residues` when W is complete and `out` holds K5's arguments;
// it leaves it clear when the call is already done (noop, HWGEMM, beta-only, DIRECT) or failed.
imd_status_t enqueue_front(const ExecPlan& p, double alpha, const double* A, const double* B,
                           double beta, double* C, void* ws, cudaStream_t stream,
                           const void* const* packed, OutArgs& out, bool& residues) {
  residues = false;
  if (p.path == Path::kNoop) return IMD_STATUS_SUCCESS;
  if (p.path == Path::kHwGemm && (!p.hw.fully_affine() || p.hw_route || hw_own_override()))
    return enqueue_hwgemm_own(p, alpha, A, B, beta, C, ws, stream);
  if (p.path == Path::kHwGemm) {  // v1.21 §6i stage 1: fully affine, no workspace, no K0
    HwGemmCall hc;
    hc.m = p.m, hc.n = p.n, hc.k = p.k, hc.b = p.b;
    hc.A = {A, p.hw.acc[0].ld, p.hw.acc[0].row, p.hw.bstride[0]};
    hc.B = {B, p.hw.acc[1].ld, p.hw.acc[1].row, p.hw.bstride[1]};
    hc.C = C, hc.ldc = p.hw.acc[2].ld, hc.c_j_contig = p.hw.acc[2].row;
    hc.c_bstride = p.hw.bstride[2];
    hc.alpha = alpha, hc.beta = beta;
    hc.tile = p.hw_tile, hc.narrow = p.hw_narrow;
    IMD_PROF(stream, "begin");
    if (alpha == 0.0) {
      const imd_status_t st = hwgemm_beta(hc, stream);
      IMD_PROF(stream, "HWGEMM beta-only");
      return st;
    }
    // §6i.3: one GemmUniversal per slab, A and B from the slab's first K position
    const int64_t L = p.hw_slab > 0 && p.hw_slab < p.k ? p.hw_slab : p.k;
    for (int64_t h0 = 0; h0 < p.k; h0 += L) {
      HwGemmCall sc = hc;
      sc.k = std::min(L, p.k - h0);
      sc.A.base = A + h0 * (p.hw.acc[0].row ? 1 : p.hw.acc[0].ld);
      sc.B.base = B + h0 * (p.hw.acc[1].row ? 1 : p.hw.acc[1].ld);
      sc.beta = h0 == 0 ? beta : 1.0;
      const imd_status_t st = hwgemm_enqueue(sc, stream);
      IMD_PROF(stream, "HWGEMM gemm");
      if (st != IMD_STATUS_SUCCESS) return st;
    }
    return IMD_STATUS_SUCCESS;
  }
  // v1.13 §4b.5 (hygiene): the K4 operand-pointer check (debug builds, test hook) of the whole
  // call, before anything is queued: a violation fails the call with nothing launched.
  K4Operands k4o{};
  const bool emulated = p.path == Path::kGemm && alpha != 0.0 && p.k >= 2 && p.k4 != nullptr;
  if (emulated) {
    k4o = k4_operands(p, ws, packed);
    if (const imd_status_t st = k4_check_call(*p.k4, p.N, p.g, k4o.R[0], k4o.R[1], k4o.W,
                                              k4o.group[0], k4o.group[1], k4o.batch[0],
                                              k4o.batch[1], p.k_align);
        st != IMD_STATUS_SUCCESS)
      return st;
  }
  // K0: generate the scatter vectors into ws.vec (IMD_VEC_GENERATE), or use the plan's
  // resident copy (IMD_VEC_RESIDENT: no K0, no vec region).
  IMD_PROF(stream, "begin");
  int64_t* vec = p.vec_resident ? p.vec_dev : region<int64_t>(ws, p, Region::vec);
  // v1.4: with the fused path, KF writes the vectors (and K1's and group 1's outputs).
  const bool use_kf = p.fused && alpha != 0.0;  // p.fused implies the emulated GEMM, k >= 2
  if (!p.vec_resident && !use_kf) {
    if (const imd_status_t st = k0_generate(p, vec, stream); st != IMD_STATUS_SUCCESS) return st;
    IMD_PROF(stream, "K0 vec");
  }
  const VecOffsets vo = vec_offsets(p);

  out = OutArgs{};
  out.A = A;
  out.B = B;
  out.C = C;
  out.a_row = vec + vo.a_row, out.a_k = vec + vo.a_k, out.a_bat = vec + vo.a_bat;
  out.b_k = vec + vo.b_k, out.b_col = vec + vo.b_col, out.b_bat = vec + vo.b_bat;
  out.c_row = vec + vo.c_row, out.c_col = vec + vo.c_col, out.c_bat = vec + vo.c_bat;
  out.m = p.m, out.n = p.n, out.k = p.k, out.b = p.b, out.n_hat = p.n_hat;
  out.N = p.N;
  out.alpha = alpha;
  out.beta = beta;
  const unsigned out_blocks = blocks_for(p.b * p.m * p.n);

  if (alpha == 0.0 || p.k == 0) {  // §3.7 beta-only mode: K1-K4 are not launched
    k5_beta_only<<<out_blocks, kThreads, 0, stream>>>(out);
    IMD_PROF(stream, "K5 beta-only");
    return cudaPeekAtLastError() == cudaSuccess ? IMD_STATUS_SUCCESS : IMD_STATUS_CUDA_ERROR;
  }
  if (p.path == Path::kDirect) {
    k_direct<<<out_blocks, kThreads, 0, stream>>>(out);
    IMD_PROF(stream, "DIRECT");
    return cudaPeekAtLastError() == cudaSuccess ? IMD_STATUS_SUCCESS : IMD_STATUS_CUDA_ERROR;
  }

  // Emulated path.
  auto* sA = region<int16_t>(ws, p, Region::sA);
  auto* sB = region<int16_t>(ws, p, Region::sB);
  auto* fA = region<uint8_t>(ws, p, Region::fA);
  auto* fB = region<uint8_t>(ws, p, Region::fB);
  // v1.7 (DESIGN §6b): a packed operand's sigma, flags and residues come from its packed
  // buffer (only read; the workspace has no sX, fX, RX); k4_operands (also the pre-pass's).
  for (int x = 0; x < 2; ++x) {
    if (!(p.packed & (1 << x))) continue;
    auto* base = static_cast<unsigned char*>(const_cast<void*>(packed[x]));
    (x == 0 ? sA : sB) = reinterpret_cast<int16_t*>(base + p.pack_off[x][kPackSig]);
    (x == 0 ? fA : fB) = reinterpret_cast<uint8_t*>(base + p.pack_off[x][kPackFlag]);
  }
  if (!emulated) k4o = k4_operands(p, ws, packed);  // defensive: here k >= 2 and K4 exists
  int8_t* const RA = k4o.R[0];
  int8_t* const RB = k4o.R[1];
  uint8_t* const W = k4o.W;
  const int64_t* const batch = k4o.batch;
  // The GEMM operand of group g0: the workspace's slots, or the pack's planes g0...
  const auto operand = [&](int x, int g0) -> const int8_t* {
    return k4o.R[x] + int64_t{g0} * k4o.group[x];
  };
  const Operand opA{A, out.a_bat, out.a_row, out.a_k, p.m};
  const Operand opB{B, out.b_bat, out.b_col, out.b_k, p.n};

  if (use_kf) {  // KF: K0 + K1 + group 1's packs
    int64_t* vec_out = p.vec_resident ? nullptr : vec;
    const imd_status_t st =
        p.vec_desc.modes.size() <= static_cast<size_t>(kK0SmallModes)
            ? launch_kf<kK0SmallModes>(p, A, B, ws, vec_out, stream)
            : launch_kf<kK0MaxModes>(p, A, B, ws, vec_out, stream);
    if (st != IMD_STATUS_SUCCESS) return st;
    IMD_PROF(stream, "KF fused");
  } else {  // per operand: K1, or v1.6 KL (K1 + its group-1 pack; analysis.hpp fused_large)
    for (int x = 0; x < 2; ++x) {
      const Operand& op = x == 0 ? opA : opB;
      if (p.packed & (1 << x)) continue;  // v1.7: scaled and packed by imd_pack
      if (p.fused_large & (1 << x)) {
        if (const imd_status_t st = launch_kl(p, x, op, x == 0 ? sA : sB, x == 0 ? fA : fB,
                                              x == 0 ? RA : RB, stream);
            st != IMD_STATUS_SUCCESS)
          return st;
        IMD_PROF(stream, x == 0 ? "KL A" : "KL B");
      } else {
        launch_k1(p, x, op, x == 0 ? sA : sB, x == 0 ? fA : fB, stream);
        if (cudaPeekAtLastError() != cudaSuccess) return IMD_STATUS_CUDA_ERROR;
      }
    }
  }

  // K2 / K3 / K4 per residue group
  for (int g0 = 0; g0 < p.N; g0 += p.g) {
    const int gsize = std::min(p.g, p.N - g0);
    if (use_kf && g0 == 0) {  // group 1 was packed by KF
      if (const imd_status_t st = k4_group(*p.k4, operand(0, g0), operand(1, g0), W, g0, gsize,
                                           stream, batch[0], batch[1]);
          st != IMD_STATUS_SUCCESS)
        return st;
      continue;
    }
    PackArgs pa{};
    pa.b = p.b, pa.k = p.k, pa.k_hat = p.k_hat, pa.g0 = g0, pa.gsize = gsize, pa.trunc = p.trunc;
    for (int x = 0; x < 2; ++x) {
      if (p.packed & (1 << x)) continue;                     // v1.7: its planes are in the pack
      if (g0 == 0 && (p.fused_large & (1 << x))) continue;  // group 1 of x was packed by KL
      pa.op = x == 0 ? opA : opB;
      pa.rows_pad = x == 0 ? p.m : p.n_hat;
      pa.sigma = x == 0 ? sA : sB;
      pa.R = x == 0 ? RA : RB;
      // production: every k-bar < k_hat (zeros past k); the test mutation stops at ceil(k)_16
      const int mutated = pad_mutation().load(std::memory_order_relaxed);
      pa.k_store = mutated == x ? (p.k + 15) / 16 * 16 : p.k_hat;
      pa.radix = p.pack_radix[x];
      pa.along_rows = p.pack_along_rows[x];
      // v1.10: host/analysis.hpp pack_launch (shared with the performance model).
      const PackLaunch L = pack_launch(pa.along_rows, p.b, pa.op.rows, pa.radix, p.k_hat, gsize,
                                       p.sms);
      pa.lg_th = L.lg_th;
      const dim3 grid(static_cast<unsigned>(L.grid_x), static_cast<unsigned>(L.parts));
      if (pack_words(p.N) == 2)  // v1.14 §3.4.1
        with_pack_seq<2>(p, [&](auto S) {
          if constexpr (decltype(S)::value == 1) k23_pack_cap<2, 1><<<grid, kThreads, 0, stream>>>(pa);
          else if constexpr (decltype(S)::value == 5) k23_pack_cap<2, 5><<<grid, kThreads, 0, stream>>>(pa);  // O1: E1's register cap too
          else if constexpr (decltype(S)::value == 13) k23_pack_cap<2, 13><<<grid, kThreads, 0, stream>>>(pa);  // FQ: the same cap
          else k23_pack<2, decltype(S)::value><<<grid, kThreads, 0, stream>>>(pa);
        });
      else
        with_pack_seq<3>(p, [&](auto S) { k23_pack<3, decltype(S)::value><<<grid, kThreads, 0, stream>>>(pa); });
      if (pa.rows_pad > pa.op.rows)
        k23_zero_rows<<<blocks_for(gsize * p.b * (pa.rows_pad - pa.op.rows) * p.k_hat / kVec),
                        kThreads, 0, stream>>>(pa.R, pa.op.rows, pa.rows_pad, p.b, p.k_hat,
                                               gsize);
      IMD_PROF(stream, x == 0 ? "K2 pack A" : "K3 pack B");
    }
    if (cudaPeekAtLastError() != cudaSuccess) return IMD_STATUS_CUDA_ERROR;
    if (const imd_status_t st = k4_group(*p.k4, operand(0, g0), operand(1, g0), W, g0, gsize,
                                         stream, batch[0], batch[1]);
        st != IMD_STATUS_SUCCESS)
      return st;
  }

  out.sA = sA, out.sB = sB, out.fA = fA, out.fB = fB, out.W = W;
  residues = true;
  return IMD_STATUS_SUCCESS;
}

// The finish: K5 decodes W into C (CRT, alpha and beta), then k5_nan for a packed operand.
imd_status_t enqueue_finish(const ExecPlan& p, OutArgs out, cudaStream_t stream) {
  // §6b.12: without the FP64 data of a packed operand the native path must not read: no k-bar.
  const bool has_data = out.A != nullptr && out.B != nullptr;
  if (!has_data) out.k = 0;
  if (!launch_k5_for(p, out, stream)) return IMD_STATUS_CUDA_ERROR;  // unreachable: N in 2..20
  if (p.packed != 0)
    k5_nan<<<blocks_for(p.b * (p.m + p.n)), kThreads, 0, stream>>>(
        out, has_data ? kFlagNeverPacked : kFlagNeverPacked | kFlagNonFinite);
  IMD_PROF(stream, "K5 crt");
  return cudaPeekAtLastError() == cudaSuccess ? IMD_STATUS_SUCCESS : IMD_STATUS_CUDA_ERROR;
}

}  // namespace

imd_status_t enqueue_contract(const ExecPlan& p, double alpha, const double* A, const double* B,
                              double beta, double* C, void* ws, cudaStream_t stream,
                              const void* const* packed) {
  OutArgs out{};
  bool residues = false;
  const imd_status_t st =
      enqueue_front(p, alpha, A, B, beta, C, ws, stream, packed, out, residues);
  if (st != IMD_STATUS_SUCCESS || !residues) return st;
  return enqueue_finish(p, out, stream);
}

// ---- imd_pack (DESIGN v1.7 §6b): X's scatter vectors and the packed buffer's zero bytes,
// then one KL launch for sigma, the flags and all N residue planes ------------------------
//
// The pack is X as the GEMM's A of a one-operand view (pack_exec: rows m = r, g = N), so KL
// (v1.6) writes exactly the §6b.4 rows: sigma and the flag at lambda r + rho, plane l of row
// (lambda, rho) at l b r k_hat + (lambda r + rho) k_hat with zero K padding (rows_pad = r, the
// group being every plane). kp_prep writes everything else of [0, pack_bytes): the two gaps
// after sig and flag and, from the end of the planes, the tail and the last gap. No byte is
// written twice; no block reads what another writes (KL reads only X and the vectors, which
// kp_prep wrote in the previous launch).

namespace {

template <int Cap>
__global__ void __launch_bounds__(kThreads)
    kp_prep(const __grid_constant__ K0Args<Cap> a, uint8_t* packed, uint64_t g0_lo, uint64_t g0_hi,
            uint64_t g1_lo, uint64_t g1_hi, uint64_t t_lo, uint64_t t_hi) {
  const uint64_t gt = blockIdx.x * uint64_t{blockDim.x} + threadIdx.x;
  const uint64_t gs = uint64_t{gridDim.x} * blockDim.x;
  for (uint64_t q = gt; q < static_cast<uint64_t>(a.start[9]); q += gs)
    a.out[q] = k0_entry(a, static_cast<int64_t>(q));
  for (uint64_t i = g0_lo + gt; i < g0_hi; i += gs) packed[i] = 0;   // after sig (< 256 B)
  for (uint64_t i = g1_lo + gt; i < g1_hi; i += gs) packed[i] = 0;   // after flag (< 256 B)
  for (uint64_t i = t_lo + kVec * gt; i < t_hi; i += kVec * gs)      // tail + last gap
    *reinterpret_cast<uint4*>(packed + i) = make_uint4(0, 0, 0, 0);
}

// The vectors of a pack: rows (class I = the pack's R), k-bar (K) and batches (L), X's
// strides in slot A, in the vec region's first three sub-vectors (the others are empty).
template <int Cap>
K0Args<Cap> kp_args(const ExecPlan& p, int64_t* vec) {
  K0Args<Cap> a{};
  const int64_t r = p.m, k = p.k, b = p.b;
  for (int v = 0; v < 10; ++v) a.start[v] = v == 0 ? 0 : v == 1 ? r : v == 2 ? r + k : r + k + b;
  for (int v = 0; v < 9; ++v) a.cls[v] = kVecClass[v], a.tensor[v] = 0;
  for (int c = 0; c < 4; ++c) a.first[c] = p.vec_desc.first[c], a.count[c] = p.vec_desc.count[c];
  for (size_t t = 0; t < p.vec_desc.modes.size(); ++t) {
    a.extent[t] = p.vec_desc.modes[t].extent;
    for (int x = 0; x < 3; ++x) a.stride[t][x] = p.vec_desc.modes[t].stride[x];
  }
  a.out = vec;
  return a;
}
static_assert(kVecClass[0] == 0 && kVecClass[1] == 2 && kVecClass[2] == 3,
              "sub-vectors 0-2 are A's rows (I), k-bar (K) and batches (L)");

// imd_pack_begin: the flags (2) with the gap after them, the gap after sig, the tail with the last gap.
// The flag region and the tail start and end at multiples of 16 bytes.
__global__ void __launch_bounds__(kThreads)
    kp_begin(uint8_t* packed, uint64_t sig_end, uint64_t flag_lo, uint64_t flag_end, uint64_t res_lo,
             uint64_t t_lo, uint64_t t_hi) {
  const uint64_t gt = blockIdx.x * uint64_t{blockDim.x} + threadIdx.x;
  const uint64_t gs = uint64_t{gridDim.x} * blockDim.x;
  for (uint64_t i = sig_end + gt; i < flag_lo; i += gs) packed[i] = 0;
  for (uint64_t i = flag_lo + kVec * gt; i < res_lo; i += kVec * gs) {
    if (i + kVec <= flag_end) {
      constexpr unsigned w = kFlagNeverPacked * 0x01010101u;
      *reinterpret_cast<uint4*>(packed + i) = make_uint4(w, w, w, w);
    } else {
      for (uint64_t j = i; j < i + kVec; ++j) packed[j] = j < flag_end ? kFlagNeverPacked : 0;
    }
  }
  for (uint64_t i = t_lo + kVec * gt; i < t_hi; i += kVec * gs)
    *reinterpret_cast<uint4*>(packed + i) = make_uint4(0, 0, 0, 0);
}

uint64_t planes_end_of(const ExecPlan& p, const PackLayout& pl) {
  return pl.offset[kPackRes] + static_cast<uint64_t>(p.N) * static_cast<uint64_t>(p.b * p.m * p.k_hat);
}

// layout = nullptr (a piece): only the vectors.
template <int Cap>
imd_status_t launch_kp_prep(const ExecPlan& p, const PackLayout* layout, uint8_t* packed,
                            int64_t* vec, cudaStream_t stream) {
  if (layout == nullptr) {
    kp_prep<Cap><<<blocks_for(p.vec_count), kThreads, 0, stream>>>(kp_args<Cap>(p, vec), packed, 0, 0, 0, 0, 0, 0);
    return cudaPeekAtLastError() == cudaSuccess ? IMD_STATUS_SUCCESS : IMD_STATUS_CUDA_ERROR;
  }
  const PackLayout& pl = *layout;
  const uint64_t sig_end = pl.offset[kPackSig] + pl.bytes[kPackSig];
  const uint64_t flag_end = pl.offset[kPackFlag] + pl.bytes[kPackFlag];
  const uint64_t planes_end = planes_end_of(p, pl);
  const int64_t work = std::max<int64_t>(
      p.vec_count, static_cast<int64_t>((pl.total - planes_end) / kVec));
  kp_prep<Cap><<<blocks_for(work), kThreads, 0, stream>>>(
      kp_args<Cap>(p, vec), packed, sig_end, pl.offset[kPackFlag], flag_end, pl.offset[kPackRes],
      planes_end, pl.total);
  return cudaPeekAtLastError() == cudaSuccess ? IMD_STATUS_SUCCESS : IMD_STATUS_CUDA_ERROR;
}

}  // namespace

int32_t pack_kl_lg_rows(const ExecPlan& p) {
  // host/analysis.hpp (v1.10: shared with the performance model): 8 rows (tk = 512) .. 64
  // rows (tk = 64) side by side; -1 (KL's rule) along k-bar.
  return pack_kl_lg_rows_for(p.pack_along_rows[0], p.k_hat);
}

imd_status_t enqueue_pack(const ExecPlan& p, const PackLayout& pl, const double* X, void* packed,
                          void* ws, cudaStream_t stream) {
  if (pl.total == 0) return IMD_STATUS_SUCCESS;  // an empty pack
  auto* out = static_cast<uint8_t*>(packed);
  auto* vec = static_cast<int64_t*>(ws);
  const imd_status_t st = p.vec_desc.modes.size() <= static_cast<size_t>(kK0SmallModes)
                              ? launch_kp_prep<kK0SmallModes>(p, &pl, out, vec, stream)
                              : launch_kp_prep<kK0MaxModes>(p, &pl, out, vec, stream);
  if (st != IMD_STATUS_SUCCESS) return st;
  IMD_PROF(stream, "pack prep");
  const Operand op{X, vec + p.m + p.k, vec, vec + p.m, p.m};  // v_bat, v_row, v_k, rows = r
  if (const imd_status_t s2 = launch_kl(p, 0, op, reinterpret_cast<int16_t*>(out + pl.offset[kPackSig]),
                                        out + pl.offset[kPackFlag],
                                        reinterpret_cast<int8_t*>(out + pl.offset[kPackRes]), stream);
      s2 != IMD_STATUS_SUCCESS)
    return s2;
  IMD_PROF(stream, "pack KL");
  return IMD_STATUS_SUCCESS;
}

imd_status_t enqueue_pack_begin(const ExecPlan& p, const PackLayout& pl, void* packed, cudaStream_t stream) {
  if (pl.total == 0) return IMD_STATUS_SUCCESS;
  const uint64_t flag_lo = pl.offset[kPackFlag], res_lo = pl.offset[kPackRes], t_lo = planes_end_of(p, pl);
  const uint64_t work = std::max({(res_lo - flag_lo) / kVec, (pl.total - t_lo) / kVec, uint64_t{1}});
  kp_begin<<<blocks_for(static_cast<int64_t>(work)), kThreads, 0, stream>>>(
      static_cast<uint8_t*>(packed), pl.offset[kPackSig] + pl.bytes[kPackSig], flag_lo,
      flag_lo + pl.bytes[kPackFlag], res_lo, t_lo, pl.total);
  IMD_PROF(stream, "pack begin");
  return cudaPeekAtLastError() == cudaSuccess ? IMD_STATUS_SUCCESS : IMD_STATUS_CUDA_ERROR;
}

imd_status_t enqueue_pack_piece(const ExecPlan& whole, const PackLayout& pl, const ExecPlan& p,
                                int64_t first_row, const double* X, void* packed, void* ws,
                                cudaStream_t stream) {
  auto* out = static_cast<uint8_t*>(packed);
  auto* vec = static_cast<int64_t*>(ws);
  const imd_status_t st = p.vec_desc.modes.size() <= static_cast<size_t>(kK0SmallModes)
                              ? launch_kp_prep<kK0SmallModes>(p, nullptr, out, vec, stream)
                              : launch_kp_prep<kK0MaxModes>(p, nullptr, out, vec, stream);
  if (st != IMD_STATUS_SUCCESS) return st;
  IMD_PROF(stream, "pack prep");
  const Operand op{X, vec + p.m + p.k, vec, vec + p.m, p.m};
  const KlPiece piece = kl_piece(whole, p);
  const imd_status_t s2 =
      launch_kl(p, 0, op, reinterpret_cast<int16_t*>(out + pl.offset[kPackSig]) + first_row,
                out + pl.offset[kPackFlag] + first_row,
                reinterpret_cast<int8_t*>(out + pl.offset[kPackRes]) + first_row * p.k_hat, stream, &piece);
  if (s2 != IMD_STATUS_SUCCESS) return s2;
  IMD_PROF(stream, "pack KL");
  return IMD_STATUS_SUCCESS;
}


// ---- v1.26 imd_contract_to_pack (DESIGN §6j): the product written as a reader's pack -------
//
// After enqueue_front has left the product's residues W in the workspace, two kernels run in
// K5's place (K6, the fast row kernel, is not built yet: every row takes the exact path):
//   K6P  the pack's bytes that belong to no row (the gaps after sig and flag, the tail and the
//        last gap) and every row's K padding [k, k_hat) in every plane; the guard wg after W
//        (zero: K6's Shift load reads it unused); the index vectors tv
//        (K0's generator over the reader's modes, with the writer's units as the three
//        "strides"); the marks tm; and, in block 0, the per-call state ts (E_r, E_max, any
//        writer flag).
//   K6X  one block per marked reader row: K5's decode of each element (the CRT and RN53 of
//        crt_planes_n / crt_round; a flagged writer row or column is non-finite, as K5 and
//        k5_nan make it), K1's integer row rule (§3.2: gamma, S, largest_u) and the pack
//        emitter, so the row's sigma, flag and residues are those of imd_pack by construction.
// tv holds six int64 vectors: rows' W offset, sigma index, tau index (b r each), then k-bar's
// (k each); an element (q, h) is at W offset rw[q] + kw[h], sigma index rs[q] + ks[h], tau
// index rt[q] + kt[h].

namespace {

struct K6pArgs {
  uint8_t* packed;
  uint64_t g0_lo, g0_hi, g1_lo, g1_hi;  // the gaps after sig and after flag (< 256 B each)
  uint64_t t_lo, t_hi;                  // the tail and the last gap: 16-byte aligned
  uint64_t res;                         // the residue planes
  int64_t plane_rows, k, k_hat;         // N b r rows of k_hat bytes; K padding [k, k_hat)
  uint8_t* tm;
  int64_t rows;
  uint8_t mark;                         // every row's mark (1: K6X takes it)
  int32_t* ts;
  const int16_t* sA;
  const int16_t* sB;
  const uint8_t* fA;
  const uint8_t* fB;
  int64_t na, nb;                       // b m sigma / fA entries, b n tau / fB entries
  uint32_t* wg;                         // the 4-byte guard after W (zeroed)
  int4* kg;                             // tg, K6's group records, or nullptr when K6 reads tv
  int64_t groups;                       // ceil(k / 4)
};

template <int Cap>
__global__ void __launch_bounds__(kThreads)
    k6p(const __grid_constant__ K0Args<Cap> v, const K6pArgs a) {
  const uint64_t gt = blockIdx.x * uint64_t{blockDim.x} + threadIdx.x;
  const uint64_t gs = uint64_t{gridDim.x} * blockDim.x;
  for (uint64_t q = gt; q < static_cast<uint64_t>(v.start[9]); q += gs)
    v.out[q] = k0_entry(v, static_cast<int64_t>(q));
  if (a.kg != nullptr)  // group g: kw, ks and kt of k-bar 4 g (the host proved that each fits int32)
    for (uint64_t g = gt; g < static_cast<uint64_t>(a.groups); g += gs) {
      const int64_t h = 4 * static_cast<int64_t>(g);
      a.kg[g] = make_int4(static_cast<int>(k0_offset(v, 2, 0, h)), static_cast<int>(k0_offset(v, 2, 1, h)),
                          static_cast<int>(k0_offset(v, 2, 2, h)), 0);
    }
  if (gt == 0) *a.wg = 0;
  for (uint64_t i = a.g0_lo + gt; i < a.g0_hi; i += gs) a.packed[i] = 0;
  for (uint64_t i = a.g1_lo + gt; i < a.g1_hi; i += gs) a.packed[i] = 0;
  for (uint64_t i = a.t_lo + kVec * gt; i < a.t_hi; i += kVec * gs)
    *reinterpret_cast<uint4*>(a.packed + i) = make_uint4(0, 0, 0, 0);
  const int64_t pad = a.k_hat - a.k;
  if (pad > 0) {
    const uint64_t total = static_cast<uint64_t>(a.plane_rows) * static_cast<uint64_t>(pad);
    for (uint64_t i = gt; i < total; i += gs) {
      int64_t pr, t;
      divmod(static_cast<int64_t>(i), pad, &pr, &t);
      a.packed[a.res + static_cast<uint64_t>(pr * a.k_hat + a.k + t)] = 0;
    }
  }
  for (uint64_t q = gt; q < static_cast<uint64_t>(a.rows); q += gs) a.tm[q] = a.mark;
  if (blockIdx.x != 0) return;
  // ts: E_r = min sigma + min tau (<= every E), E_max = max sigma + max tau, any writer flag
  constexpr int kW = kThreads / 32;
  __shared__ int s_v[4][kW];
  int lo_s = INT_MAX, hi_s = INT_MIN, lo_t = INT_MAX, hi_t = INT_MIN;
  unsigned fl = 0;
  for (int64_t i = threadIdx.x; i < a.na; i += blockDim.x) {
    const int s = a.sA[i];
    lo_s = min(lo_s, s), hi_s = max(hi_s, s), fl |= a.fA[i];
  }
  for (int64_t i = threadIdx.x; i < a.nb; i += blockDim.x) {
    const int s = a.sB[i];
    lo_t = min(lo_t, s), hi_t = max(hi_t, s), fl |= a.fB[i];
  }
  lo_s = warp_min(lo_s), hi_s = warp_max(hi_s);
  lo_t = warp_min(lo_t), hi_t = warp_max(hi_t);
  fl = warp_or(fl);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  __shared__ unsigned s_fl[kW];
  if (lane == 0) s_v[0][warp] = lo_s, s_v[1][warp] = hi_s, s_v[2][warp] = lo_t, s_v[3][warp] = hi_t, s_fl[warp] = fl;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < kW; ++w) {
      lo_s = min(lo_s, s_v[0][w]), hi_s = max(hi_s, s_v[1][w]);
      lo_t = min(lo_t, s_v[2][w]), hi_t = max(hi_t, s_v[3][w]), fl |= s_fl[w];
    }
    a.ts[0] = lo_s + lo_t;  // b m, b n > 0 (an empty output launches nothing)
    a.ts[1] = hi_s + hi_t;
    a.ts[2] = fl != 0 ? 1 : 0;
    a.ts[3] = 0;
  }
}

struct K6xArgs {
  const int64_t *rw, *rs, *rt, *kw, *ks, *kt;  // tv
  const uint8_t* tm;
  const uint8_t* W;  // [l][lambda][m][n_hat]
  int64_t plane;     // b m n_hat
  const int16_t* sA;
  const int16_t* sB;
  const uint8_t* fA;
  const uint8_t* fB;
  int16_t* sig;      // the pack's regions
  uint8_t* flag;
  int8_t* res;
  int64_t rows, k, k_hat;
  uint64_t rhs[4];   // the reader's §3.2 constants (pack_exec)
  int rhs_bits, lhs_shift;
};

// K5's value of the writer's element (W offset w, sigma index i, tau index j) as binary64 bits:
// the CRT of its N residues rounded once at 2^-(sigma_i + tau_j) (crt_planes_n, crt_round), or a
// NaN when its writer row or column is flagged (K5's native path and k5_nan are non-finite there,
// §3.7, §6b.12; imd_pack counts any non-finite value alike).
template <int N>
__device__ __forceinline__ uint64_t k6x_elem(const K6xArgs& a, int64_t w, int64_t i, int64_t j) {
  constexpr int L = imd::constants::kTables.L32[N];
  if ((a.fA[i] | a.fB[j]) != 0) return 0x7FF8000000000000ull;
  uint32_t wv[N];
#pragma unroll
  for (int l = 0; l < N; ++l) wv[l] = a.W[w + l * a.plane];
  uint32_t x[1][L];
#pragma unroll
  for (int t = 0; t < L; ++t) x[0][t] = 0;
  crt_planes_n<N, L, 1>(x, wv);
  return to_bits(crt_round<L, N, false>(x[0], -(int{a.sA[i]} + int{a.sB[j]})));
}

// K6X: one block per marked reader row (grid-strided). Three passes over the row's elements,
// each decoding them again (no scratch): K1's pass 1 (flag, gamma) and pass 2 (S), then the
// emitter over 16 consecutive k-bar per thread (k-bar >= k are zero, as in imd_pack's tiles).
template <int N>
__global__ void __launch_bounds__(kThreads) k6x(const K6xArgs a) {
  constexpr int kW = kThreads / 32;
  __shared__ int s_max[kW];
  __shared__ int s_flag[kW];
  __shared__ u128 s_sum[kW];
  __shared__ int s_sigma;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int64_t q = blockIdx.x; q < a.rows; q += gridDim.x) {
    if (a.tm[q] == 0) continue;  // the whole block: a row K6 decided
    const int64_t rw = a.rw[q], rs = a.rs[q], rt = a.rt[q];
    int gmax = INT_MIN, flag = 0;
    for (int64_t h = threadIdx.x; h < a.k; h += blockDim.x) {
      const uint64_t bits = k6x_elem<N>(a, rw + a.kw[h], rs + a.ks[h], rt + a.kt[h]);
      if (non_finite(bits)) flag = 1;
      else if (finite_nonzero(bits)) gmax = max(gmax, ilogb_bits(bits));
    }
    gmax = warp_max(gmax);
    flag = warp_or(static_cast<unsigned>(flag));
    if (lane == 0) s_max[warp] = gmax, s_flag[warp] = flag;
    __syncthreads();
    gmax = INT_MIN, flag = 0;
    for (int w = 0; w < kW; ++w) gmax = max(gmax, s_max[w]), flag |= s_flag[w];
    if (gmax != INT_MIN) {
      u128 S = 0;
      for (int64_t h = threadIdx.x; h < a.k; h += blockDim.x) {
        const uint64_t bits = k6x_elem<N>(a, rw + a.kw[h], rs + a.ks[h], rt + a.kt[h]);
        if (finite_nonzero(bits)) S += square_term_n(bits, gmax);
      }
      for (int d = 16; d > 0; d /= 2) S += shfl_down_u128(S, d);
      if (lane == 0) s_sum[warp] = S;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int sigma = 0;  // zero row (every element zero or non-finite): sigma = 0
      if (gmax != INT_MIN) {
        u128 tot = 0;
        for (int w = 0; w < kW; ++w) tot += s_sum[w];
        sigma = largest_u(tot, a.lhs_shift, a.rhs, a.rhs_bits) - gmax;
      }
      a.sig[q] = static_cast<int16_t>(sigma);
      a.flag[q] = static_cast<uint8_t>(flag);
      s_sigma = sigma;
    }
    __syncthreads();
    const int sigma = s_sigma;
    for (int64_t h0 = int64_t{kVec} * threadIdx.x; h0 < a.k; h0 += int64_t{kVec} * blockDim.x) {
      uint64_t bits[kVec];
#pragma unroll
      for (int e = 0; e < kVec; ++e) {
        const int64_t h = h0 + e;
        bits[e] = h < a.k ? k6x_elem<N>(a, rw + a.kw[h], rs + a.ks[h], rt + a.kt[h]) : 0;
      }
      PackEmitterT<kVec, pack_words(N)> em;
      em.load(bits, sigma, false);
      int8_t* dst = a.res + q * a.k_hat + h0;
      const int64_t plane = a.rows * a.k_hat;
#pragma unroll
      for (int l = 0; l < N; ++l) em.store(l, dst + l * plane);
    }
    __syncthreads();  // s_max, s_sum and s_sigma are reused by the next row
  }
}

template <int N = 2>
bool launch_k6x_for(int n, unsigned grid, const K6xArgs& a, cudaStream_t stream) {
  if constexpr (N > imd::detail::kToPackMaxModuli) {
    return false;
  } else {
    if (n != N) return launch_k6x_for<N + 1>(n, grid, a, stream);
    k6x<N><<<grid, kThreads, 0, stream>>>(a);
    return true;
  }
}

namespace ck = imd::constants;

// K6 (DESIGN §6j): one block of kThreads per reader row (grid-strided), every row K6P left
// unmarked. If ts says so (a writer flag, or E outside [kToPackELo, kToPackEHi]) or the test hook
// asks, the row is marked for K6X. Pass 1: z, d, s and d_m, the interval test (spec/to_pack.py
// pass1 and interval, operation by operation: correctly rounded sqrt and division, no contraction);
// an undecided row is marked. Pass 2 of a decided row: sigma', flag 0, and the residues of every
// plane (and of the row's K padding up to the next multiple of 4, zeros as K6P writes them).
// Thread t takes the k-bar 4 t + 4 kThreads i + e (e = 0..3) and sums them in that order; the
// model's halving tree adds the threads' sums, so the decision is spec/to_pack.py's at lanes =
// kThreads = 256 and group = 4 (K6_LANES, K6_GROUP), marks included (depth 4 ceil(k / 1024) + 8
// <= kToPackDepthMax for k <= 2^24).
// Loads (the host's rule, enqueue below): Word, the four bytes of a plane in one aligned 4-byte
// load; Shift, the aligned word that holds the first byte and the next one, and a funnel shift,
// for a group inside one run of the fastest k-bar mode (a group across a run's end, and the row's
// last group, by bytes); Byte, one byte per element.
// Index of a Word or Shift group (the host's rule, enqueue below): Group, one 16-byte record
// (int32 kw, ks, kt, 0) per group, neighbouring threads' records adjacent, when every entry fits
// int32; else Vec, the group's first k-bar's kw, ks and kt from tv (three 8-byte loads,
// neighbouring threads 32 bytes apart). Byte reads tv.
struct K6Args {
  const int64_t *rw, *rs, *rt, *kw, *ks, *kt;  // tv
  const int4* kg;                              // tg (Group)
  uint8_t* tm;
  const int32_t* ts;
  const uint8_t* W;  // [l][lambda][m][n_hat]
  int64_t plane;     // b m n_hat
  const int16_t* sA;
  const int16_t* sB;
  int16_t* sig;  // the pack's regions
  uint8_t* flag;
  int8_t* res;
  int64_t rows, k, k_hat;
  double rho, ahat;  // to_pack_doubles(N, k)
  int mark_all;      // test hook: every row to K6X
  int run, run_step; // Shift: the fastest k-bar mode's extent d, and kK6Step mod d
  double rho4;       // K6S: (2T - kappa)^2 / 4 (to_pack_rho4), the rule in the scale of a'
  double a32, eta32; // K6S's scale pass (L8g): (B32 + 1) (isqrt(k) + 1) 2^-32, and (4 ceil(k / 1024) + 16) 2^-24
};

enum K6Load { kK6Byte = IMD_OUTPUT_PACK_LOAD_BYTE, kK6Word = IMD_OUTPUT_PACK_LOAD_WORD,
              kK6Shift = IMD_OUTPUT_PACK_LOAD_SHIFT };  // host API 27: the query's values
enum K6Index { kK6Vec, kK6Group };

constexpr int kK6Step = 4 * kThreads;  // k-bar per block and step
// K6's minimum resident blocks per SM (its __launch_bounds__) on the Shift load: 4 blocks of
// kThreads, so ptxas keeps K6 at 64 registers or fewer. Measured (ladder tile a 1024 b 16 c 64
// d 1470, N 8, shifted loads with the group records): H200 at 560 W, K6 13.45 to 13.51 ps per
// element against 14.02 to 14.09 with no bound; RTX 4090 at 450 W (bench/to_pack_tile.cu, a 256
// b 8), 34.3 to 34.5 ps against 35.0 to 35.3. Without the bound this load already ran 4 blocks
// per SM (54 registers); the bound changes ptxas's allocation (60 registers), not the occupancy,
// and why that is faster was not measured. A heuristic: no other bound was timed. The Byte and
// Word loads have no minimum: on the 4090 at d 1472 (Word, group records) the bound took K6 from
// 42 to 64 registers and measured no gain (33.33 to 33.37 ps against 33.06 to 33.37 without), and
// the Byte load was not timed with it.
constexpr int kK6MinBlocks = 4;
static_assert(kThreads == 256, "K6: the model's K6_LANES (spec/to_pack.py)");
static_assert(4 * (ck::kToPackKMax / kK6Step) + 8 <= ck::kToPackDepthMax, "K6's sum of squares: depth (L8c)");

// The four k-bar h0 .. h0 + 3 of the row (rw, rs, rt): byte e of w[l] is W_l, E[e] = sigma + tau
// (k-bar >= k: zero bytes, E = 0). in_run (Shift): h0 .. h0 + 3 lie in one run of the fastest
// k-bar mode, so they are the W bytes o .. o + 3 and the tau entries after one sigma entry. Shift
// reads the aligned word that holds byte o and the next aligned word (an immediate offset, so no
// address per plane): when o is aligned the shift is 0 and the second word is read but unused, so
// up to 4 bytes past W's last byte are read (the workspace's guard wg).
template <int N, int Load, int Index>
__device__ __forceinline__ void k6_load(const K6Args& a, int64_t rw, int64_t rs, int64_t rt, int64_t h0,
                                        bool in_run, uint32_t (&w)[N], int (&E)[4], int e_pad = 0) {
  if (Load == kK6Word || (Load == kK6Shift && in_run)) {
    int64_t o;
    int si;
    const int16_t* tp;
    if constexpr (Index == kK6Group) {
      const int4 g = a.kg[h0 >> 2];  // h0 is a multiple of 4
      o = rw + g.x, si = a.sA[rs + g.y], tp = a.sB + rt + g.z;
    } else {
      o = rw + a.kw[h0], si = a.sA[rs + a.ks[h0]], tp = a.sB + rt + a.kt[h0];
    }
    if constexpr (Load == kK6Word) {
#pragma unroll
      for (int l = 0; l < N; ++l) w[l] = *reinterpret_cast<const uint32_t*>(a.W + o + l * a.plane);
    } else {
      const uint8_t* p = a.W + (o & ~int64_t{3});
      const unsigned sh = 8 * static_cast<unsigned>(o & 3);
#pragma unroll
      for (int l = 0; l < N; ++l) {
        const uint32_t* pl = reinterpret_cast<const uint32_t*>(p + l * a.plane);
        w[l] = __funnelshift_r(pl[0], pl[1], sh);
      }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) E[e] = si + tp[e];
  } else {
#pragma unroll
    for (int l = 0; l < N; ++l) w[l] = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int64_t h = h0 + e;
      E[e] = e_pad;
      if (h < a.k) {
        const int64_t o = rw + a.kw[h];
        E[e] = int{a.sA[rs + a.ks[h]]} + int{a.sB[rt + a.kt[h]]};
#pragma unroll
        for (int l = 0; l < N; ++l) w[l] |= uint32_t{a.W[o + l * a.plane]} << (8 * e);
      }
    }
  }
}

__device__ __forceinline__ int log4_floor(double x) {  // x > 0 or +Inf
  return ((static_cast<int>(static_cast<uint32_t>(__double2hiint(x)) >> 20) & 2047) - 1023) >> 1;
}

template <int N, int Load, int Index>
__device__ __forceinline__ void k6_body(const K6Args& a) {
  namespace tpk = imd::kernels::to_pack;
  constexpr int kW = kThreads / 32;
  constexpr int kUndecided = INT_MIN;
  constexpr double kLo = 1.0 - 1.0 / (uint64_t{1} << -ck::kToPackEtaExp), kHi = 1.0 + 1.0 / (uint64_t{1} << -ck::kToPackEtaExp);
  __shared__ double s_sum[kThreads];
  __shared__ int s_dm[kW];
  __shared__ int s_sigma;
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int Er = a.ts[0];
  const bool bad = a.ts[2] != 0 || Er < ck::kToPackELo || a.ts[1] > ck::kToPackEHi || a.mark_all != 0;
  // Shift: (4 tid) mod d, the place of the thread's first group in its run; each step adds kK6Step.
  const int r0 = Load == kK6Shift ? (4 * tid) % a.run : 0;
  for (int64_t q = blockIdx.x; q < a.rows; q += gridDim.x) {
    if (bad) {
      if (tid == 0) a.tm[q] = 1;
      continue;  // the whole block
    }
    const int64_t rw = a.rw[q], rs = a.rs[q], rt = a.rt[q];
    // Pass 1: x = binary64(z) 2^(-64-d), s_e += x^2 (one fma), d_m = the least d of a z != 0.
    double s = 0.0;
    int dm = INT_MAX;
    int r = r0;
    for (int64_t h0 = int64_t{4} * tid; h0 < a.k; h0 += kK6Step) {
      uint32_t w[N];
      int E[4];
      k6_load<N, Load, Index>(a, rw, rs, rt, h0, r + 4 <= a.run, w, E);
      if constexpr (Load == kK6Shift) r = r + a.run_step >= a.run ? r + a.run_step - a.run : r + a.run_step;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int64_t z = tpk::fixed<N>(w, e);
        const int d = min(max(E[e] - Er, 0), ck::kToPackDCap);  // E >= E_r for every element of the row
        const double x = __dmul_rn(__ll2double_rn(z), tpk::pow2(-64 - d));
        s = __fma_rn(x, x, s);
        if (z != 0) dm = min(dm, d);
      }
    }
    s_sum[tid] = s;
    dm = warp_min(dm);
    if (lane == 0) s_dm[warp] = dm;
    __syncthreads();
    for (int o = kThreads / 2; o >= 32; o /= 2) {  // the model's halving tree
      if (tid < o) s_sum[tid] = __dadd_rn(s_sum[tid], s_sum[tid + o]);
      __syncthreads();
    }
    if (warp == 0) {
      double tot = s_sum[lane];
      for (int o = 16; o > 0; o /= 2) tot = __dadd_rn(tot, __shfl_down_sync(0xffffffffu, tot, o));
      if (lane == 0) {
        int m = INT_MAX;
        for (int i = 0; i < kW; ++i) m = min(m, s_dm[i]);
        int sigma = kUndecided;
        if (m == INT_MAX) {
          sigma = 0;  // every z = 0: a zero row (L8b)
        } else if (tot > tpk::pow2(ck::kToPackSMinExp)) {
          const double r = __dsqrt_rn(tot), A = __dmul_rn(a.ahat, tpk::pow2(-m));
          double lo = __dsub_rn(__dmul_rn(r, kLo), A);
          if (lo > 0.0) {
            double hi = __dadd_rn(__dmul_rn(r, kHi), A);
            lo = __dmul_rn(__dmul_rn(lo, lo), kLo);
            hi = __dmul_rn(__dmul_rn(hi, hi), kHi);
            const int f_hi = log4_floor(__ddiv_rn(a.rho, hi)), f_lo = log4_floor(__ddiv_rn(a.rho, lo));
            if (f_hi == f_lo) sigma = f_hi + Er;
          }
        }
        if (sigma == kUndecided) {
          a.tm[q] = 1;
        } else {
          a.sig[q] = static_cast<int16_t>(sigma);
          a.flag[q] = 0;
        }
        s_sigma = sigma;
      }
    }
    __syncthreads();
    const int sigma = s_sigma;
    if (sigma != kUndecided) {
      // Pass 2: X (R7), a' (L8d), the residues of every plane.
      const int64_t plane = a.rows * a.k_hat;
      int8_t* dst = a.res + q * a.k_hat;
      int r = r0;
      for (int64_t h0 = int64_t{4} * tid; h0 < a.k; h0 += kK6Step) {
        uint32_t w[N];
        int E[4];
        k6_load<N, Load, Index>(a, rw, rs, rt, h0, r + 4 <= a.run, w, E);
        if constexpr (Load == kK6Shift) r = r + a.run_step >= a.run ? r + a.run_step - a.run : r + a.run_step;
        uint32_t lo[4], neg[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int64_t X = tpk::exact_x<N>(tpk::fixed<N>(w, e), (w[0] >> (8 * e)) & 255u, (w[1] >> (8 * e)) & 255u);
          const int t = max(min(sigma - E[e], ck::kToPackTClamp), -ck::kToPackTClamp);
          tpk::quantize(X, t, &lo[e], &neg[e]);
        }
        tpk::emit<N>(lo, neg, dst + h0, plane);
      }
    }
    __syncthreads();  // s_sum, s_dm and s_sigma are reused by the next row
  }
}

// K6 on the Shift load: at least kK6MinBlocks blocks per SM, as measured (above).
template <int N, int Load, int Index, std::enable_if_t<Load == kK6Shift, int> = 0>
__global__ void __launch_bounds__(kThreads, kK6MinBlocks) k6(const K6Args a) { k6_body<N, Load, Index>(a); }
// K6 on the Byte and Word loads: no minimum (above). A minimum of 1 is not the same as none: on
// sm_90 ptxas then gives the Word load 80 to 94 registers, against 42 to 48 with none.
template <int N, int Load, int Index, std::enable_if_t<Load != kK6Shift, int> = 0>
__global__ void __launch_bounds__(kThreads) k6(const K6Args a) { k6_body<N, Load, Index>(a); }

template <int N = 2>
bool launch_k6_for(int n, int load, bool group, unsigned grid, const K6Args& a, cudaStream_t stream) {
  if constexpr (N > imd::detail::kToPackMaxModuli) {
    return false;
  } else {
    if (n != N) return launch_k6_for<N + 1>(n, load, group, grid, a, stream);
    if (load == kK6Word && group)
      k6<N, kK6Word, kK6Group><<<grid, kThreads, 0, stream>>>(a);
    else if (load == kK6Word)
      k6<N, kK6Word, kK6Vec><<<grid, kThreads, 0, stream>>>(a);
    else if (load == kK6Shift && group)
      k6<N, kK6Shift, kK6Group><<<grid, kThreads, 0, stream>>>(a);
    else if (load == kK6Shift)
      k6<N, kK6Shift, kK6Vec><<<grid, kThreads, 0, stream>>>(a);
    else
      k6<N, kK6Byte, kK6Vec><<<grid, kThreads, 0, stream>>>(a);
    return true;
  }
}

// K6S (DESIGN §6j "Small N"): K6 with fewer instructions, for N <= 6. The same two passes over the row:
//   scale    x = z32 2^(-32 - d) in binary32, z32 = sum_l w32_l W_l mod 2^32 (2^32 X / P within B32), d = min(E - E_r,
//            40); s = sum x^2, and sigma' from an interval around it (PROOFS L8g). A row this cannot decide (about
//            1 in 10^4 on random rows) is summed again exactly: v = X 2^-d, d = min(E - E_r, 400), s = sum v^2 in
//            binary64, sigma' = E_r + floor(log4(rho4 / s)) (L8f). A row that is undecided there goes to K6X
//   residues a' = fma(X, 2^(sigma' - E), 1.5 2^52) from the exact X (R9), and two multiply-adds per residue
// Which rows take the exact sum cannot be seen in the bytes or the marks: the marks are spec/to_pack.py
// small_row's (lanes 256, group 4), the exact sum's, since a row the first interval decides is decided there too.
constexpr int kK6FMax = 250;     // f = sigma' - E_r <= 250: a clamped element (E - E_r > 400) has |X 2^(f - 400)| < 2^-86
constexpr int kK6DCap32 = 40;    // the scale pass: x >= 2^-72, and an element past the clamp is below 2^-41

struct K6sSum {
  double s[kThreads];
  int f;
};

// s over the block, by the model's halving tree; threads 0 to 31 get partial values, thread 0 the sum.
__device__ __forceinline__ double k6s_reduce(K6sSum& m, double s) {
  const int tid = threadIdx.x, lane = tid % 32;
  m.s[tid] = s;
  __syncthreads();
  for (int o = kThreads / 2; o >= 32; o /= 2) {
    if (tid < o) m.s[tid] = __dadd_rn(m.s[tid], m.s[tid + o]);
    __syncthreads();
  }
  double tot = 0.0;
  if (tid < 32) {
    tot = m.s[lane];
    for (int o = 16; o > 0; o /= 2) tot = __dadd_rn(tot, __shfl_down_sync(0xffffffffu, tot, o));
  }
  return tot;
}

template <int N, int Load, int Index>
__device__ __forceinline__ void k6s_body(const K6Args& a) {
  namespace tpk = imd::kernels::to_pack;
  constexpr int kUndecided = INT_MIN, kZero = INT_MIN + 1;
  constexpr double kEta = 1.0 / (uint64_t{1} << 34), kMagic = 6755399441055744.0;
  __shared__ K6sSum m;
  const int tid = threadIdx.x;
  const int Er = a.ts[0];
  const bool bad = a.ts[2] != 0 || Er < ck::kToPackELo || a.ts[1] > ck::kToPackEHi || a.mark_all != 0;
  const int r0 = Load == kK6Shift ? (4 * tid) % a.run : 0;
  const auto next = [&](int r) {
    if constexpr (Load == kK6Shift) return r + a.run_step >= a.run ? r + a.run_step - a.run : r + a.run_step;
    else return r;
  };
  for (int64_t q = blockIdx.x; q < a.rows; q += gridDim.x) {
    if (bad) {
      if (tid == 0) a.tm[q] = 1;
      continue;  // the whole block
    }
    const int64_t rw = a.rw[q], rs = a.rs[q], rt = a.rt[q];
    float s32 = 0.0f;
    int r = r0;
    for (int64_t h0 = int64_t{4} * tid; h0 < a.k; h0 += kK6Step, r = next(r)) {
      uint32_t w[N];
      int E[4];
      k6_load<N, Load, Index>(a, rw, rs, rt, h0, r + 4 <= a.run, w, E, Er);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float x = __fmul_rn(__int2float_rn(tpk::fixed32<N>(w, e)), tpk::pow2f(-32 - min(E[e] - Er, kK6DCap32)));
        s32 = __fmaf_rn(x, x, s32);
      }
    }
    double s = k6s_reduce(m, static_cast<double>(s32));
    if (tid == 0) {  // L8g
      int f = kUndecided;
      if (s > tpk::pow2(-40)) {
        const double g = __dsqrt_rn(s), lo = g * (1.0 - a.eta32) - a.a32, hi = g * (1.0 + a.eta32) + a.a32;
        if (lo > 0.0) {
          const int f_hi = log4_floor(__ddiv_rn(a.rho, hi * hi)), f_lo = log4_floor(__ddiv_rn(a.rho, lo * lo));
          if (f_hi == f_lo) f = f_hi;
        }
      }
      m.f = f;
    }
    __syncthreads();
    if (m.f == kUndecided) {  // the exact sum
      s = 0.0;
      r = r0;
      for (int64_t h0 = int64_t{4} * tid; h0 < a.k; h0 += kK6Step, r = next(r)) {
        uint32_t w[N];
        int E[4];
        k6_load<N, Load, Index>(a, rw, rs, rt, h0, r + 4 <= a.run, w, E, Er);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const double v = __dmul_rn(tpk::small_x<N>(w, e), tpk::pow2(-min(E[e] - Er, ck::kToPackDCap)));
          s = __fma_rn(v, v, s);
        }
      }
      s = k6s_reduce(m, s);
      if (tid == 0) {
        int f = kZero;  // s = 0 iff every X = 0
        if (s > 0.0) {
          const int f_hi = log4_floor(__ddiv_rn(a.rho4, __dmul_rn(s, 1.0 + kEta)));
          const int f_lo = log4_floor(__ddiv_rn(a.rho4, __dmul_rn(s, 1.0 - kEta)));
          f = f_hi == f_lo && f_hi <= kK6FMax ? f_hi : kUndecided;
        }
        m.f = f;
      }
      __syncthreads();
    }
    const int f = m.f;
    if (tid == 0) {
      if (f == kUndecided) {
        a.tm[q] = 1;
      } else {
        a.sig[q] = static_cast<int16_t>(f == kZero ? 0 : f + Er);
        a.flag[q] = 0;
      }
    }
    if (f != kUndecided) {
      const int fw = f == kZero ? 0 : f;  // a zero row: every residue is 0 at any shift
      const int64_t plane = a.rows * a.k_hat;
      int8_t* dst = a.res + q * a.k_hat;
      r = r0;
      for (int64_t h0 = int64_t{4} * tid; h0 < a.k; h0 += kK6Step, r = next(r)) {
        uint32_t w[N];
        int E[4];
        k6_load<N, Load, Index>(a, rw, rs, rt, h0, r + 4 <= a.run, w, E, Er);
        int32_t ap[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const double p2 = tpk::pow2(fw - min(E[e] - Er, ck::kToPackDCap));
          ap[e] = __double2loint(__fma_rn(tpk::small_x<N>(w, e), p2, kMagic));
        }
        tpk::small_emit<N>(ap, dst + h0, plane);
      }
    }
    __syncthreads();  // m is reused by the next row
  }
}

// K6S replaces K6 up to this N: X fits one double exactly and a' 24 bits (R9).
constexpr int kK6SmallMaxN = imd::detail::kToPackSmallMaxModuli;
template <int N, int Load, int Index, std::enable_if_t<Load == kK6Shift, int> = 0>
__global__ void __launch_bounds__(kThreads, kK6MinBlocks) k6s(const K6Args a) { k6s_body<N, Load, Index>(a); }
template <int N, int Load, int Index, std::enable_if_t<Load != kK6Shift, int> = 0>
__global__ void __launch_bounds__(kThreads) k6s(const K6Args a) { k6s_body<N, Load, Index>(a); }

template <int N = 2>
bool launch_k6s_for(int n, int load, bool group, unsigned grid, const K6Args& a, cudaStream_t stream) {
  if constexpr (N > kK6SmallMaxN) {
    return false;
  } else {
    if (n != N) return launch_k6s_for<N + 1>(n, load, group, grid, a, stream);
    if (load == kK6Word && group)
      k6s<N, kK6Word, kK6Group><<<grid, kThreads, 0, stream>>>(a);
    else if (load == kK6Word)
      k6s<N, kK6Word, kK6Vec><<<grid, kThreads, 0, stream>>>(a);
    else if (load == kK6Shift && group)
      k6s<N, kK6Shift, kK6Group><<<grid, kThreads, 0, stream>>>(a);
    else if (load == kK6Shift)
      k6s<N, kK6Shift, kK6Vec><<<grid, kThreads, 0, stream>>>(a);
    else
      k6s<N, kK6Byte, kK6Vec><<<grid, kThreads, 0, stream>>>(a);
    return true;
  }
}

template <int Cap>
void launch_k6p(const VecDesc& tv, int64_t rows, int64_t k_r, int64_t* out, unsigned grid,
                const K6pArgs& a, cudaStream_t stream) {
  K0Args<Cap> v{};
  const int64_t starts[10] = {0, rows, 2 * rows, 3 * rows, 3 * rows + k_r, 3 * rows + 2 * k_r,
                              3 * (rows + k_r), 3 * (rows + k_r), 3 * (rows + k_r), 3 * (rows + k_r)};
  constexpr int8_t cls[9] = {0, 0, 0, 2, 2, 2, 0, 0, 0}, tensor[9] = {0, 1, 2, 0, 1, 2, 0, 0, 0};
  for (int s = 0; s < 10; ++s) v.start[s] = starts[s];
  for (int s = 0; s < 9; ++s) v.cls[s] = cls[s], v.tensor[s] = tensor[s];
  for (int c = 0; c < 4; ++c) v.first[c] = tv.first[c], v.count[c] = tv.count[c];
  for (size_t t = 0; t < tv.modes.size(); ++t) {
    v.extent[t] = tv.modes[t].extent;
    for (int x = 0; x < 3; ++x) v.stride[t][x] = tv.modes[t].stride[x];
  }
  v.out = out;
  k6p<Cap><<<grid, kThreads, 0, stream>>>(v, a);
}

}  // namespace

imd_status_t enqueue_contract_to_pack(const ExecPlan& w, const double* A, const double* B,
                                      const void* const* packed_in, const ExecPlan& r,
                                      const PackLayout& pl, const VecDesc& tv,
                                      const ToPackLayout& tp, void* packed, void* ws,
                                      cudaStream_t stream) {
  OutArgs out{};
  bool residues = false;
  if (const imd_status_t st = enqueue_front(w, 1.0, A, B, 0.0, nullptr, ws, stream, packed_in, out, residues);
      st != IMD_STATUS_SUCCESS)
    return st;
  if (!residues) return IMD_STATUS_NOT_SUPPORTED;  // unreachable: the reasons leave the emulated GEMM only
  auto* base = static_cast<unsigned char*>(ws);
  auto* tvp = reinterpret_cast<int64_t*>(base + tp.tv);
  auto* tm = base + tp.tm;
  auto* out8 = static_cast<uint8_t*>(packed);
  const int64_t rows = r.b * r.m, k_r = r.k;
  K6pArgs a{};
  a.packed = out8;
  a.g0_lo = pl.offset[kPackSig] + pl.bytes[kPackSig], a.g0_hi = pl.offset[kPackFlag];
  a.g1_lo = pl.offset[kPackFlag] + pl.bytes[kPackFlag], a.g1_hi = pl.offset[kPackRes];
  a.t_lo = planes_end_of(r, pl), a.t_hi = pl.total;
  a.res = pl.offset[kPackRes];
  a.plane_rows = int64_t{r.N} * rows, a.k = r.k, a.k_hat = r.k_hat;
  a.tm = tm, a.rows = rows, a.mark = 0;  // K6 marks the rows it leaves to K6X
  a.ts = reinterpret_cast<int32_t*>(base + tp.ts);
  a.sA = out.sA, a.sB = out.sB, a.fA = out.fA, a.fB = out.fB;
  a.na = w.b * w.m, a.nb = w.b * w.n;
  a.wg = reinterpret_cast<uint32_t*>(base + tp.wg);
  a.groups = (k_r + 3) / 4;
  // K6's load (§6j; host/pack.cpp to_pack_load, the rule imd_output_pack_layout reports).
  const ToPackLoad tl = to_pack_load(tv);
  const int load = tl.load;
  const int run = static_cast<int>(tl.run);  // <= k <= 2^24
  const int run_step = run > 0 ? static_cast<int>(kK6Step % tl.run) : 0;
  // K6's index of a Word or Shift group: the records tg (K6P writes them) when every entry fits
  // int32, else tv (the test hook can force tv).
  const bool group = load != kK6Byte && to_pack_force_tv() == 0 && to_pack_group_records_fit(tv);
  a.kg = group ? reinterpret_cast<int4*>(base + tp.tg) : nullptr;
  const int64_t work = std::max({3 * (rows + k_r), rows, a.plane_rows * (r.k_hat - r.k), a.groups,
                                 static_cast<int64_t>((a.t_hi - a.t_lo) / kVec), int64_t{1}});
  const unsigned grid = blocks_for(work);
  if (tv.modes.size() <= static_cast<size_t>(kK0SmallModes))
    launch_k6p<kK0SmallModes>(tv, rows, k_r, tvp, grid, a, stream);
  else
    launch_k6p<kK0MaxModes>(tv, rows, k_r, tvp, grid, a, stream);
  IMD_PROF(stream, "K6P");
  K6Args k6a{};
  k6a.rw = tvp, k6a.rs = tvp + rows, k6a.rt = tvp + 2 * rows;
  k6a.kw = tvp + 3 * rows, k6a.ks = k6a.kw + k_r, k6a.kt = k6a.kw + 2 * k_r;
  k6a.tm = tm, k6a.ts = a.ts;
  k6a.W = out.W, k6a.plane = w.b * w.m * w.n_hat;
  k6a.sA = out.sA, k6a.sB = out.sB;
  k6a.sig = reinterpret_cast<int16_t*>(out8 + pl.offset[kPackSig]);
  k6a.flag = out8 + pl.offset[kPackFlag];
  k6a.res = reinterpret_cast<int8_t*>(out8 + pl.offset[kPackRes]);
  k6a.rows = rows, k6a.k = r.k, k6a.k_hat = r.k_hat;
  if (!to_pack_doubles(r.N, r.k, &k6a.rho, &k6a.ahat)) return IMD_STATUS_NOT_SUPPORTED;  // N <= 8, k <= 2^24 (the reasons)
  k6a.mark_all = to_pack_mark_all();
  k6a.kg = a.kg;
  k6a.run = run, k6a.run_step = run_step;
#ifdef IMD_BUILD_TEST_HOOKS
  test_note_k6_launch(load, group);
#endif
  k6a.rho4 = to_pack_rho4(r.N, r.k);
  k6a.a32 = std::ldexp(static_cast<double>(to_pack::fixed32_bound(r.N) + 1) * (std::floor(std::sqrt(static_cast<double>(r.k))) + 1), -32);
  k6a.eta32 = std::ldexp(static_cast<double>(4 * ((r.k + kK6Step - 1) / kK6Step) + 16), -24);
  const bool small = to_pack_small() == 0 && r.N <= kK6SmallMaxN;
#ifdef IMD_BUILD_TEST_HOOKS
  if (small) test_note_k6s_launch();
#endif
  if (!(small ? launch_k6s_for(r.N, load, group, blocks_for(rows, 1), k6a, stream)
              : launch_k6_for(r.N, load, group, blocks_for(rows, 1), k6a, stream)))
    return IMD_STATUS_NOT_SUPPORTED;
  IMD_PROF(stream, "K6");
  K6xArgs x{};
  x.rw = tvp, x.rs = tvp + rows, x.rt = tvp + 2 * rows;
  x.kw = tvp + 3 * rows, x.ks = x.kw + k_r, x.kt = x.kw + 2 * k_r;
  x.tm = tm;
  x.W = out.W, x.plane = w.b * w.m * w.n_hat;
  x.sA = out.sA, x.sB = out.sB, x.fA = out.fA, x.fB = out.fB;
  x.sig = reinterpret_cast<int16_t*>(out8 + pl.offset[kPackSig]);
  x.flag = out8 + pl.offset[kPackFlag];
  x.res = reinterpret_cast<int8_t*>(out8 + pl.offset[kPackRes]);
  x.rows = rows, x.k = r.k, x.k_hat = r.k_hat;
  for (int t = 0; t < 4; ++t) x.rhs[t] = r.rhs[t];
  x.rhs_bits = r.rhs_bits, x.lhs_shift = r.lhs_shift;
  if (!launch_k6x_for(r.N, blocks_for(rows, 1), x, stream)) return IMD_STATUS_NOT_SUPPORTED;  // N <= 8 (the reasons)
  IMD_PROF(stream, "K6X");
  return cudaPeekAtLastError() == cudaSuccess ? IMD_STATUS_SUCCESS : IMD_STATUS_CUDA_ERROR;
}

// ---- v1.10 (DESIGN §6c.1): occupancy of every kernel for the performance-model calibration --
namespace {

// The code version of the kernel the last occupancy_of call on this thread looked at (issue 18:
// kernel_versions); set whenever cudaFuncGetAttributes succeeded.
thread_local int32_t g_last_binary = 0, g_last_ptx = 0;

template <class Kernel>
cudaError_t occupancy_of(Kernel kernel, int threads, int32_t* out) {
  cudaFuncAttributes a{};
  cudaError_t e = cudaFuncGetAttributes(&a, reinterpret_cast<const void*>(kernel));
  if (e == cudaSuccess) g_last_binary = a.binaryVersion, g_last_ptx = a.ptxVersion;
  int r = 0;
  if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r, kernel, threads, 0);
  if (e != cudaSuccess) return e;
  out[0] = r, out[1] = a.numRegs, out[2] = static_cast<int32_t>(a.sharedSizeBytes);
  out[3] = threads;
  return cudaSuccess;
}

template <int N = imd::constants::kNMin>
cudaError_t k5_occupancy(int n, int variant, int32_t* out) {
  if (n == N) {
    switch (variant) {
      case 0: return occupancy_of(k5_crt_n<N, 1>, kThreads, out);
      case 1: return occupancy_of(k5_crt_n<N, 2>, kThreads, out);
      case 2: return occupancy_of(k5_crt_n<N, 4>, kThreads, out);
      default: return occupancy_of(k5_crt_bfast<N>, kThreads, out);
    }
  }
  if constexpr (N < imd::constants::kNMax) return k5_occupancy<N + 1>(n, variant, out);
  else return cudaErrorInvalidValue;
}

// v1.16 §3.4.1: one W instantiation (2, 3) of a pack kernel.
template <int W>
cudaError_t pack_occupancy(int32_t kernel, int32_t* out) {
  switch (kernel) {
    case IMD_PERF_KERNEL_KF16: return occupancy_of(kf_scale_pack<kK0SmallModes, 16, W>, kThreads, out);
    case IMD_PERF_KERNEL_KF4: return occupancy_of(kf_scale_pack<kK0SmallModes, 4, W>, kThreads, out);
    case IMD_PERF_KERNEL_KL8: return occupancy_of(kl_scale_pack<8, W>, kTileElems / 8, out);
    case IMD_PERF_KERNEL_KL4: return occupancy_of(kl_scale_pack<4, W>, kTileElems / 4, out);
    case IMD_PERF_KERNEL_PACK: return occupancy_of(k23_pack<W>, kThreads, out);
    default: return cudaErrorInvalidValue;
  }
}

bool is_pack_kernel(int32_t kernel) {
  return kernel == IMD_PERF_KERNEL_KF16 || kernel == IMD_PERF_KERNEL_KF4 ||
         kernel == IMD_PERF_KERNEL_KL8 || kernel == IMD_PERF_KERNEL_KL4 ||
         kernel == IMD_PERF_KERNEL_PACK;
}

}  // namespace

cudaError_t kernel_occupancy_w(int32_t kernel, int32_t w, int32_t* out) {
  if (w == 0) return kernel_occupancy(kernel, out);
  if (!is_pack_kernel(kernel)) return cudaErrorInvalidValue;
  switch (w) {
    case 2: return pack_occupancy<2>(kernel, out);
    case 3: return pack_occupancy<3>(kernel, out);
    default: return cudaErrorInvalidValue;
  }
}

namespace {
template <class Kernel>
cudaError_t versions_of(Kernel kernel, int32_t* binary, int32_t* ptx) {
  cudaFuncAttributes a{};
  const cudaError_t e = cudaFuncGetAttributes(&a, reinterpret_cast<const void*>(kernel));
  if (e == cudaSuccess) *binary = a.binaryVersion, *ptx = a.ptxVersion;
  return e;
}
}  // namespace

// Issue 23: the k5fin kernels, and (Ro, issue 21 k5ro) their FP64-finish twins, exist only in a build with the sequence
// twins; without them the shipped K5 stands in (same module, same code version).
template <bool Bfast, bool Ro = false>
cudaError_t k5f_versions(int32_t* binary, int32_t* ptx) {
  constexpr int N = imd::constants::kNMin;
#ifndef IMD_NO_SEQ_TWINS
  if constexpr (Bfast && Ro) return versions_of(k5r_crt_bfast<N>, binary, ptx);
  else if constexpr (Ro) return versions_of(k5r_crt_n<N, 4>, binary, ptx);
  else if constexpr (Bfast) return versions_of(k5f_crt_bfast<N>, binary, ptx);
  else return versions_of(k5f_crt_n<N, 4>, binary, ptx);
#else
  if constexpr (Bfast) return versions_of(k5_crt_bfast<N>, binary, ptx);
  else return versions_of(k5_crt_n<N, 4>, binary, ptx);
#endif
}

// The launches that have no IMD_PERF_KERNEL_* id: the K1 kernels and the instantiations for more
// than kK0SmallModes modes (tests/check_kernel_sites.py keeps this list complete).
cudaError_t extra_kernel_versions(int32_t index, int32_t* binary, int32_t* ptx) {
  switch (index) {
    case 0: return versions_of(k0_vec<kK0MaxModes>, binary, ptx);
    case 1: return versions_of(kf_scale_pack<kK0MaxModes, 16, 2>, binary, ptx);
    case 2: return versions_of(kf_scale_pack<kK0MaxModes, 16, 3>, binary, ptx);
    case 3: return versions_of(kf_scale_pack<kK0MaxModes, 4, 2>, binary, ptx);
    case 4: return versions_of(kf_scale_pack<kK0MaxModes, 4, 3>, binary, ptx);
    case 5: return versions_of(kp_prep<kK0MaxModes>, binary, ptx);
    case 6: return versions_of(k1_tiled<1024>, binary, ptx);
    case 7: return versions_of(k1_tiled<kThreads>, binary, ptx);
    case 8: return versions_of(k1_scale<512>, binary, ptx);
    case 9: return versions_of(k1_scale<1024>, binary, ptx);
    case 10: return versions_of(k1_scale<kThreads>, binary, ptx);
    case 11: return versions_of(k23_pack_cap<2, 1>, binary, ptx);  // issue 21: the E1 K2/K3 instance held to 4 CTAs per SM
    case 12: return k5f_versions<true>(binary, ptx);   // issue 23: the k5fin K5 kernels (one n and one batch-fastest instance; same module as the shipped K5)
    case 13: return k5f_versions<false>(binary, ptx);
    case 14: return k5f_versions<true, true>(binary, ptx);    // issue 21 k5ro: the FP64-finish twins of 12 and 13 (same module)
    case 15: return k5f_versions<false, true>(binary, ptx);
    case 16: case 17: case 18: case 19: case 20: case 21: case 22: return hw_kernel_versions(index - 16, binary, ptx);  // DESIGN §6i.7
    case 23: return versions_of(k5_nan, binary, ptx);   // issue 82: NaN for flagged outputs of a packed call
    case 24: return versions_of(kp_begin, binary, ptx);  // issue 82: imd_pack_begin
    case 25: return permute_kernel_versions(binary, ptx);  // src/permute.cu (docs/NOTES-PERMUTE.md)
    case 26: return versions_of(k6p<kK0MaxModes>, binary, ptx);  // §6j imd_contract_to_pack: K6P
    case 27: return versions_of(k6x<imd::constants::kNMin>, binary, ptx);  // §6j: K6X (one instance per N, same module)
    case 28: return versions_of(k6<imd::constants::kNMin, kK6Word, kK6Group>, binary, ptx);  // §6j: K6 (one instance per N, load and index, same module)
    case 29: return versions_of(k6s<imd::constants::kNMin, kK6Word, kK6Group>, binary, ptx);  // §6j "Small N": K6S (as K6)
    case 30: return hw_kernel_versions(7, binary, ptx);  // DESIGN §6i.7: the eighth HWGEMM module
    default: return cudaErrorInvalidValue;
  }
}

cudaError_t kernel_versions(int32_t kernel, int32_t w, int32_t* binary, int32_t* ptx) {
  int32_t row[4];
  g_last_binary = g_last_ptx = 0;
  const cudaError_t e = kernel_occupancy_w(kernel, w, row);
  if (e != cudaSuccess) return e;
  *binary = g_last_binary, *ptx = g_last_ptx;
  return cudaSuccess;
}

cudaError_t kernel_occupancy(int32_t kernel, int32_t* out) {
  // v1.16 §3.4.1: a pack kernel reports its most constrained W instantiation (fewest CTAs per
  // SM, then most registers; the first such W of 3, 2). On sm_89 the CTAs per SM are equal for
  // both W (contract_api checks it) and W = 3 has the most registers: the v1.14 row.
  if (is_pack_kernel(kernel)) {
    int32_t best[4] = {0, 0, 0, 0};
    for (int w = 3; w >= 2; --w) {
      int32_t r[4];
      const cudaError_t e = kernel_occupancy_w(kernel, w, r);
      if (e != cudaSuccess) return e;
      if (w == 3 || r[0] < best[0] || (r[0] == best[0] && r[1] > best[1]))
        for (int i = 0; i < 4; ++i) best[i] = r[i];
    }
    for (int i = 0; i < 4; ++i) out[i] = best[i];
    return cudaSuccess;
  }
  switch (kernel) {
    case IMD_PERF_KERNEL_K0: return occupancy_of(k0_vec<kK0SmallModes>, kThreads, out);
    case IMD_PERF_KERNEL_ZERO_ROWS: return occupancy_of(k23_zero_rows, kThreads, out);
    case IMD_PERF_KERNEL_DIRECT: return occupancy_of(k_direct, kThreads, out);
    case IMD_PERF_KERNEL_BETA: return occupancy_of(k5_beta_only, kThreads, out);
    case IMD_PERF_KERNEL_PACK_PREP: return occupancy_of(kp_prep<kK0SmallModes>, kThreads, out);
    default:
      if (kernel >= IMD_PERF_KERNEL_HW_PACK && kernel < IMD_PERF_KERNEL_COUNT)  // v16 (§6i.5)
        return hw_kernel_occupancy(kernel - IMD_PERF_KERNEL_HW_PACK, out, &g_last_binary,
                                   &g_last_ptx);
      if (kernel >= IMD_PERF_KERNEL_K5 && kernel < IMD_PERF_KERNEL_HW_PACK) {
        const int i = kernel - IMD_PERF_KERNEL_K5;
        return k5_occupancy(imd::constants::kNMin + i / 4, i % 4, out);
      }
      return cudaErrorInvalidValue;  // K4: gemm_k4 (api.cpp imd_prof_kernel_occupancy)
  }
}

}  // namespace imd::detail
