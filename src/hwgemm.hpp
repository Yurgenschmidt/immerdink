// IMD_HWGEMM (docs/DESIGN.md §6i): the hardware FP64 tensor-core GEMM of one contraction.
//
// This header is CUTLASS-free: contract.cu fills an HwGemmCall from the plan and calls
// hwgemm_enqueue; the CUTLASS instantiations live in src/hwgemm/*.cu.
//
// The GEMM view (post-swap roles, DESIGN §5): C[i, j] = sum_h A(i, h) B(j, h) for each batch
// index lambda. Each operand is a "rows x K" view; C is "I x J". An affine view (§6i.2,
// spec/IndexMap.tla HwAcc) is read through a 2-D layout:
//   k_contig (ROW): element (r, h) at base + r * ld + h        (K contiguous)
//   otherwise (COL): element (r, h) at base + r + h * ld       (rows contiguous)
// and batch lambda adds lambda * bstride (any sign; 0 = broadcast).
#pragma once

#include <cstdint>

#include <cuda_runtime_api.h>

#include "immerdink/immerdink_host.h"
#include "host/hw_rules.hpp"

namespace imd::detail {

struct HwView2 {
  const double* base = nullptr;  // element (0, 0) of batch 0
  int64_t ld = 0;                // the non-unit stride (>= 0)
  bool k_contig = true;          // ROW: second index contiguous
  int64_t bstride = 0;           // batch stride (any sign)
};

// Tile configurations (§6i.7). sm_90 (Sm90 16x8x4 kernel): 128x128, 64x128, 64x64, and on the own kernel 128x64 and 32x64; sm_80 / sm_89 (Sm80
// 8x8x4): kHw64x64 only (correctness, not tuned). Bit-identical to each other and to DIRECT
// without slabs (§6i.4; bench/hwgemm_bitid.cu).
// HwTile, kHw*: host/hw_rules.hpp (shared with the host library's performance model)

struct HwGemmCall {
  int64_t m = 0, n = 0, k = 0, b = 0;  // m, n <= 2^31 - 128, k <= 2^31 - 16 (§6i.6, checked at plan time)
  HwView2 A, B;                        // A: m x k, B: n x k (rows x K views)
  double* C = nullptr;                 // element (0, 0) of batch 0
  int64_t ldc = 0;                     // C's non-unit stride
  bool c_j_contig = true;              // ROW: (i, j) at i * ldc + j; COL: i + j * ldc
  int64_t c_bstride = 0;
  double alpha = 1.0, beta = 0.0;      // §3.7 store_out: E = a == 1 ? D : RN(a D); C = b == 0 ? E : fma(b, C, E)
  int32_t tile = -1;                   // HwTile, or -1: the rule (hw_tile_rule)
  // §6i.7: the GEMM's last `narrow` columns (of its own n, after the C^T swap) run as a second
  // launch with the 64x64 tile; 0 none, -1 the rule (hw_narrow_rule). A plan passes its own.
  int64_t narrow = -1;
};

// The Sm90 kernels carry sm_90+ code (ptxVersion >= 90); without them every call runs the Sm80
// family, which has the 64x64 tile only. Ask only on a device of compute capability 9.x
// (hw_sm90_class in src/host/hw_rules.hpp: other cards run the Sm80 family, PR #100).
bool hw_sm90_usable();

// Test / benchmark hook (imd_test_set_hw_tile, imd_prof_set_hw_tile): the tile of HWGEMM plans created afterwards,
// -1 = the rule. sm_80 / sm_89 have kHw64x64 only (another tile: INVALID_VALUE per call). kHw128x64 and kHw32x64 need sm_90 and
// a call that runs the own kernel (not fully affine, or C row-major), kHw128x64 also the k8 loop, else INVALID_VALUE per call.
int& hw_tile_override();
// Test / benchmark hook (imd_test_set_hw_narrow, imd_prof_set_hw_narrow) for plans created
// afterwards: -1 the rule (hw_narrow_rule), 0 never, 1 whenever possible (hw_narrow_cols),
// 2 (tests) split n mod 128 <= 64 columns off whatever the tile, also on sm_8x (64x64 twice), 3 the rule without the split
// of a mostly empty last round (hw_split_rule), 4 (tests, sm_90) split the last column of tiles off, on 32x64 tiles.
int& hw_narrow_override();

// Queue the GEMM(s) of one call on `stream` (chunks of <= 65535 batches on grid.z and of
// <= 65535 column tiles on grid.y). SUCCESS, NOT_SUPPORTED (no kernel for this device), or
// CUDA_ERROR (a launch failed). Graph-capture safe: no allocation, no synchronization.
imd_status_t hwgemm_enqueue(const HwGemmCall& c, cudaStream_t stream);

// §3.7 alpha = 0 on a fully affine C (no vectors): C <- beta == 0 ? +0 : RN(beta C), the
// operations of contract.cu k5_beta_only; A and B are not read.
imd_status_t hwgemm_beta(const HwGemmCall& c, cudaStream_t stream);

// ---- Stage 2 (§6i.2): calls that are not fully affine -------------------------------------
// One GEMM operand as the own kernel reads it: a 2-D view (an in-place affine operand, or a
// pack: base = the PA / PB region, ld = k_hat, ROW) and the batch as a stride or, when the
// batch has several modes and the operand is in place, per-lambda offsets (the vec region).
struct HwOwnOperand {
  const double* base = nullptr;
  int64_t ld = 0;
  bool k_contig = true;
  int64_t bstride = 0;
  const int64_t* bat = nullptr;  // non-null: element offset of batch lambda = bat[lambda]
  bool bat_even = false;         // bat: every offset is even (HwView::bat_even), so 16-byte copies stay aligned
  int64_t shared = 0;  // > 0: the buffer holds this many batches; lambda reads lambda % shared
};
struct HwOwnCall {
  int64_t m = 0, n = 0, k = 0, b = 0;  // k: the GEMM's K extent (k, or k_hat when both packed)
  HwOwnOperand A, B;                   // A: m x k, B: n x k
  double* C = nullptr;
  int64_t c_si = 0, c_sj = 0, c_bstride = 0;                 // affine C
  const int64_t *c_row = nullptr, *c_col = nullptr, *c_bat = nullptr;  // non-null: vectors
  bool c_pair = false;  // columns (j, j + 1), j even, are neighbours in C (HwView::c_pair)
  double alpha = 1.0, beta = 0.0;
  int32_t tile = -1;
  int64_t narrow = -1;  // as HwGemmCall::narrow
  int32_t narrow_tile = kHw64x64;  // the second launch's tile
  int64_t j_begin = 0;  // the first column this call computes (the narrow launch: n - narrow)
  int64_t z_begin = 0;  // the first batch this call computes (b: the end); §6i.2 staged C's groups
  int64_t c_lam0 = 0;   // an affine C's batch lambda is at (lambda - c_lam0) c_bstride (PC: the group's first)
  int64_t i_begin = 0;  // the first row this call computes (m: the end); staged C's row blocks
  int64_t c_i0 = 0;     // an affine C's row i is at (i - c_i0) c_si (PC: the block's first row)
};

// §6i.2 staged C: PC (src[((lambda - z0) m + i - r0) n + j], lambda in [z0, z0 + g), i in
// [r0, r0 + m)) -> C at c_bat[lambda] (or lambda c_bstride when null) + c_row[i] + c_col[j], with
// C = beta == 0 ? E : fma(beta, C, E) (§3.7 store_out after the GEMM's E = RN(alpha D)).
struct HwCopyCall {
  const double* src = nullptr;
  int64_t m = 0, n = 0, g = 0, z0 = 0, r0 = 0;  // m: the group's rows
  double* C = nullptr;
  const int64_t *c_row = nullptr, *c_col = nullptr, *c_bat = nullptr;
  int64_t c_bstride = 0;
  double beta = 0.0;
};
imd_status_t hwgemm_copy_c(const HwCopyCall& c, cudaStream_t stream);
// The own GEMM kernel (src/hwgemm/hw_own.cuh): SUCCESS, NOT_SUPPORTED (no kernel for this
// device), INVALID_VALUE (tile), CUDA_ERROR. Same chunking as hwgemm_enqueue.
imd_status_t hwgemm_own_enqueue(const HwOwnCall& c, cudaStream_t stream);

// The FP64 pack (§6i.2): dst[(lambda * rows + r) * k_hat + h] = src[bat[lambda] + row[r] +
// kk[h]] for h < k, and `pad` for k <= h < k_hat (A: -0.0, B: +0.0, §6i.4). Element offsets.
struct HwPackCall {
  const double* src = nullptr;
  const int64_t *bat = nullptr, *row = nullptr, *kk = nullptr;
  int64_t rows = 0, k = 0, k_hat = 0, b = 0;
  double pad = 0.0;
  double* dst = nullptr;
  // host/index_map.hpp pack_pivot: the source's fastest index runs along the packed rows
  // rho = r + rows * lambda, as rho = lo + radix * d (true: the tiled smem-transpose pack;
  // false: K is fastest and the element-wise pack's reads are already coalesced)
  bool along_rows = false;
  int64_t radix = 1;
};
imd_status_t hwgemm_pack(const HwPackCall& c, cudaStream_t stream);

// Test hook (imd_test_set_hw_own): 1 runs fully affine calls through the own kernel too (the
// bit comparison against stage 1's CUTLASS GemmUniversal); 0 (default): GemmUniversal.
int& hw_own_override();
// Test hook (imd_test_set_hw_own_vec2): 1 (default) lets the own kernel's epilogue store a
// thread's two C columns as one 16-byte store when they are neighbours in memory (HwView::c_pair,
// hw_own.cuh); 0: element-wise stores (the A/B timing; the values are the same).
bool& hw_own_vec2();
// Step 5 (§6i.7, imd_test_set_hw_k8): true (default) runs the own kernel's sm_90 tiles with the loops of
// src/hwgemm/hw_k8.cuh (64x64 from k = 1024); false: the CUTLASS m16n8k4 mainloop (hw_own.cuh), which is not
// built for 32x64 (64x64 runs) and 128x64 (refused). The same bits either way.
bool& hw_k8();
// Step 2 routing (§6i.7, imd_test_set_hw_route): fully affine HWGEMM plans created afterwards run
// through the own kernel when they are on the Sm90 family, C is row-major (the GEMM is not
// transposed: the own kernel's paired C stores), k >= this
// value (hw_route_rule). Default kHwRouteDefault (hw_rules.hpp: a limit per tile); -1: never, every
// fully affine call runs stage 1's GemmUniversal, except on 128x64 and 32x64, which only the own kernel has.
int64_t& hw_route_kmin();

// Device-status coverage (issue 18 D4, src/device_state.cpp): the code versions of one kernel
// per HWGEMM module: 0 hw_beta_kernel (hwgemm.cu), 1 the Sm80 GEMM (hw_sm80.cu), 2 the Sm90
// GEMM (hw_sm90.cu), 3 hw_pack_kernel (hwgemm.cu), 4 / 5 the own Sm80 / Sm90 GEMM
// (hw_own_sm80.cu, hw_own_sm90.cu), 6 hw_pack_rows_kernel, 7 hw_copy_c_kernel (hwgemm.cu). cudaErrorInvalidValue
// for another index.
constexpr int32_t kHwKernelVersionCount = 7;
cudaError_t hw_kernel_versions(int32_t index, int32_t* binary, int32_t* ptx);
// v16 (DESIGN §6i.5): the occupancy row of performance-model kernel IMD_PERF_KERNEL_HW_PACK +
// index (0 hw_pack_kernel, 1 hw_pack_rows_kernel, 2 + tile the GEMM tile: the own kernel, the
// stage-1 mainloop's twin; the Sm90 family where usable, else Sm80's 64x64 for every tile: the
// only one that runs there) and its code versions.
cudaError_t hw_kernel_occupancy(int32_t index, int32_t* out, int32_t* binary, int32_t* ptx);

}  // namespace imd::detail
