// TMA-load L2 probe for imd_ceiling on B200 (issue 109, Step 6 K3). Included only with IMD_CEIL_SM100 (an sm_100a build).
//
// What it answers. The model (PREDICTIONS.md) puts v0, the 1-SM 128x256 tcgen05 K4, at the L2 feed at its central inputs: its
// tiles need 0.00586 operand bytes per INT8 op, 19.3 TB/s at 3.3 POPS, against 16.8-21 TB/s reported for B200's L2. This probe
// moves exactly v0's operand stream and nothing else: per output tile of 128 x 256, for each K block of 128, one TMA load of the
// A tile (128 rows x 128 bytes) and one of the B tile (256 x 128), 128-byte swizzle, into a 4-stage shared-memory ring of 48 KB
// stages (v0's ring), one CTA per SM, tiles handed out round-robin as v0's scheduler does without work stealing. A consumer warp
// waits for each stage and frees it; there is no MMA. Its rate is the L2 -> SM bandwidth the TMA path gives this access pattern;
// divided by 0.00586 it is the K4 rate the L2 feed allows (`l2_cap_tops`). Compare with the stock CUTLASS 1-SM 1x1 GEMM
// (sm100:1sm:128x256x128:1x1) at the same shape: if the GEMM is close to the cap, the feed limits it; if well below, something
// else does (the tensor pipe at the clock, or the shared-memory port: tc05_peak).
//
// Safety: no TMEM, no clusters; mbarrier waits only on this CTA's own TMA loads. A bad tensor map would make the loads fail and
// the consumer wait forever: the tensor maps are encoded and checked on the host first, and the runner's timeout covers the rest.
#pragma once

#include <cuda.h>
#include <cstdint>

#include "cute/arch/copy_sm90_tma.hpp"
#include "cutlass/arch/barrier.h"
#include "cutlass/cuda_host_adapter.hpp"

namespace imd_ceil_sm100 {

constexpr int kTmaStages = 4, kTmaBM = 128, kTmaBN = 256, kTmaBK = 128;
constexpr int kTmaStageBytes = (kTmaBM + kTmaBN) * kTmaBK;   // 48 KB, v0's stage
struct TmaSmem {
  alignas(1024) uint8_t a[kTmaStages][kTmaBM * kTmaBK];
  alignas(1024) uint8_t b[kTmaStages][kTmaBN * kTmaBK];
  alignas(8) uint64_t full[kTmaStages];
  alignas(8) uint64_t empty[kTmaStages];
};
constexpr int kTmaSmemRequest = int(sizeof(TmaSmem)) + 1024;  // about 193 KB: one CTA per SM

// grid = SMs, 64 threads: warp 0 lane 0 issues the loads, warp 1 lane 0 consumes. cyc per CTA: [0] cycles from the first wait to
// the last stage, [1] stages consumed.
__global__ void __launch_bounds__(64, 1) k_tma_l2(const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
                                                  int tiles_m, int tiles_n, int k_tiles, uint32_t* sink, long long* cyc) {
#if defined(CUTE_ARCH_TMA_SM90_ENABLED)
  extern __shared__ char raw[];
  auto& s = *reinterpret_cast<TmaSmem*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~uintptr_t(1023));
  using Bar = cutlass::arch::ClusterBarrier;
  using TxBar = cutlass::arch::ClusterTransactionBarrier;
  if (threadIdx.x == 0) {
    for (int st = 0; st < kTmaStages; ++st) {
      Bar::init(&s.full[st], 1);
      Bar::init(&s.empty[st], 1);
    }
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();
  const int tiles = tiles_m * tiles_n;
  const int lane = int(threadIdx.x % 32), warp = int(threadIdx.x / 32);
  if (warp == 0 && lane == 0) {
    int st = 0;
    uint32_t phase = 1;  // a fresh barrier counts as freed: wait on the previous parity
    for (int t = int(blockIdx.x); t < tiles; t += int(gridDim.x)) {
      const int m0 = (t % tiles_m) * kTmaBM, n0 = (t / tiles_m) * kTmaBN;
      for (int kt = 0; kt < k_tiles; ++kt) {
        Bar::wait(&s.empty[st], phase);
        TxBar::arrive_and_expect_tx(&s.full[st], uint32_t(kTmaStageBytes));
        cute::SM90_TMA_LOAD_2D::copy(&ta, &s.full[st], uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL), s.a[st], kt * kTmaBK, m0);
        cute::SM90_TMA_LOAD_2D::copy(&tb, &s.full[st], uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL), s.b[st], kt * kTmaBK, n0);
        if (++st == kTmaStages) { st = 0; phase ^= 1; }
      }
    }
  } else if (warp == 1 && lane == 0) {
    int st = 0;
    uint32_t phase = 0, fold = 0;
    long long n = 0, t0 = 0;
    for (int t = int(blockIdx.x); t < tiles; t += int(gridDim.x)) {
      for (int kt = 0; kt < k_tiles; ++kt) {
        Bar::wait(&s.full[st], phase);
        if (n == 0) t0 = clock64();   // from the first full stage: the pipeline fill is not counted
        fold ^= *reinterpret_cast<const uint32_t*>(&s.a[st][(n * 64) % (kTmaBM * kTmaBK)]) ^
                *reinterpret_cast<const uint32_t*>(&s.b[st][(n * 128) % (kTmaBN * kTmaBK)]);
        Bar::arrive(&s.empty[st]);
        ++n;
        if (++st == kTmaStages) { st = 0; phase ^= 1; }
      }
    }
    const long long t1 = clock64();
    sink[blockIdx.x] = fold;
    cyc[2 * blockIdx.x + 0] = n > 1 ? t1 - t0 : 0;
    cyc[2 * blockIdx.x + 1] = n;
  }
#endif
}

// A 2D tensor map over a K-contiguous int8 matrix of `rows` x `k`, box `box_rows` x 128 bytes, 128-byte swizzle (v0's operands).
inline CUresult encode_operand_map(CUtensorMap* m, const void* base, uint64_t rows, uint64_t k, uint32_t box_rows) {
  cuuint64_t dims[2] = {k, rows};
  cuuint64_t strides[1] = {k};
  cuuint32_t box[2] = {uint32_t(kTmaBK), box_rows};
  cuuint32_t elem[2] = {1, 1};
  return CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
      m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dims, strides, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

}  // namespace imd_ceil_sm100
