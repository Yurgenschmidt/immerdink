// tcgen05 probes for imd_ceiling on B200 (issue 109, Step 6 K3). Included only with IMD_CEIL_SM100 (an sm_100a build).
//
// What they separate. The run kit must say why the tcgen05 K4 (v0, PR #120) reaches the rate it reaches, without relying on
// profiling counters. Three candidate limiters are named in advance (PREDICTIONS.md): the tensor pipe at the clock, the L2 feed,
// and the shared-memory port if TMA writes and MMA reads share it. These probes isolate the first and the third:
//
//   tc05_peak:N   one CTA per SM, warp 4 issues tcgen05.mma.cta_group::1.kind::i8 M128 x N x K32 over operands that were loaded
//                 into shared memory ONCE with ordinary loads (no TMA, no L2 traffic in the loop): the tensor pipe and its
//                 shared-memory reads alone. One MMA takes 2 x 128 x N x 32 / 16384 = N / 2 clocks at full rate and reads
//                 (128 + N) x 32 bytes, so the predicted fraction of 16384 ops/clk/SM is min(1, 128 / ((128 + N) x 32 / (N / 2)))
//                 = 1.00 (N 256, 128), 0.67 (N 64) if the MMA reads shared memory through a 128 B/clk port.
//   tc05_ld       warps 0-3 loop four tcgen05.ld.32x32b.x32 (columns 256-383) and one tcgen05.wait::ld, with a cheap fold, on a
//                 TMEM region nothing writes: TMEM read bandwidth (B/clk/SM). The model's only figure is a 16 TB/s hint (low
//                 reliability); v0's epilogue needs 32 B/clk at k 1024.
//   tc05_ldv0     v0's epilogue pattern instead: one .x32 load, wait, then a fold of ALU work per value. Not a bandwidth: the
//                 rate v0's own loop structure allows (load latency + work, one warp per sub-partition).
//   tc05_both:N   tc05_peak:N and, at the same time in warps 0-3 on other TMEM columns, the tc05_ld loop until the MMAs finish:
//                 does reading TMEM slow the tensor pipe (and the reverse)? (Warp 0 shares a sub-partition with the MMA
//                 issuer, warp 4; the load rate is the sum over the four warps.)
//
// Rates are per SM per clock, from clock64() in each CTA (start and end of its loop), so they do not depend on the clock the card
// holds; the record also carries the wall-clock rate. The accumulators of CTA 0 are checked exactly: A and B hold -1, 0, 1, so
// after `iters` rounds every element is iters x (A B^T) with no int32 overflow.
//
// Safety (spec/TmemAlloc.tla): a cluster of one, one CTA per SM (the dynamic shared memory request leaves room for one), all 512
// TMEM columns allocated by one warp and freed before exit; no wait on another SM while TMEM is held. Its waits are unbounded:
// run each probe in its own process (one variant per imd_ceiling call) under a wall-clock timeout, with no other tcgen05 user
// on the GPU. They are not in imd_ceiling's default list for that reason.
//
// The MMA setup (shared-memory layouts, descriptors, TiledMMA) follows CUTLASS 4.8 examples/cute/tutorial/blackwell/01_mma_sm100.cu
// (BSD-3-Clause, NVIDIA); the loop structure, the TMEM load probe and the checks are ours.
#pragma once

#include <cstdint>

#include "cute/tensor.hpp"
#include "cute/arch/tmem_allocator_sm100.hpp"
#include "cute/algorithm/cooperative_copy.hpp"
#include "cutlass/arch/barrier.h"

namespace imd_ceil_sm100 {
using namespace cute;

enum Mode : int { kMma = 1, kLd = 2, kBoth = 3, kLdV0 = 6 };   // kLdV0 = kLd | 4: the v0-pattern load loop
constexpr int kThreads = 160;        // warps 0-3: TMEM loads (lanes 32w .. 32w + 31) and the readback; warp 4: allocation and MMA issue
constexpr int kTileK = 128;          // one 128-byte swizzle atom of int8: four MMAs of K 32 per round
constexpr int kLdColumn = 256;       // the load probe reads columns 256-383; the accumulator uses 0 .. N-1 (N <= 256)
constexpr int kCycSlots = 9;         // per CTA: [0] MMA cycles; [1 + 2w] loads done by warp w, [2 + 2w] its cycles
constexpr int kSmemRequest = 160 * 1024;  // more than half of an SM's 228 KB: one CTA per SM

template <int N>
struct Cfg {
  using Atom = SM100_MMA_S8_SS<int8_t, int8_t, int32_t, 128, N, UMMA::Major::K, UMMA::Major::K>;
  using TiledMma = decltype(make_tiled_mma(Atom{}));
  using ShapeA = decltype(partition_shape_A(TiledMma{}, make_shape(Int<128>{}, Int<kTileK>{})));
  using ShapeB = decltype(partition_shape_B(TiledMma{}, make_shape(Int<N>{}, Int<kTileK>{})));
  using LayoutSA = decltype(UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<int8_t>{}, ShapeA{}));
  using LayoutSB = decltype(UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<int8_t>{}, ShapeB{}));
  struct Smem {
    alignas(1024) ArrayEngine<int8_t, cosize_v<LayoutSA>> A;
    alignas(1024) ArrayEngine<int8_t, cosize_v<LayoutSB>> B;
    alignas(16) uint64_t bar;
    alignas(16) uint32_t tmem;
    int done;                         // set by warp 4 when the MMAs have completed (tc05_both: the load warps stop)
  };
  static_assert(sizeof(Smem) + 1024 <= kSmemRequest, "operands fit the request");
};

struct Out {
  int32_t* D;                         // 128 x N accumulators of CTA 0, row-major
  long long* cyc;                     // per CTA, kCycSlots: [0] MMA loop cycles (issue to completion), per load warp w: [1 + 2w]
                                      // .x32 loads done, [2 + 2w] its loop cycles
  uint32_t* sink;                     // per thread of the load warps: a fold of the loaded values (keeps the loads alive)
};

#define IMD_TC05_LD32(R, ADDR)                                                                                                \
  asm volatile(                                                                                                               \
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "         \
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"                               \
      : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3]), "=r"(R[4]), "=r"(R[5]), "=r"(R[6]), "=r"(R[7]), "=r"(R[8]), "=r"(R[9]),  \
        "=r"(R[10]), "=r"(R[11]), "=r"(R[12]), "=r"(R[13]), "=r"(R[14]), "=r"(R[15]), "=r"(R[16]), "=r"(R[17]), "=r"(R[18]),     \
        "=r"(R[19]), "=r"(R[20]), "=r"(R[21]), "=r"(R[22]), "=r"(R[23]), "=r"(R[24]), "=r"(R[25]), "=r"(R[26]), "=r"(R[27]),     \
        "=r"(R[28]), "=r"(R[29]), "=r"(R[30]), "=r"(R[31])                                                                      \
      : "r"(ADDR))

// Bandwidth form: four .x32 loads (128 columns) in flight, one wait, a fold that costs two operations per load. Counts 4 loads.
__device__ __forceinline__ uint32_t ld128_cheap(uint32_t taddr) {
  uint32_t a[32], b[32], c[32], d[32];
  IMD_TC05_LD32(a, taddr);
  IMD_TC05_LD32(b, taddr + 32u);
  IMD_TC05_LD32(c, taddr + 64u);
  IMD_TC05_LD32(d, taddr + 96u);
  asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
  return (a[0] ^ a[31]) + (b[0] ^ b[31]) + (c[0] ^ c[31]) + (d[0] ^ d[31]);
}

// v0's pattern: one load, wait, then ALU work on every value (as v0's fold). Counts 1 load.
__device__ __forceinline__ uint32_t ld32_fold(uint32_t taddr) {
  uint32_t r[32];
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]), "=r"(r[9]),
        "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]),
        "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]),
        "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
      : "r"(taddr));
  asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
  uint32_t f = 0;
#pragma unroll
  for (int j = 0; j < 32; ++j) f ^= r[j] + uint32_t(j);
  return f;
}

// A is 128 x 128 and B is N x 128, int8, K-contiguous, in global memory; they are copied to shared memory once.
template <int N>
__global__ void __launch_bounds__(kThreads, 1) k_tc05_probe(const int8_t* gA, const int8_t* gB, Out out, int iters, int ld_iters, int mode) {
#if defined(CUTE_ARCH_TCGEN05_S8_MMA_ENABLED)
  using C = Cfg<N>;
  extern __shared__ char smem_raw[];
  auto& s = *reinterpret_cast<typename C::Smem*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const int warp = int(threadIdx.x) / 32;
  typename C::TiledMma mma;
  ThrMMA cta_mma = mma.get_slice(0);
  Tensor sA = make_tensor(make_smem_ptr(s.A.begin()), typename C::LayoutSA{});
  Tensor sB = make_tensor(make_smem_ptr(s.B.begin()), typename C::LayoutSB{});
  Tensor mA = make_tensor(make_gmem_ptr(gA), make_layout(make_shape(Int<128>{}, Int<kTileK>{}), LayoutRight{}));
  Tensor mB = make_tensor(make_gmem_ptr(gB), make_layout(make_shape(Int<N>{}, Int<kTileK>{}), LayoutRight{}));
  Tensor mD = make_tensor(make_gmem_ptr(out.D), make_layout(make_shape(Int<128>{}, Int<N>{}), LayoutRight{}));
  if (warp < 4) {
    cooperative_copy<128>(threadIdx.x, cta_mma.partition_A(mA), sA);
    cooperative_copy<128>(threadIdx.x, cta_mma.partition_B(mB), sB);
  }
  cutlass::arch::fence_view_async_shared();  // the generic-proxy stores above become visible to the MMA's (async proxy) reads
  using Alloc = cute::TMEM::Allocator1Sm;
  Alloc alloc{};
  if (warp == 4) {
    alloc.allocate(Alloc::Sm100TmemCapacityColumns, &s.tmem);
    if (cute::elect_one_sync()) {
      cute::initialize_barrier(s.bar, 1);
      s.done = 0;
    }
  }
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const uint32_t tmem = s.tmem;

  if (warp == 4 && (mode & kMma)) {
    Tensor tCrA = cta_mma.make_fragment_A(sA);
    Tensor tCrB = cta_mma.make_fragment_B(sB);
    Tensor tCtAcc = cta_mma.make_fragment_C(cta_mma.partition_C(mD));
    tCtAcc.data() = tmem;
    const long long t0 = clock64();
    mma.accumulate_ = UMMA::ScaleOut::Zero;
    for (int it = 0; it < iters; ++it) {
      CUTE_UNROLL
      for (int kb = 0; kb < size<2>(tCrA); ++kb) {
        gemm(mma, tCrA(_, _, kb), tCrB(_, _, kb), tCtAcc);
        mma.accumulate_ = UMMA::ScaleOut::One;
      }
    }
    cutlass::arch::umma_arrive(&s.bar);
    cute::wait_barrier(s.bar, 0);
    const long long t1 = clock64();
    if (cute::elect_one_sync()) {
      out.cyc[kCycSlots * blockIdx.x + 0] = t1 - t0;
      atomicExch(&s.done, 1);
    }
  }
  if (warp < 4 && (mode & kLd)) {
    const uint32_t taddr = tmem + (uint32_t(warp * 32) << 16) + uint32_t(kLdColumn);
    uint32_t f = 0;
    long long n = 0;   // .x32 loads done by this warp
    const long long t0 = clock64();
    if (mode == kLdV0) {
      for (int i = 0; i < ld_iters; ++i, ++n) f += ld32_fold(taddr);
    } else if (mode == kLd) {
      for (int i = 0; i < ld_iters; ++i, n += 4) f += ld128_cheap(taddr);
    } else {
      while (!*reinterpret_cast<volatile int*>(&s.done)) { f += ld128_cheap(taddr); n += 4; }
    }
    const long long t1 = clock64();
    out.sink[blockIdx.x * 128 + threadIdx.x] = f;
    if (threadIdx.x % 32 == 0) {
      out.cyc[kCycSlots * blockIdx.x + 1 + 2 * warp] = n;
      out.cyc[kCycSlots * blockIdx.x + 2 + 2 * warp] = t1 - t0;
    }
  }
  if (mode & kMma) {
    if (warp != 4) cute::wait_barrier(s.bar, 0);  // the accumulators are final
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if (blockIdx.x == 0 && warp < 4) {  // warp w reads lanes (rows) 32w .. 32w + 31, 32 columns per load
      for (int c = 0; c < N; c += 32) {
        uint32_t r[32];
        const uint32_t taddr = tmem + (uint32_t(warp * 32) << 16) + uint32_t(c);
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
            "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
            : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]), "=r"(r[9]),
              "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]),
              "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]),
              "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
            : "r"(taddr));
        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
        const int row = int(threadIdx.x);
#pragma unroll
        for (int j = 0; j < 32; ++j) out.D[row * N + c + j] = int32_t(r[j]);
      }
    }
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (warp == 4) {
    alloc.release_allocation_lock();
    alloc.free(tmem, Alloc::Sm100TmemCapacityColumns);
  }
#endif
}

}  // namespace imd_ceil_sm100
