// K4's epilogue as a CUTLASS sm100 collective epilogue (issue 109, Step 5; design-k4-v0.md §2).
//
// CUTLASS 4.8's sm100 warp-specialized GEMM kernel (cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized.hpp) hands its
// epilogue warps the tensor-memory (TMEM) accumulator of each output tile. Operator-style epilogues (the shape of
// cutlass/epilogue/collective/sm100_epilogue_nosmem.hpp) plug into it through
// cutlass::epilogue::collective::detail::Sm100TmaWarpSpecializedAdapter, which waits for the accumulator stage to be full
// and calls operator(); operator() must release the stage (acc_pipeline.consumer_release) and advance its state.
//
// This one: 128 threads, thread t = TMEM lane t = output row t of the 128-row tile. Per chunk of 32 columns it loads 32
// accumulators with tcgen05.ld.32x32b.x32 (CuTe SM100_TMEM_LOAD_32dp32b32x, whose addresses tests/test_tc05_tmem.cu checks
// against the PTX text), waits for the load, and hands them to Tc05RowEpilogue (epilogue_row.cuh: mod p, two 16-byte stores).
// The stage is released right after the LAST chunk's load completes, before that chunk's stores: the MMA warp may then
// overwrite those TMEM columns, which nothing reads any more. No shared memory.
//
// Ordering (PTX ISA 9.7.18.6.4.4, the canonical producer / consumer hand-off): after the mbarrier wait that says the stage is
// full (the adapter's consumer_wait), tcgen05.fence::after_thread_sync before the first tcgen05.ld; after the last
// tcgen05.wait::ld, tcgen05.fence::before_thread_sync before the mbarrier arrive that frees the stage. CUTLASS 4.8 emits
// neither fence (its own epilogues rely on the mbarrier alone); ours costs two instructions per tile and follows the text.
//
// Coordinates come from CuTe's own partition of an identity tensor with the same copy (not from an assumed formula);
// the 16-byte stores need each thread's 32 values to be one row and 32 consecutive columns, which
// tests/test_tc05_epi_partition.cu checks on the host for this exact partition (tc05_epi_partition below).
#pragma once

#include <cstdint>

#include "cutlass/cutlass.h"
#include "cutlass/arch/barrier.h"
#include "cutlass/epilogue/collective/detail.hpp"
#include "cute/tensor.hpp"
#include "cute/atom/copy_traits_sm100.hpp"

#include "device/constants.cuh"
#include "k4/sm100/epilogue_row.cuh"

namespace imd::sm100 {

using namespace cute;

// The epilogue arguments (the same fields as the Hopper backend's K4Args, k4/hopper/k4_hopper.cuh).
struct K4Tc05Args {
  uint8_t* W = nullptr;     // modulus plane of z = 0
  int64_t ldw = 0;          // = n_hat
  int64_t plane_w = 0;      // elements between the planes of consecutive z
  int slot0 = 0;            // modulus index of slot 0 (the launch's g0)
  int64_t b = 1;            // batches per modulus slot
  int64_t batch0 = 0;       // the launch's first batch: the modulus of z is slot0 + (batch0 + z) / b
};

using Tc05CopyT2R = SM100_TMEM_LOAD_32dp32b32x;  // tcgen05.ld.sync.aligned.32x32b.x32.b32
using Tc05EpiTile = Shape<_128, _32>;           // one load per thread: its row, 32 columns

// The per-thread partition the epilogue uses, for any (CTA_M, CTA_N) TMEM accumulator tensor `acc` and identity tensor
// `coord` of the same shape: returns (tiled copy, accumulator chunks, coordinate chunks), chunk c = (_, _, _, 0, c). The
// accumulator side is the warp's (tcgen05.ld is warp-collective: 32 columns x the warp's 32 lanes from the warp's base lane);
// the coordinate side is this thread's 32 values.
template <class AccTensor, class CoordTensor>
CUTE_HOST_DEVICE auto tc05_epi_partition(AccTensor const& acc, CoordTensor const& coord, int thread_idx) {
  Tensor acc_epi = flat_divide(acc, Tc05EpiTile{});      // (128, 32, 1, CTA_N / 32)
  Tensor coord_epi = flat_divide(coord, Tc05EpiTile{});
  auto tiled_t2r = make_tmem_copy(Tc05CopyT2R{}, acc_epi(_, _, _0{}, _0{}));
  auto thr = tiled_t2r.get_slice(thread_idx);
  return cute::make_tuple(tiled_t2r, thr.partition_S(acc_epi), thr.partition_D(coord_epi));
}

CUTLASS_DEVICE void tc05_fence_after_thread_sync() {
#if defined(__CUDA_ARCH__)
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#endif
}
CUTLASS_DEVICE void tc05_fence_before_thread_sync() {
#if defined(__CUDA_ARCH__)
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
#endif
}

template <bool kAdd>
class K4Tc05Epilogue {
 public:
  using DispatchPolicy = cutlass::epilogue::Sm100NoSmem;
  using EpilogueTile = Tc05EpiTile;
  using ElementC = uint8_t;
  using ElementD = uint8_t;
  using StrideC = cute::Stride<int64_t, cute::Int<1>, int64_t>;
  using StrideD = StrideC;
  using GmemElementC = ElementC;
  using CopyOpT2R = Tc05CopyT2R;
  using ElementAccumulator = int32_t;
  static constexpr int ThreadCount = 128;
  static constexpr uint32_t TmaTransactionBytes = 0;
  struct SharedStorage {};
  using Arguments = K4Tc05Args;
  using Params = Arguments;

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(ProblemShape const&, Arguments const& a, void*) { return a; }
  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&) { return 0; }
  template <class ProblemShape>
  static cutlass::Status initialize_workspace(ProblemShape const&, Arguments const&, void*, cudaStream_t,
                                              cutlass::CudaHostAdapter* = nullptr) {
    return cutlass::Status::kSuccess;
  }
  // The 16-byte stores: 16-byte plane base, row and plane strides multiples of 16, n a multiple of 16 (host/k4_tc05.hpp checks
  // the same before a launch is formed; this is CUTLASS's can_implement, the launch's first step).
  template <class ProblemShape>
  static bool can_implement(ProblemShape const& shape, Arguments const& a) {
    const int64_t n = get<1>(shape);
    return a.W != nullptr && reinterpret_cast<uintptr_t>(a.W) % 16 == 0 && a.ldw % 16 == 0 && a.plane_w % 16 == 0 && n % 16 == 0 &&
           a.ldw >= n && a.b >= 1 && a.batch0 >= 0;
  }

  CUTLASS_HOST_DEVICE K4Tc05Epilogue(Params const& p, SharedStorage const& = SharedStorage()) : params(p) {}

  template <bool ReuseTmem = false, class LoadPipeline, class LoadPipelineState, class AccumulatorPipeline,
            class AccumulatorPipelineState, class ProblemShapeMNKL, class TileShapeMNK, class TileCoordMNKL, class AccEngine,
            class AccLayout>
  CUTLASS_DEVICE auto operator()(LoadPipeline, LoadPipelineState load_pipe_consumer_state, AccumulatorPipeline acc_pipeline,
                                 AccumulatorPipelineState acc_pipe_consumer_state, ProblemShapeMNKL problem_shape_mnkl,
                                 TileShapeMNK cta_tile_shape_mnk, TileCoordMNKL cta_coord_mnkl,
                                 cute::Tensor<AccEngine, AccLayout> const& accumulators, SharedStorage&) {
    static_assert(is_tmem<AccEngine>::value, "the accumulator must be in TMEM");
    static_assert(!ReuseTmem, "v0: one accumulator stage per tile (no overlapping accumulators)");
    constexpr int kTileM = int(size<0>(TileShapeMNK{})), kTileN = int(size<1>(TileShapeMNK{}));
    static_assert(kTileM == 128 && kTileN % 32 == 0, "one TMEM lane per thread and row; 32-column chunks");
    const int M = int(get<0>(problem_shape_mnkl)), N = int(get<1>(problem_shape_mnkl));
    const int row0 = int(get<0>(cta_coord_mnkl)) * kTileM, col0 = int(get<1>(cta_coord_mnkl)) * kTileN;
    const int64_t z = int64_t(get<3>(cta_coord_mnkl));
    const int l = params.slot0 + int((params.batch0 + z) / params.b);  // the modulus of this batch (k4_hopper.cuh, k4_gemm.cuh tile_of)
    uint8_t* const plane = params.W + z * params.plane_w;
    const uint32_t mod = imd::device::c_tables.moduli[l], bias = imd::device::c_tables.epi_bias[l];
    const uint64_t magic = imd::device::c_tables.epi_magic[l];
    const imd::device::FoldConsts fold = imd::device::c_fold.f[l];

    Tensor tAcc = accumulators(make_coord(_, _), _0{}, _0{});  // (CTA_M, CTA_N) of this stage
    Tensor cD = make_identity_tensor(make_shape(Int<kTileM>{}, Int<kTileN>{}));
    auto [tiled_t2r, tTR_tAcc, tTR_cD] = tc05_epi_partition(tAcc, cD, int(threadIdx.x % ThreadCount));
    tc05_fence_after_thread_sync();  // the stage is full (consumer_wait): order our tcgen05.ld after the MMA's commit
    constexpr int kChunks = kTileN / 32;
    static_assert(size<4>(decltype(tTR_tAcc){}) == kChunks && size<4>(decltype(tTR_cD){}) == kChunks, "chunks of 32 columns (mode 4)");

    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < kChunks; ++c) {
      Tensor tTR_rAcc = make_tensor<int32_t>(shape(tTR_cD(_, _, _, _0{}, c)));
      static_assert(decltype(size(tTR_rAcc))::value == 32, "32 accumulators per thread and chunk");
      copy(tiled_t2r, tTR_tAcc(_, _, _, _0{}, c), tTR_rAcc);
      cutlass::arch::fence_view_async_tmem_load();  // tcgen05.wait::ld: the registers hold the values
      if (c == kChunks - 1) {  // tcgen05.ld is .sync.aligned: every thread loads and arrives, also those whose rows are >= m
        tc05_fence_before_thread_sync();
        acc_pipeline.consumer_release(acc_pipe_consumer_state);  // the MMA warp may reuse this stage
      }
      int32_t r[32];
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 32; ++j) r[j] = tTR_rAcc(j);
      const auto rc = tTR_cD(_0{}, _0{}, _0{}, _0{}, c);  // (row, column) of value 0 in the tile; values 1..31 follow it in the row
      const int row = row0 + int(get<0>(rc)), col = col0 + int(get<1>(rc));
      imd::kernels::Tc05RowEpilogue::store32<kAdd>(r, plane + int64_t(row) * params.ldw + col, row < M && col < N, row < M && col + 16 < N,
                                                   mod, bias, magic, fold);
    }
    ++acc_pipe_consumer_state;
    return cute::make_tuple(acc_pipe_consumer_state, load_pipe_consumer_state);
  }

 private:
  Params params;
};

// The collective the kernel takes.
template <bool kAdd>
using K4Tc05CollectiveEpilogue = cutlass::epilogue::collective::detail::Sm100TmaWarpSpecializedAdapter<K4Tc05Epilogue<kAdd>>;

}  // namespace imd::sm100
