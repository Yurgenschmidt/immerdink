// One tile variant of the B200 tcgen05 K4 backend (k4_tc05_ops.hpp) as a K4Tc05Ops entry (issue 109, Step 5;
// design-k4-v0.md). src/k4/sm100/k4_tc05_v<i>.cu defines the variant's tile and includes this file, so every CUTLASS
// instantiation compiles in its own translation unit.
//
// The kernel is CUTLASS 4.8's sm100 warp-specialized GEMM (cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized.hpp) with the
// mainloop its CollectiveBuilder makes for int8 x int8 -> int32 with K-major operands (TMA loads, tcgen05.mma kind::i8,
// accumulators in TMEM) and K4's epilogue (k4_tc05_epilogue.cuh). It is compiled, not copied. The launch mirrors the Hopper
// backend's (k4/hopper/k4_wgmma_impl.cuh): the kernel parameters (TMA descriptors included) are built on the stack per launch
// and launched with cudaLaunchKernelEx (cluster attribute), with nothing queried per launch; `setup` does the per-device part
// once at plan creation. Compiled for sm_100a only (CMake target imd_k4_sm100); gemm_k4.cu reaches it only on a compute
// capability 10.0 device whose loaded image is this one (binaryVersion 100).
#pragma once

#ifndef IMD_K4C_TILE
#  error "define IMD_K4C_TILE, IMD_K4C_CLUSTER, IMD_K4C_SCHED and IMD_K4C_NAME before including k4/sm100/k4_tc05_impl.cuh"
#endif

#include <cuda_runtime.h>

// A TMA descriptor CUTLASS fails to encode is only printed and asserted (cute/atom/copy_traits_sm90_tma.hpp; this object is
// built with NDEBUG), and the launch would go ahead with it. Every driver call CUTLASS makes goes through
// CUTLASS_CUDA_DRIVER_WRAPPER_CALL, so this translation unit routes it through a counter first: launch() and dry_run() compare
// the count before and after building the parameters and refuse the launch (mma.sync then serves it) instead of launching a
// bad descriptor. This header must be the first CUTLASS include of its translation unit (k4_tc05_v<i>.cu).
#include "cutlass/cuda_host_adapter.hpp"
namespace imd::sm100 {
inline thread_local unsigned tc05_driver_failures = 0;
template <class... A>
CUresult checked_cuTensorMapEncodeTiled(A... a) {
  const CUresult r = cutlass::call_cuTensorMapEncodeTiled(a...);
  if (r != CUDA_SUCCESS) ++tc05_driver_failures;
  return r;
}
template <class... A>
CUresult checked_cuTensorMapEncodeIm2col(A... a) {
  const CUresult r = cutlass::call_cuTensorMapEncodeIm2col(a...);
  if (r != CUDA_SUCCESS) ++tc05_driver_failures;
  return r;
}
}  // namespace imd::sm100
#undef CUTLASS_CUDA_DRIVER_WRAPPER_CALL
#define CUTLASS_CUDA_DRIVER_WRAPPER_CALL(func) ::imd::sm100::checked_##func

#include "cutlass/cutlass.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cute/tensor.hpp"

#include "k4/sm100/k4_tc05_epilogue.cuh"
#include "k4/sm100/k4_tc05_ops.hpp"

namespace imd::detail {
namespace {

namespace cg = cutlass::gemm;

template <bool kAdd>
struct C {
  using Epi = imd::sm100::K4Tc05CollectiveEpilogue<kAdd>;
  using Main = typename cg::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, int8_t, cutlass::layout::RowMajor, 16, int8_t, cutlass::layout::ColumnMajor,
      16, int32_t, IMD_K4C_TILE, IMD_K4C_CLUSTER,
      cg::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename imd::sm100::K4Tc05Epilogue<kAdd>::SharedStorage))>,
      IMD_K4C_SCHED>::CollectiveOp;
  using Kernel = cg::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Main, Epi, void>;

  // Budgets of design-k4-v0.md §2, checked at compile time.
  static_assert(Kernel::SharedStorageSize <= 227 * 1024, "the kernel's shared memory exceeds the sm_100 limit");
  static_assert(Kernel::AccumulatorPipelineStageCount * cute::size<1>(IMD_K4C_TILE{}) <= 512, "TMEM: 512 columns per SM");
  static_assert(!Kernel::IsOverlappingAccum, "v0's epilogue assumes one accumulator stage per tile");
  static_assert(Kernel::NumEpilogueThreads == 128, "four epilogue warps: one TMEM lane (output row) per thread");
  // no wait on another grid (griddepcontrol.wait is a no-op unless CUTLASS_ENABLE_GDC_FOR_SM100 is defined); never launched with
  // programmatic stream serialization either: the only waits while TMEM is held are inside this CTA
  static_assert(!Kernel::IsGdcEnabled, "grid dependency control must stay off (no cross-grid wait while holding TMEM)");
  static_assert(cute::size(typename Kernel::ClusterShape{}) == 1, "v0: a cluster of one (no TMEM wait on another SM; spec/TmemAlloc.tla)");
  // a K tile of 128 int8 = 128 bytes is one 128-byte swizzle atom: the layout the TMA writes and the tcgen05 descriptor reads
  static_assert(cute::size<2>(IMD_K4C_TILE{}) != 128 ||
                    (cute::is_same_v<typename Main::SmemLayoutAtomA, cute::UMMA::Layout_K_SW128_Atom<int8_t>> &&
                     cute::is_same_v<typename Main::SmemLayoutAtomB, cute::UMMA::Layout_K_SW128_Atom<int8_t>>),
                "a 128-wide K tile must use the 128-byte swizzle");

  static const void* fn() { return reinterpret_cast<const void*>(&cutlass::device_kernel<Kernel>); }

  static cudaLaunchConfig_t config(cudaLaunchAttribute* at, dim3 grid, cudaStream_t stream) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = Kernel::get_block_shape();
    cfg.dynamicSmemBytes = Kernel::SharedStorageSize;
    cfg.stream = stream;
    at->id = cudaLaunchAttributeClusterDimension;
    at->val.clusterDim.x = unsigned(cute::size<0>(typename Kernel::ClusterShape{}));
    at->val.clusterDim.y = unsigned(cute::size<1>(typename Kernel::ClusterShape{}));
    at->val.clusterDim.z = unsigned(cute::size<2>(typename Kernel::ClusterShape{}));
    cfg.attrs = at;
    cfg.numAttrs = 1;
    return cfg;
  }

  static cudaError_t setup(int* binary) {
    cudaError_t e = cudaFuncSetAttribute(fn(), cudaFuncAttributeMaxDynamicSharedMemorySize, int(Kernel::SharedStorageSize));
    if (e != cudaSuccess) return e;
    cudaFuncAttributes fa{};
    if ((e = cudaFuncGetAttributes(&fa, fn())) != cudaSuccess) return e;
    *binary = fa.binaryVersion;
    return cudaSuccess;
  }

  static typename Kernel::Arguments arguments(const K4Tc05Args& a, const K4Call& c) {
    typename Kernel::Arguments args{};
    args.mode = cg::GemmUniversalMode::kGemm;
    args.problem_shape = {a.m, a.nc, a.kc, a.zc};
    args.mainloop.ptr_A = c.A;
    args.mainloop.dA = cute::make_stride(a.k_hat, cute::Int<1>{}, c.batch_a);  // A[z][m][k]: row stride k_hat, batch stride batch_a
    args.mainloop.ptr_B = c.B;
    args.mainloop.dB = cute::make_stride(a.k_hat, cute::Int<1>{}, c.batch_b);
    imd::sm100::K4Tc05Args ea{};
    ea.W = c.W, ea.ldw = a.n_hat, ea.plane_w = a.plane_w, ea.slot0 = c.slot0, ea.b = c.b, ea.batch0 = c.batch0;
    args.epilogue = ea;
    // CUTLASS 4.8's sm100 kernel does not honour a user SM count: its scheduler launches one CTA per output tile and lets
    // CLC (cluster launch control) hand pending tiles to CTAs that finish early. Passed for completeness only.
    args.hw_info.device_id = 0;
    args.hw_info.sm_count = a.sms;
    args.scheduler.max_swizzle_size = 1;  // design-k4-v0.md §1: no swizzle (and no rounding of the tile grid) in v0
    return args;
  }

  static int launch(const K4Tc05Args& a, const K4Call& c, cudaStream_t stream) {
    const auto args = arguments(a, c);
    if (Kernel::can_implement(args) != true) return K4Tc05Ops::kLaunchRefused;  // before anything is encoded or queued
    if (Kernel::get_workspace_size(args) != 0) return K4Tc05Ops::kLaunchRefused;  // v0 passes no workspace
    const unsigned failures = imd::sm100::tc05_driver_failures;
    const typename Kernel::Params params = Kernel::to_underlying_arguments(args, nullptr);  // the TMA descriptors, on the stack
    if (imd::sm100::tc05_driver_failures != failures) return K4Tc05Ops::kLaunchRefused;  // a descriptor failed to encode
    cudaLaunchAttribute at{};
    const cudaLaunchConfig_t cfg = config(&at, Kernel::get_grid_shape(params), stream);
    void* kargs[] = {const_cast<typename Kernel::Params*>(&params)};
    return cudaLaunchKernelExC(&cfg, fn(), kargs) == cudaSuccess && cudaPeekAtLastError() == cudaSuccess ? K4Tc05Ops::kLaunched
                                                                                                          : K4Tc05Ops::kLaunchError;
  }

  static bool dry_run(const K4Tc05Args& a, const K4Call& c, bool encode, int* gx, int* gy, int* gz) {
    const auto args = arguments(a, c);
    if (Kernel::can_implement(args) != true || Kernel::get_workspace_size(args) != 0) return false;
    if (!encode) return true;
    const unsigned failures = imd::sm100::tc05_driver_failures;
    const typename Kernel::Params params = Kernel::to_underlying_arguments(args, nullptr);
    if (imd::sm100::tc05_driver_failures != failures) return false;  // a descriptor failed to encode
    const dim3 g = Kernel::get_grid_shape(params);
    *gx = int(g.x), *gy = int(g.y), *gz = int(g.z);
    return true;
  }
};

using Store = C<false>;  // v0: store-mod only (host/k4_tc05.hpp declines add-mod launches)

cudaError_t setup(int* binary_version) { return Store::setup(binary_version); }
int launch(const K4Tc05Args& a, const K4Call& c, cudaStream_t stream) { return Store::launch(a, c, stream); }
bool dry_run(const K4Tc05Args& a, const K4Call& c, bool encode, int* gx, int* gy, int* gz) { return Store::dry_run(a, c, encode, gx, gy, gz); }

}  // namespace

#define IMD_K4C_CAT2(a, b) a##b
#define IMD_K4C_CAT(a, b) IMD_K4C_CAT2(a, b)
const K4Tc05Ops& IMD_K4C_CAT(k4_tc05_ops_, IMD_K4C_NAME)() {
  static const K4Tc05Ops ops{int(Store::Kernel::SharedStorageSize), int(Store::Kernel::MaxThreadsPerBlock), &setup, &launch, &dry_run};
  return ops;
}

}  // namespace imd::detail
