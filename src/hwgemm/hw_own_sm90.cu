// IMD_HWGEMM stage 2 on sm_90 (DESIGN §6i.7): the own kernel (hw_own.cuh) with the stage-1
// Sm90 configurations (DMMA m16n8k4, 4 stages): 128x128 (warp 32x64), 64x128 (warp 32x64),
// 64x64 (warp 32x32). The caller gates launches on hw_sm90_usable(). Step 5 (§6i.7): all tiles run
// hw_k8.cuh's loop instead while hw_k8() is on (the default), 64x64 only for long k (k8_64x64).
#include "hw_gemm.cuh"
#include "hw_k8.cuh"
#include "hw_own.cuh"

namespace imd::detail {
namespace {
using RM = cutlass::layout::RowMajor;
using CM = cutlass::layout::ColumnMajor;
template <int TM, int TN, int WM, int WN, class LA, class LB>
using O = imd::kernels::HwOwn<cutlass::arch::Sm90, cutlass::gemm::GemmShape<TM, TN, 16>,
                              cutlass::gemm::GemmShape<WM, WN, 16>,
                              cutlass::gemm::GemmShape<16, 8, 4>, 4, LA, LB>;
template <int TM, bool AK, bool BK, int TN = 128>
using K8 = imd::kernels::HwK8<TM, TN, AK, BK>;
// 64x64: hw_k8.cuh's loop with six buffers costs 1 to 3 us more per call than CUTLASS's and is faster per step of k, so it
// runs from the routing limit on (the hook imd_test_set_hw_route moves both).
bool k8_64x64(int64_t k) {
  const int64_t kmin = hw_route_kmin();
  return k >= (kmin >= 0 ? kmin : hw_route_kmin_of(kHw64x64));
}
template <int TM, int TN, int WM, int WN>
imd_status_t run_tile(const HwOwnCall& c, cudaStream_t s) {
  if (hw_k8() && (TM * TN > 64 * 64 || k8_64x64(c.k))) {
    if (c.A.k_contig)
      return c.B.k_contig ? K8<TM, true, true, TN>::launch(c, s) : K8<TM, true, false, TN>::launch(c, s);
    return c.B.k_contig ? K8<TM, false, true, TN>::launch(c, s) : K8<TM, false, false, TN>::launch(c, s);
  }
  if (c.A.k_contig)
    return c.B.k_contig ? O<TM, TN, WM, WN, RM, CM>::launch(c, s) : O<TM, TN, WM, WN, RM, RM>::launch(c, s);
  return c.B.k_contig ? O<TM, TN, WM, WN, CM, CM>::launch(c, s) : O<TM, TN, WM, WN, CM, RM>::launch(c, s);
}
imd_status_t run_128x64(const HwOwnCall& c, cudaStream_t s) {  // the k8 loop only (hw_rules.hpp kHw128x64)
  if (!hw_k8()) return IMD_STATUS_INVALID_VALUE;
  if (c.A.k_contig)
    return c.B.k_contig ? K8<128, true, true, 64>::launch(c, s) : K8<128, true, false, 64>::launch(c, s);
  return c.B.k_contig ? K8<128, false, true, 64>::launch(c, s) : K8<128, false, false, 64>::launch(c, s);
}
// The stream loop only (hw_rules.hpp kHw32x64). Without it (a build option, the hook imd_test_set_hw_k8) the plan's tile stays 32x64,
// and the call runs 64x64: the same bits.
imd_status_t run_32x64(const HwOwnCall& c, cudaStream_t s) {
#if IMD_K8_LOOP == 2
  if (hw_k8()) {
    if (c.A.k_contig)
      return c.B.k_contig ? K8<32, true, true, 64>::launch(c, s) : K8<32, true, false, 64>::launch(c, s);
    return c.B.k_contig ? K8<32, false, true, 64>::launch(c, s) : K8<32, false, false, 64>::launch(c, s);
  }
#endif
  return run_tile<64, 64, 32, 32>(c, s);
}
}  // namespace

cudaError_t hw_own_sm90_versions(int32_t* binary, int32_t* ptx) {
  // the k8 loop's kernels (step 5) are in this module too: loading one checks it, as for the CUTLASS-mainloop kernel
  const cudaError_t e = K8<128, true, true>::versions(binary, ptx);
  if (e != cudaSuccess) return e;
  return O<64, 64, 32, 32, RM, RM>::versions(binary, ptx);
}

cudaError_t hw_own_sm90_occupancy(int32_t tile, int32_t* out, int32_t* binary, int32_t* ptx) {
  switch (tile) {
    case kHw128x128:
      return hw_k8() ? K8<128, true, true>::occupancy(out, binary, ptx)
                     : O<128, 128, 32, 64, RM, RM>::occupancy(out, binary, ptx);
    case kHw64x128:
      return hw_k8() ? K8<64, true, true>::occupancy(out, binary, ptx)
                     : O<64, 128, 32, 64, RM, RM>::occupancy(out, binary, ptx);
    case kHw64x64:
      return hw_k8() ? K8<64, true, true, 64>::occupancy(out, binary, ptx)
                     : O<64, 64, 32, 32, RM, RM>::occupancy(out, binary, ptx);
    default: return cudaErrorInvalidValue;
  }
}

imd_status_t hw_own_sm90_run(const HwOwnCall& c, cudaStream_t stream) {
  switch (c.tile) {
    case kHw128x128: return run_tile<128, 128, 32, 64>(c, stream);
    case kHw64x128: return run_tile<64, 128, 32, 64>(c, stream);
    case kHw64x64: return run_tile<64, 64, 32, 32>(c, stream);
    case kHw128x64: return run_128x64(c, stream);
    case kHw32x64: return run_32x64(c, stream);
    default: return IMD_STATUS_INVALID_VALUE;
  }
}

}  // namespace imd::detail
