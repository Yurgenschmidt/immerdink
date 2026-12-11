// The B200 tcgen05 K4 backend as a C++-only interface (issue 109, Step 5): one entry per variant of host/k4_tc05.hpp,
// implemented in src/k4/sm100/k4_tc05_v<i>.cu (sm_100a only: CUTLASS 4.8 sm100 kernels with K4's epilogue,
// k4_tc05_epilogue.cuh). Present only in builds with IMMERDINK_K4_TCGEN05 (IMD_K4_TCGEN05); gemm_k4.cu never names the
// CUTLASS types, so the rest of the library compiles the same with or without it.
#pragma once

#include <cstdint>

#include <cuda_runtime_api.h>

#include "k4/k4_ops.hpp"

namespace imd::detail {

// What a launch needs besides the call's pointers (K4Call): the GEMM extents of this launch and the strides, from the plan.
struct K4Tc05Args {
  int m, nc, kc, zc;      // rows, columns of this n-hat part, K of this chunk, batches of this part
  int64_t k_hat, n_hat;   // operand row stride, W row stride
  int64_t plane_w;        // W plane stride
  int sms;                // the device's SMs (passed on; CUTLASS's sm100 scheduler launches one CTA per tile regardless)
};

struct K4Tc05Ops {
  int smem_bytes, threads;
  // Plan creation, on the current device: the dynamic shared-memory attribute of the kernel and its code version
  // (cudaFuncGetAttributes binaryVersion must be 100: the sm_100a image). Any CUDA error: the backend is unavailable.
  cudaError_t (*setup)(int* binary_version);
  // Build the arguments (TMA descriptors included) on the stack and launch, store-mod only (v0). kLaunchRefused: CUTLASS's
  // can_implement said no, or a TMA descriptor failed to encode; nothing was queued, the caller runs the launch on mma.sync; kLaunchError: the launch failed. Never
  // called for a launch host/k4_tc05.hpp k4_tc05_illegal rejects.
  enum LaunchResult : int { kLaunched = 0, kLaunchRefused = 1, kLaunchError = 2 };
  int (*launch)(const K4Tc05Args& a, const K4Call& call, cudaStream_t stream);
  // Test only: everything `launch` does except the launch: can_implement and, if `encode`, to_underlying_arguments (the host-side
  // TMA encoding, which the driver refuses below sm_90) and the grid (left 0 without encode). False if can_implement refuses or (with
  // `encode`) a descriptor fails to encode.
  bool (*dry_run)(const K4Tc05Args& a, const K4Call& call, bool encode, int* grid_x, int* grid_y, int* grid_z);
};

// nullptr for a variant this build does not have.
const K4Tc05Ops* k4_tc05_ops(int variant);

}  // namespace imd::detail
