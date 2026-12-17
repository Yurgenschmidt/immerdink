// The chunk permutation kernel's entry in the device-status list (src/contract.cu
// extra_kernel_versions). The call itself is imd_permute_chunk (include/immerdink/immerdink_experimental.h).
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace imd::detail {
cudaError_t permute_kernel_versions(int32_t* binary, int32_t* ptx);
}  // namespace imd::detail
