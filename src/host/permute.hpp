// Permuting an FP64 tensor chunk by chunk (docs/NOTES-PERMUTE.md): legality and lowering of one
// chunk. CUDA-free; part of libimmerdink_host, used by imd_permute_chunk (src/permute.cu).
#pragma once

#include <cstdint>
#include <vector>

#include "export.hpp"
#include "immerdink/immerdink_experimental.h"

namespace imd::detail {

struct ChunkMode {
  int64_t extent = 1, src = 0, dst = 0;  // strides in elements
};

struct ChunkLowered {
  std::vector<ChunkMode> modes;  // extent > 1, |dst| ascending, contiguous neighbours merged
  int64_t elements = 0;
  int64_t dst_first = 0;  // offset of the chunk's first element from Y
  int64_t src_lo = 0, src_hi = -1, dst_lo = 0, dst_hi = -1;
};

// imd_permute_chunk_layout's status; *out is complete on SUCCESS.
IMD_HOST_INTERNAL imd_status_t chunk_lower(const imd_tensor_t* dst, const imd_piece_t* chunk,
                                           ChunkLowered* out);

}  // namespace imd::detail
