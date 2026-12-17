// Legality and lowering of one chunk of a permutation. See permute.hpp.
#include "permute.hpp"

#include <algorithm>
#include <cstring>

#include "checked.hpp"
#include "index_map.hpp"
#include "pack.hpp"

namespace imd::detail {
namespace {

// The lowest and highest offset of a block with these extents (all >= 1) and strides. The caller
// has checked that the sum of |stride| (extent - 1) fits int64.
void offset_range(int32_t rank, const int64_t* extent, const int64_t* stride, int64_t* lo,
                  int64_t* hi) {
  *lo = *hi = 0;
  for (int32_t d = 0; d < rank; ++d) {
    if (extent[d] == 1) continue;
    const int64_t s = stride[d] * (extent[d] - 1);
    (s < 0 ? *lo : *hi) += s;
  }
}

}  // namespace

imd_status_t chunk_lower(const imd_tensor_t* dst, const imd_piece_t* chunk, ChunkLowered* out) {
  if (dst == nullptr) return IMD_STATUS_INVALID_VALUE;
  if (const imd_status_t st = piece_struct_status(chunk); st != IMD_STATUS_SUCCESS) return st;
  const int32_t rank = dst->rank;
  if (rank < 0 || chunk->rank != rank) return IMD_STATUS_INVALID_VALUE;
  if (rank > 0 && (dst->extent == nullptr || dst->stride == nullptr || chunk->start == nullptr ||
                   chunk->extent == nullptr || chunk->stride == nullptr))
    return IMD_STATUS_INVALID_VALUE;
  bool empty = false;
  for (int32_t d = 0; d < rank; ++d) {
    const int64_t e = dst->extent[d], s = chunk->start[d], n = chunk->extent[d];
    if (e < 0 || s < 0 || n < 0 || s > e || n > e - s) return IMD_STATUS_INVALID_VALUE;
    empty = empty || n == 0;
  }
  const imd_tensor_t src{rank, chunk->extent, chunk->stride, nullptr};
  if ((!tensor_empty(*dst) && !sorted_stride_rule(*dst)) || !span_fits(*dst) || !span_fits(src))
    return IMD_STATUS_INVALID_VALUE;
  if (dst->label != nullptr)
    for (int32_t d = 0; d < rank; ++d)
      if (std::find(dst->label, dst->label + d, dst->label[d]) != dst->label + d)
        return IMD_STATUS_NOT_SUPPORTED;

  ChunkLowered r;
  if (empty) {
    *out = r;
    return IMD_STATUS_SUCCESS;
  }
  r.elements = 1;
  for (int32_t d = 0; d < rank; ++d) {
    if (!mul_i64(r.elements, chunk->extent[d], &r.elements)) return IMD_STATUS_INVALID_VALUE;
    if (dst->extent[d] > 1) r.dst_first += chunk->start[d] * dst->stride[d];  // within dst's span
    if (chunk->extent[d] > 1)
      r.modes.push_back({chunk->extent[d], chunk->stride[d], dst->stride[d]});
  }
  std::stable_sort(r.modes.begin(), r.modes.end(), [](const ChunkMode& x, const ChunkMode& y) {
    return abs_u64(x.dst) < abs_u64(y.dst);
  });
  size_t kept = 0;  // merge a mode into the previous one when it continues it on both sides
  for (size_t i = 0; i < r.modes.size(); ++i) {
    const ChunkMode m = r.modes[i];
    if (kept > 0) {
      ChunkMode& p = r.modes[kept - 1];
      int64_t ps = 0, pd = 0;
      if (mul_i64(p.src, p.extent, &ps) && mul_i64(p.dst, p.extent, &pd) && ps == m.src &&
          pd == m.dst) {
        p.extent *= m.extent;
        continue;
      }
    }
    r.modes[kept++] = m;
  }
  r.modes.resize(kept);
  if (kept > IMD_CHUNK_MAX_MODES) return IMD_STATUS_NOT_SUPPORTED;
  offset_range(rank, chunk->extent, chunk->stride, &r.src_lo, &r.src_hi);
  offset_range(rank, chunk->extent, dst->stride, &r.dst_lo, &r.dst_hi);
  r.dst_lo += r.dst_first;
  r.dst_hi += r.dst_first;
  *out = std::move(r);
  return IMD_STATUS_SUCCESS;
}

}  // namespace imd::detail

imd_status_t imd_permute_chunk_layout(const imd_tensor_t* dst, const imd_piece_t* chunk,
                                      imd_chunk_layout_t* out) {
  if (out == nullptr || out->struct_size < sizeof(imd_chunk_layout_t))
    return IMD_STATUS_INVALID_VALUE;
  try {
    imd::detail::ChunkLowered r;
    const imd_status_t st = imd::detail::chunk_lower(dst, chunk, &r);
    if (st != IMD_STATUS_SUCCESS) return st;
    const imd_chunk_layout_t v{out->struct_size, static_cast<int32_t>(r.modes.size()), r.elements,
                               r.src_lo, r.src_hi, r.dst_lo, r.dst_hi};
    std::memcpy(out, &v, sizeof v);
    return IMD_STATUS_SUCCESS;
  } catch (...) {
    return IMD_STATUS_ALLOC_FAILED;
  }
}
