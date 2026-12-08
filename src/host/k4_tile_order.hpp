// The order in which the Hopper K4 (src/k4/hopper/) walks the output tiles of one batch (issue 22, docs/NOTES-22.md "Tile order without
// extra tiles"). CUDA-free, so the CPU test (tests/test_k4_wgmma_select.cpp) and the kernel's scheduler (k4/hopper/exact_tile_scheduler.hpp)
// use one definition.
//
// The unit of work is a CLUSTER (2 x 1 blocks, one 128 x 256 output tile each). The blocks that run at the same time should need few
// different rows of A and B, so the clusters are numbered in strips: `width` clusters side by side in the minor dimension, walked along the
// major one. CUTLASS's scheduler does the same, but rounds both dimensions up to a multiple of the strip width, and the clusters added by
// the rounding are computed in full and thrown away (84 x 42 tiles became 96 x 48: 31 % extra). Here the strips cover the minor dimension
// exactly: ceil(minor / width) strips whose widths differ by at most one (42 -> six strips of 7), and the major dimension is not rounded. Where
// CUTLASS would add nothing the order is the same as CUTLASS's.
#pragma once

#include <cstdint>

#include "device/modp.hpp"  // IMD_HD

namespace imd::detail {

struct K4TileOrder {
  uint32_t major = 1;   // clusters along the strips
  uint32_t narrow = 1;  // width of the narrow strips; the wide ones have narrow + 1
  uint32_t wide = 0;    // number of wide strips, which come first
};

struct K4ClusterAt {
  uint32_t minor, major;
};

// minor, major, width >= 1.
IMD_HD K4TileOrder k4_tile_order(uint32_t minor, uint32_t major, uint32_t width) {
  const uint32_t strips = (minor - 1) / width + 1;
  K4TileOrder o;
  o.major = major;
  o.narrow = minor / strips;
  o.wide = minor % strips;
  return o;
}

// Cluster number id of a batch, 0 <= id < minor * major (below 2^32).
IMD_HD K4ClusterAt k4_cluster_at(const K4TileOrder& o, uint32_t id) {
  const uint32_t wide_rows = o.wide * (o.narrow + 1), in_wide = wide_rows * o.major;
  const bool w = id < in_wide;
  const uint32_t width = w ? o.narrow + 1 : o.narrow, i = w ? id : id - in_wide;
  const uint32_t step = i / width, strip = step / o.major;
  return {(w ? 0u : wide_rows) + strip * width + (i - step * width), step - strip * o.major};
}

}  // namespace imd::detail
