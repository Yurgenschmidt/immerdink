// The order in which a GEMM launch hands out C's tiles (docs/DESIGN.md §6i.7), shared by stage 1
// (hw_gemm.cuh) and the own kernel (hw_own.cuh).
//
// What and why. CUDA starts blocks in the order of blockIdx.x. With grid = (row tiles, column
// tiles) the blocks that run together form one or two tall columns of C: they share B's columns
// but each reads different rows of A, and those rows are read again for every further tile column.
// Walking C in strips of 8 tile columns, row by row, lets the running blocks share A's rows as
// well as B's columns. Measured on 8192^3 (NOTES-HWGEMM §4.3): +7 % on H100 and about +6 % on H200,
// gained through a higher clock under the power limit; within the noise at 2048^3 and below.
//
// This is CUTLASS's own mapping: strips of 8 from 6 column tiles up, of 4 from 3, of 2 from 2. The
// last strip is padded to the full width, and those extra blocks must return at once. The order
// changes which block computes a tile, never the tile's sums: the bits are the same.
#pragma once

#include "cutlass/gemm/threadblock/threadblock_swizzle.h"

namespace imd::kernels {

constexpr int kHwStrip = 8;
using HwTileOrder = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<kHwStrip>;

}  // namespace imd::kernels
