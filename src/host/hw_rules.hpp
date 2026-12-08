#pragma once
// IMD_HWGEMM's plan-time rules shared by the device library (src/hwgemm.cu) and the GPU-free
// host library (the performance model, DESIGN §6i.5): one definition, so the prediction and the
// run pick the same tile and the same pack kernel. Header-only, no CUDA.

#include <cstdint>

#include "checked.hpp"

namespace imd::detail {

// The GEMM tiles (src/hwgemm/): 128x128 and 64x128 need the Sm90 kernel family; Sm80 has 64x64.
enum HwTile : int32_t { kHw128x128 = 0, kHw64x128 = 1, kHw64x64 = 2, kHwTileCount = 3 };

// The tile rule: the tile with the smallest predicted time, for the GEMM's own m and n (a
// column-major C on stage 1: after the C^T swap, hw_plan_tile). The card works in rounds of one
// tile per SM, and an SM is busy for a whole tile however little of it lies in C. With the useful
// elements u = m n b, x = (whole rounds) / u and y = (whole tiles) / u, the time is the larger of
//   clock-limited: sqrt(clock) * x                the SMs run at their top clock
//   power-limited: sqrt(power * x * (y + 1) / 2)  the clock falls to hold the power limit; an idle
//                                                 SM saves power, a partly empty tile does not
// Both squared, times 2, with 10 fraction bits in x and y: integers only, so planner and device
// agree. A tie keeps the larger tile. The weights are fitted to H100 and H200 runs (132 SMs,
// 560 W, k >= 512; DESIGN §6i.7); how a partly empty tile counts rests on one measured shape.
// sm90 = false (the Sm80 kernel family: sm_80 / sm_89, or a binary without usable Sm90 kernels):
// always 64x64.
struct HwTileShape {
  int32_t m, n, clock, power;
};
constexpr HwTileShape kHwTiles[kHwTileCount] = {{128, 128, 10, 16}, {64, 128, 10, 18}, {64, 64, 11, 22}};
constexpr int32_t hw_tile_rule(int64_t m, int64_t n, int64_t b, bool sm90, int sms) {
  if (!sm90 || m <= 0 || n <= 0 || b <= 0 || sms <= 0) return kHw64x64;
  const i128 useful = i128{m} * n * b;  // C's elements: fits int64 in a valid call
  int32_t best = kHw128x128;
  i128 least = 0;
  for (int32_t t = 0; t < kHwTileCount; ++t) {
    const HwTileShape& s = kHwTiles[t];
    const i128 tiles = i128{(m - 1) / s.m + 1} * ((n - 1) / s.n + 1) * b, area = s.m * s.n;
    const i128 rounds = (tiles + sms - 1) / sms;
    const i128 x = rounds * sms * area * 1024 / useful, y = tiles * area * 1024 / useful;
    const i128 clock = 2 * s.clock * x, power = s.power * (y + 1024);
    const i128 cost = x * (clock > power ? clock : power);
    if (t == 0 || cost < least) best = t, least = cost;
  }
  return best;
}
// The fastest measured of the three tiles (H100 and H200):
static_assert(hw_tile_rule(1536, 1536, 1, true, 132) == kHw64x128);  // 144 tiles of 128x128: 2 rounds
static_assert(hw_tile_rule(1024, 1024, 1, true, 132) == kHw64x128);
static_assert(hw_tile_rule(256, 256, 1, true, 132) == kHw64x64);
static_assert(hw_tile_rule(2048, 2048, 1, true, 132) == kHw128x128);
static_assert(hw_tile_rule(3000, 3000, 1, true, 132) == kHw128x128);
static_assert(hw_tile_rule(4096, 4096, 1, true, 132) == kHw128x128);
static_assert(hw_tile_rule(8192, 8192, 1, true, 132) == kHw128x128);
static_assert(hw_tile_rule(589824, 64, 1, true, 132) == kHw64x64);
// 16 x 1024^3: with a permuted C 64x128 was 1-6 % faster (its stores), otherwise 128x128 is.
static_assert(hw_tile_rule(1024, 1024, 16, true, 132) == kHw128x128);
static_assert(hw_tile_rule(1, 1, INT64_MAX, true, 132) == kHw64x64);  // no overflow
static_assert(hw_tile_rule(4096, 4096, 1, false, 132) == kHw64x64);

// The FP64 pack's kernel (hwgemm_pack): the tiled smem-transpose pack when the source's fastest
// index runs along the packed rows (pack_pivot along_rows, radix) and the radix divides b·rows;
// else the element-wise pack.
constexpr bool hw_pack_tiled(bool along_rows, int64_t radix, int64_t b, int64_t rows) {
  return along_rows && radix >= 1 && (b * rows) % radix == 0;
}

// The tiled pack's tile: 2^lg_q rows along the source's fast index x 2^lg_h along K, at most
// kHwPackTile elements. 32 x 32 when both sides have that many; a short side (Q rows along the
// fast index, e.g. 2 batches, or k_hat) gives its share to the other, so the tile stays full.
constexpr int kHwPackTile = 1024, kHwPackTileLg = 10;
struct HwPackTile {
  int32_t lg_q, lg_h;
};
constexpr HwPackTile hw_pack_tile(int64_t Q, int64_t k_hat) {
  const auto lg_up = [](int64_t x, int32_t most) {  // the smallest lg with 2^lg >= x, at most `most`
    int32_t lg = 0;
    while (lg < most && (int64_t{1} << lg) < x) ++lg;
    return lg;
  };
  const int32_t h = lg_up(k_hat, 5), q = lg_up(Q, kHwPackTileLg - h);
  return q >= 5 ? HwPackTile{q, h} : HwPackTile{q, lg_up(k_hat, kHwPackTileLg - q)};
}
static_assert(hw_pack_tile(1 << 20, 4096).lg_q == 5 && hw_pack_tile(1 << 20, 4096).lg_h == 5);
static_assert(hw_pack_tile(2, 1024).lg_q == 1 && hw_pack_tile(2, 1024).lg_h == 9);
static_assert(hw_pack_tile(1000, 16).lg_q == 6 && hw_pack_tile(1000, 16).lg_h == 4);

}  // namespace imd::detail
