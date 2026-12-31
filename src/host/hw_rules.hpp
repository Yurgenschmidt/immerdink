#pragma once
// IMD_HWGEMM's plan-time rules shared by the device library (src/hwgemm.cu) and the GPU-free
// host library (the performance model, DESIGN §6i.5): one definition, so the prediction and the
// run pick the same tile and the same pack kernel. Header-only, no CUDA.

#include <cstdint>

#include "checked.hpp"

namespace imd::detail {

// The GEMM tiles (src/hwgemm/): 128x128 and 64x128 need the Sm90 kernel family; Sm80 has 64x64.
// 128x64 (issue 75) is the k8 loop with half the columns, so two blocks fit on an SM: for a C at most 64 columns
// wide past a multiple of 128, and for short k. Only the own kernel has it (stage 1's CUTLASS GEMM does not).
// 32x64 (issue 75) likewise, for a C of few tiles: twice as many tiles as with 64x64 keep more SMs busy (hw_fits_32x64).
enum HwTile : int32_t { kHw128x128 = 0, kHw64x128 = 1, kHw64x64 = 2, kHw128x64 = 3, kHw32x64 = 4, kHwTileCount = 5 };
constexpr int32_t kHwTileCutlass = 3;  // the tiles before this one exist on stage 1 and have a row of their own in the kernel tables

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
// sm90 = false (the Sm80 kernel family: outside compute capability 9.x, hw_sm90_class, or a binary
// without usable Sm90 kernels): always 64x64.
// Whether a card of this compute capability takes the Sm90 kernel family (the 128x128 and 64x128
// tiles, the k8 main loop): 9.x only. Their 128-row tiles need more shared memory per block than
// sm_8x and sm_12x allow (on sm_120 the launch failed with cudaErrorInvalidValue, PR #100), and
// sm_10x is untested. Every other card runs the Sm80 family's 64x64 tile.
constexpr bool hw_sm90_class(int cc_major) { return cc_major == 9; }
static_assert(hw_sm90_class(9) && !hw_sm90_class(8) && !hw_sm90_class(10) && !hw_sm90_class(12));

// Whether the card has FP64 tensor-core instructions at all (mma.sync m8n8k4 .f64: sm_80, PTX ISA). Without
// them IMD_HWGEMM is refused at plan creation (DESIGN §6h.7).
constexpr bool hw_fp64_class(int cc_major) { return cc_major >= 8; }

// §6i.7 routing (issue 75 step 2): a fully affine call runs through the own kernel (the k8 loop)
// instead of stage 1's CUTLASS GemmUniversal when it is on the Sm90 family, the GEMM's own C is
// row-major and k is at least the tile's limit; always on 128x64 and 32x64, which stage 1 does not have. The
// limits (H200): 128x128 from 16: with the short store (hw_k8.cuh IMD_K8_SHORT) k = 16 to 96 gained 5 to 13 % (8192
// products of 128 x 1200, 2048^2, 3000^2, 4096^2); before calls with alpha or beta had a short store
// too, they gained -2 to +1 %. By default this limit decides below k = 16 and from 65 on: hw_tile_rule gives 128x64 between. Shorter k is
// not measured. 64x128 from 1024: k = 1536 gained 3 to 4 %, k = 800 (zpq) lost 3 %.
// 64x64 from 1024: 1764 x 256 gained 5 to 7 % at k = 1024, 16 % at 4096, and lost 5 to 8 % at 512; below
// the limit the own kernel, too, runs CUTLASS's loop on this tile (hw_own_sm90.cu).
constexpr int64_t hw_route_kmin_of(int32_t tile) { return tile == kHw128x128 ? 16 : 1024; }
constexpr int64_t kHwRouteDefault = INT64_MIN;  // kmin: the limits above; >= 0: this one for every tile; other < 0: never
constexpr bool hw_route_rule(bool fully_affine, bool c_row, bool sm90, int32_t tile, int64_t k, int64_t kmin) {
  if (!fully_affine || !c_row || !sm90) return false;
  if (tile == kHw128x64 || tile == kHw32x64) return true;
  if (kmin == kHwRouteDefault) kmin = hw_route_kmin_of(tile);
  return kmin >= 0 && k >= kmin;
}

struct HwTileShape {
  int32_t m, n, clock, power;
};
// 128x64's weights are fitted to 22 H200 cases with k = 16 to 8192 (issue 75, 2026-12-25); clock 8 to 10 with
// power 19 to 22 picks the same tiles there.
// 32x64 is not in the model below (hw_fits_32x64 picks it); its weights are used for a second launch only (hw_split_rule): 13 from its time per step, 31 from
// 1792 x 256, which runs in two rounds (H200).
constexpr HwTileShape kHwTiles[kHwTileCount] = {{128, 128, 10, 16}, {64, 128, 10, 18}, {64, 64, 11, 22}, {128, 64, 10, 20}, {32, 64, 13, 31}};
// The 32x64 tile is taken when all of C is at most one such tile per SM and k is long enough. An SM then has one tile whatever
// the tile is, so the smallest is done first, although it takes 1.2 times as long per flop as 64x64. H200, 132 SMs, against the
// library without it: 512^2 (128 tiles) +22, +48, +43, +39 % at k = 256, 512, 1024, 4096, 256^2 +25 to +64 %; at k = 128 +3 and +7 %.
// In two rounds 1024 x 512 (256 tiles) loses 15 % at k = 2048.
constexpr int64_t kHw32x64Kmin = 256;
constexpr bool hw_fits_32x64(int64_t m, int64_t n, int64_t b, int64_t k, int sms) {
  return k >= kHw32x64Kmin && i128{(m - 1) / 32 + 1} * ((n - 1) / 64 + 1) * b <= sms;
}
// Short k: where the model below takes 128x128, 128x64 does for k = 16 to 64. A tile's fixed work (start, last sums, the store of C)
// is then a large part of its time, and with two blocks per SM one can compute while the other does it. H200, with the short store,
// against 128x128: +4 to +22 % at k = 16, 32 and 64 (four shapes); +2 to +15 % at 96, +3 to +8 % at 128, -1 % at 256 (one shape).
constexpr int64_t kHwShortKmin = 16, kHwShortKmax = 64;
// own: the call can run on the own kernel, which has the 128x64 and the 32x64 tile. k = 0: without the 32x64 tile and the rule for short k,
// for a choice that must not depend on k or on the card.
constexpr int32_t hw_tile_rule(int64_t m, int64_t n, int64_t b, int64_t k, bool sm90, int sms, bool own = true) {
  if (!sm90 || m <= 0 || n <= 0 || b <= 0 || sms <= 0) return kHw64x64;
  if (own && hw_fits_32x64(m, n, b, k, sms)) return kHw32x64;
  const i128 useful = i128{m} * n * b;  // C's elements: fits int64 in a valid call
  int32_t best = kHw128x128;
  i128 least = 0;
  for (const int32_t t : {kHw128x128, kHw64x128, kHw128x64, kHw64x64}) {
    if (t == kHw128x64 && !own) continue;
    const HwTileShape& s = kHwTiles[t];
    const i128 tiles = i128{(m - 1) / s.m + 1} * ((n - 1) / s.n + 1) * b, area = s.m * s.n;
    const i128 rounds = (tiles + sms - 1) / sms;
    const i128 x = rounds * sms * area * 1024 / useful, y = tiles * area * 1024 / useful;
    const i128 clock = 2 * s.clock * x, power = s.power * (y + 1024);
    const i128 cost = x * (clock > power ? clock : power);
    if (t == kHw128x128 || cost < least) best = t, least = cost;
  }
  if (own && best == kHw128x128 && k >= kHwShortKmin && k <= kHwShortKmax) return kHw128x64;
  return best;
}
// The fastest measured of the three tiles (H100 and H200):
static_assert(hw_tile_rule(1536, 1536, 1, 0, true, 132) == kHw64x128);  // 144 tiles of 128x128: 2 rounds
static_assert(hw_tile_rule(1024, 1024, 1, 0, true, 132) == kHw64x128);
static_assert(hw_tile_rule(256, 256, 1, 0, true, 132) == kHw64x64);
static_assert(hw_tile_rule(2048, 2048, 1, 0, true, 132) == kHw128x128);
static_assert(hw_tile_rule(3000, 3000, 1, 0, true, 132) == kHw128x128);
static_assert(hw_tile_rule(4096, 4096, 1, 0, true, 132) == kHw128x128);
static_assert(hw_tile_rule(8192, 8192, 1, 0, true, 132) == kHw128x128);
static_assert(hw_tile_rule(589824, 64, 1, 0, true, 132) == kHw128x64);
static_assert(hw_tile_rule(589824, 64, 1, 0, true, 132, false) == kHw64x64);  // stage 1
static_assert(hw_tile_rule(589824, 32, 1, 0, true, 132) == kHw128x64);
static_assert(hw_tile_rule(589824, 96, 1, 0, true, 132) == kHw128x128);
static_assert(hw_tile_rule(64, 589824, 1, 0, true, 132) == kHw64x128);
static_assert(hw_tile_rule(8192, 64, 1, 0, true, 132) == kHw64x64);  // one round: 128 tiles of 64x64
// 16 x 1024^3: with a permuted C 64x128 was 1-6 % faster (its stores), otherwise 128x128 is.
static_assert(hw_tile_rule(1024, 1024, 16, 0, true, 132) == kHw128x128);
static_assert(hw_tile_rule(1, 1, INT64_MAX, 0, true, 132) == kHw64x64);  // no overflow
static_assert(hw_tile_rule(4096, 4096, 1, 0, false, 132) == kHw64x64);
static_assert(hw_tile_rule(512, 512, 1, 4096, true, 132) == kHw32x64);
static_assert(hw_tile_rule(512, 512, 1, 255, true, 132) == kHw64x64);
static_assert(hw_tile_rule(512, 512, 1, 4096, true, 127) == kHw64x64);         // 128 tiles
static_assert(hw_tile_rule(512, 512, 1, 4096, true, 132, false) == kHw64x64);  // stage 1
static_assert(hw_tile_rule(1792, 256, 1, 4096, true, 132) == kHw64x64);
static_assert(hw_tile_rule(64, 64, 66, 4096, true, 132) == kHw32x64);
static_assert(hw_tile_rule(64, 64, 67, 4096, true, 132) != kHw32x64);
static_assert(!hw_fits_32x64(INT32_MAX, INT32_MAX, INT64_MAX, INT64_MAX, 132));  // no overflow
static_assert(hw_tile_rule(512, 512, 1, 4096, false, 132) == kHw64x64);
static_assert(hw_tile_rule(4096, 4096, 1, 15, true, 132) == kHw128x128 && hw_tile_rule(4096, 4096, 1, 16, true, 132) == kHw128x64);
static_assert(hw_tile_rule(4096, 4096, 1, 64, true, 132) == kHw128x64 && hw_tile_rule(4096, 4096, 1, 65, true, 132) == kHw128x128);
static_assert(hw_tile_rule(4096, 4096, 1, 64, true, 132, false) == kHw128x128);  // stage 1
static_assert(hw_tile_rule(1536, 1536, 1, 64, true, 132) == kHw64x128);          // only where the model takes 128x128
// An RTX PRO 6000 Blackwell (compute capability 12.0, 188 SMs) gets 64x64 for every shape.
static_assert(hw_tile_rule(8192, 8192, 1, 0, hw_sm90_class(12), 188) == kHw64x64);
static_assert(hw_tile_rule(8192, 8192, 1, 0, hw_sm90_class(9), 132) == kHw128x128);

// The narrow last columns (DESIGN §6i.7, issue 75 step 4). With a 128-wide tile and n = 128 q + r,
// 0 < r <= 64, the last column of tiles is at most half full, yet each of its tiles takes a whole
// tile's time and power. Running those r columns as a second launch of 64x64 tiles (the same K
// order, hence the same bits) halves that waste. The rule uses the tile rule's time model per
// launch, T^2 ~ X max(2 c X, p (Y + U)) (X: whole rounds, Y: whole tiles, U: useful elements, all
// times the tile's area, in 1024ths of the call's useful elements), and splits iff
// T(main) + T(narrow) < 63/64 T(one launch), a margin for the extra launch's gap, which the model
// does not have: sqrt(a) + sqrt(b) < sqrt(c') with c' = (63/64)^2 c, in integers as c' - a - b > 0
// and 4 a b < (c' - a - b)^2 (a main tile holds >= 128 useful elements, so x < 2^19: no overflow).
// A call of one round or less keeps one launch. Returns r (the columns of the second launch), else 0. m, n: the
// GEMM's own (after stage 1's C^T swap, as hw_tile_rule).
// The columns a narrow launch could take: r = n mod 128 if the tile is 128 wide, n >= 128 and
// 0 < r <= 64; else 0. (The benchmark hook hw_narrow_override = 1 takes them whatever the model says.)
constexpr int64_t hw_narrow_cols(int64_t n, int32_t tile) {
  if (tile < 0 || tile >= kHwTileCount || kHwTiles[tile].n != 128 || n < 128) return 0;
  const int64_t r = n % 128;
  return r <= 64 ? r : 0;
}
// What a launch accepts: the first launch takes whole columns of the plan's tile.
constexpr bool hw_narrow_ok(int64_t n, int64_t r, int32_t tile) {
  return r == 0 || (tile >= 0 && tile < kHwTileCount && r > 0 && r < n && (n - r) % kHwTiles[tile].n == 0);
}
constexpr int64_t hw_narrow_rule(int64_t m, int64_t n, int64_t b, int32_t tile, int sms) {
  const int64_t r = hw_narrow_cols(n, tile);
  if (r == 0 || m <= 0 || b <= 0 || sms <= 0) return 0;
  const HwTileShape& t = kHwTiles[tile];
  const i128 U = i128{m} * n * b;
  const auto cost = [&](const HwTileShape& s, int64_t cols) {
    const i128 tiles = i128{(m - 1) / s.m + 1} * ((cols - 1) / s.n + 1) * b, area = s.m * s.n;
    const i128 x = (tiles + sms - 1) / sms * sms * area * 1024 / U, y = tiles * area * 1024 / U;
    const i128 u = i128{m} * cols * b * 1024 / U;
    const i128 clock = 2 * s.clock * x, power = s.power * (y + u);
    return x * (clock > power ? clock : power);
  };
  if (i128{(m - 1) / t.m + 1} * ((n - 1) / t.n + 1) * b <= sms) return 0;
  const i128 a = 4096 * cost(t, n - r), bn = 4096 * cost(kHwTiles[kHw64x64], r);
  const i128 d = 3969 * cost(t, n) - a - bn;
  return d > 0 && 4 * a * bn < d * d ? r : 0;
}
// H100 / H200 shapes of the batch job (immerdink-eval analysis/20261209-narrow/rule.py): the
// model gains 4.5, 5.0 and 3.2 %; with 640 against 700 columns it predicted the measured 6.5 %.
static_assert(hw_narrow_rule(128, 700, 700, kHw128x128, 132) == 60);   // freebatch
static_assert(hw_narrow_rule(60, 800, 2400, kHw64x128, 132) == 32);    // zpq
static_assert(hw_narrow_rule(128, 1200, 16384, kHw128x128, 132) == 48);  // aqb
static_assert(hw_narrow_rule(512, 576, 64, kHw128x128, 132) == 64);
static_assert(hw_narrow_rule(4096, 4160, 1, kHw128x128, 132) == 0);  // 33 -> 32 + 1 rounds: no gain
static_assert(hw_narrow_rule(2048, 1100, 1, kHw64x128, 132) == 0);   // r = 76 > 64
static_assert(hw_narrow_rule(4096, 129, 1, kHw64x128, 132) == 0);    // one round
static_assert(hw_narrow_rule(128, 700, 700, kHw64x64, 132) == 0);    // already 64 wide
static_assert(hw_narrow_rule(128, 64, 700, kHw128x128, 132) == 0);   // n < 128
static_assert(hw_narrow_rule(4100, 4100, 1, kHw128x128, 132) == 4);  // 9 -> 8 rounds + 1 narrow
static_assert(hw_narrow_rule(2147483520, 2147483452, 1, kHw128x128, 132) == 0);  // gains 0.1 %
static_assert(hw_narrow_rule(1, 2147483452, 1048576, kHw128x128, 132) == 0);

// The last round (DESIGN §6i.7, issue 75). 1536 x 1536 is 288 tiles of 64x128: two full rounds on 132 SMs, and a third in which
// 24 SMs work and 108 wait. When all but the last round's columns are a launch of their own and the rest fits in ONE round of
// small tiles, that round takes a fraction of the time: here 1408 columns are one full round of 128x128, 128 columns 96 tiles of 32x64.
// The rule compares the tile rule's time (T^2 as in hw_narrow_rule) of every main tile with the columns that save it one round,
// and of both small tiles, with the call as planned so far. It must gain 1/16: the second launch costs about 3 us, 3 % of
// two rounds at k = 1024, and shorter calls are left alone. A call of one round on its own tile may also gain, as a full round of
// smaller tiles and a rest (1152 x 1152: 81 tiles of 128x128 leave 51 SMs idle), but only from k = 2048 on, where 1/16 is more than
// those 3 us. Disjoint columns, the same K order: the same bits.
struct HwLaunches {
  int32_t tile;                   // of the first launch
  int64_t narrow = 0;             // the columns of the second launch, 0: none
  int32_t narrow_tile = kHw64x64;
};
constexpr int64_t kHwSplitKmin = 1024;
constexpr i128 hw_isqrt(i128 v) {  // floor(sqrt(v)), v >= 0
  if (v < 2) return v;
  i128 x = 1;
  while (x * x <= v) x *= 2;  // above the root; v < 2^120 here
  for (i128 y = (x + v / x) / 2; y < x; y = (x + v / x) / 2) x = y;
  return x;
}
// m, n: the GEMM's own; plan: the tile and narrow columns so far. Only for calls on the own kernel (stage 1 has no 32x64 tile).
constexpr HwLaunches hw_split_rule(int64_t m, int64_t n, int64_t b, int64_t k, HwLaunches plan, int sms) {
  if (m <= 0 || n <= 0 || b <= 0 || sms <= 0 || k < kHwSplitKmin || plan.tile == kHw32x64) return plan;
  if (b > sms) return plan;  // the rest has at least one tile per batch
  const HwTileShape& ps = kHwTiles[plan.tile];
  if (k < 2 * kHwSplitKmin && i128{(m - 1) / ps.m + 1} * ((n - 1) / ps.n + 1) * b <= sms) return plan;  // one round
  const i128 U = i128{m} * n * b;
  const auto time = [&](int32_t t, int64_t cols) {  // in units that only compare
    if (cols <= 0) return i128{0};
    const HwTileShape& s = kHwTiles[t];
    const i128 tiles = i128{(m - 1) / s.m + 1} * ((cols - 1) / s.n + 1) * b, area = s.m * s.n;
    const i128 x = (tiles + sms - 1) / sms * sms * area * 1024 / U, y = tiles * area * 1024 / U;
    const i128 clock = 2 * s.clock * x, power = s.power * (y + i128{m} * cols * b * 1024 / U);
    return hw_isqrt(x * (clock > power ? clock : power) * 4096);
  };
  HwLaunches best = plan;
  i128 least = (time(plan.tile, n - plan.narrow) + time(plan.narrow_tile, plan.narrow)) * 15 / 16;
  for (const int32_t t : {kHw128x128, kHw64x128, kHw128x64, kHw64x64}) {
    const HwTileShape& s = kHwTiles[t];
    const i128 col = i128{(m - 1) / s.m + 1} * b, tiles = col * ((n - 1) / s.n + 1);  // the tiles of one column of tiles, of C
    const i128 cols = ((tiles + sms - 1) / sms - 1) * sms / col * s.n;
    if (cols <= 0 || cols >= n) continue;
    const int64_t r = static_cast<int64_t>(n - cols);
    for (const int32_t u : {kHw32x64, kHw64x64}) {
      if (i128{(m - 1) / kHwTiles[u].m + 1} * ((r - 1) / kHwTiles[u].n + 1) * b > sms) continue;
      const i128 v = time(t, n - r) + time(u, r);
      if (v < least) best = {t, r, u}, least = v;
    }
  }
  return best;
}
constexpr bool hw_splits(int64_t m, int64_t n, int64_t b, int64_t k, int32_t tile, int64_t r, int32_t small) {  // on 132 SMs
  const int32_t t = hw_tile_rule(m, n, b, k, true, 132);
  const HwLaunches l = hw_split_rule(m, n, b, k, {t, hw_narrow_rule(m, n, b, t, 132)}, 132);
  return l.tile == tile && l.narrow == r && l.narrow_tile == small;
}
static_assert(hw_isqrt(0) == 0 && hw_isqrt(15) == 3 && hw_isqrt(16) == 4 && hw_isqrt(i128{1} << 100) == i128{1} << 50);
static_assert(hw_splits(1536, 1536, 1, 1536, kHw128x128, 128, kHw32x64));
static_assert(hw_splits(1536, 1536, 1, 1023, kHw64x128, 0, kHw64x64));
static_assert(hw_splits(1024, 1024, 1, 8192, kHw64x128, 0, kHw64x64));  // one round
static_assert(hw_splits(70, 2517, 2, 1024, kHw64x128, 0, kHw64x64));   // one round, short k
static_assert(hw_splits(1083, 1231, 1, 2048, kHw64x128, 335, kHw64x64));  // one round of 128x128, 90 tiles
static_assert(hw_splits(2048, 2048, 1, 8192, kHw128x128, 0, kHw64x64));
static_assert(hw_splits(4096, 4096, 1, 8192, kHw128x128, 0, kHw64x64));
static_assert(hw_splits(512, 512, 1, 4096, kHw32x64, 0, kHw64x64));
static_assert(hw_splits(INT32_MAX - 127, INT32_MAX - 127, 1, 1 << 20, kHw128x128, 0, kHw64x64));  // no overflow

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
