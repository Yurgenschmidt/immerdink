// Host-side check of the register order the Hopper K4 fast epilogue assumes, for the REAL TiledMma of every variant
// (issue 17, docs/NOTES-17.md; reviewer item). No GPU is used: CuTe's partition_C is evaluated on the host.
//
// For each variant of src/k4/hopper/k4_hopper_variants.def and every thread t of its TiledMma, the accumulator register i must hold
// the element K4ModEpilogue / HopperEpilogue assume:
//   rep = i / (N / 2), v = i % (N / 2), wg = t / 128, warp = (t % 128) / 32, lane = t % 32
//   row = 64 (wg + kWG rep) + 16 warp + lane / 4 + 8 ((v / 2) % 2),   column = 8 (v / 4) + 2 (lane % 4) + v % 2
// with kWG = (rows of the TiledMma) / 64 and kRep = registers / (N / 2). Every element of the CTA tile must be held exactly once.
//
// Then the library's tile scheduler (k4/hopper/exact_tile_scheduler.hpp): its setup, its grid and its block-to-tile function, with the
// blocks stepping through the launch as the kernel does (the stepping itself is device code, tested by k4_wgmma_exact on a Hopper). The blocks of the
// persistent grid together compute every output tile exactly once and at most one tile row more (an odd row count with a 2 x 1 cluster).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>
#include <utility>
#include <vector>

#include "k4/hopper/exact_tile_scheduler.hpp"
#include "k4/hopper/k4_hopper.cuh"

namespace {
using namespace imd::hopper;
using namespace cute;
namespace cg = cutlass::gemm;
using Coop = cg::KernelTmaWarpSpecializedCooperative;
using Ping = cg::KernelTmaWarpSpecializedPingpong;
using _1 = Int<1>;
using _2 = Int<2>;
int failures = 0, checked = 0, checked_shapes = 0;

template <class Tile, class Cluster, class Sched>
void check(const char* name) {
  using V = Variant<Tile, Cluster, Sched, false, false>;
  using Mma = typename V::Main::TiledMma;
  constexpr int TM = int(size<0>(Tile{})), TN = int(size<1>(Tile{}));
  const int threads = int(size(Mma{}));
  const int kWG = int(tile_size<0>(Mma{})) / 64;
  Tensor cD = make_identity_tensor(make_shape(Int<TM>{}, Int<TN>{}));
  std::set<std::pair<int, int>> seen;
  for (int t = 0; t < threads; ++t) {
    auto thr = Mma{}.get_thread_slice(t);
    Tensor tC = thr.partition_C(cD);
    const int regs = int(size(tC));
    const int kRep = regs / (TN / 2);
    if (kRep * (TN / 2) != regs || 64 * kWG * kRep != TM) {
      std::printf("FAIL %s: %d registers, kRep %d, kWG %d do not tile %d x %d\n", name, regs, kRep, kWG, TM, TN);
      ++failures;
      return;
    }
    const int wg = t / 128, warp = (t % 128) / 32, lane = t % 32;
    for (int i = 0; i < regs; ++i) {
      const int rep = i / (TN / 2), v = i % (TN / 2);
      const int row = 64 * (wg + kWG * rep) + 16 * warp + lane / 4 + 8 * ((v / 2) % 2);
      const int col = 8 * (v / 4) + 2 * (lane % 4) + (v % 2);
      const int gr = int(get<0>(tC(i))), gc = int(get<1>(tC(i)));
      ++checked;
      if (gr != row || gc != col) {
        std::printf("FAIL %s: thread %d register %d is (%d, %d), the epilogue assumes (%d, %d)\n", name, t, i, gr, gc, row, col);
        ++failures;
        return;
      }
      seen.insert({row, col});
    }
  }
  if (int(seen.size()) != TM * TN) {
    std::printf("FAIL %s: %zu distinct elements for a %d x %d tile\n", name, seen.size(), TM, TN);
    ++failures;
  }
}

void check_scheduler(int m, int n, int batches, int swizzle, cg::kernel::detail::RasterOrderOptions raster, int clusters) {
  using S = ExactTileScheduler;
  using Tile = Shape<Int<128>, Int<256>, Int<128>>;
  using Cluster = Shape<_2, _1, _1>;
  cutlass::KernelHardwareInfo hw{};
  hw.sm_count = 2 * clusters, hw.max_active_clusters = clusters;
  S::Arguments args{};
  args.max_swizzle_size = swizzle, args.raster_order = raster;
  const auto shape = make_shape(m, n, 128, batches);
  const S::Params p = S::to_underlying_arguments(shape, Tile{}, Cluster{}, hw, args);
  args.max_swizzle_size = 1 << p.log_swizzle_size_;  // as GemmUniversal::get_grid_shape passes it
  const dim3 grid = S::get_grid_shape(p, shape, Tile{}, Cluster{}, hw, args);
  const int tm = (m + 127) / 128, tn = (n + 255) / 256, rows = (tm + 1) / 2 * 2;
  const uint64_t total = uint64_t(rows) * tn * batches, blocks = uint64_t(grid.x) * grid.y * grid.z;
  const bool along_n = p.raster_order_ == S::RasterOrder::AlongN;
  // the strip width asked for (CUTLASS's rule for small grids), not a narrower one: the result would be right, but slow
  const int least = std::min(rows, tn), width = swizzle >= 8 && least >= 6 ? 8 : swizzle >= 4 && least >= 3 ? 4 : swizzle >= 2 && least >= 2 ? 2 : 1;
  const auto want = along_n ? imd::detail::k4_tile_order(rows / 2, tn, width) : imd::detail::k4_tile_order(tn, rows / 2, width);
  bool ok = p.order.major == want.major && p.order.narrow == want.narrow && p.order.wide == want.wide && p.blocks_per_problem_ == total && blocks == std::min<uint64_t>(2 * clusters, total) && grid.z == 1 &&
            (along_n ? grid.x == 2 : grid.y == 1 && grid.x % 2 == 0);
  std::vector<char> seen(total, 0);
  uint64_t tiles = 0;
  for (uint64_t b = 0; ok && b < blocks; ++b)
    for (uint64_t i = b;; i += blocks) {
      const auto w = S::work_at(p, p.order, i);
      if (!w.is_valid()) break;
      ok = w.M_idx >= 0 && w.M_idx < rows && w.N_idx >= 0 && w.N_idx < tn && w.L_idx >= 0 && w.L_idx < batches;
      // the two blocks of a cluster (b even, b + 1) share the B tile: same column and batch, row b % 2 of the cluster
      const auto first = S::work_at(p, p.order, i - i % 2);
      ok = ok && w.M_idx == first.M_idx + int(i % 2) && first.M_idx % 2 == 0 && w.N_idx == first.N_idx && w.L_idx == first.L_idx;
      if (!ok || seen[(uint64_t(w.L_idx) * rows + w.M_idx) * tn + w.N_idx]++) {
        ok = false;
        break;
      }
      ++tiles;
    }
  ++checked_shapes;
  if (!ok || tiles != total) {
    std::printf("FAIL scheduler: m %d n %d batches %d swizzle %d raster %d clusters %d: %llu of %llu tiles\n", m, n, batches, swizzle, int(raster), clusters,
                (unsigned long long)tiles, (unsigned long long)total);
    ++failures;
  }
}
}  // namespace

int main() {
#define K4H_VARIANT(NAME, TILE_M, TILE_N, TILE_K, CLM, CLN, SCHED, ADD, FAST) \
  if (FAST) check<Shape<Int<TILE_M>, Int<TILE_N>, Int<TILE_K>>, Shape<Int<CLM>, Int<CLN>, _1>, SCHED>(#NAME);
#include "k4/hopper/k4_hopper_variants.def"
#undef K4H_VARIANT
  using R = cg::kernel::detail::RasterOrderOptions;
  for (int clusters : {1, 57, 66})
    for (int swizzle : {1, 2, 4, 8})
      for (R raster : {R::Heuristic, R::AlongM, R::AlongN})
        for (int m : {1, 128, 129, 700, 2048, 4100, 10752, 15488})
          for (int n : {16, 256, 272, 1500, 4096, 8208, 10752, 15616})
            for (int batches : {1, 3}) check_scheduler(m, n, batches, swizzle, raster, clusters);
  if (failures) {
    std::printf("%d check(s) failed (register order of a variant, or the tile scheduler)\n", failures);
    return 1;
  }
  std::printf("PASS  %d registers of the fast-epilogue variants sit where the epilogue assumes; the tile scheduler covers %d launches exactly once\n", checked, checked_shapes);
  return 0;
}
