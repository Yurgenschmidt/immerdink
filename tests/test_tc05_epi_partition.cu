// The B200 tcgen05 K4 epilogue's per-thread partition, on the host (issue 109, Step 5). No GPU.
//
// k4_tc05_epilogue.cuh stores each thread's 32 accumulators of a chunk as 32 consecutive bytes of one W row (two 16-byte
// stores), and takes the row and first column from CuTe's partition of an identity tensor. That is only right if, for the
// exact partition the kernel uses (tc05_epi_partition: the kernel's TMEM accumulator, Tc05EpiTile, SM100_TMEM_LOAD_32dp32b32x),
//   (a) value j of thread t in chunk c is tile element (t, 32 c + j): one row per thread, 32 consecutive columns, and
//   (b) the warp-wide TMEM source of the chunk (tcgen05.ld is warp-collective) maps (value j, lane l of the warp) to TMEM
//       lane 32 (t / 32) + l, column (stage base) + 32 c + j: the address the MMA wrote element (32 (t / 32) + l, 32 c + j) to
//       (layout D of PTX 9.7.18.8.1, M = 128, cta_group::1: row m at lane m). With the copy atom's own thread -> lane rule
//       (thread l of the warp receives lane l, value j = column j: tests/test_tc05_tmem.cu), (a) and (b) say thread t
//       receives exactly the accumulators of its row.
// Both are checked here for every thread, chunk, value and both accumulator stages, with the kernel's own TiledMma and
// accumulator tensor (TiledMma::make_fragment_C, as cutlass/detail/sm100_tmem_helper.hpp builds it).
#include <cstdint>
#include <cstdio>

#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm100.hpp>
#include <cute/atom/mma_traits_sm100.hpp>

#include "k4/sm100/k4_tc05_epilogue.cuh"

using namespace cute;

int main() {
  using Mma = decltype(make_tiled_mma(SM100_MMA_S8_SS<int8_t, int8_t, int32_t, 128, 256, UMMA::Major::K, UMMA::Major::K>{}));
  // ((MMA_TILE_M, MMA_TILE_N), MMA_M, MMA_N, ACC_PIPE) with 2 accumulator stages (the kernel: AccumulatorPipelineStageCount 2)
  auto acc_shape = partition_shape_C(Mma{}, make_shape(Int<128>{}, Int<256>{}));
  Tensor acc = Mma::make_fragment_C(append(acc_shape, Int<2>{}));
  long checked = 0, bad = 0;
  for (int stage = 0; stage < 2; ++stage) {
    Tensor tAcc = acc(make_coord(_, _), _0{}, _0{}, stage);  // (128, 256) of this stage, as operator() slices it
    Tensor cD = make_identity_tensor(make_shape(Int<128>{}, Int<256>{}));
    for (int t = 0; t < 128; ++t) {
      auto [tiled_t2r, tTR_tAcc, tTR_cD] = imd::sm100::tc05_epi_partition(tAcc, cD, t);
      if (t == 0 && stage == 0) {
        std::printf("tTR_tAcc ");
        print(tTR_tAcc.layout());
        std::printf("\ntTR_cD ");
        print(tTR_cD.layout());
        std::printf("\n");
      }
      constexpr int kChunks = 256 / 32;
      for (int c = 0; c < kChunks; ++c) {
        Tensor a = tTR_tAcc(_, _, _, _0{}, c);
        Tensor d = tTR_cD(_, _, _, _0{}, c);
        if (size(a) != 32 * 32 || size(d) != 32) {
          if (bad < 5) std::printf("FAIL stage %d thread %d chunk %d: sizes %d, %d\n", stage, t, c, int(size(a)), int(size(d)));
          ++bad;
          continue;
        }
        for (int j = 0; j < 32; ++j) {
          ++checked;
          const auto rc = d(j);
          if (int(get<0>(rc)) != t || int(get<1>(rc)) != 32 * c + j) {
            if (bad < 5)
              std::printf("FAIL stage %d thread %d chunk %d value %d: coordinate (%d, %d), want (%d, %d)\n", stage, t, c, j, int(get<0>(rc)),
                          int(get<1>(rc)), t, 32 * c + j);
            ++bad;
          }
          for (int l = 0; l < 32; ++l) {
            ++checked;
            const uint32_t addr = uint32_t(raw_pointer_cast(a.data() + a.layout()(j + 32 * l)));
            const uint32_t want = (uint32_t(32 * (t / 32) + l) << 16) + uint32_t(stage * 256 + 32 * c + j);
            if (addr != want) {
              if (bad < 5)
                std::printf("FAIL stage %d thread %d chunk %d value %d lane %d: TMEM 0x%08x, want 0x%08x\n", stage, t, c, j, l, addr, want);
              ++bad;
            }
          }
        }
      }
    }
  }
  if (bad) {
    std::printf("tc05_epi_partition: %ld of %ld values wrong\n", bad, checked);
    return 1;
  }
  std::printf("PASS  tc05_epi_partition: %ld coordinates and TMEM addresses (2 stages x 128 threads x 8 chunks x 32 values, x 32 lanes): "
              "thread t holds row t, 32 consecutive columns per chunk, from the TMEM lanes and columns the MMA wrote\n", checked);
  return 0;
}
