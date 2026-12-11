// Host-side oracle for where the B200 (sm_100a) INT8 MMA leaves its results in tensor memory, and which thread reads what
// (issue 109, docs/NOTES-B200.md). No GPU is used.
//
// Tensor memory (TMEM) is a per-SM store of 128 lanes x 512 columns of 32 bits that tcgen05.mma writes its accumulator to.
// An address is (lane << 16) | column. The planned K4 epilogue reads the accumulator with tcgen05.ld.32x32b and turns it
// into byte planes; if it reads the wrong lane or column for an output element, every result is wrong. This test checks
// CuTe's description of both against a transcription of the PTX ISA 9.5 figures, so a CUTLASS update that changes them
// fails here, on any machine, before the kernel runs on a B200.
//
// The transcription (PTX ISA 9.5; the figures were read as images, docs.nvidia.com/cuda/parallel-thread-execution):
//   Section 9.7.18.2.3.1.1, Figure 186 (matrix fragment for .32x32b): a warp's tcgen05.ld.32x32b.xN reads 32 lanes;
//     thread t gets lane (base lane + t), and its register r_j holds column (base column + j), j < N.
//   Section 9.7.18.10.5.4, Figures 217 and 218 (Layout D: M = 128, cta_group::1): accumulator row m is lane m, column n
//     of the tile is column n; rows 32w .. 32w + 31 are reachable only by warps with warp rank % 4 == w (addresses
//     0x0000, 0x0020, 0x0040, 0x0060 in the lane field).
//   Section 9.7.18.10.5.1, Figures 211 and 212 (Layout A: M = 256, cta_group::2): rows 0-127 are in the even CTA of the
//     pair, rows 128-255 in the odd one, with the same warp-rank rule on m % 128. Figure 212 labels rows 128-255 with lane
//     fields 0x0080-0x00E0, a pair-wide row numbering, not the address the odd CTA uses: the PTX text gives a CTA 128 lanes
//     (section 9.7.18.1) and lets tcgen05.ld read only its own CTA's TMEM, with warp-rank % 4 == w reaching lanes 32w ..
//     32w + 31 (section 9.7.18.8.1), so Figure 211's "warp-rank % 4 == 0 + Odd CTA" rows 128-159 are lanes 0-31 there;
//     Figure 214 (Layout B, the other cta_group::2 layout) labels the odd CTA's rows with per-CTA addresses; CuTe
//     (tmem_frg, N_SM = 2, M_MMA = 128), CUTLASS's 2-SM tutorial and kernel, DeepGEMM and ThunderKittens all read lanes
//     0-127 in both CTAs. So the odd CTA's row m is at lane m % 128 (checked 2026-12-10; the run kit's layout probe confirms).
//
// Checks: (1) every CuTe tcgen05.ld.32x32b atom (.x1 to .x128) maps (thread, register, bit) to the address Figure 186
// gives; (2) CuTe's int32 accumulator layout for M = 128 (1 SM) and for M = 256 (2 SMs, per CTA) is lane m (m % 128),
// column n, for every planned N; (3) the epilogue rule "warp w reads lanes 32 (w % 4) + t" covers each row exactly once
// with one warpgroup.

#include <cstdint>
#include <cstdio>

#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm100.hpp>
#include <cute/atom/mma_traits_sm100_frag.hpp>

namespace {

int g_checked = 0, g_failed = 0;

void check(bool ok, const char* what, long a, long b, long c)
{
  ++g_checked;
  if (!ok && ++g_failed <= 10) std::printf("MISMATCH %s (%ld, %ld, %ld)\n", what, a, b, c);
}

// Figure 186, in CuTe's bit addressing of TMEM (a lane is 1 << 21 bits = 1 << 16 columns of 32 bits)
constexpr long ptx_ld_bit(int t, int j, int b) { return (long(t) << 21) + long(j) * 32 + b; }

template <class Atom, int N>
void check_ld_atom()
{
  using T = cute::Copy_Traits<Atom>;
  static_assert(cute::size(typename T::ThrID{}) == 32, "a tcgen05.ld atom is one warp");
  const typename T::ValID val{};
  const typename T::DstLayout dst{};
  for (int t = 0; t < 32; ++t)
    for (int j = 0; j < N; ++j)
      for (int b = 0; b < 32; b += 31)  // the first and last bit of each register
        check(long(val(dst(t, j * 32 + b))) == ptx_ld_bit(t, j, b), "tcgen05.ld.32x32b", N, t, j);
}

// Layout D / Layout A per CTA: (m, n) -> (m % 128) << 16 | n, in int32 elements
constexpr long ptx_acc(int m, int n) { return (long(m % 128) << 16) + n; }

template <int NSM, int N>
void check_acc()
{
  using namespace cute;
  auto t = UMMA::tmem_frg<int32_t, uint32_t, NSM>::make(Shape<Shape<_128, Int<N>>, _1, _1>{});
  auto L = t.layout();
  for (int m = 0; m < 128 * NSM; ++m)
    for (int n = 0; n < N; ++n)
      check(long(L(make_coord(m % 128, n), 0, 0)) == ptx_acc(m, n), NSM == 1 ? "Layout D accumulator" : "Layout A accumulator",
            N, m, n);
}

}  // namespace

int main()
{
  using namespace cute;
  check_ld_atom<SM100_TMEM_LOAD_32dp32b1x, 1>();
  check_ld_atom<SM100_TMEM_LOAD_32dp32b2x, 2>();
  check_ld_atom<SM100_TMEM_LOAD_32dp32b4x, 4>();
  check_ld_atom<SM100_TMEM_LOAD_32dp32b8x, 8>();
  check_ld_atom<SM100_TMEM_LOAD_32dp32b16x, 16>();
  check_ld_atom<SM100_TMEM_LOAD_32dp32b32x, 32>();
  check_ld_atom<SM100_TMEM_LOAD_32dp32b64x, 64>();
  check_ld_atom<SM100_TMEM_LOAD_32dp32b128x, 128>();
  const int ld = g_checked;
  // the planned tiles: 1 SM 128 x 256; 2 SMs 256 x 256 and 256 x 128 (128 rows per CTA)
  check_acc<1, 256>();
  check_acc<2, 256>();
  check_acc<2, 128>();
  const int acc = g_checked - ld;
  // the epilogue rule: one warpgroup (warps 4..7 here, as any warpgroup), warp w, thread t -> row 32 (w % 4) + t
  int seen[128] = {};
  for (int w = 4; w < 8; ++w)
    for (int t = 0; t < 32; ++t) ++seen[32 * (w % 4) + t];
  for (int m = 0; m < 128; ++m) check(seen[m] == 1, "warpgroup row cover", m, seen[m], 0);
  std::printf("%s: %d tcgen05.ld.32x32b addresses, %d accumulator elements, 128 rows: %d mismatches\n", g_failed ? "FAIL" : "PASS",
              ld, acc, g_failed);
  return g_failed ? 1 : 0;
}
