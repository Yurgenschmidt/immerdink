// Host-side oracle for the B200 (sm_100a) INT8 MMA's instruction descriptor (issue 109, docs/NOTES-B200.md).
// No GPU is used.
//
// The planned K4 builds tcgen05.mma .kind::i8 descriptors with CuTe (UMMA::make_instr_desc). This test checks them against an
// encoder written independently from the PTX ISA 9.5 text, so a CUTLASS update that changes the encoding fails here, on any
// machine, before the kernel ever runs on a B200.
//
// From PTX ISA 9.5 section 9.7.18.4.2, Table 51 ("Instruction descriptor format for .kind::tf32, .kind::f16, .kind::f8f6f4,
// .kind::i8 and .kind::ti16"), the .kind::i8 column:
//   bits 0-1  sparsity selector (dense: 0)       bit 2  sparsity: dense = 0     bit 3  saturate: no = 0, yes = 1
//   bits 4-5  dtype: S32 = 2                     bit 6  reserved, 0
//   bits 7-9  atype: unsigned 8b = 0, signed 8b = 1      bits 10-12  btype (same encoding)
//   bit 13    negate A: no negate = 0 (the only value for .kind::i8)       bit 14  negate B (likewise)
//   bit 15    transpose A: no = 0, yes = 1        bit 16  transpose B
//   bits 17-22  N >> 3                            bit 23  reserved, 0
//   bits 24-28  M >> 4                            bit 29  K dimension: 0 (dense K = 32)      bits 30-31  0 (no .ws shift)
// "Transpose" is CuTe's MN-major (UMMA::Major::MN); K-major is the untransposed layout.
//
// The shapes .kind::i8 allows (PTX 9.5 section 9.7.18.2.1, the matrix shape table, dense, without .ws):
//   cta_group::1: M = 64 or 128, N = 8, 16, 24, 32, then steps of 16 up to 256;
//   cta_group::2: M = 128 or 256, N = 32 to 256 in steps of 32.
// The planned tiles (2-SM 256 x 256 and 256 x 128, 1-SM 128 x 256) must be among them.
#include <cstdint>
#include <cstdio>
#include <utility>

#include <cute/arch/mma_sm100_desc.hpp>

namespace {

constexpr uint32_t ptx_i8_idesc(int m, int n, bool a_signed, bool b_signed, bool a_mn_major, bool b_mn_major, bool saturate)
{
  return (uint32_t(saturate) << 3) | (2u << 4) | (uint32_t(a_signed) << 7) | (uint32_t(b_signed) << 10) |
         (uint32_t(a_mn_major) << 15) | (uint32_t(b_mn_major) << 16) | (uint32_t(n >> 3) << 17) | (uint32_t(m >> 4) << 24);
}

constexpr bool ptx_i8_shape_ok(int cta_group, int m, int n)
{
  if (cta_group == 1)
    return (m == 64 || m == 128) && (n == 8 || n == 16 || n == 24 || n == 32 || (n > 32 && n <= 256 && n % 16 == 0));
  if (cta_group == 2)
    return (m == 128 || m == 256) && n >= 32 && n <= 256 && n % 32 == 0;
  return false;
}

// the bits Table 51 fixes for every .kind::i8 descriptor: sparsity 0-2, reserved 6 and 23, negate 13-14, K 29, shift 30-31
constexpr uint32_t kFixedZero = 0x7u | (1u << 6) | (1u << 13) | (1u << 14) | (1u << 23) | (1u << 29) | (3u << 30);

static_assert(ptx_i8_shape_ok(2, 256, 256) && ptx_i8_shape_ok(2, 256, 128) && ptx_i8_shape_ok(1, 128, 256),
              "a planned K4 tile is not a legal .kind::i8 shape");
static_assert(!ptx_i8_shape_ok(2, 256, 48) && !ptx_i8_shape_ok(1, 256, 256) && !ptx_i8_shape_ok(1, 128, 40),
              "the shape rule accepts an illegal shape");

int g_checked = 0, g_failed = 0;

template <class A, class B, int M, int N, cute::UMMA::Major AM, cute::UMMA::Major BM, cute::UMMA::Saturate Sat>
void check_one()
{
  const uint32_t cute_bits = uint32_t(cute::UMMA::make_instr_desc<A, B, int32_t, M, N, AM, BM, cute::UMMA::ScaleIn::One,
                                                                  cute::UMMA::ScaleIn::One, Sat>());
  const uint32_t ptx_bits = ptx_i8_idesc(M, N, std::is_signed_v<A>, std::is_signed_v<B>, AM == cute::UMMA::Major::MN,
                                         BM == cute::UMMA::Major::MN, Sat == cute::UMMA::Saturate::True);
  ++g_checked;
  if (cute_bits != ptx_bits || (cute_bits & kFixedZero) != 0) {
    if (++g_failed <= 10)
      std::printf("MISMATCH M=%d N=%d a_s=%d b_s=%d a_mn=%d b_mn=%d sat=%d: CuTe %08x, PTX table %08x\n", M, N,
                  int(std::is_signed_v<A>), int(std::is_signed_v<B>), int(AM == cute::UMMA::Major::MN),
                  int(BM == cute::UMMA::Major::MN), int(Sat == cute::UMMA::Saturate::True), cute_bits, ptx_bits);
  }
}

template <int M, int N>
void check_shape()
{
  using cute::UMMA::Major;
  using cute::UMMA::Saturate;
  if constexpr (ptx_i8_shape_ok(1, M, N) || ptx_i8_shape_ok(2, M, N)) {
    check_one<int8_t, int8_t, M, N, Major::K, Major::K, Saturate::False>();
    check_one<int8_t, int8_t, M, N, Major::MN, Major::K, Saturate::False>();
    check_one<int8_t, int8_t, M, N, Major::K, Major::MN, Saturate::False>();
    check_one<int8_t, int8_t, M, N, Major::MN, Major::MN, Saturate::False>();
    check_one<uint8_t, int8_t, M, N, Major::K, Major::K, Saturate::False>();
    check_one<int8_t, uint8_t, M, N, Major::K, Major::K, Saturate::False>();
    check_one<uint8_t, uint8_t, M, N, Major::K, Major::K, Saturate::False>();
    check_one<int8_t, int8_t, M, N, Major::K, Major::K, Saturate::True>();
  }
}

template <int M, int... I>
void check_m(std::integer_sequence<int, I...>)
{
  (check_shape<M, 8 * (I + 1)>(), ...);
}

}  // namespace

int main()
{
  const auto ns = std::make_integer_sequence<int, 32>{};  // N = 8, 16, ..., 256
  check_m<64>(ns);
  check_m<128>(ns);
  check_m<256>(ns);
  // M = 64 and 128: 18 N values each (8, 16, 24, 32, then 48..256 by 16); M = 256: 8 N values; 8 variants each
  constexpr int kExpect = 8 * (18 + 18 + 8);
  if (g_checked != kExpect) {
    std::printf("FAIL: checked %d descriptors, expected %d\n", g_checked, kExpect);
    return 1;
  }
  std::printf("%s: %d .kind::i8 instruction descriptors, CuTe vs PTX Table 51, %d mismatches\n", g_failed ? "FAIL" : "PASS",
              g_checked, g_failed);
  return g_failed ? 1 : 0;
}
