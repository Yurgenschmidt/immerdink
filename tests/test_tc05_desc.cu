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
//
// Second check: the 64-bit shared-memory matrix descriptor (PTX 9.5 section 9.7.18.4.1, Table 49):
//   bits 0-14  encode(start address)      bit 15 reserved     bits 16-30  encode(leading-dimension byte offset)   bit 31 reserved
//   bits 32-45 encode(stride-dimension byte offset)   bits 46-48  fixed 0b001   bits 49-51  base offset
//   bit 52     leading-dimension mode (0: relative offset)       bit 53  lut::b K segment (not used)    bits 54-60  0
//   bits 61-63 swizzle: 0 none, 1 128-byte with 32-byte atoms, 2 128-byte, 4 64-byte, 6 32-byte (3, 5, 7 invalid)
//   with encode(x) = (x & 0x3FFFF) >> 4. CuTe's UMMA::SmemDescriptor fields are set directly and the word compared
//   (make_umma_desc itself needs a shared-memory pointer, so it runs only on the device). CuTe declares 14-bit start and
//   leading fields for sm_100 (15 for sm_107); PTX's encode() never sets bit 14 or 30, so the two agree.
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

constexpr uint64_t ptx_smem_desc(uint32_t start, uint32_t lbo, uint32_t sbo, uint32_t base_offset, uint32_t swizzle)
{
  const auto enc = [](uint32_t x) { return uint64_t((x & 0x3FFFFu) >> 4); };
  return enc(start) | (enc(lbo) << 16) | (enc(sbo) << 32) | (uint64_t(1) << 46) | (uint64_t(base_offset & 7) << 49) |
         (uint64_t(swizzle & 7) << 61);
}

// CuTe's swizzle codes must be PTX's
static_assert(uint8_t(cute::UMMA::LayoutType::SWIZZLE_NONE) == 0 && uint8_t(cute::UMMA::LayoutType::SWIZZLE_128B_BASE32B) == 1 &&
                  uint8_t(cute::UMMA::LayoutType::SWIZZLE_128B) == 2 && uint8_t(cute::UMMA::LayoutType::SWIZZLE_64B) == 4 &&
                  uint8_t(cute::UMMA::LayoutType::SWIZZLE_32B) == 6,
              "CuTe's UMMA::LayoutType values differ from PTX Table 49's swizzle codes");

int check_smem_desc()
{
  using cute::UMMA::LayoutType;
  const LayoutType kinds[] = {LayoutType::SWIZZLE_NONE, LayoutType::SWIZZLE_128B_BASE32B, LayoutType::SWIZZLE_128B,
                              LayoutType::SWIZZLE_64B, LayoutType::SWIZZLE_32B};
  // addresses: every 16-byte-aligned value of each field's range at a stride, plus the extremes of 228 KB of shared memory
  const uint32_t addrs[] = {0, 16, 1024, 4096, 32768, 65536 + 48, 131072 + 1024, 227 * 1024, 228 * 1024 - 16};
  int checked = 0, failed = 0;
  for (LayoutType lt : kinds)
    for (uint32_t start : addrs)
      for (uint32_t lbo : {0u, 16u, 128u, 1024u, 8192u})
        for (uint32_t sbo : {0u, 16u, 1024u, 4096u, 65536u - 16u})
          for (uint32_t base : {0u, 1u, 7u}) {
            cute::UMMA::SmemDescriptor d;
            d.start_address_ = uint16_t(start >> 4);
            d.leading_byte_offset_ = uint16_t(lbo >> 4);
            d.stride_byte_offset_ = uint16_t(sbo >> 4);
            d.version_ = 1;
            d.base_offset_ = uint8_t(base);
            d.lbo_mode_ = 0;
            d.layout_type_ = uint8_t(lt);
            const uint64_t want = ptx_smem_desc(start, lbo, sbo, base, uint32_t(lt));
            ++checked;
            if (uint64_t(d) != want && ++failed <= 10)
              std::printf("MISMATCH smem desc start %u lbo %u sbo %u base %u swizzle %u: CuTe %016llx, PTX table %016llx\n", start, lbo,
                          sbo, base, unsigned(lt), (unsigned long long)uint64_t(d), (unsigned long long)want);
          }
  std::printf("%s: %d shared-memory descriptors, CuTe fields vs PTX Table 49, %d mismatches\n", failed ? "FAIL" : "PASS", checked,
              failed);
  return failed ? 1 : 0;
}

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
  return (g_failed ? 1 : 0) | check_smem_desc();
}
