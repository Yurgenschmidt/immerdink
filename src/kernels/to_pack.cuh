// DESIGN §6j (v1.26): the element arithmetic of K6, imd_contract_to_pack's fast row kernel, at
// compile-time N (2..8). spec/to_pack.py is the bit-exact model: fixed, exact_x, pow2, elem and the
// residues of _emit. Ported from the design study's measured prototype (N = 8 only).
//   z   = sum_l w_l W_l mod 2^64 (PROOFS L8a), as w_l = hi 2^32 + lo: z = sum r lo + (sum r hi mod 2^32) 2^32
//   X   = h + u + 256 (j' - 2) from h = floor(z P / 2^64), u = (W_0 - h) mod 256, j' by mod 255 (R7)
//   a'  = low 32 bits of y = fma(binary64(X), 2^t, 1.5 2^52), negative iff bit 51 of y is 0 (L8d)
//   r_l = SMod(a', p_l): s = dp4a(lo32(a'), the byte weights 2^(8i) mod p_l, a' < 0 ? (-2^32 mod p_l) : 0),
//         q = hi32(s m32 + h m32), u = s - p_l q (the E1 reduction of device/residue.hpp, s + h < 2^24)
#pragma once

#include <cstdint>

#include "device/residue.hpp"
#include "immerdink/detail/constants.hpp"

namespace imd::kernels::to_pack {

namespace c = imd::constants;

// Per N, the constants K6 needs as compile-time values (immediates in the code).
template <int N>
struct Const {
  static_assert(N >= c::kNMin && N <= c::kToPackNMax, "K6: N = 2..8 (P < 2^64)");
  static constexpr uint64_t kP = uint64_t{c::kTables.P[N][0]} | (uint64_t{c::kTables.P[N][1]} << 32);
  static constexpr uint32_t w_lo(int l) { return static_cast<uint32_t>(c::kToPack.w[N][l]); }
  static constexpr uint32_t w_hi(int l) { return static_cast<uint32_t>(c::kToPack.w[N][l] >> 32); }
};

// The residue reduction of modulus l for a' = lo32 - neg 2^32 (|a'| <= T < 2^32 at N <= 8).
struct Emit {
  uint32_t p, w, cneg, m32;
  uint64_t hm;
};
constexpr Emit emit_const(int l) {
  const uint32_t p = c::kTables.moduli[l];
  return {p, imd::device::kPackWeights.w[0][l], static_cast<uint32_t>((p - (uint64_t{1} << 32) % p) % p),
          imd::device::kMagic32.m[l], uint64_t{p / 2} * imd::device::kMagic32.m[l]};
}
// s = dp4a <= 4 255 255 plus cneg < p: s + floor(p / 2) < 2^24, the range where q is exact (A5).
constexpr bool emit_bounds_ok() {
  for (int l = 0; l < c::kToPackNMax; ++l) {
    const Emit e = emit_const(l);
    uint32_t dmax = 0;
    for (int i = 0; i < 4; ++i) dmax += 255u * ((e.w >> (8 * i)) & 255u);
    if (e.cneg >= e.p || dmax + e.cneg + e.p / 2 >= (1u << 24)) return false;
  }
  return c::kTables.moduli[0] == 256u;  // l = 0: the residue is the low byte of a'
}
static_assert(emit_bounds_ok(), "K6 emitter: cneg < p, s + h < 2^24, p_0 = 256");

__device__ __forceinline__ uint32_t dp4a_u(uint32_t a, uint32_t b, uint32_t c0) {
  uint32_t r;
  asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c0));
  return r;
}

// 2^e from its exponent field: exact for -1022 <= e <= 1023 (the callers keep e there).
__device__ __forceinline__ double pow2(int e) { return __hiloint2double((1023 + e) << 20, 0); }

// z of element e (0..3) of four packed in the words w[l] (byte e of plane l).
template <int N, int l = 0>
__device__ __forceinline__ void fixed_acc(uint64_t& z, uint32_t& h, const uint32_t* w, int e) {
  const uint32_t r = (w[l] >> (8 * e)) & 255u;
  z += uint64_t{r} * Const<N>::w_lo(l);
  h += r * Const<N>::w_hi(l);
  if constexpr (l + 1 < N) fixed_acc<N, l + 1>(z, h, w, e);
}
template <int N>
__device__ __forceinline__ int64_t fixed(const uint32_t* w, int e) {
  uint64_t z = 0;
  uint32_t h = 0;
  fixed_acc<N>(z, h, w, e);
  return static_cast<int64_t>(z + (uint64_t{h} << 32));
}

// R7: the exact X from z and the residues mod 256 (r0) and mod 255 (r1).
template <int N>
__device__ __forceinline__ int64_t exact_x(int64_t z, uint32_t r0, uint32_t r1) {
  constexpr uint64_t P = Const<N>::kP;
  uint64_t h = __umul64hi(static_cast<uint64_t>(z), P);
  if (z < 0) h -= P;  // floor(z P / 2^64), signed
  const uint32_t u = (r0 - static_cast<uint32_t>(h)) & 255u;
  const uint32_t s = dp4a_u(static_cast<uint32_t>(h), 0x01010101u, 0) +
                     dp4a_u(static_cast<uint32_t>(h >> 32), 0x01010101u, 0) - static_cast<uint32_t>(h >> 63);
  const uint32_t v = r1 + 255u * 10u + 2u - s - u;  // in [257, 2806]
  const uint32_t j = v - 255u * ((v * 257u + 257u) >> 16);
  return static_cast<int64_t>(h + u + 256 * (static_cast<int64_t>(j) - 2));
}

// L8d: a' = RN(RN53(X 2^-E) 2^sigma') of one element as (low 32 bits, all-ones if a' < 0).
__device__ __forceinline__ void quantize(int64_t X, int t, uint32_t* lo, uint32_t* neg) {
  const double y = __fma_rn(__ll2double_rn(X), pow2(t), 6755399441055744.0);  // 1.5 2^52
  *lo = static_cast<uint32_t>(__double2loint(y));
  *neg = ((static_cast<uint32_t>(__double2hiint(y)) >> 19) & 1u) ^ 1u ? 0xFFFFFFFFu : 0u;
}

// The int8 residues SMod(a'_e, p_l) of four elements as one little-endian word, for l = 0 .. N - 1.
template <int N, int l = 0>
__device__ __forceinline__ void emit(const uint32_t* lo, const uint32_t* neg, int8_t* dst, int64_t plane) {
  constexpr Emit k = emit_const(l);
  uint32_t r[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    if constexpr (l == 0) {
      r[e] = lo[e];  // p = 256: the low byte of a'
    } else {
      const uint32_t s = dp4a_u(lo[e], k.w, neg[e] & k.cneg);
      const uint32_t q = static_cast<uint32_t>((uint64_t{s} * k.m32 + k.hm) >> 32);
      r[e] = s - q * k.p;
    }
  }
  *reinterpret_cast<uint32_t*>(dst) =
      __byte_perm(__byte_perm(r[0], r[1], 0x0040u), __byte_perm(r[2], r[3], 0x0040u), 0x5410u);
  if constexpr (l + 1 < N) emit<N, l + 1>(lo, neg, dst + plane, plane);
}

}  // namespace imd::kernels::to_pack
