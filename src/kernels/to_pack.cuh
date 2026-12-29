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

// ---- K6S (DESIGN §6j "Small N"): X exactly in one double (N <= 6) -----------------------------------
// So R7's step mod 255 goes, and a row's exact sum has no error term. X from the stored bytes (§3.5; PROOFS R9, cert_to_pack_small):
//   N <= 4  z = sum_l w_l W_l mod 2^32 (one 32-bit multiply-add per plane), X0 = floor(z P / 2^32), and
//           X = X0 + SMod(W_0 - X0, 256), since |X - X0| <= 127 (99 at N = 4)
//   N 5, 6  z = 2^(F-1) + sum_l w_l W_l mod 2^F, F = 52 (N 5) or 64 (N 6); its top 52 bits are the
//           fraction of f in [1, 2), and RN(f P + 1.5 2^52 - 1.5 P) = 1.5 2^52 + X by one fma, since the
//           error of (f - 1.5) P is below 1/2 (0.033 at N 5, 0.057 at N 6)
constexpr int small_bits(int N) { return N <= 4 ? 32 : N == 5 ? 52 : 64; }
template <int N>
constexpr uint64_t small_w(int l) {  // round(2^F qs_l / p_l), qs_l of the stored byte (§3.5); no tie: p_l is odd, or 256
  const uint64_t p = c::kTables.moduli[l], q = c::kTables.qs[N][l];
  constexpr int F = small_bits(N);
  // q 2^F = p (h 2^32 + ..) by long division in two steps, then round half up
  const uint64_t a = q << (F - 32), h = a / p, r = ((a % p) << 33) / p;  // r = floor(2^33 (a mod p) / p)
  return (h << 32) + ((r + 1) >> 1);
}

// The residues' reduction at |a'| < 2^24 (N <= 6): q = RN(a' / p) = floor((a' m + 2^31) / 2^32) with
// m = round(2^32 / p), exact while |a'| |m p - 2^32| < 2^31 (p odd: a' / p is never a tie); u = a' - p q.
constexpr int32_t small_m(int l) {
  const uint32_t p = c::kTables.moduli[l];
  return static_cast<int32_t>(((uint64_t{1} << 33) / p + 1) >> 1);
}
constexpr bool small_bounds_ok() {
  for (int l = 1; l < 6; ++l) {
    const int64_t p = c::kTables.moduli[l], e = int64_t{small_m(l)} * p - (int64_t{1} << 32);
    if (static_cast<int64_t>(c::kTables.T[6][0]) * (e < 0 ? -e : e) >= (int64_t{1} << 31)) return false;
  }
  return true;
}
static_assert(small_bounds_ok(), "K6S emitter: |a'| |m p - 2^32| < 2^31 for |a'| <= T(6)");

// Byte e of w: one instruction for every e (a shift and a mask take two for the middle bytes).
__device__ __forceinline__ uint32_t byte_of(uint32_t w, int e) {
  return e == 0 ? w & 255u : e == 3 ? w >> 24 : __byte_perm(w, 0u, 0x4440u | static_cast<uint32_t>(e));
}

template <int N, int l = 0>
__device__ __forceinline__ void small_acc64(uint64_t& z, uint32_t& h, const uint32_t* w, int e) {
  constexpr uint64_t wl = small_w<N>(l);
  const uint32_t r = byte_of(w[l], e);
  z += uint64_t{r} * static_cast<uint32_t>(wl);
  h += r * static_cast<uint32_t>(wl >> 32);
  if constexpr (l + 1 < N) small_acc64<N, l + 1>(z, h, w, e);
}

// K6S's scale pass (PROOFS L8g): z32 = sum_l w32_l W_l mod 2^32, signed, = 2^32 X / P + e with |e| <= fixed32_bound(N).
constexpr uint32_t w32(int N, int l) {  // round(2^32 qs_l / p_l)
  const uint64_t p = c::kTables.moduli[l];
  return static_cast<uint32_t>(((uint64_t{c::kTables.qs[N][l]} << 33) / p + 1) >> 1);
}
constexpr int64_t fixed32_bound(int N) {  // max over the sign of sum_l |w32_l p_l - 2^32 qs_l| >= sum |e_l| (p_l - 1)
  int64_t up = 0, dn = 0;
  for (int l = 0; l < N; ++l) {
    const int64_t e = int64_t{w32(N, l)} * c::kTables.moduli[l] - (int64_t{c::kTables.qs[N][l]} << 32);
    (e > 0 ? up : dn) += e > 0 ? e : -e;
  }
  return up > dn ? up : dn;
}
template <int N, int l = 0>
__device__ __forceinline__ void fixed32_acc(uint32_t& z, const uint32_t* w, int e) {
  constexpr uint32_t wl = w32(N, l);
  z += byte_of(w[l], e) * wl;
  if constexpr (l + 1 < N) fixed32_acc<N, l + 1>(z, w, e);
}
template <int N>
__device__ __forceinline__ int32_t fixed32(const uint32_t* w, int e) {
  uint32_t z = 0;
  fixed32_acc<N>(z, w, e);
  return static_cast<int32_t>(z);
}
__device__ __forceinline__ float pow2f(int e) { return __int_as_float((127 + e) << 23); }  // 2^e, -126 <= e <= 127

// X of element e as a double, exact (N <= 6, R9).
template <int N>
__device__ __forceinline__ double small_x(const uint32_t* w, int e) {
  constexpr double kMagic = 6755399441055744.0;  // 1.5 2^52
  if constexpr (N <= 4) {
    constexpr uint32_t P = static_cast<uint32_t>(Const<N>::kP);
    const int32_t zs = fixed32<N>(w, e);
    const uint32_t z = static_cast<uint32_t>(zs);
    // floor(z P / 2^32) with z signed and P < 2^32: the unsigned high word, minus P for z < 0
    const int32_t x0 = static_cast<int32_t>(__umulhi(z, P) - (static_cast<uint32_t>(zs >> 31) & P));
    const int32_t d = static_cast<int8_t>((w[0] >> (8 * e)) - static_cast<uint32_t>(x0));
    return static_cast<double>(x0 + d);
  } else if constexpr (N <= 6) {
    constexpr int F = small_bits(N);
    constexpr double P = static_cast<double>(Const<N>::kP);
    uint64_t z = 0;
    uint32_t h = 1u << (F - 33);  // z starts at 2^(F-1)
    small_acc64<N>(z, h, w, e);
    uint32_t hi = static_cast<uint32_t>(z >> 32) + h, lo = static_cast<uint32_t>(z);
    if constexpr (F == 64) lo = __funnelshift_r(lo, hi, 12), hi >>= 12;
    else hi &= 0xFFFFFu;
    const double f = __hiloint2double(static_cast<int>(hi | 0x3FF00000u), static_cast<int>(lo));
    return __dsub_rn(__fma_rn(f, P, kMagic - 1.5 * P), kMagic);
  }
}

// emit for |a'| < 2^24 (N <= 6): two multiply-adds per residue; a[e] = a' as an int32.
template <int N, int l = 0>
__device__ __forceinline__ void small_emit(const int32_t* a, int8_t* dst, int64_t plane) {
  constexpr int32_t m = small_m(l);
  constexpr uint32_t p = c::kTables.moduli[l];
  uint32_t r[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    if constexpr (l == 0) {
      r[e] = static_cast<uint32_t>(a[e]);  // p = 256: the low byte of a'
    } else {
      const int32_t q = static_cast<int32_t>((int64_t{a[e]} * m + (int64_t{1} << 31)) >> 32);
      r[e] = static_cast<uint32_t>(a[e]) - static_cast<uint32_t>(q) * p;
    }
  }
  *reinterpret_cast<uint32_t*>(dst) =
      __byte_perm(__byte_perm(r[0], r[1], 0x0040u), __byte_perm(r[2], r[3], 0x0040u), 0x5410u);
  if constexpr (l + 1 < N) small_emit<N, l + 1>(a, dst + plane, plane);
}

}  // namespace imd::kernels::to_pack
