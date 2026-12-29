// PLAN M1: the modular reductions, verified EXHAUSTIVELY on the CPU against the oracle's
// definition (spec/oracle.py: the non-negative residue, Python's `%`), running the very
// code the kernels run (src/device/modp.hpp is host/device):
//   §3.5 epilogue  epi_word, the byte K4 stores (v 2^-32 mod p; v mod 256), for EVERY reachable int32
//                  value v in [epi_vmin, epi_vmax] of every modulus (6.4e10 values), and epi_byte;
//                  add-mod (epi_add_old) with every old byte in every lane; wrong constants are noticed;
//   §3.6 CRT step  mod_p_small(n, p) for every n in [0, 2^16) and every modulus.
// The reference is incremental (the byte of v + 1 is that of v plus 2^-32 mod p), so no division is
// involved. Work is split over all hardware threads.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

#include "device/modp.hpp"
#include "device/residue.hpp"
#include "immerdink/detail/constants.hpp"

namespace {

namespace c = imd::constants;
using imd::device::mod_p_small;

std::atomic<uint64_t> g_bad{0}, g_done{0};

// 2^-32 mod p by search (1 for p = 256): the factor a stored byte of W carries (DESIGN 3.5), without the constants under test.
uint32_t inv_two32(uint32_t p) {
  if (p == 256u) return 1;
  for (uint32_t x = 1; x < p; ++x)
    if ((uint64_t{1} << 32) % p * x % p == 1) return x;
  return 0;
}

// v in [lo, hi] for modulus l, four consecutive values per word; returns the number of wrong bytes.
template <bool k256>
uint64_t check_words(int l, int64_t lo, int64_t hi, const c::EpiConst& k) {
  const uint32_t p = c::kTables.moduli[l], inv = inv_two32(p);
  const int64_t r = lo % static_cast<int64_t>(p);
  uint32_t ref = static_cast<uint32_t>(r < 0 ? r + p : r) * inv % p;
  uint64_t bad = 0;
  for (int64_t v = lo; v <= hi; v += 4) {
    int32_t x[4];
    uint32_t want = 0;
    for (int e = 0; e < 4; ++e) {
      const int64_t y = v + e <= hi ? v + e : hi;  // the last word repeats hi
      x[e] = static_cast<int32_t>(y);
      want |= ref << (8 * e);
      if (y < hi && (ref += inv) >= p) ref -= p;
    }
    const uint32_t diff = imd::device::epi_word<k256>(x, k) ^ want;
    if (diff != 0)
      for (int e = 0; e < 4; ++e) bad += ((diff >> (8 * e)) & 255u) != 0;
  }
  return bad;
}
uint64_t check_range(int l, int64_t lo, int64_t hi, const c::EpiConst& k) {
  return c::kTables.moduli[l] == 256u ? check_words<true>(l, lo, hi, k) : check_words<false>(l, lo, hi, k);
}

// epi_byte against epi_word, unrelated lanes, and add-mod with every old byte in every lane at the ends of the accumulator's range.
uint64_t check_lanes(int l, const c::EpiConst& k) {
  const auto p = static_cast<int64_t>(c::kTables.moduli[l]), inv = static_cast<int64_t>(inv_two32(c::kTables.moduli[l]));
  const int64_t lo = c::kTables.epi_vmin[l], hi = c::kTables.epi_vmax[l];
  const int64_t acc_hi = hi - (p - 1) * (p == 256 ? 1 : (int64_t{1} << 32) % p);
  const auto stored = [&](int64_t v) { return static_cast<uint32_t>(((v % p) + p) % p * inv % p); };
  const auto word = [&](const int32_t(&x)[4]) { return p == 256 ? imd::device::epi_word<true>(x, k) : imd::device::epi_word<false>(x, k); };
  uint64_t bad = 0, y = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(l);
  const auto next = [&] { return y ^= y << 13, y ^= y >> 7, y ^= y << 17; };
  for (int t = 0; t < 200000; ++t) {
    int32_t x[4];
    for (auto& e : x) {
      const uint64_t r = next();
      e = static_cast<int32_t>(r % 8 == 0 ? ((r >> 8) % 2 ? lo : hi) : lo + static_cast<int64_t>((r >> 8) % static_cast<uint64_t>(hi - lo + 1)));
    }
    const uint32_t got = word(x);
    for (int e = 0; e < 4; ++e)
      bad += ((got >> (8 * e)) & 255u) != stored(x[e]) || imd::device::epi_byte(x[e], c::kTables.moduli[l], k) != stored(x[e]);
  }
  for (int64_t o = 0; o < p; ++o)
    for (int64_t a : {lo, lo + 1, int64_t{-1}, int64_t{0}, int64_t{1}, acc_hi - 1, acc_hi}) {
      const auto b0 = static_cast<uint32_t>(o), b1 = static_cast<uint32_t>(p - 1 - o), old = b0 | b1 << 8 | b0 << 16 | b1 << 24;
      int32_t x[4];
      for (int e = 0; e < 4; ++e) x[e] = imd::device::epi_add_old(static_cast<int32_t>(a), old, e, k.j);
      const uint32_t got = word(x);
      for (int e = 0; e < 4; ++e) bad += ((got >> (8 * e)) & 255u) != (stored(a) + (e % 2 ? b1 : b0)) % static_cast<uint32_t>(p);
    }
  return bad;
}

}  // namespace

int main() {
  // §3.6: n = qs_l W_l < 2^16 (exhaustive, every modulus).
  uint64_t small_bad = 0;
  for (int l = 0; l < c::kNMax; ++l) {
    const uint32_t p = c::kTables.moduli[l];
    for (uint32_t n = 0; n < (1u << 16); ++n)
      small_bad += mod_p_small(n, p, c::kTables.magic64[l]) != n % p;
  }
  for (int l = 0; l < c::kNMax; ++l) {  // the 32-bit-magic variant used by K5 (M4)
    const uint32_t p = c::kTables.moduli[l];
    for (uint32_t n = 0; n < (1u << 16); ++n)
      small_bad += imd::device::mod_p_small32(n, p, imd::device::kMagic32.m[l]) != n % p;
  }
  std::printf("CRT step (q W) mod p: 2 x 20 x 65536 values, %llu mismatches\n",
              static_cast<unsigned long long>(small_bad));

  // §3.5: lanes, add-mod, and constants off by one (g, negc, j; beta by 2^24, which leaves its window)
  uint64_t lanes_bad = 0, missed = 0;
  for (int l = 0; l < c::kNMax; ++l) {
    const c::EpiConst& k = c::kTables.epi[l];
    lanes_bad += check_lanes(l, k);
    c::EpiConst m[4] = {k, k, k, k};
    m[0].g += 1, m[1].negc += 1, m[2].j += 1, m[3].beta += 1u << 24;
    for (int i = 0; i < 4; ++i)
      if (c::kTables.moduli[l] != 256u || i == 2) missed += check_lanes(l, m[i]) == 0;
  }
  std::printf("epilogue lanes and add-mod: %llu wrong bytes; wrong constants not noticed: %llu of 77\n",
              static_cast<unsigned long long>(lanes_bad), static_cast<unsigned long long>(missed));

  // §3.5: every reachable accumulator of every modulus, split into work items.
  struct Item {
    int l;
    int64_t lo, hi;
  };
  std::vector<Item> items;
  constexpr int64_t kSlice = int64_t{1} << 26;
  uint64_t total = 0;
  for (int l = 0; l < c::kNMax; ++l) {
    const int64_t lo = c::kTables.epi_vmin[l], hi = c::kTables.epi_vmax[l];
    total += static_cast<uint64_t>(hi - lo + 1);
    for (int64_t a = lo; a <= hi; a += kSlice) items.push_back({l, a, std::min(hi, a + kSlice - 1)});
  }
  std::atomic<size_t> next{0};
  const unsigned nthreads = std::max(1u, std::thread::hardware_concurrency());
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < nthreads; ++t)
    pool.emplace_back([&] {
      for (size_t i; (i = next.fetch_add(1)) < items.size();) {
        g_bad += check_range(items[i].l, items[i].lo, items[i].hi, c::kTables.epi[items[i].l]);
        g_done += static_cast<uint64_t>(items[i].hi - items[i].lo + 1);
      }
    });
  for (auto& th : pool) th.join();
  std::printf("epilogue stored bytes: %llu reachable values of 20 moduli (%u threads), %llu mismatches\n",
              static_cast<unsigned long long>(g_done.load()), nthreads,
              static_cast<unsigned long long>(g_bad.load()));
  // §3.4 pack residue by byte weights (mod_p_bytes, M4): (1) every byte weight equals
  // 2^(8i) mod p (computed here by repeated doubling); (2) the reduction of the weighted
  // byte sum, exhaustively over its whole range [0, 7 * 255^2]; (3) end to end against
  // mu % p on edge values and 2^20 pseudo-random mu < 2^54 per modulus; (v1.14 §3.4.1) the
  // pack weights and mod_p_words32 on X < 2^78 (cert_pack_words).
  uint64_t bytes_bad = 0;
  {
    const imd::device::ByteWeights& bw = imd::device::kByteWeights;
    for (int l = 0; l < c::kNMax; ++l) {
      const uint32_t p = c::kTables.moduli[l];
      const uint64_t magic = c::kTables.magic64[l];
      uint32_t pw = 1 % p;
      for (int i = 0; i < 8; ++i) {
        const uint32_t w = i < 4 ? (bw.lo[l] >> (8 * i)) & 255u
                                 : (i < 7 ? (bw.hi[l] >> (8 * (i - 4))) & 255u : 0u);
        bytes_bad += i < 7 ? w != pw : w != 0;
        for (int d = 0; d < 8; ++d) pw = (2 * pw) % p;
      }
      if (p != 256u)
        for (uint32_t s = 0; s <= 7u * 255u * 255u; ++s)
          bytes_bad += s - p * static_cast<uint32_t>(imd::device::umulhi64(magic, s)) != s % p;
      // A5: the 32-bit magic of mod_p_bytes32, every p (2^24 for 256); v1.14 §3.4.1: over
      // [0, 12 * 255^2], the range of mod_p_words32's sum (W <= 3 dp4a).
      const uint32_t m32 = imd::device::kMagic32.m[l];
      for (uint32_t s = 0; s <= 12u * 255u * 255u; ++s)
        bytes_bad += s - p * static_cast<uint32_t>((uint64_t{s} * m32) >> 32) != s % p;
      // v1.14: the pack weights, bytes 0..11 (2^(8i) mod p for i < kPackWeightBytes, else 0).
      {
        uint32_t pw8 = 1 % p;
        for (int i = 0; i < 12; ++i) {
          const uint32_t w = (imd::device::kPackWeights.w[i / 4][l] >> (8 * (i % 4))) & 255u;
          bytes_bad += i < c::kPackWeightBytes ? w != pw8 : w != 0;
          for (int d = 0; d < 8; ++d) pw8 = (2 * pw8) % p;
        }
      }
      // v1.14: mod_p_words32<2> on X < 2^kPackXBits2 and <3> on X < 2^kPackXBits3 against
      // X mod p (u128), edge values and 2^20 pseudo-random X of every bit length.
      {
        __extension__ typedef unsigned __int128 u128;
        const uint32_t(&pwt)[3][c::kNMax] = imd::device::kPackWeights.w;
        const uint32_t w2[2] = {pwt[0][l], pwt[1][l]}, w3[3] = {pwt[0][l], pwt[1][l], pwt[2][l]};
        uint64_t y = 0xD1B54A32D192ED03ull ^ static_cast<uint64_t>(l);
        const u128 one = 1;
        const u128 edges[] = {0, 1, 255, 256, (one << 32) - 1, one << 32, (one << 53) - 1,
                              one << 53, (one << 53) + 1, (one << 63) - 1, one << 63, one << 64,
                              (one << 64) + 1, (one << 77), (one << 78) - 1};
        for (int t = 0; t < (1 << 20) + 15; ++t) {
          u128 X;
          if (t < 15) {
            X = edges[t];
          } else {
            y ^= y << 13, y ^= y >> 7, y ^= y << 17;
            const uint64_t z = y * 0x9E3779B97F4A7C15ull;
            X = ((static_cast<u128>(z) << 64) | y) >> (128 - 1 - (y % c::kPackXBits3));  // < 2^78
          }
          const uint32_t x3[3] = {static_cast<uint32_t>(X), static_cast<uint32_t>(X >> 32),
                                  static_cast<uint32_t>(X >> 64)};
          bytes_bad += imd::device::mod_p_words32<3>(x3, w3, p, m32) != static_cast<uint32_t>(X % p);
          if (X >> c::kPackXBits2 == 0) {
            const uint32_t x2[2] = {x3[0], x3[1]};
            bytes_bad += imd::device::mod_p_words32<2>(x2, w2, p, m32) != static_cast<uint32_t>(X % p);
          }
        }
      }
      uint64_t x = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(l);
      const uint64_t edges[] = {0, 1, 255, 256, 0xFFFFFFFFull, 1ull << 32, (1ull << 53) - 1,
                                1ull << 53, (1ull << 54) - 1};
      for (int t = 0; t < (1 << 20) + 9; ++t) {
        uint64_t mu;
        if (t < 9) {
          mu = edges[t];
        } else {
          x ^= x << 13, x ^= x >> 7, x ^= x << 17;
          mu = x >> (10 + (x & 31));  // < 2^54, spread over bit lengths
        }
        const uint32_t r = imd::device::mod_p_bytes(static_cast<uint32_t>(mu),
                                                    static_cast<uint32_t>(mu >> 32), bw.lo[l],
                                                    bw.hi[l], p, magic);
        bytes_bad += r != mu % p;
        bytes_bad += imd::device::mod_p_bytes32(static_cast<uint32_t>(mu),
                                                static_cast<uint32_t>(mu >> 32), bw.lo[l],
                                                bw.hi[l], p, m32) != mu % p;
      }
    }
  }
  std::printf("pack residue by byte weights: weights (A5 and v1.14), reduction over [0, 12*255^2], "
              "2^20 mu and 2^20 X (mod_p_words32<2>, <3>) per modulus: %llu mismatches\n",
              static_cast<unsigned long long>(bytes_bad));
  const bool ok = small_bad == 0 && g_bad == 0 && g_done == total && bytes_bad == 0;
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
