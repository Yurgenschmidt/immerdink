// The K4 epilogues of the wgmma kernel (HopperEpilogue) and of the tcgen05 kernel (Tc05RowEpilogue) on the CPU, without CUDA:
// tests/cuda_quad_shim.hpp runs the four lanes of a quad. Accumulators at random and at the ends of their range, all 20 moduli, store
// and add mode, whole and partial tiles, against the definition of a stored byte (DESIGN 3.5): W = v 2^-32 mod p for odd p, v mod 256
// for p = 256. The arithmetic alone is checked over every reachable sum by tests/test_mod_exhaustive.cpp.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include "cuda_quad_shim.hpp"

#include "immerdink/detail/constants.hpp"
#include "k4/hopper/epilogue_wg.cuh"
#include "k4/sm100/epilogue_row.cuh"

namespace {

namespace c = imd::constants;
constexpr int kM = 128, kN = 256;

int64_t mod(int64_t v, int64_t p) { return ((v % p) + p) % p; }
int64_t two32(int64_t p) { return p == 256 ? 1 : (int64_t{1} << 32) % p; }
int64_t inverse(int64_t a, int64_t p) {  // by search: independent of the constants under test
  int64_t x = 1;
  while (a * x % p != 1) ++x;
  return x;
}

// One tile: fill, run(acc, plane, mode), compare. Returns the number of wrong bytes; bytes outside m x n must not change.
template <bool kAdd, class Run>
uint64_t tile(int l, int m, int n, std::mt19937_64& rng, Run&& run) {
  const int64_t p = c::kTables.moduli[l], J = two32(p), inv = inverse(J, p);
  const int64_t lo = c::kTables.epi_vmin[l], hi = c::kTables.epi_vmax[l] - (kAdd ? (p - 1) * J : 0);  // room for the old byte
  std::vector<int32_t> acc(size_t{kM} * kN);
  std::vector<uint4> store(size_t{kM} * kN / 16);  // aligned for the 16-byte stores
  auto* plane = reinterpret_cast<uint8_t*>(store.data());
  std::uniform_int_distribution<int64_t> any(lo, hi);
  for (auto& x : acc) x = static_cast<int32_t>(rng() % 7 == 0 ? (rng() % 2 ? lo : hi) : any(rng));
  std::vector<uint8_t> init(acc.size());
  for (auto& x : init) x = kAdd ? static_cast<uint8_t>(rng() % 5 == 0 ? p - 1 : int64_t(rng() % uint64_t(p))) : uint8_t{0xEE};
  std::memcpy(plane, init.data(), init.size());
  run(acc, plane, std::integral_constant<bool, kAdd>{});
  uint64_t bad = 0;
  for (int i = 0; i < kM; ++i)
    for (int j = 0; j < kN; ++j) {
      const size_t k = size_t(i) * kN + size_t(j);
      const int64_t want = i < m && j < n ? (mod(acc[k], p) * inv + (kAdd ? init[k] : 0)) % p : init[k];
      bad += plane[k] != want;
    }
  return bad;
}

uint64_t wgmma_case(int l, int m, int n, std::mt19937_64& rng, const c::EpiConst& ec) {
  const auto run = [&](const std::vector<int32_t>& acc, uint8_t* plane, auto add) {
    for (int quad = 0; quad < 64; ++quad)  // two warpgroups of 4 warps of 8 quads, registers in wgmma order
      quad_shim::run([&](int q) {
        const int wg = quad / 32, warp = quad % 32 / 8, g = quad % 8, lane = 4 * g + q;
        int32_t r[kN / 2];
        for (int v = 0; v < kN / 2; ++v)
          r[v] = acc[size_t(64 * wg + 16 * warp + g + 8 * ((v / 2) % 2)) * kN + size_t(8 * (v / 4) + 2 * q + v % 2)];
        imd::kernels::HopperEpilogue::run<kN, decltype(add)::value>(r, warp, lane, 64 * wg, 0, plane, kN, m, n, c::kTables.moduli[l], ec);
      });
  };
  return tile<false>(l, m, n, rng, run) + tile<true>(l, m, n, rng, run);
}

uint64_t tcgen05_case(int l, int m, int n, std::mt19937_64& rng, const c::EpiConst& ec) {
  const auto run = [&](const std::vector<int32_t>& acc, uint8_t* plane, auto add) {
    for (int row = 0; row < kM; ++row)
      for (int col = 0; col < kN; col += 32) {
        int32_t r[32];
        std::copy_n(&acc[size_t(row) * kN + size_t(col)], 32, r);
        imd::kernels::Tc05RowEpilogue::store32<decltype(add)::value>(r, plane + row * kN + col, row < m && col < n, row < m && col + 16 < n,
                                                                    c::kTables.moduli[l], ec);
      }
  };
  return tile<false>(l, m, n, rng, run) + tile<true>(l, m, n, rng, run);
}

}  // namespace

int main() {
  std::mt19937_64 rng(20261225);
  uint64_t wg = 0, tc = 0, missed = 0;
  for (int l = 0; l < c::kNMax; ++l) {
    const c::EpiConst& ec = c::kTables.epi[l];
    for (const auto& mn : {std::pair<int, int>{kM, kN}, {100, 240}, {61, 16}}) {
      wg += wgmma_case(l, mn.first, mn.second, rng, ec);
      tc += tcgen05_case(l, mn.first, mn.second, rng, ec);
    }
    if (c::kTables.moduli[l] == 256u) continue;
    c::EpiConst wrong[3] = {ec, ec, ec};  // each must be noticed in both epilogues
    wrong[0].g += 1, wrong[1].negc += 1, wrong[2].j += 1;
    for (const c::EpiConst& w : wrong) missed += (wgmma_case(l, kM, kN, rng, w) == 0) + (tcgen05_case(l, kM, kN, rng, w) == 0);
  }
  std::printf("wrong bytes: wgmma order %llu, tcgen05 order %llu; wrong constants not noticed: %llu of 114\n",
              static_cast<unsigned long long>(wg), static_cast<unsigned long long>(tc), static_cast<unsigned long long>(missed));
  const bool ok = wg == 0 && tc == 0 && missed == 0;
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
