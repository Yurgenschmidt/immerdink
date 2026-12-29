// The 32-bit index arithmetic of the k5fin kernels (contract.cu k5f_crt_n_body, k5f_crt_bfast_body) against k5_index32_ok
// (host/analysis.hpp): wherever the rule lets them run, the group and tile counts they compute in uint32 must be the exact ones.
// A count that wraps to 0 leaves C unwritten, and only calls near 2^32 show it, which no GPU test can hold. CPU only.
#include <cstdint>
#include <cstdio>

#include "analysis.hpp"

namespace {

using namespace imd::detail;

int failures = 0, checks = 0;

void check(bool ok, const char* what, int64_t b, int64_t m, int64_t n) {
  ++checks;
  if (ok) return;
  ++failures;
  std::fprintf(stderr, "FAIL %s: b %lld, m %lld, n %lld\n", what, static_cast<long long>(b), static_cast<long long>(m), static_cast<long long>(n));
}

// The kernels' counts, computed as they do, equal L.work. e: elements per thread (0: K5's choice).
bool counts_exact(const K5Launch& L, int64_t b, int64_t m, int64_t n) {
  const uint32_t nn = static_cast<uint32_t>(n), bb = static_cast<uint32_t>(b), m32 = static_cast<uint32_t>(m);
  if (L.variant == 3) {
    const uint32_t tl = 1u << L.lg_tl, lg_tj = 10u - static_cast<uint32_t>(L.lg_tl), tj = 1u << lg_tj;
    return int64_t{m32 * ((bb + tl - 1) >> L.lg_tl) * ((nn + tj - 1) >> lg_tj)} == L.work;
  }
  const uint32_t e = static_cast<uint32_t>(L.elems);
  return int64_t{bb * m32 * ((nn + e - 1) / e)} == L.work;
}

}  // namespace

int main() {
  const int64_t lim = int64_t{1} << 32;
  int64_t ran = 0;
  for (const bool batch_fast : {false, true})
    for (const int elems : {0, 1, 2, 4})
      for (const int64_t other : {int64_t{1}, int64_t{2}, int64_t{33}})
        for (int64_t d = -2050; d <= 2; ++d)
          for (const int where : {0, 1, 2}) {  // the extent near 2^32: b, m, n
            const int64_t b = where == 0 ? lim + d : other, m = where == 1 ? lim + d : 1, n = where == 2 ? lim + d : other;
            const K5Launch L = k5_launch(batch_fast, b, m, n, 132, kK5OneElemPerSm, elems);
            if (!k5_index32_ok(L, b, m, n)) continue;
            ++ran;
            check(counts_exact(L, b, m, n), "a count wraps", b, m, n);
          }
  check(ran > 0, "the rule refuses every extent near 2^32", 0, 0, 0);
  // Sizes in use stay with the 32-bit kernels, also a free group past 2^31.
  for (const int64_t n : {int64_t{1}, int64_t{4096}, int64_t{1} << 31, int64_t{4074049728}})
    check(k5_index32_ok(k5_launch(false, 1, 1, n, 132), 1, 1, n), "refused without need", 1, 1, n);
  check(!k5_index32_ok(k5_launch(false, 1, 1, lim, 132), 1, 1, lim), "n = 2^32 accepted", 1, 1, lim);
  std::printf("k5_index: %d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
