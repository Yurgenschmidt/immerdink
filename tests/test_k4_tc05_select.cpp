// The B200 tcgen05 K4 backend's host rules (issue 109, Step 5; src/host/k4_tc05.hpp): device gate, backend resolution with
// all requests, legality, the forced-only pick. CPU only.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <array>
#include <random>

#include "host/k4_tc05.hpp"
#include "immerdink/immerdink_host.h"

using namespace imd::detail;

static int g_fail = 0, g_checks = 0;
#define CHECK(c)                                                        \
  do {                                                                  \
    ++g_checks;                                                         \
    if (!(c)) {                                                         \
      ++g_fail;                                                         \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);          \
    }                                                                   \
  } while (0)

// A launch as gemm_k4.cu forms it for an unpacked call: A[z][m][k_hat], B[z][n_hat][k_hat], W[z][m][n_hat], 256-byte bases.
static K4WgmmaLaunch lib_launch(int64_t m, int64_t n_hat, int64_t kc, int64_t zc, int64_t k_hat = 0) {
  K4WgmmaLaunch L{};
  L.m = m, L.nc = n_hat, L.kc = kc, L.zc = zc;
  L.k_hat = k_hat ? k_hat : kc;
  L.n_hat = n_hat;
  L.batch_a = m * L.k_hat, L.batch_b = n_hat * L.k_hat, L.plane_w = m * n_hat;
  L.a = 0x7f0000000000ull, L.b = 0x7f0100000000ull, L.w = 0x7f0200000000ull;
  L.sms = 148;
  return L;
}

int main() {
  // ---- device gate: compute capability 10.0 only
  CHECK(k4_tc05_device_ok(10, 0));
  for (const auto& cc : {std::pair<int, int>{10, 3}, {10, 1}, {11, 0}, {12, 0}, {12, 1}, {9, 0}, {8, 9}, {8, 0}, {10, -1}})
    CHECK(!k4_tc05_device_ok(cc.first, cc.second));
  CHECK(kK4Tc05Binary == 100);

  // ---- resolution: every request x availability. The tcgen05 request gives the forced tcgen05 plan exactly where it is
  // available; it never gives wgmma; auto never gives tcgen05 (forced-only); the wgmma rule is unchanged otherwise.
  CHECK(kK4BackendTc05Forced == 3 && kK4BackendTc05 == 3 && kK4BackendAuto == -1);
  for (int req : {-1, 0, 1, 3})
    for (int bits = 0; bits < 8; ++bits) {
      const bool wa = bits & 1, wc = bits & 2, ta = bits & 4;
      const int32_t r = k4_backend_resolve_all(req, wa, wc, ta);
      if (req == kK4BackendTc05)
        CHECK(r == (ta ? kK4BackendTc05Forced : kK4BackendMma));
      else
        CHECK(r == k4_backend_resolve(req, wa, wc) && r != kK4BackendTc05Forced);
    }
  CHECK(k4_backend_resolve_all(kK4BackendAuto, false, false, true) == kK4BackendMma);   // a B200 without a request: mma.sync
  CHECK(k4_backend_resolve_all(kK4BackendWgmma, false, false, true) == kK4BackendMma);  // wgmma requested on a B200: mma.sync

  // ---- the pick: forced-only
  {
    const K4WgmmaLaunch L = lib_launch(4096, 4096, 4096, 14);
    CHECK(k4_tc05_pick(L, false, false).variant == -1);
    CHECK(std::strstr(k4_tc05_pick(L, false, false).why, "forced-only") != nullptr);
    CHECK(k4_tc05_pick(L, false, true).variant == 0);
    CHECK(k4_tc05_pick(L, true, true).variant == -1);  // add-mod: v0 declines
  }

  // ---- legality, case by case
  {
    const auto bad = [](K4WgmmaLaunch L) { return k4_tc05_illegal(L, false) != nullptr; };
    K4WgmmaLaunch L = lib_launch(1000, 1008, 4096, 3);
    CHECK(!bad(L));
    for (const auto& mnk : {std::array<int64_t, 3>{1, 16, 16}, {127, 240, 112}, {129, 272, 131008}, {65536, 16, 16}})
      CHECK(!bad(lib_launch(mnk[0], mnk[1], mnk[2], 1)));
    K4WgmmaLaunch t = L;
    t.m = 0;
    CHECK(bad(t));
    t = L, t.zc = 65536;
    CHECK(bad(t));
    t = L, t.nc = 1000, t.n_hat = 1000;  // not a multiple of 16
    CHECK(bad(t));
    t = L, t.kc = 4104, t.k_hat = 4104;  // multiple of 8, not of 16
    CHECK(bad(t));
    t = L, t.k_hat = 2048;               // chunk longer than the row
    CHECK(bad(t));
    t = L, t.a += 8;
    CHECK(bad(t));
    t = L, t.b += 8;
    CHECK(bad(t));
    t = L, t.w += 8;
    CHECK(bad(t));
    t = L, t.plane_w = L.m * L.n_hat - 16;
    CHECK(bad(t));
    t = L, t.batch_a = L.m * L.k_hat - 16;  // overlapping operand planes
    CHECK(bad(t));
    t = L, t.batch_b = int64_t{1} << 40;
    CHECK(bad(t));
    t = L, t.m = int64_t{1} << 31;
    CHECK(bad(t));
    t = lib_launch(int64_t{1} << 30, 1 << 16, 16, 1);  // 2^23 x 2^8 = 2^31 tiles: beyond int32
    CHECK(bad(t));
    t = lib_launch((int64_t{1} << 30) - 128, 1 << 16, 16, 1);  // one row of tiles fewer: inside
    CHECK(!bad(t));
  }

  // ---- random sweep: the pick is legality when forced and nothing otherwise; deterministic
  {
    std::mt19937_64 rng(109);
    int served = 0, declined = 0;
    for (int i = 0; i < 200000; ++i) {
      K4WgmmaLaunch L = lib_launch(1 + int64_t(rng() % 20000), 16 * (1 + int64_t(rng() % 1500)), 16 * (1 + int64_t(rng() % 8188)),
                                   1 + int64_t(rng() % 64));
      if (rng() % 4 == 0) L.a += 8 * (rng() % 2);
      if (rng() % 4 == 0) L.k_hat += 16 * int64_t(rng() % 4) - 16;
      const bool add = rng() % 5 == 0;
      const K4Tc05Pick f = k4_tc05_pick(L, add, true), n = k4_tc05_pick(L, add, false);
      CHECK(n.variant == -1);
      CHECK((f.variant == 0) == (k4_tc05_illegal(L, add) == nullptr));
      CHECK(f.variant == k4_tc05_pick(L, add, true).variant);
      (f.variant == 0 ? served : declined)++;
    }
    CHECK(served > 10000 && declined > 10000);
    std::printf("k4_tc05_select: %d checks, %d failed (%d forced launches served, %d declined in the random sweep)\n", g_checks, g_fail,
                served, declined);
  }
  return g_fail == 0 ? 0 : 1;
}
