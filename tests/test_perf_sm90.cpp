// Issue 23 (docs/DESIGN.md §6c.11): the phases the performance model predicts for H100 / H200, against a walk through every
// launch of random plans. perf.cpp counts launches in closed form; here they are enumerated one by one as gemm_k4.cu run_group
// and contract.cu launch_kl do, and waves, rounds, bytes, ops and launch counts must agree. CUDA-free.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

#include "k4_launches.hpp"
#include "k4_wgmma.hpp"
#include "perf.hpp"

using namespace imd::detail;

namespace {

int g_fail = 0;
#define CHECK(c)                                                     \
  do {                                                               \
    if (!(c) && ++g_fail <= 20) printf("FAIL line %d: %s\n", __LINE__, #c); \
  } while (0)

bool close(double a, double b) { return std::fabs(a - b) <= 1e-9 * std::max(std::fabs(a), std::fabs(b)); }
int64_t up(int64_t a, int64_t b) { return (a + b - 1) / b; }

struct Seen {
  long plans = 0, wgmma = 0, mma = 0, mixed = 0, pack_b = 0, z = 0, n = 0, k = 0, direct = 0, gather = 0, radix = 0, dram = 0, swapped = 0, stride2 = 0, direct_again = 0;
};

// K4: every launch, its kernel by k4_wgmma_pick with the addresses a call has
void check_k4(const ExecPlan& e, const imd_perf_calib_t& cal, const PerfPhases& P, Seen* s) {
  const int sms = cal.sm_count, cfg = k4_select(e, sms, IMD_TABLE_SM90), occ = kK4Configs[cfg].ctas_per_sm;
  const K4ConfigDesc& d = kK4Configs[cfg];
  const int64_t pa = e.m * e.k_hat, pb = ((e.packed & 2) ? e.n : e.n_hat) * e.k_hat, pw = e.m * e.n_hat;
  double w = 0, wk = 0, x[6] = {}, bytes = 0, ops = 0, dram = 0;
  int64_t fast = 0, slow = 0;
  const K4Grid G = k4_grid(e.n_hat, e.k_hat, e.b, production_launch_limits());
  for (int g0 = 0; g0 < e.N; g0 += e.g) {
    double group = 0;
    k4_for_each_launch(G, std::min(e.g, e.N - g0), [&](const K4Launch& L) {
      const int64_t base = 1 << 20, k64 = up(L.kc, 64) * 64;
      const K4WgmmaLaunch wl{e.m, L.nc, L.kc, L.zc, e.k_hat, e.n_hat, pa, pb, pw,
                             static_cast<uintptr_t>(base + L.z0 * pa + L.k0),
                             static_cast<uintptr_t>(base + L.z0 * pb + L.j0 * e.k_hat + L.k0),
                             static_cast<uintptr_t>(base + (int64_t{g0} * e.b + L.z0) * pw + L.j0), sms};
      const double plane = double(L.zc) * double(e.m) * double(L.nc);
      const double by = double(L.zc) * double(e.m + L.nc) * double(L.kc) + plane * (L.k0 > 0 ? 2 : 1);
      bytes += by, group += by, ops += 2 * plane * double(k64);
      s->z += L.z0 > 0, s->n += L.j0 > 0, s->k += L.k0 > 0;
      if (k4_wgmma_pick(wl, false, IMD_TABLE_SM90).variant >= 0) {
        ++fast;
        const int64_t waves = up(2 * up(up(e.m, 128), 2) * up(L.nc, 256) * L.zc, sms);
        w += double(waves), wk += double(waves) * double(L.kc);
      } else {
        ++slow;
        const int64_t j = up(up(e.m, d.tile_m) * up(L.nc, d.tile_n) * L.zc, sms);  // tiles of the busiest SM
        const double macs = double(d.tile_m) * double(d.tile_n) * double(k64);
        x[0] += double(up(j, occ));
        x[occ] += double(j / occ * occ) * macs;
        if (j % occ != 0) x[j % occ] += double(j % occ) * macs;
        if (e.k_hat % 32 != 0) x[5] += double(j) * macs;
      }
    });
    // without an n split a group's launches read and write what its DRAM term counts
    dram += std::max(0.0, group - cal.l2_bytes);
  }
  int64_t got_fast = 0, got_slow = 0;
  double got_bytes = 0, got_ops = 0;
  for (int i = 0; i < P.n; ++i) {
    const PerfPhase& p = P.ph[i];
    if (p.phase != IMD_PERF_PHASE_K4) continue;
    got_bytes += p.bytes, got_ops += p.ops;
    if (p.cls == IMD_PERF_CLASS_SM90) {
      got_fast += p.launches;
      CHECK(close(p.x[0], w) && close(p.x[1], wk) && p.x[2] == 0 && p.x[3] == 0 && p.x[4] == 0 && p.x[5] == 0);
    } else {
      got_slow += p.launches;
      CHECK(p.cls == IMD_PERF_CLASS_K4_128x256 + cfg);
      for (const int j : {0, 1, 2, 3, 5}) CHECK(close(p.x[j], x[j]));
      if (fast > 0) CHECK(p.x[4] == 0);
      else if (e.n_hat <= G.n_per_launch) CHECK(std::fabs(p.x[4] - dram) <= 1e-9 * bytes);
      s->dram += p.x[4] > 0;
    }
  }
  CHECK(got_fast == fast && got_slow == slow && close(got_bytes, bytes) && close(got_ops, ops));
  s->wgmma += fast > 0, s->mma += slow > 0, s->mixed += fast > 0 && slow > 0, s->pack_b += (e.packed & 2) != 0;
}

// One encode phase: th rows x tk of k per block, whole waves of blocks, direct loads for one run of stride 1
void check_encode(const ExecPlan& e, int x, int64_t tk, int64_t rows_b, int64_t pad, int g, bool direct, int sms,
                  const PerfPhase& p, Seen* s) {
  const int64_t radix = e.pack_radix[x], th = 4096 / tk, nc = up(e.k_hat, tk);
  const int64_t blocks = radix * up(e.b * rows_b / radix, th), per = int64_t{sms} * (nc <= 2 ? 2 : 1);
  const double slots = double(up(blocks, per)) * double(per) * 4096 * double(nc), rows = double(e.b) * double(rows_b);
  CHECK(p.cls == IMD_PERF_CLASS_SM90 && p.launches == 1 && p.x[0] == 0 && p.x[1] == 0);
  CHECK(close(p.x[2], slots) && close(p.x[3], slots * g));
  const double again = nc <= 2 ? 0 : slots * double(nc - 2) / double(nc);
  CHECK(close(p.x[4], direct ? 0 : again) && close(p.x[5], direct ? 8 * again : 0));
  s->direct_again += direct && again > 0;
  CHECK(close(p.in_bytes, 8 * rows * double(e.k)));
  CHECK(close(p.bytes, 8 * rows * double(e.k) + double(g) * double(e.b) * double(pad) * double(e.k_hat) + 3 * rows));
  ++(direct ? s->direct : s->gather);
  s->radix += radix > 1;
}

}  // namespace

int main() {
  std::mt19937_64 r(23);
  const auto U = [&](int64_t a, int64_t b) { return a + static_cast<int64_t>(r() % static_cast<uint64_t>(b - a + 1)); };
  imd_perf_calib_t cal;
  std::memset(&cal, 0, sizeof cal);
  cal.struct_size = sizeof cal;
  imd_device_class_t card;
  std::memset(&card, 0, sizeof card);
  card.struct_size = sizeof card, card.cc_major = 9, card.sm_count = 132;
  std::strcpy(card.name, "NVIDIA H200");
  CHECK(imd_perf_calib_for_device(&card, &cal, nullptr) == IMD_STATUS_SUCCESS);
  Seen s;
  for (int it = 0; it < 20000; ++it) {
    const int sm_counts[3] = {132, 114, 144};
    cal.sm_count = sm_counts[r() % 3];
    int64_t b = U(1, 4), m = U(1, 3000), n = U(1, 3000), k1 = U(1, 200), k2 = U(1, 60);
    const int kind = static_cast<int>(r() % 6);
    if (kind == 1) b = U(5000, 70000), m = U(1, 700), n = U(1, 700);       // batch split
    if (kind == 2) b = 1, m = U(1, 600), n = U(16000000, 40000000);        // n split
    if (kind == 3) k1 = U(1000, 9000), k2 = U(10, 100);                    // K chunks
    // operands [batch, rows, k1, k2]: one run in (k1, k2), split, read across rows, batch fastest, one run in (k2, k1), every second
    // element of one run (affine, but not stride 1: gathered)
    const int64_t k = k1 * k2;
    int lay[2];
    int64_t st[2][4];
    for (int x = 0; x < 2; ++x) {
      const int64_t rows = x ? n : m;
      const int64_t all[6][4] = {{k * rows, k, 1, k1}, {k * rows, k1, 1, k1 * rows}, {k * rows, 1, rows, rows * k1},
                                 {1, b, b * rows, b * rows * k1}, {k * rows, k, k2, 1}, {2 * k * rows, 2 * k, 2, 2 * k1}};
      lay[x] = static_cast<int>(r() % 6);
      std::copy(all[lay[x]], all[lay[x]] + 4, st[x]);
    }
    const int64_t ea[4] = {b, m, k1, k2}, eb[4] = {b, n, k1, k2}, ec[3] = {b, m, n};
    const int32_t la[4] = {0, 1, 3, 4}, lb[4] = {0, 2, 3, 4}, lc[3] = {0, 1, 2};
    const bool row_major = r() % 2 == 0;
    const int64_t sc[3] = {m * n, row_major ? n : 1, row_major ? 1 : m};
    const imd_tensor_t A{4, ea, st[0], la}, B{4, eb, st[1], lb}, C{3, ec, sc, lc};
    imd_options_t o;
    std::memset(&o, 0, sizeof o);
    o.struct_size = sizeof o;
    o.num_moduli = static_cast<int32_t>(U(2, 20)), o.residue_group = static_cast<int32_t>(U(0, o.num_moduli));
    const int packs = static_cast<int>(r() % 4);
    imd_pack_desc_t pd[2];
    int32_t labels[2][8];
    imd_packing_t pk = {nullptr, nullptr};
    bool ok = true;
    for (int x = 0; x < 2 && ok; ++x) {
      if (!(packs & (1 << x))) continue;
      std::memset(&pd[x], 0, sizeof pd[x]);
      pd[x].struct_size = sizeof pd[x];
      ok = imd_pack_desc_for(&A, &B, &C, &o, x, &pd[x], labels[x], 8) == IMD_STATUS_SUCCESS;
      (x ? pk.B : pk.A) = &pd[x];
    }
    Analysis an;
    ExecPlan e;
    if (!ok || analyze_with(&A, &B, &C, &o, k_align_sel(), packs ? &pk : nullptr, &an) != IMD_STATUS_SUCCESS ||
        plan_data(an, &e) != IMD_STATUS_SUCCESS || !emulates(e))
      continue;
    PerfPhases P;
    perf_contract_phases(an, e, 0, -1, cal, &P);
    ++s.plans, s.swapped += e.swapped;
    check_k4(e, cal, P, &s);
    const int32_t fl = fused_large(e, IMD_TABLE_SM90, cal.sm_count);
    for (int x = 0; x < 2; ++x) {
      const PerfPhase* p = nullptr;
      for (int i = 0; i < P.n; ++i)
        if (P.ph[i].phase == IMD_PERF_PHASE_KL_A + x) p = &P.ph[i];
      CHECK((p != nullptr) == ((fl >> x & 1) != 0));
      if (p == nullptr) continue;
      int64_t tk = 64;
      while (tk < 4096 && tk < e.k_hat) tk *= 2;
      if (e.pack_along_rows[x]) tk = 512;
      const KAffine ka = k_affine_of(e.vec_desc, x);
      s.stride2 += !e.pack_along_rows[x] && ka.affine && ka.stride == 2 && up(e.k_hat, tk) > 2;
      check_encode(e, x, tk, x ? e.n : e.m, x ? e.n_hat : e.m, e.g, !e.pack_along_rows[x] && ka.affine && ka.stride == 1,
                   cal.sm_count, *p, &s);
      // a layout whose K pair is split, or read across rows, is never loaded directly
      const int caller = e.swapped ? 1 - x : x;
      if (k1 > 1 && k2 > 1 && (x ? e.n : e.m) > 1 && lay[caller] == 1) CHECK(!(ka.affine && ka.stride == 1));
    }
    // imd_pack of A: every modulus, its own tile for an operand read across rows
    const int32_t kl[2] = {3, 4}, bl[1] = {0};
    imd_pack_desc_t one;
    std::memset(&one, 0, sizeof one);
    one.struct_size = sizeof one, one.num_moduli = o.num_moduli, one.tensor = &A;
    one.num_contracted = 2, one.contracted = kl, one.num_batch = 1, one.batch = bl;
    PackLowered pl;
    if (pack_lower(one, k_align_sel(), &pl) != IMD_STATUS_SUCCESS || pl.layout.total == 0) continue;
    perf_pack_phases(pl, cal, &P);
    ExecPlan pe;
    pack_exec(pl, &pe);
    int64_t tk = 64;
    while (tk < (pe.pack_along_rows[0] ? 512 : 4096) && tk < pl.k_hat) tk *= 2;
    const KAffine ka = k_affine_of(pe.vec_desc, 0);
    for (int i = 0; i < P.n; ++i)
      if (P.ph[i].phase == IMD_PERF_PHASE_PACK_KL)
        check_encode(pe, 0, tk, pl.r, pl.r, pl.N, !pe.pack_along_rows[0] && ka.affine && ka.stride == 1, cal.sm_count,
                     P.ph[i], &s);
  }
  printf("plans %ld: wgmma %ld, mma.sync %ld, both %ld, packed B %ld, swapped %ld; later parts z %ld, n %ld, k %ld; encodes: "
         "direct %ld (read again %ld), gathered %ld, radix > 1 %ld, stride 2 %ld; DRAM term %ld\n",
         s.plans, s.wgmma, s.mma, s.mixed, s.pack_b, s.swapped, s.z, s.n, s.k, s.direct, s.direct_again, s.gather, s.radix, s.stride2, s.dram);
  for (const long v : {s.wgmma, s.mma, s.mixed, s.pack_b, s.swapped, s.z, s.n, s.k, s.direct, s.direct_again, s.gather, s.radix, s.stride2, s.dram})
    CHECK(v > 0);
  printf("host_perf_sm90: %d failures\n", g_fail);
  return g_fail == 0 ? 0 : 1;
}
