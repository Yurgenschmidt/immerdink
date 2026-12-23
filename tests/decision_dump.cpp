// Issue 109 (docs/NOTES-B200.md, gate G0): print every per-card decision the library makes at plan creation, without a GPU, so
// that two builds can be compared line by line (tools/decision_ident.sh). Machine-code identity (tools/sass_ident.sh) cannot see
// a host-side change; this can. For each synthetic device (compute capability, SM count, name) it prints the registry selection,
// the instruction-sequence set, whether the wgmma backend is allowed, and the shipped calibration with its marks; then, for each
// canonical contraction, the decisions api.cpp makes in this order (the KL rule, the K4 configuration, the wgmma pick of every
// distinct K4 launch shape) and the phases the performance model predicts with that calibration. Doubles print with %a: equal
// text means bit-equal values. CUDA-free (links libimmerdink_host's internals).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <tuple>

#include "analysis.hpp"
#include "k4_config.hpp"
#include "k4_launches.hpp"
#include "k4_wgmma.hpp"
#include "perf.hpp"
#include "seq_config.hpp"

using namespace imd::detail;

namespace {

int failures = 0;  // shapes without decisions: a dump that has any compares nothing there

struct Device {
  int32_t major, minor, sms;
  const char* name;
};
// The cards immerdink has tables or code for, the card each Hopper calibration is chosen by, and (for the record) cards with no
// table of their own. A PR that means to change one of them says so.
constexpr Device kDevices[] = {
    {8, 9, 128, "NVIDIA GeForce RTX 4090"},
    {8, 9, 142, "NVIDIA L40S"},
    {9, 0, 132, "NVIDIA H100 80GB HBM3"},
    {9, 0, 132, "NVIDIA H200"},
    {9, 0, 114, "NVIDIA H100 PCIe"},
    {12, 0, 188, "NVIDIA RTX PRO 6000 Blackwell Server Edition"},
    {12, 0, 170, "NVIDIA GeForce RTX 5090"},
    {8, 0, 108, "NVIDIA A100-SXM4-80GB"},
    {10, 0, 148, "NVIDIA B200"},
    {10, 3, 148, "NVIDIA B300"},
};

struct Shape {
  const char* tag;
  int64_t b, m, n, k;
  bool a_kmajor;  // A stored with k slowest (read across rows): another pack and KL path
  int32_t N;
};
constexpr Shape kShapes[] = {
    {"sq1024", 1, 1024, 1024, 1024, false, 14},   {"sq4096", 1, 4096, 4096, 4096, false, 14},
    {"sq8192", 1, 8192, 8192, 8192, false, 14},   {"r_lowk", 1, 8192, 8192, 1024, false, 14},
    {"r_bigk", 1, 1024, 1024, 65536, false, 14},  {"r_skinny", 1, 64, 8192, 8192, false, 14},
    {"t_batch", 64, 512, 512, 512, false, 14},    {"sq4096_kmajA", 1, 4096, 4096, 4096, true, 14},
    {"sq4096_N8", 1, 4096, 4096, 4096, false, 8}, {"sq4096_N20", 1, 4096, 4096, 4096, false, 20},
    {"small", 3, 37, 129, 300, false, 14},        {"long_n", 1, 256, 3000000, 64, false, 14},
};

void print_device(const Device& d, imd_device_class_t* card, imd_device_selection_t* sel, imd_perf_calib_t* cal,
                  int32_t* table) {
  std::memset(card, 0, sizeof *card);
  card->struct_size = sizeof *card, card->cc_major = d.major, card->cc_minor = d.minor, card->sm_count = d.sms;
  std::snprintf(card->name, sizeof card->name, "%s", d.name);
  std::memset(sel, 0, sizeof *sel);
  sel->struct_size = sizeof *sel;
  const imd_status_t ss = imd_device_select(card, sel);
  // device_state.cpp: a device the registry does not place gets the reference table set
  *table = sel->table_id >= 0 ? sel->table_id : IMD_TABLE_SM89;
  std::memset(cal, 0, sizeof *cal);
  cal->struct_size = sizeof *cal;
  int32_t marks = 0;
  const imd_status_t cs = imd_perf_calib_for_device(card, cal, &marks);
  std::printf("device %d.%d sms %d \"%s\": select %d match %d table %d row %d approx %d | seq %d | wgmma_ok %d | calib %d \"%s\" "
              "sms %d marks %d\n",
              d.major, d.minor, d.sms, d.name, static_cast<int>(ss), sel->match, *table, sel->row_index, sel->approximate,
              seq_default_for(d.major, d.minor), k4_wgmma_device_ok(*table, d.major, d.minor) ? 1 : 0, static_cast<int>(cs),
              cs == IMD_STATUS_SUCCESS ? cal->gpu : "", cal->sm_count, marks);
}

void print_shape(const Device& d, int32_t table, const imd_perf_calib_t& cal, const Shape& s) {
  const int64_t ea[3] = {s.b, s.m, s.k}, eb[3] = {s.b, s.n, s.k}, ec[3] = {s.b, s.m, s.n};
  const int64_t sa_row[3] = {s.m * s.k, s.k, 1}, sa_col[3] = {s.m * s.k, 1, s.m};
  const int64_t sb[3] = {s.n * s.k, s.k, 1}, sc[3] = {s.m * s.n, s.n, 1};
  const int32_t la[3] = {0, 1, 3}, lb[3] = {0, 2, 3}, lc[3] = {0, 1, 2};
  const imd_tensor_t A{3, ea, s.a_kmajor ? sa_col : sa_row, la}, B{3, eb, sb, lb}, C{3, ec, sc, lc};
  imd_options_t o;
  std::memset(&o, 0, sizeof o);
  o.struct_size = sizeof o;  // host API 16
  o.num_moduli = s.N;
  Analysis an;
  ExecPlan e;
  std::printf("  %s:", s.tag);
  if (analyze_with(&A, &B, &C, &o, k_align_sel(), nullptr, &an) != IMD_STATUS_SUCCESS || plan_data(an, &e) != IMD_STATUS_SUCCESS) {
    std::printf(" analysis failed\n");
    ++failures;
    return;
  }
  if (!emulates(e)) {
    std::printf(" not emulated\n");
    return;
  }
  // api.cpp's order: the device's SM count and sequence set, the KL rule, the K4 configuration, the backend
  e.sms = d.sms;
  const int32_t fl = fused_large(e, table, e.sms), cfg = k4_select(e, e.sms, table);
  const bool wg = k4_wgmma_device_ok(table, d.major, d.minor);
  std::printf(" m %lld n_hat %lld k_hat %lld b %lld g %d swapped %d fused %d fused_large %d k4_config %d\n",
              static_cast<long long>(e.m), static_cast<long long>(e.n_hat), static_cast<long long>(e.k_hat),
              static_cast<long long>(e.b), e.g, e.swapped ? 1 : 0, fused_path(e) ? 1 : 0, fl, cfg);
  if (wg) {  // the pick of every distinct launch shape, as gemm_k4.cu run_group asks it (addresses of an aligned call)
    std::map<std::tuple<int64_t, int64_t, int64_t, int>, std::tuple<int, int, int>> picks;
    const K4Grid G = k4_grid(e.n_hat, e.k_hat, e.b, production_launch_limits());
    const int64_t pa = e.m * e.k_hat, pb = ((e.packed & 2) ? e.n : e.n_hat) * e.k_hat, pw = e.m * e.n_hat;
    for (int g0 = 0; g0 < e.N; g0 += e.g)
      k4_for_each_launch(G, e.g < e.N - g0 ? e.g : e.N - g0, [&](const K4Launch& L) {
        const uintptr_t base = uintptr_t{1} << 20;
        const K4WgmmaLaunch wl{e.m, L.nc, L.kc, L.zc, e.k_hat, e.n_hat, pa, pb, pw, base, base, base, e.sms};
        const K4WgmmaPick p = k4_wgmma_pick(wl, false, table);
        picks[{L.kc, L.zc, L.nc, L.k0 > 0 ? 1 : 0}] = {p.variant, p.swizzle, p.raster};
      });
    for (const auto& [key, v] : picks)
      std::printf("    wgmma kc %lld zc %lld nc %lld add %d: variant %d swizzle %d raster %d\n",
                  static_cast<long long>(std::get<0>(key)), static_cast<long long>(std::get<1>(key)),
                  static_cast<long long>(std::get<2>(key)), std::get<3>(key), std::get<0>(v), std::get<1>(v), std::get<2>(v));
  }
  PerfPhases P;
  perf_contract_phases(an, e, 0, -1, cal, &P);
  std::printf("    perf: phases %d k4_config %d launches %lld\n", P.n, P.k4_config, static_cast<long long>(P.launches));
  for (int i = 0; i < P.n; ++i) {
    const PerfPhase& q = P.ph[i];
    std::printf("    phase %d cls %d launches %lld bytes %a ops %a in %a peak %d x", q.phase, q.cls,
                static_cast<long long>(q.launches), q.bytes, q.ops, q.in_bytes, q.peak);
    for (double v : q.x) std::printf(" %a", v);
    std::printf(" seconds %a\n", perf_phase_seconds(cal, q));
  }
}

}  // namespace

int main() {
  std::printf("decision_dump v1 (issue 109): table sets %d\n", static_cast<int>(IMD_TABLE_COUNT));
  for (const Device& d : kDevices) {
    imd_device_class_t card;
    imd_device_selection_t sel;
    imd_perf_calib_t cal;
    int32_t table = 0;
    print_device(d, &card, &sel, &cal, &table);
    for (const Shape& s : kShapes) print_shape(d, table, cal, s);
  }
  if (failures) std::fprintf(stderr, "decision_dump: %d shapes failed analysis, nothing was compared for them\n", failures);
  return failures ? 1 : 0;
}
