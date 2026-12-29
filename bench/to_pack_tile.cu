// to_pack_tile: imd_contract_to_pack against the two calls it replaces, on one DF-CCSD ladder tile
// (DESIGN §6j, docs/NOTES-contract-to-pack.md).
//
//   writer  V(abcd) = X(acQ) Y(bdQ)          reader  A(ijab) = t(ijcd) V(abcd), V read packed
//   today   imd_contract (alpha 1, beta 0) to FP64 V, imd_pack(reader, V), imd_contract_packed
//   new     imd_contract_to_pack(reader),                                   imd_contract_packed
//
// First every byte of the two packs is compared (and A against A). Then both sequences run in one
// stream, alternating, the order reversed every other repetition; the first third warms the card.
// Printed per sequence: the whole tile, the writer (product and conversion), and the library's phase
// marks (IMD_PROF), as medians in ms and ps per element of V. SAVED is today minus new.
//
// Usage: to_pack_tile a b c d Q o N reps mixed     (mixed 1: every row of X, Y, t has its own scale)
//        to_pack_tile Xlab Ylab Vlab Tlab Alab extents N reps mixed markall
//   The second form is any writer V(Vlab) = X(Xlab) Y(Ylab) and reader A(Alab) = T(Tlab) V(Vlab),
//   extents "a=256,b=8,..." (one per label): the to_pack calibration sweep (bench/sweep_to_pack_calib.txt,
//   fitted by bench/to_pack_fit.py, DESIGN §6c.13). markall 1 sends every row to K6X (test hook).
//   With the test hooks (IMMERDINK_BUILD_TESTS=ON), K6LOAD prints K6's launches by load and index.
// Build (from the build folder of the library, sm_89 shown):
//   nvcc -std=c++17 -O3 -arch=sm_89 -I../include ../bench/to_pack_tile.cu -o to_pack_tile \
//        -L. -limmerdink -limmerdink_host -Xlinker -rpath=$PWD
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "immerdink/immerdink.h"
#include "immerdink/immerdink_host.h"
// The phase marks exist only in a library built with IMMERDINK_PROFILE=ON (src/profile_hooks.h);
// without them only the events below are timed.
extern "C" int imd_prof_enable(int) __attribute__((weak));
extern "C" void imd_prof_reset(void) __attribute__((weak));
// Test hooks (IMMERDINK_BUILD_TESTS=ON): every row to K6X, and K6's launches by load and index.
extern "C" int imd_test_set_to_pack_mark_all(int) __attribute__((weak));
extern "C" int imd_test_k6_launch_counts(int, int64_t*) __attribute__((weak));
// K6SMALL=1 (K6 at every N) in the environment: DESIGN §6j "Small N"; unset: the library's rule.
extern "C" int imd_test_set_to_pack_small(int) __attribute__((weak));
extern "C" int imd_prof_read(int, const char**, float*) __attribute__((weak));

#define CU(x) do { cudaError_t e_ = (x); if (e_) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
#define CI(x) do { imd_status_t e_ = (x); if (e_) { printf("IMD %s line %d\n", imd_status_string(e_), __LINE__); exit(1); } } while (0)
typedef unsigned long long u64;

// Normal-like values (a sum of four uniforms); mixed: each run of len elements gets its own power of two in [2^-20, 2^20].
__global__ void fill(double* x, size_t n, size_t len, u64 seed, int mixed) {
  for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) {
    double s = 0;
    u64 h = i * 0x9E3779B97F4A7C15ull + seed;
    for (int k = 0; k < 4; k++) {
      h ^= h >> 30; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 27; h *= 0x94D049BB133111EBull; h ^= h >> 31;
      s += (double)(h >> 11) * 0x1p-53 - 0.5;
    }
    if (mixed) {
      u64 g = (i / len) * 0xD6E8FEB86659FD93ull + seed;
      g ^= g >> 32; g *= 0xD6E8FEB86659FD93ull; g ^= g >> 32;
      s = ldexp(s, (int)(g % 41) - 20);
    }
    x[i] = s;
  }
}
__global__ void differ(const unsigned char* a, const unsigned char* b, size_t n, u64* out) {
  u64 c = 0;
  for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) c += a[i] != b[i];
  if (c) atomicAdd(out, c);
}
__global__ void count(const unsigned char* m, int64_t n, u64* out) {
  u64 c = 0;
  for (int64_t i = blockIdx.x * 256 + threadIdx.x; i < n; i += (int64_t)gridDim.x * 256) c += m[i] != 0;
  if (c) atomicAdd(out, c);
}
template <class T> T* dev(size_t bytes) { void* p; CU(cudaMalloc(&p, bytes)); return (T*)p; }
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
struct Ten {
  std::vector<int64_t> e, s; std::vector<int32_t> l; imd_tensor_t t; size_t n;
  Ten(std::vector<int64_t> e_, const char* lab) : e(e_), s(e_.size()), n(1) {
    for (int i = (int)e.size(); i--;) { s[i] = (int64_t)n; n *= (size_t)e[i]; }
    for (size_t i = 0; i < e.size(); i++) l.push_back(lab[i]);
    memset(&t, 0, sizeof t); t.rank = (int32_t)e.size(); t.extent = e.data(); t.stride = s.data(); t.label = l.data();
  }
};

// The extents of a tensor with labels lab, from "a=256,b=8,...".
static std::vector<int64_t> ext_of(const char* lab, std::map<char, int64_t>& m) {
  std::vector<int64_t> e; for (const char* p = lab; *p; ++p) { if (!m.count(*p)) { printf("no extent for %c\n", *p); exit(2); } e.push_back(m[*p]); } return e;
}
int main(int argc, char** argv) {
  // The ladder form (a b c d Q o N reps mixed) is the labelled one with acQ bdQ abcd ijcd ijab.
  std::string ladder; const char* lad[11];
  if (argc == 10 && argv[1][0] >= '0' && argv[1][0] <= '9') {
    ladder = std::string("a=") + argv[1] + ",b=" + argv[2] + ",c=" + argv[3] + ",d=" + argv[4] + ",Q=" + argv[5] + ",i=" +
             argv[6] + ",j=" + argv[6];
    const char* l[11] = {argv[0], "acQ", "bdQ", "abcd", "ijcd", "ijab", ladder.c_str(), argv[7], argv[8], argv[9], "0"};
    std::copy(l, l + 11, lad); argv = const_cast<char**>(lad); argc = 11;
  }
  if (argc < 11) { puts("to_pack_tile a b c d Q o N reps mixed | Xlab Ylab Vlab Tlab Alab extents N reps mixed markall"); return 2; }
  std::map<char, int64_t> ex;
  { std::string z = argv[6]; size_t p = 0; while (p < z.size()) { size_t q = z.find(',', p); if (q == std::string::npos) q = z.size();
      ex[z[p]] = atol(z.c_str() + p + 2); p = q + 1; } }
  const int N = atoi(argv[7]), reps = atoi(argv[8]), mixed = atoi(argv[9]), markall = atoi(argv[10]);
  Ten X(ext_of(argv[1], ex), argv[1]), Y(ext_of(argv[2], ex), argv[2]), V(ext_of(argv[3], ex), argv[3]), t(ext_of(argv[4], ex), argv[4]),
      A(ext_of(argv[5], ex), argv[5]);
  const int64_t Q = X.e.back();
  printf("CASE X %s Y %s V %s T %s A %s extents %s N %d mixed %d markall %d\n", argv[1], argv[2], argv[3], argv[4], argv[5], argv[6], N, mixed, markall);
  imd_options_t opt{sizeof(imd_options_t), N, 0, IMD_RN, IMD_EMULATE, IMD_VEC_GENERATE, IMD_K4_TUNE_OFF, IMD_F64, IMD_COMPUTE_DEFAULT, 0, 0};
  if (const char* z = getenv("K6SMALL")) {
    if (!imd_test_set_to_pack_small || imd_test_set_to_pack_small(atoi(z))) { puts("no K6SMALL hook"); return 1; }
    printf("K6SMALL %s\n", z);
  }
  imd_handle_t h; CI(imd_create(&h));
  imd_pack_desc_t pd; memset(&pd, 0, sizeof pd); pd.struct_size = sizeof pd; int32_t lab[8];  // V's labels (rank up to 8)
  CI(imd_pack_desc_for(&t.t, &V.t, &A.t, &opt, 1, &pd, lab, 8));
  imd_pack_layout_t pl; memset(&pl, 0, sizeof pl); pl.struct_size = sizeof pl; CI(imd_pack_layout(&pd, &pl));
  imd_output_pack_t q; memset(&q, 0, sizeof q); q.struct_size = sizeof q;
  CI(imd_output_pack_layout(&X.t, &Y.t, &V.t, &opt, nullptr, &pd, &q));
  imd_plan_t pw, pk; imd_pack_t pack; imd_packing_t pkg = {nullptr, &pd};
  CI(imd_plan_create(h, &X.t, &Y.t, &V.t, &opt, &pw));
  CI(imd_pack_create(h, &pd, &pack));
  CI(imd_plan_create_packed(h, &t.t, &V.t, &A.t, &opt, nullptr, pack, &pk));
  size_t ww = 0, wk = 0; CI(imd_workspace_size(&X.t, &Y.t, &V.t, &opt, &ww)); CI(imd_workspace_size_packed(&t.t, &V.t, &A.t, &opt, &pkg, &wk));
  const size_t ws = std::max({ww, wk, (size_t)pl.pack_ws_bytes, (size_t)q.ws_bytes});
  printf("V %zu elements, N %d; reader rows %lld, k %lld, k_hat %lld; pack %.3f GB; workspace %.3f GB (writer %.3f, to_pack %.3f); "
         "query kernel_launches %d\n", V.n, N, (long long)q.rows, (long long)q.row_length, (long long)pl.k_hat, pl.pack_bytes / 1e9, ws / 1e9,
         ww / 1e9, q.ws_bytes / 1e9, q.kernel_launches);
  double *x = dev<double>(X.n * 8), *y = dev<double>(Y.n * 8), *tt = dev<double>(t.n * 8), *vv = dev<double>(V.n * 8);
  double *A1 = dev<double>(A.n * 8), *A2 = dev<double>(A.n * 8);
  char *w = dev<char>(ws), *K1 = dev<char>(pl.pack_bytes), *K2 = dev<char>(pl.pack_bytes);
  u64* cnt = dev<u64>(64);
  fill<<<1024, 256>>>(x, X.n, Q, 1, mixed); fill<<<1024, 256>>>(y, Y.n, Q, 2, mixed); fill<<<1024, 256>>>(tt, t.n, t.e.back(), 3, mixed);
  cudaStream_t s; CU(cudaStreamCreate(&s));
  const imd_operand_t opX{x, nullptr, 0, nullptr}, opY{y, nullptr, 0, nullptr}, opT{tt, nullptr, 0, nullptr};
  auto today = [&] { CI(imd_contract(pw, 1.0, x, y, 0.0, vv, w, ws, s)); CI(imd_pack(pack, vv, K1, pl.pack_bytes, w, ws, s)); };
  auto fresh = [&] { CI(imd_contract_to_pack(pw, &opX, &opY, pack, K2, pl.pack_bytes, w, ws, s)); };
  auto read = [&](const char* K, double* out) {
    imd_operand_t M{nullptr, K, (size_t)pl.pack_bytes, pack};
    CI(imd_contract_packed(pk, 1.0, &opT, &M, 0.0, out, w, ws, s));
  };
  // Bytes. K6 marks the rows it leaves to K6X in the workspace (tm, DESIGN §6j): counted right after the call.
  CU(cudaMemsetAsync(K1, 0xA5, pl.pack_bytes, s)); CU(cudaMemsetAsync(K2, 0x5A, pl.pack_bytes, s)); CU(cudaMemsetAsync(cnt, 0, 64, s));
  today(); read(K1, A1);
  if (markall) { if (!imd_test_set_to_pack_mark_all || imd_test_set_to_pack_mark_all(1)) { puts("no mark-all hook"); return 1; } }
  int64_t lc[6] = {0}; if (imd_test_k6_launch_counts) imd_test_k6_launch_counts(1, lc);
  fresh();
  if (imd_test_k6_launch_counts) { imd_test_k6_launch_counts(1, lc);
    printf("K6LOAD byte %lld/%lld word %lld/%lld shift %lld/%lld (tv/tg)\n", (long long)lc[0], (long long)lc[1], (long long)lc[2], (long long)lc[3], (long long)lc[4], (long long)lc[5]); }
  const size_t tm_off = (size_t)q.ws_bytes - 256 - (((size_t)q.rows + 255) / 256 * 256);  // ts is last, tm before it, each in a 256-aligned region (§4a)
  count<<<256, 256, 0, s>>>((unsigned char*)w + tm_off, q.rows, cnt + 2);
  read(K2, A2);
  differ<<<1024, 256, 0, s>>>((unsigned char*)K1, (unsigned char*)K2, pl.pack_bytes, cnt);
  differ<<<1024, 256, 0, s>>>((unsigned char*)A1, (unsigned char*)A2, A.n * 8, cnt + 1);
  u64 r[3]; CU(cudaStreamSynchronize(s)); CU(cudaMemcpy(r, cnt, 24, cudaMemcpyDeviceToHost));
  printf("BYTES mixed %d: pack bytes that differ %llu of %llu, A bytes that differ %llu; rows marked for K6X %llu of %lld \n",
         mixed, r[0], (u64)pl.pack_bytes, r[1], r[2], (long long)q.rows);
  if (r[0] || r[1]) { puts("BYTES WRONG"); return 1; }
  puts("BYTES OK");
  if (!reps) return 0;
  const bool prof = imd_prof_enable != nullptr;
  if (prof && imd_prof_enable(1)) return 1;
  cudaEvent_t e[3]; for (auto& z : e) CU(cudaEventCreate(&z));
  auto ms = [&](int i, int j) { float f; CU(cudaEventElapsedTime(&f, e[i], e[j])); return (double)f; };
  std::map<std::string, std::vector<double>> tm;
  for (int rep = 0; rep < reps; rep++)
    for (int i = 0; i < 2; i++) {
      const int n = (rep & 1) ? 1 - i : i;  // 0 today, 1 new
      const std::string pre = n ? "new   " : "today ";
      if (prof) imd_prof_reset();
      CU(cudaEventRecord(e[0], s));
      if (n) fresh(); else today();
      CU(cudaEventRecord(e[1], s));
      read(n ? K2 : K1, n ? A2 : A1);
      CU(cudaEventRecord(e[2], s));
      CU(cudaStreamSynchronize(s));
      if (rep < reps / 3) continue;
      const char* tag[128]; float f[128]; const int m = prof ? imd_prof_read(128, tag, f) : 0;
      std::map<std::string, double> one; int part = 0;
      for (int k = 0; k < m; k++) {
        const std::string g = tag[k];
        if (g == "begin") { part++; continue; }
        one[std::string(part == 0 ? "w " : "r ") + g] += f[k];  // the reader's "begin" ends the writer
      }
      for (auto& z : one) tm[pre + z.first].push_back(z.second);
      tm[pre + "ALL"].push_back(ms(0, 2)); tm[pre + "writer"].push_back(ms(0, 1)); tm[pre + "reader"].push_back(ms(1, 2));
    }
  for (auto& z : tm)
    printf("TIME %-28s median %9.4f ms  min %9.4f  %8.3f ps per element (%zu runs)\n", z.first.c_str(), med(z.second),
           *std::min_element(z.second.begin(), z.second.end()), med(z.second) * 1e9 / V.n, z.second.size());
  const double T0 = med(tm["today ALL"]), T1 = med(tm["new   ALL"]), W0 = med(tm["today writer"]), W1 = med(tm["new   writer"]);
  printf("SAVED whole tile %.3f ps per element (%.4f -> %.4f ms); writer %.3f ps (%.4f -> %.4f ms)\n", (T0 - T1) * 1e9 / V.n, T0, T1,
         (W0 - W1) * 1e9 / V.n, W0, W1);
  return 0;
}
