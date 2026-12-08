// cutensor_best: how fast is cuTENSOR's BEST native FP64 plan, and does it take tensors over 2^31 elements?
// (issue #75: the bar for IMD_HWGEMM is cuTENSOR's best plan, not its default.)
//
// For each contraction it plans with the default and the patient heuristics, with each algorithm forced
// (GETT: contract in place; TGETT: transpose, then GETT; TTGT: transpose to matrices, GEMM, transpose back)
// at kernel ranks 0-2 (the planner's first to third choice), and with just-in-time kernels; each at the
// DEFAULT and the MAX workspace preference (only MAX makes every algorithm available: cutensor/types.h).
//
// Every result is checked exactly. The inputs are products of small integers, A = f(free A) g(contracted) and
// B = h(contracted) p(free B) (a batch index counts as free in A), so C = f p sum(g h) is an integer below
// 2^53 and any correct summation order gives it without rounding: `wrong` must be 0. The timing then uses random
// data with full 52-bit fractions, as hwgemm_tune does: at the board's power limit the data decides the clock
// (on H100, 2026-12-07, small integers ran at 62.8 TFLOPS at 4096^3 where cuBLAS on random data gave 52.7).
//
// Labels: the last index is the fastest (row-major), as in imd_bench. Output: CSV on stdout.
// Build: nvcc -O3 -std=c++17 -arch=sm_90 cutensor_best.cu -lcutensor -o cutensor_best
// Run:   cutensor_best [seconds per measurement = 0.4] [case name prefix]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <map>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <cutensor.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)

constexpr int kMaxRank = 6;
struct Case { const char *name, *a, *b, *c; std::map<char, int64_t> ext; };
struct Tensor {
  int rank; int64_t ext[kMaxRank];
  int salt[kMaxRank];   // < 0: this index does not enter the value
  int64_t n;
};

// A small integer in 1..4 from one index value; an odd multiplier and a shift keep neighbours different and make
// an index that is off by 2^32 / extent visible.
__host__ __device__ inline int64_t digit(int64_t i, int salt) {
  if (salt < 0) return 1;
  uint64_t h = (uint64_t(i) + 1) * 0x9E3779B97F4A7C15ull + uint64_t(salt) * 0xC2B2AE3D27D4EB4Full;
  return 1 + int64_t((h >> 40) & 3);
}
// Product over indices: the value of one element given its linear position.
__host__ __device__ inline int64_t value(const Tensor& t, int64_t lin) {
  int64_t v = 1;
  for (int d = t.rank - 1; d >= 0; --d) { v *= digit(lin % t.ext[d], t.salt[d]); lin /= t.ext[d]; }
  return v;
}
__global__ void k_fill(double* p, Tensor t) {
  for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < t.n; i += int64_t(gridDim.x) * blockDim.x) p[i] = double(value(t, i));
}
__global__ void k_random(double* p, int64_t n, unsigned long long seed) {
  for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) {
    unsigned long long h = (unsigned long long)i + seed * 0x9E3779B97F4A7C15ull;      // splitmix64
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull; h = (h ^ (h >> 27)) * 0x94D049BB133111EBull; h ^= h >> 31;
    p[i] = __longlong_as_double((long long)((h >> 12) | 0x3FF0000000000000ull)) - 1.5;
  }
}
__global__ void k_check(const double* p, Tensor t, double scale, unsigned long long* wrong) {
  unsigned long long w = 0;
  for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < t.n; i += int64_t(gridDim.x) * blockDim.x) w += p[i] != double(value(t, i)) * scale;
  if (w) atomicAdd(wrong, w);
}

// A contracted label gets different salts in A and B; a batch label enters through A only.
static Tensor tensor(const char* lab, const Case& c, int which) {
  Tensor t{}; t.rank = int(strlen(lab)); t.n = 1;
  for (int d = 0; d < t.rank; ++d) {
    t.ext[d] = c.ext.at(lab[d]); t.n *= t.ext[d];
    const bool in_c = strchr(c.c, lab[d]) != nullptr;
    t.salt[d] = which == 1 && !in_c ? lab[d] + 256 : which == 1 && strchr(c.a, lab[d]) ? -1 : lab[d];
  }
  return t;
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static cutensorHandle_t H;

struct Plan { cutensorPlan_t p = nullptr; uint64_t ws = 0; double plan_s = 0; std::string err; };
static Plan make_plan(const Case& c, cutensorAlgo_t algo, int rank, cutensorJitMode_t jit, cutensorWorksizePreference_t wp) {
  Plan r; cutensorTensorDescriptor_t d[3] = {}; cutensorOperationDescriptor_t op = nullptr; cutensorPlanPreference_t pref = nullptr;
  const char* lab[3] = {c.a, c.b, c.c}; std::vector<int32_t> m[3];
  cutensorStatus_t s = CUTENSOR_STATUS_SUCCESS; const char* where = "";
  auto ok = [&](cutensorStatus_t x, const char* w) { if (s == CUTENSOR_STATUS_SUCCESS && x != CUTENSOR_STATUS_SUCCESS) { s = x; where = w; } return s == CUTENSOR_STATUS_SUCCESS; };
  const double t0 = now();
  for (int i = 0; i < 3 && s == CUTENSOR_STATUS_SUCCESS; ++i) {
    std::vector<int64_t> e;
    for (const char* q = lab[i]; *q; ++q) { e.push_back(c.ext.at(*q)); m[i].push_back(*q); }
    std::reverse(e.begin(), e.end()); std::reverse(m[i].begin(), m[i].end());   // cuTENSOR: first index fastest
    ok(cutensorCreateTensorDescriptor(H, &d[i], uint32_t(e.size()), e.data(), nullptr, CUTENSOR_R_64F, 256), "tensor descriptor");
  }
  if (s == CUTENSOR_STATUS_SUCCESS)
    ok(cutensorCreateContraction(H, &op, d[0], m[0].data(), CUTENSOR_OP_IDENTITY, d[1], m[1].data(), CUTENSOR_OP_IDENTITY, d[2],
                                 m[2].data(), CUTENSOR_OP_IDENTITY, d[2], m[2].data(), CUTENSOR_COMPUTE_DESC_64F), "contraction");
  if (s == CUTENSOR_STATUS_SUCCESS) ok(cutensorCreatePlanPreference(H, &pref, algo, jit), "preference");
  if (s == CUTENSOR_STATUS_SUCCESS && rank >= 0) {
    const int32_t kr = rank;
    ok(cutensorPlanPreferenceSetAttribute(H, pref, CUTENSOR_PLAN_PREFERENCE_KERNEL_RANK, &kr, sizeof kr), "kernel rank");
  }
  if (s == CUTENSOR_STATUS_SUCCESS) ok(cutensorEstimateWorkspaceSize(H, op, pref, wp, &r.ws), "workspace size");
  if (s == CUTENSOR_STATUS_SUCCESS) ok(cutensorCreatePlan(H, &r.p, op, pref, r.ws), "plan");
  r.plan_s = now() - t0;
  if (s != CUTENSOR_STATUS_SUCCESS) { r.err = std::string(where) + ": " + cutensorGetErrorString(s); r.p = nullptr; }
  for (auto x : d) if (x) cutensorDestroyTensorDescriptor(x);
  if (op) cutensorDestroyOperationDescriptor(op);
  if (pref) cutensorDestroyPlanPreference(pref);
  return r;
}

static void run_case(const Case& c, double seconds) {
  const Tensor A = tensor(c.a, c, 0), B = tensor(c.b, c, 1), C = tensor(c.c, c, 2);
  double flops = 2; for (auto& e : c.ext) flops *= double(e.second);
  double sum = 1;   // over the contracted labels, of g h
  for (auto& e : c.ext) {
    const bool ina = strchr(c.a, e.first), inb = strchr(c.b, e.first), inc = strchr(c.c, e.first);
    if (ina && inb && !inc) { int64_t s = 0; for (int64_t i = 0; i < e.second; ++i) s += digit(i, e.first) * digit(i, e.first + 256); sum *= double(s); }
  }
  size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
  const size_t need = size_t(A.n + B.n + C.n) * 8;
  printf("case,%s,%s,%s->%s,elements A %lld B %lld C %lld,bytes %.2f GB\n", c.name, c.a, c.b, c.c, (long long)A.n, (long long)B.n, (long long)C.n, need * 1e-9);
  if (need + (size_t(1) << 30) > fr) { printf("skip,%s,not enough memory (%.1f GB free)\n", c.name, fr * 1e-9); return; }
  double *a, *b, *x; unsigned long long* wrong;
  CK(cudaMalloc(&a, A.n * 8)); CK(cudaMalloc(&b, B.n * 8)); CK(cudaMalloc(&x, C.n * 8)); CK(cudaMalloc(&wrong, 8));

  struct V { std::string name; cutensorAlgo_t algo; int rank; cutensorJitMode_t jit; };
  std::vector<V> vs = {{"default", CUTENSOR_ALGO_DEFAULT, -1, CUTENSOR_JIT_MODE_NONE}, {"patient", CUTENSOR_ALGO_DEFAULT_PATIENT, -1, CUTENSOR_JIT_MODE_NONE},
                       {"default+jit", CUTENSOR_ALGO_DEFAULT, -1, CUTENSOR_JIT_MODE_DEFAULT}, {"gett+jit", CUTENSOR_ALGO_GETT, -1, CUTENSOR_JIT_MODE_DEFAULT},
                       {"tgett+jit", CUTENSOR_ALGO_TGETT, -1, CUTENSOR_JIT_MODE_DEFAULT}};
  vs.push_back({"gett", CUTENSOR_ALGO_GETT, -1, CUTENSOR_JIT_MODE_NONE});      // rank unset: the family's own choice
  vs.push_back({"tgett", CUTENSOR_ALGO_TGETT, -1, CUTENSOR_JIT_MODE_NONE});
  vs.push_back({"ttgt", CUTENSOR_ALGO_TTGT, -1, CUTENSOR_JIT_MODE_NONE});
  for (int r = 0; r < 3; ++r) {
    vs.push_back({"gett" + std::to_string(r), CUTENSOR_ALGO_GETT, r, CUTENSOR_JIT_MODE_NONE});
    vs.push_back({"tgett" + std::to_string(r), CUTENSOR_ALGO_TGETT, r, CUTENSOR_JIT_MODE_NONE});
    vs.push_back({"ttgt" + std::to_string(r), CUTENSOR_ALGO_TTGT, r, CUTENSOR_JIT_MODE_NONE});
  }
  for (const V& v : vs) {
    uint64_t last_ws = ~0ull;
    for (int w = 0; w < 2; ++w) {
      const char* wn = w ? "max" : "default";
      Plan P = make_plan(c, v.algo, v.rank, v.jit, w ? CUTENSOR_WORKSPACE_MAX : CUTENSOR_WORKSPACE_DEFAULT);
      if (!P.p) { printf("ct,%s,%s,%s,unavailable,%s\n", c.name, v.name.c_str(), wn, P.err.c_str()); fflush(stdout); continue; }
      if (w && P.ws == last_ws) { cutensorDestroyPlan(P.p); continue; }   // same workspace: the same plan again
      last_ws = P.ws;
      void* ws = nullptr;
      if (P.ws && cudaMalloc(&ws, P.ws) != cudaSuccess) {
        cudaGetLastError();                                   // clear it, or the next plan's check reports it
        printf("ct,%s,%s,%s,unavailable,workspace of %.2f GB does not fit\n", c.name, v.name.c_str(), wn, P.ws * 1e-9); fflush(stdout);
        cutensorDestroyPlan(P.p); continue;
      }
      const double one = 1, zero = 0; cutensorStatus_t st = CUTENSOR_STATUS_SUCCESS;
      auto f = [&] { const cutensorStatus_t s = cutensorContract(H, P.p, &one, a, b, &zero, x, x, ws, P.ws, 0); if (s != CUTENSOR_STATUS_SUCCESS) st = s; };
      k_fill<<<2048, 256>>>(a, A); k_fill<<<2048, 256>>>(b, B); CK(cudaGetLastError());
      CK(cudaMemset(x, 0xff, C.n * 8));
      f(); cudaError_t ce = cudaDeviceSynchronize();
      if (st != CUTENSOR_STATUS_SUCCESS || ce != cudaSuccess) {
        printf("ct,%s,%s,%s,failed,%s / %s\n", c.name, v.name.c_str(), wn, cutensorGetErrorString(st), cudaGetErrorString(ce)); fflush(stdout);
        if (ce != cudaSuccess) exit(5);                       // the context may be gone
      } else {
        CK(cudaMemset(wrong, 0, 8)); k_check<<<2048, 256>>>(x, C, sum, wrong); CK(cudaGetLastError());
        unsigned long long bad; CK(cudaMemcpy(&bad, wrong, 8, cudaMemcpyDeviceToHost));
        k_random<<<2048, 256>>>(a, A.n, 1); k_random<<<2048, 256>>>(b, B.n, 2); CK(cudaGetLastError());
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        float one_ms; CK(cudaEventRecord(e0)); f(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&one_ms, e0, e1));
        const int reps = std::max(1, std::min(300, int(seconds * 1e3 / 7 / one_ms)));
        for (int i = 0; i < reps; ++i) f();                   // reach the steady clock
        std::vector<double> t;
        for (int s = 0; s < 7; ++s) {
          CK(cudaEventRecord(e0)); for (int i = 0; i < reps; ++i) f(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
          float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); t.push_back(ms / reps);
        }
        std::sort(t.begin(), t.end()); CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        printf("ct,%s,%s,%s,%s,%.2f,%.4f,%.2f,%.4f,%.3f,%llu\n", c.name, v.name.c_str(), wn, st == CUTENSOR_STATUS_SUCCESS ? "ok" : "failed", flops / t[3] / 1e9, t[3],
               100 * (t[6] - t[0]) / t[3], P.ws * 1e-9, P.plan_s, bad);
        fflush(stdout);
      }
      if (ws) CK(cudaFree(ws));
      cutensorDestroyPlan(P.p);
    }
  }
  CK(cudaFree(a)); CK(cudaFree(b)); CK(cudaFree(x)); CK(cudaFree(wrong));
}

int main(int argc, char** argv) {
  const double seconds = argc > 1 ? atof(argv[1]) : 0.4;
  const char* only = argc > 2 ? argv[2] : "";
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  if (cutensorCreate(&H) != CUTENSOR_STATUS_SUCCESS) { fprintf(stderr, "cutensorCreate failed\n"); return 2; }
  printf("device,%s,cutensor=%zu\n", prop.name, cutensorGetVersion());
  printf("part,case,plan,workspace_pref,status,tflops,ms,spread_pct,workspace_gb,plan_s,wrong\n");
  const Case cs[] = {
      {"sq4096", "ik", "jk", "ij", {{'i', 4096}, {'j', 4096}, {'k', 4096}}},
      {"sq8192", "ik", "jk", "ij", {{'i', 8192}, {'j', 8192}, {'k', 8192}}},
      {"ring", "kjbc", "kiac", "abij", {{'i', 32}, {'j', 32}, {'k', 32}, {'a', 128}, {'b', 128}, {'c', 128}}},
      {"ring_s", "kjbc", "kiac", "abij", {{'i', 16}, {'j', 16}, {'k', 16}, {'a', 96}, {'b', 96}, {'c', 96}}},
      {"permout", "abk", "kcd", "cadb", {{'a', 64}, {'b', 64}, {'c', 64}, {'d', 64}, {'k', 4096}}},
      {"batchfast", "ikl", "kjl", "ijl", {{'i', 1024}, {'j', 1024}, {'k', 1024}, {'l', 16}}},
      {"batchslow", "lik", "ljk", "lij", {{'i', 1024}, {'j', 1024}, {'k', 1024}, {'l', 16}}},
      // A has 2.42e9 elements (over 2^31 = 2.147e9), 19.3 GB: a plain matrix, then one that must be permuted
      {"freebatch", "ijk", "jr", "irk", {{'i', 700}, {'j', 700}, {'k', 700}, {'r', 128}}},
      {"ord_cols", "ik", "bak", "iab", {{'i', 512}, {'a', 64}, {'b', 64}, {'k', 8192}}},
      {"big_mat", "ik", "jk", "ij", {{'i', 73728}, {'j', 512}, {'k', 32768}}},
      {"big_perm", "kaib", "jk", "abij", {{'k', 4096}, {'a', 96}, {'i', 64}, {'b', 96}, {'j', 64}}},
  };
  for (const Case& c : cs) if (!strncmp(c.name, only, strlen(only))) run_case(c, seconds);
  cutensorDestroy(H);
  return 0;
}
