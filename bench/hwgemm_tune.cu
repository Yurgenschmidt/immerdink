// hwgemm_tune: why is our CUTLASS FP64 GEMM slower than cuBLAS on Hopper? (issue #75)
//
// bench/hwgemm_gate.cu found 89-99 % of cuBLAS on single large matrices, with 4-stage 16x8x4 kernels and
// CUTLASS's default tile order. This program changes one setting at a time, on sm_90:
//   tile and warp tile, stages (shared-memory buffers), and the
//   swizzle width W (blocks are launched in strips W tiles wide, so neighbours in time share rows of A
//   and columns of B in L2; W = 1 is the old order).
// The cuBLAS kernel that cuTENSOR launches at 4096^3 and 8192^3 (stored nsys profiles) has tile 64x128, warps
// 2x2 (32x64), 3 stages, 16x8x8, 254 registers without local memory, 73728 bytes of shared memory, and a
// launch grid equal to the tile grid.
// Not covered: 16-byte loads of A and B. CUTLASS 2.x maps FP64 tiles to threads one element at a time
// (alignment 2 does not compile), so that needs a main loop of our own. Nor 16x8x8: CUTLASS 2.x compiles it for
// FP64 but computes wrong products (its iterators hand out the operands in the 16x8x4 arrangement), and with
// 32x64 warps it spills registers. The first H100 run (job 16781910) included those rows; ignore their rates.
//
// Each record also gives what is needed to name the limiter: blocks per SM, registers, shared memory, and
// the board's average power and SM clock during the timed calls. `bits` says whether C equals the first
// CUTLASS configuration (16x8x4, the ascending fma chain of IMD_DIRECT) bit for bit.
//
// All calls: C = A B, FP64, C column-major, B K-contiguous; layout TN: A K-contiguous, NN: A M-contiguous.
// The whole list runs `passes` times, every second pass in reverse order, so that drift shows up as a
// difference between passes. Output: CSV on stdout.
//
// Build: nvcc -O3 -std=c++17 -arch=sm_90 -I<cutlass>/include hwgemm_tune.cu -lcublas -ldl -o hwgemm_tune
// Run:   hwgemm_tune [passes = 2] [seconds per measurement = 0.6] [largest size = 8192]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>
#include <dlfcn.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "cuBLAS %d at %s:%d\n", (int)s_, __FILE__, __LINE__); exit(2); } } while (0)

// ---------------------------------------------------------------- NVML (dlopen: no header needed) --
struct Nvml {
  void* dev = nullptr;
  int (*energy)(void*, unsigned long long*) = nullptr;
  int (*clock)(void*, int, unsigned*) = nullptr;
  Nvml() {
    void* h = dlopen("libnvidia-ml.so.1", RTLD_NOW);
    if (!h) return;
    auto init = reinterpret_cast<int (*)()>(dlsym(h, "nvmlInit_v2"));
    auto by_bus = reinterpret_cast<int (*)(const char*, void**)>(dlsym(h, "nvmlDeviceGetHandleByPciBusId_v2"));
    char bus[32]; CK(cudaDeviceGetPCIBusId(bus, sizeof bus, 0));   // not index 0: a job may see one GPU of several
    if (!init || !by_bus || init() != 0 || by_bus(bus, &dev) != 0) { dev = nullptr; return; }
    energy = reinterpret_cast<int (*)(void*, unsigned long long*)>(dlsym(h, "nvmlDeviceGetTotalEnergyConsumption"));
    clock = reinterpret_cast<int (*)(void*, int, unsigned*)>(dlsym(h, "nvmlDeviceGetClockInfo"));
  }
  double mj() { unsigned long long e; return dev && energy && energy(dev, &e) == 0 ? double(e) : NAN; }
  double sm_mhz() { unsigned c; return dev && clock && clock(dev, 1, &c) == 0 ? double(c) : NAN; }
};
static Nvml* g_nvml;
static double g_seconds = 0.6;

struct Meas { double ms, spread_pct, watts, mhz; };
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Seven samples of back-to-back calls, together about g_seconds; median per call.
static Meas measure(const std::function<void()>& f) {
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  f(); CK(cudaDeviceSynchronize());
  float one; CK(cudaEventRecord(a)); f(); f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
  CK(cudaEventElapsedTime(&one, a, b)); one /= 2;
  const int reps = std::max(2, std::min(400, int(g_seconds * 1e3 / 7 / one)));
  for (int i = 0; i < reps; ++i) f();                              // reach the steady clock
  CK(cudaDeviceSynchronize());
  std::vector<double> t, clk;
  const double e0 = g_nvml->mj(), w0 = now();
  for (int s = 0; s < 7; ++s) {
    CK(cudaEventRecord(a)); for (int i = 0; i < reps; ++i) f(); CK(cudaEventRecord(b));
    clk.push_back(g_nvml->sm_mhz());                               // calls are queued: the GPU is busy now
    CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b)); t.push_back(ms / reps);
  }
  const double e1 = g_nvml->mj(), w1 = now();
  CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
  std::sort(t.begin(), t.end()); std::sort(clk.begin(), clk.end());
  return {t[3], 100 * (t[6] - t[0]) / t[3], (e1 - e0) * 1e-3 / (w1 - w0), clk[3]};
}

// ---------------------------------------------------------------------------- problems and kernels --
struct Problem { const char* name; int m, n, k; };
struct Buffers { double *A, *B, *C, *Ref; };

using RowM = cutlass::layout::RowMajor;
using ColM = cutlass::layout::ColumnMajor;
using Epi = cutlass::epilogue::thread::LinearCombination<double, 1, double, double>;

__global__ void fill(double* p, size_t n, unsigned seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    unsigned long long h = (unsigned long long)i + seed * 0x9E3779B97F4A7C15ull;      // splitmix64
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull; h = (h ^ (h >> 27)) * 0x94D049BB133111EBull; h ^= h >> 31;
    p[i] = __longlong_as_double((long long)((h >> 12) | 0x3FF0000000000000ull)) - 1.5;   // full 52-bit fractions
  }
}
__global__ void count_diff(const uint64_t* x, const uint64_t* y, size_t n, unsigned long long* out) {
  unsigned long long d = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) d += x[i] != y[i];
  if (d) atomicAdd(out, d);
}
static unsigned long long differing(const double* x, const double* y, size_t n) {
  static unsigned long long* d = nullptr;
  if (!d) CK(cudaMalloc(&d, 8));
  CK(cudaMemset(d, 0, 8));
  count_diff<<<1024, 256>>>((const uint64_t*)x, (const uint64_t*)y, n, d); CK(cudaGetLastError());
  unsigned long long h; CK(cudaMemcpy(&h, d, 8, cudaMemcpyDeviceToHost));
  return h;
}

static void print(int pass, const Problem& p, bool tn, const std::string& name, const Meas& r,
                  int occ, int regs, int smem, const char* bits) {
  printf("gemm,%d,%s,%s,%s,%.2f,%.4f,%.2f,%.0f,%.0f,%d,%d,%d,%s\n", pass, p.name, tn ? "TN" : "NN", name.c_str(),
         2.0 * p.m * p.n * p.k / r.ms / 1e9, r.ms, r.spread_pct, r.watts, r.mhz, occ, regs, smem, bits);
  fflush(stdout);
}

template <bool TN, int TM, int TNn, int WM, int WN, int IK, int ST, int W>
struct Cfg {
  using LA = typename std::conditional<TN, RowM, ColM>::type;
  using G = cutlass::gemm::device::Gemm<double, LA, double, ColM, double, ColM, double,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm90, cutlass::gemm::GemmShape<TM, TNn, 16>,
      cutlass::gemm::GemmShape<WM, WN, 16>, cutlass::gemm::GemmShape<16, 8, IK>, Epi,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<W>, ST>;
  // CUTLASS computes C^T = B^T A^T for a column-major C: the tile's M side then runs along n.
  static void run(int pass, const Problem& p, const Buffers& b, bool first) {
    char nm[96]; snprintf(nm, sizeof nm, "t%dx%d_w%dx%d_i16x8x%d_s%d_z%d", TM, TNn, WM, WN, IK, ST, W);
    const int lda = TN ? p.k : p.m;
    G op;
    typename G::Arguments args({p.m, p.n, p.k}, {b.A, lda}, {b.B, p.k}, {b.C, p.m}, {b.C, p.m}, {1.0, 0.0});
    if (op.initialize(args) != cutlass::Status::kSuccess) { printf("skip,%s,%s\n", p.name, nm); return; }
    auto f = [&] { if (op.run() != cutlass::Status::kSuccess) { fprintf(stderr, "run failed: %s %s\n", p.name, nm); exit(4); } };
    CK(cudaMemset(b.C, 0xff, size_t(p.m) * p.n * 8));
    const Meas r = measure(f); CK(cudaGetLastError());
    using K = typename G::UnderlyingOperator::GemmKernel;
    cudaFuncAttributes at; CK(cudaFuncGetAttributes(&at, cutlass::Kernel<K>));
    const int smem = int(sizeof(typename K::SharedStorage));
    int occ = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, cutlass::Kernel<K>, K::kThreadCount, smem));
    if (first) CK(cudaMemcpy(b.Ref, b.C, size_t(p.m) * p.n * 8, cudaMemcpyDeviceToDevice));
    const unsigned long long d = differing(b.C, b.Ref, size_t(p.m) * p.n);
    print(pass, p, TN, nm, r, occ, at.numRegs, smem, first ? "ref" : d ? "differ" : "same");
  }
};

using Fn = std::function<void(int, const Problem&, const Buffers&)>;
template <bool TN> static std::vector<Fn> configs() {
  std::vector<Fn> v;
#define ADD(...) v.push_back([](int s, const Problem& p, const Buffers& b) { Cfg<TN, __VA_ARGS__>::run(s, p, b, false); })
  // the tile order, per tile
  ADD(128, 128, 32, 64, 4, 4, 1); ADD(128, 128, 32, 64, 4, 4, 2); ADD(128, 128, 32, 64, 4, 4, 4); ADD(128, 128, 32, 64, 4, 4, 8);
  ADD(64, 128, 32, 64, 4, 4, 1);  ADD(64, 128, 32, 64, 4, 4, 4);  ADD(64, 128, 32, 64, 4, 4, 8);
  ADD(128, 64, 32, 64, 4, 4, 1);  ADD(128, 64, 32, 64, 4, 4, 8);
  ADD(64, 64, 32, 32, 4, 4, 1);   ADD(64, 64, 32, 32, 4, 4, 4);   ADD(64, 64, 32, 32, 4, 4, 8);
  // three stages (CUTLASS's own list), and a small tile for a small C
  ADD(128, 128, 32, 64, 4, 3, 8); ADD(64, 128, 32, 64, 4, 3, 8);  ADD(64, 64, 32, 32, 4, 3, 1);
  ADD(32, 32, 16, 16, 4, 4, 1);
#undef ADD
  return v;
}

template <bool TN> static void run_problem(cublasHandle_t h, const Problem& p, int passes) {
  static const std::vector<Fn> cfg = configs<TN>();
  const size_t na = size_t(p.m) * p.k, nb = size_t(p.k) * p.n, nc = size_t(p.m) * p.n;
  Buffers b;
  CK(cudaMalloc(&b.A, na * 8)); CK(cudaMalloc(&b.B, nb * 8)); CK(cudaMalloc(&b.C, nc * 8)); CK(cudaMalloc(&b.Ref, nc * 8));
  fill<<<1024, 256>>>(b.A, na, 1u); fill<<<1024, 256>>>(b.B, nb, 2u); CK(cudaGetLastError());
  // the reference bits: today's kernel, not counted as a pass
  Cfg<TN, 128, 128, 32, 64, 4, 4, 1>::run(0, p, b, true);
  const double one = 1.0, zero = 0.0;
  auto cublas = [&](int pass) {
    const Meas r = measure([&] { CB(cublasDgemm(h, TN ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, p.m, p.n, p.k, &one, b.A,
                                                TN ? p.k : p.m, b.B, p.k, &zero, b.C, p.m)); });
    print(pass, p, TN, "cublas", r, 0, 0, 0, differing(b.C, b.Ref, nc) ? "differ" : "same");
  };
  for (int s = 1; s <= passes; ++s) {
    cublas(s);
    for (size_t i = 0; i < cfg.size(); ++i) cfg[s % 2 ? i : cfg.size() - 1 - i](s, p, b);
    cublas(s);
  }
  CK(cudaFree(b.A)); CK(cudaFree(b.B)); CK(cudaFree(b.C)); CK(cudaFree(b.Ref));
}

int main(int argc, char** argv) {
  const int passes = argc > 1 ? atoi(argv[1]) : 2;
  if (argc > 2) g_seconds = atof(argv[2]);
  const int largest = argc > 3 ? atoi(argv[3]) : 8192;
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  if (prop.major != 9) { fprintf(stderr, "hwgemm_tune: sm_90 only (got sm_%d%d)\n", prop.major, prop.minor); return 3; }
  Nvml nv; g_nvml = &nv;
  cublasHandle_t h; CB(cublasCreate(&h)); int ver = 0; CB(cublasGetVersion(h, &ver));
  printf("device,%s,SMs=%d,cublas=%d,nvml=%d\n", prop.name, prop.multiProcessorCount, ver, nv.dev != nullptr);
  printf("part,pass,shape,layout,config,tflops,ms,spread_pct,watts,sm_mhz,blocks_per_sm,regs,smem_bytes,bits\n");
  // 1536: tile waves (144 tiles of 128x128 on 132 SMs); lowk: many tiles, short k
  const Problem ps[] = {{"sq8192", 8192, 8192, 8192}, {"sq4096", 4096, 4096, 4096}, {"sq3000", 3000, 3000, 3000}, {"sq2048", 2048, 2048, 2048},
                        {"sq1536", 1536, 1536, 1536}, {"sq1024", 1024, 1024, 1024}, {"lowk", 8192, 8192, 512},
                        {"smallc", 256, 256, 65536}};
  for (const auto& p : ps) {
    if (p.m > largest) continue;
    run_problem<true>(h, p, passes); run_problem<false>(h, p, passes);
  }
  CB(cublasDestroy(h));
  return 0;
}
