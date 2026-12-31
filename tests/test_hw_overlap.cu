// Overlapping launches of the native FP64 GEMM (IMD_HWGEMM, the 32x64 tile, compute capability 9.x).
//
// The library multiplies in tiles: one thread block computes one tile of C. For a small C it can let such a kernel start
// while the kernel before it in the stream still runs ("programmatic dependent launch", build switch IMD_K8_PDL). Three
// pieces make that work, and each can be wrong on its own:
//   the attribute  on a launch: this kernel may start before the previous one has ended;
//   the wait       in the kernel, before its first read of global memory: until the previous kernel has ended;
//   the trigger    in the kernel: from here on the next kernel may start.
// While a stream is being captured into a CUDA graph the library leaves the attribute out, so graphs keep ordinary edges.
//
// Every test runs a sequence without waiting on the host and compares all bits of all outputs with a reference: the same
// sequence with a wait on the host after every step, or DIRECT, the library's plain FP64 kernel, where one call launches
// several kernels. A test that cannot fail shows nothing, so there are two kinds of controls:
//   inside a normal run: sequences with a planted mistake of the caller (an event wait left out, ...) must give wrong bits;
//   --control <build>:   the library under test has a planted mistake, and the tests named for it must fail.
//     cand  (default) attribute and wait, no attribute in captures: everything must be right
//     base  the switch is off: as cand, but nothing overlaps, so the control of E5d is only recorded
//     pd1   the attribute also in captures: the edge checks of G1, G3, G4 must fail
//     pdx   as pd1, and the kernel does not wait: E1, E2a, E2b, E2c, E3c, E4b must fail
//     pw    as cand, but the pack kernels have the attribute and do not wait: E3a, E3b must fail
//   In a control run the other tests are only recorded (NOTE).
// A planted mistake shows only if the later work starts within a short time. A busy host can miss it, so a control that
// did not go wrong is tried again, up to kTries times.
//
// Usage: test_hw_overlap [--control cand|base|pd1|pdx|pw] [names]    E2 selects E2a, E2b, E2c; no name: all tests
// Exit code: 0 pass, 1 fail, 2 wrong usage (also: none of the chosen tests must fail on the chosen build, so the run would
// check nothing), 77 the card is not compute capability 9.x.
// The library must have its test hooks (IMMERDINK_BUILD_TESTS). This file needs -arch=sm_90 and, like the library, the
// shared CUDA runtime (-cudart=shared): with a second runtime an expected error could not be cleared for the library. With
// LD_PRELOAD of libimd_alloc_shim.so the kernels of a call are counted too.
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "immerdink/immerdink.h"

extern "C" int imd_test_plan_hw_tile(imd_plan_t plan, int32_t* tile);
extern "C" int imd_test_plan_hw_route(imd_plan_t plan, int32_t* route);

extern __shared__ double overlap_test_smem[];  // k_smem's, sized at its launch

namespace {

// ---- Errors: a failed call ends the test, not the program ----------------------------------------------------------

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};
[[noreturn]] void fail(const std::string& what, int line) { throw Error("line " + std::to_string(line) + ": " + what); }
void check(cudaError_t e, const char* what, int line) {
  if (e == cudaSuccess) return;
  cudaGetLastError();  // clears it: the library looks at the last error after its launches
  fail(std::string(what) + ": " + cudaGetErrorName(e), line);
}
#define CK(x) check((x), #x, __LINE__)
#define REQUIRE(x)                             \
  do {                                         \
    if (!(x)) fail("not true: " #x, __LINE__); \
  } while (0)

enum class Control { cand, base, pd1, pdx, pw };
Control g_control = Control::cand;
imd_handle_t g_handle = nullptr;
int g_sms = 0;

double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

// ---- Kernels of this file ------------------------------------------------------------------------------------------

__device__ __forceinline__ void grid_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
}
__device__ __forceinline__ void grid_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Random numbers in [-0.5, 0.5) with full 52-bit fractions, a function of the element's index and the seed.
__host__ __device__ inline double value(int64_t i, unsigned long long seed) {
  unsigned long long h = static_cast<unsigned long long>(i) + seed * 0x9E3779B97F4A7C15ull;
  h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
  h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
  h ^= h >> 31;
  union {
    unsigned long long u;
    double d;
  } v;
  v.u = (h >> 12) | 0x3FF0000000000000ull;
  return v.d - 1.5;
}

__global__ void k_fill(double* dst, int64_t n, unsigned long long seed) {
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < n; i += int64_t{gridDim.x} * blockDim.x)
    dst[i] = value(i, seed);
}
// Spins, then writes. TRIGGER: lets the next kernel start before the spin.
template <bool TRIGGER>
__global__ void k_slow(double* dst, int64_t n, unsigned long long seed, long long clocks) {
  if (TRIGGER) grid_trigger();
  const long long t = clock64();
  while (clock64() - t < clocks) {
  }
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < n; i += int64_t{gridDim.x} * blockDim.x)
    dst[i] = value(i, seed);
}
template <bool WAIT>
__global__ void k_copy(double* dst, const double* src, int64_t n) {
  if (WAIT) grid_wait();
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < n; i += int64_t{gridDim.x} * blockDim.x)
    dst[i] = src[i];
}
// Very short, touches only its own scratch memory.
template <bool WAIT>
__global__ void k_short(double* scratch) {
  if (WAIT) grid_wait();
  if (threadIdx.x == 0) scratch[blockIdx.x] = 1.0;
}
// Fills 100 KB of shared memory, reads it back through another thread, counts what is wrong.
constexpr int kBigSmem = 102400;
__global__ void k_smem(double* errors, int salt) {
  constexpr int n = kBigSmem / 8;
  for (int i = threadIdx.x; i < n; i += blockDim.x) overlap_test_smem[i] = double(salt) + i + n * double(blockIdx.x);
  __syncthreads();
  int bad = 0;
  for (int i = (threadIdx.x + 1) % blockDim.x; i < n; i += blockDim.x)
    bad += overlap_test_smem[i] != double(salt) + i + n * double(blockIdx.x);
  if (bad) atomicAdd(errors, double(bad));
}

// overlap: launched with the attribute
template <class... E, class... X>
void go(void (*kernel)(E...), int grid, cudaStream_t s, bool overlap, int smem, X... x) {
  cudaLaunchAttribute at{};
  at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t c{};
  c.gridDim = dim3(grid), c.blockDim = dim3(256), c.dynamicSmemBytes = smem, c.stream = s;
  c.attrs = overlap ? &at : nullptr, c.numAttrs = overlap ? 1 : 0;
  CK(cudaLaunchKernelEx(&c, kernel, x...));
}
void fill(double* p, int64_t n, unsigned long long seed, cudaStream_t s) {
  go(k_fill, static_cast<int>(std::min<int64_t>(2048, (n + 255) / 256)), s, false, 0, p, n, seed);
}
constexpr long long kClocksPerUs = 2000;  // a little above the highest clock: at least the time asked for
constexpr int kSlowUs = 500;
template <bool TRIGGER>
void slow(double* p, int64_t n, unsigned long long seed, cudaStream_t s, int us = kSlowUs) {
  go(k_slow<TRIGGER>, 8, s, false, 0, p, n, seed, us * kClocksPerUs);
}
template <bool WAIT>
void copy(double* dst, const double* src, int64_t n, cudaStream_t s, bool overlap) {
  go(k_copy<WAIT>, 8, s, overlap, 0, dst, src, n);
}

// CUDA loads a kernel at its first launch by default. That takes time and may wait for running work, so in a test it could
// hide the overlap. This launches every kernel of this file once before the tests. (The library's kernels are loaded by the
// references or by the first of several calls.)
void load_kernels() {
  CK(cudaFuncSetAttribute(k_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, kBigSmem));
  double* p = nullptr;
  CK(cudaMalloc(&p, 2 * 256 * 8));  // freed at the end of the program if a launch fails
  double* const q = p + 256;
  const cudaStream_t s = nullptr;
  fill(p, 256, 1, s);
  slow<false>(p, 256, 1, s, 0), slow<true>(p, 256, 1, s, 0);
  copy<false>(q, p, 256, s, false), copy<true>(q, p, 256, s, true);
  go(k_short<false>, 8, s, false, 0, q), go(k_short<true>, 8, s, true, 0, q);
  go(k_smem, 1, s, false, kBigSmem, p, 0);
  CK(cudaDeviceSynchronize());
  CK(cudaFree(p));
}

// ---- Memory, streams, events, graphs -------------------------------------------------------------------------------

struct Dev {  // device memory, in doubles
  double* p = nullptr;
  int64_t n = 0;
  explicit Dev(int64_t count) : n(count) { CK(cudaMalloc(&p, count * 8)); }
  Dev(Dev&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  ~Dev() {
    if (p == nullptr) return;
    cudaDeviceSynchronize();
    cudaFree(p);
  }
  void set(unsigned long long seed, cudaStream_t s) { fill(p, n, seed, s); }
};
struct Pinned {  // page-locked host memory
  double* p = nullptr;
  int64_t n = 0;
  explicit Pinned(int64_t count) : n(count) { CK(cudaMallocHost(&p, count * 8)); }
  Pinned(const Pinned&) = delete;
  Pinned& operator=(const Pinned&) = delete;
  ~Pinned() {
    cudaDeviceSynchronize();
    cudaFreeHost(p);
  }
  void set(unsigned long long seed) {
    for (int64_t i = 0; i < n; ++i) p[i] = value(i, seed);
  }
};
struct Stream {
  cudaStream_t s = nullptr;
  Stream() { CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  ~Stream() { cudaStreamDestroy(s); }
  operator cudaStream_t() const { return s; }
};
struct Event {
  cudaEvent_t e = nullptr;
  Event() { CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  ~Event() { cudaEventDestroy(e); }
  void record(cudaStream_t s) { CK(cudaEventRecord(e, s)); }
  void wait(cudaStream_t s) { CK(cudaStreamWaitEvent(s, e, 0)); }  // s waits, not the host
};
void sync(cudaStream_t s) { CK(cudaStreamSynchronize(s)); }

using Host = std::vector<double>;
Host take(std::initializer_list<const Dev*> bufs) {  // after a sync of the streams that write them
  Host h;
  for (const Dev* d : bufs) {
    const size_t at = h.size();
    h.resize(at + d->n);
    CK(cudaMemcpy(h.data() + at, d->p, d->n * 8, cudaMemcpyDeviceToHost));
  }
  return h;
}
size_t diff(const double* a, const double* b, size_t n) {
  size_t d = 0;
  for (size_t i = 0; i < n; ++i) d += std::memcmp(a + i, b + i, 8) != 0;
  return d;
}
size_t diff(const Host& a, const Host& b) {
  REQUIRE(a.size() == b.size());
  return diff(a.data(), b.data(), a.size());
}
// A reference full of zeros, infinities or NaN would hide mistakes.
Host checked(Host h) {
  double most = 0;
  for (const double v : h) {
    if (!std::isfinite(v)) fail("the reference holds an infinity or NaN", __LINE__);
    most = std::max(most, std::abs(v));
  }
  if (!(most > 1e-200 && most < 1e200)) fail("the reference is out of range: " + std::to_string(most), __LINE__);
  return h;
}

struct Graph {
  cudaGraph_t g = nullptr;
  cudaGraphExec_t x = nullptr;
  Graph() = default;
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;
  ~Graph() {
    if (x) cudaGraphExecDestroy(x);
    if (g) cudaGraphDestroy(g);
  }
  void launch(cudaStream_t s) { CK(cudaGraphLaunch(x, s)); }
};
// Records what f launches on s (and on streams that wait for s) into a graph. Global mode: an allocation or a
// synchronization inside f is an error. A failure in f ends the capture, else later allocations would fail as well.
void capture(cudaStream_t s, Graph& g, const std::function<void()>& f) {
  CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
  try {
    f();
  } catch (...) {
    cudaGraph_t t = nullptr;
    cudaStreamEndCapture(s, &t);
    if (t) cudaGraphDestroy(t);
    cudaGetLastError();
    throw;
  }
  CK(cudaStreamEndCapture(s, &g.g));
  REQUIRE(g.g != nullptr);
  CK(cudaGraphInstantiate(&g.x, g.g, 0));
}

// The edges of a graph. Plain: all of them mean "after the end of the node before"; a query without room for edge data
// then works, and it is an error (cudaErrorLossyQuery) as soon as one edge says something else.
struct Look {
  cudaError_t blind = cudaSuccess;  // of the query without edge data
  size_t edges = 0, special = 0;    // special: edges with non-zero data
  int kernels = 0;
  bool plain() const { return blind == cudaSuccess && special == 0; }
};
Look look(const Graph& g) {
  constexpr size_t kRoom = 1024;
  Look l;
  std::vector<cudaGraphNode_t> from(kRoom), to(kRoom), nodes(kRoom);
  std::vector<cudaGraphEdgeData> data(kRoom);
  size_t n = kRoom;
  l.blind = cudaGraphGetEdges(g.g, from.data(), to.data(), nullptr, &n);
  cudaGetLastError();
  n = kRoom;
  CK(cudaGraphGetEdges(g.g, from.data(), to.data(), data.data(), &n));
  REQUIRE(n < kRoom);
  l.edges = n;
  const cudaGraphEdgeData zero{};
  for (size_t i = 0; i < n; ++i) l.special += std::memcmp(&data[i], &zero, sizeof zero) != 0;
  n = kRoom;
  CK(cudaGraphGetNodes(g.g, nodes.data(), &n));
  REQUIRE(n < kRoom);
  for (size_t i = 0; i < n; ++i) {
    cudaGraphNodeType t;
    CK(cudaGraphNodeGetType(nodes[i], &t));
    l.kernels += t == cudaGraphNodeTypeKernel;
  }
  return l;
}
std::string text(const Look& l) {
  return std::to_string(l.kernels) + " kernels, " + std::to_string(l.edges) + " edges, " + std::to_string(l.special) +
         " special" + (l.blind == cudaSuccess ? "" : std::string(", ") + cudaGetErrorName(l.blind));
}

// ---- Contractions --------------------------------------------------------------------------------------------------

struct View {
  std::vector<int64_t> extent, stride;
  std::vector<int32_t> label;
  imd_tensor_t t() const {
    return {static_cast<int32_t>(extent.size()), extent.data(), stride.data(), label.data()};
  }
};
struct Plan {
  imd_plan_t h = nullptr;
  size_t ws = 0;       // workspace bytes
  bool affine = true;  // plain matrices: no packs, and no index tables anywhere
  // An HWGEMM plan must run the 32x64 tile, chosen by the library's own rule; DIRECT has no tile.
  Plan(const View& A, const View& B, const View& C, int mode, int vec, int64_t slab, bool is_affine) : affine(is_affine) {
    const imd_tensor_t a = A.t(), b = B.t(), c = C.t();
    imd_options_t o{};
    o.struct_size = sizeof o, o.num_moduli = 14, o.rounding = IMD_RN, o.mode = mode, o.vec_mode = vec, o.k_slab = slab;
    imd_status_t st = imd_workspace_size(&a, &b, &c, &o, &ws);
    if (st == IMD_STATUS_SUCCESS) st = imd_plan_create(g_handle, &a, &b, &c, &o, &h);
    if (st != IMD_STATUS_SUCCESS) fail(std::string("no plan: ") + imd_status_string(st), __LINE__);
    if (mode != IMD_HWGEMM) return;
    int32_t tile = -9, route = -9;
    const bool asked = imd_test_plan_hw_tile(h, &tile) == 0 && imd_test_plan_hw_route(h, &route) == 0;
    if (asked && tile == 4 && route == (affine ? 1 : 0) && (ws == 0) == affine) return;
    imd_plan_destroy(h);  // no destructor runs after a throw in a constructor
    fail("the plan runs tile " + std::to_string(tile) + " (want 4), route " + std::to_string(route) + ", workspace " +
             std::to_string(ws), __LINE__);
  }
  Plan(const Plan&) = delete;
  Plan& operator=(const Plan&) = delete;
  ~Plan() { imd_plan_destroy(h); }
};
void run(const Plan& p, double alpha, const double* A, const double* B, double beta, double* C, cudaStream_t s,
         const Dev* ws = nullptr) {
  REQUIRE(p.ws == 0 || (ws != nullptr && static_cast<size_t>(ws->n) * 8 >= p.ws));
  const imd_status_t st = imd_contract(p.h, alpha, A, B, beta, C, p.ws ? ws->p : nullptr, p.ws, s);
  if (st != IMD_STATUS_SUCCESS)
    fail(std::string("imd_contract: ") + imd_status_string(st) + " (" + cudaGetErrorName(cudaGetLastError()) + ")", __LINE__);
}
Dev workspace(size_t bytes) { return Dev(static_cast<int64_t>(bytes / 8 + 32)); }

// Kernel launches so far, from the preloaded shim; -1 without it.
int64_t launches() {
  static const auto count = reinterpret_cast<int64_t (*)()>(dlsym(RTLD_DEFAULT, "imd_shim_launch_count"));
  return count ? count() : -1;
}

// The four ways to store the operands: bit 0 of `la` for A, bit 1 for B: 0 the contracted index is contiguous, 1 the
// rows are. The kernel copies differently and has another number of registers in each.
constexpr int kLayouts = 4;
const char* const kLayoutName[kLayouts] = {"A k-fast B k-fast", "A row-fast B k-fast", "A k-fast B row-fast",
                                           "A row-fast B row-fast"};
// C[i][j] = sum_k A(i, k) B(j, k), all n x n x k. k_stored: the K extent in memory when the plan covers a part of it.
Plan gemm(int64_t n, int64_t k, int la, int64_t slab = 0, int mode = IMD_HWGEMM, int64_t k_stored = 0) {
  if (k_stored == 0) k_stored = k;
  const auto op = [&](int32_t row, bool row_fast) {
    return View{{n, k}, {row_fast ? 1 : k_stored, row_fast ? n : 1}, {row, 'k'}};
  };
  return Plan(op('i', la & 1), op('j', la & 2), {{n, n}, {n, 1}, {'i', 'j'}}, mode, IMD_VEC_GENERATE, slab, true);
}

// A contraction that needs a pack of both operands: C[i, j] = sum A[i, k1, k2] B[k1, k2, j], 256 x 256 x (64 x 64). Gaps
// between the modes keep k1 and k2 apart in both, C is scattered. Slabs of 2048 in K: kernels index tables (only with
// IMD_VEC_GENERATE), then twice pack A, pack B, GEMM.
constexpr int64_t kA1 = 259, kA2 = 16581, kB2 = 67, kBj = 4291;
constexpr int64_t kPackA = 255 + 63 * kA1 + 63 * kA2 + 1, kPackB = 63 + 63 * kB2 + 255 * kBj + 1;
constexpr int64_t pack_c(int64_t si, int64_t sj) { return 255 * si + 255 * sj + 1; }
constexpr int kPackLaunches = 6;  // and one more for the tables
Plan packed(int64_t si, int64_t sj, int mode, int vec) {  // DIRECT: one slab (half of k2), for the reference
  const int64_t k2 = mode == IMD_DIRECT ? 32 : 64;
  return Plan({{256, 64, k2}, {1, kA1, kA2}, {'i', 'k', 'q'}}, {{64, k2, 256}, {1, kB2, kBj}, {'k', 'q', 'j'}},
              {{256, 256}, {si, sj}, {'i', 'j'}}, mode, vec, mode == IMD_DIRECT ? 0 : 2048, false);
}
constexpr double kAlpha = 0.125;
// The reference of a packed call. Not the same plan with waits on the host: they do not reach between its own kernels.
void packed_direct(const Plan& half, const double* A, const double* B, double* C, cudaStream_t s, const Dev& ws) {
  run(half, kAlpha, A, B, 0.0, C, s, &ws), sync(s);
  run(half, kAlpha, A + 32 * kA2, B + 32 * kB2, 1.0, C, s, &ws), sync(s);
}
// Where the index tables of a packed plan live: in the workspace, written by the call, or in the plan, complete before the
// first call. The pack kernels of the build "pw" do not wait, so with tables in the workspace they could read half-written
// ones, and with them any address. That build therefore gets plans with their own tables only.
// (The other builds are safe: between the table kernel and the GEMM there are always two ordinary launches.)
std::vector<int> table_modes() {
  if (g_control == Control::pw) return {IMD_VEC_RESIDENT};
  return {IMD_VEC_GENERATE, IMD_VEC_RESIDENT};
}

// ---- Results -------------------------------------------------------------------------------------------------------

struct Result {
  size_t wrong = 0;      // elements that differ from the reference
  bool good = true;      // no wrong element, and every control inside the test failed as it must
  bool planted = false;  // the failure that the design expects of the build named by --control was seen
  std::string note;
  void add(const std::string& s) { note += (note.empty() ? "" : "; ") + s; }
  void bits(size_t w) {
    wrong += w;
    if (w) good = false;
  }
  void need(bool ok, const std::string& what) {
    if (!ok) good = false, add("NOT TRUE: " + what);
  }
  void control(size_t w, const std::string& what) {  // a planted mistake: w wrong elements, must not be 0
    add("control " + what + ": " + std::to_string(w) + " wrong");
    if (w == 0) good = false, add("THE CONTROL DID NOT FAIL");
  }
};

enum Seed : unsigned long long { kD = 1, kD2, kLongA, kLongB, kX0, kX1, kX2, kOld, kNew, kJunk, kGap, kSeries = 1000 };
constexpr int64_t kN = 256, kNN = kN * kN;  // the short call S: 256 x 256 x 256, 32 tiles
constexpr int64_t kLongK = 8192;            // the long call L: the same C, about 90 us
constexpr int kRounds = 5;
constexpr int kTries = 20;

// For controls: repeats a round with a planted mistake until it gives wrong elements, at most kTries times.
template <class F>
size_t until_wrong(const F& round) {
  size_t wrong = 0;
  for (int i = 0; i < kTries && wrong == 0; ++i) wrong = round();
  return wrong;
}

// ---- E: calls on ordinary streams ----------------------------------------------------------------------------------

// E1: a chain of calls, each reads what the one before wrote, as its A or its B in turn. Returns us per call.
constexpr int kChain = 200;
double chain(const Plan& p, Dev (&x)[3], const Dev& d, double alpha, double beta, cudaStream_t s, bool wait_each) {
  for (int i = 0; i < 3; ++i) x[i].set(kX0 + i, s);
  sync(s);
  const double t = now();
  for (int i = 0; i < kChain; ++i) {
    const double* in = x[i % 3].p;
    run(p, alpha, i % 2 ? d.p : in, i % 2 ? in : d.p, beta, x[(i + 1) % 3].p, s);
    if (wait_each) sync(s);
  }
  sync(s);
  return (now() - t) * 1e6 / kChain;
}
Result e1() {
  Result r;
  const Stream own;
  const cudaStream_t streams[2] = {nullptr, own};
  int quiet = 0;  // rows of the short shape without a wrong element
  for (const int64_t n : {int64_t{256}, int64_t{512}, int64_t{499}}) {
    if (n > 256 && g_sms < 128) {  // 128 tiles: on a smaller card the library takes another tile
      r.add("no " + std::to_string(n) + "^3 on this card");
      continue;
    }
    Dev x[3] = {Dev(n * n), Dev(n * n), Dev(n * n)}, d(n * n);
    d.set(kD, nullptr);
    for (int la = 0; la < kLayouts; ++la) {
      const Plan p = gemm(n, n, la);
      for (const double beta : {0.0, 1.0}) {
        const double alpha = beta == 0.0 ? kAlpha : 1.0 / 32;  // keeps the numbers in range over the chain
        chain(p, x, d, alpha, beta, nullptr, true);
        const Host ref = checked(take({&x[0], &x[1], &x[2]}));
        std::vector<double> us[3];
        size_t wrong[3] = {0, 0, 0};
        for (int rep = 0; rep < kRounds; ++rep)
          for (int w = 0; w < 3; ++w) {  // free on the default stream, free on our own, with waits
            us[w].push_back(chain(p, x, d, alpha, beta, streams[w % 2], w == 2));
            wrong[w] += diff(take({&x[0], &x[1], &x[2]}), ref);
          }
        for (auto& v : us) std::sort(v.begin(), v.end());
        std::printf("E1 row %lldx%lldx%lld %-21s beta %g: wrong %zu (default stream) %zu (own stream) %zu (synchronized); "
                    "us per call: free %.2f (default) %.2f (own), synchronized %.2f\n",
                    (long long)n, (long long)n, (long long)n, kLayoutName[la], beta, wrong[0], wrong[1], wrong[2],
                    us[0][kRounds / 2], us[1][kRounds / 2], us[2][kRounds / 2]);
        r.bits(wrong[0] + wrong[1] + wrong[2]);
        if (n == 256) quiet += (wrong[0] == 0) + (wrong[1] == 0);
      }
    }
  }
  r.planted = quiet == 0;
  return r;
}

// E2: the long call L, then the short call S, which could finish long before L does. 32 tiles leave SMs idle, so S can
// start early in all four layouts. a: S reads L's C, b: S overwrites the end of L's A, c: S adds to L's C.
Result e2(char what) {
  Result r;
  const Stream s;
  Dev a(kN * kLongK), b(kN * kLongK), d(kNN), d2(kNN), x(kNN), y(kNN);
  b.set(kLongB, s), d.set(kD, s), d2.set(kD2, s);
  double* const tail = a.p + (kLongK - kN) * kN;  // the last 256 columns of an A with contiguous rows
  int quiet = 0;
  for (int la = 0; la < kLayouts; ++la) {
    const Plan L = gemm(kN, kLongK, what == 'b' ? la | 1 : la), S = gemm(kN, kN, la);
    const auto sequence = [&](bool wait_each) {
      a.set(kLongA, s), x.set(kOld, s), y.set(kJunk, s), sync(s);
      run(L, kAlpha, a.p, b.p, 0.0, x.p, s);
      if (wait_each) sync(s);
      if (what == 'a') run(S, kAlpha, x.p, x.p, 0.0, y.p, s);
      if (what == 'b') run(S, kAlpha, d.p, d2.p, 0.0, tail, s);
      if (what == 'c') run(S, kAlpha, d.p, d2.p, 1.0, x.p, s);
      sync(s);
      if (what == 'b') CK(cudaMemcpy(y.p, tail, kNN * 8, cudaMemcpyDeviceToDevice)), CK(cudaDeviceSynchronize());
      return take({&x, &y});
    };
    const Host ref = checked(sequence(true));
    size_t wrong = 0;
    for (int i = 0; i < kRounds; ++i) wrong += diff(sequence(false), ref);
    r.bits(wrong);
    if (wrong) r.add(std::string(kLayoutName[la]) + ": " + std::to_string(wrong));
    quiet += wrong == 0;
  }
  r.planted = quiet == 0;
  return r;
}
Result e2a() { return e2('a'); }
Result e2b() { return e2('b'); }
Result e2c() { return e2('c'); }

// E3a, E3b: calls that pack both operands into one workspace, again and again, each with its own A and B.
// E3a: one plan; ordinary kernels write the new A and B between the calls.
// E3b: two plans in turn, whose index tables differ. All A and B are ready before the first call and nothing is launched
// between the calls, so the first kernel of a call directly follows the GEMM of the call before, which reads the tables
// and packs that this kernel overwrites. A slow kernel in front lets the calls queue up.
Result e3_packs(bool two_plans) {
  constexpr int kCalls = 20;
  const int64_t si[2] = {600, 1300}, sj[2] = {2, 5};
  Result r;
  const Stream s;
  Dev scratch(kNN);
  std::vector<Dev> a, b, c;
  for (int i = 0; i < (two_plans ? kCalls : 1); ++i) a.emplace_back(kPackA), b.emplace_back(kPackB);
  for (int i = 0; i < kCalls; ++i) c.emplace_back(pack_c(si[two_plans ? i % 2 : 0], sj[two_plans ? i % 2 : 0]));
  std::vector<Host> ref;
  const auto at = [&](int i) { return two_plans ? i : 0; };  // which A and B call i reads
  const auto inputs = [&](int i) { a[at(i)].set(kSeries + 2 * i, s), b[at(i)].set(kSeries + 2 * i + 1, s); };
  {
    const Plan h0 = packed(si[0], sj[0], IMD_DIRECT, IMD_VEC_GENERATE), h1 = packed(si[1], sj[1], IMD_DIRECT, IMD_VEC_GENERATE);
    const Dev ws = workspace(std::max(h0.ws, h1.ws));
    for (int i = 0; i < kCalls; ++i) {
      c[i].set(kGap, s), inputs(i), sync(s);
      packed_direct(two_plans && i % 2 ? h1 : h0, a[at(i)].p, b[at(i)].p, c[i].p, s, ws);
      ref.push_back(checked(take({&c[i]})));
    }
  }
  for (const int vec : table_modes()) {
    const Plan p0 = packed(si[0], sj[0], IMD_HWGEMM, vec), p1 = packed(si[1], sj[1], IMD_HWGEMM, vec);
    const Dev ws = workspace(std::max(p0.ws, p1.ws));
    const int want = kPackLaunches + (vec == IMD_VEC_GENERATE ? 1 : 0);
    for (Dev& x : c) x.set(kGap, s);
    sync(s);
    bool counted = true;
    if (two_plans) slow<false>(scratch.p, scratch.n, kJunk, s);
    for (int i = 0; i < kCalls; ++i) {
      if (!two_plans) inputs(i);  // E3b still has them from the references
      const int64_t before = launches();
      run(two_plans && i % 2 ? p1 : p0, kAlpha, a[at(i)].p, b[at(i)].p, 0.0, c[i].p, s, &ws);
      if (before >= 0) counted = counted && launches() - before == want;
    }
    sync(s);
    size_t wrong = 0;
    for (int i = 0; i < kCalls; ++i) wrong += diff(take({&c[i]}), ref[i]);
    r.bits(wrong);
    r.need(counted, "launches per call = " + std::to_string(want));
    r.add(std::string(vec == IMD_VEC_GENERATE ? "tables in the workspace: " : "tables in the plan: ") + std::to_string(wrong) + " wrong");
    if (vec == IMD_VEC_RESIDENT) r.planted = wrong > 0;
  }
  r.add(launches() < 0 ? "launches not counted (no shim)" : "launches counted");
  return r;
}
Result e3a() { return e3_packs(false); }
Result e3b() { return e3_packs(true); }

// E3c: one call that cuts K into eight slabs: eight GEMMs directly behind each other, seven of them add to C. The
// reference is a chain of DIRECT calls. Equally long GEMMs could keep their order by luck, also without the wait, so the
// first shape ends with a short slab (32 of 1024). A slow kernel in front lets all eight queue up.
Result e3c() {
  Result r;
  const Stream s;
  Dev scratch(kNN);
  int quiet = 0;
  struct Shape {
    int64_t n, k, slab;
  };
  for (const Shape h : {Shape{256, 7 * 1024 + 32, 1024}, Shape{512, 2048, 256}}) {
    if (h.n > 256 && g_sms < 128) {  // as in E1
      r.add("no 512x512 on this card");
      continue;
    }
    Dev a(h.n * h.k), b(h.n * h.k), c(h.n * h.n);
    a.set(kLongA, s), b.set(kLongB, s);
    for (int la = 0; la < kLayouts; ++la) {
      const int64_t last = h.k % h.slab == 0 ? h.slab : h.k % h.slab;
      Host ref;
      {
        const Plan full = gemm(h.n, h.slab, la, 0, IMD_DIRECT, h.k), rest = gemm(h.n, last, la, 0, IMD_DIRECT, h.k);
        const Dev ws = workspace(std::max(full.ws, rest.ws));
        c.set(kJunk, s);
        for (int64_t k0 = 0; k0 < h.k; k0 += h.slab) {
          run(h.k - k0 < h.slab ? rest : full, kAlpha, a.p + k0 * (la & 1 ? h.n : 1), b.p + k0 * (la & 2 ? h.n : 1),
              k0 == 0 ? 0.0 : 1.0, c.p, s, &ws);
          sync(s);
        }
        ref = checked(take({&c}));
      }
      const Plan p = gemm(h.n, h.k, la, h.slab);
      size_t wrong = 0;
      for (int i = 0; i < kRounds; ++i) {
        c.set(kJunk, s), slow<false>(scratch.p, scratch.n, kJunk, s);
        const int64_t before = launches();
        run(p, kAlpha, a.p, b.p, 0.0, c.p, s);
        r.need(before < 0 || launches() - before == 8, "8 launches");
        sync(s);
        wrong += diff(take({&c}), ref);
      }
      r.bits(wrong);
      if (wrong) r.add(std::to_string(h.n) + "^2 " + kLayoutName[la] + ": " + std::to_string(wrong));
      if (h.n == 256) quiet += wrong == 0;
    }
  }
  r.planted = quiet == 0;
  return r;
}

// E4: something else writes A, then S reads it. `before` writes kNew into A, which held kOld; S runs on `at`.
struct Reader {
  Plan S;
  Dev d, c;
  Host ref;
  Reader(int la, double* A, cudaStream_t s) : S(gemm(kN, kN, la)), d(kNN), c(kNN) {
    d.set(kD, s), fill(A, kNN, kNew, s), sync(s);
    run(S, kAlpha, A, d.p, 0.0, c.p, s), sync(s);
    ref = checked(take({&c}));
  }
  void reset(double* A, cudaStream_t s) { fill(A, kNN, kOld, s), c.set(kJunk, s), sync(s); }
  size_t after(double* A, const std::function<void(cudaStream_t)>& before, cudaStream_t s, cudaStream_t at) {
    reset(A, s);
    before(s);
    run(S, kAlpha, A, d.p, 0.0, c.p, at);
    sync(s), sync(at);
    return diff(take({&c}), ref);
  }
};
Result e4_simple(double* A, const std::function<void(cudaStream_t)>& before) {
  Result r;
  const Stream s, s2;
  Reader x(0, A, s);
  size_t wrong = 0;
  for (int i = 0; i < kRounds; ++i) wrong += x.after(A, before, s, s);
  r.bits(wrong);
  r.control(until_wrong([&] { return x.after(A, before, s, s2); }), "S on another stream without an event");
  return r;
}
Result e4a() {  // a slow ordinary kernel
  Dev a(kNN);
  return e4_simple(a.p, [&](cudaStream_t s) { slow<false>(a.p, kNN, kNew, s); });
}
Result e4b() {  // a kernel that triggers first, then spins, then writes A: S does start early and depends on its wait
  Result r;
  const Stream s;
  Dev a(kNN), y(kNN);
  int quiet = 0;
  for (int la = 0; la < kLayouts; ++la) {
    Reader x(la, a.p, s);
    size_t wrong = 0;
    for (int i = 0; i < kRounds; ++i) wrong += x.after(a.p, [&](cudaStream_t t) { slow<true>(a.p, kNN, kNew, t); }, s, s);
    r.bits(wrong);
    if (wrong) r.add(std::string(kLayoutName[la]) + ": " + std::to_string(wrong));
    quiet += wrong == 0;
  }
  r.planted = quiet == 0;
  // the same with a kernel of our own instead of S, which has the attribute and does not wait
  a.set(kNew, s), sync(s);
  const Host fresh = take({&a});
  const size_t early = until_wrong([&] {
    a.set(kOld, s), y.set(kJunk, s), sync(s);
    slow<true>(a.p, kNN, kNew, s), copy<false>(y.p, a.p, kNN, s, true), sync(s);
    return diff(take({&y}), fresh);
  });
  r.control(early, "a follower that does not wait");
  return r;
}
Result e4c() {  // a copy of 512 MB from pinned memory, A at its end
  constexpr int64_t n = int64_t{64} << 20;
  Pinned from(n);
  Dev to(n);
  std::memset(from.p, 0, n * 8);
  for (int64_t i = 0; i < kNN; ++i) from.p[n - kNN + i] = value(i, kNew);
  return e4_simple(to.p + n - kNN, [&](cudaStream_t s) { CK(cudaMemcpyAsync(to.p, from.p, n * 8, cudaMemcpyHostToDevice, s)); });
}
// A host function between two pieces of GPU work. It may not call CUDA and cannot write device memory, and nothing says
// that the kernels may read A from host memory. So while it sleeps, this thread writes A through another stream: S must
// see the new A, because it may not start before the host function has returned.
struct Flag {
  std::atomic<bool> up{false};
  ~Flag() { cudaDeviceSynchronize(); }  // the host function has run before its flag goes, also after an error
  static void raise(void* p) { static_cast<Flag*>(p)->up = true; }
  static void sleep_and_raise(void* p) { sleep_ms(30), raise(p); }
};
Result e4d() {
  Result r;
  const Stream s, s2;
  Dev a(kNN);
  Reader x(0, a.p, s);
  int valid = 0;
  const auto round = [&](cudaStream_t at) {
    Flag z;
    x.reset(a.p, s);
    CK(cudaLaunchHostFunc(s, Flag::sleep_and_raise, &z));
    run(x.S, kAlpha, a.p, x.d.p, 0.0, x.c.p, at);
    sleep_ms(3);  // time enough for an S that does not respect the order
    a.set(kNew, s2), sync(s2);
    const bool in_time = !z.up;
    sync(s), sync(at);
    valid += in_time;
    return in_time ? diff(take({&x.c}), x.ref) : size_t{0};
  };
  size_t wrong = 0;
  for (int i = 0; i < kTries && valid < kRounds; ++i) wrong += round(s);
  r.bits(wrong);
  r.need(valid == kRounds, "A written while the host function sleeps");
  r.control(until_wrong([&] { return round(s2); }), "S on another stream without an event");
  return r;
}

// E5: the long call L writes C, then something reads it.
struct Writer {
  Plan L;
  Dev a, b, x;
  Host ref;
  Writer(int la, int64_t k, cudaStream_t s) : L(gemm(kN, k, la)), a(kN * k), b(kN * k), x(kNN) {
    a.set(kLongA, s), b.set(kLongB, s);
    start(s), sync(s);
    ref = checked(take({&x}));
  }
  void start(cudaStream_t s) {
    x.set(kOld, s), sync(s);
    run(L, kAlpha, a.p, b.p, 0.0, x.p, s);
  }
};
Result e5(char what) {
  Result r;
  const Stream s;
  Dev y(kNN);
  Pinned h(kNN);
  const auto follow = [&](Writer& w, bool wait) {
    y.set(kJunk, s), h.set(kJunk), w.start(s);
    if (what == 'a') copy<false>(y.p, w.x.p, kNN, s, false);
    if (what == 'b') CK(cudaMemcpyAsync(h.p, w.x.p, kNN * 8, cudaMemcpyDeviceToHost, s));
    if (what == 'd') wait ? copy<true>(y.p, w.x.p, kNN, s, true) : copy<false>(y.p, w.x.p, kNN, s, true);
    sync(s);
    return what == 'b' ? diff(h.p, w.ref.data(), kNN) : diff(take({&y}), w.ref);
  };
  for (int la = 0; la < kLayouts; ++la) {
    Writer w(la, kLongK, s);
    size_t wrong = 0;
    for (int i = 0; i < kRounds; ++i) wrong += follow(w, true);
    r.bits(wrong);
    if (what != 'd') continue;
    // It must read the old C: that also shows that our kernel's trigger lets the next one in.
    const size_t early = until_wrong([&] { return follow(w, false); });
    const std::string name = std::string("a follower that does not wait, ") + kLayoutName[la];
    if (g_control == Control::base) r.add(name + ": " + std::to_string(early) + " wrong (recorded)");
    else r.control(early, name);
  }
  return r;
}
Result e5a() { return e5('a'); }  // an ordinary kernel
Result e5b() { return e5('b'); }  // a copy to the host
Result e5d() { return e5('d'); }  // a kernel with the attribute that waits
// E5c: a host function. The library's C stays in device memory (E4d), which a host function cannot read. So it raises a
// flag, and this thread then copies C through another stream: C must be complete. A longer L (about 0.7 ms) leaves time to
// see a C that is not.
Result e5c() {
  Result r;
  const Stream s, s2;
  Writer w(0, 65536, s);
  Pinned h(kNN);
  const auto round = [&](bool ask) {
    Flag reached;
    h.set(kJunk), w.start(s);
    CK(cudaLaunchHostFunc(s, Flag::raise, &reached));
    while (ask && !reached.up) {
    }
    CK(cudaMemcpyAsync(h.p, w.x.p, kNN * 8, cudaMemcpyDeviceToHost, s2));
    sync(s2), sync(s);
    return diff(h.p, w.ref.data(), kNN);
  };
  size_t wrong = 0;
  for (int i = 0; i < kRounds; ++i) wrong += round(true);
  r.bits(wrong);
  r.control(until_wrong([&] { return round(false); }), "a copy that does not wait for the flag");
  return r;
}

// E6a: two streams and two events.
//   s2: a slow kernel writes A, event e ................ wait for f, a kernel copies C
//   s:  L writes X, wait for e, S reads A and X into C, event f
Result e6a() {
  Result r;
  const Stream s, s2;
  Event e, f;
  Writer w(0, kLongK, s);
  const Plan S = gemm(kN, kN, 0);
  Dev a(kNN), c(kNN), z(kNN);
  const auto sequence = [&](bool wait_each, bool wait_e, bool wait_f) {
    a.set(kOld, s), c.set(kJunk, s), z.set(kGap, s), w.x.set(kOld, s), sync(s);
    const auto step = [&] {
      if (wait_each) sync(s), sync(s2);
    };
    slow<false>(a.p, kNN, kNew, s2), e.record(s2), step();
    run(w.L, kAlpha, w.a.p, w.b.p, 0.0, w.x.p, s), step();
    if (wait_e) e.wait(s);
    run(S, kAlpha, a.p, w.x.p, 0.0, c.p, s), f.record(s), step();
    if (wait_f) f.wait(s2);
    copy<false>(z.p, c.p, kNN, s2, false);
    sync(s), sync(s2);
    return take({&w.x, &c, &z});
  };
  const Host ref = checked(sequence(true, true, true));
  size_t wrong = 0, no_e = 0, no_f = 0;
  for (int i = 0; i < kRounds; ++i) wrong += diff(sequence(false, true, true), ref);
  r.bits(wrong);
  for (int i = 0; i < 4 * kRounds; ++i) no_e += diff(sequence(false, false, true), ref), no_f += diff(sequence(false, true, false), ref);
  r.control(no_e, "without the wait for e");
  r.control(no_f, "without the wait for f");
  return r;
}

// E6b: two streams of 2000 calls each. A round is ten calls: the first adds a part of the other stream's last result to
// the stream's own state (after an event), eight go on from there, the tenth writes the result that the other stream
// reads next. Two result buffers per stream: one is written again only after the other stream has read it. A third stream
// runs kernels that need 100 KB of shared memory. Looks for hangs and for wrong bits.
Result e6b() {
  constexpr int kTurns = 200;
  Result r;
  const Stream sa, sb, sc;
  const cudaStream_t s[2] = {sa, sb};
  Event done[2];
  const Plan S = gemm(kN, kN, 0);
  Dev d(kNN), errors(1), scratch(kNN);
  d.set(kD, nullptr);
  CK(cudaMemset(errors.p, 0, 8));
  Dev x[2][3] = {{Dev(kNN), Dev(kNN), Dev(kNN)}, {Dev(kNN), Dev(kNN), Dev(kNN)}};
  Dev out[2][2] = {{Dev(kNN), Dev(kNN)}, {Dev(kNN), Dev(kNN)}};
  const double alpha = 1.0 / std::sqrt(kN / 12.0);  // a product with d then keeps the size of the numbers
  const auto sequence = [&](bool wait_each, bool drop) {
    for (int t = 0; t < 2; ++t) {
      for (int i = 0; i < 3; ++i) x[t][i].set(kX0 + 10 * (t + 1) + i, s[t]);
      for (int i = 0; i < 2; ++i) out[t][i].set(kX0 + 30 + 2 * t + i, s[t]);
    }
    CK(cudaDeviceSynchronize());
    int at[2] = {0, 0};
    const auto call = [&](int t, double al, const double* in, double beta, double* c, bool swap) {
      run(S, al, swap ? d.p : in, swap ? in : d.p, beta, c, s[t]);
      if (wait_each) sync(s[t]);
    };
    for (int turn = 0; turn < kTurns; ++turn) {
      const bool planted = drop && turn == kTurns - 1;
      for (int t = 0; t < 2; ++t) {
        if (turn > 0 && !(planted && t == 1)) done[1 - t].wait(s[t]);
        call(t, alpha / 16, out[1 - t][(turn + 1) % 2].p, 1.0, x[t][at[t]].p, false);
      }
      for (int i = 0; i < 8; ++i)
        for (int t = 0; t < 2; ++t) {
          const int next = (at[t] + 1) % 3;
          call(t, alpha, x[t][at[t]].p, 0.0, x[t][next].p, i % 2 == 1);
          at[t] = next;
        }
      if (drop && turn == kTurns - 2) slow<false>(scratch.p, kNN, kJunk, s[0]);  // makes the dropped event matter
      for (int t = 0; t < 2; ++t) call(t, alpha, x[t][at[t]].p, 0.0, out[t][turn % 2].p, false);
      for (int t = 0; t < 2; ++t) done[t].record(s[t]);
      if (!wait_each) go(k_smem, 64, sc, false, kBigSmem, errors.p, turn);
    }
    CK(cudaDeviceSynchronize());
    return take({&x[0][0], &x[0][1], &x[0][2], &x[1][0], &x[1][1], &x[1][2], &out[0][0], &out[0][1], &out[1][0], &out[1][1]});
  };
  const Host ref = checked(sequence(true, false));
  r.bits(diff(sequence(false, false), ref));
  r.control(until_wrong([&] { return diff(sequence(false, true), ref); }), "one event wait left out");
  r.need(take({&errors})[0] == 0.0, "the shared memory of the third stream's kernels is intact");
  return r;
}

// ---- G: calls captured into graphs ---------------------------------------------------------------------------------
// The library asks once per launch whether the stream is being captured. Checked on every graph: only ordinary edges, and
// as many kernel nodes as the calls launch.

// brief: say nothing about a graph that is as it should be
void check_graph(Result& r, const Look& l, int kernels, const char* name, bool brief = false) {
  if (!brief || !l.plain() || l.kernels != kernels) r.add(std::string(name) + ": " + text(l));
  r.need(l.kernels == kernels, std::to_string(kernels) + " kernel nodes");
  if (!l.plain()) r.need(false, "only ordinary edges");
}

// G1: a graph of S alone, and one of L -> S -> S, where the last one adds to L's C. Each replayed twice.
Result g1() {
  Result r;
  const Stream s;
  Dev a(kN * kLongK), b(kN * kLongK), d(kNN), x(kNN), y(kNN), x1(kNN), y1(kNN);
  a.set(kLongA, s), b.set(kLongB, s), d.set(kD, s);
  int plain_chains = 0;
  for (int la = 0; la < kLayouts; ++la) {
    const Plan L = gemm(kN, kLongK, la), S = gemm(kN, kN, la);
    for (const bool chained : {false, true}) {
      const auto steps = [&](bool wait_each) {
        const auto step = [&] {
          if (wait_each) sync(s);
        };
        if (chained) run(L, kAlpha, a.p, b.p, 0.0, x.p, s), step();
        run(S, kAlpha, x.p, d.p, 0.0, y.p, s), step();
        if (chained) run(S, kAlpha, y.p, d.p, 1.0, x.p, s), step();
      };
      const auto clear = [&] { x.set(kOld, s), y.set(kJunk, s); };
      clear(), sync(s), steps(true);
      const Host ref = checked(take({&x, &y}));
      Graph g;
      capture(s, g, [&] { steps(false); });
      const Look l = look(g);
      if (chained) plain_chains += l.plain();
      check_graph(r, l, chained ? 3 : 1, chained ? "chain" : "one call", la != 0);
      clear(), g.launch(s);  // both replays without a wait on the host in between
      CK(cudaMemcpyAsync(x1.p, x.p, kNN * 8, cudaMemcpyDeviceToDevice, s));
      CK(cudaMemcpyAsync(y1.p, y.p, kNN * 8, cudaMemcpyDeviceToDevice, s));
      clear(), g.launch(s), sync(s);
      r.bits(diff(take({&x1, &y1}), ref) + diff(take({&x, &y}), ref));
    }
  }
  r.planted = plain_chains == 0;
  return r;
}

// G2: a capture that forks to a second stream and comes back.
//   s:  L writes X, event e0 ..... S: X -> Z, wait for e1, S reads Y and Z
//   s2: wait for e0, S: X -> Y, event e1
Result g2() {
  Result r;
  const Plan L = gemm(kN, kLongK, 0), S = gemm(kN, kN, 0);
  Dev a(kN * kLongK), b(kN * kLongK), d(kNN), d2(kNN), x(kNN), y(kNN), z(kNN), w(kNN);
  a.set(kLongA, nullptr), b.set(kLongB, nullptr), d.set(kD, nullptr), d2.set(kD2, nullptr), sync(nullptr);
  Event e0, e1;
  const auto steps = [&](cudaStream_t s, cudaStream_t s2, bool wait_each, bool join) {
    const auto step = [&] {
      if (wait_each) sync(s), sync(s2);
    };
    run(L, kAlpha, a.p, b.p, 0.0, x.p, s), e0.record(s), step();
    e0.wait(s2), run(S, kAlpha, x.p, d.p, 0.0, y.p, s2), e1.record(s2), step();
    run(S, kAlpha, x.p, d2.p, 0.0, z.p, s), step();
    if (join) e1.wait(s);
    run(S, kAlpha, y.p, z.p, 0.0, w.p, s), step();
  };
  const auto clear = [&](cudaStream_t s) { x.set(kOld, s), y.set(kJunk, s), z.set(kGap, s), w.set(kJunk, s), sync(s); };
  Host ref;
  {
    const Stream s, s2;
    clear(s), steps(s, s2, true, true);
    ref = checked(take({&x, &y, &z, &w}));
    Graph g;
    capture(s, g, [&] { steps(s, s2, false, true); });
    check_graph(r, look(g), 4, "fork and join");
    for (int i = 0; i < 2; ++i) {
      clear(s), g.launch(s), sync(s);
      r.bits(diff(take({&x, &y, &z, &w}), ref));
    }
  }
  // Without the wait for e1 the runtime refuses the capture, because s2 never comes back, or the bits are wrong.
  // Streams of their own: nothing of a refused capture stays behind.
  const Stream s, s2;
  Graph g;
  clear(s);
  CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
  std::string trouble;
  try {
    steps(s, s2, false, false);
  } catch (const Error& e) {
    trouble = e.what();
  }
  const cudaError_t end = cudaStreamEndCapture(s, &g.g);
  cudaGetLastError();
  if (!trouble.empty()) {
    r.need(false, "the control without the join ran: " + trouble);
  } else if (end == cudaErrorStreamCaptureUnjoined) {
    r.add("control without the join: refused (cudaErrorStreamCaptureUnjoined)");
  } else {
    if (end != cudaSuccess || g.g == nullptr) fail(std::string("control without the join: ") + cudaGetErrorName(end), __LINE__);
    CK(cudaGraphInstantiate(&g.x, g.g, 0));
    const size_t early = until_wrong([&] {
      clear(s), g.launch(s), sync(s);
      return diff(take({&x, &y, &z, &w}), ref);
    });
    r.control(early, "without the join");
  }
  return r;
}

// One S behind each kind of neighbour, every one in a graph of its own: which edge is refused, if any? The neighbour writes
// the A that S reads. A host function cannot, so there this thread writes A while the function sleeps, as in E4d.
enum Neighbour { kNone, kKernel, kMemcpy, kMemset, kHostFn, kJoinKernel, kJoinMemcpy, kNeighbours };
const char* const kNeighbourName[kNeighbours] = {"nothing", "kernel", "memcpy", "memset", "host function",
                                                 "event after a kernel", "event after a memcpy"};
std::string behind(int what, const Plan& S, const Dev& d, bool* ok) {
  const Stream s, s2;
  Event e0, e1;
  Dev a(kNN), src(kNN), c(kNN), other(1);
  Flag z;
  src.set(kNew, s), sync(s);
  const auto write_a = [&](cudaStream_t t, bool with_kernel) {
    if (with_kernel) copy<false>(a.p, src.p, kNN, t, false);
    else CK(cudaMemcpyAsync(a.p, src.p, kNN * 8, cudaMemcpyDeviceToDevice, t));
  };
  const auto clear = [&](bool new_a) { a.set(new_a ? kNew : kOld, s), c.set(kJunk, s), sync(s); };
  const auto steps = [&](bool wait_each) {
    if (what == kKernel || what == kMemcpy) write_a(s, what == kKernel);
    if (what == kMemset) CK(cudaMemsetAsync(a.p, 0x3F, kNN * 8, s));
    if (what == kHostFn) CK(cudaLaunchHostFunc(s, Flag::sleep_and_raise, &z));
    if (what == kJoinKernel || what == kJoinMemcpy) {
      CK(cudaMemsetAsync(other.p, 0, 8, s));  // so that e0 does not stand for an empty graph
      e0.record(s), e0.wait(s2);              // brings s2 into the capture
      write_a(s2, what == kJoinKernel);
      e1.record(s2), e1.wait(s);
    }
    if (wait_each) sync(s), sync(s2);
    run(S, kAlpha, a.p, d.p, 0.0, c.p, s);
    if (wait_each) sync(s);
  };
  std::string t = std::string(kNeighbourName[what]) + " ";
  *ok = false;
  clear(what == kNone || what == kHostFn), steps(true);
  const Host ref = checked(take({&c}));
  Graph g;
  try {
    capture(s, g, [&] { steps(false); });
    const Look l = look(g);
    size_t w = 0;
    bool valid = false;
    for (int i = 0; i < kTries && !valid; ++i) {
      clear(what == kNone), z.up = false;
      g.launch(s);
      if (what == kHostFn) {
        sleep_ms(3);  // time enough for an S that does not respect the order
        a.set(kNew, s2), sync(s2);
      }
      valid = what != kHostFn || !z.up;  // A was written while the host function slept
      sync(s);
      if (valid) w = diff(take({&c}), ref);
    }
    *ok = valid && w == 0 && l.plain();
    t += !valid ? "ORDER NOT TESTED, A always written too late" : w ? std::to_string(w) + " wrong" : "right";
    if (!l.plain()) t += ", special edge";
  } catch (const Error& e) {
    t += std::string("REFUSED (") + e.what() + ")";
  }
  return t;
}

// G3: every kind of neighbour in one graph:
//   host function fills pinned memory -> memcpy to A -> S -> memset of an unrelated buffer -> S -> ordinary kernel -> S
//   -> wait for an event recorded after a memcpy on s2 -> S -> memcpy of C to the host
struct SlowFill {
  const double* from;
  double* to;
  static void call(void* p) {
    const SlowFill& f = *static_cast<SlowFill*>(p);
    sleep_ms(1);
    std::memcpy(f.to, f.from, kNN * 8);
  }
};
Result g3() {
  Result r;
  const Stream s, s2;
  Event e0, e1;
  const Plan S = gemm(kN, kN, 0);
  Dev a(kNN), d(kNN), m(kNN), n1(kNN), n2(kNN);
  Dev y[5] = {Dev(kNN), Dev(kNN), Dev(kNN), Dev(kNN), Dev(kNN)};
  Host from(kNN);
  SlowFill fn{from.data(), nullptr};
  Pinned ha(kNN), hc(kNN);  // after the two above: their destructors wait for the host function
  fn.to = ha.p;
  d.set(kD, s), n1.set(kD2, s), sync(s);
  const auto steps = [&](bool wait_each, bool with_copy) {
    const auto step = [&] {
      if (wait_each) sync(s), sync(s2);
    };
    CK(cudaLaunchHostFunc(s, SlowFill::call, &fn)), step();
    if (with_copy) CK(cudaMemcpyAsync(a.p, ha.p, kNN * 8, cudaMemcpyHostToDevice, s)), step();
    run(S, kAlpha, a.p, d.p, 0.0, y[0].p, s), step();
    CK(cudaMemsetAsync(m.p, 0x3F, kNN * 8, s)), step();
    run(S, kAlpha, y[0].p, d.p, 0.0, y[1].p, s), step();
    copy<false>(y[2].p, y[1].p, kNN, s, false), step();
    run(S, kAlpha, y[2].p, d.p, 0.0, y[3].p, s), step();
    e0.record(s), e0.wait(s2);
    CK(cudaMemcpyAsync(n2.p, n1.p, kNN * 8, cudaMemcpyDeviceToDevice, s2));
    e1.record(s2), e1.wait(s), step();
    run(S, kAlpha, y[3].p, n2.p, 0.0, y[4].p, s), step();
    CK(cudaMemcpyAsync(hc.p, y[4].p, kNN * 8, cudaMemcpyDeviceToHost, s)), step();
  };
  const auto prepare = [&](int seed) {  // all old, and the host function's input for this run
    for (Dev& v : y) v.set(kJunk, s);
    a.set(kOld, s), n2.set(kOld, s), ha.set(kOld), hc.set(kJunk);
    for (int64_t i = 0; i < kNN; ++i) from[i] = value(i, kSeries + seed);
    sync(s);
  };
  const auto results = [&] {
    Host h = take({&y[0], &y[1], &y[2], &y[3], &y[4]});
    h.insert(h.end(), hc.p, hc.p + kNN);
    return h;
  };
  Host ref[2];
  for (int i = 0; i < 2; ++i) prepare(i), steps(true, true), ref[i] = checked(results());

  bool all_ok = true;  // each neighbour alone
  std::string list;
  for (int w = 0; w < kNeighbours; ++w) {
    bool ok = false;
    list += (w ? ", " : "") + behind(w, S, d, &ok);
    all_ok = all_ok && ok;
  }
  r.add("one S behind: " + list);
  r.need(all_ok, "every neighbour alone is right, with ordinary edges");

  Graph g;
  try {
    capture(s, g, [&] { steps(false, true); });
  } catch (const Error& e) {  // the runtime does not take the attribute behind one of these nodes
    r.need(false, std::string("the capture is accepted: ") + e.what());
    r.planted = true;
    return r;
  }
  const Look l = look(g);
  check_graph(r, l, 5, "all in one");
  r.planted = !l.plain();
  for (int i = 0; i < 2; ++i) {
    prepare(i), g.launch(s), sync(s);
    r.bits(diff(results(), ref[i]));
  }
  Graph g_bad;
  try {
    capture(s, g_bad, [&] { steps(false, false); });
    prepare(0), g_bad.launch(s), sync(s);
    r.control(diff(results(), ref[0]), "without the memcpy to A");
  } catch (const Error& e) {
    r.need(false, std::string("the control without the memcpy to A ran: ") + e.what());
  }
  return r;
}

// G4: a packed call and an S that reads its C, in one graph, replayed three times without a wait on the host, each time
// with new A and B and a workspace full of garbage: the graph must write again whatever it reads there.
Result g4() {
  constexpr int kReplays = 3;
  Result r;
  const Stream s;
  const int vec = table_modes()[0];  // the first graph node writes the tables, or the plan has them
  const Plan P = packed(600, 2, IMD_HWGEMM, vec), half = packed(600, 2, IMD_DIRECT, IMD_VEC_GENERATE);
  // S reads P's C as a matrix with rows 600 apart: every second element is P's, the others keep what they held
  const Plan S({{kN, kN}, {600, 1}, {'i', 'k'}}, {{kN, kN}, {kN, 1}, {'j', 'k'}}, {{kN, kN}, {kN, 1}, {'i', 'j'}}, IMD_HWGEMM,
               IMD_VEC_GENERATE, 0, true);
  const Dev ws = workspace(P.ws), ws_half = workspace(half.ws);
  Dev a(kPackA), b(kPackB), c(pack_c(600, 2)), d(kNN), y(kNN);
  std::vector<Dev> as, bs, c_out, y_out;
  std::vector<Host> ref;
  d.set(kD, s), c.set(kGap, s);
  for (int i = 0; i < kReplays; ++i) {
    as.emplace_back(kPackA), bs.emplace_back(kPackB), c_out.emplace_back(c.n), y_out.emplace_back(kNN);
    as[i].set(kSeries + 2 * i, s), bs[i].set(kSeries + 2 * i + 1, s), sync(s);
    packed_direct(half, as[i].p, bs[i].p, c.p, s, ws_half);
    run(S, kAlpha, c.p, d.p, 0.0, y.p, s), sync(s);
    ref.push_back(checked(take({&c, &y})));
  }
  // one call outside a graph first, so that all kernels are loaded
  a.set(kOld, s), b.set(kOld, s), run(P, kAlpha, a.p, b.p, 0.0, c.p, s, &ws), sync(s);
  Graph g;
  capture(s, g, [&] {
    run(P, kAlpha, a.p, b.p, 0.0, c.p, s, &ws);
    run(S, kAlpha, c.p, d.p, 0.0, y.p, s);
  });
  const Look l = look(g);
  check_graph(r, l, kPackLaunches + (vec == IMD_VEC_GENERATE ? 1 : 0) + 1, "packs, then S");
  r.planted = !l.plain();
  const auto replays = [&](bool skip, size_t (&wrong)[kReplays]) {
    const auto put = [&](Dev& to, const Dev& from) {
      CK(cudaMemcpyAsync(to.p, from.p, to.n * 8, cudaMemcpyDeviceToDevice, s));
    };
    a.set(kOld, s), b.set(kOld, s), y.set(kJunk, s), sync(s);
    for (int i = 0; i < kReplays; ++i) {
      if (!(skip && i == 1)) put(a, as[i]);
      put(b, bs[i]);
      CK(cudaMemsetAsync(ws.p, 0xA5, ws.n * 8, s));
      g.launch(s);
      put(c_out[i], c), put(y_out[i], y);
    }
    sync(s);
    for (int i = 0; i < kReplays; ++i) wrong[i] = diff(take({&c_out[i], &y_out[i]}), ref[i]);
  };
  size_t w[kReplays];
  replays(false, w);
  r.bits(w[0] + w[1] + w[2]);
  replays(true, w);
  r.control(w[1], "the second replay without its new A");
  if (g_control == Control::cand || g_control == Control::base) r.need(w[0] == 0 && w[2] == 0, "only the second replay changes");
  return r;
}

// G5: ordinary calls around a graph, with the capture in the middle: an answer about capturing that the library had
// remembered would be wrong on one side.
//   L writes X -> graph (S: X -> Y) -> S: Y -> Z1 -> S writes X anew -> the same graph -> S: Y -> Z2
Result g5() {
  Result r;
  const Stream s, s2;
  Writer w(0, kLongK, s);
  const Plan S = gemm(kN, kN, 0);
  Dev d(kNN), d2(kNN), y(kNN), z1(kNN), z2(kNN), scratch(kNN);
  d.set(kD, s), d2.set(kD2, s);
  const auto in_graph = [&] { run(S, kAlpha, w.x.p, d.p, 0.0, y.p, s); };
  const auto sequence = [&](Graph* g) {  // without a graph: the reference
    y.set(kJunk, s), z1.set(kJunk, s), z2.set(kJunk, s), w.start(s);
    const auto step = [&] {
      if (g == nullptr) sync(s);
    };
    const auto middle = [&] {
      if (g != nullptr) g->launch(s);
      else in_graph(), step();
    };
    step(), middle();
    run(S, kAlpha, y.p, d.p, 0.0, z1.p, s), step();
    run(S, kAlpha, d.p, d2.p, 0.0, w.x.p, s), step();
    middle();
    run(S, kAlpha, y.p, d.p, 0.0, z2.p, s), sync(s);
    return take({&w.x, &y, &z1, &z2});
  };
  const Host ref = checked(sequence(nullptr));
  Graph g;
  capture(s, g, in_graph);
  check_graph(r, look(g), 1, "S");
  for (int i = 0; i < kRounds; ++i) r.bits(diff(sequence(&g), ref));
  w.start(s), sync(s), in_graph(), sync(s);
  const Host y_right = take({&y});
  const size_t early = until_wrong([&] {
    y.set(kJunk, s), w.x.set(kOld, s), sync(s);
    slow<false>(scratch.p, kNN, kJunk, s);  // X stays old for longer than the graph needs to start
    run(w.L, kAlpha, w.a.p, w.b.p, 0.0, w.x.p, s);
    g.launch(s2), sync(s2), sync(s);
    return diff(take({&y}), y_right);
  });
  r.control(early, "the graph on another stream without an event");
  return r;
}

// X1: L writes X, then a very short kernel of somebody else with the attribute, unrelated to X, then S reads X. If that
// kernel waits, S must be right. If it does not, S's wait may cover only that kernel and not L: recorded, because it
// decides what the documentation must ask of callers, not whether the library is right.
Result x1() {
  Result r;
  const Stream s;
  const Plan S = gemm(kN, kN, 0);
  Writer w(0, kLongK, s);
  Dev d(kNN), y(kNN), scratch(8);
  d.set(kD, s);
  run(S, kAlpha, w.x.p, d.p, 0.0, y.p, s), sync(s);
  const Host ref = checked(take({&y}));
  size_t wrong[2] = {0, 0};
  for (int i = 0; i < kRounds; ++i)
    for (const bool waits : {true, false}) {
      y.set(kJunk, s), w.start(s);
      if (waits) go(k_short<true>, 8, s, true, 0, scratch.p);
      else go(k_short<false>, 8, s, true, 0, scratch.p);
      run(S, kAlpha, w.x.p, d.p, 0.0, y.p, s), sync(s);
      wrong[waits ? 0 : 1] += diff(take({&y}), ref);
    }
  r.bits(wrong[0]);
  r.add("a kernel in between that does not wait: " + std::to_string(wrong[1]) + " wrong (recorded)");
  return r;
}

// ---- Host cost of asking whether a stream is being captured, and of one call ----------------------------------------
void host_cost() {
  const Stream own;
  const Plan S = gemm(kN, kN, 0);
  Dev a(kNN), d(kNN), c(kNN);
  a.set(kX0, nullptr), d.set(kD, nullptr), sync(nullptr);
  for (const cudaStream_t s : {cudaStream_t(nullptr), cudaStream_t(own)}) {
    constexpr int kAsk = 1000000, kCalls = 100;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    int bad = 0;
    double t = now();
    for (int i = 0; i < kAsk; ++i) bad += cudaStreamIsCapturing(s, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone;
    const double ask = (now() - t) * 1e6 / kAsk;
    REQUIRE(bad == 0);
    std::vector<double> us;
    for (int rep = 0; rep < 21; ++rep) {  // few enough calls that the queue never fills
      t = now();
      for (int i = 0; i < kCalls; ++i) run(S, kAlpha, a.p, d.p, 0.0, c.p, s);
      us.push_back((now() - t) * 1e6 / kCalls);
      sync(s);
    }
    std::sort(us.begin(), us.end());
    std::printf("host cost, %s stream: cudaStreamIsCapturing %.4f us (limit 0.1: %s); imd_contract %.3f us (median), %.3f us (least)\n",
                s ? "own" : "default", ask, ask <= 0.1 ? "ok" : "OVER", us[us.size() / 2], us[0]);
  }
}

// ---- Running the tests ---------------------------------------------------------------------------------------------

// Ends the program if a test hangs: a kernel that waits for something that never comes cannot be stopped otherwise.
class Watchdog {
 public:
  Watchdog() : thread_([this] { loop(); }) {}
  ~Watchdog() {
    {
      const std::lock_guard<std::mutex> l(m_);
      quit_ = true;
    }
    cv_.notify_all();
    thread_.join();
  }
  void arm(const char* name) { set(name); }
  void disarm() { set(nullptr); }

 private:
  static constexpr int kSeconds = 60;
  void set(const char* name) {
    {
      const std::lock_guard<std::mutex> l(m_);
      name_ = name, end_ = std::chrono::steady_clock::now() + std::chrono::seconds(kSeconds);
    }
    cv_.notify_all();
  }
  void loop() {
    std::unique_lock<std::mutex> l(m_);
    while (!quit_) {
      if (name_ == nullptr) {
        cv_.wait(l);
      } else if (std::chrono::steady_clock::now() >= end_) {
        dprintf(STDOUT_FILENO, "%-4s FAIL  no end after %d s\n", name_, kSeconds);  // not printf: its lock may be taken
        _exit(1);
      } else {
        cv_.wait_until(l, end_);
      }
    }
  }
  std::mutex m_;
  std::condition_variable cv_;
  const char* name_ = nullptr;
  std::chrono::steady_clock::time_point end_;
  bool quit_ = false;
  std::thread thread_;  // last: it uses the others
};

struct Test {
  const char* name;
  Result (*run)();
  Control must_fail;  // the build on which this test must fail; cand: none
};
const Test kTests[] = {
    {"E1", e1, Control::pdx},   {"E2a", e2a, Control::pdx}, {"E2b", e2b, Control::pdx}, {"E2c", e2c, Control::pdx},
    {"E3a", e3a, Control::pw},  {"E3b", e3b, Control::pw},   {"E3c", e3c, Control::pdx}, {"E4a", e4a, Control::cand},
    {"E4b", e4b, Control::pdx}, {"E4c", e4c, Control::cand}, {"E4d", e4d, Control::cand}, {"E5a", e5a, Control::cand},
    {"E5b", e5b, Control::cand}, {"E5c", e5c, Control::cand}, {"E5d", e5d, Control::cand}, {"E6a", e6a, Control::cand},
    {"E6b", e6b, Control::cand}, {"G1", g1, Control::pd1},   {"G2", g2, Control::cand},   {"G3", g3, Control::pd1},
    {"G4", g4, Control::pd1},   {"G5", g5, Control::cand},  {"X1", x1, Control::cand},
};

int usage() {
  std::fprintf(stderr, "usage: test_hw_overlap [--control cand|base|pd1|pdx|pw] [names]\nnames:");
  for (const Test& t : kTests) std::fprintf(stderr, " %s", t.name);
  std::fprintf(stderr, "\n");
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const char* const names[] = {"cand", "base", "pd1", "pdx", "pw"};  // as enum Control
  const char* control = "cand";
  std::vector<std::string> wanted;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--control") == 0 && i + 1 < argc) control = argv[++i];
    else if (std::strncmp(argv[i], "--control=", 10) == 0) control = argv[i] + 10;
    else wanted.push_back(argv[i]);
  }
  int c = 0;
  while (c < 5 && std::strcmp(control, names[c]) != 0) ++c;
  if (c == 5) return usage();
  g_control = static_cast<Control>(c);
  std::vector<const Test*> tests;
  for (const Test& t : kTests)
    if (wanted.empty()) tests.push_back(&t);
  for (const std::string& w : wanted) {
    const size_t before = tests.size();
    for (const Test& t : kTests)
      if (!w.empty() && std::strncmp(t.name, w.c_str(), w.size()) == 0) tests.push_back(&t);
    if (tests.size() == before) return usage();
  }
  const bool normal = g_control == Control::cand || g_control == Control::base;
  if (!normal && std::none_of(tests.begin(), tests.end(), [](const Test* t) { return t->must_fail == g_control; })) {
    std::fprintf(stderr, "none of the chosen tests is expected to fail on '%s': this run would check nothing\n", control);
    return 2;
  }

  int major = 0, device = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
    std::printf("FAIL: no CUDA device\n");
    return 1;
  }
  if (major != 9) {
    std::printf("SKIP: compute capability %d.x, the 32x64 tile needs 9.x\n", major);
    return 77;
  }
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, k_slow<true>) != cudaSuccess || fa.ptxVersion < 90) {
    std::printf("FAIL: this program must be compiled with -arch=sm_90 (its kernels have no trigger and no wait)\n");
    return 1;
  }
  if (imd_create(&g_handle) != IMD_STATUS_SUCCESS) {
    std::printf("FAIL: imd_create\n");
    return 1;
  }
  std::printf("%d SMs, library taken as '%s'\n", g_sms, control);

  int failed = 0;
  Watchdog dog;
  dog.arm("start");
  try {
    load_kernels();
    host_cost();
  } catch (const Error& e) {
    std::printf("kernel loading or host cost: FAIL  %s\n", e.what());
    ++failed;
  }
  for (const Test* t : tests) {
    dog.arm(t->name);
    Result r;
    bool ended = false;
    try {
      r = t->run();
      ended = true;
    } catch (const std::exception& e) {
      r.good = false, r.planted = false, r.add(e.what());
    }
    const char* verdict;
    std::string expect;
    if (normal) {
      verdict = r.good ? "PASS" : "FAIL";
    } else if (t->must_fail == g_control) {
      verdict = r.planted ? "PASS" : "FAIL";
      expect = r.planted ? "  the expected failure was seen" : ended ? "  THE EXPECTED FAILURE WAS NOT SEEN" : "  the test broke off";
    } else {
      verdict = "NOTE";
      expect = r.good ? "  recorded: right" : "  recorded: not right";
    }
    failed += std::strcmp(verdict, "FAIL") == 0;
    std::printf("%-4s %s  wrong %zu%s%s%s\n", t->name, verdict, r.wrong, expect.c_str(), r.note.empty() ? "" : "  | ", r.note.c_str());
    // some errors (a bad address, for example) end all work of the process: what follows would mean nothing
    const cudaError_t e = cudaDeviceSynchronize();
    cudaGetLastError();
    if (e != cudaSuccess) {
      std::printf("%-4s FAIL  the device is lost: %s; the tests after this one did not run\n", t->name, cudaGetErrorName(e));
      std::fflush(stdout);
      _exit(1);
    }
  }
  dog.disarm();
  imd_destroy(g_handle);
  std::printf("%s: %zu tests, %d failed\n", failed ? "FAIL" : "PASS", tests.size(), failed);
  return failed ? 1 : 0;
}
