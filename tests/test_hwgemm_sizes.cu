// IMD_HWGEMM on tensors of more than 2^31 elements (DESIGN §6i.6, issue #75).
//
// What this checks. A 32-bit index anywhere on the path (offset tables, packs, the GEMM's operand
// iterators, the store) gives wrong numbers only on tensors too big for the bit-for-bit tests,
// which also compute the answer on the host or with DIRECT. Here the answer is known in advance:
//   A = f(free indices of A, batch) g(contracted),  B = h(contracted) p(free indices of B),
// all small integers, so  C = beta C0 + alpha f p sum(g h)  is an integer below 2^53, exact in
// FP64 in any order. A, B and C are filled and checked on the GPU; `wrong` must be 0.
//
// Several shapes go over 2^32 elements on purpose: an unsigned 32-bit index passes every test
// between 2^31 and 2^32. A gap in a strided tensor holds NaN, and so does C before a beta = 0 call.
//
// The emu_ cases run IMD_EMULATE with a free group n over 2^31 (DESIGN §5 row 5), where K4 splits n and
// K5 indexes it. The call needs 97 GB; a dense B would add 34 GB, so q is a broadcast index of B (stride
// 0) and C is constant along q, the fastest. An element never written stays NaN, and one read from 2^31
// elements away has p off by 524288, for which `digit` differs; an error within one q block does not show.
//
// Each case runs alone and is skipped (and counted as skipped) when the card has too little free
// memory. The k_ cases are a single tile with k = 2^31, so one SM does all 8.8e12 multiply-adds of a
// 64x64 tile (32x64, the rule's tile on compute capability 9.x: half of them): about 35 s at an H100's
// FP64 peak, but about half an hour where FP64 runs at 1/64 of the FP32 rate (RTX 4090, L40S, RTX PRO).
// There they run only if the argument asks for them (k_).
// Exit code: 1 = a failure, 77 = no large case ran, 0 = everything that ran is right.
//   test_hwgemm_sizes [case name prefix]
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "immerdink/immerdink.h"

extern "C" void imd_test_set_hw_own(int32_t on);
extern "C" int imd_test_set_hw_tile(int32_t tile);
extern "C" int imd_test_plan_hw_tile(imd_plan_t plan, int32_t* tile);
extern "C" int imd_test_set_k5_crt(int variant);

#define CK(x)                                                                                 \
  do {                                                                                        \
    const cudaError_t e_ = (x);                                                               \
    if (e_ != cudaSuccess) {                                                                  \
      std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(1);                                                                           \
    }                                                                                         \
  } while (0)

namespace {

constexpr int kMaxRank = 6;
constexpr int kBlocks = 2048, kBlockThreads = 256;

struct Tensor {
  int rank;
  int64_t ext[kMaxRank], stride[kMaxRank];
  int salt[kMaxRank];  // < 0: this index does not enter the value
  int64_t n;           // elements
  int64_t span;        // buffer length (elements, gaps included)
};

// A small integer in 1..4 from one index value; the odd multiplier and the shift keep neighbours
// different and make an index that is off by 2^32 / extent visible.
__host__ __device__ inline int64_t digit(int64_t i, int salt) {
  if (salt < 0) return 1;
  const uint64_t h = (static_cast<uint64_t>(i) + 1) * 0x9E3779B97F4A7C15ull +
                     static_cast<uint64_t>(salt) * 0xC2B2AE3D27D4EB4Full;
  return 1 + static_cast<int64_t>((h >> 40) & 3);
}

// Element number lin (the last index fastest): its value and its offset in the buffer.
__device__ inline int64_t element(const Tensor& t, int64_t lin, int64_t* off) {
  int64_t v = 1, o = 0;
  for (int d = t.rank - 1; d >= 0; --d) {
    const int64_t i = lin % t.ext[d];
    lin /= t.ext[d];
    v *= digit(i, t.salt[d]);
    o += i * t.stride[d];
  }
  *off = o;
  return v;
}

__device__ inline int64_t first() { return blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; }
__device__ inline int64_t step() { return static_cast<int64_t>(gridDim.x) * blockDim.x; }

__global__ void k_fill(double* p, Tensor t) {
  for (int64_t i = first(); i < t.n; i += step()) {
    int64_t o;
    const int64_t v = element(t, i, &o);
    p[o] = static_cast<double>(v);
  }
}
// C before a beta != 0 call: a value that depends on the whole element number.
__global__ void k_fill_c0(double* p, Tensor t) {
  for (int64_t i = first(); i < t.n; i += step()) {
    int64_t o;
    (void)element(t, i, &o);
    p[o] = static_cast<double>(digit(i, 999));
  }
}
__global__ void k_check(const double* p, Tensor t, double scale, double beta,
                        unsigned long long* wrong) {
  unsigned long long w = 0;
  for (int64_t i = first(); i < t.n; i += step()) {
    int64_t o;
    const int64_t v = element(t, i, &o);
    const double c0 = beta == 0.0 ? 0.0 : beta * static_cast<double>(digit(i, 999));
    w += !(p[o] == static_cast<double>(v) * scale + c0);  // a NaN counts as wrong
  }
  if (w) atomicAdd(wrong, w);
}
// sum over one contracted index of g h
__global__ void k_sum(int64_t n, int sa, int sb, unsigned long long* sum) {
  unsigned long long s = 0;
  for (int64_t i = first(); i < n; i += step())
    s += static_cast<unsigned long long>(digit(i, sa) * digit(i, sb));
  if (s) atomicAdd(sum, s);
}

struct Case {
  const char *name, *a, *b, *c;
  std::map<char, int64_t> ext;
  std::vector<int64_t> sa;  // A's strides (empty: dense, the last index fastest)
  int64_t k_slab;
  double alpha, beta;
  bool own;                 // also send a fully affine call through the own kernel; emulated: also K5's integer CRT (64-bit indices)
  bool large;
  int32_t tile = -1;        // the GEMM's tile (compute capability 9.x only; -1: the plan's rule)
  int moduli = 0;           // N of an IMD_EMULATE call (0: IMD_HWGEMM)
  std::vector<int64_t> sb = {};  // B's strides (empty: dense); a stride of 0 is a broadcast index, which leaves C's value alone
};

Tensor tensor(const char* lab, const Case& c, int which) {
  Tensor t{};
  t.rank = static_cast<int>(std::strlen(lab));
  t.n = 1, t.span = 1;
  for (int d = t.rank - 1; d >= 0; --d) {
    t.ext[d] = c.ext.at(lab[d]);
    t.stride[d] = which == 0 && !c.sa.empty()   ? c.sa[static_cast<size_t>(d)]
                  : which == 1 && !c.sb.empty() ? c.sb[static_cast<size_t>(d)]
                                                : t.n;
    t.n *= t.ext[d];
    t.span += (t.ext[d] - 1) * t.stride[d];
    // a contracted label has different salts in A and B; a batch label enters through A only
    const bool in_c = std::strchr(c.c, lab[d]) != nullptr;
    t.salt[d] = which == 1 && !in_c                         ? lab[d] + 256
                : which == 1 && std::strchr(c.a, lab[d])    ? -1
                                                            : lab[d];
    const char* in_b = std::strchr(c.b, lab[d]);
    if (!c.sb.empty() && in_b && c.sb[static_cast<size_t>(in_b - c.b)] == 0) t.salt[d] = -1;
  }
  return t;
}

imd_tensor_t descriptor(const Tensor& t, const char* lab, int32_t* labels) {
  for (int d = 0; d < t.rank; ++d) labels[d] = lab[d];
  imd_tensor_t r{};
  r.rank = t.rank, r.extent = t.ext, r.stride = t.stride, r.label = labels;
  return r;
}

enum Result { kOk, kFail, kSkip };

// One contraction and its check; corrupt: change one element of the result first (the check
// itself must notice: exactly one wrong element).
Result run_one(imd_handle_t h, const Case& c, bool own, bool corrupt) {
  const std::string name = std::string(c.name) + (!own ? "" : c.moduli ? " (integer CRT)" : " (own kernel)") + (corrupt ? " (corrupted)" : "");
  const Tensor T[3] = {tensor(c.a, c, 0), tensor(c.b, c, 1), tensor(c.c, c, 2)};
  int32_t lab[3][kMaxRank];
  const imd_tensor_t A = descriptor(T[0], c.a, lab[0]), B = descriptor(T[1], c.b, lab[1]),
                     C = descriptor(T[2], c.c, lab[2]);
  imd_options_t o{};
  o.struct_size = sizeof o, o.num_moduli = 8, o.rounding = IMD_RN, o.mode = IMD_HWGEMM;
  if (c.moduli) o.num_moduli = c.moduli, o.residue_group = 1, o.mode = IMD_EMULATE;
  o.k_slab = c.k_slab;
  size_t ws = 0;
  imd_status_t st = imd_workspace_size(&A, &B, &C, &o, &ws);
  if (st != IMD_STATUS_SUCCESS) {
    std::printf("FAIL  %s: workspace_size %s\n", name.c_str(), imd_status_string(st));
    return kFail;
  }
  size_t fr = 0, tot = 0;
  CK(cudaMemGetInfo(&fr, &tot));
  const size_t need = static_cast<size_t>(T[0].span + T[1].span + T[2].span) * 8 + ws;
  if (need + (size_t{256} << 20) > fr) {
    std::printf("skip  %s: needs %.1f GB, %.1f GB free\n", name.c_str(), need * 1e-9, fr * 1e-9);
    return kSkip;
  }
  double* p[3];
  void* w = nullptr;
  unsigned long long* cnt;
  for (int x = 0; x < 3; ++x) {
    CK(cudaMalloc(&p[x], static_cast<size_t>(T[x].span) * 8));
    CK(cudaMemset(p[x], 0xff, static_cast<size_t>(T[x].span) * 8));  // NaN
  }
  if (ws) CK(cudaMalloc(&w, ws));
  CK(cudaMalloc(&cnt, 8));
  k_fill<<<kBlocks, kBlockThreads>>>(p[0], T[0]);
  k_fill<<<kBlocks, kBlockThreads>>>(p[1], T[1]);
  if (c.beta != 0.0) k_fill_c0<<<kBlocks, kBlockThreads>>>(p[2], T[2]);
  double sum = 1;
  for (const auto& e : c.ext) {
    if (std::strchr(c.c, e.first) || !std::strchr(c.a, e.first) || !std::strchr(c.b, e.first)) continue;
    unsigned long long s = 0;
    CK(cudaMemset(cnt, 0, 8));
    k_sum<<<kBlocks, kBlockThreads>>>(e.second, e.first, e.first + 256, cnt);
    CK(cudaMemcpy(&s, cnt, 8, cudaMemcpyDeviceToHost));
    sum *= static_cast<double>(s);
  }
  CK(cudaGetLastError());

  imd_plan_t plan = nullptr;
  imd_test_set_hw_tile(c.tile);
  st = imd_plan_create(h, &A, &B, &C, &o, &plan);
  imd_test_set_hw_tile(-1);
  int32_t tile = -1;
  float ms = 0;
  if (st == IMD_STATUS_SUCCESS) {
    (void)imd_test_plan_hw_tile(plan, &tile);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    imd_test_set_hw_own(own && !c.moduli);
    if (own && c.moduli) (void)imd_test_set_k5_crt(0);
    st = imd_contract(plan, c.alpha, p[0], p[1], c.beta, p[2], w, ws, nullptr);
    imd_test_set_hw_own(0);
    (void)imd_test_set_k5_crt(-1);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
  }
  unsigned long long wrong = 0;
  if (st == IMD_STATUS_SUCCESS) {
    if (corrupt) {
      double v = 0;
      CK(cudaMemcpy(&v, p[2] + T[2].span - 1, 8, cudaMemcpyDeviceToHost));
      v += 1;
      CK(cudaMemcpy(p[2] + T[2].span - 1, &v, 8, cudaMemcpyHostToDevice));
    }
    CK(cudaMemset(cnt, 0, 8));
    k_check<<<kBlocks, kBlockThreads>>>(p[2], T[2], c.alpha * sum, c.beta, cnt);
    CK(cudaGetLastError());
    CK(cudaMemcpy(&wrong, cnt, 8, cudaMemcpyDeviceToHost));
  }
  if (plan) (void)imd_plan_destroy(plan);
  for (double* q : p) CK(cudaFree(q));
  if (w) CK(cudaFree(w));
  CK(cudaFree(cnt));
  const bool ok = st == IMD_STATUS_SUCCESS && wrong == (corrupt ? 1u : 0u);
  static const char* const tiles[] = {"128x128", "64x128", "64x64", "128x64", "32x64"};
  std::printf("%s  %s: %s,%s->%s elements A %lld B %lld C %lld, %.1f GB, tile %s, %.1f ms, %s, wrong %llu\n",
              ok ? "ok  " : "FAIL", name.c_str(), c.a, c.b, c.c, static_cast<long long>(T[0].n),
              static_cast<long long>(T[1].n), static_cast<long long>(T[2].n), need * 1e-9,
              tile >= 0 && tile < 5 ? tiles[tile] : "?", ms, imd_status_string(st), wrong);
  std::fflush(stdout);
  return ok ? kOk : kFail;
}

}  // namespace

int main(int argc, char** argv) {
  const char* only = argc > 1 ? argv[1] : "";
  constexpr int64_t G = int64_t{1} << 31;
  const std::vector<Case> cases = {
      // the program itself, on any card: a strided A, beta, slabs
      {"small", "ik", "jk", "ij", {{'i', 300}, {'j', 200}, {'k', 100}}, {2, 701}, 48, 3, -2, false, false},
      {"small_affine", "ik", "jk", "ij", {{'i', 300}, {'j', 200}, {'k', 100}}, {}, 0, 1, 0, true, false},
      // A over 2^32 elements: row * ld, then k * ld, then a slab that starts past 2^31
      {"a_row", "ik", "jk", "ij", {{'i', 135168}, {'j', 512}, {'k', 32768}}, {}, 0, 1, 0, true, true},
      {"a_col", "ki", "jk", "ij", {{'i', 135168}, {'j', 512}, {'k', 32768}}, {}, 0, 1, 0, true, true},
      {"a_col_slab", "ki", "jk", "ij", {{'i', 135168}, {'j', 512}, {'k', 32768}}, {}, 16384, 1, 0, false, true},
      // a leading dimension over 2^32
      {"a_ld", "ik", "jk", "ij", {{'i', 2}, {'j', 512}, {'k', 32768}}, {2 * G + 4096, 1}, 0, 1, 0, true, true},
      {"a_ld_64x64", "ik", "jk", "ij", {{'i', 2}, {'j', 512}, {'k', 32768}}, {2 * G + 4096, 1}, 0, 1, 0, false, true, 2},
      // both pack kernels: the source over 2^32 elements, the packed slab over 2^31
      {"pack_k_slow", "kaib", "jk", "abij", {{'k', 8192}, {'a', 96}, {'i', 60}, {'b', 96}, {'j', 64}}, {}, 4096, 1, 0, false, true},
      {"pack_k_fast", "iabk", "jk", "abij", {{'k', 8192}, {'a', 96}, {'i', 60}, {'b', 96}, {'j', 64}}, {}, 4096, 1, 0, false, true},
      // C over 2^31 elements, as a matrix and scattered
      // (k = 15: stage 1, then the own kernel; k = 32: the own kernel's 128x64 on sm_90)
      {"c_mat", "ik", "jk", "ij", {{'i', 49408}, {'j', 49152}, {'k', 15}}, {}, 0, 3, -2, true, true},
      {"c_mat_k32", "ik", "jk", "ij", {{'i', 49408}, {'j', 49152}, {'k', 32}}, {}, 0, 3, -2, false, true},
      {"c_scatter", "abk", "kcd", "cadb", {{'a', 222}, {'b', 222}, {'c', 222}, {'d', 222}, {'k', 32}}, {}, 0, 3, -2, false, true},
      // two column chunks, the second from element 2.416e9 of B; with A packed the own kernel
      // gets the tile of the default rule (128 wide on H100: the tile that straddles the border)
      {"cols", "ik", "jk", "ij", {{'i', 65}, {'j', 4194340}, {'k', 576}}, {}, 0, 3, -2, true, true},
      {"cols_packed", "ik", "jk", "ij", {{'i', 65}, {'j', 4194340}, {'k', 576}}, {2, 131}, 0, 3, -2, false, true},
      // two batch chunks, the second from element 2.28e9 of A
      {"batch", "bik", "bjk", "bij", {{'b', 70000}, {'i', 64}, {'j', 16}, {'k', 544}}, {}, 0, 1, 0, true, true},
      // a free index as a batch (DESIGN §6i.2): B over 2^31 elements; then a free group over 2^31,
      // which one GEMM could not take
      {"free_batch", "aqb", "pq", "apb", {{'a', 16384}, {'q', 128}, {'b', 1200}, {'p', 16}}, {}, 0, 3, -2, true, true},
      {"free_limit", "aqb", "pq", "apb", {{'a', 33554432}, {'b', 65}, {'q', 2}, {'p', 1}}, {}, 0, 1, 0, false, true},
      // the largest K of one GEMM, and slabs beyond it
      {"k_max", "k", "k", "", {{'k', G - 16}}, {}, 0, 1, 0, false, true},
      {"k_max_64x64", "k", "k", "", {{'k', G - 16}}, {}, 0, 1, 0, false, true, 2},
      {"k_slabs", "k", "k", "", {{'k', G + 40}}, {}, int64_t{1} << 30, 1, 0, false, true},
      // emulated: n = 2^31 + 4096, about 97 GB
      {"emu_small", "k", "kpq", "pq", {{'k', 2}, {'p', 4099}, {'q', 40}}, {}, 0, 3, -2, true, false, -1, 2, {4099, 1, 0}},
      {"emu_n", "k", "kpq", "pq", {{'k', 2}, {'p', 524289}, {'q', 4096}}, {}, 0, 1, 0, true, true, -1, 2, {524289, 1, 0}},
  };
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  std::printf("device %s, %.1f GB\n", prop.name, prop.totalGlobalMem * 1e-9);
  imd_handle_t h = nullptr;
  if (imd_create(&h) != IMD_STATUS_SUCCESS) return 1;
  int n[3] = {0, 0, 0}, large_run = 0;
  int fp64_ratio = 0;  // FP32 over FP64 throughput
  CK(cudaDeviceGetAttribute(&fp64_ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, 0));
  for (const Case& c : cases) {
    if (std::strncmp(c.name, only, std::strlen(only)) != 0) continue;
    if (std::strncmp(c.name, "k_", 2) == 0 && fp64_ratio > 8 && std::strncmp(only, "k_", 2) != 0) {
      std::printf("skip  %s: one tile on one SM, FP64 at 1/%d of FP32: too slow here\n", c.name, fp64_ratio);
      ++n[kSkip];
      continue;
    }
    for (int own = 0; own <= (c.own ? 1 : 0); ++own) {
      const Result r = run_one(h, c, own != 0, false);
      ++n[r];
      large_run += c.large && r != kSkip;
    }
    if (!c.large) ++n[run_one(h, c, false, true)];
  }
  (void)imd_destroy(h);
  std::printf("test_hwgemm_sizes: %d ok, %d failed, %d skipped (%d large cases run)\n", n[kOk], n[kFail],
              n[kSkip], large_run);
  if (n[kFail]) return 1;
  return large_run || n[kSkip] == 0 ? 0 : 77;
}
