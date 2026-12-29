// Known-answer test of the B200 tcgen05 K4 epilogue arithmetic on any sm_80+ GPU (issue 109, Step 4 / 5).
//
// tcgen05 cannot run here, but the accumulator order its epilogue sees is data: tcgen05.ld.32x32b.x32 gives thread t of the
// epilogue's 128 threads TMEM lane t (output row t) and 32 consecutive columns per load (tests/test_tc05_tmem.cu checks
// CuTe's atom against the PTX text). This test places a random integer matrix in registers in that order and runs
// Tc05RowEpilogue (src/k4/sm100/epilogue_row.cuh) chunk by chunk, as the kernel does; it places the same matrix in the
// production mma.sync fragment order and runs K4Gemm's own epilogue. Both must write the same u8 plane, equal to the
// host reference ((acc 2^-32 [+ W]) mod p; p = 256 without the factor: DESIGN §3.5), for every modulus (p = 256 included), store and add mode, with partial rows and
// column halves (n a multiple of 16), and leave every byte outside (m, n) untouched.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#include "cutlass/gemm/gemm.h"
#include "device/constants.cuh"
#include "host/k4_config.hpp"
#include "k4/sm100/epilogue_row.cuh"
#include "kernels/k4_gemm.cuh"

namespace {

#define CUDA_CHECK(x)                                                                        \
  do {                                                                                       \
    const cudaError_t e_ = (x);                                                              \
    if (e_ != cudaSuccess) {                                                                 \
      std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
      std::exit(2);                                                                          \
    }                                                                                        \
  } while (0)

using G = imd::kernels::K4Gemm<cutlass::gemm::GemmShape<128, 256, 64>, cutlass::gemm::GemmShape<64, 64, 64>, 3>;
constexpr int kM = 128, kN = 256;  // the tcgen05 v0 tile (1-SM 128 x 256) and the mma.sync tile
static_assert(G::kThreads == 256 && G::WarpCount::kM == 2 && G::kMi == 4 && G::kNj == 8, "tile geometry");

template <bool kAdd>
__global__ void prod_kernel(G::Params p, const int32_t* acc, uint8_t* plane, int l) {
  G::Tile tile{0, 0, 0, l};
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, t = lane & 3;
  const int wm = warp % G::WarpCount::kM, wn = warp / G::WarpCount::kM;
  G::Mma::FragmentC f;
#pragma unroll
  for (int mi = 0; mi < G::kMi; ++mi)
#pragma unroll
    for (int nj = 0; nj < G::kNj; ++nj)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          f[4 * (mi + nj * G::kMi) + 2 * h + e] = acc[(wm * 64 + 16 * mi + 8 * h + g) * kN + wn * 64 + 8 * nj + 2 * t + e];
  p.W = plane;
  G::epilogue<kAdd>(p, tile, f, warp, lane);
}

// The tcgen05 order: 128 threads, thread t = TMEM lane t = row t; per chunk c, register j = column 32 c + j.
template <bool kAdd>
__global__ void tc05_kernel(const int32_t* acc, uint8_t* plane, int l, int m, int n) {
  const int row = threadIdx.x;
  const uint32_t mod = imd::device::c_tables.moduli[l];
#pragma unroll 1
  for (int c = 0; c < kN / 32; ++c) {
    int32_t r[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) r[j] = acc[row * kN + 32 * c + j];
    const int col = 32 * c;
    imd::kernels::Tc05RowEpilogue::store32<kAdd>(r, plane + int64_t(row) * kN + col, row < m && col < n, row < m && col + 16 < n,
                                                 mod, imd::device::c_tables.epi[l]);
  }
}

int fails = 0;

// 2^-32 mod p by search (1 for p = 256): the factor a stored byte of W carries (DESIGN 3.5), without the constants under test.
int inv_two32(int p) {
  if (p == 256) return 1;
  for (int x = 1; x < p; ++x)
    if ((int64_t{1} << 32) % p * x % p == 1) return x;
  return 0;
}

template <bool kAdd>
void run_case(int l, int m, int n, std::mt19937_64& rng) {
  namespace c = imd::constants;
  const int p = int(c::kTables.moduli[l]);
  const int64_t lo = c::kTables.epi_vmin[l], inv = inv_two32(p);
  const int64_t hi = c::kTables.epi_vmax[l] - (kAdd ? (p - 1) * int64_t(c::kTables.epi[l].j) : 0);  // room for the old byte
  std::vector<int32_t> acc(kM * kN);
  std::vector<uint8_t> old(kM * kN), want(kM * kN, 0xEE);
  std::uniform_int_distribution<int64_t> d(lo, hi);
  for (int i = 0; i < kM; ++i)
    for (int j = 0; j < kN; ++j) {
      const int64_t v = (rng() % 7 == 0) ? (rng() % 2 ? lo : hi) : d(rng);  // edge values often, uniform otherwise
      acc[i * kN + j] = int32_t(v);
      old[i * kN + j] = uint8_t(rng() % 5 == 0 ? p - 1 : int(rng() % p));  // the largest byte often: hi and p - 1 reach epi_vmax
      if (i < m && j < n) want[i * kN + j] = uint8_t((((v % p) + p) % p * inv + (kAdd ? old[i * kN + j] : 0)) % p);
    }
  int32_t* dacc;
  uint8_t *pa, *pb;
  CUDA_CHECK(cudaMalloc(&dacc, acc.size() * 4));
  CUDA_CHECK(cudaMalloc(&pa, old.size()));
  CUDA_CHECK(cudaMalloc(&pb, old.size()));
  CUDA_CHECK(cudaMemcpy(dacc, acc.data(), acc.size() * 4, cudaMemcpyHostToDevice));
  const std::vector<uint8_t> init = kAdd ? old : std::vector<uint8_t>(old.size(), 0xEE);
  CUDA_CHECK(cudaMemcpy(pa, init.data(), init.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(pb, init.data(), init.size(), cudaMemcpyHostToDevice));
  G::Params gp = G::make_params(m, n, 64, 64, 64, kN, 1, 1);
  G::set_call(gp, nullptr, nullptr, nullptr, 0, 0, 0, l, 1, 0);
  prod_kernel<kAdd><<<1, 256>>>(gp, dacc, pa, l);
  tc05_kernel<kAdd><<<1, kM>>>(dacc, pb, l, m, n);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<uint8_t> ga(old.size()), gb(old.size());
  CUDA_CHECK(cudaMemcpy(ga.data(), pa, ga.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(gb.data(), pb, gb.size(), cudaMemcpyDeviceToHost));
  size_t bad_prod = 0, bad_tc = 0, differ = 0;
  for (int i = 0; i < kM; ++i)
    for (int j = 0; j < kN; ++j) {
      const size_t k = size_t(i) * kN + j;
      const uint8_t expect = (i < m && j < n) ? want[k] : init[k];  // bytes outside (m, n) keep their initial value
      bad_prod += ga[k] != expect;
      bad_tc += gb[k] != expect;
      differ += ga[k] != gb[k];
    }
  if (bad_prod || bad_tc || differ) {
    std::fprintf(stderr, "FAIL modulus %d (p = %d) %s m=%d n=%d: production wrong %zu, tcgen05-order wrong %zu, differ %zu\n", l, p,
                 kAdd ? "add" : "store", m, n, bad_prod, bad_tc, differ);
    ++fails;
  }
  cudaFree(dacc);
  cudaFree(pa);
  cudaFree(pb);
}

}  // namespace

int main() {
  std::mt19937_64 rng(20261210);
  int cases = 0;
  // full tile; partial rows; n ending on a 16-column half (240, 208), on a chunk boundary (192, 32) and inside the first half (16)
  for (int l = 0; l < imd::constants::kNMax; ++l)
    for (const auto& mn : {std::pair<int, int>{kM, kN}, {100, 240}, {61, 16}, {128, 192}, {1, 208}, {127, 32}}) {
      run_case<false>(l, mn.first, mn.second, rng);
      run_case<true>(l, mn.first, mn.second, rng);
      cases += 2;
    }
  if (fails) {
    std::fprintf(stderr, "%d of %d cases FAILED\n", fails, cases);
    return 1;
  }
  std::printf("PASS  %d cases: the tcgen05-order epilogue and K4's own epilogue write the same bytes, equal to the host reference\n", cases);
  return 0;
}
