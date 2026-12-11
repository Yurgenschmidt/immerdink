// The K4 epilogue arithmetic of the B200 tcgen05 backend (issue 109, Step 5): one thread's 32 consecutive accumulators of one
// output row, reduced mod p and stored as 32 bytes of the W plane.
//
// Why this shape. A tcgen05.mma accumulator lives in tensor memory (TMEM), row m of a 128-row tile at TMEM lane m. The
// instruction tcgen05.ld.32x32b.x32 gives each thread of a warp one lane (one output row) and 32 consecutive columns of it
// (PTX ISA 9.7.18.8.1; tests/test_tc05_tmem.cu checks CuTe's copy atom against that). So, unlike the mma.sync and wgmma
// epilogues (src/kernels/k4_gemm.cuh, src/k4/hopper/epilogue_wg.cuh), a thread already holds 32 contiguous bytes of W: no
// quad transpose, two 16-byte stores, each a full half of a 32-byte sector.
//
// The arithmetic is the other epilogues': mod_p_fold (src/device/modp.hpp, issue 58) or, with IMD_K4_EPI_FOLD = 0, the
// Barrett reduction, and a mask for p = 256; add-mod adds the old byte first. Nothing here needs sm_100, so
// tests/test_tc05_epilogue.cu runs this function on any sm_80+ GPU against a host reference (the "4090 epilogue
// known-answer test" of plan-v2 Step 4).
#pragma once

#include <cstdint>

#include "device/constants.cuh"

namespace imd::kernels {

#ifndef IMD_K4_EPI_FOLD
#  define IMD_K4_EPI_FOLD 1
#endif

struct Tc05RowEpilogue {
  static constexpr bool kFoldEpi = IMD_K4_EPI_FOLD != 0;

  // acc[j] is column col + j of the row; dst = the W byte of that column (16-byte aligned: col is a multiple of 32, the
  // plane base, row stride ldw and plane stride are multiples of 16). lo_ok / hi_ok: columns col..col+15 / col+16..col+31
  // lie inside the matrix (and the row does); n is a multiple of 16, so a half is either all in or all out.
  // mod / bias / magic / fold: the modulus' constants (c_tables, c_fold of src/device/constants.cuh).
  template <bool kAdd>
  __device__ __forceinline__ static void store32(const int32_t (&acc)[32], uint8_t* dst, bool lo_ok, bool hi_ok, uint32_t mod,
                                                 uint32_t bias, uint64_t magic, imd::device::FoldConsts fold) {
    if (mod == 256u)
      body<kAdd, true>(acc, dst, lo_ok, hi_ok, 0u, 0u, 0u, fold);
    else
      body<kAdd, false>(acc, dst, lo_ok, hi_ok, 0u - mod, bias, magic, fold);
  }

 private:
  template <bool kAdd, bool k256>
  __device__ __forceinline__ static void body(const int32_t (&acc)[32], uint8_t* dst, bool lo_ok, bool hi_ok, uint32_t neg_p,
                                              uint32_t bias, uint64_t magic, [[maybe_unused]] imd::device::FoldConsts fold) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (!(h == 0 ? lo_ok : hi_ok)) continue;
      uint4* const out = reinterpret_cast<uint4*>(dst + 16 * h);
      uint32_t old[4] = {0u, 0u, 0u, 0u};
      if constexpr (kAdd) {
        const uint4 o = *out;
        old[0] = o.x, old[1] = o.y, old[2] = o.z, old[3] = o.w;
      }
      uint32_t w[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t q[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          int32_t x = acc[16 * h + 4 * k + e];
          if constexpr (kAdd) x += static_cast<int32_t>((old[k] >> (8 * e)) & 255u);
          if constexpr (k256)
            q[e] = static_cast<uint32_t>(x) & 255u;
          else if constexpr (kFoldEpi)
            q[e] = imd::device::mod_p_fold(x, bias, fold, 0u - neg_p);
          else
            q[e] = imd::device::mod_p_barrett_neg(x, neg_p, bias, magic);
        }
        w[k] = __byte_perm(__byte_perm(q[0], q[1], 0x0040), __byte_perm(q[2], q[3], 0x0040), 0x5410);  // bytes q0 q1 q2 q3
      }
      *out = make_uint4(w[0], w[1], w[2], w[3]);
    }
  }
};

}  // namespace imd::kernels
