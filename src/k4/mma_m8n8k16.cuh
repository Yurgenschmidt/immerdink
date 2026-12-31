// K4's multiply-add for architectures without the INT8 m16n8k32 instruction (the sm_75 test build, DESIGN §6h.7).
//   Decides  the instructions behind CUTLASS's 16x8x32 int8 Mma: four m8n8k16 (mma.sync, sm_75). Nothing else of K4 changes.
//   Reads    nothing: k4_cfg.cuh selects it by the operator tag SaturateM8n8k16.
//   Limits   equal to one m16n8k32 only while no partial sum leaves int32, which the K-chunks of K_c' guarantee (DESIGN §3.5,
//            proofs/Proofs/Chunk.lean tree_chunk_eq_sum). Not tuned.
#pragma once

#include "cutlass/arch/mma.h"

namespace imd::kernels {
struct SaturateM8n8k16 {};  // the operator tag: OpMultiplyAddSaturate, done by m8n8k16
}  // namespace imd::kernels

namespace cutlass::arch {
template <>
struct Mma<gemm::GemmShape<16, 8, 32>, 32, int8_t, layout::RowMajor, int8_t, layout::ColumnMajor, int,
           layout::RowMajor, imd::kernels::SaturateM8n8k16>
    : Mma<gemm::GemmShape<16, 8, 32>, 32, int8_t, layout::RowMajor, int8_t, layout::ColumnMajor, int,
          layout::RowMajor, OpMultiplyAddSaturate> {  // the shapes and fragments; its operator() is empty below sm_80
  using Operator = imd::kernels::SaturateM8n8k16;
  using Part = Mma<gemm::GemmShape<8, 8, 16>, 32, int8_t, layout::RowMajor, int8_t, layout::ColumnMajor, int,
                   layout::RowMajor, OpMultiplyAddSaturate>;

  // The registers of a lane, g = lane / 4 (PTX ISA 9.7.16.5.3, 9.7.16.5.10; the position within a group of four lanes
  // means the same in both shapes). For the row half h and the inner half q (0, 1 each):
  //   A[h + 2 q]               row g + 8 h, inner positions 16 q .. 16 q + 15
  //   B[q]                     column g, the same inner positions
  //   C, D[2 h], [2 h + 1]     row g + 8 h
  // So D_h = C_h + A[h] B[0] + A[h + 2] B[1]. d may be c: half h reads C_h before it writes D_h, and no other half.
  CUTLASS_HOST_DEVICE void operator()(FragmentC& d, FragmentA const& a, FragmentB const& b,
                                      FragmentC const& c) const {
    auto const* A = reinterpret_cast<Part::FragmentA const*>(&a);
    auto const* B = reinterpret_cast<Part::FragmentB const*>(&b);
    auto const* C = reinterpret_cast<Part::FragmentC const*>(&c);
    auto* D = reinterpret_cast<Part::FragmentC*>(&d);
    CUTLASS_PRAGMA_UNROLL
    for (int h = 0; h < 2; ++h) {
      Part::FragmentC t;
      Part()(t, A[h], B[0], C[h]);
      Part()(D[h], A[h + 2], B[1], t);
    }
  }
};
}  // namespace cutlass::arch
