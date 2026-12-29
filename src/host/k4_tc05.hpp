// The B200 (tcgen05) K4 backend, host side: which devices may run it, which launches it may serve (legality), and how a
// plan gets it (issue 109, Step 5; design: immerdink-eval analysis/20261210-b200/v2/design-k4-v0.md). CUDA-free, header
// only (C++17), so the CPU test (tests/test_k4_tc05_select.cpp) and the CUDA side (src/gemm_k4.cu, src/k4/sm100/) read one
// definition.
//
// Like the Hopper backend (host/k4_wgmma.hpp), it is a second implementation of ONE K4 launch: same launch structure,
// same launch count, same plan host bytes; the mma.sync K4 stays the fallback of every launch it does not serve, and both
// write the same W bytes (integer accumulation: the order of the sums cannot change them). Unlike it, there is no
// profitability rule yet (no B200 measurement exists): the backend runs only when a test or benchmark forces it
// (kK4BackendTc05 request -> kK4BackendTc05Forced plan), and the library never picks it by itself.
//
// Version 0 kernel (src/k4/sm100/): tcgen05.mma cta_group::1 kind::i8, CTA tile 128 x 256 x 128, cluster 1 x 1, CUTLASS
// 4.8's sm100 mainloop and scheduler, the K4 epilogue of src/k4/sm100/epilogue_row.cuh. The 1-SM tile in a cluster of one
// is the shape that cannot deadlock on TMEM allocation beside another kernel whatever the hardware does (spec/TmemAlloc.tla).
#pragma once

#include <cstdint>

#include "host/k4_wgmma.hpp"  // K4Backend, the request values, K4WgmmaLaunch (the launch description both backends take)

namespace imd::detail {

// ---- device --------------------------------------------------------------------------------------------------
// tcgen05 exists in sm_100a code; the backend's image is built for 100a-real only, which runs on compute capability 10.0
// alone (B200, GB200), not on 10.3 (B300) or 11.x / 12.x. The table set does not matter: no table set has evidence for it,
// and a forced-only backend needs no profitability row. The probe (gemm_k4.cu) also checks the image the device loads.
constexpr int kK4Tc05Binary = 100;
constexpr bool k4_tc05_device_ok(int32_t cc_major, int32_t cc_minor) { return cc_major == 10 && cc_minor == 0; }

// The backend a plan runs, all backends: the tcgen05 request on a device that has it gives the forced tcgen05 plan; anything
// else is the Hopper rule (k4_backend_resolve, which turns the tcgen05 request into mma.sync).
constexpr int32_t k4_backend_resolve_all(int32_t override_backend, bool wgmma_available, bool wgmma_class_default, bool tc05_available) {
  if (override_backend == kK4BackendTc05) return tc05_available ? kK4BackendTc05Forced : kK4BackendMma;
  return k4_backend_resolve(override_backend, wgmma_available, wgmma_class_default);
}

// ---- tile ----------------------------------------------------------------------------------------------------
constexpr int kK4Tc05Variants = 1;
constexpr int kK4Tc05TileM = 128, kK4Tc05TileN = 256, kK4Tc05TileK = 128;

struct K4Tc05Pick {
  int variant = -1;       // -1: not served (the mma.sync K4 runs this launch)
  const char* why = "";   // the reason a launch is not served (tests, benchmark records)
};

// LEGALITY: can the tcgen05 kernel produce exactly this launch's W bytes? The TMA rules of k4_wgmma_illegal (16-byte bases,
// strides multiples of 16 below 2^40, no overlapping operand planes), the epilogue's 16-byte stores (W base, ldw and plane
// stride multiples of 16, n a multiple of 16), CUTLASS's 32-bit tile arithmetic for this tile (no cluster rounding), and
// v0's scope: store-mod launches only (an add-mod launch, the K chunks after the first when k_hat > 131,008, runs on
// mma.sync, which writes the same bytes).
constexpr const char* k4_tc05_illegal(const K4WgmmaLaunch& L, bool add) {
  if (add) return "add-mod launch (v0 serves store-mod only)";
  if (L.m < 1 || L.nc < 1 || L.kc < 1 || L.zc < 1) return "empty launch";
  if (L.m > INT32_MAX || L.nc > INT32_MAX || L.kc > INT32_MAX) return "extent beyond int32";
  if (L.zc > 65535) return "batch count beyond 65535";
  if (L.k_hat % 16 != 0 || L.kc % 16 != 0 || L.nc % 16 != 0 || L.n_hat % 16 != 0) return "extent or stride not a multiple of 16";
  if (L.k_hat < L.kc) return "chunk longer than the row";
  if (L.k_hat >= kTmaStrideLimit || L.batch_a >= kTmaStrideLimit || L.batch_b >= kTmaStrideLimit) return "TMA stride limit (2^40)";
  if (L.batch_a % 16 != 0 || L.batch_b % 16 != 0) return "operand batch stride not a multiple of 16";
  if (L.batch_a < L.m * L.k_hat || L.batch_b < L.n_hat * L.k_hat) return "overlapping operand planes";
  if (L.a % 16 != 0 || L.b % 16 != 0) return "operand base not 16-byte aligned";
  if (L.w % 16 != 0 || L.plane_w % 16 != 0 || L.plane_w < L.m * L.n_hat) return "W base or plane stride";
  const int64_t tm = (L.m + kK4Tc05TileM - 1) / kK4Tc05TileM, tn = (L.nc + kK4Tc05TileN - 1) / kK4Tc05TileN;
  if (tm * tn * L.zc > INT32_MAX) return "tile count beyond int32";
  return nullptr;
}

// The choice: forced-only. Not forced -> not served (no profitability rule); forced -> legality, then the one variant.
constexpr K4Tc05Pick k4_tc05_pick(const K4WgmmaLaunch& L, bool add, bool force) {
  K4Tc05Pick p;
  if (!force) {
    p.why = "no profitability rule (forced-only backend)";
    return p;
  }
  if (const char* bad = k4_tc05_illegal(L, add)) {
    p.why = bad;
    return p;
  }
  p.variant = 0;
  p.why = "forced";
  return p;
}

}  // namespace imd::detail
