// C ABI entry points of libimmerdink (docs/DESIGN.md §6). No exception crosses this
// boundary. Argument checks, lowering, legality, the RN acceptance rule and all sizing are
// libimmerdink_host's (src/host/analysis.hpp, DESIGN §6a), the code behind
// imd_workspace_size and the host queries; this file adds the device-side plan parts.
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <vector>

#include <cuda_runtime_api.h>

#include "host/analysis.hpp"
#include "device_state.hpp"
#include "host/checked.hpp"
#include "host/seq_config.hpp"
#include "immerdink/detail/constants.hpp"
#include "immerdink/immerdink.h"
#include "host/k4_wgmma.hpp"
#include "host/k4_tc05.hpp"
#include "hwgemm.hpp"
#include "k4/k4_ops.hpp"
#include "plan.hpp"
#if defined(IMMERDINK_PROFILE) && IMMERDINK_PROFILE
#  include "profile_hooks.h"
#endif

struct imd_handle_st {
  int device = 0;
};

// v1.7 (DESIGN §6b): a pack handle. Immutable after imd_pack_create: the descriptor's tensor
// (labels by position for plans, extents and strides for imd_pack's aliasing check), its
// lowering (key, layout) and the launch data of imd_pack. No GPU work reads it.
struct imd_pack_s {
  imd::detail::TensorCopy tensor;
  imd::detail::PackLowered pl;
  imd::detail::ExecPlan exec;
  explicit imd_pack_s(const imd_tensor_t& t) : tensor(t) {}
};

// The plan record is defined in host/plan_data.hpp (CUDA-free, so that libimmerdink_host
// can size it); its destructor frees the IMD_VEC_RESIDENT device vectors.
imd_plan_st::~imd_plan_st() {
  if (exec.vec_dev != nullptr) cudaFree(exec.vec_dev);
}

namespace {

using imd::detail::Analysis;
using imd::detail::Lowered;
using imd::detail::TensorCopy;
namespace c = imd::constants;

bool aligned(const void* p, uintptr_t a) { return (reinterpret_cast<uintptr_t>(p) & (a - 1)) == 0; }

// §5 row 6: the bytes a strided FP64 tensor can address, [lo, hi), or none (lo == hi) for
// an empty tensor or a null pointer. Extent-1 modes contribute nothing; a rank-0 tensor
// is one element. Exact in 128 bits (spans fit int64 by row 5).
using imd::detail::i128;
struct ByteInterval {
  i128 lo = 0, hi = 0;
};
ByteInterval byte_interval(const TensorCopy& t, const void* p) {
  ByteInterval r;
  if (p == nullptr) return r;
  i128 neg = 0, pos = 0;
  for (size_t d = 0; d < t.extent.size(); ++d) {
    if (t.extent[d] == 0) return r;
    const i128 span = static_cast<i128>(t.stride[d]) * (t.extent[d] - 1);
    (span < 0 ? neg : pos) += span;
  }
  const i128 base = static_cast<i128>(reinterpret_cast<uintptr_t>(p));
  r.lo = base + 8 * neg;
  r.hi = base + 8 * pos + 8;
  return r;
}
bool overlap(const ByteInterval& x, const ByteInterval& y) {
  return x.lo < x.hi && y.lo < y.hi && x.lo < y.hi && y.lo < x.hi;
}
// [p, p + n), or none for a null pointer or n = 0 (a workspace, a packed buffer).
ByteInterval bytes_at(const void* p, uint64_t n) {
  ByteInterval r;
  if (p == nullptr || n == 0) return r;
  r.lo = static_cast<i128>(reinterpret_cast<uintptr_t>(p));
  r.hi = r.lo + static_cast<i128>(n);
  return r;
}

// §6b.5 step 1 of imd_contract_packed (and imd_contract_to_pack): the operands against the plan's
// slots. role[x]: the post-swap role of the caller's operand x. An in-line slot takes no packed
// operand; a packed slot needs a handle with the slot's key (a host-only compare of O(rank) words).
imd_status_t slot_check(const imd_plan_st* plan, const imd_operand_t* const op[2], int role[2]) {
  for (int x = 0; x < 2; ++x) {
    role[x] = (x == 0) != plan->exec.swapped ? 0 : 1;
    if (plan->slot_key[x].empty()) {
      if (op[x]->packed != nullptr || op[x]->pack != nullptr) return IMD_STATUS_PACK_MISMATCH;
    } else if (op[x]->pack == nullptr || op[x]->pack->pl.key != plan->slot_key[x]) {
      return IMD_STATUS_PACK_MISMATCH;
    }
  }
  return IMD_STATUS_SUCCESS;
}

}  // namespace

// For src/test_hooks.cpp (same library, not exported): the plan's execution data.
namespace imd::detail {
const ExecPlan* exec_of(imd_plan_t plan) { return plan == nullptr ? nullptr : &plan->exec; }
const ExecPlan* exec_of_pack(imd_pack_t pack) { return pack == nullptr ? nullptr : &pack->exec; }
PackSource pack_source_of(imd_pack_t pack) {
  return {static_cast<int32_t>(pack->tensor.label.size()), pack->tensor.label.data(), &pack->pl};
}
int& fused_override() {
  static int v = -1;  // test hooks (-1, 0, 2, 3, 6: test_hooks.cpp); bench hook (-1, 0, 4, 5, 7: imd_prof_set_fused)
  return v;
}
}  // namespace imd::detail

extern "C" {

imd_status_t imd_create(imd_handle_t* handle) {
  if (handle == nullptr) return IMD_STATUS_INVALID_VALUE;
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) return IMD_STATUS_CUDA_ERROR;
  auto* h = new (std::nothrow) imd_handle_st{device};
  if (h == nullptr) return IMD_STATUS_ALLOC_FAILED;
  *handle = h;
  return IMD_STATUS_SUCCESS;
}

imd_status_t imd_destroy(imd_handle_t handle) {
  delete handle;
  return IMD_STATUS_SUCCESS;
}

imd_status_t imd_device_info(imd_handle_t handle, imd_device_info_t* info) {
  if (handle == nullptr || info == nullptr || info->struct_size < sizeof(imd_device_info_t))
    return IMD_STATUS_INVALID_VALUE;
  int device = 0;
  imd_device_info_t r;
  if (cudaGetDevice(&device) != cudaSuccess ||
      imd::detail::device_state(device, &r) != cudaSuccess) {
    cudaGetLastError();
    return IMD_STATUS_CUDA_ERROR;
  }
  const auto caller_size = info->struct_size;   // a caller built against a later header keeps its own size field
  std::memcpy(info, &r, sizeof r);
  info->struct_size = caller_size;
  return IMD_STATUS_SUCCESS;
}

imd_status_t imd_plan_info(imd_plan_t plan, imd_device_info_t* info) {
  if (plan == nullptr || info == nullptr || info->struct_size < sizeof(imd_device_info_t))
    return IMD_STATUS_INVALID_VALUE;
  const auto caller_size = info->struct_size;
  std::memcpy(info, &plan->info, sizeof plan->info);
  info->struct_size = caller_size;
  return IMD_STATUS_SUCCESS;
}

}  // extern "C"

namespace {

// The instruction-sequence set of the current device's class for imd_pack: what plan_create gives a plan
// on that device. Two attribute queries, not device_state: imd_pack_create does no device work and does not
// judge the device (immerdink.h). If a query fails, the baseline set (0); every set writes the same bytes.
uint16_t current_device_seq() {
  int device = 0, major = 0, minor = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return static_cast<uint16_t>(imd::detail::seq_default_for(major, minor));
}

// imd_plan_create and imd_plan_create_packed (src: the packs of the caller's A and B, or null).
imd_status_t plan_create(imd_handle_t handle, const imd_tensor_t* A, const imd_tensor_t* B,
                         const imd_tensor_t* C, const imd_options_t* options,
                         const imd::detail::PackSource* const src[2], imd_plan_t* plan) {
  if (handle == nullptr || plan == nullptr) return IMD_STATUS_INVALID_VALUE;
  try {
    Analysis an;
    // §5 rows 1-5, then (v1.7) the packs' keys and the adopted orders (libimmerdink_host).
    if (const imd_status_t st = imd::detail::analyze_packed(A, B, C, options, src, &an);
        st != IMD_STATUS_SUCCESS)
      return st;
    // §3.2 RN acceptance, the GEMM view and every plan-time constant: libimmerdink_host.
    imd::detail::ExecPlan pd;
    if (const imd_status_t st = imd::detail::plan_data(an, &pd); st != IMD_STATUS_SUCCESS)
      return st;
    const bool emulated = imd::detail::emulates(pd);  // K4 parameters needed
    auto p = std::make_unique<imd_plan_st>(an.options, an.lowered, *A, *B, *C);
    p->slot_key[0] = an.packed.key[0];  // v1.7: the packed slots' keys, copied
    p->slot_key[1] = an.packed.key[1];
    imd::detail::ExecPlan& e = p->exec;
    e = std::move(pd);
    // Issue 18: the device class and the kind of code the library's kernels run as on it. An
    // unusable device fails here, at plan creation, with NOT_SUPPORTED (info: imd_device_info).
    // A plan of an empty GEMM touches no CUDA (imd_contract returns SUCCESS without a device): no device query, no probe, info stays zero.
    if (e.path != imd::detail::Path::kNoop) {
      int device = 0;
      if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return IMD_STATUS_CUDA_ERROR;
      }
      if (imd::detail::device_state(device, &p->info) != cudaSuccess) {
        cudaGetLastError();
        return IMD_STATUS_CUDA_ERROR;
      }
      if (p->info.status == IMD_PLAN_UNSUPPORTED) return IMD_STATUS_NOT_SUPPORTED;
      e.sms = p->info.device.sm_count;
      e.smem_max = static_cast<int32_t>(p->info.device.smem_optin_bytes);
      e.seq = static_cast<uint16_t>(imd::detail::seq_default_for(p->info.device.cc_major, p->info.device.cc_minor));  // issue 21: this device class's instruction sequences
      e.l2_bytes = static_cast<int64_t>(p->info.device.l2_bytes);
    } else {
      p->info.struct_size = sizeof p->info;
    }
    // Issue 21 (klstarve, klstrided): the KL operands by this device class's rule and SM count (plan_data used the
    // reference class and count), then the hooks, which keep precedence. Test hook only: 0 = no fused launch at all;
    // 2 / 3 = KL for both operands of every emulated plan (3: with 64-row KL tiles). Benchmark hooks 4 / 5 / 7 start
    // from the v1.6 rule (table -1: KL for every in-line operand of a plan without KF), so a duel stays meaningful
    // when the device's rule already dropped an operand.
    if (emulated) e.fused_large = imd::detail::fused_large(e, p->info.table_id, e.sms);
    if (imd::detail::fused_override() == 0) {
      e.fused = false;
      e.fused_large = 0;
    } else if ((imd::detail::fused_override() == 2 || imd::detail::fused_override() == 3) && emulated) {
      e.fused = false;  // v1.7: KL only for in-line operands
      e.fused_large = (imd::detail::kFusedLargeA | imd::detail::kFusedLargeB) & ~e.packed;
      if (imd::detail::fused_override() == 3) e.kl_lg_rows = 6;
    } else if (imd::detail::fused_override() == 6 && emulated) {
      e.fused_large = imd::detail::fused_large(e, IMD_TABLE_SM90, e.sms);  // test hook: the sm_90 class's KL rule on any device
    } else if (imd::detail::fused_override() == 7 && emulated) {
      e.fused_large = imd::detail::fused_large(e, -1, 0);  // bench hook: the v1.6 rule (KL for both in-line operands)
    } else if (imd::detail::fused_override() == 4) {
      e.fused_large = imd::detail::fused_large(e, -1, 0) & imd::detail::kFusedLargeA;  // benchmark hook: KL for the GEMM's A only
    } else if (imd::detail::fused_override() == 5) {
      e.fused_large = imd::detail::fused_large(e, -1, 0) & imd::detail::kFusedLargeB;  // benchmark hook: KL for the GEMM's B only
    }

    if (emulated) {  // §4 / §6 v1.2: every K4 launch shape's parameters, built here once
      // v1.5: the K4 configuration. libimmerdink_host's rule for this device's SM count (what
      // imd_lowering reports for sm_count = e.sms), or the fastest one timed (k4_tune).
      e.k4_config = imd::detail::k4_select(e, e.sms, p->info.table_id);
      if (imd::detail::k4_config_override() >= 0) {
        e.k4_config = imd::detail::k4_config_override();  // test / benchmark hook only
      } else if (an.options.k4_tune == IMD_K4_TUNE_ON) {
        if (const imd_status_t st = imd::detail::k4_tune(e, &e.k4_config, nullptr);
            st != IMD_STATUS_SUCCESS)
          return st;
      }
      // Issue 22: the Hopper backend, where the device class has it and this device passes its probe (never a CUDA call on another
      // device); the override (hooks only) can force either backend. The plan keeps the mma.sync parameters of e.k4_config as the
      // fallback of every launch the Hopper backend does not serve.
      const bool wg_class = p->info.table_id >= 0 && p->info.table_id < IMD_TABLE_COUNT && imd::detail::kK4WgmmaTable[p->info.table_id];
      const bool wg_avail = wg_class && imd::detail::k4_wgmma_available(p->info.table_id, p->info.device.cc_major, p->info.device.cc_minor);
      // Issue 109: the B200 tcgen05 backend is forced-only: probed only when the request names it (an auto plan on a B200 makes no extra
      // CUDA call), and k4_backend_resolve_all gives it only to that request.
      const int32_t request = imd::detail::k4_backend_override().load();
      const bool tc_avail = request == imd::detail::kK4BackendTc05 &&
                            imd::detail::k4_tc05_available(p->info.device.cc_major, p->info.device.cc_minor);
      const int32_t backend = imd::detail::k4_backend_resolve_all(request, wg_avail, wg_class, tc_avail);
      if (const imd_status_t st = imd::detail::k4_prepare(e, e.k4_config, &e.k4, backend);
          st != IMD_STATUS_SUCCESS)
        return st;
      p->info.k4_config = e.k4_config;
    }
    if (e.path == imd::detail::Path::kHwGemm) {
      if (!imd::detail::hw_fp64_class(p->info.device.cc_major)) return IMD_STATUS_NOT_SUPPORTED;
      // v1.21 §6i.7: the tile, fixed for the plan's life (reproducibility, §6i.4): the rule for
      // the kernels this device runs and its SM count, or the benchmark hook.
      const bool sm90 = imd::detail::hw_sm90_class(p->info.device.cc_major) && imd::detail::hw_sm90_usable();
      // Its narrow last columns and the split of the last round belong to that choice. A tile from the hook, a mode of the
      // narrow hook, or a fully affine call with the routing hook set gets the narrow columns alone.
      const int ov = imd::detail::hw_narrow_override(), tile = imd::detail::hw_tile_override();
      const bool routing = imd::detail::hw_route_kmin() == imd::detail::kHwRouteDefault || !e.hw.fully_affine();
      if (tile < 0 && ov == -1 && routing) {
        const auto l = imd::detail::hw_plan_launches(e.hw, e.m, e.n, e.b, e.hw_len(), sm90, e.sms);
        e.hw_tile = l.tile, e.hw_narrow = l.narrow, e.hw_narrow_tile = l.narrow_tile;
      } else {
        e.hw_tile = tile >= 0 ? tile : imd::detail::hw_plan_tile(e.hw, e.m, e.n, e.b, e.hw_len(), sm90, e.sms);
        const int64_t gn = imd::detail::hw_swaps(e.hw) ? e.m : e.n, tn = imd::detail::kHwTiles[e.hw_tile].n;
        e.hw_narrow = ov == 0   ? 0
                      : ov == 1 ? imd::detail::hw_narrow_cols(gn, e.hw_tile)
                      : ov == 2 ? (gn >= 128 && gn % 128 <= 64 ? gn % 128 : 0)
                      : ov == 4 ? (gn > tn ? (gn - 1) % tn + 1 : 0)
                                : imd::detail::hw_plan_narrow(e.hw, e.m, e.n, e.b, e.hw_tile, e.sms);
        if (ov == 4 && sm90) e.hw_narrow_tile = imd::detail::kHw32x64;
      }
      // §6i.7 routing (step 2, hook hw_route_kmin): a fully affine call through the own kernel.
      // The GEMM's own C row-major (acc[2].row; the lowering swaps A and B to make it so whenever C's
      // fastest index is one of A's, so only an empty I or J is left out): stage 1 runs a column-major
      // C as C^T, the own kernel does not, so the tile and narrow columns above are the own kernel's too.
      e.hw_route = imd::detail::hw_route_rule(e.hw.fully_affine(), e.hw.acc[2].row, sm90, e.hw_tile, e.k,
                                              imd::detail::hw_route_kmin());
    }
    // A fully affine HWGEMM call reads no vectors (§6i.2: plan_data gives it no vec_count).
    const bool uses_vec = e.path != imd::detail::Path::kNoop &&
                          !(e.path == imd::detail::Path::kHwGemm && e.hw.fully_affine());
    if (uses_vec && an.options.vec_mode == IMD_VEC_RESIDENT) {
      // §4 K0 v1.2 IMD_VEC_RESIDENT: build the vectors once in plan-owned device memory
      // (freed by the plan), on this thread's default stream, and wait for them.
      e.vec_resident = true;
      void* dev = nullptr;
      // Exactly the §4a plan device bytes of libimmerdink_host (imd_plan_bytes).
      const cudaError_t err = cudaMalloc(&dev, static_cast<size_t>(e.device_bytes));
      if (err != cudaSuccess) {
        cudaGetLastError();  // clear the (non-sticky) error state
        return err == cudaErrorMemoryAllocation ? IMD_STATUS_ALLOC_FAILED : IMD_STATUS_CUDA_ERROR;
      }
      e.vec_dev = static_cast<int64_t*>(dev);
      if (imd::detail::k0_generate(e, e.vec_dev, cudaStreamPerThread) != IMD_STATUS_SUCCESS ||
          cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) {
        cudaGetLastError();
        return IMD_STATUS_CUDA_ERROR;  // the plan (and vec_dev) is freed by unique_ptr
      }
    }
    *plan = p.release();
    return IMD_STATUS_SUCCESS;
  } catch (const std::bad_alloc&) {
    return IMD_STATUS_ALLOC_FAILED;
  } catch (...) {
    return IMD_STATUS_INVALID_VALUE;
  }
}

}  // namespace

extern "C" {

imd_status_t imd_plan_create(imd_handle_t handle, const imd_tensor_t* A, const imd_tensor_t* B,
                             const imd_tensor_t* C, const imd_options_t* options,
                             imd_plan_t* plan) {
  const imd::detail::PackSource* const none[2] = {nullptr, nullptr};
  return plan_create(handle, A, B, C, options, none, plan);
}

imd_status_t imd_plan_create_packed(imd_handle_t handle, const imd_tensor_t* A,
                                    const imd_tensor_t* B, const imd_tensor_t* C,
                                    const imd_options_t* options, imd_pack_t packA,
                                    imd_pack_t packB, imd_plan_t* plan) {
  imd::detail::PackSource ps[2];
  const imd::detail::PackSource* src[2] = {nullptr, nullptr};
  const imd_pack_t pk[2] = {packA, packB};
  for (int x = 0; x < 2; ++x) {
    if (pk[x] == nullptr) continue;
    ps[x] = imd::detail::pack_source_of(pk[x]);
    src[x] = &ps[x];
  }
  return plan_create(handle, A, B, C, options, src, plan);
}

imd_status_t imd_pack_create(imd_handle_t handle, const imd_pack_desc_t* desc, imd_pack_t* pack) {
  if (handle == nullptr || desc == nullptr || pack == nullptr) return IMD_STATUS_INVALID_VALUE;
  try {
    imd::detail::PackLowered pl;
    if (const imd_status_t st = imd::detail::pack_lower(*desc, &pl); st != IMD_STATUS_SUCCESS)
      return st;
    auto p = std::make_unique<imd_pack_s>(*desc->tensor);
    p->pl = std::move(pl);
    imd::detail::pack_exec(p->pl, &p->exec);  // libimmerdink_host: the launch data of imd_pack
    p->exec.kl_lg_rows = imd::detail::pack_kl_lg_rows(p->exec);
    if (p->pl.layout.total > 0) p->exec.seq = current_device_seq();
    *pack = p.release();
    return IMD_STATUS_SUCCESS;
  } catch (const std::bad_alloc&) {
    return IMD_STATUS_ALLOC_FAILED;
  } catch (...) {
    return IMD_STATUS_INVALID_VALUE;
  }
}

imd_status_t imd_pack_destroy(imd_pack_t pack) {
  delete pack;
  return IMD_STATUS_SUCCESS;
}

imd_status_t imd_pack_bytes(imd_pack_t pack, size_t* pack_bytes, size_t* pack_ws_bytes) {
  if (pack == nullptr) return IMD_STATUS_INVALID_VALUE;
  if (pack_bytes != nullptr) *pack_bytes = static_cast<size_t>(pack->pl.layout.total);
  if (pack_ws_bytes != nullptr) *pack_ws_bytes = static_cast<size_t>(pack->pl.ws_bytes);
  return IMD_STATUS_SUCCESS;
}

imd_status_t imd_pack(imd_pack_t pack, const double* X, void* packed, size_t packed_bytes,
                      void* ws, size_t ws_bytes, cudaStream_t stream) {
  // DESIGN §6b.5 order: null pointers; empty pack; ALIASING; MISALIGNED; sizes.
  if (pack == nullptr) return IMD_STATUS_INVALID_VALUE;
  const uint64_t need = pack->pl.layout.total, need_ws = pack->pl.ws_bytes;
  if ((need > 0 && (X == nullptr || packed == nullptr)) || (need_ws > 0 && ws == nullptr))
    return IMD_STATUS_INVALID_VALUE;
  if (need == 0) return IMD_STATUS_SUCCESS;  // b r k = 0: nothing touched
  const ByteInterval iX = byte_interval(pack->tensor, X), iP = bytes_at(packed, need),
                     iW = bytes_at(ws, need_ws);
  if (overlap(iP, iX) || overlap(iW, iX) || overlap(iW, iP)) return IMD_STATUS_ALIASING;
  if (!aligned(X, 8) || !aligned(packed, c::kRegionAlign) ||
      (need_ws > 0 && !aligned(ws, c::kRegionAlign)))
    return IMD_STATUS_MISALIGNED;
  if (packed_bytes < need || ws_bytes < need_ws) return IMD_STATUS_INSUFFICIENT_WORKSPACE;
  try {
    return imd::detail::enqueue_pack(pack->exec, pack->pl.layout, X, packed, ws, stream);
  } catch (...) {
    return IMD_STATUS_CUDA_ERROR;
  }
}

imd_status_t imd_pack_begin(imd_pack_t pack, void* packed, size_t packed_bytes, cudaStream_t stream) {
  // DESIGN §6b.12 order: null pointers and X's addresses; empty pack; MISALIGNED; the size.
  if (pack == nullptr) return IMD_STATUS_INVALID_VALUE;
  const uint64_t need = pack->pl.layout.total;
  if ((need > 0 && packed == nullptr) || !pack->pl.one_address) return IMD_STATUS_INVALID_VALUE;
  if (need == 0) return IMD_STATUS_SUCCESS;
  if (!aligned(packed, c::kRegionAlign)) return IMD_STATUS_MISALIGNED;
  if (packed_bytes < need) return IMD_STATUS_INSUFFICIENT_WORKSPACE;
  try {
    return imd::detail::enqueue_pack_begin(pack->exec, pack->pl.layout, packed, stream);
  } catch (...) {
    return IMD_STATUS_CUDA_ERROR;
  }
}

imd_status_t imd_pack_piece(imd_pack_t pack, const imd_piece_t* piece, const double* X, void* packed,
                            size_t packed_bytes, void* ws, size_t ws_bytes, cudaStream_t stream) {
  if (pack == nullptr) return IMD_STATUS_INVALID_VALUE;
  try {
    // DESIGN §6b.12 checks 1-4 (libimmerdink_host, as imd_pack_piece_layout), then pointers,
    // ALIASING, MISALIGNED, sizes.
    const TensorCopy& t = pack->tensor;
    const imd_tensor_t Xd{static_cast<int32_t>(t.label.size()), t.extent.data(), t.stride.data(), t.label.data()};
    imd::detail::PieceLowered pc;
    if (const imd_status_t st = imd::detail::piece_lower(Xd, pack->pl, piece, &pc); st != IMD_STATUS_SUCCESS)
      return st;
    if (pc.rows == 0) return IMD_STATUS_SUCCESS;  // an empty piece or pack: nothing touched
    if (X == nullptr || packed == nullptr || ws == nullptr) return IMD_STATUS_INVALID_VALUE;
    const uint64_t need = pack->pl.layout.total, need_ws = pc.view.ws_bytes;
    const ByteInterval iX = byte_interval(TensorCopy({Xd.rank, piece->extent, piece->stride, Xd.label}), X),
                       iP = bytes_at(packed, need), iW = bytes_at(ws, need_ws);
    if (overlap(iP, iX) || overlap(iW, iX) || overlap(iW, iP)) return IMD_STATUS_ALIASING;
    if (!aligned(X, 8) || !aligned(packed, c::kRegionAlign) || !aligned(ws, c::kRegionAlign))
      return IMD_STATUS_MISALIGNED;
    if (packed_bytes < need || ws_bytes < need_ws) return IMD_STATUS_INSUFFICIENT_WORKSPACE;
    imd::detail::ExecPlan e;
    imd::detail::pack_exec(pc.view, &e);
    e.kl_lg_rows = imd::detail::pack_kl_lg_rows(e);
    e.seq = pack->exec.seq;  // the handle's kernel set
    return imd::detail::enqueue_pack_piece(pack->exec, pack->pl.layout, e, pc.first_row, X, packed, ws, stream);
  } catch (const std::bad_alloc&) {
    return IMD_STATUS_ALLOC_FAILED;
  } catch (...) {
    return IMD_STATUS_CUDA_ERROR;
  }
}

imd_status_t imd_plan_destroy(imd_plan_t plan) {
  delete plan;
  return IMD_STATUS_SUCCESS;
}

imd_status_t imd_plan_device_bytes(imd_plan_t plan, size_t* bytes) {
  if (plan == nullptr || bytes == nullptr) return IMD_STATUS_INVALID_VALUE;
  // DESIGN §4a v1.2 "plan device bytes": exactly what imd_plan_create requested, as
  // computed by libimmerdink_host (imd_plan_bytes).
  *bytes = plan->exec.vec_resident ? static_cast<size_t>(plan->exec.device_bytes) : 0;
  return IMD_STATUS_SUCCESS;
}

imd_status_t imd_contract(imd_plan_t plan, double alpha, const double* A, const double* B,
                          double beta, double* C, void* ws, size_t ws_bytes,
                          cudaStream_t stream) {
  // DESIGN §6 order: null pointers; empty output; ALIASING; MISALIGNED; workspace size.
  if (plan == nullptr) return IMD_STATUS_INVALID_VALUE;
  // v1.7 (§6b.5): a plan with a packed slot needs the packed pointers: imd_contract_packed.
  if (!plan->slot_key[0].empty() || !plan->slot_key[1].empty()) return IMD_STATUS_PACK_MISMATCH;
  const imd::detail::ExecPlan& e = plan->exec;
  // §3.7: A and B are not read when alpha = 0 or k = 0; C is always required.
  const bool reads_ab = alpha != 0.0 && e.k != 0;
  const uint64_t need = e.layout.total;
  if (C == nullptr || (reads_ab && (A == nullptr || B == nullptr)) || (need > 0 && ws == nullptr))
    return IMD_STATUS_INVALID_VALUE;
  if (e.path == imd::detail::Path::kNoop) return IMD_STATUS_SUCCESS;  // nothing touched
  // §5 row 6, ALIASING: C vs A and C vs B as byte intervals, also when A / B are not read
  // (alpha = 0 or k = 0), conservatively; a null A / B (allowed only when not read) has no
  // bytes. The workspace bytes actually used, [ws, ws + workspace_size), vs A, B and C.
  const ByteInterval iA = byte_interval(plan->A, A), iB = byte_interval(plan->B, B),
                     iC = byte_interval(plan->C, C);
  ByteInterval iW;
  if (need > 0) {
    iW.lo = static_cast<i128>(reinterpret_cast<uintptr_t>(ws));
    iW.hi = iW.lo + static_cast<i128>(need);
  }
  if (overlap(iC, iA) || overlap(iC, iB) || overlap(iW, iA) || overlap(iW, iB) ||
      overlap(iW, iC))
    return IMD_STATUS_ALIASING;
  // §5 row 7: A, B and C 8-byte aligned (a null pointer counts as aligned: it is only
  // allowed where it is not read), workspace 256-byte aligned.
  if (!aligned(A, 8) || !aligned(B, 8) || !aligned(C, 8) ||
      (need > 0 && !aligned(ws, c::kRegionAlign)))
    return IMD_STATUS_MISALIGNED;
  if (ws_bytes < need) return IMD_STATUS_INSUFFICIENT_WORKSPACE;
  // §5 step 8 role swap: the GEMM computes C^T = B^T A^T.
  const double* gA = e.swapped ? B : A;
  const double* gB = e.swapped ? A : B;
  try {
    return imd::detail::enqueue_contract(e, alpha, gA, gB, beta, C, ws, stream);
  } catch (...) {
    return IMD_STATUS_CUDA_ERROR;
  }
}

imd_status_t imd_contract_packed(imd_plan_t plan, double alpha, const imd_operand_t* A,
                                 const imd_operand_t* B, double beta, double* C, void* ws,
                                 size_t ws_bytes, cudaStream_t stream) {
  // DESIGN §6b.5 order: operands and packed slots; null pointers; empty output; ALIASING;
  // MISALIGNED; sizes.
  if (plan == nullptr || A == nullptr || B == nullptr) return IMD_STATUS_INVALID_VALUE;
  const imd::detail::ExecPlan& e = plan->exec;
  const imd_operand_t* op[2] = {A, B};
  int role[2];  // post-swap role of the caller's operand x
  if (const imd_status_t st = slot_check(plan, op, role); st != IMD_STATUS_SUCCESS) return st;
  // §6 null rule with `data`; a packed slot's buffer whenever it is read. §6b.12: a packed
  // operand of an EMULATE plan may come without its FP64 data (flagged outputs are then NaN).
  // Only the mode and the slot decide that. No such plan takes the native kernel: a pack has k != 1.
  const bool reads_ab = alpha != 0.0 && e.k != 0;
  const bool reads_pack = reads_ab && imd::detail::emulates(e);
  const uint64_t need = e.layout.total;
  if (C == nullptr || (need > 0 && ws == nullptr)) return IMD_STATUS_INVALID_VALUE;
  for (int x = 0; x < 2; ++x)
    if (reads_ab && op[x]->data == nullptr &&
        (plan->slot_key[x].empty() || plan->options.mode != IMD_EMULATE))
      return IMD_STATUS_INVALID_VALUE;
  for (int x = 0; x < 2; ++x)
    if (!plan->slot_key[x].empty() && reads_pack && e.pack_bytes[role[x]] > 0 &&
        op[x]->packed == nullptr)
      return IMD_STATUS_INVALID_VALUE;
  if (e.path == imd::detail::Path::kNoop) return IMD_STATUS_SUCCESS;  // nothing touched
  // §5 row 6 (+ §6b.5): C vs every operand byte range; the workspace vs those and C. Packed
  // buffers may overlap each other and the FP64 operands (all are only read).
  const ByteInterval iC = byte_interval(plan->C, C), iW = bytes_at(ws, need);
  ByteInterval in[4] = {byte_interval(plan->A, A->data), byte_interval(plan->B, B->data), {}, {}};
  for (int x = 0; x < 2; ++x)
    if (!plan->slot_key[x].empty()) in[2 + x] = bytes_at(op[x]->packed, e.pack_bytes[role[x]]);
  if (overlap(iW, iC)) return IMD_STATUS_ALIASING;
  for (const ByteInterval& b : in)
    if (overlap(iC, b) || overlap(iW, b)) return IMD_STATUS_ALIASING;
  // §5 row 7: FP64 8 bytes, packed buffers and the workspace 256.
  if (!aligned(A->data, 8) || !aligned(B->data, 8) || !aligned(C, 8) ||
      !aligned(A->packed, c::kRegionAlign) || !aligned(B->packed, c::kRegionAlign) ||
      (need > 0 && !aligned(ws, c::kRegionAlign)))
    return IMD_STATUS_MISALIGNED;
  if (ws_bytes < need) return IMD_STATUS_INSUFFICIENT_WORKSPACE;
  for (int x = 0; x < 2; ++x)
    if (op[x]->packed != nullptr && op[x]->packed_bytes < e.pack_bytes[role[x]])
      return IMD_STATUS_INSUFFICIENT_WORKSPACE;
  // §5 step 8 role swap: the GEMM computes C^T = B^T A^T.
  const double* gA = e.swapped ? B->data : A->data;
  const double* gB = e.swapped ? A->data : B->data;
  const void* packed[2] = {nullptr, nullptr};  // by post-swap role
  for (int x = 0; x < 2; ++x)
    if (!plan->slot_key[x].empty()) packed[role[x]] = op[x]->packed;
  try {
    return imd::detail::enqueue_contract(e, alpha, gA, gB, beta, C, ws, stream, packed);
  } catch (...) {
    return IMD_STATUS_CUDA_ERROR;
  }
}

// DESIGN §6j: the plan's product written as the pack of `reader`, the bytes of imd_contract
// (alpha = 1, beta = 0) followed by imd_pack(reader). Checks in §6j's order, then the front half
// of imd_contract and K6P / K6X (contract.cu enqueue_contract_to_pack).
imd_status_t imd_contract_to_pack(imd_plan_t plan, const imd_operand_t* A, const imd_operand_t* B,
                                  imd_pack_t reader, void* packed, size_t packed_bytes, void* ws,
                                  size_t ws_bytes, cudaStream_t stream) {
  if (plan == nullptr || A == nullptr || B == nullptr || reader == nullptr)
    return IMD_STATUS_INVALID_VALUE;
  try {
    const imd::detail::ExecPlan& e = plan->exec;
    const imd_operand_t* op[2] = {A, B};
    int role[2];
    if (const imd_status_t st = slot_check(plan, op, role); st != IMD_STATUS_SUCCESS) return st;
    // The reasons (libimmerdink_host, the query's rule).
    const TensorCopy& rt = reader->tensor;
    const imd_tensor_t Xd{static_cast<int32_t>(rt.label.size()), rt.extent.data(), rt.stride.data(), rt.label.data()};
    const imd_tensor_t Cd{static_cast<int32_t>(plan->C.label.size()), plan->C.extent.data(),
                          plan->C.stride.data(), plan->C.label.data()};
    const imd::detail::PackLowered& pl = reader->pl;
    if (imd::detail::output_pack_reason(plan->options, e.k, Cd, Xd, pl) != IMD_OUTPUT_PACK_OK)
      return IMD_STATUS_NOT_SUPPORTED;
    const int64_t rows = pl.b * pl.r;
    const std::optional<imd::detail::ToPackLayout> tp =
        imd::detail::to_pack_layout(e.layout, rows, pl.k);
    if (!tp) return IMD_STATUS_INVALID_VALUE;
    const uint64_t need = pl.layout.total, need_ws = tp->total;
    // The null rule: an in-line operand's data (k >= 2: it is read), a packed one's buffer.
    for (int x = 0; x < 2; ++x) {
      if (plan->slot_key[x].empty() ? op[x]->data == nullptr
                                    : e.pack_bytes[role[x]] > 0 && op[x]->packed == nullptr)
        return IMD_STATUS_INVALID_VALUE;
    }
    if ((need > 0 && packed == nullptr) || (need_ws > 0 && ws == nullptr)) return IMD_STATUS_INVALID_VALUE;
    if (need == 0) return IMD_STATUS_SUCCESS;  // an empty output: nothing touched
    // ALIASING: the pack against every input byte range and the workspace; the workspace
    // against the inputs. The inputs may overlap each other (all are only read).
    const ByteInterval iP = bytes_at(packed, need), iW = bytes_at(ws, need_ws);
    ByteInterval in[4] = {byte_interval(plan->A, A->data), byte_interval(plan->B, B->data), {}, {}};
    for (int x = 0; x < 2; ++x)
      if (!plan->slot_key[x].empty()) in[2 + x] = bytes_at(op[x]->packed, e.pack_bytes[role[x]]);
    if (overlap(iP, iW)) return IMD_STATUS_ALIASING;
    for (const ByteInterval& b : in)
      if (overlap(iP, b) || overlap(iW, b)) return IMD_STATUS_ALIASING;
    if (!aligned(A->data, 8) || !aligned(B->data, 8) || !aligned(A->packed, c::kRegionAlign) ||
        !aligned(B->packed, c::kRegionAlign) || !aligned(packed, c::kRegionAlign) ||
        !aligned(ws, c::kRegionAlign))
      return IMD_STATUS_MISALIGNED;
    if (packed_bytes < need || ws_bytes < need_ws) return IMD_STATUS_INSUFFICIENT_WORKSPACE;
    for (int x = 0; x < 2; ++x)
      if (op[x]->packed != nullptr && op[x]->packed_bytes < e.pack_bytes[role[x]])
        return IMD_STATUS_INSUFFICIENT_WORKSPACE;
    // The index vectors' descriptor: the reader's rows (its R labels, then its L labels) and its
    // k-bar (K labels), each label with the writer's units of the C mode at its position.
    imd::detail::VecDesc tv;
    if (!imd::detail::to_pack_vectors(plan->lowered, e, Cd, Xd, pl, &tv))
      return IMD_STATUS_INVALID_VALUE;  // unreachable (MODES)
    const double* gA = e.swapped ? B->data : A->data;
    const double* gB = e.swapped ? A->data : B->data;
    const void* pin[2] = {nullptr, nullptr};  // by post-swap role
    for (int x = 0; x < 2; ++x)
      if (!plan->slot_key[x].empty()) pin[role[x]] = op[x]->packed;
    return imd::detail::enqueue_contract_to_pack(e, gA, gB, pin, reader->exec, pl.layout, tv, *tp,
                                                 packed, ws, stream);
  } catch (const std::bad_alloc&) {
    return IMD_STATUS_ALLOC_FAILED;
  } catch (...) {
    return IMD_STATUS_CUDA_ERROR;
  }
}

#if defined(IMMERDINK_PROFILE) && IMMERDINK_PROFILE
// Benchmark-only (src/profile_hooks.h): the plan's post-swap GEMM view.
IMD_API int imd_prof_plan_dims(imd_plan_t plan, int64_t* out) {
  if (plan == nullptr || out == nullptr) return 1;
  const imd::detail::ExecPlan& e = plan->exec;
  const int64_t v[7] = {e.m, e.n, e.k, e.b, e.n_hat, e.k_hat, static_cast<int64_t>(e.path)};
  for (int i = 0; i < 7; ++i) out[i] = v[i];
  return 0;
}
// Benchmark-only (v1.5): the K4 configuration a plan runs (IMD_K4_*; -1 without K4), and
// the configuration every later plan runs (-1: the rule / k4_tune).
IMD_API int imd_prof_plan_k4(imd_plan_t plan, int32_t* config) {
  if (plan == nullptr || config == nullptr) return 1;
  *config = plan->exec.k4 ? plan->exec.k4_config : -1;
  return 0;
}
// Benchmark / test hooks (v1.21 §6i.7): the HWGEMM tile a plan runs (hwgemm.hpp HwTile; -1
// without the HWGEMM GEMM), and the tile every later HWGEMM plan runs (-1: the rule).
IMD_API int imd_prof_plan_hw_tile(imd_plan_t plan, int32_t* tile) {
  if (plan == nullptr || tile == nullptr) return 1;
  *tile = plan->exec.path == imd::detail::Path::kHwGemm ? plan->exec.hw_tile : -1;
  return 0;
}
IMD_API int imd_prof_set_hw_tile(int32_t tile) {
  if (tile < -1 || tile >= imd::detail::kHwTileCount) return 1;
  imd::detail::hw_tile_override() = tile;
  return 0;
}
// §6i.7: the columns a plan runs as the narrow launch (0 none, also without HWGEMM), and the mode
// for plans created afterwards (-1 the rule, 0 never, 1 whenever possible, 2 also with a 64-wide tile, 3 the rule without the
// split of the last round, 4 the last column of tiles on 32x64).
IMD_API int imd_prof_plan_hw_narrow(imd_plan_t plan, int64_t* cols) {
  if (plan == nullptr || cols == nullptr) return 1;
  *cols = plan->exec.path == imd::detail::Path::kHwGemm ? plan->exec.hw_narrow : 0;
  return 0;
}
IMD_API int imd_prof_set_hw_narrow(int32_t mode) {
  if (mode < -1 || mode > 4) return 1;
  imd::detail::hw_narrow_override() = mode;
  return 0;
}
IMD_API int imd_prof_set_k4_config(int32_t config) {
  if (config < -1 || config >= IMD_K4_CONFIG_COUNT) return 1;
  imd::detail::k4_config_override() = config;
  return 0;
}
// Benchmark-only (issue 22): the K4 backend a plan tries first (host/k4_wgmma.hpp K4Backend: 0 mma.sync, 1 Hopper wgmma with the profitability floor, 2 wgmma
// forced, 3 B200 tcgen05 forced (issue 109); -1 without K4), the backend REQUEST every later plan takes (-1 the device class's rule, 0 mma.sync, 1 wgmma where
// the device has it: that plan is then backend 2 and lifts the profitability floor for all its launches, also after the request is reset; 3 tcgen05 where
// the device has it), and the launches the Hopper or tcgen05 backend served / declined since the last reset (out[2]).
IMD_API int imd_prof_plan_k4_backend(imd_plan_t plan, int32_t* backend) {
  if (plan == nullptr || backend == nullptr) return 1;
  *backend = plan->exec.k4 ? imd::detail::k4_backend_of(*plan->exec.k4) : -1;
  return 0;
}
IMD_API int imd_prof_set_k4_backend(int32_t backend) {
  if (!imd::detail::k4_backend_valid(backend)) return 1;
  imd::detail::k4_backend_override() = backend;
  return 0;
}
IMD_API int imd_prof_k4_wgmma_counts(int32_t reset, int64_t* out) {
  if (out == nullptr) return 1;
  imd::detail::k4_wgmma_counts(reset != 0, out);
  return 0;
}
// Benchmark-only (A5): K5's elements per thread for later calls (1, 2, 4; 0: the rule).
IMD_API int imd_prof_set_k5_elems(int32_t elems) {
  if (elems != 0 && elems != 1 && elems != 2 && elems != 4) return 1;
  imd::detail::k5_elems_override() = elems;
  return 0;
}
// Benchmark-only (issue 21, the long-row KL study): plans created afterwards use no fused launch (0: K1 + the group-1 pack instead of
// KL / KF, as imd_test_set_fused(0)) or the plan-time rules (-1); 4 / 5: the device class's rules, then KL kept for the GEMM's A / B
// only (the other operand takes K1 + the group-1 pack; on sm_90 the klstrided rule may already have dropped one); 7: the reference
// class's KL rule (IMD_TABLE_SM89: KL for both in-line operands), so "KL both" stays measurable on sm_90. Read at plan creation.
IMD_API int imd_prof_set_fused(int32_t mode) {
  if (mode != -1 && mode != 0 && mode != 4 && mode != 5 && mode != 7) return 1;
  imd::detail::fused_override() = mode;
  return 0;
}
// Benchmark-only (issue 21): the instruction-sequence set of every later call (kSeq* bits of host/seq_config.hpp: 1 E1, 2 Q1, 4 F1); -1 the device class's set.
IMD_API int imd_prof_set_seq(int32_t bits) {
  if (!imd::detail::seq_valid(bits)) return 1;
  imd::detail::seq_override() = bits;
  return 0;
}
// Benchmark-only (issue 21): the set the plan's launches run now (the forced one, else its device class's); -1 for a null plan.
IMD_API int imd_prof_plan_seq(imd_plan_t plan, int32_t* bits) {
  const imd::detail::ExecPlan* e = imd::detail::exec_of(plan);
  if (e == nullptr || bits == nullptr) return 1;
  *bits = imd::detail::seq_effective(e->seq, imd::detail::seq_override().load());
  return 0;
}
// Benchmark-only (issue 21): the K5 hook's state: -1 follow the plan's set (the device class's kSeqLimbCrt bit; the default), 0 forced integer CRT, 1 forced binary64 limbs.
IMD_API int imd_prof_get_k5_crt(void) { return imd::detail::k5_crt_override().load(); }
// Benchmark-only (issue 21): the CRT variant the plan's K5 runs now, whatever decided it (0 integer, 1 binary64 limbs); 1 for a null plan.
IMD_API int imd_prof_plan_crt(imd_plan_t plan, int32_t* limb) {
  const imd::detail::ExecPlan* e = imd::detail::exec_of(plan);
  if (e == nullptr || limb == nullptr) return 1;
  *limb = imd::detail::k5_limb_crt(*e) ? 1 : 0;
  return 0;
}
// Benchmark-only (issue 21): K5's CRT variant for later calls (-1 the plan's set, 0 integer running CRT, 1 binary64 limbs).
IMD_API int imd_prof_set_k5_crt(int32_t variant) {
  if (variant < -1 || variant > 1) return 1;
  imd::detail::k5_crt_override() = variant;
  return 0;
}
// Benchmark-only (v1.10, DESIGN §6c.1): the measured occupancy of kernel IMD_PERF_KERNEL_*:
// out[0..3] = CTAs per SM, registers per thread, shared memory per CTA (static + dynamic),
// threads. K4: the store-mod kernel of the configuration (its occupancy from plan setup).
IMD_API int imd_prof_kernel_occupancy(int32_t kernel, int32_t* out) {
  if (out == nullptr || kernel < 0 || kernel >= IMD_PERF_KERNEL_COUNT) return 1;
  if (kernel >= IMD_PERF_KERNEL_K4 && kernel < IMD_PERF_KERNEL_K5) {
    const imd::detail::K4Ops& ops = imd::detail::k4_ops(kernel - IMD_PERF_KERNEL_K4);
    int occ_store = 0, occ_add = 0;
    if (ops.setup(&occ_store, &occ_add) != cudaSuccess) return 1;
    out[0] = occ_store, out[1] = 0, out[2] = ops.smem_bytes, out[3] = ops.threads;
    return 0;
  }
  return imd::detail::kernel_occupancy(kernel, out) == cudaSuccess ? 0 : 1;
}
// Benchmark-only (v1.16 §3.4.1): one W instantiation (2, 3) of a pack kernel (KF16, KF4,
// KL8, KL4, PACK); w = 0 is imd_prof_kernel_occupancy's row. Returns 0, 1 on error.
IMD_API int imd_prof_kernel_occupancy_w(int32_t kernel, int32_t w, int32_t* out) {
  if (out == nullptr || kernel < 0 || kernel >= IMD_PERF_KERNEL_COUNT) return 1;
  if (w == 0) return imd_prof_kernel_occupancy(kernel, out);
  return imd::detail::kernel_occupancy_w(kernel, w, out) == cudaSuccess ? 0 : 1;
}
#endif

}  // extern "C"
