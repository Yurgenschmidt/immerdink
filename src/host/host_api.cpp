// libimmerdink_host C ABI (include/immerdink/immerdink_host.h, docs/DESIGN.md §6a): pure,
// thread-safe host queries over analysis.hpp. No exception crosses this boundary; nothing
// here touches CUDA or a device. The one global state is the test-only K-alignment hook
// (k_hat.cpp imd_test_set_k_align, DESIGN v1.13 §4b.5), read once per query.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <optional>

#include "analysis.hpp"
#include "immerdink/immerdink_host.h"

namespace imd::detail {

// The packs of a host query (imd_packing_t: descriptors), lowered: each descriptor's own
// status first (imd_pack_layout's), then the plan's pack checks (match_packs). One analyze,
// and one hook snapshot `sel` for the plan and every descriptor (DESIGN §4b.5).
imd_status_t analyze_with(const imd_tensor_t* A, const imd_tensor_t* B, const imd_tensor_t* C,
                          const imd_options_t* options, const KAlignSel& sel,
                          const imd_packing_t* packing, Analysis* an) {
  // §5 rows 1-5 of the plan first (as imd_workspace_size), then the pack descriptors.
  if (const imd_status_t st = imd::detail::analyze(A, B, C, options, sel, an);
      st != IMD_STATUS_SUCCESS)
    return st;
  an->packed = PackedSlots{};
  if (packing == nullptr || (packing->A == nullptr && packing->B == nullptr))
    return IMD_STATUS_SUCCESS;
  const imd_pack_desc_t* d[2] = {packing->A, packing->B};
  PackLowered pl[2];
  PackSource ps[2];
  const PackSource* src[2] = {nullptr, nullptr};
  for (int x = 0; x < 2; ++x) {
    if (d[x] == nullptr) continue;
    if (const imd_status_t st = imd::detail::pack_lower(*d[x], sel, &pl[x]);
        st != IMD_STATUS_SUCCESS)
      return st;
    ps[x] = PackSource{d[x]->tensor->rank, d[x]->tensor->label, &pl[x]};
    src[x] = &ps[x];
  }
  return imd::detail::match_packs(A, B, src, an);
}

}  // namespace imd::detail

namespace {

using imd::detail::Analysis;
using imd::detail::ExecPlan;

// The version-1 size of imd_lowering_t (§6a): fields are only ever appended.
constexpr uint32_t kLoweringV1Size = 136;
constexpr uint32_t kLoweringV2Size = 152;  // + fused, reserved, kernel_launches (v1.4)
constexpr uint32_t kLoweringV3Size = 168;  // + sm_count, k4_config, k4_tune_bytes (v1.5)
constexpr uint32_t kLoweringV4Size = 176;  // + fused_large, reserved4 (v1.6)
constexpr uint32_t kLoweringV5Size = 184;  // + packed, pack_mismatch (v1.7)
constexpr uint32_t kLoweringV6Size = 192;  // + k_align, reserved6 (v1.13 §4b, host API 9)
constexpr uint32_t kLoweringV7Size = 200;  // + table_id, reserved7 (host API 14, issue 18)
static_assert(offsetof(imd_lowering_t, fused) == kLoweringV1Size, "imd_lowering_t v1 layout changed");
static_assert(offsetof(imd_lowering_t, sm_count) == kLoweringV2Size, "imd_lowering_t v2 layout changed");
static_assert(offsetof(imd_lowering_t, fused_large) == kLoweringV3Size, "imd_lowering_t v3 layout changed");
static_assert(offsetof(imd_lowering_t, packed) == kLoweringV4Size, "imd_lowering_t v4 layout changed");
static_assert(offsetof(imd_lowering_t, k_align) == kLoweringV5Size, "imd_lowering_t v5 layout changed");
static_assert(offsetof(imd_lowering_t, table_id) == kLoweringV6Size, "imd_lowering_t v6 layout changed");
static_assert(sizeof(imd_lowering_t) == kLoweringV7Size, "imd_lowering_t v7 layout changed");
static_assert(sizeof(imd_options_t) == 48, "imd_options_t layout changed");
static_assert(sizeof(imd_region_t) == 16, "imd_region_t layout changed");
// v1.7 (§6b.5): the version-1 pack structs (64-bit ABI).
static_assert(sizeof(imd_pack_desc_t) == 72, "imd_pack_desc_t v1 layout changed");
static_assert(sizeof(imd_pack_layout_t) == 136, "imd_pack_layout_t v1 layout changed");
constexpr uint32_t kPackLayoutV1Size = 136;
static_assert(sizeof(imd_piece_layout_t) == 40 && sizeof(imd_piece_t) == 32, "piece structs v1 layout changed");
constexpr uint32_t kPieceLayoutV1Size = 40;

// v1.26 (§6j): imd_output_pack_t, and the scope of imd_contract_to_pack.
static_assert(offsetof(imd_output_pack_t, load) == 48, "imd_output_pack_t v1 layout changed");
constexpr uint32_t kOutputPackV1Size = 48;
// host API 27: load and records appended (56 bytes)
static_assert(sizeof(imd_output_pack_t) == 56, "imd_output_pack_t v27 layout changed");
constexpr int64_t kToPackKernels = 3;                   // K6P, K6, K6X in K5's place

using imd::detail::analyze_with;
using imd::detail::PackLowered;

// Runs f() and maps a host allocation failure to ALLOC_FAILED (the queries allocate only
// O(rank) host memory for the lowering tables).
template <class F>
imd_status_t guarded(F&& f) {
  try {
    return f();
  } catch (const std::bad_alloc&) {
    return IMD_STATUS_ALLOC_FAILED;
  } catch (...) {
    return IMD_STATUS_INVALID_VALUE;
  }
}

}  // namespace

extern "C" {

uint32_t imd_host_api_version(void) { return IMD_HOST_API_VERSION; }

imd_status_t imd_workspace_size(const imd_tensor_t* A, const imd_tensor_t* B,
                                const imd_tensor_t* C, const imd_options_t* options,
                                size_t* bytes) {
  if (bytes == nullptr) return IMD_STATUS_INVALID_VALUE;
  return guarded([&] {
    Analysis an;
    if (const imd_status_t st = imd::detail::analyze(A, B, C, options, &an);
        st != IMD_STATUS_SUCCESS)
      return st;
    *bytes = static_cast<size_t>(an.layout.total);
    return IMD_STATUS_SUCCESS;
  });
}

const char* imd_region_name(int32_t region) {
  static const char* const kNames[IMD_REGION_COUNT] = {"sA", "sB", "fA", "fB",
                                                       "vec", "RA", "RB", "W", "PA", "PB", "PC"};
  return region >= 0 && region < IMD_REGION_COUNT ? kNames[region] : nullptr;
}

imd_status_t imd_plan_bytes(const imd_tensor_t* A, const imd_tensor_t* B, const imd_tensor_t* C,
                            const imd_options_t* options, size_t* device_bytes,
                            size_t* host_bytes) {
  return guarded([&] {
    Analysis an;
    if (const imd_status_t st = imd::detail::analyze(A, B, C, options, &an);
        st != IMD_STATUS_SUCCESS)
      return st;
    ExecPlan e;
    if (const imd_status_t st = imd::detail::plan_data(an, &e); st != IMD_STATUS_SUCCESS)
      return st;
    if (device_bytes != nullptr) *device_bytes = static_cast<size_t>(e.device_bytes);
    if (host_bytes != nullptr)
      *host_bytes = static_cast<size_t>(imd::detail::plan_host_bytes(*A, *B, *C, an, e));
    return IMD_STATUS_SUCCESS;
  });
}

}  // extern "C"

namespace {

// imd_lowering and imd_lowering_packed (packing NULL: the in-line plan).
imd_status_t lowering_impl(const imd_tensor_t* A, const imd_tensor_t* B, const imd_tensor_t* C,
                           const imd_options_t* options, const imd_packing_t* packing,
                           imd_lowering_t* out) {
  if (out == nullptr || out->struct_size < kLoweringV1Size) return IMD_STATUS_INVALID_VALUE;
  imd_lowering_t r;
  std::memset(&r, 0, sizeof r);
  r.struct_size = out->struct_size;
  // v3: sm_count is an input (0 or a version-1/2 caller: the reference device).
  const int32_t sms_in = out->struct_size >= kLoweringV3Size ? out->sm_count : 0;
  if (sms_in < 0) return IMD_STATUS_INVALID_VALUE;
  const int32_t sms = sms_in > 0 ? sms_in : imd::detail::kK4ReferenceSms;
  // v7: table_id is an input as well (host API < 14 callers: the reference table set).
  const int32_t table = out->struct_size >= kLoweringV7Size ? out->table_id : IMD_TABLE_SM89;
  if (table < 0 || table >= IMD_TABLE_COUNT) return IMD_STATUS_INVALID_VALUE;
  r.status = guarded([&] {
    Analysis an;
    const imd_status_t ast =
        analyze_with(A, B, C, options, imd::detail::k_align_sel(), packing, &an);
    // v1.7: a PACK_MISMATCH still has the plan's view (rows 1-5 passed) and its packed
    // layout; the summary is filled as for NOT_SUPPORTED (no plan bytes).
    if (ast != IMD_STATUS_SUCCESS && ast != IMD_STATUS_PACK_MISMATCH) return ast;
    r.packed = an.packed.caller;
    r.pack_mismatch = an.packed.mismatch;
    const imd::detail::Lowered& lw = an.lowered;
    ExecPlan e;
    const imd_status_t plan_st = ast != IMD_STATUS_SUCCESS
                                     ? (imd::detail::plan_data(an, &e), ast)
                                     : imd::detail::plan_data(an, &e);  // view, path: always set
    r.lowered = 1;
    r.num_moduli = e.N;
    r.residue_group = e.g;
    r.swapped = e.swapped ? 1 : 0;
    r.m = e.m, r.n = e.n, r.k = e.k, r.b = e.b;
    r.n_hat = e.n_hat, r.k_hat = e.k_hat;
    r.k_align = e.k_align;  // v6 (v1.13 §4b): the plan's A; 16 without residue rows
    r.kappa = e.k >= 1 ? imd::detail::ceil_sqrt_u64(static_cast<uint64_t>(e.k)) : 0;
    r.workspace_bytes = an.layout.total;
    using imd::detail::Path;
    r.dispatch = e.path == Path::kNoop        ? IMD_DISPATCH_NOOP
                 : e.k == 0                   ? IMD_DISPATCH_SCALE
                 : imd::detail::emulates(e)   ? IMD_DISPATCH_EMULATE
                 : e.path == Path::kHwGemm    ? IMD_DISPATCH_HWGEMM
                                              : IMD_DISPATCH_DIRECT;
    if (e.path != Path::kNoop && !(e.path == Path::kHwGemm && e.hw.fully_affine()))  // §6i.2
      r.vec_entries = imd::detail::scatter_vector_count(lw);
    if (r.dispatch == IMD_DISPATCH_EMULATE) {
      r.num_groups = (e.N + e.g - 1) / e.g;
      const imd::detail::K4Counts kc =
          imd::detail::plan_k4_counts(e, imd::detail::production_launch_limits());
      r.k_chunks = kc.k_chunks;
      r.gemm_launches = kc.launches;
    }
    // v1.4: the fused launch and the kernel launches per call (contract.cu runs exactly these);
    // v1.6: the operands of the fused large launch KL (plan_data set e.fused_large).
    const bool fused = imd::detail::fused_path(e);
    r.fused = fused ? 1 : 0;
    if (e.path == Path::kHwGemm) {  // §6i.7: the narrow launch of the tile the table's family takes
      const int32_t tile = imd::detail::hw_plan_tile(e.hw, e.m, e.n, e.b, e.hw_len(), table == IMD_TABLE_SM90, sms);
      e.hw_narrow = imd::detail::hw_plan_narrow(e.hw, e.m, e.n, e.b, tile, sms);
    }
    r.fused_large = imd::detail::fused_large(e, table, sms);  // issue 21: per table set and SM count (klstarve, klstrided)
    r.kernel_launches = imd::detail::plan_launches(e, fused, r.fused_large,
                                                   an.options.vec_mode == IMD_VEC_RESIDENT,
                                                   r.gemm_launches);
    // v1.5: the K4 configuration of the plan-time rule (api.cpp uses the same function with
    // the device's SM count) and the autotuning scratch bytes.
    r.sm_count = sms;
    r.k4_config = imd::detail::k4_select(e, sms, table);
    r.table_id = table;
    r.k4_tune_bytes = imd::detail::k4_tune_bytes(e);
    if (plan_st != IMD_STATUS_SUCCESS) return plan_st;
    r.plan_device_bytes = e.device_bytes;
    r.plan_host_bytes = imd::detail::plan_host_bytes(*A, *B, *C, an, e);
    return IMD_STATUS_SUCCESS;
  });
  std::memcpy(out, &r, std::min<size_t>(out->struct_size, sizeof r));
  return static_cast<imd_status_t>(r.status);
}

// imd_workspace_layout and imd_workspace_layout_packed.
imd_status_t layout_impl(const imd_tensor_t* A, const imd_tensor_t* B, const imd_tensor_t* C,
                         const imd_options_t* options, const imd_packing_t* packing,
                         imd_region_t* regions, int32_t capacity, int32_t* num_regions,
                         size_t* total) {
  if (capacity < 0 || (capacity > 0 && regions == nullptr)) return IMD_STATUS_INVALID_VALUE;
  return guarded([&] {
    Analysis an;
    if (const imd_status_t st =
            analyze_with(A, B, C, options, imd::detail::k_align_sel(), packing, &an);
        st != IMD_STATUS_SUCCESS)
      return st;
    const int32_t n = std::min<int32_t>(capacity, IMD_REGION_COUNT);
    for (int32_t r = 0; r < n; ++r) regions[r] = {an.layout.offset[r], an.layout.bytes[r]};
    if (num_regions != nullptr) *num_regions = IMD_REGION_COUNT;
    if (total != nullptr) *total = static_cast<size_t>(an.layout.total);
    return IMD_STATUS_SUCCESS;
  });
}

}  // namespace

extern "C" {

imd_status_t imd_lowering(const imd_tensor_t* A, const imd_tensor_t* B, const imd_tensor_t* C,
                          const imd_options_t* options, imd_lowering_t* out) {
  return lowering_impl(A, B, C, options, nullptr, out);
}

imd_status_t imd_lowering_packed(const imd_tensor_t* A, const imd_tensor_t* B,
                                 const imd_tensor_t* C, const imd_options_t* options,
                                 const imd_packing_t* packing, imd_lowering_t* out) {
  return lowering_impl(A, B, C, options, packing, out);
}

imd_status_t imd_workspace_size_packed(const imd_tensor_t* A, const imd_tensor_t* B,
                                       const imd_tensor_t* C, const imd_options_t* options,
                                       const imd_packing_t* packing, size_t* bytes) {
  if (bytes == nullptr) return IMD_STATUS_INVALID_VALUE;
  return guarded([&] {
    Analysis an;
    if (const imd_status_t st =
            analyze_with(A, B, C, options, imd::detail::k_align_sel(), packing, &an);
        st != IMD_STATUS_SUCCESS)
      return st;
    *bytes = static_cast<size_t>(an.layout.total);
    return IMD_STATUS_SUCCESS;
  });
}

imd_status_t imd_workspace_layout(const imd_tensor_t* A, const imd_tensor_t* B,
                                  const imd_tensor_t* C, const imd_options_t* options,
                                  imd_region_t* regions, int32_t capacity,
                                  int32_t* num_regions, size_t* total) {
  return layout_impl(A, B, C, options, nullptr, regions, capacity, num_regions, total);
}

imd_status_t imd_workspace_layout_packed(const imd_tensor_t* A, const imd_tensor_t* B,
                                         const imd_tensor_t* C, const imd_options_t* options,
                                         const imd_packing_t* packing, imd_region_t* regions,
                                         int32_t capacity, int32_t* num_regions,
                                         size_t* total) {
  return layout_impl(A, B, C, options, packing, regions, capacity, num_regions, total);
}

imd_status_t imd_pack_piece_layout(const imd_pack_desc_t* desc, const imd_piece_t* piece,
                                   imd_piece_layout_t* out, int64_t* legal_start,
                                   int64_t* legal_extent) {
  if (out == nullptr || out->struct_size < kPieceLayoutV1Size) return IMD_STATUS_INVALID_VALUE;
  imd_piece_layout_t r;
  std::memset(&r, 0, sizeof r);
  r.struct_size = out->struct_size;
  r.reason = IMD_PIECE_INVALID;
  r.mode = -1;
  r.status = guarded([&] {
    if (desc == nullptr) return IMD_STATUS_INVALID_VALUE;
    PackLowered pl;
    if (const imd_status_t st = imd::detail::pack_lower(*desc, &pl); st != IMD_STATUS_SUCCESS) {
      r.reason = IMD_PIECE_PACK;
      return st;
    }
    imd::detail::PieceLowered pc;
    const imd_status_t st = imd::detail::piece_lower(*desc->tensor, pl, piece, &pc);
    r.reason = pc.reason, r.mode = pc.mode;
    if (st == IMD_STATUS_SUCCESS && pc.rows > 0)
      r.first_row = pc.first_row, r.rows = pc.rows, r.ws_bytes = pc.view.ws_bytes;
    if (legal_start != nullptr) std::copy(pc.start.begin(), pc.start.end(), legal_start);
    if (legal_extent != nullptr) std::copy(pc.extent.begin(), pc.extent.end(), legal_extent);
    return st;
  });
  std::memcpy(out, &r, std::min<size_t>(out->struct_size, sizeof r));
  return static_cast<imd_status_t>(r.status);
}

imd_status_t imd_pack_layout(const imd_pack_desc_t* desc, imd_pack_layout_t* out) {
  if (desc == nullptr || out == nullptr || out->struct_size < kPackLayoutV1Size)
    return IMD_STATUS_INVALID_VALUE;
  imd_pack_layout_t r;
  std::memset(&r, 0, sizeof r);
  r.struct_size = out->struct_size;
  r.status = guarded([&] {
    PackLowered pl;
    const imd_status_t st = imd::detail::pack_lower(*desc, &pl);
    if (pl.lowered) {  // SUCCESS or NOT_SUPPORTED: sizes and layout
      r.format = static_cast<int32_t>(pl.format);  // v1.13 §4b: 1 (k <= 96) or 2
      r.num_moduli = pl.N;
      r.rounding = pl.rounding;
      r.b = pl.b, r.r = pl.r, r.k = pl.k, r.k_hat = pl.k_hat;
      r.kappa = pl.kappa;
      imd_region_t* reg[3] = {&r.sig, &r.flag, &r.res};
      for (int i = 0; i < 3; ++i) *reg[i] = {pl.layout.offset[i], pl.layout.bytes[i]};
      r.pack_bytes = pl.layout.total;
      r.pack_ws_bytes = pl.ws_bytes;
    }
    if (st == IMD_STATUS_SUCCESS) r.key_digest = imd::detail::key_digest(pl.key);
    return st;
  });
  std::memcpy(out, &r, std::min<size_t>(out->struct_size, sizeof r));
  return static_cast<imd_status_t>(r.status);
}

// DESIGN §6j (spec/oracle.py output_pack_layout): the plan's checks (as imd_lowering_packed),
// the reader's (imd_pack_layout), then the reasons in their order. One hook snapshot for all.
imd_status_t imd_output_pack_layout(const imd_tensor_t* A, const imd_tensor_t* B,
                                    const imd_tensor_t* C, const imd_options_t* options,
                                    const imd_packing_t* packing, const imd_pack_desc_t* reader,
                                    imd_output_pack_t* out) {
  if (reader == nullptr || out == nullptr || out->struct_size < kOutputPackV1Size)
    return IMD_STATUS_INVALID_VALUE;
  imd_output_pack_t r;
  std::memset(&r, 0, sizeof r);
  r.struct_size = out->struct_size;
  r.status = guarded([&] {
    imd::detail::OutputPackPlan keep;
    return imd::detail::output_pack_query(A, B, C, options, packing, *reader,
                                          imd::detail::k_align_sel(), &r, &keep);
  });
  if (r.status != IMD_STATUS_SUCCESS) {  // fields after reason: SUCCESS only
    const int32_t reason = r.reason;
    const imd_status_t st = static_cast<imd_status_t>(r.status);
    std::memset(&r, 0, sizeof r);
    r.struct_size = out->struct_size, r.status = st, r.reason = reason;
  }
  // The fields of a version are written whole or not at all: an API-26 caller (48 bytes, or any
  // size below 56) gets 48.
  std::memcpy(out, &r, out->struct_size >= sizeof r ? sizeof r : kOutputPackV1Size);
  return static_cast<imd_status_t>(r.status);
}

imd_status_t imd_pack_desc_for(const imd_tensor_t* A, const imd_tensor_t* B,
                               const imd_tensor_t* C, const imd_options_t* options,
                               int32_t operand, imd_pack_desc_t* out, int32_t* labels,
                               int32_t capacity) {
  return imd::detail::pack_desc_for(A, B, C, options, imd::detail::k_align_sel(), operand, out,
                                    labels, capacity);
}

}  // extern "C"

imd_status_t imd::detail::output_pack_query(const imd_tensor_t* A, const imd_tensor_t* B,
                                            const imd_tensor_t* C, const imd_options_t* options,
                                            const imd_packing_t* packing,
                                            const imd_pack_desc_t& reader, const KAlignSel& sel,
                                            imd_output_pack_t* out, OutputPackPlan* keep) {
  imd_output_pack_t& r = *out;
  Analysis& an = keep->an;
  if (const imd_status_t st = analyze_with(A, B, C, options, sel, packing, &an);
      st != IMD_STATUS_SUCCESS)
    return st;
  ExecPlan& e = keep->e;
  if (const imd_status_t st = imd::detail::plan_data(an, &e); st != IMD_STATUS_SUCCESS)
    return st;  // §3.2 RN acceptance
  PackLowered& pl = keep->pl;
  if (const imd_status_t st = imd::detail::pack_lower(reader, sel, &pl); st != IMD_STATUS_SUCCESS)
    return st;
  // The reasons (§6j, in this order): the plan's resolved options and k (pack.cpp).
  r.reason = imd::detail::output_pack_reason(an.options, e.k, *C, *reader.tensor, pl);
  if (r.reason != IMD_OUTPUT_PACK_OK) return IMD_STATUS_NOT_SUPPORTED;
  // The workspace: the plan's layout (packed regions omitted), then wg, tv, tg, tm, ts. An empty
  // output has none (the writer's total is 0 and so is b r k of the reader).
  const int64_t rows = pl.b * pl.r;  // b r k = C's element count: no overflow
  const std::optional<imd::detail::ToPackLayout> tp =
      imd::detail::to_pack_layout(an.layout, rows, pl.k);
  if (!tp) return IMD_STATUS_INVALID_VALUE;  // §4a: a size past uint64
  // Launches: the plan's at the reference device, K5 (and k5_nan, §6b.12) replaced by K6P,
  // K6 and K6X. An empty output launches nothing.
  int64_t launches = 0;
  if (e.path != imd::detail::Path::kNoop) {
    const int64_t k4 = imd::detail::plan_k4_counts(e, imd::detail::production_launch_limits()).launches;
    const int64_t plan = imd::detail::plan_launches(
        e, imd::detail::fused_path(e),
        imd::detail::fused_large(e, IMD_TABLE_SM89, imd::detail::kK4ReferenceSms),
        an.options.vec_mode == IMD_VEC_RESIDENT, k4);
    const int64_t k5 = e.packed != 0 ? 2 : 1;
    launches = plan - k5 + kToPackKernels > INT32_MAX ? INT32_MAX : plan - k5 + kToPackKernels;
  }
  r.kernel_launches = static_cast<int32_t>(launches);
  r.pack_bytes = pl.layout.total;
  r.ws_bytes = tp->total;
  r.rows = rows;
  r.row_length = pl.k;
  // Host API 27: K6's load and index layout, by the launch's own rule (pack.cpp), from the index
  // vectors' descriptor. An empty output launches no K6: both 0.
  if (rows > 0 && pl.k > 0) {
    imd::detail::VecDesc tv;
    if (!imd::detail::to_pack_vectors(an.lowered, e, *C, *reader.tensor, pl, &tv))
      return IMD_STATUS_INVALID_VALUE;  // unreachable (MODES)
    r.load = imd::detail::to_pack_load(tv).load;
    r.records = r.load != IMD_OUTPUT_PACK_LOAD_BYTE && imd::detail::to_pack_group_records_fit(tv) ? 1 : 0;
  }
  return IMD_STATUS_SUCCESS;
}

imd_status_t imd::detail::pack_desc_for(const imd_tensor_t* A, const imd_tensor_t* B,
                                        const imd_tensor_t* C, const imd_options_t* options,
                                        const KAlignSel& sel, int32_t operand,
                                        imd_pack_desc_t* out, int32_t* labels,
                                        int32_t capacity) {
  if ((operand != 0 && operand != 1) || out == nullptr ||
      out->struct_size < sizeof(imd_pack_desc_t) || capacity < 0 ||
      (capacity > 0 && labels == nullptr))
    return IMD_STATUS_INVALID_VALUE;
  return guarded([&] {
    Analysis an;
    if (const imd_status_t st = imd::detail::analyze(A, B, C, options, sel, &an);
        st != IMD_STATUS_SUCCESS)
      return st;
    // A pack is for the emulated GEMM: its orders are the canonical ones, not HWGEMM's (§6i.2).
    if (const imd_status_t st = imd::detail::lower(*A, *B, *C, &an.lowered); st != IMD_STATUS_SUCCESS)
      return st;
    const imd::detail::Lowered& lw = an.lowered;
    const imd_tensor_t& X = operand == 0 ? *A : *B;
    const imd_tensor_t& P = operand == 0 ? *B : *A;
    const int role = (operand == 0) != lw.swapped ? 0 : 1;
    using imd::detail::LabelClass;
    const int cls[3] = {static_cast<int>(LabelClass::K), static_cast<int>(LabelClass::L),
                        role == 0 ? static_cast<int>(LabelClass::I) : static_cast<int>(LabelClass::J)};
    const auto in = [](const imd_tensor_t& t, int32_t lab) {
      for (int32_t p = 0; p < t.rank; ++p)
        if (t.label[p] == lab) return true;
      return false;
    };
    std::vector<int32_t> lists[3];  // K, L, R
    for (int cl = 0; cl < 3; ++cl)
      for (const int32_t lab : lw.order[cls[cl]])
        if (in(X, lab)) lists[cl].push_back(lab);  // a partner-only K label is not X's
    // X's labels not in the plan's orders (extent 1): appended by membership.
    for (int32_t p = 0; p < X.rank; ++p) {
      const int32_t lab = X.label[p];
      bool listed = false;
      for (const auto& l : lists) listed = listed || std::find(l.begin(), l.end(), lab) != l.end();
      if (listed) continue;
      lists[!in(*C, lab) ? 0 : in(P, lab) ? 1 : 2].push_back(lab);
    }
    const size_t need = lists[0].size() + lists[1].size() + lists[2].size();
    if (need > static_cast<size_t>(capacity)) return IMD_STATUS_INVALID_VALUE;
    int32_t* w = labels;
    const int32_t* starts[3];
    for (int cl = 0; cl < 3; ++cl) {
      starts[cl] = w;
      for (const int32_t lab : lists[cl]) *w++ = lab;
    }
    const uint32_t size = out->struct_size;
    std::memset(out, 0, sizeof(imd_pack_desc_t));
    out->struct_size = size;
    out->num_moduli = an.options.num_moduli;
    out->rounding = an.options.rounding;
    out->order = IMD_PACK_ORDER_GIVEN;
    out->tensor = operand == 0 ? A : B;
    out->num_contracted = static_cast<int32_t>(lists[0].size());
    out->contracted = lists[0].empty() ? nullptr : starts[0];
    out->num_batch = static_cast<int32_t>(lists[1].size());
    out->batch = lists[1].empty() ? nullptr : starts[1];
    out->num_rows = static_cast<int32_t>(lists[2].size());
    out->rows = lists[2].empty() ? nullptr : starts[2];
    return IMD_STATUS_SUCCESS;
  });
}

extern "C" {

const char* imd_status_string(imd_status_t status) {
  switch (status) {
    case IMD_STATUS_SUCCESS: return "IMD_STATUS_SUCCESS";
    case IMD_STATUS_INVALID_VALUE: return "IMD_STATUS_INVALID_VALUE";
    case IMD_STATUS_NOT_SUPPORTED: return "IMD_STATUS_NOT_SUPPORTED";
    case IMD_STATUS_ALIASING: return "IMD_STATUS_ALIASING";
    case IMD_STATUS_INSUFFICIENT_WORKSPACE: return "IMD_STATUS_INSUFFICIENT_WORKSPACE";
    case IMD_STATUS_MISALIGNED: return "IMD_STATUS_MISALIGNED";
    case IMD_STATUS_CUDA_ERROR: return "IMD_STATUS_CUDA_ERROR";
    case IMD_STATUS_ALLOC_FAILED: return "IMD_STATUS_ALLOC_FAILED";
    case IMD_STATUS_PACK_MISMATCH: return "IMD_STATUS_PACK_MISMATCH";
  }
  return "IMD_STATUS_<unknown>";
}

}  // extern "C"
