// Exact workspace layout (docs/DESIGN.md §4a; spec/params.py workspace_size /
// region_offsets; spec/Pipeline.tla LayoutExact).
#pragma once

#include <array>
#include <cstdint>
#include <optional>

#include "export.hpp"

namespace imd::detail {

// PA, PB (v1.21 §6i.2, stage 2): IMD_HWGEMM's FP64 pack buffers; 0 bytes in the other modes.
// PC (§6i.2 staged C, host API 31): one group of batches of C, dense, batch slowest.
enum class Region : int { sA, sB, fA, fB, vec, RA, RB, W, PA, PB, PC, count };

struct WorkspaceShape {
  int64_t m = 0, n = 0, k = 0, b = 0;  // lowered GEMM view (after the role swap)
  int num_moduli = 0;                  // N
  int residue_group = 0;               // g in [1, N] (0 already replaced by N)
  bool direct = false;                 // mode = DIRECT
  bool vec_resident = false;           // vec_mode = IMD_VEC_RESIDENT (v1.2): no vec region
  int32_t packed = 0;                  // v1.7 (§6b.6): bit 0 / 1 = the post-swap A / B is read
                                       // from a packed operand: no sX, fX, RX region
  int32_t k_align = 0;                 // v1.13 §4b: the plan's resolved A (16 or 64; analyze
                                       // passes it, never a default): k_hat = ceil(k)_A
};

struct WorkspaceLayout {
  uint64_t total = 0;                                         // workspace_size
  std::array<uint64_t, static_cast<int>(Region::count)> offset{};  // 256-aligned
  std::array<uint64_t, static_cast<int>(Region::count)> bytes{};   // 0 = region absent
};

// v1.21 §6i.2 (spec/IndexMap.tla HwCells): IMD_HWGEMM's K quantum, the pack buffers' k_hat =
// ceil(k)_16 (the GEMM's K tile in every §6i.7 configuration; not EMULATE's k_align).
constexpr int64_t kHwQ = 16;

// §6i.3: the slab length of an IMD_HWGEMM call, imd_options_t.k_slab rounded up to kHwQ, or k
// (one slab) when k_slab is 0 or the rounded length reaches k. Requires k_slab >= 0, k >= 0.
constexpr int64_t hw_slab_len(int64_t k_slab, int64_t k) {
  const int64_t l = k_slab == 0 ? k : (k_slab > INT64_MAX - kHwQ ? INT64_MAX : (k_slab + kHwQ - 1) / kHwQ * kHwQ);
  return l < k ? l : k;
}
// The number of slabs S = ceil(k / L) (1 for k = 0).
constexpr int64_t hw_slab_count(int64_t k_slab, int64_t k) {
  const int64_t l = hw_slab_len(k_slab, k);
  return l == 0 ? 1 : (k + l - 1) / l;
}

// IMD_HWGEMM's workspace when the GEMM runs (non-empty output, k >= 2): vec iff need_vec and
// not vec_resident (8 (2m + 2n + 2k + 3b) bytes, as §4a, with the FULL k), PA = 8 b m k_hat
// iff pack_a, PB = 8 b n k_hat iff pack_b (rows unpadded), k_hat = ceil(slab)_16 (§6i.3: the
// packed regions hold one slab and are reused), PC = 8 stage stage_rows n iff C is staged, at cumulative 256-aligned offsets in the
// region order; every EMULATE region absent. nullopt on uint64 overflow.
struct HwWorkspaceShape {
  int64_t m = 0, n = 0, k = 0, b = 0;  // lowered GEMM view (post-swap)
  int64_t batches_a = 0, batches_b = 0;  // the operands' distinct batches (HwView::batches)
  int64_t slab = 0;                    // hw_slab_len (0: k)
  int64_t stage = 0;                   // §6i.2 staged C: batches per group, 0 none
  int64_t stage_rows = 0;              // ... rows per group (PC = 8 stage stage_rows n)
  bool need_vec = false, vec_resident = false, pack_a = false, pack_b = false;
};
IMD_HOST_INTERNAL std::optional<WorkspaceLayout> hw_workspace_layout(const HwWorkspaceShape& s);

// The §4a layout, or nullopt if a size or the total overflows uint64 (-> INVALID_VALUE).
//   b*m*n = 0                  -> total 0 (no regions)
//   DIRECT, k = 0, k = 1       -> vec only (k = 1 after lowering means K is empty)
//   otherwise                  -> sA sB fA fB vec RA RB W at cumulative 256-aligned offsets
//   vec_resident               -> the same without vec (DIRECT, k = 0, k = 1: no regions)
// k_align not 16 or 64 -> nullopt (a caller that forgot to pass the resolved A).
IMD_HOST_INTERNAL std::optional<WorkspaceLayout> workspace_layout(const WorkspaceShape& s);

// v1.26 §6j (spec/params.py to_pack_workspace): imd_contract_to_pack's workspace, the writer
// plan's layout `writer` (W last) followed by
//   wg  4                the guard: the 4 bytes right after W's last byte (W's end is a multiple
//                        of 16, so wg is inside W's alignment gap unless W ends on a multiple of
//                        256). K6's Shift load reads the aligned word after a group's first word,
//                        so up to these 4 bytes past W; K6P zeroes them, so they are written
//   tv  24 (rows + k_r)  int64 (W offset, sigma index, tau index) per reader row and reader k-bar
//   tg  16 ceil(k_r / 4) int32 (W offset, sigma index, tau index, 0) of the first k-bar of each
//                        group of 4: K6's index where every entry fits int32 (else unused)
//   tm  rows             u8 marks: rows left to K6X
//   ts  16               int32 E_r, E_max, any writer flag, 0
// tv, tg, tm and ts at 256-aligned offsets after wg (rows = the reader's b r, k_r its k). An empty
// output (rows k_r = 0) has none and total 0; nullopt on uint64 overflow.
struct ToPackLayout {
  uint64_t wg = 0, tv = 0, tg = 0, tm = 0, ts = 0;  // offsets
  uint64_t total = 0;
};
constexpr uint64_t kToPackWgBytes = 4;
constexpr uint64_t kToPackTsBytes = 16;
IMD_HOST_INTERNAL std::optional<ToPackLayout> to_pack_layout(const WorkspaceLayout& writer, int64_t rows,
                                                             int64_t k_r);

}  // namespace imd::detail
