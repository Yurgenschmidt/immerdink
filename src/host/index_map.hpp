// IndexMap: label lowering and legality (docs/DESIGN.md §5).
//
// Steps 1-7 (extent agreement, diagonals, repeated-C rejection, extent-1 drop, I/J/K/L
// classification, single-operand labels, C-only labels), step 8 (the coalescing role swap,
// then the canonical label orders in the post-swap frame), step 9 (fusion), step 10 (int64
// additive scatter vectors, built from the fused modes) and the legality rows 1-5 of the
// §5 status table. Rows 6-7 (ALIASING, MISALIGNED) are execute-time checks (api.cpp).
//
// Fusion merges consecutive labels of a group without changing the canonical enumeration,
// so the scatter vectors (and every result) are the same with or without it; it shortens
// the mode lists that the pack's pivot choice (pack_pivot) works with.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "export.hpp"
#include "hw_rules.hpp"
#include "immerdink/immerdink_host.h"

namespace imd::detail {

enum class LabelClass : uint8_t { I, J, K, L };

// One distinct label after steps 1-2 (diagonals merged: strides summed per tensor).
struct LabelInfo {
  int32_t label = 0;
  int64_t extent = 0;
  int count[3] = {0, 0, 0};       // occurrences in A, B, C
  int64_t stride[3] = {0, 0, 0};  // merged stride per tensor; 0 where absent (step 6)
  int first_pos = 0;              // first position in A.labels ++ B.labels ++ C.labels
  LabelClass cls = LabelClass::K; // steps 5-7 (extent-1 labels are dropped by step 4)
};

// One mode of a group after step 9: extent and stride per tensor (post-swap A, B, C; 0
// where the tensor does not carry the group or carries it with stride 0).
struct FusedMode {
  int64_t extent = 0;
  int64_t stride[3] = {0, 0, 0};
};

// The GEMM view of §1.1: b independent m x n x k GEMMs, after the role swap.
struct Lowered {
  std::vector<LabelInfo> labels;  // every distinct label, in first-occurrence order
  int64_t m = 0, n = 0, k = 0, b = 0;
  bool swapped = false;  // §5 step 8 coalescing: computing C^T = B^T A^T (A<->B, I<->J)
  // Indexed by LabelClass (I, J, K, L), post-swap frame, extent-1 labels dropped:
  std::vector<int32_t> order[4];    // step 8 canonical label order (first fastest)
  std::vector<FusedMode> fused[4];  // step 9 fused modes, in canonical order

  bool empty_output() const { return b == 0 || m == 0 || n == 0; }
};

// Steps 1-9 and legality rows 1-5 of DESIGN §5, in precedence order, except the
// mode-dependent GemmCoord part of row 5 (gemm_dims_ok). Pure host code; never touches
// tensor data. Returns SUCCESS, INVALID_VALUE or NOT_SUPPORTED; `out` is valid only on
// SUCCESS.
//
// Canonical orders (§5 step 8, post-swap frame, ties by first position in the caller's
// A.labels ++ B.labels ++ C.labels): I by (|s_C|, |s_A|, pos); J by (|s_C|, |s_B|, pos);
// L by (|s_C|, |s_A|, |s_B|, pos); K by (|s_big|, |s_other|, pos), big = A if m >= n.
// Fusion (§5 step 9): consecutive modes g, g' of a group merge iff s_X(g') = s_X(g) e(g)
// for every tensor X carrying the group (I: A, C; J: B, C; K: A, B; L: A, B, C), stride-0
// carriers included.
IMD_HOST_INTERNAL imd_status_t lower(const imd_tensor_t& A, const imd_tensor_t& B,
                                     const imd_tensor_t& C, Lowered* out);

// Descriptor sanity (rank >= 0, arrays non-null for rank > 0, extents >= 0), emptiness (a zero
// extent) and §5 row 5's span rule (sum_d |s_d| (e_d - 1) of a non-empty tensor fits int64);
// shared with the pack descriptor checks (pack.cpp).
bool descriptor_ok(const imd_tensor_t& t);
bool tensor_empty(const imd_tensor_t& t);
bool span_fits(const imd_tensor_t& t);
// §5 row 4 of a non-empty tensor (extents and strides only): no two elements share an address. Also for permute.cpp.
bool sorted_stride_rule(const imd_tensor_t& t);

// The LabelInfo of a label (nullptr if absent).
IMD_HOST_INTERNAL const LabelInfo* find_label(const Lowered& lw, int32_t label);

// DESIGN v1.7 §6b.2: replace group g's canonical order by `order` (a permutation of
// lw->order[g]: the order a plan adopts from a pack) and redo step 9's fusion in it. Any
// order within a class is a valid GEMM view (spec IndexMap, adopted orders).
IMD_HOST_INTERNAL void adopt_order(Lowered* lw, int g, const std::vector<int32_t>& order);

// §5 row 5, GemmCoord part: m <= kK4MaxM = 2^31 - 128 (k4_launches.hpp); n_hat is split into launches and has no such
// limit. DESIGN applies it in EMULATE mode with a non-empty output and k >= 2 only (when the emulated GEMM runs).
IMD_HOST_INTERNAL bool gemm_dims_ok(const Lowered& lw);

// Number of int64 entries of the §4a vec region: 2m + 2k + 2n + 3b.
IMD_HOST_INTERNAL int64_t scatter_vector_count(const Lowered& lw);

// §5 step 10 (scatter vectors) for a non-empty output. Writes the §4a vec region contents
// to out[0, scatter_vector_count): A: row (m), k (k), batch (b); B: k (k), col (n), batch
// (b); C: row (m), col (n), batch (b). Entry q of a group's vector is
// sum_t s_X(mode_t) * digit_t(q) over the group's fused modes (first fastest), in the
// post-swap frame.
IMD_HOST_INTERNAL void build_scatter_vectors(const Lowered& lw, int64_t* out);

// Gather tiling of the K2/K3 pack for operand X (0 = post-swap A, 1 = post-swap B). The
// pack enumerates the operand's rows as rho = r + rows * lambda (a mixed radix over the
// row group's fused modes, then L's) and k-bar. Reads are coalesced along X's
// smallest-|stride| mode: if that is a row or batch mode u whose |stride| is below the
// k-bar step |s_X(first K mode)|, the tile's rows are rho = lo + radix * d with radix =
// the product of the extents before u, and a warp reads along d; otherwise a warp reads
// along k-bar (radix 1). Zero strides are skipped (a broadcast read is one transaction).
struct PackPivot {
  bool along_rows = false;
  int64_t radix = 1;
};
IMD_HOST_INTERNAL PackPivot pack_pivot(const Lowered& lw, int X);

// K5 thread mapping (NOTES-M2M3 #4): true iff C's smallest-|stride| mode is a batch (L)
// mode rather than a J mode (after the §5 step 8 swap it is never in I). Canonical orders
// put each group's smallest |s_C| first, so the first fused modes are compared.
IMD_HOST_INTERNAL bool k5_batch_fastest(const Lowered& lw);

// DESIGN §6i.2 "Row orders" (spec/IndexMap.tla HwOrders): IMD_HWGEMM's orders of I and J. An
// operand that is not affine in the canonical order but is in its own (|s_X|, |s_C|, pos) gets
// its own, so it is read in place and only C is scattered; for J only if that does
// not tear C's neighbouring columns too far apart for this k (index_map.cpp). K and L stay: K's
// order decides the bits. To be called when the hardware GEMM runs, before hw_view.
IMD_HOST_INTERNAL void hw_orders(Lowered* lw);

// DESIGN §6i.2 "Free indices as batches" (spec/IndexMap.tla HwBatch): run free labels as batch
// labels where an operand is then read in place and the plan is cheaper (hw_cost, integers, the
// same for every card and slab length), unless the call as one product packs
// something, every such pack is cheap and C's neighbours stay together (hw_one_product: k >= 256, 2^34
// multiply-adds, at most 1 % of the call and 1/8 of C, no staged C in blocks of rows). It changes m, n, b, the label classes and the orders of L
// and of the operand's rows, never K's. If m or n is over kHwMaxMN, any move that brings both
// within it is taken. To be called when the hardware GEMM runs, before hw_dims_ok and hw_orders.
// `before`: set to the lowering without the moves if there are any.
IMD_HOST_INTERNAL void hw_batches(Lowered* lw, std::optional<Lowered>* before = nullptr);

// DESIGN v1.21 §6i.2 (spec/IndexMap.tla HwFm, HwAcc, HwView): IMD_HWGEMM's per-tensor access,
// a pure function of the lowering (post-swap roles, the orders of hw_orders). X's view of a group
// is the group's label order fused over X's strides ALONE (a label X lacks has stride
// 0 there). X's 2-D view (A: I x K, B: J x K, C: I x J) is AFFINE iff each of its two groups
// is empty or one fused mode, both strides are >= 0 and one of them is exactly +1 (an empty
// group is a free unit dimension). Layout: ROW (second index contiguous, ld = first stride)
// if the second group is empty or has stride 1, else COL (first index contiguous, ld = the
// second stride) if the first is empty or has stride 1, else (not affine) the smaller stride.
struct HwAccess {
  bool affine = false;
  bool row = true;  // ROW: (r, c) at r * ld + c; COL: r + c * ld
  int64_t ld = 0;
};
struct HwView {
  HwAccess acc[3];              // post-swap A (I x K), B (J x K), C (I x J)
  bool batch_affine = false;    // at most one fused L mode (the lowering's fusion)
  int64_t bstride[3] = {0, 0, 0};  // that mode's stride per tensor (0 without L modes)
  // Every batch offset of the post-swap A / B is even: all of its L strides are. With an even ld and a base on a
  // 16-byte boundary the own kernel copies 16 bytes at a time, also when the offsets come from a table.
  bool bat_even[2] = {true, true};
  // The distinct batches of the post-swap A and B (spec HwBatches): L's extents up to the last
  // mode the operand depends on. Batch lambda reads the operand's batch lambda mod batches[x]; a
  // pack holds only these.
  int64_t batches[2] = {1, 1};
  // Columns j and j + 1 (j even) of C are neighbours in memory: J's first mode over C has stride
  // 1, and an even extent or no mode after it. The own kernel then stores them as one 16-byte
  // pair, also when C's rows or its other column modes are scattered.
  bool c_pair = false;
  bool need_vec = true;         // a pack, C's scatter store or per-lambda offsets need vec
  // §6i.2 staged C (set by analyze, not by hw_view: it depends on the options): the GEMM writes
  // groups of `stage` batches into PC, a copy then stores them into C; 0 = the direct store.
  int64_t stage = 0;
  int64_t stage_rows = 0;       // rows per group (a multiple of 128, or m): PC = 8 stage stage_rows n
  constexpr bool fully_affine() const { return !need_vec; }
};
IMD_HOST_INTERNAL HwView hw_view(const Lowered& lw);
// §6i.2 staged C: the batches per group if staging C pays (C's fastest index is the first batch
// mode, extent >= 8; C not affine, no column pairs; the price of one warp store against the copy,
// for a GEMM K extent of `slab`), else 0. The test hook hw_stage_override: -1 the rule, 0 never,
// g > 0 whenever C's fastest index is a batch index (any extent), with g batches per group.
// *rows: the rows per group (hw_stage_rows_override: -1 the rule, r > 0 r rows).
IMD_HOST_INTERNAL int64_t hw_stage_group(const Lowered& lw, const HwView& v, int64_t slab,
                                         int64_t* rows);
IMD_HOST_INTERNAL int64_t& hw_stage_override();
IMD_HOST_INTERNAL int64_t& hw_stage_rows_override();

// The tile of a plan, for the device library and the performance model alike. m, n, b: the
// lowering's. A fully affine call with a column-major C runs as C^T, with m and n swapped, and always on stage 1.
constexpr bool hw_swaps(const HwView& v) { return v.fully_affine() && !v.acc[2].row; }
// k: K of one GEMM (ExecPlan::hw_len), or 0 for a choice that must not depend on it (hw_tile_rule).
constexpr int32_t hw_plan_tile(const HwView& v, int64_t m, int64_t n, int64_t b, int64_t k, bool sm90, int sms) {
  return hw_swaps(v) ? hw_tile_rule(n, m, b, k, sm90, sms, false) : hw_tile_rule(m, n, b, k, sm90, sms);
}
// §6i.7 the narrow last columns (hw_narrow_rule) of the GEMM's own n, for the plan's tile.
constexpr int64_t hw_plan_narrow(const HwView& v, int64_t m, int64_t n, int64_t b, int32_t tile,
                                 int sms) {
  return hw_swaps(v) ? hw_narrow_rule(n, m, b, tile, sms) : hw_narrow_rule(m, n, b, tile, sms);
}
// §6i.7 the launches of one GEMM: the tile, its narrow last columns, and the split of a mostly empty last round
// (hw_split_rule). Not split: a call on stage 1, whatever k routes (a fully affine one runs the own kernel from
// kHwSplitKmin on with every tile), and a staged C, whose groups are GEMMs of their own.
constexpr HwLaunches hw_plan_launches(const HwView& v, int64_t m, int64_t n, int64_t b, int64_t k, bool sm90, int sms) {
  const int32_t tile = hw_plan_tile(v, m, n, b, k, sm90, sms);
  const HwLaunches plan{tile, sm90 ? hw_plan_narrow(v, m, n, b, tile, sms) : 0};
  return !sm90 || hw_swaps(v) || v.stage > 0 ? plan : hw_split_rule(m, n, b, k, plan, sms);
}

// §6i.6 row 5 for HWGEMM (non-empty output, k >= 2): one GEMM's K extent (the slab length,
// §6i.3, or k when slab is 0) <= kHwMaxK and m, n <= kHwMaxMN. CUTLASS rounds both up to a tile
// in 32-bit ints: ceil(k / 16) (gemm_universal.h) and ceil(m / 128) (threadblock_swizzle.h) must
// not pass 2^31 - 1 on the way. n has m's limit: a column-major C runs as C^T, the two swapped.
constexpr int64_t kHwMaxK = (int64_t{1} << 31) - 16;
constexpr int64_t kHwMaxMN = (int64_t{1} << 31) - 128;
IMD_HOST_INTERNAL bool hw_dims_ok(const Lowered& lw, int64_t slab = 0);

}  // namespace imd::detail
