#include "index_map.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <utility>

#include "checked.hpp"
#include "k4_launches.hpp"

namespace imd::detail {
namespace {

constexpr int kA = 0, kB = 1, kC = 2;

// §5 step 9 for one label appended to a group's fused modes (canonical order): merge into the
// last mode iff s_X(new) = s_X(last) e(last) for every tensor X (stride-0 carriers included;
// a tensor that does not carry the group has stride 0 on both, where the test holds).
void fuse_append(std::vector<FusedMode>& f, const LabelInfo& li) {
  bool merge = !f.empty();
  for (int x = 0; merge && x < 3; ++x) {
    int64_t next = 0;
    merge = mul_i64(f.back().stride[x], f.back().extent, &next) && next == li.stride[x];
  }
  if (merge) {
    f.back().extent *= li.extent;  // a factor of the group size: no overflow
  } else {
    FusedMode fm;
    fm.extent = li.extent;
    for (int x = 0; x < 3; ++x) fm.stride[x] = li.stride[x];
    f.push_back(fm);
  }
}

}  // namespace

bool descriptor_ok(const imd_tensor_t& t) {
  if (t.rank < 0) return false;
  if (t.rank == 0) return true;
  if (t.extent == nullptr || t.stride == nullptr || t.label == nullptr) return false;
  for (int32_t d = 0; d < t.rank; ++d)
    if (t.extent[d] < 0) return false;
  return true;
}

bool tensor_empty(const imd_tensor_t& t) {
  for (int32_t d = 0; d < t.rank; ++d)
    if (t.extent[d] == 0) return true;
  return false;
}

// §5 row 4, for a non-empty tensor: over the modes with extent > 1 sorted by |stride|
// (ties in mode order), |s_(t)| > sum_{u<t} |s_(u)| (e_(u) - 1). spec/IndexMap.tla
// StrideRule. The prefix sum saturates at 2^64, where the rule has already failed.
bool sorted_stride_rule(const imd_tensor_t& t) {
  std::vector<int32_t> modes;
  for (int32_t d = 0; d < t.rank; ++d)
    if (t.extent[d] > 1) modes.push_back(d);
  std::stable_sort(modes.begin(), modes.end(), [&](int32_t x, int32_t y) {
    return abs_u64(t.stride[x]) < abs_u64(t.stride[y]);
  });
  u128 below = 0;  // sum over earlier modes, capped at 2^64
  constexpr u128 kCap = static_cast<u128>(1) << 64;
  for (int32_t d : modes) {
    const uint64_t s = abs_u64(t.stride[d]);
    if (static_cast<u128>(s) <= below) return false;
    below += static_cast<u128>(s) * static_cast<uint64_t>(t.extent[d] - 1);
    below = std::min(below, kCap);
  }
  return true;
}

// §5 row 5: the element span sum_d |s_d| (e_d - 1) of a non-empty tensor fits int64.
bool span_fits(const imd_tensor_t& t) {
  if (tensor_empty(t)) return true;
  int64_t span = 0;
  for (int32_t d = 0; d < t.rank; ++d) {
    if (t.extent[d] <= 1) continue;
    const uint64_t s = abs_u64(t.stride[d]);
    if (s > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
    int64_t term = 0;
    if (!mul_i64(static_cast<int64_t>(s), t.extent[d] - 1, &term)) return false;
    if (!add_i64(span, term, &span)) return false;
  }
  return true;
}

imd_status_t lower(const imd_tensor_t& A, const imd_tensor_t& B, const imd_tensor_t& C,
                   Lowered* out) {
  const imd_tensor_t* tensors[3] = {&A, &B, &C};
  for (const imd_tensor_t* t : tensors)
    if (!descriptor_ok(*t)) return IMD_STATUS_INVALID_VALUE;

  // Steps 1-2: one entry per distinct label; extents must agree (row 1); a label
  // repeated within A or B is a diagonal, its merged stride is the sum of its strides.
  std::vector<LabelInfo> labels;
  bool merged_stride_overflow = false;
  int pos = 0;
  for (int x = 0; x < 3; ++x) {
    const imd_tensor_t& t = *tensors[x];
    for (int32_t d = 0; d < t.rank; ++d, ++pos) {
      auto it = std::find_if(labels.begin(), labels.end(),
                             [&](const LabelInfo& li) { return li.label == t.label[d]; });
      if (it == labels.end()) {
        LabelInfo li;
        li.label = t.label[d];
        li.extent = t.extent[d];
        li.first_pos = pos;
        labels.push_back(li);
        it = labels.end() - 1;
      } else if (it->extent != t.extent[d]) {
        return IMD_STATUS_INVALID_VALUE;  // row 1: extent mismatch
      }
      it->count[x] += 1;
      if (!add_i64(it->stride[x], t.stride[d], &it->stride[x])) merged_stride_overflow = true;
    }
  }

  // Step 3 / row 2: a repeated label within C, any extent.
  for (const LabelInfo& li : labels)
    if (li.count[kC] > 1) return IMD_STATUS_NOT_SUPPORTED;

  // Step 7 / row 3: a label only in C with extent > 1 (broadcast; a v1 policy).
  for (const LabelInfo& li : labels)
    if (li.count[kC] > 0 && li.count[kA] == 0 && li.count[kB] == 0 && li.extent > 1)
      return IMD_STATUS_NOT_SUPPORTED;

  // Row 4: the sorted-|stride| rule on a non-empty C (sufficient for injective writes).
  const bool c_empty = tensor_empty(C);
  if (!c_empty && !sorted_stride_rule(C)) return IMD_STATUS_INVALID_VALUE;

  // Row 5 (part): spans and merged diagonal strides fit int64.
  if (merged_stride_overflow) return IMD_STATUS_INVALID_VALUE;
  for (const imd_tensor_t* t : tensors)
    if (!span_fits(*t)) return IMD_STATUS_INVALID_VALUE;

  // Steps 4-7: classify by membership; extent-1 labels are dropped (they never enter a
  // product, step 4). A-only / B-only labels are summed (K, stride 0 in
  // the other operand). A C-only label left here has extent 0 (C is empty): it is
  // lowered to I with stride 0 in A, so m = 0 and the plan is a no-op (IndexMap.tla).
  bool zero[4] = {false, false, false, false};  // indexed by LabelClass
  for (LabelInfo& li : labels) {
    const bool a = li.count[kA] > 0, b = li.count[kB] > 0, c = li.count[kC] > 0;
    if (a && b && c) li.cls = LabelClass::L;
    else if (a && c) li.cls = LabelClass::I;
    else if (b && c) li.cls = LabelClass::J;
    else if (c) li.cls = LabelClass::I;  // C-only, extent 0
    else li.cls = LabelClass::K;         // {A,B}, {A} or {B}
    if (li.extent == 0) zero[static_cast<int>(li.cls)] = true;
  }
  int64_t size[4] = {1, 1, 1, 1};
  for (int g = 0; g < 4; ++g) {
    if (zero[g]) {
      size[g] = 0;  // exactly 0, even if the other extents' product would overflow
      continue;
    }
    for (const LabelInfo& li : labels)
      if (li.extent > 1 && static_cast<int>(li.cls) == g && !mul_i64(size[g], li.extent, &size[g]))
        return IMD_STATUS_INVALID_VALUE;  // row 5: extent product exceeds int64
  }

  Lowered r;
  r.m = size[static_cast<int>(LabelClass::I)];
  r.n = size[static_cast<int>(LabelClass::J)];
  r.k = size[static_cast<int>(LabelClass::K)];
  r.b = size[static_cast<int>(LabelClass::L)];

  // Step 8 (coalescing): if C's smallest-|stride| label is in I, swap the operand roles so
  // that j-bar runs along C's fastest axis. On a non-empty C that passed row 4 the smallest
  // |stride| among modes with extent > 1 is unique. The canonical orders are computed in
  // the post-swap frame by build_scatter_vectors.
  if (!c_empty) {
    std::optional<int32_t> fastest;
    for (int32_t d = 0; d < C.rank; ++d) {
      if (C.extent[d] <= 1) continue;
      if (!fastest || abs_u64(C.stride[d]) < abs_u64(C.stride[*fastest])) fastest = d;
    }
    if (fastest) {
      const int32_t lab = C.label[*fastest];
      const auto it = std::find_if(labels.begin(), labels.end(),
                                   [&](const LabelInfo& li) { return li.label == lab; });
      if (it->cls == LabelClass::I) r.swapped = true;
    }
  }
  if (r.swapped) {
    std::swap(r.m, r.n);
    for (LabelInfo& li : labels) {
      std::swap(li.count[kA], li.count[kB]);
      std::swap(li.stride[kA], li.stride[kB]);
      if (li.cls == LabelClass::I) li.cls = LabelClass::J;
      else if (li.cls == LabelClass::J) li.cls = LabelClass::I;
    }
  }

  // Row 5 (rest): lowered operand sizes fit int64. The GemmCoord part is gemm_dims_ok.
  int64_t t0 = 0, t1 = 0;
  if (!mul_i64(r.b, r.m, &t0) || !mul_i64(t0, r.k, &t1)) return IMD_STATUS_INVALID_VALUE;
  if (!mul_i64(r.b, r.n, &t0) || !mul_i64(t0, r.k, &t1)) return IMD_STATUS_INVALID_VALUE;
  if (!mul_i64(r.b, r.m, &t0) || !mul_i64(t0, r.n, &t1)) return IMD_STATUS_INVALID_VALUE;
  // The vec entry count 2m + 2k + 2n + 3b fits int64 whenever the §4a vec byte size
  // (8x that, overflow-checked in uint64 by workspace_layout) does.

  // Step 8: canonical orders in the post-swap frame (the swap above came first).
  const int big = r.m >= r.n ? kA : kB, oth = big == kA ? kB : kA;
  for (int g = 0; g < 4; ++g) {
    std::vector<const LabelInfo*> grp;
    for (const LabelInfo& li : labels)
      if (static_cast<int>(li.cls) == g && li.extent != 1) grp.push_back(&li);
    auto key = [&](const LabelInfo* l) -> std::array<uint64_t, 4> {
      const uint64_t a = abs_u64(l->stride[kA]), b = abs_u64(l->stride[kB]),
                     c = abs_u64(l->stride[kC]), p = static_cast<uint64_t>(l->first_pos);
      switch (static_cast<LabelClass>(g)) {
        case LabelClass::I: return {c, a, p, 0};
        case LabelClass::J: return {c, b, p, 0};
        case LabelClass::L: return {c, a, b, p};
        case LabelClass::K: return {abs_u64(l->stride[big]), abs_u64(l->stride[oth]), p, 0};
      }
      return {};
    };
    // Keys are distinct: positions are.
    std::sort(grp.begin(), grp.end(),
              [&](const LabelInfo* x, const LabelInfo* y) { return key(x) < key(y); });
    // Step 9: fusion. A tensor that does not carry the group has stride 0 on both modes,
    // where the condition holds trivially, so checking all three tensors is the rule.
    for (const LabelInfo* li : grp) {
      r.order[g].push_back(li->label);
      fuse_append(r.fused[g], *li);
    }
  }

  r.labels = std::move(labels);
  *out = std::move(r);
  return IMD_STATUS_SUCCESS;
}

const LabelInfo* find_label(const Lowered& lw, int32_t label) {
  for (const LabelInfo& li : lw.labels)
    if (li.label == label) return &li;
  return nullptr;
}

void adopt_order(Lowered* lw, int g, const std::vector<int32_t>& order) {
  lw->order[g] = order;
  lw->fused[g].clear();
  for (const int32_t lab : order) fuse_append(lw->fused[g], *find_label(*lw, lab));
}

bool gemm_dims_ok(const Lowered& lw) { return lw.m <= kK4MaxM; }

int64_t scatter_vector_count(const Lowered& lw) {
  return 2 * lw.m + 2 * lw.k + 2 * lw.n + 3 * lw.b;
}

namespace {

constexpr int kRowClass[2] = {static_cast<int>(LabelClass::I), static_cast<int>(LabelClass::J)};
constexpr int kL = static_cast<int>(LabelClass::L), kK = static_cast<int>(LabelClass::K);

// Mixed-radix scatter vector of tensor X over a group's fused modes (first fastest), by an
// odometer: no intermediate leaves the tensor's span (row 5), so int64 is exact.
int64_t* radix_vec(const std::vector<FusedMode>& modes, int X, int64_t size, int64_t* out) {
  std::vector<int64_t> digit(modes.size(), 0);
  int64_t cur = 0;
  for (int64_t q = 0; q < size; ++q) {
    out[q] = cur;
    for (size_t t = 0; t < modes.size(); ++t) {
      const int64_t e = modes[t].extent, s = modes[t].stride[X];
      if (digit[t] + 1 < e) {
        ++digit[t];
        cur += s;
        break;
      }
      cur -= s * (e - 1);
      digit[t] = 0;
    }
  }
  return out + size;
}

}  // namespace

bool k5_batch_fastest(const Lowered& lw) {
  const auto& L = lw.fused[kL];
  const auto& J = lw.fused[static_cast<int>(LabelClass::J)];
  if (L.empty()) return false;
  if (J.empty()) return true;
  return abs_u64(L.front().stride[kC]) < abs_u64(J.front().stride[kC]);
}

PackPivot pack_pivot(const Lowered& lw, int X) {
  // rho = r + rows * lambda: the row group's fused modes, then L's, first fastest.
  uint64_t best = UINT64_MAX;
  int64_t radix = 1, best_radix = 1;
  for (const int g : {kRowClass[X], kL}) {
    for (const FusedMode& fm : lw.fused[g]) {
      const uint64_t s = abs_u64(fm.stride[X]);
      if (s != 0 && s < best) {
        best = s;
        best_radix = radix;
      }
      radix *= fm.extent;  // a prefix product of b * rows, which fits int64
    }
  }
  const uint64_t h_step = lw.fused[kK].empty() ? 0 : abs_u64(lw.fused[kK].front().stride[X]);
  PackPivot p;
  if (best != UINT64_MAX && (h_step == 0 || best < h_step)) {
    p.along_rows = true;
    p.radix = best_radix;
  }
  return p;
}

void build_scatter_vectors(const Lowered& lw, int64_t* out) {
  const auto& I = lw.fused[static_cast<int>(LabelClass::I)];
  const auto& J = lw.fused[static_cast<int>(LabelClass::J)];
  const auto& K = lw.fused[kK];
  const auto& L = lw.fused[kL];
  out = radix_vec(I, kA, lw.m, out);
  out = radix_vec(K, kA, lw.k, out);
  out = radix_vec(L, kA, lw.b, out);
  out = radix_vec(K, kB, lw.k, out);
  out = radix_vec(J, kB, lw.n, out);
  out = radix_vec(L, kB, lw.b, out);
  out = radix_vec(I, kC, lw.m, out);
  out = radix_vec(J, kC, lw.n, out);
  radix_vec(L, kC, lw.b, out);
}

namespace {

struct HwMode {
  int64_t extent = 0, stride = 0;
};

// spec HwFm: group g's order, fused over tensor X's strides alone.
std::vector<HwMode> hw_fused(const Lowered& lw, int X, int g) {
  std::vector<HwMode> f;
  for (const int32_t label : lw.order[g]) {
    const LabelInfo* li = find_label(lw, label);
    const int64_t e = li->extent, s = li->stride[X];
    int64_t next = 0;
    if (!f.empty() && mul_i64(f.back().stride, f.back().extent, &next) && next == s)
      f.back().extent *= e;  // a factor of the group size: no overflow
    else
      f.push_back({e, s});
  }
  return f;
}

// spec HwAcc: X's 2-D view with first index in group rg and second in group cg.
HwAccess hw_access(const Lowered& lw, int X, int rg, int cg) {
  const std::vector<HwMode> fr = hw_fused(lw, X, rg), fc = hw_fused(lw, X, cg);
  const int64_t sr = fr.empty() ? 0 : fr.front().stride;
  const int64_t sc = fc.empty() ? 0 : fc.front().stride;
  const bool one = fr.size() <= 1 && fc.size() <= 1;
  const bool unit = fr.empty() || fc.empty() || sr == 1 || sc == 1;
  HwAccess a;
  a.row = fc.empty() || sc == 1 ? true : fr.empty() || sr == 1 ? false : sr > sc;
  a.ld = a.row ? sr : sc;
  a.affine = one && sr >= 0 && sc >= 0 && unit;
  return a;
}

// spec HwPair: C's columns j and j + 1 (j even) are neighbours in memory.
bool hw_pairs(const Lowered& lw) {
  const std::vector<HwMode> f = hw_fused(lw, kC, static_cast<int>(LabelClass::J));
  return !f.empty() && f.front().stride == 1 && (f.size() == 1 || f.front().extent % 2 == 0);
}

// spec HwRowsOK: whether A's own row order is worth what it does to C's stores. It moves
// neighbouring rows of C apart: about 1/8 to 1/4 of a packed element for each of the b m n elements
// of C (H100 and H200), against a pack of b m k. A near tie goes to no pack: it needs no workspace.
bool hw_rows_ok(const Lowered& lw) { return lw.n <= i128{8} * lw.k; }

// The columns between two neighbours of C in lw's order of J; 1 if J has no unit stride of C (there
// are no neighbours to lose).
int64_t hw_columns_apart(const Lowered& lw) {
  int64_t p = 1;
  for (const int32_t label : lw.order[static_cast<int>(LabelClass::J)]) {
    const LabelInfo* li = find_label(lw, label);
    if (abs_u64(li->stride[kC]) == 1) return p;
    p *= li->extent;  // a factor of n
  }
  return 1;
}

// spec HwColumnsOK: whether J's order in lw (the operand's) is worth what it does to C's stores.
// p = hw_columns_apart. A warp stores 8 neighbouring columns; from p = 8 on none of them are
// neighbours in C. Each element of C then costs about 2.5 packed elements more (H100 2.3-2.7, H200
// 2.2-2.4 at p = 16 and 64), at p = 4 about 1: 2.5 min(p, 8) / 8, on b m n elements against a pack
// of b n k.
bool hw_columns_ok(const Lowered& lw) {
  const int64_t p = hw_columns_apart(lw);
  return p == 1 || i128{5} * lw.m * std::min<int64_t>(p, 8) <= i128{16} * lw.k;
}

// spec OperandOrd: group g in operand X's own order.
std::vector<int32_t> hw_own_order(const Lowered& lw, int X, int g) {
  std::vector<int32_t> own = lw.order[g];
  const auto key = [&](int32_t label) -> std::array<uint64_t, 3> {
    const LabelInfo* l = find_label(lw, label);
    return {abs_u64(l->stride[X]), abs_u64(l->stride[kC]), static_cast<uint64_t>(l->first_pos)};
  };
  std::sort(own.begin(), own.end(), [&](int32_t x, int32_t y) { return key(x) < key(y); });
  return own;
}

// Non-negative 128-bit integers that stop at the top instead of overflowing.
constexpr i128 kSatMax = static_cast<i128>(~u128{0} >> 1);
i128 sat_mul(i128 a, i128 b) {
  i128 r = 0;
  return __builtin_mul_overflow(a, b, &r) ? kSatMax : r;
}
i128 sat_add(i128 a, i128 b) {
  i128 r = 0;
  return __builtin_add_overflow(a, b, &r) ? kSatMax : r;
}

// What a plan costs, in multiply-adds (one takes about 0.043 ps on an H100 or H200). Only for
// comparing plans of one contraction. It must not depend on the card, because the choice decides
// the workspace. `lw`: before hw_orders. Units, from runs on both cards (DESIGN §6i.2):
constexpr int kCostPack = 96;        // one packed element (5.0-6.2 ps; rounded down)
constexpr int kCostBatchStore = 600; // one element of C if C's unit stride is a batch (26-37 ps)
constexpr int kCostColumnStore = 30; // ... if C's neighbours are p columns apart, times min(p, 8)
constexpr int kCostReread = 32;      // one element read from memory once more (estimate)
constexpr int kCostTile = 128;       // a tile's fixed work, in steps of k (estimate)
constexpr int64_t kCostCache = int64_t{24} << 20;  // an operand up to this size stays in L2
constexpr int kTileWeight[kHwTileCount] = {24, 25, 28, 26, 31};  // per flop, over 24; 32x64: never picked here (k = 0)
i128 hw_cost(Lowered lw) {
  hw_orders(&lw);
  const HwView v = hw_view(lw);
  const int32_t t = hw_plan_tile(v, lw.m, lw.n, lw.b, 0, true, 132);
  const int64_t gm = hw_swaps(v) ? lw.n : lw.m, gn = hw_swaps(v) ? lw.m : lw.n;
  const i128 tiles = i128{(gm - 1) / kHwTiles[t].m + 1} * ((gn - 1) / kHwTiles[t].n + 1) * lw.b;
  i128 cost = sat_mul(tiles * kHwTiles[t].m * kHwTiles[t].n * kTileWeight[t] / 24,
                      i128{lw.k} + kCostTile);
  for (const int X : {static_cast<int>(kA), static_cast<int>(kB)}) {
    const int64_t rows = X == kA ? lw.m : lw.n, other = X == kA ? lw.n : lw.m;
    const i128 elements = i128{v.batches[X]} * rows * lw.k;  // <= b rows k: fits int64
    if (!v.acc[X].affine) cost = sat_add(cost, kCostPack * elements);
    if (i128{8} * rows * lw.k > kCostCache) {  // read again for every batch and every strip of C
      const int64_t strip = X == kA ? 1024 : 2048;
      const i128 reads = i128{lw.b / v.batches[X]} * ((other - 1) / strip + 1);
      cost = sat_add(cost, sat_mul(kCostReread * elements, reads - 1));
    }
  }
  bool batch_fastest = false;
  for (const int32_t label : lw.order[kL])
    batch_fastest = batch_fastest || abs_u64(find_label(lw, label)->stride[kC]) == 1;
  const int64_t p = hw_columns_apart(lw);
  const int store = batch_fastest ? kCostBatchStore
                    : p > 1 ? kCostColumnStore * static_cast<int>(std::min<int64_t>(p, 8)) : 0;
  return sat_add(cost, i128{store} * lw.b * lw.m * lw.n);
}

// spec HwMove: the labels of group g (I or J) outside `stay` become batch labels, behind the old
// ones and in the order of C's strides. False if a lowered size no longer fits int64. K keeps its
// order although m and n change: it decides the bits.
bool hw_move(Lowered* lw, int g, const std::vector<int32_t>& stay) {
  std::vector<int32_t> kept, batch;
  int64_t& rows = g == static_cast<int>(LabelClass::I) ? lw->m : lw->n;
  for (const int32_t label : lw->order[g]) {
    if (std::find(stay.begin(), stay.end(), label) != stay.end()) {
      kept.push_back(label);
      continue;
    }
    batch.push_back(label);
    for (LabelInfo& li : lw->labels) {
      if (li.label != label) continue;
      li.cls = LabelClass::L;
      rows /= li.extent;
      lw->b *= li.extent;  // b m n does not change
    }
  }
  // (distinct: a valid C has no two modes of the same |stride|)
  std::sort(batch.begin(), batch.end(), [&](int32_t x, int32_t y) {
    return abs_u64(find_label(*lw, x)->stride[kC]) < abs_u64(find_label(*lw, y)->stride[kC]);
  });
  std::vector<int32_t> L = lw->order[kL];
  L.insert(L.end(), batch.begin(), batch.end());
  adopt_order(lw, g, kept);
  adopt_order(lw, kL, L);
  int64_t t = 0;
  return mul_i64(lw->b * lw->m, lw->k, &t) && mul_i64(lw->b * lw->n, lw->k, &t);
}

// Whether the call should stay one product because its packs, at least one, are all cheap. Every packed element
// takes part in `uses` multiply-adds: the pack costs kCostPack / uses of the call and has k / uses of C's size. One product
// then has fewer partly empty tiles and reads its operands once, which hw_cost undercounts (H200, DESIGN 6i.2). The limits: 1 % of the call
// and 1/8 of C. Only from k = 256 on: at short k a pack costs more than kCostPack per element, and C should stay plain for
// the short store. And only from 2^34 multiply-adds on: the pack and its index vectors (K0) are up to two more launches of
// about 3 us, 1 % of a call of that size (0.7 ms). One decision for the whole call, on the plan that would run: if one
// operand's pack is dear, if hw_orders reads an operand in an order that moves C's neighbours apart instead of packing it,
// or if a staged C would be cut into blocks of rows (each a small GEMM with a last round of its own), hw_cost decides.
constexpr int64_t kHwOneUses = 100 * kCostPack, kHwOneKmin = 256, kHwOneWork = int64_t{1} << 34;
bool hw_one_product(const Lowered& lw) {
  if (lw.k < kHwOneKmin || i128{lw.b} * lw.m * lw.n * lw.k < kHwOneWork) return false;
  Lowered o = lw;
  hw_orders(&o);
  if (o.order[kRowClass[kA]] != lw.order[kRowClass[kA]] || hw_columns_apart(o) != 1) return false;
  const HwView v = hw_view(o);
  bool packed = false;
  for (const int X : {static_cast<int>(kA), static_cast<int>(kB)}) {
    if (v.acc[X].affine) continue;
    packed = true;
    const i128 uses = i128{o.b / v.batches[X]} * (X == kA ? o.n : o.m);
    if (uses < kHwOneUses || uses < i128{8} * o.k) return false;
  }
  int64_t rows = 0;  // slab 0: the choice must not depend on the slab length
  return packed && (hw_stage_group(o, v, 0, &rows) == 0 || rows >= o.m);
}

}  // namespace

void hw_batches(Lowered* lw, std::optional<Lowered>* before) {
  if (lw->m <= kHwMaxMN && lw->n <= kHwMaxMN && hw_one_product(*lw)) return;
  for (const int X : {static_cast<int>(kA), static_cast<int>(kB)}) {
    const int g = kRowClass[X];
    const bool over = lw->m > kHwMaxMN || lw->n > kHwMaxMN;
    if (!over && hw_access(*lw, X, g, kK).affine) continue;  // in place, and C in its own order
    const std::vector<HwMode> K = hw_fused(*lw, X, kK);
    if (K.size() != 1 || K.front().stride < 0) continue;  // no choice of rows puts X in place
    const std::vector<int32_t> own = hw_own_order(*lw, X, g);
    std::optional<Lowered> best;
    i128 least = 0;
    bool scored = false;  // `least` is set: over the limit, any legal candidate beats none
    for (size_t a = 0; a < own.size(); ++a) {
      const LabelInfo* li = find_label(*lw, own[a]);
      if (K.front().stride != 1 && li->stride[X] != 1) continue;  // X needs a unit stride
      for (size_t z = a + 1; z <= own.size(); ++z) {  // the rows that stay: own[a, z), one run of X
        if (z > a + 1) {
          const LabelInfo* next = find_label(*lw, own[z - 1]);
          int64_t s = 0;
          if (!mul_i64(li->stride[X], li->extent, &s) || s != next->stride[X]) break;
          li = next;
        }
        if (z - a == own.size()) continue;  // nothing would move
        Lowered t = *lw;
        if (!hw_move(&t, g, {own.begin() + a, own.begin() + z})) continue;
        if (t.m > kHwMaxMN || t.n > kHwMaxMN) continue;
        Lowered ordered = t;
        hw_orders(&ordered);
        if (!hw_access(ordered, X, g, kK).affine) continue;
        if (!scored && !over) least = hw_cost(*lw), scored = true;
        const i128 cost = hw_cost(t);
        if (scored && cost >= least) continue;  // a tie keeps the plan without the move
        least = cost, scored = true;
        best = std::move(t);
      }
    }
    if (!best) continue;
    if (before != nullptr && !before->has_value()) *before = std::move(*lw);
    *lw = std::move(*best);
  }
}

void hw_orders(Lowered* lw) {
  constexpr int K = static_cast<int>(LabelClass::K);
  for (const int X : {static_cast<int>(kA), static_cast<int>(kB)}) {
    const int g = kRowClass[X];
    if (hw_access(*lw, X, g, K).affine) continue;
    const std::vector<int32_t> canonical = lw->order[g], own = hw_own_order(*lw, X, g);
    if (own == canonical) continue;
    adopt_order(lw, g, own);
    const bool worth = X == kA ? hw_rows_ok(*lw) : hw_columns_ok(*lw);
    if (!worth || !hw_access(*lw, X, g, K).affine) adopt_order(lw, g, canonical);
  }
}

HwView hw_view(const Lowered& lw) {
  constexpr int I = static_cast<int>(LabelClass::I), J = static_cast<int>(LabelClass::J),
                K = static_cast<int>(LabelClass::K), L = static_cast<int>(LabelClass::L);
  HwView v;
  v.acc[kA] = hw_access(lw, kA, I, K);
  v.acc[kB] = hw_access(lw, kB, J, K);
  v.acc[kC] = hw_access(lw, kC, I, J);
  v.c_pair = hw_pairs(lw);
  v.batch_affine = lw.fused[L].size() <= 1;
  if (!lw.fused[L].empty())
    for (int x = 0; x < 3; ++x) v.bstride[x] = lw.fused[L].front().stride[x];
  int64_t b = 1;
  for (const FusedMode& f : lw.fused[L]) {
    b *= f.extent;
    for (int x = 0; x < 2; ++x) {
      if (f.stride[x] != 0) v.batches[x] = b;
      if (f.extent > 1 && f.stride[x] % 2 != 0) v.bat_even[x] = false;
    }
  }
  v.need_vec = !v.acc[kA].affine || !v.acc[kB].affine || !v.acc[kC].affine || !v.batch_affine;
  return v;
}

int64_t& hw_stage_override() {
  static int64_t v = -1;
  return v;
}
int64_t& hw_stage_rows_override() {
  static int64_t v = -1;
  return v;
}

// spec-free helper: the offset in tensor X of index `idx` of group g (first fused mode fastest).
namespace {
int64_t hw_offset(const Lowered& lw, int g, int X, int64_t idx) {
  int64_t off = 0;
  for (const FusedMode& f : lw.fused[g]) {
    off += idx % f.extent * f.stride[X];
    idx /= f.extent;
  }
  return off;
}
}  // namespace

// §6i.2 staged C (immerdink-eval analysis/20261209-staged-c/rule.py, from the store-c study):
// lines = the distinct 128-byte lines of C's elements in rows 0..7 x columns 0, 2, 4, 6 (one warp
// store); a direct element costs w = 3 lines / 32 copied elements, doubled when four neighbouring
// batches' tiles do not fit in one round of 132 (their stores into one sector then do not meet in
// L2); the staged copy costs u = 1 + 2^21 / (b m n). Stage iff min(k, L) <= 2560 (w - u), in
// integers min(k, L) b m n <= 80 ((3 lines d - 32) b m n - 2^26). The family-90 tile on 132 SMs,
// as the move choice: the decision sets the workspace, which must not depend on the card.
// A group (copy v2, analysis/20261209-steps345-job review): u batches fill a 128-byte line of C
// (u = 16, or the first batch extent if smaller), so G is a multiple of u; G m n <= 2^22 (PC <= 32
// MiB) where u m n fits; else G = u with all rows while u m n <= 2^24 (128 MiB; immerdink-eval
// analysis/20261209-copyv2-job: splitting rows cost the GEMM 5 %); else G = u and the rows are split
// into blocks of R, a multiple of 128 (the tile height) with u R n <= 2^22, at least 128. G <= b and
// <= 65520 (one batch chunk).
int64_t hw_stage_group(const Lowered& lw, const HwView& v, int64_t slab, int64_t* rows) {
  const std::vector<FusedMode>& Lf = lw.fused[kL];
  *rows = 0;
  const int64_t ov = hw_stage_override();
  if (ov == 0 || v.acc[kC].affine || v.c_pair || Lf.empty() || abs_u64(Lf.front().stride[kC]) != 1)
    return 0;
  const int64_t rov = hw_stage_rows_override();
  if (ov > 0) {
    *rows = rov > 0 ? std::min(rov, lw.m) : lw.m;
    return std::min(ov, lw.b);
  }
  if (Lf.front().extent < 8) return 0;
  constexpr int I = static_cast<int>(LabelClass::I), J = static_cast<int>(LabelClass::J);
  int64_t line[32];
  int lines = 0;
  for (int64_t i = 0; i < std::min<int64_t>(lw.m, 8); ++i)
    for (int64_t j = 0; j < std::min<int64_t>(lw.n, 7); j += 2) {
      const int64_t o = hw_offset(lw, I, kC, i) + hw_offset(lw, J, kC, j);  // |o| < 2^63 / 8
      const int64_t q = o >= 0 ? o / 16 : -((-o + 15) / 16);  // floor(8 o / 128)
      if (std::find(line, line + lines, q) == line + lines) line[lines++] = q;
    }
  const int32_t t = hw_plan_tile(v, lw.m, lw.n, lw.b, 0, true, 132);
  const i128 per_batch = i128{(lw.m - 1) / kHwTiles[t].m + 1} * ((lw.n - 1) / kHwTiles[t].n + 1);
  const int d = 3 * per_batch >= 132 ? 2 : 1;
  const i128 U = i128{lw.m} * lw.n * lw.b;  // fits int64 (C's elements)
  const int64_t kk = slab > 0 && slab < lw.k ? slab : lw.k;
  if (i128{kk} * U > 80 * ((i128{3} * lines * d - 32) * U - (i128{1} << 26))) return 0;
  const int64_t u = std::min<int64_t>(16, Lf.front().extent);
  constexpr i128 kPc = i128{1} << 22;  // elements of PC: 32 MiB
  constexpr i128 kPcLine = i128{1} << 24;  // ... up to 128 MiB for one line's batches with all rows (copy-v2 job:
                                           // a row split costs the GEMM 5 % on batchfast, more than the copy saves)
  const i128 mn = i128{lw.m} * lw.n;
  int64_t g, r = lw.m;
  if (u * mn <= kPc) {
    g = static_cast<int64_t>(std::min<i128>(kPc / mn / u * u, 65520));
  } else if (u * mn <= kPcLine) {
    g = u;
  } else {
    g = u;
    r = static_cast<int64_t>(std::max<i128>(128, kPc / (i128{u} * lw.n) / 128 * 128));
  }
  if (rov > 0) r = rov;
  *rows = std::min(r, lw.m);
  return std::min(g, lw.b);
}

bool hw_dims_ok(const Lowered& lw, int64_t slab) {
  return lw.m <= kHwMaxMN && lw.n <= kHwMaxMN && (slab > 0 ? slab : lw.k) <= kHwMaxK;
}

}  // namespace imd::detail
