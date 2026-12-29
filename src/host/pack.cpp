#include "pack.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>

#include "analysis.hpp"  // kappa_at_least_T
#include "checked.hpp"
#include "immerdink/detail/constants.hpp"
#include "index_map.hpp"
#include "k_hat.hpp"
#include "plan_data.hpp"  // VecDesc

namespace imd::detail {
namespace {

namespace c = imd::constants;

// One distinct label of the pack's X after §5 step 2 (a repeated label is a diagonal: its
// strides are summed).
struct PackLabel {
  int32_t label = 0;
  int64_t extent = 0;
  int64_t stride = 0;
  int first = 0;  // first position in X's labels
  int cls = -1;   // kPackK / kPackL / kPackR, -1 = not listed
};

PackLabel* find(std::vector<PackLabel>& labs, int32_t label) {
  for (PackLabel& l : labs)
    if (l.label == label) return &l;
  return nullptr;
}

}  // namespace

std::optional<PackLayout> pack_layout(int64_t b, int64_t r, int64_t k, int N, int32_t k_align) {
  PackLayout L;
  if (k_align != kKAlign16 && k_align != kKAlign64) return std::nullopt;
  if (b == 0 || r == 0 || k == 0) return L;  // an empty pack: 0 bytes
  const auto ub = static_cast<uint64_t>(b), ur = static_cast<uint64_t>(r),
             uk = static_cast<uint64_t>(k);
  uint64_t kh = 0, rh = 0, br = 0, sig = 0, res = 0, tail = 0;
  if (!k_hat_of(uk, static_cast<uint64_t>(k_align), &kh) || !align_u64(ur, c::kNAlign, &rh) ||
      !mul_u64(ub, ur, &br) || !mul_u64(br, 2, &sig) ||
      !mul_u64(br, kh, &res) || !mul_u64(res, static_cast<uint64_t>(N), &res) ||
      !mul_u64(rh - ur, kh, &tail) || !add_u64(res, tail, &res))
    return std::nullopt;
  const uint64_t bytes[3] = {sig, br, res};
  uint64_t off = 0;
  for (int i = 0; i < 3; ++i) {
    L.offset[i] = off;
    L.bytes[i] = bytes[i];
    uint64_t a = 0;
    if (!align_u64(bytes[i], c::kRegionAlign, &a) || !add_u64(off, a, &off)) return std::nullopt;
  }
  L.total = off;
  return L;
}

std::optional<uint64_t> pack_ws_bytes(int64_t b, int64_t r, int64_t k) {
  if (b == 0 || r == 0 || k == 0) return uint64_t{0};
  uint64_t v = 0;
  if (!add_u64(static_cast<uint64_t>(r), static_cast<uint64_t>(k), &v) ||
      !add_u64(v, static_cast<uint64_t>(b), &v) || !mul_u64(v, 8, &v) ||
      !align_u64(v, c::kRegionAlign, &v))
    return std::nullopt;
  return v;
}

void pack_fuse_append(std::vector<PackMode>& f, int64_t extent, int64_t stride) {
  int64_t next = 0;
  if (!f.empty() && mul_i64(f.back().stride, f.back().extent, &next) && next == stride)
    f.back().extent *= extent;  // a factor of the class size: no overflow
  else
    f.push_back({extent, stride});
}

std::vector<int64_t> pack_key(int64_t format, int N, int32_t rounding, int64_t b, int64_t r,
                              int64_t k, const std::vector<PackMode>& L,
                              const std::vector<PackMode>& R, const std::vector<PackMode>& K) {
  std::vector<int64_t> w = {format, N, rounding == IMD_TRUNC ? 1 : 0, b, r, k};
  for (const std::vector<PackMode>* f : {&L, &R, &K}) {
    w.push_back(static_cast<int64_t>(f->size()));
    for (const PackMode& m : *f) {
      w.push_back(m.extent);
      w.push_back(m.stride);
    }
  }
  return w;
}

uint64_t key_digest(const std::vector<int64_t>& key) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (const int64_t w : key) {
    const auto u = static_cast<uint64_t>(w);
    for (int i = 0; i < 8; ++i) {
      h ^= (u >> (8 * i)) & 0xffu;
      h *= 0x100000001b3ull;
    }
  }
  return h;
}

int32_t key_mismatch(const std::vector<int64_t>& slot, const std::vector<int64_t>& pack) {
  if (slot == pack) return IMD_PACK_MISMATCH_NONE;
  // The reason of every word of the slot key: format, N, rounding, then EXTENTS for b, r, k,
  // the mode counts and extents, STRIDES for the strides.
  std::vector<int32_t> kind = {IMD_PACK_MISMATCH_FORMAT, IMD_PACK_MISMATCH_MODULI,
                               IMD_PACK_MISMATCH_ROUNDING, IMD_PACK_MISMATCH_EXTENTS,
                               IMD_PACK_MISMATCH_EXTENTS, IMD_PACK_MISMATCH_EXTENTS};
  for (size_t p = 6; p < slot.size();) {
    const int64_t cnt = slot[p];
    kind.push_back(IMD_PACK_MISMATCH_EXTENTS);
    for (int64_t t = 0; t < cnt; ++t) {
      kind.push_back(IMD_PACK_MISMATCH_EXTENTS);
      kind.push_back(IMD_PACK_MISMATCH_STRIDES);
    }
    p += 1 + 2 * static_cast<size_t>(cnt);
  }
  // Word 0 (the format) last: FORMAT means "the same tensor in the other K alignment".
  const size_t n = std::min({slot.size(), pack.size(), kind.size()});
  for (size_t i = 1; i < n; ++i)
    if (slot[i] != pack[i]) return kind[i];
  if (slot.size() != pack.size()) return IMD_PACK_MISMATCH_EXTENTS;  // a count differed
  return IMD_PACK_MISMATCH_FORMAT;
}

imd_status_t pack_lower(const imd_pack_desc_t& d, PackLowered* out) {
  return pack_lower(d, k_align_sel(), out);
}

imd_status_t pack_lower(const imd_pack_desc_t& d, const KAlignSel& sel, PackLowered* out) {
  *out = PackLowered{};
  if (d.struct_size < sizeof(imd_pack_desc_t)) return IMD_STATUS_INVALID_VALUE;
  if (d.num_moduli < c::kNMin || d.num_moduli > c::kNMax ||
      (d.rounding != IMD_RN && d.rounding != IMD_TRUNC) ||
      (d.order != IMD_PACK_ORDER_AUTO && d.order != IMD_PACK_ORDER_GIVEN))
    return IMD_STATUS_INVALID_VALUE;
  if (d.tensor == nullptr || !descriptor_ok(*d.tensor)) return IMD_STATUS_INVALID_VALUE;
  if (d.num_contracted < 0 || d.num_batch < 0 || d.num_rows < 0 ||
      (d.num_contracted > 0 && d.contracted == nullptr) ||
      (d.num_batch > 0 && d.batch == nullptr) || (d.num_rows > 0 && d.rows == nullptr))
    return IMD_STATUS_INVALID_VALUE;
  if (d.order == IMD_PACK_ORDER_AUTO && d.num_rows != 0) return IMD_STATUS_INVALID_VALUE;
  const imd_tensor_t& X = *d.tensor;

  // §5 steps 1-2 on X alone: one entry per distinct label, equal extents, merged strides.
  std::vector<PackLabel> labs;
  bool stride_overflow = false;
  for (int32_t p = 0; p < X.rank; ++p) {
    PackLabel* l = find(labs, X.label[p]);
    if (l == nullptr) {
      labs.push_back({X.label[p], X.extent[p], 0, p, -1});
      l = &labs.back();
    } else if (l->extent != X.extent[p]) {
      return IMD_STATUS_INVALID_VALUE;  // row 1: a repeated label with two extents
    }
    if (!add_i64(l->stride, X.stride[p], &l->stride)) stride_overflow = true;
  }
  // The label lists: each listed label is X's, listed once overall.
  const auto mark = [&](const int32_t* list, int32_t n, int cls) {
    for (int32_t i = 0; i < n; ++i) {
      PackLabel* l = find(labs, list[i]);
      if (l == nullptr || l->cls != -1) return false;
      l->cls = cls;
    }
    return true;
  };
  if (!mark(d.contracted, d.num_contracted, kPackK) || !mark(d.batch, d.num_batch, kPackL) ||
      (d.order == IMD_PACK_ORDER_GIVEN && !mark(d.rows, d.num_rows, kPackR)))
    return IMD_STATUS_INVALID_VALUE;
  for (PackLabel& l : labs) {
    if (l.cls != -1) continue;
    if (d.order == IMD_PACK_ORDER_GIVEN) return IMD_STATUS_INVALID_VALUE;  // a row not listed
    l.cls = kPackR;                                                       // AUTO: the rest
  }
  // §5 row 5 on X: merged strides and the span fit int64, the class sizes too.
  if (stride_overflow || !span_fits(X)) return IMD_STATUS_INVALID_VALUE;
  int64_t size[3] = {1, 1, 1};
  bool zero[3] = {false, false, false};
  for (const PackLabel& l : labs)
    if (l.extent == 0) zero[l.cls] = true;
  for (int cl = 0; cl < 3; ++cl) {
    if (zero[cl]) {
      size[cl] = 0;  // exactly 0, even if the other extents' product would overflow
      continue;
    }
    for (const PackLabel& l : labs)
      if (l.cls == cl && l.extent > 1 && !mul_i64(size[cl], l.extent, &size[cl]))
        return IMD_STATUS_INVALID_VALUE;
  }
  PackLowered& o = *out;
  o.N = d.num_moduli;
  o.rounding = d.rounding;
  o.b = size[kPackL], o.r = size[kPackR], o.k = size[kPackK];
  // v1.13 §4b.5: the pack's A, resolved once here from the call's hook snapshot (the hook
  // if set, else AUTO(k)), then passed explicitly; its format word follows.
  o.k_align = sel.of(o.k);
  o.format = pack_format_of(o.k_align);
  if (!k_hat_of(o.k, int64_t{o.k_align}, &o.k_hat)) return IMD_STATUS_INVALID_VALUE;
  const auto layout = pack_layout(o.b, o.r, o.k, o.N, o.k_align);
  const auto ws = pack_ws_bytes(o.b, o.r, o.k);
  if (!layout || !ws) return IMD_STATUS_INVALID_VALUE;  // §6b.4 sizes exceed uint64
  o.layout = *layout;
  o.ws_bytes = *ws;
  o.kappa = o.k >= 1 ? ceil_sqrt_u64(static_cast<uint64_t>(o.k)) : 0;
  o.lowered = true;

  // §6b.3: K empty after lowering (every contraction with it is DIRECT), RN acceptance.
  const bool k_kept = std::any_of(labs.begin(), labs.end(), [](const PackLabel& l) {
    return l.cls == kPackK && l.extent != 1;
  });
  if (!k_kept) return IMD_STATUS_NOT_SUPPORTED;
  if (o.rounding == IMD_RN && o.k >= 2 && kappa_at_least_T(o.kappa, o.N))
    return IMD_STATUS_NOT_SUPPORTED;

  // Canonical orders: GIVEN as listed, AUTO by (|merged stride|, first position); extent-1
  // labels dropped (§5 step 4); then X's modes fused over X's strides alone.
  const int32_t* lists[3] = {d.contracted, d.batch, d.rows};
  const int32_t counts[3] = {d.num_contracted, d.num_batch, d.num_rows};
  for (int cl = 0; cl < 3; ++cl) {
    std::vector<const PackLabel*> grp;
    if (d.order == IMD_PACK_ORDER_GIVEN) {
      for (int32_t i = 0; i < counts[cl]; ++i) grp.push_back(find(labs, lists[cl][i]));
    } else {
      for (const PackLabel& l : labs)
        if (l.cls == cl) grp.push_back(&l);
      std::sort(grp.begin(), grp.end(), [](const PackLabel* x, const PackLabel* y) {
        const std::array<uint64_t, 2> kx = {abs_u64(x->stride), static_cast<uint64_t>(x->first)},
                                      ky = {abs_u64(y->stride), static_cast<uint64_t>(y->first)};
        return kx < ky;
      });
    }
    for (const PackLabel* l : grp) {
      if (l->extent == 1) continue;
      o.order[cl].push_back(l->label);
      pack_fuse_append(o.fused[cl], l->extent, l->stride);
    }
  }
  o.key = pack_key(o.format, o.N, o.rounding, o.b, o.r, o.k, o.fused[kPackL], o.fused[kPackR],
                   o.fused[kPackK]);
  std::vector<int64_t> ext, str;
  for (const PackLabel& l : labs) ext.push_back(l.extent), str.push_back(l.stride);
  o.one_address = o.layout.total == 0 ||
                  sorted_stride_rule({static_cast<int32_t>(labs.size()), ext.data(), str.data(), nullptr});
  return IMD_STATUS_SUCCESS;
}

imd_status_t piece_struct_status(const imd_piece_t* piece) {
  if (piece == nullptr || piece->struct_size < sizeof(imd_piece_t)) return IMD_STATUS_INVALID_VALUE;
  const auto* bytes = reinterpret_cast<const unsigned char*>(piece);
  if (std::any_of(bytes + sizeof(imd_piece_t), bytes + piece->struct_size,
                  [](unsigned char c) { return c != 0; }))
    return IMD_STATUS_NOT_SUPPORTED;  // a field of a later version
  return IMD_STATUS_SUCCESS;
}

imd_status_t piece_lower(const imd_tensor_t& X, const PackLowered& pl, const imd_piece_t* piece,
                         PieceLowered* out) {
  PieceLowered& o = *out;
  o = PieceLowered{};
  o.reason = IMD_PIECE_INVALID;
  if (const imd_status_t st = piece_struct_status(piece); st != IMD_STATUS_SUCCESS) return st;
  if (piece->rank != X.rank || piece->start == nullptr || piece->extent == nullptr ||
      piece->stride == nullptr)
    return IMD_STATUS_INVALID_VALUE;
  if (!pl.one_address) {
    o.reason = IMD_PIECE_PACK;
    return IMD_STATUS_INVALID_VALUE;
  }
  // The range per distinct label, and the piece's strides merged as X's (a repeated label is a diagonal).
  struct Part {
    int32_t label;
    int64_t start, extent, full;
    i128 stride;
  };
  std::vector<Part> parts;
  bool empty = pl.layout.total == 0;
  for (int32_t p = 0; p < X.rank; ++p) {
    const int64_t s = piece->start[p], e = piece->extent[p];
    if (s < 0 || e < 0 || s > X.extent[p] || e > X.extent[p] - s) return IMD_STATUS_INVALID_VALUE;
    empty = empty || e == 0;
    const auto it = std::find_if(parts.begin(), parts.end(),
                                 [&](const Part& q) { return q.label == X.label[p]; });
    if (it == parts.end())
      parts.push_back({X.label[p], s, e, X.extent[p], piece->stride[p]});
    else if (it->start != s || it->extent != e)
      return IMD_STATUS_INVALID_VALUE;
    else
      it->stride += piece->stride[p];
  }
  if (empty) {
    o.reason = IMD_PIECE_OK;
    return IMD_STATUS_SUCCESS;
  }
  constexpr i128 kMax = INT64_MAX;
  for (const Part& q : parts)
    if (q.stride > kMax || q.stride < -kMax) return IMD_STATUS_INVALID_VALUE;
  if (!span_fits({X.rank, piece->extent, piece->stride, X.label})) return IMD_STATUS_INVALID_VALUE;

  const auto part = [&](int32_t label) -> const Part& {
    return *std::find_if(parts.begin(), parts.end(), [&](const Part& q) { return q.label == label; });
  };
  // The rule: every contracted label complete, and every kept label faster than one with more than
  // one index. `need`: these labels, in that order.
  std::vector<int32_t> kept = pl.order[kPackR];
  kept.insert(kept.end(), pl.order[kPackL].begin(), pl.order[kPackL].end());
  size_t slow = 0;
  for (size_t d = 0; d < kept.size(); ++d)
    if (part(kept[d]).extent > 1) slow = d;
  std::vector<int32_t> need = pl.order[kPackK];
  const size_t num_k = need.size();
  need.insert(need.end(), kept.begin(), kept.begin() + static_cast<std::ptrdiff_t>(slow));
  const auto bad = std::find_if(need.begin(), need.end(), [&](int32_t l) {
    return part(l).extent != part(l).full;
  });
  if (bad != need.end()) {
    o.reason = static_cast<size_t>(bad - need.begin()) < num_k ? IMD_PIECE_CUTS_K : IMD_PIECE_NOT_A_RUN;
    for (int32_t p = 0; p < X.rank; ++p) {
      const bool whole = std::find(need.begin(), need.end(), X.label[p]) != need.end();
      if (o.mode < 0 && X.label[p] == *bad) o.mode = p;
      o.start.push_back(whole ? 0 : piece->start[p]);
      o.extent.push_back(whole ? X.extent[p] : piece->extent[p]);
    }
    return IMD_STATUS_NOT_SUPPORTED;
  }
  // Below: products of parts of b r, which fits int64.
  int64_t radix = 1;
  for (const int32_t l : kept) {
    o.first_row += part(l).start * radix;
    radix *= part(l).full;
  }
  PackLowered& v = o.view;
  v = pl;
  for (int cl = 0; cl < 3; ++cl) {
    v.fused[cl].clear();
    int64_t size = 1;
    for (const int32_t l : pl.order[cl]) {
      const Part& q = part(l);
      if (q.extent == 1) continue;
      size *= q.extent;
      pack_fuse_append(v.fused[cl], q.extent, static_cast<int64_t>(q.stride));
    }
    if (cl == kPackL) v.b = size;
    if (cl == kPackR) v.r = size;
  }
  o.rows = v.b * v.r;
  const auto ws = pack_ws_bytes(v.b, v.r, v.k);
  if (!ws) return IMD_STATUS_INVALID_VALUE;
  v.ws_bytes = *ws;
  o.reason = IMD_PIECE_OK;
  return IMD_STATUS_SUCCESS;
}

int32_t output_pack_reason(const imd_options_t& options, int64_t k, const imd_tensor_t& C,
                           const imd_tensor_t& X, const PackLowered& pl) {
  const auto same_modes = [&] {
    if (X.rank != C.rank) return false;
    for (int32_t p = 0; p < X.rank; ++p) {
      if (X.extent[p] != C.extent[p] || X.stride[p] != C.stride[p]) return false;
      for (int32_t q = 0; q < p; ++q)
        if (X.label[q] == X.label[p]) return false;
    }
    return true;
  };
  const int N = options.num_moduli;
  if (N > kToPackMaxModuli || pl.N != N) return IMD_OUTPUT_PACK_MODULI;
  if (options.rounding != IMD_RN || pl.rounding != IMD_RN) return IMD_OUTPUT_PACK_ROUNDING;
  if (options.mode != IMD_EMULATE || k <= 1) return IMD_OUTPUT_PACK_NO_W;
  if (!same_modes()) return IMD_OUTPUT_PACK_MODES;
  if (pl.k > kToPackMaxRowLength) return IMD_OUTPUT_PACK_ROW_LENGTH;
  return IMD_OUTPUT_PACK_OK;
}

namespace {

__extension__ typedef unsigned __int128 u128;  // gcc, clang and nvcc host compilers

// r^2 <= k 2^120 for r < 2^74, k < 2^64: r^2 as three 64-bit words against (k >> 8, (k & 255) << 56, 0).
bool square_at_most_k120(u128 r, uint64_t k) {
  const uint64_t lo = static_cast<uint64_t>(r), hi = static_cast<uint64_t>(r >> 64);
  const u128 ll = static_cast<u128>(lo) * lo, lh = static_cast<u128>(lo) * hi * 2, hh = static_cast<u128>(hi) * hi;
  const u128 mid = (ll >> 64) + static_cast<uint64_t>(lh);
  const uint64_t w[3] = {static_cast<uint64_t>(ll), static_cast<uint64_t>(mid),
                         static_cast<uint64_t>((mid >> 64) + (lh >> 64) + hh)};
  const uint64_t v[3] = {0, (k & 255u) << 56, k >> 8};
  for (int i = 2; i >= 0; --i)
    if (w[i] != v[i]) return w[i] < v[i];
  return true;
}

// RN(n / d) for 0 < n < d, by long division: the first 53 bits after the leading one, the round
// bit and the remainder (sticky); ties to even.
double ratio_rn(u128 n, u128 d) {
  u128 r = n;
  int pos = 0;  // bits generated: the next bit has the value 2^-(pos + 1)
  const auto next = [&] {
    ++pos;
    if (r >= d - r) { r -= d - r; return 1u; }
    r += r;
    return 0u;
  };
  while (next() == 0u) {}
  uint64_t m = 1;
  for (int i = 0; i < 52; ++i) m = 2 * m + next();
  const int last = pos;  // m 2^-last
  const unsigned round = next();
  if (round != 0u && (r != 0 || (m & 1u) != 0)) ++m;
  return std::ldexp(static_cast<double>(m), -last);
}

}  // namespace

static_assert(kToPackMaxModuli == c::kToPackNMax && kToPackMaxRowLength == c::kToPackKMax,
              "the reasons' limits are the certificate's (spec/params.py)");

bool to_pack_group_records_fit(const VecDesc& tv) {
  for (int x = 0; x < 3; ++x) {
    int64_t hi = 0;
    for (int32_t t = tv.first[2]; t < tv.first[2] + tv.count[2]; ++t) {
      const VecMode& md = tv.modes[static_cast<size_t>(t)];
      if (md.extent <= 1 || md.stride[x] == 0) continue;
      if (md.stride[x] < 0 || md.extent - 1 > (INT32_MAX - hi) / md.stride[x]) return false;  // no overflow
      hi += (md.extent - 1) * md.stride[x];
    }
  }
  return true;
}

bool to_pack_vectors(const Lowered& lw, const ExecPlan& e, const imd_tensor_t& C,
                     const imd_tensor_t& X, const PackLowered& pl, VecDesc* out) {
  const auto mode_of = [&](int32_t label, VecMode* vm) {
    int32_t p = 0;
    while (p < X.rank && X.label[p] != label) ++p;
    if (p == X.rank) return false;
    vm->extent = X.extent[p];
    const int32_t c_label = C.label[p];
    for (const LabelClass g : {LabelClass::I, LabelClass::J, LabelClass::L}) {
      int64_t radix = 1;
      for (const int32_t l : lw.order[static_cast<int>(g)]) {
        if (l == c_label) {
          const int64_t u[3][3] = {{radix * e.n_hat, radix, 0},
                                   {radix, 0, radix},
                                   {radix * e.m * e.n_hat, radix * e.m, radix * e.n}};
          const int row = g == LabelClass::I ? 0 : g == LabelClass::J ? 1 : 2;
          for (int t = 0; t < 3; ++t) vm->stride[t] = u[row][t];
          return true;
        }
        radix *= find_label(lw, l)->extent;
      }
    }
    return false;
  };
  const std::vector<int32_t>* cls[2][2] = {{&pl.order[kPackR], &pl.order[kPackL]},
                                           {&pl.order[kPackK], nullptr}};
  const int at[2] = {static_cast<int>(LabelClass::I), static_cast<int>(LabelClass::K)};
  for (int c = 0; c < 4; ++c) out->first[c] = out->count[c] = 0;
  out->modes.clear();
  for (int v = 0; v < 2; ++v) {
    out->first[at[v]] = static_cast<int32_t>(out->modes.size());
    for (const std::vector<int32_t>* list : cls[v]) {
      if (list == nullptr) continue;
      for (const int32_t label : *list) {
        VecMode vm;
        if (!mode_of(label, &vm)) return false;
        out->modes.push_back(vm);
      }
    }
    out->count[at[v]] = static_cast<int32_t>(out->modes.size()) - out->first[at[v]];
  }
  return true;
}

ToPackLoad to_pack_load(const VecDesc& tv) {
  ToPackLoad r;
  const int kc = static_cast<int>(LabelClass::K);
  if (tv.count[kc] <= 0) return r;
  const size_t f = static_cast<size_t>(tv.first[kc]);
  const VecMode& fm = tv.modes[f];
  if (fm.stride[0] != 1 || fm.stride[1] != 0 || fm.stride[2] != 1) return r;
  bool aligned = fm.extent % 4 == 0;
  for (size_t t = 0; t < tv.modes.size(); ++t)
    if (t != f && tv.modes[t].stride[0] % 4 != 0) aligned = false;
  r.load = aligned ? IMD_OUTPUT_PACK_LOAD_WORD : IMD_OUTPUT_PACK_LOAD_SHIFT;
  r.run = fm.extent;  // <= k <= 2^24
  return r;
}

bool to_pack_doubles(int N, int64_t k, double* rho, double* ahat) {
  if (N < c::kNMin || N > c::kToPackNMax || k < 1 || k > c::kToPackKMax) return false;
  const uint64_t P = uint64_t{c::kTables.P[N][0]} | (uint64_t{c::kTables.P[N][1]} << 32);
  const uint64_t T = c::kTables.T[N][0];  // T < 2^32 for N <= 8
  const uint64_t kappa = ceil_sqrt_u64(static_cast<uint64_t>(k));
  if (kappa >= T) return false;  // §3.2 RN acceptance refuses such a plan (kappa_at_least_T)
  const uint64_t a = 2 * T - kappa;
  *rho = ratio_rn(static_cast<u128>(a) * a, static_cast<u128>(P) * P) * 0.25;  // the ratio < 1; / 4 is exact
  u128 r = 0;  // isqrt(k 2^120) < 2^73
  for (int b = 72; b >= 0; --b)
    if (square_at_most_k120(r | (u128{1} << b), static_cast<uint64_t>(k))) r |= u128{1} << b;
  const u128 num = static_cast<u128>(c::kToPack.b_num[N]) * (r + 1);  // < 2^40 2^73
  const u128 q = num / c::kToPack.b_den[N];
  const bool rem = num % c::kToPack.b_den[N] != 0;
  int bl = 0;
  while (bl < 128 && (q >> bl) != 0) ++bl;
  const int sh = bl - 53;  // q >= 2^59: B >= 254/255 and r + 1 > 2^60
  uint64_t m = static_cast<uint64_t>(q >> sh);
  if (rem || (q & ((u128{1} << sh) - 1)) != 0) ++m;  // round up: the smallest double >= the bound
  *ahat = std::ldexp(static_cast<double>(m), sh - 124);
  return true;
}

double to_pack_rho4(int N, int64_t k) {
  const uint64_t a = 2 * uint64_t{c::kTables.T[N][0]} - ceil_sqrt_u64(static_cast<uint64_t>(k));
  return static_cast<double>(static_cast<u128>(a) * a) * 0.25;  // the conversion rounds to nearest; / 4 is exact
}

}  // namespace imd::detail
