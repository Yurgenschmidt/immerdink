// DESIGN v1.26 §6j inside libimmerdink_host (CPU only): K6's index layout rule,
// to_pack_group_records_fit (spec/to_pack.py k6_group_records). The group records tg hold every
// k-bar's W offset, sigma index and tau index in int32; the rule must say no exactly when an entry
// would not fit, which on a GPU needs a W plane over 2 GB, so the boundary is checked here:
// brute-force maxima of the entries for small descriptions, and the int32 limit itself.
#include <climits>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "pack.hpp"
#include "plan_data.hpp"

namespace {

using namespace imd::detail;

int failures = 0, checks = 0;

void check(bool ok, const char* what) {
  ++checks;
  if (!ok) {
    ++failures;
    std::fprintf(stderr, "FAIL %s\n", what);
  }
}

// A description with one row mode (class 0) and the given K modes (class 2), first fastest.
VecDesc desc(const std::vector<VecMode>& k_modes, VecMode row = {7, {int64_t{1} << 40, 3, 5}}) {
  VecDesc d;
  d.modes.push_back(row);
  d.first[0] = 0, d.count[0] = 1;
  d.first[2] = 1, d.count[2] = static_cast<int32_t>(k_modes.size());
  for (const VecMode& m : k_modes) d.modes.push_back(m);
  return d;
}

// The largest entry of each of the three, over every k-bar (small descriptions only).
bool brute_fits(const VecDesc& d) {
  int64_t total = 1;
  for (int32_t t = d.first[2]; t < d.first[2] + d.count[2]; ++t) total *= d.modes[static_cast<size_t>(t)].extent;
  for (int64_t h = 0; h < total; ++h) {
    int64_t q = h, e[3] = {0, 0, 0};
    for (int32_t t = d.first[2]; t < d.first[2] + d.count[2]; ++t) {
      const VecMode& m = d.modes[static_cast<size_t>(t)];
      const int64_t digit = q % m.extent;
      q /= m.extent;
      for (int x = 0; x < 3; ++x) e[x] += digit * m.stride[x];
    }
    for (int x = 0; x < 3; ++x)
      if (e[x] < 0 || e[x] > INT32_MAX) return false;
  }
  return true;
}

}  // namespace

int main() {
  // The ladder tile's K = (c, d): d the writer's j-bar (W unit 1, tau unit 1), c its i-bar.
  check(to_pack_group_records_fit(desc({{1470, {1, 0, 1}}, {64, {1472, 1, 0}}})), "ladder tile fits");
  // A row mode's units never matter (the row's offsets stay int64 in tv).
  check(to_pack_group_records_fit(desc({{8, {1, 0, 1}}}, {3, {int64_t{1} << 50, int64_t{1} << 40, 0}})),
        "row modes ignored");
  // The int32 limit: (extent - 1) unit = INT32_MAX fits, one more does not, for each of the three.
  for (int x = 0; x < 3; ++x) {
    VecMode at{2, {0, 0, 0}}, past{2, {0, 0, 0}}, over{2, {0, 0, 0}};
    at.stride[x] = INT32_MAX - (x == 1 ? 0 : 3);  // the fast mode adds 3 to the W offset and the tau index
    past.stride[x] = at.stride[x] + 1;
    over.stride[x] = int64_t{INT32_MAX} + 1;
    check(to_pack_group_records_fit(desc({{4, {1, 0, 1}}, at})), "exactly INT32_MAX");
    check(!to_pack_group_records_fit(desc({{4, {1, 0, 1}}, past})), "INT32_MAX + 1 with the fast mode");
    check(!to_pack_group_records_fit(desc({over})), "INT32_MAX + 1");
    VecMode sum1{3, {0, 0, 0}}, sum2{5, {0, 0, 0}};  // 2 u1 + 4 u2 = 2^31: the sum, not one mode, overflows
    sum1.stride[x] = int64_t{1} << 28, sum2.stride[x] = (int64_t{1} << 29) - (int64_t{1} << 27);
    check(!to_pack_group_records_fit(desc({sum1, sum2})), "a sum past INT32_MAX");
  }
  // Extent-1 modes contribute nothing, whatever their unit; a negative unit keeps the vectors.
  check(to_pack_group_records_fit(desc({{6, {1, 0, 1}}, {1, {int64_t{1} << 40, -5, 0}}})), "extent 1 ignored");
  check(!to_pack_group_records_fit(desc({{6, {1, 0, 1}}, {2, {-16, 0, 0}}})), "negative unit");
  // No overflow in the test itself: a huge extent with a huge unit is refused, not wrapped.
  check(!to_pack_group_records_fit(desc({{int64_t{1} << 40, {int64_t{1} << 30, 0, 0}}})), "huge extent");
  // Small descriptions against the brute-force maxima.
  uint32_t s = 12345;
  auto rnd = [&s](int64_t n) { s = s * 1664525u + 1013904223u; return static_cast<int64_t>(s >> 8) % n; };
  int small = 0;
  for (int t = 0; t < 400; ++t) {
    std::vector<VecMode> ms;
    for (int j = 0, nm = 1 + static_cast<int>(rnd(3)); j < nm; ++j) {
      VecMode m{1 + rnd(5), {0, 0, 0}};
      for (int x = 0; x < 3; ++x) m.stride[x] = rnd(4) == 0 ? 0 : (int64_t{1} << rnd(31)) + rnd(1 << 20);
      ms.push_back(m);
    }
    const VecDesc d = desc(ms);
    check(to_pack_group_records_fit(d) == brute_fits(d), "random against brute force");
    small += brute_fits(d) ? 0 : 1;
  }
  check(small > 20, "the random cases include descriptions that do not fit");
  std::printf("%s  %d checks (%d random descriptions past int32), %d failures\n", failures ? "FAIL" : "PASS",
              checks, small, failures);
  return failures ? 1 : 0;
}
