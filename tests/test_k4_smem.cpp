// DESIGN §6h.7: the K4 tile against the device's shared memory per block (src/host/k4_config.hpp k4_fits, k4_select). A supported card's
// choice does not depend on the limit; a device where the rule's tile does not fit runs the first configuration that does. Also which cards
// may run native FP64 (src/host/hw_rules.hpp). CPU only.
#include <cstdint>
#include <cstdio>

#include "analysis.hpp"
#include "hw_rules.hpp"
#include "k4_config.hpp"

namespace {
int failures = 0;
#define CHECK(x)                                                         \
  do {                                                                   \
    if (!(x)) {                                                          \
      std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x);         \
      ++failures;                                                        \
    }                                                                    \
  } while (0)
constexpr int32_t KiB = 1024;
}  // namespace

int main() {
  using namespace imd::detail;
  // the shared memory of each configuration (DESIGN §4 "K4 configurations")
  CHECK(k4_smem_bytes(kK4Configs[IMD_K4_128x256]) == 72 * KiB && k4_smem_bytes(kK4Configs[IMD_K4_128x128]) == 48 * KiB);
  CHECK(k4_smem_bytes(kK4Configs[IMD_K4_64x128]) == 48 * KiB && k4_smem_bytes(kK4Configs[IMD_K4_64x64]) == 32 * KiB);
  CHECK(k4_fits(IMD_K4_128x256, 72 * KiB) && !k4_fits(IMD_K4_128x256, 72 * KiB - 1));

  int seen[kK4ConfigCount] = {};
  for (const int64_t m : {1, 64, 128, 300, 1024, 8192})
    for (const int64_t n_hat : {16, 64, 128, 512, 8192})
      for (const int64_t k_hat : {16, 1024, 65536})
        for (const int64_t b : {1, 7, 200})
          for (const int32_t table : {IMD_TABLE_SM89, IMD_TABLE_SM90}) {
            ExecPlan e;
            e.path = Path::kGemm;
            e.m = m, e.n = e.n_hat = n_hat, e.k = e.k_hat = k_hat, e.b = b;
            e.N = 14, e.g = 7;
            const int32_t rule = k4_select(e, 128, table);  // the limit not known: the rule alone
            ++seen[rule];
            for (const int32_t smem : {kK4SmemSupported, 227 * KiB}) {
              e.smem_max = smem;
              CHECK(k4_select(e, 128, table) == rule);
            }
            e.smem_max = 64 * KiB;
            CHECK(k4_select(e, 128, table) == (rule == IMD_K4_128x256 ? IMD_K4_128x128 : rule));
            e.smem_max = 40 * KiB;
            CHECK(k4_select(e, 128, table) == IMD_K4_64x64);
            e.smem_max = 16 * KiB;  // nothing fits: the rule's choice, which k4_prepare refuses
            CHECK(k4_select(e, 128, table) == rule && !k4_fits(rule, e.smem_max));
          }
  CHECK(seen[IMD_K4_128x256] > 0 && seen[IMD_K4_128x256] < 540);  // both sides of the 64 KiB case ran

  CHECK(!hw_fp64_class(7) && hw_fp64_class(8) && hw_fp64_class(9) && hw_fp64_class(10) && hw_fp64_class(12));
  if (failures) return 1;
  std::printf("PASS  K4 tile against the shared memory per block; native FP64 from compute capability 8.0 on\n");
  return 0;
}
