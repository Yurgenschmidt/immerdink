// K4 (DESIGN §3.5, §4): per residue group and K-chunk, a batched int8 TN GEMM with the
// mod-p -> u8 epilogue (store-mod for chunk 0, add-mod after), batch z = s*b + lambda,
// modulus l = g0 + z / b from __constant__.
//
// A2: the kernel is imd::kernels::K4Gemm (kernels/k4_gemm.cuh): CUTLASS 2.x's multistage
// int8 main loop in a persistent kernel whose epilogue works in registers (no shared memory,
// no barriers) and overlaps the next tile's cp.async prologue. It replaced CUTLASS's
// GemmUniversal + Sm80 EVT epilogue (kernels/mod_epilogue.cuh, still tested by
// tests/test_cutlass_mod_epilogue.cu), which left K4 at 60-66 % of its bound at k = 1024
// (docs/NOTES-A2.md). Same arithmetic, bit-identical results.
//
// A3 (DESIGN v1.5 §4 "K4 configurations"): K4Gemm is instantiated for every entry of
// host/k4_config.hpp kK4Configs (src/k4/k4_cfg<i>.cu, run-time table k4/k4_ops.hpp). A plan
// runs one of them: libimmerdink_host's k4_select for the device's SM count, or, with the
// plan option k4_tune, the fastest one timed at plan creation (k4_tune below). All give the
// same W planes bit for bit; the launch structure (host/k4_launches.hpp) is the same for
// every configuration.
//
// DESIGN v1.2 §6: imd_plan_create builds the kernel parameters of every launch shape
// (k4_prepare: SM count, occupancy, smem attribute, Params); imd_contract copies them, sets
// its pointers and launches. No CUTLASS device-level host state is used.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>

#include <cuda_runtime.h>

#include "host/analysis.hpp"  // kK4*Bytes, k4_tune_bytes: libimmerdink_host's sizing
#include "host/k4_wgmma.hpp"  // issue 22: the Hopper backend's legality, choice and device-class table (CUDA-free)
#include "k4/hopper/k4_wgmma_ops.hpp"
#include "host/k4_tc05.hpp"  // issue 109: the B200 tcgen05 backend's device gate, legality and forced-only pick (CUDA-free)
#include "k4/sm100/k4_tc05_ops.hpp"
#include "k4/k4_ops.hpp"
#include "plan.hpp"
#include "profile.hpp"

namespace imd::detail {

const K4Ops& k4_ops_cfg0();
const K4Ops& k4_ops_cfg1();
const K4Ops& k4_ops_cfg2();
const K4Ops& k4_ops_cfg3();
static_assert(kK4ConfigCount == 4, "one k4_ops_cfg<i> per host/k4_config.hpp entry");

const K4Ops& k4_ops(int cfg) {
  switch (cfg) {
    case 1: return k4_ops_cfg1();
    case 2: return k4_ops_cfg2();
    case 3: return k4_ops_cfg3();
    default: return k4_ops_cfg0();
  }
}

// Issue 22: the Hopper K4 backend (src/k4/hopper/, sm_90a). Built only with IMMERDINK_K4_WGMMA (IMD_K4_WGMMA); without it every
// function below reports "not available" and nothing of it is reached.
#ifdef IMD_K4_WGMMA
const K4WgmmaOps& k4_wgmma_ops_v0();
#endif
const K4WgmmaOps* k4_wgmma_ops(int variant) {
#ifdef IMD_K4_WGMMA
  if (variant == 0) return &k4_wgmma_ops_v0();
#else
  (void)variant;
#endif
  return nullptr;
}

// Issue 109: the B200 tcgen05 K4 backend (src/k4/sm100/, sm_100a). Built only with IMMERDINK_K4_TCGEN05 (IMD_K4_TCGEN05).
#ifdef IMD_K4_TCGEN05
const K4Tc05Ops& k4_tc05_ops_v0();
#endif
const K4Tc05Ops* k4_tc05_ops(int variant) {
#ifdef IMD_K4_TCGEN05
  if (variant == 0) return &k4_tc05_ops_v0();
#else
  (void)variant;
#endif
  return nullptr;
}

namespace {

LaunchLimits g_limits = production_launch_limits();

// Issue 22: the process-wide backend override (hooks only), and counters of the launches the Hopper backend served / declined
// (tests and benchmark records: a forced-wgmma run that served nothing is not a wgmma run). Issue 109: the tcgen05 backend counts
// in the same two counters (a plan has one backend, so the counts are its backend's).
std::atomic<int> g_backend_override{kK4BackendAuto};
std::atomic<int64_t> g_wgmma_launched{0}, g_wgmma_declined{0};

// What the current device offers the Hopper backend, probed once per device (plan creation is the only caller).
struct WgmmaDevice {
  bool probed = false, ok = false;
  int clusters = 0;
};
constexpr int kMaxWgmmaDevices = 64;
std::mutex g_wgmma_mutex;
WgmmaDevice g_wgmma_dev[kMaxWgmmaDevices];

// A failed probe is "not available", not an error of the caller: clear the (non-sticky) error state only if nothing was pending before the
// probe started (`had_pending`), so a pending error of the caller's own is not swallowed.
void clear_own_error(bool had_pending) {
  if (!had_pending) cudaGetLastError();
}

WgmmaDevice wgmma_probe(int device) {
  if (device < 0 || device >= kMaxWgmmaDevices) return {true, false, 0};
  std::lock_guard<std::mutex> lock(g_wgmma_mutex);
  WgmmaDevice& d = g_wgmma_dev[device];
  if (!d.probed) {
    d.probed = true;
    const K4WgmmaOps* ops = k4_wgmma_ops(0);
    const bool had_pending = cudaPeekAtLastError() != cudaSuccess;
    int clusters = 0, binary = 0;
    // the sm_90a image must be the one the device runs (binaryVersion kK4WgmmaBinary) and the persistent grid needs a cluster count
    if (ops != nullptr && ops->setup(&clusters, &binary) == cudaSuccess && binary == kK4WgmmaBinary && clusters >= 1 && clusters <= 255)
      d.ok = true, d.clusters = clusters;
    if (!d.ok) clear_own_error(had_pending);
  }
  return d;
}

// Issue 109: what the current device offers the tcgen05 backend, probed once per device (plan creation is the only caller): its
// sm_100a image must be the one the device loads (binaryVersion kK4Tc05Binary) and the shared-memory attribute must take.
struct Tc05Device {
  bool probed = false, ok = false;
};
std::mutex g_tc05_mutex;
Tc05Device g_tc05_dev[kMaxWgmmaDevices];

Tc05Device tc05_probe(int device) {
  if (device < 0 || device >= kMaxWgmmaDevices) return {true, false};
  std::lock_guard<std::mutex> lock(g_tc05_mutex);
  Tc05Device& d = g_tc05_dev[device];
  if (!d.probed) {
    d.probed = true;
    const K4Tc05Ops* ops = k4_tc05_ops(0);
    const bool had_pending = cudaPeekAtLastError() != cudaSuccess;
    int binary = 0;
    if (ops != nullptr && ops->setup(&binary) == cudaSuccess && binary == kK4Tc05Binary) d.ok = true;
    if (!d.ok) clear_own_error(had_pending);
  }
  return d;
}

// v1.13 §4b.5: the check that every operand pointer call_of forms is = 0 mod the plan's A (a
// check against index-arithmetic drift that TLA+ cannot see), as a host pre-pass over the
// whole call before anything is queued (k4_check_call). On by default in debug builds (a
// violation fails the call, nothing launched), switched by the test hook
// imd_test_k4_align_check in any build (a violation is counted). Only plans whose K-chunk is a multiple of A make the claim
// (the production K_c' = 131008; imd_test_set_limits may choose another chunk).
#ifdef NDEBUG
constexpr bool kAlignCheckDefault = false;
#else
constexpr bool kAlignCheckDefault = true;
#endif
std::atomic<bool> g_align_check{kAlignCheckDefault};
std::atomic<int64_t> g_align_violations{0};
std::atomic<int64_t> g_align_checked{0};  // launches checked: proves the check ran (tests)
// Test-only mutation (imd_test_k4_align_check mode 3): this many bytes are added to the A
// operand pointer the check sees (never to the pointer launched), so the suites can show the
// check fires. 0 outside that mode.
std::atomic<int64_t> g_align_mutation{0};

// One K4 launch of a call (host/k4_launches.hpp K4Launch). Its kernel parameters depend
// only on the shape key (kc, zc, nc; store-mod for chunk 0, add-mod after); the pointers and
// the epilogue's modulus offsets are set per call.
using Launch = K4Launch;
struct ShapeKey {
  int64_t kc, zc, nc;
  bool operator<(const ShapeKey& o) const {
    return kc != o.kc ? kc < o.kc : zc != o.zc ? zc < o.zc : nc < o.nc;
  }
};

}  // namespace

// Everything imd_contract needs to launch K4, fixed at plan creation (DESIGN v1.2 §6).
struct K4Plan {
  int64_t m = 0, n_hat = 0, k_hat = 0, b = 0;
  K4Grid grid;     // n_hat, k_hat, b and the launch limits at creation
  int32_t config = 0;  // IMD_K4_*: the K4Gemm instantiation the parameters belong to
  // Issue 22 (in the padding after `config`: sizeof(K4Plan) and so the plan host bytes do not change): the backend that is tried first
  // for each launch (K4Backend; the mma.sync blobs below are the fallback of every launch the wgmma backend does not serve), and
  // the persistent-grid cluster count of the wgmma kernel on this plan's device.
  uint8_t backend = kK4BackendMma;
  uint8_t wgmma_clusters = 0;
  uint16_t sms = 0;  // the device's SM count (the wgmma backend's persistent grid)
  std::map<ShapeKey, K4Blob> store;  // chunk 0
  std::map<ShapeKey, K4Blob> add;    // chunks > 0

  // The launches of one group of gsize moduli, in order: K-chunk, batch part, n-hat part.
  template <class F>
  void for_each_launch(int gsize, F&& f) const {
    k4_for_each_launch(grid, gsize, f);
  }
};

// libimmerdink_host's plan_host_bytes counts the K4Plan and its map entries with these
// sizes (host/analysis.hpp); a kernel-parameter or K4Plan change must update them there.
// The entry size does not depend on the configuration (K4Blob).
static_assert(sizeof(K4Plan) == kK4PlanBytes, "update kK4PlanBytes in src/host/analysis.hpp");
static_assert(sizeof(decltype(K4Plan::store)::value_type) == kK4StoreEntryBytes,
              "update kK4StoreEntryBytes in src/host/analysis.hpp");
static_assert(sizeof(decltype(K4Plan::add)::value_type) == kK4AddEntryBytes,
              "update kK4AddEntryBytes in src/host/analysis.hpp");

namespace {

// This call's parameters for launch L of group g0: operand, plane and modulus offsets. The
// operands' batch strides are RA's m k_hat and RB's n_hat k_hat, or (v1.7, a packed operand,
// DESIGN §6b.4) those passed in: r k_hat. The B role of a pack reads n_hat rows of each block
// from its start, the rows past n being the next block's or the tail; the wgmma kernel, where one launch
// takes all columns, reads the n rows alone and zeros past them (k4_wgmma_rows_b).
K4Call call_of(const K4Plan& k, const Launch& L, const int8_t* RA, const int8_t* RB, uint8_t* W,
               int g0, int64_t batch_a, int64_t batch_b) {
  const int64_t plane_a = batch_a > 0 ? batch_a : k.m * k.k_hat;
  const int64_t plane_b = batch_b > 0 ? batch_b : k.n_hat * k.k_hat;
  const int64_t plane_w = k.m * k.n_hat;
  return K4Call{RA + L.z0 * plane_a + L.k0,
                RB + L.z0 * plane_b + L.j0 * k.k_hat + L.k0,
                W + (int64_t{g0} * k.b + L.z0) * plane_w + L.j0,
                plane_a,
                plane_b,
                plane_w,
                g0,
                k.b,
                L.z0};
}

// The launches of one group (prof: the bench's phase marks).
bool run_group(const K4Plan& k, const int8_t* RA, const int8_t* RB, uint8_t* W, int g0,
               int gsize, cudaStream_t stream, bool prof, int64_t batch_a = 0,
               int64_t batch_b = 0) {
  const K4Ops& ops = k4_ops(k.config);
  // explicit values: a backend byte the code does not know runs mma.sync
  const bool try_wgmma = k.backend == kK4BackendWgmma || k.backend == kK4BackendWgmmaForced;
  const bool force = k.backend == kK4BackendWgmmaForced;  // a property of the plan (fixed at creation), not of the process-wide override
  const bool try_tc05 = k.backend == kK4BackendTc05Forced;  // issue 109: forced-only
  bool ok = true;
  k.for_each_launch(gsize, [&](const Launch& L) {
    if (!ok) return;
    const ShapeKey key{L.kc, L.zc, L.nc};
    const auto& map = L.k0 == 0 ? k.store : k.add;
    const auto it = map.find(key);
    const K4Call call = call_of(k, L, RA, RB, W, g0, batch_a, batch_b);
    if (try_wgmma) {  // issue 22: decided here, on the host, per launch; anything not served falls through to mma.sync
      const K4WgmmaLaunch wl{k.m, L.nc, L.kc, L.zc, k.k_hat, k.n_hat, call.batch_a, call.batch_b, call.plane_w,
                             reinterpret_cast<uintptr_t>(call.A), reinterpret_cast<uintptr_t>(call.B),
                             reinterpret_cast<uintptr_t>(call.W), k.sms};
      const K4WgmmaPick pick = k4_wgmma_pick(wl, force, k4_wgmma_table());
      const K4WgmmaOps* wops = pick.variant >= 0 ? k4_wgmma_ops(pick.variant) : nullptr;
      if (wops != nullptr) {
        const K4WgmmaArgs wa{static_cast<int>(k.m), static_cast<int>(L.nc), static_cast<int>(L.kc), static_cast<int>(L.zc),
                             static_cast<int>(k4_wgmma_rows_b(wl)), k.k_hat, k.n_hat, call.plane_w, k.sms, k.wgmma_clusters, pick.swizzle, pick.raster};
        const int r = wops->launch(wa, call, L.k0 != 0, stream);  // can_implement is its first step: a refusal queued nothing
        if (r == K4WgmmaOps::kLaunched) {
          g_wgmma_launched.fetch_add(1, std::memory_order_relaxed);
          if (prof) IMD_PROF(stream, L.k0 == 0 ? "K4 gemm store" : "K4 gemm add");
          return;
        }
        if (r == K4WgmmaOps::kLaunchError) {
          ok = false;
          return;
        }
      }
      g_wgmma_declined.fetch_add(1, std::memory_order_relaxed);  // not served (illegal, unprofitable by the class rule, or refused): mma.sync runs it
    }
    if (try_tc05) {  // issue 109: the same, for the tcgen05 backend (forced plans only; add-mod launches are declined in v0)
      const K4WgmmaLaunch tl{k.m, L.nc, L.kc, L.zc, k.k_hat, k.n_hat, call.batch_a, call.batch_b, call.plane_w,
                             reinterpret_cast<uintptr_t>(call.A), reinterpret_cast<uintptr_t>(call.B),
                             reinterpret_cast<uintptr_t>(call.W), k.sms};
      const K4Tc05Pick pick = k4_tc05_pick(tl, L.k0 != 0, true);
      const K4Tc05Ops* tops = pick.variant >= 0 ? k4_tc05_ops(pick.variant) : nullptr;
      if (tops != nullptr) {
        const K4Tc05Args ta{static_cast<int>(k.m), static_cast<int>(L.nc), static_cast<int>(L.kc), static_cast<int>(L.zc),
                            k.k_hat, k.n_hat, call.plane_w, k.sms};
        const int r = tops->launch(ta, call, stream);  // can_implement is its first step: a refusal queued nothing
        if (r == K4Tc05Ops::kLaunched) {
          g_wgmma_launched.fetch_add(1, std::memory_order_relaxed);
          if (prof) IMD_PROF(stream, "K4 gemm store");
          return;
        }
        if (r == K4Tc05Ops::kLaunchError) {
          ok = false;
          return;
        }
      }
      g_wgmma_declined.fetch_add(1, std::memory_order_relaxed);
    }
    ok = it != map.end() && ops.launch(it->second, L.k0 != 0, call, stream);
    if (prof) IMD_PROF(stream, L.k0 == 0 ? "K4 gemm store" : "K4 gemm add");
  });
  return ok;
}

}  // namespace

LaunchLimits& launch_limits() { return g_limits; }
LaunchLimits default_launch_limits() { return production_launch_limits(); }

int64_t k4_align_check(int mode) {
  if (mode == 2) return g_align_checked.load(std::memory_order_relaxed);
  if (mode == 1 || mode == 3) {
    g_align_violations.store(0, std::memory_order_relaxed);
    g_align_checked.store(0, std::memory_order_relaxed);
  }
  if (mode == 0 || mode == 1 || mode == 3) {
    g_align_mutation.store(mode == 3 ? 8 : 0, std::memory_order_relaxed);
    g_align_check.store(mode != 0, std::memory_order_relaxed);
  }
  return g_align_violations.load(std::memory_order_relaxed);
}

int& k4_config_override() {
  static int v = -1;  // only the test / benchmark hooks change it
  return v;
}

std::atomic<int>& k4_backend_override() { return g_backend_override; }

bool k4_wgmma_available(int32_t table_id, int32_t cc_major, int32_t cc_minor) {
  // The device class first: no CUDA call at all on a device without the backend (RTX 4090, sm_120, anything but sm_90)
  if (!k4_wgmma_device_ok(table_id, cc_major, cc_minor) || k4_wgmma_ops(0) == nullptr) return false;
  const bool had_pending = cudaPeekAtLastError() != cudaSuccess;
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    clear_own_error(had_pending);
    return false;
  }
  return wgmma_probe(device).ok;
}

bool k4_tc05_available(int32_t cc_major, int32_t cc_minor) {
  // The device first: no CUDA call at all on any device but compute capability 10.0
  if (!k4_tc05_device_ok(cc_major, cc_minor) || k4_tc05_ops(0) == nullptr) return false;
  const bool had_pending = cudaPeekAtLastError() != cudaSuccess;
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    clear_own_error(had_pending);
    return false;
  }
  return tc05_probe(device).ok;
}

bool k4_tc05_dry_run(int64_t m, int64_t nc, int64_t kc, int64_t zc, int64_t k_hat, int64_t n_hat, int64_t batch_a, int64_t batch_b,
                     int sms, bool add, int32_t* out) {
  const K4Tc05Ops* ops = k4_tc05_ops(0);
  if (ops == nullptr) return false;
  void* buf = nullptr;  // never read or written: the TMA encoder wants 16-byte aligned, plausible addresses
  if (cudaMalloc(&buf, 4096) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  const auto base = reinterpret_cast<uintptr_t>(buf);
  const K4WgmmaLaunch L{m, nc, kc, zc, k_hat, n_hat, batch_a, batch_b, m * n_hat, base, base, base, sms};
  const K4Tc05Pick pick = k4_tc05_pick(L, add, true);
  out[0] = pick.variant, out[1] = out[2] = out[3] = out[4] = 0;
  bool ok = true;
  if (pick.variant >= 0) {
    const K4Call call{static_cast<const int8_t*>(buf), static_cast<const int8_t*>(buf), static_cast<uint8_t*>(buf), batch_a, batch_b, m * n_hat, 0, 1, 0};
    const K4Tc05Args a{static_cast<int>(m), static_cast<int>(nc), static_cast<int>(kc), static_cast<int>(zc), k_hat, n_hat, m * n_hat, sms};
    int gx = 0, gy = 0, gz = 0;
    int device = 0, major = 0;  // the driver refuses to encode a tensor map below sm_90 (CUDA_ERROR_NOT_SUPPORTED, and CUTLASS only prints)
    if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
      cudaGetLastError();
      major = 0;
    }
    ok = ops->dry_run(a, call, major >= 9, &gx, &gy, &gz);
    out[1] = ok ? 1 : 0, out[2] = gx, out[3] = gy, out[4] = gz;
  }
  cudaFree(buf);
  return ok;
}

int32_t k4_backend_of(const K4Plan& k) { return k.backend; }

void k4_wgmma_counts(bool reset, int64_t* out) {
  out[0] = reset ? g_wgmma_launched.exchange(0) : g_wgmma_launched.load();
  out[1] = reset ? g_wgmma_declined.exchange(0) : g_wgmma_declined.load();
}

bool k4_wgmma_dry_run(int64_t m, int64_t nc, int64_t kc, int64_t zc, int64_t k_hat, int64_t n_hat, int64_t batch_a,
                      int64_t batch_b, int sms, int clusters, bool add, bool force, int32_t* out) {
  const K4WgmmaOps* ops = k4_wgmma_ops(0);
  if (ops == nullptr) return false;
  void* buf = nullptr;  // never read or written: the TMA encoder wants 16-byte aligned, plausible addresses
  if (cudaMalloc(&buf, 4096) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  const auto base = reinterpret_cast<uintptr_t>(buf);
  const K4WgmmaLaunch L{m, nc, kc, zc, k_hat, n_hat, batch_a, batch_b, m * n_hat, base, base, base, sms};
  const K4WgmmaPick pick = k4_wgmma_pick(L, force, k4_wgmma_table());
  out[0] = pick.variant, out[1] = pick.swizzle, out[2] = pick.raster, out[3] = out[4] = out[5] = out[6] = 0;
  bool ok = true;
  if (pick.variant >= 0) {
    const K4Call call{static_cast<const int8_t*>(buf), static_cast<const int8_t*>(buf), static_cast<uint8_t*>(buf), batch_a, batch_b, m * n_hat, 0, 1, 0};
    const K4WgmmaArgs a{static_cast<int>(m), static_cast<int>(nc), static_cast<int>(kc), static_cast<int>(zc), static_cast<int>(k4_wgmma_rows_b(L)),
                        k_hat, n_hat, m * n_hat, sms, clusters, pick.swizzle, pick.raster};
    int gx = 0, gy = 0, gz = 0;
    int device = 0, major = 0;  // the driver refuses to encode a tensor map below sm_90 (CUDA_ERROR_NOT_SUPPORTED, and CUTLASS only prints)
    if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
      cudaGetLastError();
      major = 0;
    }
    ok = ops->dry_run(a, call, add, major >= 9, &gx, &gy, &gz);
    out[3] = ok ? 1 : 0, out[4] = gx, out[5] = gy, out[6] = gz;
  }
  cudaFree(buf);
  return ok;
}

imd_status_t k4_prepare(const ExecPlan& p, int cfg, std::shared_ptr<const K4Plan>* out, int32_t backend) {
  if (cfg < 0 || cfg >= kK4ConfigCount) return IMD_STATUS_INVALID_VALUE;
  if (!k4_fits(cfg, p.smem_max)) return IMD_STATUS_NOT_SUPPORTED;  // DESIGN §6h.7: the rule's, a forced and a tuned choice pass here
  auto k = std::make_shared<K4Plan>();
  k->m = p.m, k->n_hat = p.n_hat, k->k_hat = p.k_hat, k->b = p.b;
  k->sms = static_cast<uint16_t>(p.sms > 0 && p.sms < 65536 ? p.sms : 0);
  if (backend == kK4BackendTc05Forced && k->sms > 0) {  // issue 109: the caller decided (k4_tc05_available); the probe is cached
    const bool had_pending = cudaPeekAtLastError() != cudaSuccess;
    int device = 0;
    if (cudaGetDevice(&device) == cudaSuccess) {
      int binary = 0;  // like the mma.sync setup below, the shared-memory attribute is set on every plan creation
      const bool again = tc05_probe(device).ok && k4_tc05_ops(0)->setup(&binary) == cudaSuccess && binary == kK4Tc05Binary;
      if (again)
        k->backend = static_cast<uint8_t>(backend);
      else
        clear_own_error(had_pending);
    }
  } else if ((backend == kK4BackendWgmma || backend == kK4BackendWgmmaForced) && k->sms > 0) {  // issue 22: the caller decided (k4_wgmma_available); the probe is cached
    const bool had_pending = cudaPeekAtLastError() != cudaSuccess;
    int device = 0;
    if (cudaGetDevice(&device) == cudaSuccess) {
      const WgmmaDevice d = wgmma_probe(device);
      // Like the mma.sync setup below, the per-device function attributes (dynamic shared memory) are set on every plan creation
      int clusters = 0, binary = 0;
      const bool again = d.ok && k4_wgmma_ops(0)->setup(&clusters, &binary) == cudaSuccess && binary == kK4WgmmaBinary && clusters == d.clusters;
      if (d.ok && !again) clear_own_error(had_pending);
      if (again) k->backend = static_cast<uint8_t>(backend), k->wgmma_clusters = static_cast<uint8_t>(d.clusters);
    }
  }
  // The launch structure is the configuration's-independent host one (n-hat split in
  // units of kK4TileN = 256 columns, a multiple of every tile width).
  k->grid = k4_grid(p.n_hat, p.k_hat, p.b, g_limits);
  k->config = cfg;
  const K4Ops& ops = k4_ops(cfg);
  int occ_store = 0, occ_add = 0;
  if (ops.setup(&occ_store, &occ_add) != cudaSuccess) {
    cudaGetLastError();  // clear the (non-sticky) error state
    return IMD_STATUS_CUDA_ERROR;
  }
  if (occ_store < 1 || occ_add < 1) return IMD_STATUS_NOT_SUPPORTED;
  // GEMM sizes are ints (DESIGN §4 launch limits: m <= kK4MaxM, nc of a launch, kc <= K_c'); k_hat
  // and n_hat are multiples of 16, so every 128-bit access is aligned (correctness), and
  // (v1.13 §4b) k_hat is a multiple of the plan's A (the plan contract: 64-aligned loads).
  bool ok = k->m >= 1 && k->m <= kK4MaxM && k->n_hat % 16 == 0 && k->k_hat % 16 == 0 &&
            (p.k_align == 16 || p.k_align == 64) && k->k_hat % p.k_align == 0;
  for (int g0 = 0; ok && g0 < p.N; g0 += p.g) {
    k->for_each_launch(std::min(p.g, p.N - g0), [&](const Launch& L) {
      const ShapeKey key{L.kc, L.zc, L.nc};
      auto& map = L.k0 == 0 ? k->store : k->add;
      if (map.count(key)) return;
      ok = ok && L.nc <= INT32_MAX && L.kc <= INT32_MAX && L.nc % 16 == 0;
      const int64_t resident = int64_t{p.sms} * (L.k0 == 0 ? occ_store : occ_add);
      ops.make(&map[key], static_cast<int>(k->m), static_cast<int>(L.nc), static_cast<int>(L.kc),
               k->k_hat, k->k_hat, k->n_hat, L.zc, resident);
    });
  }
  if (!ok) return IMD_STATUS_NOT_SUPPORTED;
  *out = std::move(k);
  return IMD_STATUS_SUCCESS;
}

imd_status_t k4_tune(const ExecPlan& p, int32_t* cfg, K4TuneReport* report) {
  const uint64_t bytes = k4_tune_bytes(p);  // libimmerdink_host: what imd_lowering reports
  if (report != nullptr) *report = K4TuneReport{};
  if (bytes == 0) return IMD_STATUS_SUCCESS;  // no tuning for this plan: keep the rule's
  void* buf = nullptr;
  if (cudaMalloc(&buf, static_cast<size_t>(bytes)) != cudaSuccess) {
    cudaGetLastError();
    return IMD_STATUS_ALLOC_FAILED;
  }
  const int gsize = std::min(p.g, p.N);
  const auto align = [](uint64_t x) { return (x + 255) / 256 * 256; };
  const uint64_t gb = static_cast<uint64_t>(gsize) * static_cast<uint64_t>(p.b);
  const uint64_t ra = align(gb * p.m * p.k_hat), rb = align(gb * p.n_hat * p.k_hat);
  auto* RA = static_cast<int8_t*>(buf);
  auto* RB = RA + ra;
  auto* W = reinterpret_cast<uint8_t*>(RB + rb);
  cudaStream_t s = cudaStreamPerThread;
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  imd_status_t st = IMD_STATUS_SUCCESS;
  if (cudaMemsetAsync(buf, 0, static_cast<size_t>(bytes), s) != cudaSuccess ||
      cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess)
    st = IMD_STATUS_CUDA_ERROR;
  // Candidates, the rule's choice first (another one replaces it only if strictly faster).
  struct Cand {
    int cfg;
    std::shared_ptr<const K4Plan> plan;
    int reps;
    float best_ms;
  };
  Cand cands[kK4ConfigCount];
  int nc = 0;
  for (int i = 0; i < kK4ConfigCount && st == IMD_STATUS_SUCCESS; ++i) {
    const int c = i == 0 ? *cfg : (i <= *cfg ? i - 1 : i);
    std::shared_ptr<const K4Plan> kp;
    const imd_status_t ps = k4_prepare(p, c, &kp);
    if (ps == IMD_STATUS_NOT_SUPPORTED) continue;  // not runnable here: not a candidate
    if (ps != IMD_STATUS_SUCCESS) st = ps;
    else cands[nc++] = Cand{c, std::move(kp), 1, 0.0f};
  }
  // Time `reps` back-to-back runs of group 1's launches; ms per run.
  const auto timed = [&](const Cand& c, float* ms) {
    bool ok = cudaEventRecord(e0, s) == cudaSuccess;
    for (int r = 0; ok && r < c.reps; ++r) ok = run_group(*c.plan, RA, RB, W, 0, gsize, s, false);
    ok = ok && cudaEventRecord(e1, s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
         cudaEventElapsedTime(ms, e0, e1) == cudaSuccess;
    *ms /= static_cast<float>(c.reps);
    return ok;
  };
  // One warm-up run each (instruction cache, clocks), which also sizes the batches: about
  // kTuneBatchMs of back-to-back runs per timing (at most kTuneMaxReps), so launch jitter
  // and the event resolution stay small against short kernels. Then kTuneTrials rounds,
  // interleaved over the candidates (a clock ramp affects them alike); the minimum counts.
  constexpr float kTuneBatchMs = 0.1f;
  constexpr int kTuneMaxReps = 32, kTuneTrials = 3;
  for (int i = 0; i < nc && st == IMD_STATUS_SUCCESS; ++i) {
    float ms = 0;
    if (!timed(cands[i], &ms)) st = IMD_STATUS_CUDA_ERROR;
    const float want = ms > 0 ? kTuneBatchMs / ms : float(kTuneMaxReps);
    cands[i].reps = want >= kTuneMaxReps ? kTuneMaxReps : std::max(1, static_cast<int>(want + 0.999f));
  }
  for (int t = 0; t < kTuneTrials && st == IMD_STATUS_SUCCESS; ++t)
    for (int i = 0; i < nc && st == IMD_STATUS_SUCCESS; ++i) {
      float ms = 0;
      if (!timed(cands[i], &ms)) st = IMD_STATUS_CUDA_ERROR;
      if (t == 0 || ms < cands[i].best_ms) cands[i].best_ms = ms;
    }
  int best = *cfg;
  float best_ms = 0;
  for (int i = 0; i < nc && st == IMD_STATUS_SUCCESS; ++i) {
    if (report != nullptr) report->ms[cands[i].cfg] = cands[i].best_ms;
    if (i == 0 || cands[i].best_ms < best_ms) best_ms = cands[i].best_ms, best = cands[i].cfg;
  }
  if (e0 != nullptr) cudaEventDestroy(e0);
  if (e1 != nullptr) cudaEventDestroy(e1);
  if (cudaStreamSynchronize(s) != cudaSuccess) st = IMD_STATUS_CUDA_ERROR;
  cudaFree(buf);
  if (st != IMD_STATUS_SUCCESS) {
    cudaGetLastError();
    return st;
  }
  if (report != nullptr) report->tuned = nc > 0;
  *cfg = best;
  return IMD_STATUS_SUCCESS;
}

K4Footprint k4_footprint(const K4Plan& k, int N, int g) {
  K4Footprint f;
  f.store_shapes = static_cast<int64_t>(k.store.size());
  f.add_shapes = static_cast<int64_t>(k.add.size());
  for (int g0 = 0; g0 < N; g0 += g) k.for_each_launch(std::min(g, N - g0), [&](const Launch&) { ++f.launches; });
  f.bytes = sizeof(K4Plan) + k.store.size() * sizeof(decltype(k.store)::value_type) +
            k.add.size() * sizeof(decltype(k.add)::value_type);
  f.config = k.config;
  return f;
}

imd_status_t k4_group(const K4Plan& k, const int8_t* RA, const int8_t* RB, uint8_t* W, int g0,
                      int gsize, cudaStream_t stream, int64_t batch_a, int64_t batch_b) {
  return run_group(k, RA, RB, W, g0, gsize, stream, true, batch_a, batch_b)
             ? IMD_STATUS_SUCCESS
             : IMD_STATUS_CUDA_ERROR;
}

imd_status_t k4_check_call(const K4Plan& k, int N, int g, const int8_t* RA, const int8_t* RB,
                           uint8_t* W, int64_t group_a, int64_t group_b, int64_t batch_a,
                           int64_t batch_b, int32_t k_align) {
  if (!(k_align > 0 && k.grid.chunk % k_align == 0 &&
        g_align_check.load(std::memory_order_relaxed)))
    return IMD_STATUS_SUCCESS;
  const auto a = static_cast<uintptr_t>(k_align);
  const auto mutation = static_cast<uintptr_t>(g_align_mutation.load(std::memory_order_relaxed));
  int64_t checked = 0, bad = 0;
  for (int g0 = 0; g0 < N; g0 += g) {
    const int8_t* ra = RA + int64_t{g0} * group_a;
    const int8_t* rb = RB + int64_t{g0} * group_b;
    k.for_each_launch(std::min(g, N - g0), [&](const Launch& L) {
      const K4Call call = call_of(k, L, ra, rb, W, g0, batch_a, batch_b);
      ++checked;
      if ((reinterpret_cast<uintptr_t>(call.A) + mutation) % a != 0 ||
          reinterpret_cast<uintptr_t>(call.B) % a != 0)
        ++bad;
    });
  }
  g_align_checked.fetch_add(checked, std::memory_order_relaxed);
  g_align_violations.fetch_add(bad, std::memory_order_relaxed);
#ifndef NDEBUG
  if (bad != 0) return IMD_STATUS_CUDA_ERROR;  // debug builds: a broken plan contract fails
#endif
  return IMD_STATUS_SUCCESS;
}

}  // namespace imd::detail
