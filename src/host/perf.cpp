// The performance model (DESIGN v1.8 / v1.10 / v1.17 / v1.18 §6c): features of every phase from the plan's
// lowering and the shared launch rules, the calibration file (formats 1 and 2),
// imd_perf_predict, imd_perf_predict_pack, imd_perf_rank. Pure: no allocation visible to the
// caller, thread-safe, and no global or static mutable state but one, test-only: the
// K-alignment hook (k_hat.cpp imd_test_set_k_align, DESIGN v1.13 §4b.5), read once per API
// call (one KAlignSel snapshot, passed to every analysis of the call). The shipped
// calibration is parsed once into an immutable function-local static.
#include "perf.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "accuracy.hpp"
#include "analysis.hpp"
#include "hw_rules.hpp"
#include "immerdink/detail/constants.hpp"
#include "immerdink/immerdink_host.h"
#include "k4_launches.hpp"
#include "k4_wgmma.hpp"
#include "seq_config.hpp"

namespace imd::detail {
namespace {

namespace c = imd::constants;

// The shipped calibration (src/host/calib/rtx4090_sm89.calib), embedded by CMake as
// kPerfCalibDefault (a raw string literal): the file is the one source.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Woverlength-strings"
#include "perf_calib_default.inc"
#include "perf_calib_h200.inc"
#include "perf_calib_h100.inc"
#include "perf_calib_rtxpro6000.inc"
#include "perf_calib_b200.inc"
#pragma GCC diagnostic pop

constexpr int kP = IMD_PERF_MAX_PARAMS;
constexpr int kK4ByteSlot = 4;  // K4 classes: t = max(sum_{j != 4} th_j x_j, th_4 x_4)
constexpr int kK4TailSlot = 5;  // K4: the MACs of chunks with a partial 64-wide K tile
constexpr int64_t kK4TileK = 64;    // format 1's partial-K-tile criterion
constexpr int64_t kK4RowAlign = 32; // format 2's: residue rows of k_hat bytes, 32-byte sectors

const char* const kClassNames[IMD_PERF_CLASS_COUNT] = {
    "k0", "kf", "kl", "pack", "k4_128x256", "k4_128x128", "k4_64x128", "k4_64x64",
    "k5", "direct", "beta", "call", "hw_pack", "hw_gemm"};
// Feature names per class (nullptr: the class does not use that slot).
const char* const kParamNames[IMD_PERF_CLASS_COUNT][kP] = {
    {"launch", "byte", "chain", nullptr, nullptr, nullptr},          // k0
    {"launch", "byte", "op", "row", "elem", "chain"},                // kf (v1.17: elem)
    {"launch", "byte", "op", "l2byte", "chain", "wave"},             // kl (v1.20: chain; was op_eps)
    {"launch", "byte", "op", "dram", "chain", "wave"},               // pack (v1.17: dram)
    {"round", "mac1", nullptr, nullptr, "byte", "mac_ktail"},        // k4_128x256 (1 CTA per SM)
    {"round", "mac1", "mac2", nullptr, "byte", "mac_ktail"},         // k4_128x128 (2)
    {"round", "mac1", "mac2", nullptr, "byte", "mac_ktail"},         // k4_64x128  (2)
    {"round", "mac1", "mac2", "mac3", "byte", "mac_ktail"},          // k4_64x64   (3)
    {"launch", "byte", "op", "chain", "dram", nullptr},              // k5
    {"launch", "byte", "flop", "chain", nullptr, nullptr},           // direct
    {"launch", "byte", "chain", nullptr, nullptr, nullptr},          // beta
    {"call", "launch", nullptr, nullptr, nullptr, nullptr},          // call (signed: a correction)
    {"launch", "sector", "write", "chain", nullptr, nullptr},        // hw_pack (v16, §6i.5)
    {"launch", "flop", "wave", "byte", "own", "call"},               // hw_gemm (v16)
};
// v1.10: the parameters new in format 2 (a format-1 file has none of them; they are 0 there).
// v1.17: kf.elem, pack.dram are format-2 parameters too (optional, below).
constexpr bool kFormat2Param[IMD_PERF_CLASS_COUNT][kP] = {
    {false, false, true, false, false, false},   // k0.chain
    {false, false, false, false, true, false},   // kf.elem (v1.17; kf.chain is format 1)
    {false, false, false, false, true, true},    // kl.chain (v1.20), kl.wave
    {false, false, false, true, true, true},     // pack.dram (v1.17), pack.chain, pack.wave
    {}, {}, {}, {},
    {false, false, false, true, true, false},    // k5.chain, k5.dram
    {false, false, false, true, false, false},   // direct.chain
    {false, false, true, false, false, false},   // beta.chain
    {},
    {true, true, true, true, false, false},      // hw_pack (v16): format 2 only, optional
    {true, true, true, true, true, true}};       // hw_gemm (v16)
// v1.17 (§6c.1, §6c.2): the slots the eps path freed hold kf.elem and pack.dram, optional
// (absent = 0) format-2 parameters written only when non-zero, so a calibration without them
// predicts and formats exactly as in host API 11.
constexpr int kKlChainSlot = 4;  // v1.20 (§6c.10): kl.chain, the slot of the retired kl.op_eps
constexpr bool optional_param(int cl, int j) {
  return cl >= IMD_PERF_CLASS_HW_PACK ||  // v16 (§6i.5): every HWGEMM key
         (cl == IMD_PERF_CLASS_KF && j == 4) || (cl == IMD_PERF_CLASS_PACK && j == 3) ||
         (cl == IMD_PERF_CLASS_KL && j == kKlChainSlot);  // v1.20 (§6c.10)
}
// v1.19 (§6c.9, host API 13, no struct growth): the optional key warm.kl_drop, the share of the
// REPEAT / WARM saving that KL reads do not get, lives in param[IMD_PERF_PARAM_KL_DROP_SLOT],
// the last slot (the slots before it, 90..94, are the optional class sm90's, below). 0 = absent = the saving of every reading phase as before;
// format 2 only, in [0, 1]. The file names the key: the text format does not depend on the slot.
constexpr int kKlDropIdx = IMD_PERF_PARAM_KL_DROP_SLOT;
static_assert(IMD_PERF_CLASS_COUNT * kP <= IMD_PERF_PARAM_KL_DROP_SLOT,
              "warm.kl_drop slot is past every class's slots");
static_assert(kKlDropIdx == IMD_PERF_PARAM_CAPACITY - 1, "warm.kl_drop slot");
constexpr const char* kKlDropKey = "warm.kl_drop";
// Issue 23 (§6c.11, host API 17): the optional class of the H100 / H200 kernels, sm90. It is not one
// of the IMD_PERF_CLASS_COUNT classes every calibration has: its five keys (and band.sm90,
// sm90.kernels) are all there or all absent, and a calibration without them predicts exactly as
// before. Its sixth slot is warm.kl_drop's, so nothing here may touch more than kSm90Params slots. The
// sixth feature of an encode phase (bytes of a directly loaded operand that are read again) is therefore
// priced with kl.l2byte, the KL class's rate for the same thing, which has no other use with sm90.
constexpr int kSm90 = IMD_PERF_CLASS_SM90 * kP;
enum { kSm90Wave = 0, kSm90WaveK = 1, kSm90Slot = 2, kSm90SlotMod = 3, kSm90Reread = 4, kSm90Params = 5 };
const char* const kSm90Names[kSm90Params] = {"wave", "wave_k", "slot", "slot_mod", "reread"};
constexpr int kSm90DirectBytes = 5;  // the feature
constexpr int kKlL2Byte = IMD_PERF_CLASS_KL * kP + 3;  // its rate
constexpr const char* kSm90Prefix = "sm90";
constexpr const char* kSm90KernelsKey = "sm90.kernels";
constexpr int32_t kSm90KernelsMax = 1000000;
// Host API 30 (§6c.12): the user-table keys, optional, format 2 only.
constexpr const char* kUserKeys[4] = {"cc", "kernels", "library", "scope"};
constexpr int32_t kKernelsMax = 1000000;
constexpr const char* kScopeFull = "full";
constexpr const char* kSm90BandKey = "band.sm90";
static_assert(IMD_PERF_CLASS_COUNT <= IMD_PERF_CLASS_SM90 && IMD_PERF_CLASS_SM90 < IMD_PERF_CLASS_CAPACITY,
              "sm90 is past the classes every calibration has");
static_assert(kSm90 + kSm90Params <= IMD_PERF_PARAM_KL_DROP_SLOT, "sm90 slots end before warm.kl_drop");
// Does the calibration describe the H100 / H200 kernels: the wgmma GEMM and the sm_90 plan rules?
bool has_sm90(const imd_perf_calib_t& cal) { return cal.param[kSm90 + kSm90WaveK] > 0; }
// Issue 109 (host API 29): does it price KL with the encode form of the sm90 class (value slots)? Every
// sm90 table does; a table with sm90.slot > 0 and sm90.wave = sm90.wave_k = 0 does that only: a card that
// runs the sm_90 instruction-sequence set's KL kernels (the direct loads are a sequence bit, not a table
// set) beside the reference table set's mma.sync GEMM and rules, i.e. B200's predicted table.
bool has_sm90_encode(const imd_perf_calib_t& cal) { return cal.param[kSm90 + kSm90Slot] > 0; }
// Issue 109 (host API 29): a table derived without measurements on its card (its version text starts so).
constexpr const char* kPredictedVersion = "predicted";
bool is_predicted(const imd_perf_calib_t& cal) {
  return std::strncmp(cal.version, kPredictedVersion, std::strlen(kPredictedVersion)) == 0;
}
bool any_sm90(const imd_perf_calib_t& cal) {
  for (int j = 0; j < kSm90Params; ++j)
    if (cal.param[kSm90 + j] != 0) return true;
  return false;
}
// v1.15 / v1.17: the retired op_eps keys (formats 1 and 2): accepted (a number >= 0, at most
// once) and discarded, never written.
constexpr const char* kRetiredKeys[] = {"kf.op_eps", "kl.op_eps", "pack.op_eps"};
constexpr int kRetiredKeyCount = sizeof kRetiredKeys / sizeof kRetiredKeys[0];
// v1.10 (§6c.1 "Clock regimes"): the slots whose time scales with the SM clock (ops, chains,
// L2 traffic, K4's round model); DRAM bytes, launches and the call term do not.
constexpr bool kClockBound[IMD_PERF_CLASS_COUNT][kP] = {
    {false, false, true, false, false, false},   // k0: chain
    {false, false, true, true, false, true},     // kf: op, row, chain (v1.17: not elem, latency)
    {false, false, true, true, true, false},     // kl: op, l2byte, chain (v1.20; not wave: memory)
    {false, false, true, false, true, false},    // pack: op, chain (not dram, wave: memory)
    {true, true, true, true, false, true},       // k4: the round model, not the DRAM term
    {true, true, true, true, false, true},
    {true, true, true, true, false, true},
    {true, true, true, true, false, true},
    {false, false, true, true, false, false},    // k5: op, chain
    {false, false, true, true, false, false},    // direct: flop, chain
    {false, false, true, false, false, false},   // beta: chain
    {false, false, false, false, false, false},  // call
    {false, false, false, true, false, false},   // hw_pack: chain (not the sector / write bytes)
    {false, true, true, false, true, false}};    // hw_gemm: flop, wave, own (not byte, launch, call)
const char* const kPhaseNames[IMD_PERF_PHASE_COUNT] = {
    "K0 vec", "KF fused", "KL A", "KL B", "K2 pack A", "K3 pack B", "K4 gemm", "K5 crt",
    "DIRECT", "K5 beta-only", "call", "pack prep", "pack KL", "HWGEMM pack A", "HWGEMM pack B",
    "HWGEMM gemm", "K6 prep", "K6", "K6X",  // v27 (§6c.13): imd_perf_predict_to_pack
    "HWGEMM copy C"};  // v31 (§6i.2)

// ---- host API 27 (DESIGN §6c.13): imd_contract_to_pack's rates -----------------------------
// The keys to_pack.<name>, by IMD_PERF_TO_PACK_* (imd_perf_calib_t.to_pack[], ns). Every key is
// optional, format 2 only, and > 0 when present (k6_p >= 1); 0 = absent.
const char* const kToPackNames[IMD_PERF_TO_PACK_COUNT] = {
    "k6p_launch", "k6p_row", "k6p_elem", "k6_row", "k6_p", "k6_byte", "k6_word", "k6_shift",
    "k6_hit", "k6_block", "k6x_launch", "k6x_row", "k6x_marked", "k6_small"};
constexpr const char* kToPackPrefix = "to_pack.";
constexpr double kToPackPMax = 64;  // k6_p's range [1, 64]: a p-norm, 64 is a max for any purpose
static_assert(IMD_PERF_TO_PACK_COUNT <= IMD_PERF_TO_PACK_CAPACITY, "to_pack slots");
static_assert(IMD_PERF_CLASS_TO_PACK >= IMD_PERF_CLASS_CAPACITY,
              "to_pack has no band row and no param slots");
bool any_to_pack(const imd_perf_calib_t& cal) {
  for (const double v : cal.to_pack)
    if (v != 0) return true;
  return false;
}

static_assert(IMD_PERF_CLASS_COUNT * kP <= IMD_PERF_PARAM_CAPACITY, "param slots");
static_assert(IMD_PERF_CLASS_COUNT <= IMD_PERF_CLASS_CAPACITY, "band rows");
static_assert(IMD_PERF_KERNEL_COUNT <= IMD_PERF_KERNEL_CAPACITY, "kernel rows");
static_assert(IMD_PERF_KERNEL_K5 + 4 * (c::kNMax - c::kNMin + 1) == IMD_PERF_KERNEL_HW_PACK,
              "K5 kernels: 4 variants per N");
static_assert(IMD_PERF_KERNEL_HW_GEMM + kHwTileCutlass == IMD_PERF_KERNEL_COUNT, "HW kernels");
static_assert(IMD_PERF_CLASS_HW_GEMM * kP + kP <= IMD_PERF_PARAM_KL_DROP_SLOT, "HW param slots");
static_assert(IMD_PERF_CLASS_K4_128x256 + IMD_K4_64x64 == IMD_PERF_CLASS_K4_64x64,
              "K4 classes follow the IMD_K4_* order");

// Version-6 struct sizes (the v7 fields are appended; DESIGN §6c.3).
constexpr uint32_t kCalibV1Size = offsetof(imd_perf_calib_t, kernel);
constexpr uint32_t kCalibV7Size = offsetof(imd_perf_calib_t, energy_byte_f_pj);  // v7..v10
constexpr uint32_t kCalibV11Size = offsetof(imd_perf_calib_t, pack_l2_hit_bytes);
constexpr uint32_t kCalibV12Size = offsetof(imd_perf_calib_t, clock_boost_mhz);
constexpr uint32_t kCalibV13Size = offsetof(imd_perf_calib_t, peak_fp64_tc_flops_per_s);
constexpr uint32_t kCalibV16Size = offsetof(imd_perf_calib_t, to_pack);  // v16..v26
constexpr uint32_t kCalibV27Size = offsetof(imd_perf_calib_t, dram_stream_bytes_per_s);
constexpr uint32_t kCalibV28Size = offsetof(imd_perf_calib_t, kernels);  // v28, v29
constexpr uint32_t kCalibV30Size = sizeof(imd_perf_calib_t);
constexpr uint32_t kRequestV1Size = offsetof(imd_perf_request_t, regime);
constexpr uint32_t kPerfV1Size = offsetof(imd_perf_t, regime);
constexpr uint32_t kRankRequestV1Size = offsetof(imd_perf_rank_request_t, regime);
constexpr uint32_t kRankRequestV7Size = offsetof(imd_perf_rank_request_t, accuracy);
constexpr uint32_t kRankRequestV8Size = offsetof(imd_perf_rank_request_t, modes);
constexpr uint32_t kRankRequestV16Size = sizeof(imd_perf_rank_request_t);
constexpr uint32_t kRequestV7Size = offsetof(imd_perf_request_t, accuracy);
constexpr uint32_t kRequestV8Size = sizeof(imd_perf_request_t);
constexpr uint32_t kCandidateV1Size = offsetof(imd_perf_candidate_t, time_lo_s);
constexpr uint32_t kCandidateV7Size = offsetof(imd_perf_candidate_t, err_bound);
constexpr uint32_t kPerfV7Size = offsetof(imd_perf_t, err_bound);
constexpr uint32_t kPerfV8Size = offsetof(imd_perf_t, uncalibrated_phases);
constexpr uint32_t kCandidateV8Size = offsetof(imd_perf_candidate_t, mode);
static_assert(sizeof(imd_perf_phase_t) == 96, "imd_perf_phase_t v1 layout changed");
static_assert(kCalibV1Size == 1232, "imd_perf_calib_t v1 layout changed");
static_assert(kPerfV1Size == 1648, "imd_perf_t v1 layout changed");
static_assert(kCandidateV1Size == 128, "imd_perf_candidate_t v1 layout changed");
static_assert(kRankRequestV1Size == 64, "imd_perf_rank_request_t v1 layout changed");
static_assert(kRequestV1Size == 24, "imd_perf_request_t v1 layout changed");
static_assert(kCalibV7Size == 1232 + 16 * 128 + 8 * 10 + 8 * 6 + 8 * 32 + 8, "v7 calib");
static_assert(kCalibV11Size == kCalibV7Size + 8, "v11 calib");
static_assert(kCalibV12Size == kCalibV11Size + 8, "v12 calib");
static_assert(kCalibV13Size == kCalibV12Size + 7 * 8, "v13 calib");
static_assert(kRequestV7Size == 40, "v7 request");
static_assert(kPerfV7Size == 1648 + 8 + 8 * 5 + 16 * 16, "v7 prediction");
static_assert(kRankRequestV7Size == 88, "v7 rank request");
static_assert(kCandidateV7Size == 168, "v7 candidate");
// v8 (DESIGN §6f): appended accuracy pointer / error fields only.
static_assert(kRequestV8Size == 48 && kRankRequestV8Size == 96, "v8 requests");
static_assert(kPerfV8Size == kPerfV7Size + 24, "v8 prediction");
static_assert(kCandidateV8Size == 192, "v8 candidate");
// v16 (DESIGN §6i.5): appended HWGEMM fields only.
static_assert(kCalibV16Size == kCalibV13Size + 16, "v16 calib");
static_assert(kCalibV27Size == kCalibV16Size + 8 * IMD_PERF_TO_PACK_CAPACITY, "v27 calib");
static_assert(kCalibV28Size == kCalibV27Size + 16, "v28 calib");
// v30 (DESIGN §6c.12): appended the user-table keys and the source only.
static_assert(kCalibV28Size == 3904 && kCalibV30Size == kCalibV28Size + 16 + 96 + 8, "v30 calib");
static_assert(offsetof(imd_perf_t, floor_s) == kPerfV8Size + 24, "v16 prediction");
static_assert(sizeof(imd_perf_t) == offsetof(imd_perf_t, floor_s) + 8, "v30 prediction");
static_assert(sizeof(imd_perf_candidate_t) == kCandidateV8Size + 40, "v16 candidate");
static_assert(kRankRequestV16Size == kRankRequestV8Size + 24, "v16 rank request");
static_assert(sizeof(imd_err_request_t) == 64 && sizeof(imd_err_t) == 72, "v8 error structs");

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

// ---- kernels (v1.10 occupancy table) --------------------------------------------------------

// The kernel names (imd_perf_kernel_name, the calibration's kernel.<name> keys), built once
// into a constant table at compile time is awkward for the K5 rows, so they are formatted on
// demand from the index; this table holds the fixed ones.
const char* const kKernelFixed[IMD_PERF_KERNEL_K5] = {
    "k0", "kf16", "kf4", "kl8", "kl4", "pack", "zero_rows", "direct", "beta", "pack_prep",
    "k4_128x256", "k4_128x128", "k4_64x128", "k4_64x64"};

// "k5_n<N>_e<E>" / "k5b_n<N>" for N = 2..20: static storage, one string per kernel.
struct K5Names {
  char s[IMD_PERF_KERNEL_HW_PACK - IMD_PERF_KERNEL_K5][16];
  constexpr K5Names() : s{} {
    for (int i = 0; i < IMD_PERF_KERNEL_HW_PACK - IMD_PERF_KERNEL_K5; ++i) {
      const int N = c::kNMin + i / 4, v = i % 4;
      char* p = s[i];
      int q = 0;
      const char* pre = v == 3 ? "k5b_n" : "k5_n";
      for (int t = 0; pre[t] != '\0'; ++t) p[q++] = pre[t];
      if (N >= 10) p[q++] = static_cast<char>('0' + N / 10);
      p[q++] = static_cast<char>('0' + N % 10);
      if (v != 3) {
        p[q++] = '_', p[q++] = 'e';
        p[q++] = static_cast<char>('0' + (v == 0 ? 1 : v == 1 ? 2 : 4));
      }
      p[q] = '\0';
    }
  }
};
constexpr K5Names kK5Names{};

// v16 (§6i.5): the HWGEMM kernels, after the K5 rows.
const char* const kKernelHw[IMD_PERF_KERNEL_COUNT - IMD_PERF_KERNEL_HW_PACK] = {
    "hw_pack", "hw_pack_rows", "hw_gemm_128x128", "hw_gemm_64x128", "hw_gemm_64x64"};

const char* kernel_name(int32_t k) {
  if (k < 0 || k >= IMD_PERF_KERNEL_COUNT) return nullptr;
  if (k >= IMD_PERF_KERNEL_HW_PACK) return kKernelHw[k - IMD_PERF_KERNEL_HW_PACK];
  return k < IMD_PERF_KERNEL_K5 ? kKernelFixed[k] : kK5Names.s[k - IMD_PERF_KERNEL_K5];
}

int32_t k5_kernel(int N, int variant) { return IMD_PERF_KERNEL_K5 + 4 * (N - c::kNMin) + variant; }

// The built-in occupancy (a format-1 calibration, DESIGN §6c.2): KF as fitted in v1.8 (E = 16:
// 2, E = 4: 4), KL by its launch bounds, the 256-thread tile kernels by their ~34 KB of shared
// memory (2), the plain grid-stride kernels 6, K4 the configuration table's.
imd_perf_kernel_t builtin_kernel(int32_t k) {
  imd_perf_kernel_t r{2, 0, 0, kLaunchThreads};
  switch (k) {
    case IMD_PERF_KERNEL_KF16: r.resident = 2; break;
    case IMD_PERF_KERNEL_KF4: r.resident = 4; break;
    case IMD_PERF_KERNEL_KL8: r.resident = 2, r.threads = 512; break;
    case IMD_PERF_KERNEL_KL4: r.resident = 1, r.threads = 1024; break;
    case IMD_PERF_KERNEL_PACK: r.resident = 2; break;
    case IMD_PERF_KERNEL_K0: case IMD_PERF_KERNEL_ZERO_ROWS: case IMD_PERF_KERNEL_DIRECT:
    case IMD_PERF_KERNEL_BETA: case IMD_PERF_KERNEL_PACK_PREP: r.resident = 6; break;
    // v16 (§6i.5): the HWGEMM packs (256 threads; the tiled one 8.4 KB of shared memory) and
    // the GEMM tiles (CUTLASS DefaultMma: 128x128 one CTA per SM, the 64-row tiles two)
    case IMD_PERF_KERNEL_HW_PACK: case IMD_PERF_KERNEL_HW_PACK_ROWS: r.resident = 6; break;
    case IMD_PERF_KERNEL_HW_GEMM + kHw128x128: r.resident = 1; break;
    case IMD_PERF_KERNEL_HW_GEMM + kHw64x128: case IMD_PERF_KERNEL_HW_GEMM + kHw64x64:
      r.resident = 2, r.threads = 128; break;
    default:
      if (k >= IMD_PERF_KERNEL_K4 && k < IMD_PERF_KERNEL_K5) {
        const K4ConfigDesc& d = kK4Configs[k - IMD_PERF_KERNEL_K4];
        r.resident = d.ctas_per_sm, r.threads = k4_threads(d);
      } else {
        r.resident = 6;  // K5: 256 threads, small shared memory
      }
  }
  return r;
}

// The v7 fields of a format-1 calibration (DESIGN §6c.2 migration): built-in occupancy, no
// clock or power model, no cache term, bands 1 (zero width). Predictions equal host API 6's.
void migrate_v7_fields(imd_perf_calib_t* cal) {
  for (int k = 0; k < IMD_PERF_KERNEL_CAPACITY; ++k)
    cal->kernel[k] = k < IMD_PERF_KERNEL_COUNT ? builtin_kernel(k) : imd_perf_kernel_t{0, 0, 0, 0};
  cal->clock_eff_mhz = cal->clock_min_mhz = cal->power_cap_w = cal->power_idle_w = 0;
  cal->energy_tc_pj = cal->energy_alu_pj = cal->energy_byte_pj = cal->energy_byte_f_pj = 0;
  cal->energy_gamma = 2;
  cal->warm_l2_bytes = cal->warm_l2byte_ns = cal->pack_l2_hit_bytes = 0;
  cal->clock_boost_mhz = cal->power_act_w = cal->power_act_gap_us = cal->energy_dram_pj = 0;
  cal->warm_call_ns = cal->warm_clean_byte_ns = cal->pack_l2_planes = 0;  // v1.18
  cal->dram_stream_bytes_per_s = cal->dram_gather_ratio = 0;            // v28
  cal->tie_ratio = 1;
  for (auto& b : cal->band_call) b[0] = b[1] = 1;
  for (auto& b : cal->band_class) b[0] = b[1] = 1;
}

// v16 (§6i.5): the HWGEMM rows a calibration may leave out (every v16 key is optional, and a
// v7..v13-sized caller's struct has them 0): an absent kernel row (resident 0) is the built-in
// one, an absent class band ({0, 0}) is 1 (zero width). Idempotent.
void hw_defaults(imd_perf_calib_t* cal) {
  for (int k = IMD_PERF_KERNEL_HW_PACK; k < IMD_PERF_KERNEL_COUNT; ++k)
    if (cal->kernel[k].resident == 0) cal->kernel[k] = builtin_kernel(k);
  for (int cl = IMD_PERF_CLASS_HW_PACK; cl <= IMD_PERF_CLASS_HW_GEMM; ++cl)  // not sm90: absent stays absent
    if (cal->band_class[cl][0] == 0 && cal->band_class[cl][1] == 0)
      cal->band_class[cl][0] = cal->band_class[cl][1] = 1;
}

// A true format-1 calibration (DESIGN §6c.2): format 1, every format-2 parameter 0 (format 1
// has none: a format-2 parameter kept with format-1 features would be an unvalidated hybrid).
// The v7 fields (if the struct has them) are migrated by the caller.
void to_format1_params(imd_perf_calib_t* cal) {
  cal->format = 1;
  for (int cl = 0; cl < IMD_PERF_CLASS_COUNT; ++cl)
    for (int j = 0; j < kP; ++j)
      if (kFormat2Param[cl][j]) cal->param[cl * kP + j] = 0;
  cal->param[kKlDropIdx] = 0;  // v1.19
  for (int j = 0; j < kSm90Params; ++j) cal->param[kSm90 + j] = 0;  // host API 17
  cal->sm90_kernels = 0;
  for (double& v : cal->to_pack) v = 0;  // host API 27: format 2 keys
  cal->l2_physical_bytes = 0;  // v30 (§6c.14): a format-2 key, so format 1 has no DRAM floor
}

// ---- features -----------------------------------------------------------------------------

PerfPhase& add_phase(PerfPhases* P, int32_t phase, int32_t cls, int64_t launches,
                     std::initializer_list<double> x, double bytes, double ops = 0, int peak = 0) {
  PerfPhase& p = P->ph[P->n++];
  p.phase = phase, p.cls = cls, p.launches = launches;
  int j = 0;
  for (const double v : x) p.x[j++] = v;
  p.bytes = bytes, p.ops = ops, p.peak = peak;
  return p;
}

double dbl(int64_t v) { return static_cast<double>(v); }
int64_t i64_sat(double v) { return v < 9.2e18 ? static_cast<int64_t>(v) : INT64_MAX; }

// v1.10 (DESIGN §6c.1 "Waves and occupancy"): the busiest SM's per-thread chain of one launch of
// grid_x x grid_y CTAs (resident r per SM) over `units` work units distributed grid-stride over
// grid_x, u serial steps per unit: ceil(B / (S r)) ceil(units / grid_x) u.
double chain_of(int64_t grid_x, int64_t grid_y, int64_t units, double u, int32_t resident,
                int32_t sms) {
  if (units <= 0 || grid_x <= 0) return 0;
  const int64_t per_sm = int64_t{sms} * std::max<int32_t>(resident, 1);
  const int64_t B = grid_x * grid_y;
  const int64_t waves = (B + per_sm - 1) / per_sm;
  const int64_t per_block = (units + grid_x - 1) / grid_x;
  return dbl(waves) * dbl(per_block) * u;
}

int32_t resident_of(const imd_perf_calib_t& cal, int32_t k) { return cal.kernel[k].resident; }

// A plain grid-stride kernel of 256-thread blocks over `outputs` items, u steps per item.
double grid_chain(const imd_perf_calib_t& cal, int32_t kernel, int64_t outputs, double u) {
  const int64_t units = (outputs + kLaunchThreads - 1) / kLaunchThreads;
  return chain_of(launch_blocks(outputs), 1, units, u, resident_of(cal, kernel), cal.sm_count);
}

// KF's launch (kf_* rules, shared with contract.cu): B = tiles x parts blocks of E = 16 (or,
// for a small grid, 4) values per thread, r of them resident per SM.
struct KfShape {
  int64_t tiles = 0, parts = 1;
  double E = 16;
  int32_t resident = 1;
};
KfShape kf_launch_shape(const ExecPlan& e, const imd_perf_calib_t& cal) {
  const int32_t sms = cal.sm_count;
  const int lg_tk = kf_lg_tk(e.k_hat);
  const auto tiles_for = [&](int lg_te) {
    int64_t t = 0;
    for (int x = 0; x < 2; ++x)
      if (!(e.packed & (1 << x)))
        t += kf_operand_tiles(lg_te, lg_tk, e.b, x == 0 ? e.m : e.n, e.pack_radix[x]);
    return t;
  };
  KfShape k;
  k.tiles = tiles_for(12);
  const bool small = kf_small(k.tiles, e.g, sms);
  if (small) k.tiles = tiles_for(10);
  if (k.tiles <= 0) return KfShape{};
  k.parts = pack_moduli_parts(k.tiles, e.g, sms);
  k.E = small ? 4.0 : 16.0;
  k.resident = resident_of(cal, small ? IMD_PERF_KERNEL_KF4 : IMD_PERF_KERNEL_KF16);
  return k;
}

// KF's per-thread chain on the busiest SM (DESIGN §6c.1): each thread holds E values of a tile
// and emits the residues of ceil(g / parts) moduli for each of them in sequence (v1.15: no eps
// factor).
double kf_chain(const ExecPlan& e, const imd_perf_calib_t& cal) {
  const KfShape k = kf_launch_shape(e, cal);
  if (k.tiles <= 0) return 0;
  return chain_of(launch_blocks(k.tiles, 1), k.parts, k.tiles,
                  k.E * dbl((e.g + k.parts - 1) / k.parts), k.resident, cal.sm_count);
}

// v1.17 (DESIGN §6c.1): KF's per-element chain on the busiest SM: the same launch, u = E (each
// moduli part loads, quantizes and reduces its E values once, whatever its residue count).
double kf_elem_chain(const ExecPlan& e, const imd_perf_calib_t& cal) {
  const KfShape k = kf_launch_shape(e, cal);
  if (k.tiles <= 0) return 0;
  return chain_of(launch_blocks(k.tiles, 1), k.parts, k.tiles, k.E, k.resident, cal.sm_count);
}

double u128_to_double(u128 v) { return static_cast<double>(v); }

// v28 (§6c.1 "DRAM floor"): an operand read along k-bar whose K indices start with a run of
// fewer than 4 contiguous values (one 32-byte sector of FP64): consecutive k-bar loads of a warp
// fall in different sectors. Its floor takes dram.gather_ratio.
constexpr int64_t kKlSectorValues = 4;
bool kl_gathered(const ExecPlan& e, int x) {
  if (e.pack_along_rows[x]) return false;
  constexpr int cls = static_cast<int>(LabelClass::K);
  const VecDesc& vd = e.vec_desc;
  int64_t run = 0;  // contiguous values from k-bar 0: the leading modes that continue stride 1
  for (int32_t t = 0; t < vd.count[cls] && run < kKlSectorValues; ++t) {
    const VecMode& m = vd.modes[static_cast<size_t>(vd.first[cls] + t)];
    if (m.stride[x] != (t == 0 ? 1 : run)) break;
    run = (t == 0 ? 1 : run) * std::min(m.extent, kKlSectorValues);  // capped: no overflow
  }
  return vd.count[cls] > 0 && run < kKlSectorValues;
}

// KL of one operand (rows, padded rows, g moduli of group 1, KL tile): launch, DRAM bytes
// (read the operand once, write group 1's residues, sigma and the flag), residue ops, the
// L2 re-read of rows longer than two tiles (passes 2 and 3 re-read the middle chunks), the
// slot 4 (v1.20, §6c.10: the busiest SM's nc x g steps, only when kl.chain > 0, else 0 as the
// retired op_eps was), and (v1.10) the wave of its launch (kl_launch: rows per batch rows_b,
// radix; lg_rows >= 0 for imd_pack's tile).
// v28: gathered = kl_gathered, for the DRAM floor (§6c.1).
void add_kl(PerfPhases* P, const imd_perf_calib_t& cal, int32_t phase, double rows, double pad,
            double k, double k_hat, double g, bool along_rows, int64_t k_hat_i,
            int32_t lg_rows, int64_t b, int64_t rows_b, int64_t radix, bool gathered) {
  const double tk = static_cast<double>(int64_t{1} << kl_tile_lg_k(along_rows, k_hat_i));
  const double bytes = 8 * rows * k + g * pad * k_hat + 3 * rows;
  const double l2 = 16 * rows * std::max(0.0, k_hat - 2 * tk);
  const KlLaunch L = kl_launch(along_rows, lg_rows, k_hat_i, b, rows_b, radix);
  // v1.10: the busiest SM's tile-chunk loads in sequence (memory latency of a small grid; a
  // compute chain nc x values x g fitted to 0 on the v1.8 data and was replaced by it).
  const double wave =
      chain_of(L.grid, 1, L.tiles, dbl(L.nc),
               resident_of(cal, L.values == 4 ? IMD_PERF_KERNEL_KL4 : IMD_PERF_KERNEL_KL8),
               cal.sm_count);
  // v1.20 (§6c.10): s = waves x ceil(tiles / grid) x nc x g, values-free (a step does th x tk = 4096
  // elements whatever the values per thread); filled only for a calibration with kl.chain, so the
  // features of a file without the key are what they were.
  const double chain =
      cal.param[IMD_PERF_CLASS_KL * kP + kKlChainSlot] > 0
          ? chain_of(L.grid, 1, L.tiles, dbl(L.nc) * g,
                     resident_of(cal, L.values == 4 ? IMD_PERF_KERNEL_KL4 : IMD_PERF_KERNEL_KL8),
                     cal.sm_count)
          : 0.0;
  PerfPhase& ph = add_phase(P, phase, IMD_PERF_CLASS_KL, 1, {1, bytes, g * rows * k, l2, chain, wave}, bytes);
  ph.in_bytes = 8 * rows * k;
  // v28 (§6c.1 "DRAM floor"): the re-reads hit L2 for the share h = min(1, L / F), F the bytes of
  // the rows in flight (their operand row and the residues they write), L the L2 that holds data
  // between two reads (warm.l2_bytes, else l2_bytes); the rest come from DRAM again.
  if (cal.dram_stream_bytes_per_s > 0) {
    const int32_t res =
        std::max(resident_of(cal, L.values == 4 ? IMD_PERF_KERNEL_KL4 : IMD_PERF_KERNEL_KL8), 1);
    const double in_flight =
        std::min(dbl(L.tiles), dbl(cal.sm_count) * res) * static_cast<double>(int64_t{1} << L.lg_th);
    const double F = in_flight * k_hat * (8 + g);
    const double Lh = cal.warm_l2_bytes > 0 ? cal.warm_l2_bytes : cal.l2_bytes;
    const double h = F > 0 ? std::min(1.0, Lh / F) : 1.0;
    const double ratio = gathered && cal.dram_gather_ratio > 0 ? cal.dram_gather_ratio : 1.0;
    ph.dram_floor = (bytes + (1 - h) * l2) * ratio;
  }
}

// v16 (DESIGN §6i.5): the HWGEMM phases of a plan with alpha != 0 and k >= 2: K0 (when the
// vectors are built and not resident), per packed operand one HW_PACK phase (S launches), the
// HW_GEMM phase (S x chunks launches; its slot 5 is the call term, no CALL phase). Per slab s of
// K extent len_s the GEMM runs ceil16(len_s) of K (the mainloop's 16-deep K tiles, the pack's
// zero pad). A class whose parameters are all 0, and the GEMM of a calibration without
// hw_family, is a roofline (a lower bound).
bool class_calibrated(const imd_perf_calib_t& cal, int32_t cls) {
  for (int j = 0; j < kP; ++j)
    if (cal.param[cls * kP + j] != 0) return true;
  return false;
}

void hw_phases(const Analysis& an, const ExecPlan& e, bool beta_read, const imd_perf_calib_t& cal,
               PerfPhases* out) {
  PerfPhases& P = *out;
  const HwView& hv = e.hw;
  const bool resident = an.options.vec_mode == IMD_VEC_RESIDENT;
  const bool affine = hv.fully_affine();
  const double b = dbl(e.b), m = dbl(e.m), n = dbl(e.n);
  const int64_t S = e.hw_slabs();
  const int64_t L = S > 1 ? e.hw_slab : e.k;
  const int64_t last = e.k - (S - 1) * L;
  const auto c16 = [](int64_t x) { return (x + 15) / 16 * 16; };
  const double len_sum = dbl(e.k);                                   // sum len_s
  const double hat_sum = dbl(S - 1) * dbl(c16(L)) + dbl(c16(last));  // sum ceil16(len_s)
  P.hw_slab = L, P.hw_slabs = S;
  // The GEMM's own m x n: stage 1 runs C^T (B A^T) for a column-major C; the own kernel does not
  // swap. The tile: the plan's (a device plan), else the shared rule for the calibration's family.
  const bool swap = hw_swaps(hv);
  const double gm = swap ? n : m, gn = swap ? m : n;
  const bool sm90 = cal.hw_family == 90;
  const int32_t tile = e.hw_tile >= 0 ? e.hw_tile
                                      : hw_plan_tile(hv, e.m, e.n, e.b, e.hw_len(), sm90, cal.sm_count);
  P.hw_tile = tile;
  // §6i.7 routing: the plan's (a device plan), else the shared rule (hw_rules.hpp)
  const bool routed = e.hw_tile >= 0 ? e.hw_route
                                     : hw_route_rule(affine, hv.acc[2].row, sm90, tile, e.k, kHwRouteDefault);
  // §6i.7: the narrow last columns, the plan's (a device plan) or the rule's for that tile
  ExecPlan en = e;
  en.hw_narrow = e.hw_tile >= 0 ? e.hw_narrow
                                : sm90 ? hw_plan_narrow(hv, e.m, e.n, e.b, tile, cal.sm_count) : 0;
  const double narrow = dbl(en.hw_narrow);
  const bool pk[2] = {!hv.acc[0].affine, !hv.acc[1].affine};
  // An operand shared by several batches is read from DRAM, and packed, once.
  const double nb[2] = {dbl(hv.batches[0]), dbl(hv.batches[1])};
  const double rows[2] = {m, n};
  if (!affine && !resident) {
    const double V = dbl(e.vec_count);
    add_phase(&P, IMD_PERF_PHASE_K0, IMD_PERF_CLASS_K0, 1,
              {1, 8 * V, grid_chain(cal, IMD_PERF_KERNEL_K0, e.vec_count, 1)}, 8 * V);
  }
  const bool pack_cal = class_calibrated(cal, IMD_PERF_CLASS_HW_PACK);
  double inputs = 0;
  for (int x = 0; x < 2; ++x) {
    const double src = 8 * rows[x] * len_sum * nb[x];  // distinct source bytes
    inputs += src;
    if (!pk[x]) continue;
    // The tiled pack reads the source coalesced; the element-wise one reads along K, a 32-byte
    // sector per 8-byte element when the source's fastest index runs along the rows.
    const bool tiled = hw_pack_tiled(e.pack_along_rows[x], e.pack_radix[x], hv.batches[x],
                                     x == 0 ? e.m : e.n);
    const double sector = (tiled || !e.pack_along_rows[x] ? 1.0 : 4.0) * src;
    const double written = 8 * nb[x] * rows[x] * hat_sum;
    const int32_t kern = tiled ? IMD_PERF_KERNEL_HW_PACK_ROWS : IMD_PERF_KERNEL_HW_PACK;
    double chain = 0;
    const int64_t rb = hv.batches[x] * (x == 0 ? e.m : e.n);
    if (S > 1) chain += dbl(S - 1) * grid_chain(cal, kern, rb * c16(L), 1);
    chain += grid_chain(cal, kern, rb * c16(last), 1);
    PerfPhase& ph = add_phase(&P, x == 0 ? IMD_PERF_PHASE_HW_PACK_A : IMD_PERF_PHASE_HW_PACK_B,
                              IMD_PERF_CLASS_HW_PACK, S, {dbl(S), sector, written, chain},
                              sector + written);
    ph.in_bytes = src;
    ph.roofline = !pack_cal;
  }
  // The GEMM: per slab the padded tiles' flops, the idle SMs of the last round (in flops: a round
  // is one tile per SM, although more blocks fit; its time is one tile's),
  // the DRAM bytes (a packed operand's k-hat buffer, an affine one's source; C written S times
  // and read S - 1 + [beta != 0] times, 32-byte sectors per element when its columns are scattered).
  // Smaller tiles draw more power per flop: time per flop against 128x128 at full rounds (H100,
  // 2048^3 to 8192^3). The time feature only, not the phase's work. Sm80 has one tile. Per launch
  // (the narrow one: 64x64 tiles over the last `narrow` columns) its tiles and its last round.
  constexpr double kTileTime[kHwTileCount] = {1.0, 1.061, 1.172, 1.064, 1.4};  // 128x64: H200, 512 x 4096 x 8192; 32x64: H200, 1792 x 256 x 4096 against 64x64, with five ring buffers
  const double sms = std::max(1, cal.sm_count);
  double flop = 0, idle = 0, flop_time = 0;
  for (const auto& [t, cols] : {std::pair{tile, gn - narrow}, std::pair{int32_t{kHw64x64}, narrow}}) {
    if (cols <= 0) continue;
    const double tm = kHwTiles[t].m, tn = kHwTiles[t].n, tile_flops = 2 * tm * tn;
    const double tiles = b * std::ceil(gm / tm) * std::ceil(cols / tn);
    const double f = tiles * tile_flops * hat_sum;
    flop += f;
    idle += (std::ceil(tiles / sms) * sms - tiles) * tile_flops * hat_sum;
    flop_time += sm90 ? kTileTime[t] * f : f;
  }
  double ab = 0;
  for (int x = 0; x < 2; ++x)
    ab += 8 * nb[x] * rows[x] * (pk[x] ? hat_sum : len_sum);
  // §6i.2 staged C: the GEMM writes PC dense (S times, never read); the copy phase below moves C
  const bool staged = hv.stage > 0;
  const double csec = staged || hv.acc[2].affine || hv.c_pair ? 1.0 : 4.0;  // c_pair: runs along C's fastest index
  const double c_rw = staged ? dbl(S) : dbl(S) + dbl(S - 1) + (beta_read ? 1 : 0);
  const double cbytes = 8 * b * m * n * c_rw * csec;
  const double bytes = ab + cbytes;
  const int64_t own_n = affine ? (hv.acc[2].row ? e.n : e.m) : e.n;
  const int64_t groups = staged ? (e.b + hv.stage - 1) / hv.stage * ((e.m + hv.stage_rows - 1) / hv.stage_rows)
                                : 0;  // a group: one batch chunk x a block of rows
  const int64_t chunks = (staged ? groups : (e.b + 65534) / 65535) *
                         ((own_n - en.hw_narrow + 65535 * 64 - 1) / (65535 * 64) +
                          (en.hw_narrow > 0 ? 1 : 0));
  const bool gemm_cal = class_calibrated(cal, IMD_PERF_CLASS_HW_GEMM) && cal.hw_family != 0;
  PerfPhase& g = add_phase(&P, IMD_PERF_PHASE_HW_GEMM, IMD_PERF_CLASS_HW_GEMM, S * chunks,
                           {dbl(S * chunks), flop_time, idle, bytes, affine && !routed ? 0.0 : flop, 1}, bytes,
                           flop, 3);
  g.in_bytes = (pk[0] ? 0 : 8 * m * len_sum * nb[0]) +
               (pk[1] ? 0 : 8 * n * len_sum * nb[1]) +
               (beta_read ? 8 * b * m * n : 0);
  g.roofline = !gemm_cal;
  if (staged) {
    // the copy (class hw_pack, priced like the tiled pack: it reads PC and writes C in whole
    // sectors): per slab and group one launch; C read S - 1 + [beta != 0] times
    const double c_read = dbl(S - 1) + (beta_read ? 1 : 0);
    const double sector = 8 * b * m * n * (dbl(S) + c_read), written = 8 * b * m * n * dbl(S);
    const double chain = dbl(S) * dbl(groups) *
                         grid_chain(cal, IMD_PERF_KERNEL_HW_PACK_ROWS, hv.stage * hv.stage_rows * e.n, 1);
    PerfPhase& cp = add_phase(&P, IMD_PERF_PHASE_HW_COPY_C, IMD_PERF_CLASS_HW_PACK, S * groups,
                              {dbl(S * groups), sector, written, chain}, sector + written);
    cp.in_bytes = beta_read ? 8 * b * m * n : 0;
    cp.roofline = !pack_cal;
    g.in_bytes -= beta_read ? 8 * b * m * n : 0;  // the copy reads the caller's C, not the GEMM
  }
  P.inputs = inputs + (beta_read ? 8 * b * m * n : 0);
  P.launches = plan_launches(en, false, 0, resident, 0);
}

// Issue 23 (§6c.11): one operand encoded by KL on H100 / H200. The kernel works on blocks of 4096
// values (th rows x tk of k); a partly filled block, and a partly filled wave of blocks, takes as
// long as a full one. So the work is counted in value slots of whole waves: waves x blocks per wave
// x 4096 x nc (nc = blocks per row). Per slot a fixed part and a part per modulus. The middle chunks of
// a row (nc > 2) are read again: at one rate per slot for an operand gathered element by element, at
// another, per byte, for one whose K indices are one run of stride 1 (loaded directly).
void add_kl_sm90(PerfPhases* P, const imd_perf_calib_t& cal, int32_t phase, const ExecPlan& e, int x,
                 double rows, double pad, double g, int32_t lg_rows, int64_t rows_b) {
  const KlLaunch L = kl_launch(e.pack_along_rows[x], lg_rows, e.k_hat, e.b, rows_b, e.pack_radix[x]);
  const int32_t res = std::max(
      resident_of(cal, L.values == 4 ? IMD_PERF_KERNEL_KL4 : IMD_PERF_KERNEL_KL8), 1);
  const int64_t per_wave = int64_t{cal.sm_count} * res;
  const int64_t waves = L.tiles / per_wave + (L.tiles % per_wave != 0);
  const double nc = dbl(L.nc);
  const double slots = dbl(waves) * dbl(per_wave) * static_cast<double>(1 << kPackTileLgElems) * nc;
  // launch_kl's test for the direct loads (contract.cu), less the operand's 16-byte alignment
  const KAffine ka = k_affine_of(e.vec_desc, x);
  const bool direct = !e.pack_along_rows[x] && ka.affine && ka.stride == 1;
  const double reread = slots * std::max(nc - 2, 0.0) / nc;
  const double k = dbl(e.k), bytes = 8 * rows * k + g * pad * dbl(e.k_hat) + 3 * rows;
  add_phase(P, phase, IMD_PERF_CLASS_SM90, 1, {0, 0, slots, slots * g, direct ? 0.0 : reread, direct ? 8 * reread : 0.0},
            bytes)
      .in_bytes = 8 * rows * k;
}

// A split of `total` into parts of `per`: the full parts and the rest (k4_for_each_launch's sizes
// without enumerating them: k_hat may need ~2^45 chunks).
struct SplitPart {
  int64_t size, count;
};
int split_parts(int64_t total, int64_t per, SplitPart out[2]) {
  int n = 0;
  if (total / per > 0) out[n++] = {per, total / per};
  if (total % per != 0) out[n++] = {total % per, 1};
  return n;
}

// Issue 23 (§6c.11): K4 on H100 / H200, launch by launch as gemm_k4.cu decides them: the wgmma
// kernel where k4_wgmma_pick serves the launch, else the mma.sync kernel of configuration cfg (its
// round model, as on the 4090). Up to two phases, both "K4 gemm": one per class. A wgmma launch
// costs waves x (fixed + rate x k); its tiles are 128 x 256 outputs, the rows rounded up to whole
// 2 x 1 clusters (host/k4_tile_order.hpp). wgmma = false: a K4 configuration was asked for.
void add_k4_sm90(PerfPhases* P, const imd_perf_calib_t& cal, const ExecPlan& e, int32_t cfg,
                 bool wgmma) {
  const int32_t sms = cal.sm_count;
  const K4Grid G = k4_grid(e.n_hat, e.k_hat, e.b, production_launch_limits());
  // a pack in the B role is read at its own stride, n rows per block and not n_hat (§6b.4)
  const int64_t batch_a = e.m * e.k_hat, batch_b = ((e.packed & 2) ? e.n : e.n_hat) * e.k_hat;
  const int occ = kK4Tables[IMD_TABLE_SM90].ctas_per_sm[cfg];
  double w = 0, wk = 0, x[kP] = {0, 0, 0, 0, 0, 0};
  double launches[2] = {0, 0}, ops[2] = {0, 0}, bytes[2] = {0, 0};  // [0] wgmma, [1] mma.sync
  SplitPart gs[2], ks[2], zs[2], ns[2];
  const int ng = split_parts(e.N, e.g, gs), nk = split_parts(e.k_hat, G.chunk, ks),
            nn = split_parts(e.n_hat, G.n_per_launch, ns);
  for (int ig = 0; ig < ng; ++ig) {
    const int nz = split_parts(gs[ig].size * e.b, G.max_batch, zs);
    for (int ik = 0; ik < nk; ++ik)
      for (int iz = 0; iz < nz; ++iz)
        for (int in = 0; in < nn; ++in) {
          const int64_t kc = ks[ik].size, zc = zs[iz].size, nc = ns[in].size;
          const double cnt = dbl(gs[ig].count) * dbl(ks[ik].count) * dbl(zs[iz].count) * dbl(ns[in].count);
          const K4WgmmaLaunch L{e.m, nc, kc, zc, e.k_hat, e.n_hat, batch_a, batch_b, e.m * e.n_hat, 0, 0, 0, sms};
          const bool fast = wgmma && k4_wgmma_pick(L, false, IMD_TABLE_SM90).variant >= 0;
          const int q = fast ? 0 : 1;
          const int64_t k64 = (kc + kK4TileK - 1) / kK4TileK * kK4TileK;
          launches[q] += cnt;
          ops[q] += cnt * 2 * dbl(zc) * dbl(e.m) * dbl(nc) * dbl(k64);
          // the operand rows and the W planes, written by every chunk and read by all but the first
          const double plane = dbl(zc) * dbl(e.m) * dbl(nc);
          bytes[q] += cnt * (dbl(zc) * dbl(e.m + nc) * dbl(kc) + 2 * plane) -
                      (ik == 0 ? cnt / dbl(ks[0].count) * plane : 0.0);
          if (fast) {
            const int64_t tm = (e.m + kK4WgmmaTileM - 1) / kK4WgmmaTileM, tn = (nc + kK4WgmmaTileN - 1) / kK4WgmmaTileN;
            const int64_t tiles = (tm + tm % 2) * tn * zc;  // <= INT32_MAX (k4_wgmma_illegal)
            const double waves = cnt * dbl((tiles + sms - 1) / sms);
            w += waves, wk += waves * dbl(kc);
          } else {
            const K4Rounds r = k4_rounds(cfg, e.m, nc, k64, zc, sms, IMD_TABLE_SM90);
            const double full = u128_to_double(r.full), macs = u128_to_double(r.tile_macs);
            x[0] += cnt * (full + (r.rest > 0 ? 1 : 0));
            x[occ] += cnt * full * occ * macs;
            if (r.rest > 0) x[r.rest] += cnt * r.rest * macs;
            if (e.k_hat % kK4RowAlign != 0) x[kK4TailSlot] += cnt * (full * occ + r.rest) * macs;
          }
        }
  }
  if (launches[0] > 0)
    add_phase(P, IMD_PERF_PHASE_K4, IMD_PERF_CLASS_SM90, i64_sat(launches[0]), {w, wk, 0, 0, 0}, bytes[0], ops[0], 1);
  if (launches[1] > 0) {
    // the DRAM term as on the 4090 (a group's operand and plane bytes beyond L2), for a call whose
    // GEMM is all mma.sync; the few launches left over beside wgmma ones have none
    double dram = 0;
    const double chunks = dbl(e.k_hat / G.chunk + (e.k_hat % G.chunk != 0));
    for (int ig = 0; ig < ng && launches[0] == 0; ++ig) {
      const double gb = dbl(gs[ig].size) * dbl(e.b), m = dbl(e.m), nh = dbl(e.n_hat);
      dram += dbl(gs[ig].count) *
              std::max(0.0, gb * (m + nh) * dbl(e.k_hat) + gb * m * nh * (2 * chunks - 1) - cal.l2_bytes);
    }
    add_phase(P, IMD_PERF_PHASE_K4, IMD_PERF_CLASS_K4_128x256 + cfg, i64_sat(launches[1]),
              {x[0], x[1], x[2], x[3], dram, x[kK4TailSlot]}, bytes[1], ops[1], 1);
  }
}

}  // namespace

double perf_log2_T(int N) {
  double t = 0;
  for (int w = c::kMaxLimbs - 1; w >= 0; --w) t = t * 4294967296.0 + c::kTables.T[N][w];
  return std::log2(t);
}

void perf_contract_phases(const Analysis& an, const ExecPlan& e, int32_t flags, int32_t k4,
                          const imd_perf_calib_t& cal, PerfPhases* out) {
  PerfPhases& P = *out;
  P = PerfPhases{};
  if (e.path == Path::kNoop) return;
  const int32_t sms = cal.sm_count;
  const double l2 = cal.l2_bytes;
  const bool resident = an.options.vec_mode == IMD_VEC_RESIDENT;
  const int64_t v = resident ? 0 : 1;
  const double V = static_cast<double>(e.vec_count);
  const double b = static_cast<double>(e.b), m = static_cast<double>(e.m),
               n = static_cast<double>(e.n), k = static_cast<double>(e.k),
               nh = static_cast<double>(e.n_hat), kh = static_cast<double>(e.k_hat);
  const bool beta_read = (flags & IMD_PERF_BETA_NONZERO) != 0;
  const double out_bytes = 8 * b * m * n * (beta_read ? 2 : 1);
  const double c_in = beta_read ? 8 * b * m * n : 0;  // C is an input when beta != 0
  const int64_t bmn = e.b * e.m * e.n;
  const auto k0 = [&] {
    if (!resident)
      add_phase(&P, IMD_PERF_PHASE_K0, IMD_PERF_CLASS_K0, 1,
                {1, 8 * V, grid_chain(cal, IMD_PERF_KERNEL_K0, e.vec_count, 1)}, 8 * V);
  };
  P.footprint = static_cast<double>(an.layout.total) + 8 * b * m * n;
  if ((flags & IMD_PERF_ALPHA_ZERO) || e.k == 0) {  // §3.7: K0 and the beta kernel
    const bool no_vec = e.path == Path::kHwGemm && e.hw.fully_affine();  // v16: no vectors
    if (!no_vec) k0();
    add_phase(&P, IMD_PERF_PHASE_BETA, IMD_PERF_CLASS_BETA, 1,
              {1, out_bytes, grid_chain(cal, IMD_PERF_KERNEL_BETA, bmn, 1)}, out_bytes)
        .in_bytes = c_in;
    P.inputs = c_in;
    P.launches = (no_vec ? 0 : v) + 1;
  } else if (e.path == Path::kHwGemm) {  // v16 (§6i.5)
    hw_phases(an, e, beta_read, cal, &P);
    P.footprint += P.inputs;
    return;  // the call term is the GEMM's slot 5
  } else if (!emulates(e)) {  // DIRECT dispatch (mode DIRECT or K-empty)
    k0();
    const double bytes = 8 * b * (m * k + n * k) + out_bytes, flops = 2 * b * m * n * k;
    add_phase(&P, IMD_PERF_PHASE_DIRECT, IMD_PERF_CLASS_DIRECT, 1,
              {1, bytes, flops, grid_chain(cal, IMD_PERF_KERNEL_DIRECT, bmn, k)}, bytes, flops, 2)
        .in_bytes = 8 * b * (m * k + n * k) + c_in;
    P.inputs = 8 * b * (m * k + n * k) + c_in;
    P.launches = v + 1;
  } else {
    const bool fused = fused_path(e);
    // The calibration names no table set: the reference class's rule (issue 21 klstarve) at the calibration's
    // SM count (klstrided, an sm_90 rule, applies with the sm90 class only). An in-line operand without KF or KL takes K1 +
    // K2/K3: its K1 is folded into its PACK phase below (one launch, two reads of the operand, the second an
    // L2 re-read, sigma and the flag; no chain term yet: a K1 phase of its own waits for the next calibration).
    // Issue 23 (§6c.11): a calibration with the sm90 class describes the H100 / H200 kernels and takes their rules.
    const bool sm90 = has_sm90(cal);
    const int32_t fl = fused_large(e, sm90 ? IMD_TABLE_SM90 : IMD_TABLE_SM89, sms);
    const double N = e.N, g = e.g;  // g in [1, N]
    const double rows[2] = {b * m, b * n}, pad[2] = {b * m, b * nh};
    const bool inl[2] = {!(e.packed & 1), !(e.packed & 2)};
    for (int x = 0; x < 2; ++x)
      if (inl[x]) P.inputs += 8 * rows[x] * k;
    P.inputs += c_in;
    for (int x = 0; x < 2; ++x)  // a packed operand's buffer is part of the footprint
      if (!inl[x]) P.footprint += static_cast<double>(an.packed.layout[x].total);
    if (!fused) k0();
    if (fused) {  // KF: K0 + K1 + group 1's packs of the in-line operands
      double bytes = resident ? 0 : 8 * V, ops = 0, r = 0, in = 0;
      for (int x = 0; x < 2; ++x) {
        if (!inl[x]) continue;
        bytes += 8 * rows[x] * k + g * pad[x] * kh + 3 * rows[x];
        ops += g * rows[x] * k;
        r += rows[x];
        in += 8 * rows[x] * k;
      }
      const double chain = kf_chain(e, cal);
      // v1.15: the chain has no (1 + f) factor; v1.17: slot 4 = the per-element chain (§6c.1)
      add_phase(&P, IMD_PERF_PHASE_KF, IMD_PERF_CLASS_KF, 1,
                {1, bytes, ops, r, kf_elem_chain(e, cal), chain}, bytes)
          .in_bytes = in;
    } else {  // KL per operand of fl (v1.6: every in-line operand without KF; issue 21: less the dropped)
      for (int x = 0; x < 2; ++x)
        if ((fl & (1 << x)) && has_sm90_encode(cal))
          add_kl_sm90(&P, cal, x == 0 ? IMD_PERF_PHASE_KL_A : IMD_PERF_PHASE_KL_B, e, x, rows[x],
                      pad[x], g, -1, x == 0 ? e.m : e.n);
        else if (fl & (1 << x))
          add_kl(&P, cal, x == 0 ? IMD_PERF_PHASE_KL_A : IMD_PERF_PHASE_KL_B, rows[x], pad[x], k,
                 kh, g, e.pack_along_rows[x], e.k_hat, -1, e.b, x == 0 ? e.m : e.n,
                 e.pack_radix[x], kl_gathered(e, x));
    }
    // K2 / K3: the groups of an in-line operand that KF / KL did not pack (groups 2..G):
    // per group one read of the operand and the group's residues (+ the zero-rows launch of B).
    const int64_t G = (e.N + e.g - 1) / e.g;
    // v1.17 (§6c.1): the call's group working set S, the in-line operands plus one group's
    // residues. At most L_hit, an operand's re-reads by its K2 / K3 launches hit L2
    // (cal.pack_l2_hit_bytes; 0: never). A proxy (review 2026-10-06): it leaves out K4's W
    // planes per group and a pre-packed operand's residues; L_hit is fitted on squares.
    // v1.18 (§6c.8): with pack_l2_planes = 1, S also counts one group's W planes (K4's
    // group-bytes rule, the plan's K-chunks); a pre-packed operand's residues are still out.
    const K4Counts kc = plan_k4_counts(e, production_launch_limits());
    double S = 0;
    for (int y = 0; y < 2; ++y)
      if (inl[y]) S += 8 * rows[y] * k + g * pad[y] * kh;
    if (cal.pack_l2_planes > 0) S += g * b * m * nh * (2.0 * static_cast<double>(kc.k_chunks) - 1);
    const bool l2_hit = cal.pack_l2_hit_bytes > 0 && S <= cal.pack_l2_hit_bytes;
    for (int x = 0; x < 2; ++x) {
      if (!inl[x]) continue;
      const bool first_done = fused || (fl & (1 << x));
      const bool k1 = !first_done;  // issue 21: KL dropped for this operand, so K1 runs (folded in)
      const int64_t groups = G - (first_done ? 1 : 0);
      if (groups <= 0) continue;
      const double moduli = first_done ? N - g : N;  // moduli of the packed groups
      const double k1_bytes = k1 ? 16 * rows[x] * k + 3 * rows[x] : 0;
      const double bytes = groups * 8 * rows[x] * k + moduli * pad[x] * kh + k1_bytes;
      const int64_t per = 1 + ((x == 1 && e.n_hat > e.n) ? 1 : 0);
      // v1.10: the chain of each group's k23_pack launch (pack_launch, shared with contract.cu).
      double chain = 0, wave = 0;
      for (int64_t gi = first_done ? 1 : 0; gi < G; ++gi) {
        const int gsize = static_cast<int>(std::min<int64_t>(e.g, e.N - gi * e.g));
        const PackLaunch L = pack_launch(e.pack_along_rows[x], e.b, x == 0 ? e.m : e.n,
                                         e.pack_radix[x], e.k_hat, gsize, sms);
        chain += chain_of(L.grid_x, L.parts, L.tiles, 16.0 * dbl((gsize + L.parts - 1) / L.parts),
                          resident_of(cal, IMD_PERF_KERNEL_PACK), sms);
        // the tile loads of the busiest SM, in sequence (a memory-latency term: a grid of
        // a few blocks per SM cannot hide DRAM latency)
        wave += chain_of(L.grid_x, L.parts, L.tiles, 1.0, resident_of(cal, IMD_PERF_KERNEL_PACK), sms);
      }
      // v1.15: the chain has no (1 + f) factor; v1.17: slot 3 = the bytes that are not L2-hit
      // re-reads (every read after the operand's first in this call, when S <= L_hit; §6c.1)
      // (with K1: its second pass is an L2 re-read, and its first read is the operand's first)
      const double hit = k1 ? dbl(l2_hit ? groups + 1 : 1) * 8 * rows[x] * k
                     : l2_hit ? dbl(groups - (first_done ? 0 : 1)) * 8 * rows[x] * k
                              : 0;
      const int64_t launches = groups * per + (k1 ? 1 : 0);
      PerfPhase& ph = add_phase(&P, x == 0 ? IMD_PERF_PHASE_PACK_A : IMD_PERF_PHASE_PACK_B,
                                IMD_PERF_CLASS_PACK, launches,
                                {static_cast<double>(launches), bytes, moduli * rows[x] * k,
                                 bytes - hit, chain, wave},
                                bytes);
      if (k1) ph.in_bytes = 8 * rows[x] * k;
    }
    // K4: the A3 round model of the configuration, over the groups and the K-chunks.
    const int32_t cfg = k4 >= 0 ? k4 : k4_select(e, sms, sm90 ? IMD_TABLE_SM90 : IMD_TABLE_SM89);
    P.k4_config = cfg;
    if (sm90) {
      add_k4_sm90(&P, cal, e, cfg, k4 < 0);
    } else {  // the body keeps its indentation
    const int64_t chunk = c::kKcPrime;
    const int64_t gsz[2] = {e.g, e.N % e.g}, gcnt[2] = {e.N / e.g, e.N % e.g ? 1 : 0};
    const int64_t last = e.k_hat - (kc.k_chunks - 1) * chunk;
    // The K-chunk kinds: full chunks with aligned / misaligned rows, then the last chunk.
    // The slow K-chunks (mac_ktail): format 1 (v1.8) took a chunk whose length is not a
    // multiple of the 64-wide K tile (CUTLASS's predicated residue tile); format 2 (v1.10,
    // NOTES-B2 §6) one whose rows are misaligned, by the rule "k_hat and the chunk offset
    // c * K_c' are multiples of 32". The measured mechanism (DESIGN v1.13 §4b, NOTES-K4ALIGN):
    // CUTLASS loads a chunk's residue tile (kc mod 64) first, so row r's main-loop loads sit at
    // phase (r k_hat + chunk end) mod 64. Since v1.13 K_c' = 131008 = 0 mod 64: every chunk
    // end is 0 mod 64 or k_hat, the c * K_c' term is always 0 mod 32, and the format-2 rule
    // reduces to "slow iff k_hat mod 32 != 0", which is exact for the phase classes 16 / 48
    // (class 32, +3 % to +19 % measured, is not a separate term). v1.13 stage 2 (§4b.6): an
    // A = 64 plan (AUTO: k > 96) has k_hat = 0 mod 64 and is never slow; only A = 16 plans
    // (k <= 96, or forced by the test hook) can be. Calibration format 2 is unchanged; theta was
    // refit after stage 2 (2026-10-06, NOTES-B2 §8): the A = 16-forced calibration cases at
    // k > 96 (--k-align 16) keep the slow term determined.
    const int64_t nfull = kc.k_chunks - 1;
    bool last_slow;
    int64_t full_slow;
    if (cal.format == 1) {
      full_slow = chunk % kK4TileK != 0 ? nfull : 0;
      last_slow = last % kK4TileK != 0;
    } else if (e.k_hat % kK4RowAlign != 0) {
      full_slow = nfull, last_slow = true;
    } else {
      const auto misaligned = [&](int64_t c) { return (c * chunk) % kK4RowAlign != 0; };
      full_slow = 0;
      for (int64_t c = 0; c < nfull; ++c) full_slow += misaligned(c) ? 1 : 0;
      last_slow = misaligned(nfull);
    }
    // v1.13 §4b.6: the MMA work of a chunk is ceil(kc)_64 (CUTLASS runs its residue tile as a
    // full zero-filled 64-wide tile), whatever A: the same for A = 16 and A = 64 plans. Only the
    // byte terms use the padded k_hat.
    const auto mma_k = [](int64_t len) { return (len + kK4TileK - 1) / kK4TileK * kK4TileK; };
    const int64_t ksz[3] = {mma_k(chunk), mma_k(chunk), mma_k(last)},
                  kcnt[3] = {nfull - full_slow, full_slow, 1};
    const bool kslow[3] = {false, true, last_slow};
    double x[kP] = {0, 0, 0, 0, 0, 0};
    const int occ = kK4Configs[cfg].ctas_per_sm;
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 3; ++j) {
        if (gcnt[i] == 0 || kcnt[j] == 0) continue;
        const K4Rounds r = k4_rounds(cfg, e.m, e.n_hat, ksz[j], gsz[i] * e.b, sms);
        const double cnt = static_cast<double>(gcnt[i]) * static_cast<double>(kcnt[j]);
        const double full = u128_to_double(r.full), macs = u128_to_double(r.tile_macs);
        x[0] += cnt * (full + (r.rest > 0 ? 1 : 0));
        x[occ] += cnt * full * occ * macs;
        if (r.rest > 0) x[r.rest] += cnt * r.rest * macs;
        // A slow chunk's MACs again, at their extra cost (mac_ktail).
        if (kslow[j]) x[kK4TailSlot] += cnt * (full * occ + r.rest) * macs;
      }
    const double k4_bytes = N * b * (m + nh) * kh + N * b * m * nh * (2.0 * kc.k_chunks - 1);
    // The DRAM term: per group, its operand residues (just written by the packs) and its W
    // planes stay in L2 while they fit; the bytes beyond L2 stream from DRAM.
    double dram = 0;
    for (int i = 0; i < 2; ++i) {
      const double gi = static_cast<double>(gsz[i]);
      const double group = gi * b * (m + nh) * kh + gi * b * m * nh * (2.0 * kc.k_chunks - 1);
      dram += static_cast<double>(gcnt[i]) * std::max(0.0, group - l2);
    }
    const double k4_ops = 2 * N * b * m * nh * static_cast<double>(nfull * ksz[0] + ksz[2]);
    add_phase(&P, IMD_PERF_PHASE_K4, IMD_PERF_CLASS_K4_128x256 + cfg, kc.launches,
              {x[0], x[1], x[2], x[3], dram, x[kK4TailSlot]}, k4_bytes, k4_ops, 1);
    }
    // K5: the N planes, sigma / tau and the flags read, C written (and read if beta != 0);
    // v1.10: the chain of its launch (k5_launch, shared with contract.cu).
    const double k5_bytes = N * b * m * nh + 3 * b * (m + n) + out_bytes;
    const double limbs = N * c::kTables.L32[e.N];
    const K5Launch L5 = k5_launch(e.k5_batch_fast, e.b, e.m, e.n, sms);
    const int32_t k5k = k5_kernel(e.N, L5.variant);
    const double k5_chain =
        L5.variant == 3
            ? chain_of(L5.grid, 1, L5.work, 4 * limbs, resident_of(cal, k5k), sms)
            : chain_of(L5.grid, 1, (L5.work + kLaunchThreads - 1) / kLaunchThreads,
                       L5.elems * limbs, resident_of(cal, k5k), sms);
    // v1.10: the W plane bytes beyond the (effective) L2 that K4 left them in come from DRAM
    // (K5 at 8192^2, N = 8: 1.07 GB at 0.93 TB/s; the byte term alone, fitted on mostly
    // L2-resident planes, was 24 % low there).
    const double k5_dram = std::max(0.0, N * b * m * nh - l2);
    PerfPhase& k5p = add_phase(&P, IMD_PERF_PHASE_K5, IMD_PERF_CLASS_K5, 1,
                               {1, k5_bytes, limbs * b * m * n, k5_chain, k5_dram}, k5_bytes);
    k5p.in_bytes = c_in;
    // v28 (§6c.1 "DRAM floor"): every byte but the planes K4 left in L2 crosses DRAM
    if (cal.dram_stream_bytes_per_s > 0) k5p.dram_floor = k5_bytes - (N * b * m * nh - k5_dram);
    P.launches = plan_launches(e, fused, fl, resident, kc.launches);
  }
  P.footprint += P.inputs;  // F = I + workspace (+ packed buffers) + the output
  // The fitted per-launch coefficient corrects for launches that have a phase of their own (it can
  // be negative). k5_nan (§6b.12) has none, so it is not counted here.
  // An alpha = 0 call returns after K0 and the beta kernel, before K5 and k5_nan.
  const bool nan_launch = !(flags & IMD_PERF_ALPHA_ZERO) && e.k != 0 && emulates(e) && e.packed != 0;
  const int64_t own_phase = P.launches - (nan_launch ? 1 : 0);
  add_phase(&P, IMD_PERF_PHASE_CALL, IMD_PERF_CLASS_CALL, 0,
            {1, static_cast<double>(own_phase)}, 0);
}

namespace {

// The 16-byte words from the end of the last residue plane to the end of the pack.
int64_t pack_tail_words(const PackLowered& pl) {
  const uint64_t planes_end = pl.layout.offset[kPackRes] +
                              static_cast<uint64_t>(pl.N) * static_cast<uint64_t>(pl.b * pl.r * pl.k_hat);
  return static_cast<int64_t>((pl.layout.total - planes_end) / 16);
}

// The prep launch, KL and the call term of v's rows. v: a whole pack, or PieceLowered::view. zeros,
// zero_words: the bytes and 16-byte words the prep launch zeros (0 for a piece: begin did it).
void pack_rows_phases(const PackLowered& v, double zeros, int64_t zero_words,
                      const imd_perf_calib_t& cal, PerfPhases* out) {
  PerfPhases& P = *out;
  ExecPlan e;
  pack_exec(v, &e);
  const double b = dbl(v.b), r = dbl(v.r), k = dbl(v.k), kh = dbl(v.k_hat), N = v.N;
  const double prep = 8 * (r + k + b) + zeros;
  // kp_prep's grid (contract.cu launch_kp_prep): max(vec entries, the tail's 16-byte words).
  const int64_t work = std::max<int64_t>(e.vec_count, zero_words);
  add_phase(&P, IMD_PERF_PHASE_PACK_PREP, IMD_PERF_CLASS_K0, 1,
            {1, prep, grid_chain(cal, IMD_PERF_KERNEL_PACK_PREP, work, 1)}, prep);
  const int32_t lg_rows = pack_kl_lg_rows_for(e.pack_along_rows[0], v.k_hat);
  if (has_sm90_encode(cal))
    add_kl_sm90(&P, cal, IMD_PERF_PHASE_PACK_KL, e, 0, b * r, b * r, N, lg_rows, v.r);
  else add_kl(&P, cal, IMD_PERF_PHASE_PACK_KL, b * r, b * r, k, kh, N, e.pack_along_rows[0], v.k_hat,
         lg_rows, v.b, v.r, e.pack_radix[0], kl_gathered(e, 0));
  P.launches = 2;
  P.inputs = 8 * b * r * k;
  P.footprint = P.inputs + zeros + 3 * b * r + N * b * r * kh + static_cast<double>(v.ws_bytes);
  add_phase(&P, IMD_PERF_PHASE_CALL, IMD_PERF_CLASS_CALL, 0, {1, 2}, 0);
}

}  // namespace

void perf_pack_phases(const PackLowered& pl, const imd_perf_calib_t& cal, PerfPhases* out) {
  *out = PerfPhases{};
  if (pl.layout.total == 0) return;
  const double rows = dbl(pl.b) * dbl(pl.r);
  // every byte KL does not write (gaps, tail)
  const double zeros = static_cast<double>(pl.layout.total) - 3 * rows - pl.N * rows * dbl(pl.k_hat);
  pack_rows_phases(pl, zeros, pack_tail_words(pl), cal, out);
}

void perf_pack_begin_phases(const PackLowered& pl, const imd_perf_calib_t& cal, PerfPhases* out) {
  PerfPhases& P = *out;
  P = PerfPhases{};
  if (pl.layout.total == 0) return;
  const double rows = dbl(pl.b) * dbl(pl.r);
  // one flag byte per row, the gaps and the tail: everything but sigma and the planes
  const double bytes = static_cast<double>(pl.layout.total) - 2 * rows - pl.N * rows * dbl(pl.k_hat);
  // kp_begin's grid (contract.cu enqueue_pack_begin). It has no calibration row; kp_prep's occupancy
  // stands in (256 threads and little state in both).
  const int64_t flag_words = static_cast<int64_t>((pl.layout.offset[kPackRes] - pl.layout.offset[kPackFlag]) / 16);
  const int64_t work = std::max<int64_t>({flag_words, pack_tail_words(pl), 1});
  add_phase(&P, IMD_PERF_PHASE_PACK_PREP, IMD_PERF_CLASS_K0, 1,
            {1, bytes, grid_chain(cal, IMD_PERF_KERNEL_PACK_PREP, work, 1)}, bytes);
  P.launches = 1;
  P.footprint = bytes;
  add_phase(&P, IMD_PERF_PHASE_CALL, IMD_PERF_CLASS_CALL, 0, {1, 1}, 0);
}

void perf_pack_piece_phases(const PieceLowered& pc, const imd_perf_calib_t& cal, PerfPhases* out) {
  *out = PerfPhases{};
  if (pc.rows > 0) pack_rows_phases(pc.view, 0, 0, cal, out);
}

// ---- host API 27 (DESIGN §6c.13): imd_contract_to_pack ---------------------------------------

namespace {

// K6's resident reader rows per SM (R = kK6RowsPerSm x sm_count): one 256-thread block per row, 4
// blocks per SM on the Shift load (contract.cu kK6MinBlocks, its launch bound; 54 to 60 registers
// on sm_89 and sm_90). A heuristic for the Word and Byte loads, whose occupancy the calibration does
// not hold (no kernel rows for K6).
constexpr int64_t kK6RowsPerSm = 4;

// Does the calibration have every rate a phase needs (all > 0)?
bool to_pack_has(const imd_perf_calib_t& cal, std::initializer_list<int> keys) {
  for (const int i : keys)
    if (!(cal.to_pack[i] > 0)) return false;
  return true;
}

// K6's per-element rate a (ns) and the share h of its second read of W that hits L2 (§6c.13): BYTE
// a = k6_byte, no L2 term (h = 0); WORD / SHIFT a = k6_hit + (1 - h) (k6_word or k6_shift - k6_hit),
// h = min(1, l2_bytes / F) with F = min(rows, R) k N the W bytes of the rows in flight. The rates are
// N 8's. For N <= 6 (K6S) with k6_small, that a and k6_block are scaled by `small`, which makes a K6S's
// own rate from DRAM, N k6_small; that the L2 hit scales alike is an assumption. No k6_small, or BYTE
// (K6S not measured there): N 8's.
struct K6Rate {
  double a = 0, h = 0, small = 1;
};
K6Rate k6_rate(const imd_perf_calib_t& cal, int32_t load, double rows, double k, double N) {
  K6Rate r;
  const double R = static_cast<double>(kK6RowsPerSm * cal.sm_count);
  if (load == IMD_OUTPUT_PACK_LOAD_BYTE) {
    r.a = cal.to_pack[IMD_PERF_TO_PACK_K6_BYTE];
    return r;
  }
  const double F = std::min(rows, R) * k * N;
  r.h = F > 0 ? std::min(1.0, cal.l2_bytes / F) : 1.0;
  const double dram = cal.to_pack[load == IMD_OUTPUT_PACK_LOAD_WORD ? IMD_PERF_TO_PACK_K6_WORD
                                                                    : IMD_PERF_TO_PACK_K6_SHIFT];
  const double hit = cal.to_pack[IMD_PERF_TO_PACK_K6_HIT];
  r.a = hit + (1 - r.h) * (dram - hit);
  const double small = cal.to_pack[IMD_PERF_TO_PACK_K6_SMALL];
  if (N <= kToPackSmallMaxModuli && small > 0 && dram > 0) r.small = N * small / dram;
  r.a *= r.small;
  return r;
}

// The time of a to_pack phase (ns) from its features (the header's IMD_PERF_CLASS_TO_PACK): no
// clock term (K6 is DRAM-bound, K6P and K6X are launches and rows).
double to_pack_ns(const imd_perf_calib_t& cal, const PerfPhase& p) {
  const double* t = cal.to_pack;
  switch (p.phase) {
    case IMD_PERF_PHASE_K6P:
      return t[IMD_PERF_TO_PACK_K6P_LAUNCH] * p.x[0] + t[IMD_PERF_TO_PACK_K6P_ROW] * p.x[1] +
             t[IMD_PERF_TO_PACK_K6P_ELEM] * p.x[2];
    case IMD_PERF_PHASE_K6: {
      // rows x the p-norm of the row floor and the row's elements, against one wave of blocks per
      // ceil(rows / R), each a single block over its row (the few-rows term; x[3] is the waves, times
      // K6S's share of k6_block for N <= 6)
      const double rows = p.x[0], k = p.x[1], pp = t[IMD_PERF_TO_PACK_K6_P];
      const double row = std::pow(std::pow(t[IMD_PERF_TO_PACK_K6_ROW], pp) + std::pow(p.x[5] * k, pp), 1 / pp);
      return std::max(rows * row, p.x[3] * k * t[IMD_PERF_TO_PACK_K6_BLOCK]);
    }
    case IMD_PERF_PHASE_K6X:
      return t[IMD_PERF_TO_PACK_K6X_LAUNCH] * p.x[0] + t[IMD_PERF_TO_PACK_K6X_ROW] * p.x[1];
    default:
      return 0;
  }
}

}  // namespace

void perf_to_pack_phases(const ExecPlan& e, const PackLowered& pl, int32_t load, uint64_t ws_bytes,
                         uint64_t writer_ws_bytes, const imd_perf_calib_t& cal, PerfPhases* out) {
  PerfPhases& P = *out;
  if (P.n == 0) return;  // an empty output: no phases
  // Drop K5 and the call term (the last two phases of an emulated call with alpha 1, beta 0).
  int32_t n = 0;
  for (int32_t i = 0; i < P.n; ++i)
    if (P.ph[i].phase != IMD_PERF_PHASE_K5 && P.ph[i].phase != IMD_PERF_PHASE_CALL) P.ph[n++] = P.ph[i];
  for (int32_t i = n; i < P.n; ++i) P.ph[i] = PerfPhase{};  // add_phase fills only the given x
  P.n = n;
  const double rows = dbl(pl.b) * dbl(pl.r), k = dbl(pl.k), N = pl.N, E = rows * k;
  // K6P: the pack's bytes of no row (gaps, tail, K padding), the vectors tv (24 bytes per row and
  // k-bar), the group records tg (16 per group of 4 k-bar) and the marks tm (a byte per row).
  const double zeros = static_cast<double>(pl.layout.total) - 3 * rows - N * rows * k;
  const double k6p_bytes = zeros + 24 * (rows + k) + 16 * std::ceil(k / 4) + rows;
  PerfPhase& a = add_phase(&P, IMD_PERF_PHASE_K6P, IMD_PERF_CLASS_TO_PACK, 1, {1, rows, E}, k6p_bytes);
  a.roofline = !to_pack_has(cal, {IMD_PERF_TO_PACK_K6P_LAUNCH, IMD_PERF_TO_PACK_K6P_ROW,
                                  IMD_PERF_TO_PACK_K6P_ELEM});
  // K6: reads W twice (the second time from L2 for the share h), writes the row's N planes, sigma and
  // the flag. The load's rate: BYTE needs k6_byte; WORD and SHIFT their DRAM rate and k6_hit.
  const K6Rate r = k6_rate(cal, load, rows, k, N);
  const double waves = std::ceil(rows / static_cast<double>(kK6RowsPerSm * cal.sm_count));
  const double k6_bytes = N * E * (3 - r.h) + 3 * rows;
  PerfPhase& b = add_phase(&P, IMD_PERF_PHASE_K6, IMD_PERF_CLASS_TO_PACK, 1,
                           {rows, k, r.h, waves * r.small, static_cast<double>(load), r.a}, k6_bytes);
  b.roofline = load == IMD_OUTPUT_PACK_LOAD_BYTE
                   ? !to_pack_has(cal, {IMD_PERF_TO_PACK_K6_ROW, IMD_PERF_TO_PACK_K6_P,
                                        IMD_PERF_TO_PACK_K6_BLOCK, IMD_PERF_TO_PACK_K6_BYTE})
                   : !to_pack_has(cal, {IMD_PERF_TO_PACK_K6_ROW, IMD_PERF_TO_PACK_K6_P,
                                        IMD_PERF_TO_PACK_K6_BLOCK, IMD_PERF_TO_PACK_K6_HIT,
                                        load == IMD_OUTPUT_PACK_LOAD_WORD ? IMD_PERF_TO_PACK_K6_WORD
                                                                          : IMD_PERF_TO_PACK_K6_SHIFT});
  // K6X: reads the marks; no row marked (the marked rows' cost is not predicted, §6c.13).
  PerfPhase& x = add_phase(&P, IMD_PERF_PHASE_K6X, IMD_PERF_CLASS_TO_PACK, 1, {1, rows}, rows);
  x.roofline = !to_pack_has(cal, {IMD_PERF_TO_PACK_K6X_LAUNCH, IMD_PERF_TO_PACK_K6X_ROW});
  // Launches: the writer's with K5 (and k5_nan) replaced by K6P, K6, K6X; every one has a phase.
  P.launches = P.launches - 1 - (e.packed != 0 ? 1 : 0) + 3;
  // Footprint: the to_pack workspace and the pack in place of the writer's workspace and C.
  P.footprint += static_cast<double>(ws_bytes) - static_cast<double>(writer_ws_bytes) +
                 static_cast<double>(pl.layout.total) - 8 * dbl(e.b) * dbl(e.m) * dbl(e.n);
  add_phase(&P, IMD_PERF_PHASE_CALL, IMD_PERF_CLASS_CALL, 0, {1, static_cast<double>(P.launches)}, 0);
}

namespace {
double phase_seconds_linear(const imd_perf_calib_t& cal, const PerfPhase& p, double scale);
}  // namespace

// v28 (§6c.1 "DRAM floor"): a K5 or KL phase takes at least its DRAM bytes at the stream rate.
double perf_phase_seconds(const imd_perf_calib_t& cal, const PerfPhase& p, double scale) {
  const double t = phase_seconds_linear(cal, p, scale);
  if (p.dram_floor > 0 && cal.dram_stream_bytes_per_s > 0 && !p.roofline &&
      (p.cls == IMD_PERF_CLASS_K5 || p.cls == IMD_PERF_CLASS_KL))
    return std::max(t, p.dram_floor / cal.dram_stream_bytes_per_s);
  return t;
}

namespace {
double phase_seconds_linear(const imd_perf_calib_t& cal, const PerfPhase& p, double scale) {
  if (p.cls == IMD_PERF_CLASS_TO_PACK) {  // v27 (§6c.13): no param slots, no clock term
    if (!p.roofline) return to_pack_ns(cal, p) * 1e-9;
    // uncalibrated: the DRAM bound plus the direct.launch term per launch, as the v16 roofline
    return p.bytes / cal.peak_dram_bytes_per_s +
           cal.param[IMD_PERF_CLASS_DIRECT * kP] * 1e-9 * dbl(p.launches);
  }
  const double* th = cal.param + p.cls * kP;
  if (p.cls == IMD_PERF_CLASS_SM90) {  // host API 17 (§6c.11): no clock term
    double ns = 0;
    for (int j = 0; j < kSm90Params; ++j) ns += th[j] * p.x[j];
    ns += cal.param[kKlL2Byte] * p.x[kSm90DirectBytes];
    return ns * 1e-9;
  }
  const bool* cb = kClockBound[p.cls];
  if (p.roofline) {  // v16 (§6i.5): an uncalibrated class, a lower bound
    const double peak = p.peak == 3 && cal.peak_fp64_tc_flops_per_s > 0
                            ? cal.peak_fp64_tc_flops_per_s
                            : cal.peak_fp64_flops_per_s;
    const double launch = cal.param[IMD_PERF_CLASS_DIRECT * kP] * 1e-9 * dbl(p.launches);
    return std::max(p.bytes / cal.peak_dram_bytes_per_s, p.ops > 0 ? p.ops / peak * scale : 0.0) +
           launch;
  }
  if (p.cls == IMD_PERF_CLASS_HW_GEMM) {
    // v16 (§6i.5): launch + call + max(the clock-bound flop terms, the DRAM term).
    return (th[0] * p.x[0] + th[5] * p.x[5] +
            std::max((th[1] * p.x[1] + th[2] * p.x[2] + th[4] * p.x[4]) * scale, th[3] * p.x[3])) *
           1e-9;
  }
  if (p.cls >= IMD_PERF_CLASS_K4_128x256 && p.cls <= IMD_PERF_CLASS_K4_64x64) {
    // K4: a roofline, max(the A3 round model, the DRAM term).
    double rounds = 0;
    for (int j = 0; j < kP; ++j)
      if (j != kK4ByteSlot) rounds += th[j] * p.x[j];
    return std::max(rounds * scale, th[kK4ByteSlot] * p.x[kK4ByteSlot]) * 1e-9;
  }
  if (p.cls == IMD_PERF_CLASS_KL && th[kKlChainSlot] > 0) {
    // v1.20 (§6c.10): the byte arm against the chain arm (a work/span bound); the rest as below.
    double ns = 0, nsc = 0;
    for (int j = 0; j < kP; ++j)
      if (j != 1 && j != kKlChainSlot) (cb[j] ? nsc : ns) += th[j] * p.x[j];
    return (ns + nsc * scale + std::max(th[1] * p.x[1], th[kKlChainSlot] * p.x[kKlChainSlot] * scale)) *
           1e-9;
  }
  double ns = 0, nsc = 0;
  for (int j = 0; j < kP; ++j) (cb[j] ? nsc : ns) += th[j] * p.x[j];
  return (ns + nsc * scale) * 1e-9;
}

// ---- calibration text -----------------------------------------------------------------------

std::string_view trim(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
  return s;
}

// A number, optionally followed by whitespace and a '#' comment. With `rest` non-null, the text
// after the number (trimmed) is returned there instead of being required empty.
bool parse_number(std::string_view v, double* out, std::string_view* rest_out = nullptr) {
  const char* first = v.data();
  const char* last = v.data() + v.size();
  if (first != last && *first == '+') ++first;
  const auto res = std::from_chars(first, last, *out, std::chars_format::general);
  if (res.ec != std::errc() || !std::isfinite(*out)) return false;
  const std::string_view rest = trim(std::string_view(res.ptr, static_cast<size_t>(last - res.ptr)));
  if (rest_out != nullptr) {
    // a number must end at a blank (or the end)
    if (!rest.empty() && res.ptr != last && *res.ptr != ' ' && *res.ptr != '\t') return false;
    *rest_out = rest;
    return true;
  }
  return rest.empty() || rest.front() == '#';
}

// `n` numbers separated by blanks (then the end or a comment).
bool parse_numbers(std::string_view v, double* out, int n) {
  for (int i = 0; i < n; ++i) {
    std::string_view rest;
    if (!parse_number(v, &out[i], &rest)) return false;
    v = rest;
  }
  return v.empty() || v.front() == '#';
}

bool parse_int(std::string_view v, int64_t* out) {
  double d = 0;
  if (!parse_number(v, &d) || d != std::floor(d) || std::fabs(d) > 1e15) return false;
  *out = static_cast<int64_t>(d);
  return true;
}

struct StrField {
  const char* key;
  char* dst;
  size_t cap;
};

bool finite_nonneg(double v) { return std::isfinite(v) && v >= 0; }

// Host API 30 (§6c.12): the kernel set's number for a compute capability.
// The number follows the table set imd_device_select gives the card (the kernels a set runs);
// -1 below 8.0. A new table set needs its own number.
int32_t table_set(int32_t cc_major, int32_t cc_minor) {
  imd_device_class_t d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d, d.cc_major = cc_major, d.cc_minor = cc_minor, d.sm_count = 1;
  imd_device_selection_t sel;
  std::memset(&sel, 0, sizeof sel);
  sel.struct_size = sizeof sel;
  if (cc_major < 0 || cc_minor < 0 || imd_device_select(&d, &sel) != IMD_STATUS_SUCCESS ||
      sel.match == IMD_MATCH_UNSUPPORTED || sel.table_id < 0 || sel.table_id >= IMD_TABLE_COUNT)
    return -1;
  return sel.table_id;
}
int32_t kernels_id(int32_t cc_major, int32_t cc_minor) {
  static_assert(IMD_TABLE_COUNT == 2, "a new table set needs its own kernel number (DESIGN §6c.12)");
  constexpr int32_t kIds[IMD_TABLE_COUNT] = {IMD_PERF_KERNELS, IMD_PERF_SM90_KERNELS};
  const int32_t t = table_set(cc_major, cc_minor);
  return t < 0 ? 0 : kIds[t];
}
// v30 (§6c.12): a table that records its kernel set describes the kernels of that set: the sm90
// class exactly when the set is IMD_TABLE_SM90, with the same number in sm90.kernels. The encode form
// alone (host API 29) only for a card outside that set that runs its instruction-sequence kernels (B200).
bool user_keys_consistent(const imd_perf_calib_t& c) {
  if (c.kernels == 0) return true;
  const int32_t t = table_set(c.cc_major, c.cc_minor);
  if (t < 0 || has_sm90(c) != (t == IMD_TABLE_SM90)) return false;
  if (has_sm90_encode(c) && !has_sm90(c) && seq_default_for(c.cc_major, c.cc_minor) != seq_default_for(9, 0))
    return false;
  return !has_sm90(c) || c.sm90_kernels == c.kernels;
}

bool calib_valid(const imd_perf_calib_t& c) {
  if ((c.format != 1 && c.format != 2) || c.sm_count < 1) return false;
  for (const double pk : {c.peak_dram_bytes_per_s, c.peak_int8_ops_per_s, c.peak_fp64_flops_per_s,
                          c.l2_bytes})
    if (!(pk > 0) || !std::isfinite(pk)) return false;
  for (int cl = 0; cl < IMD_PERF_CLASS_COUNT; ++cl)
    for (int j = 0; j < kP; ++j) {
      const double v = c.param[cl * kP + j];
      if (!std::isfinite(v) || (cl != IMD_PERF_CLASS_CALL && v < 0)) return false;
    }
  if (!(c.param[kKlDropIdx] >= 0 && c.param[kKlDropIdx] <= 1)) return false;  // v1.19, NaN too
  for (int j = 0; j < kSm90Params; ++j)  // host API 17
    if (!finite_nonneg(c.param[kSm90 + j])) return false;
  // host API 29: wave_k > 0 (the H100 / H200 GEMM), or wave = wave_k = 0 (the encode form only)
  if (any_sm90(c) && !(c.format == 2 && c.param[kSm90 + kSm90Slot] > 0 &&
                       (c.param[kSm90 + kSm90WaveK] > 0 ||
                        (c.param[kSm90 + kSm90WaveK] == 0 && c.param[kSm90 + kSm90Wave] == 0)) &&
                       c.sm90_kernels >= 0 && c.sm90_kernels <= kSm90KernelsMax))
    return false;
  if (c.format == 1) return c.param[kKlDropIdx] == 0;  // the v7 fields are migrated (resolve_calib)
  for (int k = 0; k < IMD_PERF_KERNEL_COUNT; ++k) {
    const imd_perf_kernel_t& q = c.kernel[k];
    if (q.resident < 1 || q.regs < 0 || q.smem_bytes < 0 || q.threads < 0) return false;
  }
  for (const double v : {c.clock_eff_mhz, c.clock_min_mhz, c.power_cap_w, c.power_idle_w,
                         c.energy_tc_pj, c.energy_alu_pj, c.energy_byte_pj, c.energy_byte_f_pj,
                         c.energy_gamma,
                         c.warm_l2_bytes, c.warm_l2byte_ns, c.tie_ratio, c.pack_l2_hit_bytes,
                         c.clock_boost_mhz, c.power_act_w, c.power_act_gap_us, c.energy_dram_pj,
                         c.warm_call_ns, c.warm_clean_byte_ns, c.dram_stream_bytes_per_s,
                         c.dram_gather_ratio})
    if (!finite_nonneg(v)) return false;
  if (c.dram_gather_ratio != 0 && !(c.dram_gather_ratio >= 1)) return false;  // v28
  if (c.pack_l2_planes != 0 && c.pack_l2_planes != 1) return false;  // v1.18
  if (!finite_nonneg(c.peak_fp64_tc_flops_per_s)) return false;     // v16
  if (!finite_nonneg(c.l2_physical_bytes)) return false;            // v30 (§6c.14)
  if (c.hw_family != 0 && c.hw_family != 80 && c.hw_family != 90) return false;
  if (c.reserved16 != 0) return false;
  // v30 (§6c.12): cc and kernels both or neither; NUL-terminated strings; a known source
  if ((c.kernels != 0) != (c.cc_major != 0) || c.kernels < 0 || c.kernels > kKernelsMax ||
      c.cc_major < 0 || c.cc_major > 99 || c.cc_minor < 0 || c.cc_minor > 9 ||
      (c.cc_major == 0 && c.cc_minor != 0) || c.source < 0 || c.source > IMD_PERF_SOURCE_DEFAULT)
    return false;
  if (memchr(c.library, '\0', sizeof c.library) == nullptr ||
      memchr(c.scope, '\0', sizeof c.scope) == nullptr || !user_keys_consistent(c))
    return false;
  // the parser's grammar (so format then parse gives the struct back): scope a word, library
  // without the blanks the parser trims
  if (std::strpbrk(c.scope, " \t#=\n\r") != nullptr) return false;
  if (const size_t ll = std::strlen(c.library);
      ll > 0 && (c.library[0] == ' ' || c.library[0] == '\t' || c.library[ll - 1] == ' ' ||
                 c.library[ll - 1] == '\t'))
    return false;
  if (c.clock_boost_mhz > 0 && !(c.clock_boost_mhz >= c.clock_eff_mhz)) return false;
  if (c.power_cap_w > 0 && !(c.clock_eff_mhz > 0 && c.clock_min_mhz > 0 &&
                             c.clock_min_mhz <= c.clock_eff_mhz))
    return false;
  if (!(c.tie_ratio >= 1 && c.tie_ratio <= 1.25)) return false;
  const auto band_ok = [](const double* b) {
    return std::isfinite(b[0]) && std::isfinite(b[1]) && b[0] > 0 && b[0] <= b[1];
  };
  for (const auto& b : c.band_call)
    if (!band_ok(b)) return false;
  for (int cl = 0; cl < IMD_PERF_CLASS_COUNT; ++cl)
    if (!band_ok(c.band_class[cl])) return false;
  if (has_sm90_encode(c) && !band_ok(c.band_class[IMD_PERF_CLASS_SM90])) return false;
  for (int i = 0; i < IMD_PERF_TO_PACK_CAPACITY; ++i) {  // host API 27: 0 = absent
    const double v = c.to_pack[i];
    if (!finite_nonneg(v) || (i >= IMD_PERF_TO_PACK_COUNT && v != 0)) return false;
    if (i == IMD_PERF_TO_PACK_K6_P && v != 0 && !(v >= 1 && v <= kToPackPMax)) return false;
  }
  return true;
}

// v1.10 format-2 scalar keys (DESIGN §6c.2).
struct ScalarKey {
  const char* key;
  double imd_perf_calib_t::*field;
};
constexpr ScalarKey kScalarKeys[] = {
    {"power.clock_eff_mhz", &imd_perf_calib_t::clock_eff_mhz},
    {"power.clock_min_mhz", &imd_perf_calib_t::clock_min_mhz},
    {"power.cap_w", &imd_perf_calib_t::power_cap_w},
    {"power.idle_w", &imd_perf_calib_t::power_idle_w},
    {"power.tc_pj", &imd_perf_calib_t::energy_tc_pj},
    {"power.alu_pj", &imd_perf_calib_t::energy_alu_pj},
    {"power.byte_pj", &imd_perf_calib_t::energy_byte_pj},
    {"power.gamma", &imd_perf_calib_t::energy_gamma},
    {"warm.l2_bytes", &imd_perf_calib_t::warm_l2_bytes},
    {"warm.l2byte", &imd_perf_calib_t::warm_l2byte_ns},
    {"rank.tie_ratio", &imd_perf_calib_t::tie_ratio}};
constexpr int kScalarKeyCount = sizeof kScalarKeys / sizeof kScalarKeys[0];
const char* const kBandCallKeys[3] = {"band.call_small", "band.call_mid", "band.call_large"};
// The optional format-2 scalar keys (absent = 0; written only when non-zero, right after the
// required key `after`, so the text of a calibration without them is unchanged). v1.15 (host
// API 11, DESIGN §6c.7): power.byte_f_pj. v1.17 (API 12, §6c.1): warm.pack_l2_bytes, L_hit of
// the PACK hit rule (0: no hits). v1.18 (API 13, §6c.8): the busy power, its launch gap, the
// DRAM energy, the boost clock, the PACK set's planes flag (0 or 1), the per-call REPEAT saving
// and the clean-L2 credit.
struct OptKey {
  const char* key;
  double imd_perf_calib_t::*field;
  double imd_perf_calib_t::*after;
};
constexpr OptKey kOptKeys[] = {
    {"power.byte_f_pj", &imd_perf_calib_t::energy_byte_f_pj, &imd_perf_calib_t::energy_byte_pj},
    {"warm.pack_l2_bytes", &imd_perf_calib_t::pack_l2_hit_bytes, &imd_perf_calib_t::warm_l2byte_ns},
    {"power.act_w", &imd_perf_calib_t::power_act_w, &imd_perf_calib_t::energy_gamma},
    {"power.act_gap_us", &imd_perf_calib_t::power_act_gap_us, &imd_perf_calib_t::energy_gamma},
    {"power.dram_pj", &imd_perf_calib_t::energy_dram_pj, &imd_perf_calib_t::energy_gamma},
    {"power.clock_boost_mhz", &imd_perf_calib_t::clock_boost_mhz, &imd_perf_calib_t::energy_gamma},
    {"warm.pack_l2_planes", &imd_perf_calib_t::pack_l2_planes, &imd_perf_calib_t::warm_l2byte_ns},
    {"warm.call_ns", &imd_perf_calib_t::warm_call_ns, &imd_perf_calib_t::warm_l2byte_ns},
    {"warm.clean_byte", &imd_perf_calib_t::warm_clean_byte_ns, &imd_perf_calib_t::warm_l2byte_ns},
    // v28 (§6c.1 "DRAM floor"): the read + write stream rate and the gathered KL operand's ratio
    {"dram.stream_bytes_per_s", &imd_perf_calib_t::dram_stream_bytes_per_s, &imd_perf_calib_t::warm_l2_bytes},
    {"dram.gather_ratio", &imd_perf_calib_t::dram_gather_ratio, &imd_perf_calib_t::warm_l2_bytes}};
constexpr int kOptKeyCount = sizeof kOptKeys / sizeof kOptKeys[0];

// A v7..v10-sized caller has no energy_byte_f_pj: the folded view (DESIGN §6c.2), the
// unscaled form with the total byte energy. A degraded, unvalidated view (never fitted, not an
// API-10 library's prediction); only the calibration functions fold, the predictors do not.
void fold_byte_f(imd_perf_calib_t* cal, uint32_t struct_size) {
  if (struct_size >= kCalibV7Size && struct_size < kCalibV11Size) {
    cal->energy_byte_pj += cal->energy_byte_f_pj;
    cal->energy_byte_f_pj = 0;
  }
}

// v1.17 review (DESIGN §6c.3): a v7..v11-sized struct has no pack_l2_hit_bytes. The predictors
// and imd_perf_calib_format read it as warm_l2_bytes when pack.dram > 0 (exact for a v1.17-style
// file whose two L2 sizes are equal; v1.18 review: the v1.18 shipped file has L_w 67.9 MB, L_hit
// 83 MB and S with planes, so its v7..v11 view is degraded: pass NULL) and as 0 otherwise (every
// file before v1.17 is unchanged, its text gains no key).
void v11_pack_l2(imd_perf_calib_t* cal, uint32_t struct_size) {
  if (struct_size >= kCalibV7Size && struct_size < kCalibV12Size && cal->format == 2)
    cal->pack_l2_hit_bytes =
        cal->param[IMD_PERF_CLASS_PACK * kP + 3] > 0 ? cal->warm_l2_bytes : 0;
}

// A rejected calibration (host API 10, DESIGN §6c.3): the line (0: none), the reason
// (IMD_PERF_CALIB_ERR_*), the key and a message. reason 0 = no error.
struct CalibErr {
  int32_t line = 0;
  int32_t reason = IMD_PERF_CALIB_OK;
  std::string key;
  std::string message;
};

// Text as it may be shown in a message: at most `cap` bytes, non-printable bytes as '?'.
std::string printable(std::string_view k, size_t cap = 63) {
  std::string s(k.substr(0, cap));
  for (char& ch : s)
    if (static_cast<unsigned char>(ch) < 0x20 || static_cast<unsigned char>(ch) > 0x7e) ch = '?';
  return s;
}

imd_status_t calib_fail(CalibErr* e, int32_t line, int32_t reason, std::string_view key,
                        const std::string& detail) {
  if (e != nullptr) {
    e->line = line;
    e->reason = reason;
    e->key = printable(key);
    std::string m;
    if (line > 0) m = "line " + std::to_string(line) + ": ";
    if (!e->key.empty()) m += e->key + ": ";
    e->message = m + detail;
  }
  return IMD_STATUS_INVALID_VALUE;
}

imd_status_t parse_calib(std::string_view text, imd_perf_calib_t* out, CalibErr* err) {
  imd_perf_calib_t r;
  std::memset(&r, 0, sizeof r);
  r.struct_size = sizeof r;
  // Seen keys: 0 format, 1 gpu, 2 sm_count, 3..5 peaks, 6..9 strings, 10 l2_bytes, then the
  // params, then (format 2) the kernels, the scalar keys and the bands.
  constexpr int kFixed = 11;
  constexpr int kKernelSlot = kFixed + IMD_PERF_PARAM_CAPACITY;
  constexpr int kScalarSlot = kKernelSlot + IMD_PERF_KERNEL_COUNT;
  constexpr int kBandSlot = kScalarSlot + kScalarKeyCount;  // 3 call bands, then the classes
  constexpr int kOptSlot = kBandSlot + 3 + IMD_PERF_CLASS_COUNT;  // the optional keys (kOptKeys)
  constexpr int kRetiredSlot = kOptSlot + kOptKeyCount;           // the retired op_eps keys
  constexpr int kHwSlot = kRetiredSlot + kRetiredKeyCount;  // v16: peak_fp64_tc, hw_family
  constexpr int kSm90BandSlot = kHwSlot + 2;  // band.sm90, sm90.kernels
  constexpr int kToPackSlot = kSm90BandSlot + 2;  // host API 27: to_pack.*
  constexpr int kUserSlot = kToPackSlot + IMD_PERF_TO_PACK_COUNT;  // v30: cc, kernels, library, scope
  constexpr int kL2PhysSlot = kUserSlot + 4;  // v30 (§6c.14): l2_physical_bytes
  constexpr int kSeen = kL2PhysSlot + 1;
  int32_t seen[kSeen] = {};   // the line of each key seen (0: not seen)
  int32_t first_v2_line = 0;  // the first line of a format-2-only key
  std::string first_v2_key;
  StrField strs[5] = {{"gpu", r.gpu, sizeof r.gpu},
                      {"date", r.date, sizeof r.date},
                      {"version", r.version, sizeof r.version},
                      {"clocks", r.clocks, sizeof r.clocks},
                      {"notes", r.notes, sizeof r.notes}};
  const int str_seen[5] = {1, 6, 7, 8, 9};
  // The canonical key of a slot (MISSING_KEY names it).
  const auto slot_key = [&](int slot) -> std::string {
    static const char* const kFixedKeys[kFixed] = {
        "format", "gpu", "sm_count", "peak_dram_bytes_per_s", "peak_int8_ops_per_s",
        "peak_fp64_flops_per_s", "date", "version", "clocks", "notes", "l2_bytes"};
    if (slot < kFixed) return kFixedKeys[slot];
    if (slot >= kFixed + kSm90 && slot < kFixed + kSm90 + kSm90Params)
      return std::string(kSm90Prefix) + "." + kSm90Names[slot - kFixed - kSm90];
    if (slot == kSm90BandSlot) return kSm90BandKey;
    if (slot == kSm90BandSlot + 1) return kSm90KernelsKey;
    if (slot == kL2PhysSlot) return "l2_physical_bytes";
    if (slot >= kUserSlot) return kUserKeys[slot - kUserSlot];
    if (slot < kKernelSlot) {
      const int cl = (slot - kFixed) / kP, j = (slot - kFixed) % kP;
      return std::string(kClassNames[cl]) + "." + kParamNames[cl][j];
    }
    if (slot < kScalarSlot) return std::string("kernel.") + kernel_name(slot - kKernelSlot);
    if (slot < kBandSlot) return kScalarKeys[slot - kScalarSlot].key;
    if (slot >= kHwSlot) return slot == kHwSlot ? "peak_fp64_tc_flops_per_s" : "hw_family";
    if (slot >= kRetiredSlot) return kRetiredKeys[slot - kRetiredSlot];
    if (slot >= kOptSlot) return kOptKeys[slot - kOptSlot].key;
    const int b = slot - kBandSlot;
    return b < 3 ? std::string(kBandCallKeys[b]) : std::string("band.") + kClassNames[b - 3];
  };
  int32_t line = 0;
  size_t pos = 0;
  while (pos <= text.size()) {
    size_t eol = text.find('\n', pos);
    if (eol == std::string_view::npos) eol = text.size();
    const std::string_view raw = text.substr(pos, eol - pos);
    pos = eol + 1;
    ++line;
    const std::string_view s = trim(raw);
    if (s.empty() || s.front() == '#') {
      if (eol == text.size()) break;
      continue;
    }
    const size_t eq = s.find('=');
    if (eq == std::string_view::npos)
      return calib_fail(err, line, IMD_PERF_CALIB_ERR_SYNTAX, "",
                        "'" + printable(s, 40) + "' is not 'key = value', a '#' comment or blank");
    const std::string_view key = trim(s.substr(0, eq)), val = trim(s.substr(eq + 1));
    const auto bad = [&](const char* want) {
      return calib_fail(err, line, IMD_PERF_CALIB_ERR_VALUE, key,
                        "invalid value '" + printable(val, 40) + "' (want " + want + ")");
    };
    int slot = -1;
    bool v2 = false;
    if (key == "format") {
      int64_t f = 0;
      if (!parse_int(val, &f) || (f != 1 && f != 2)) return bad("1 or 2");
      r.format = static_cast<int32_t>(f), slot = 0;
    } else if (key == "sm_count") {
      int64_t s2 = 0;
      if (!parse_int(val, &s2) || s2 < 1 || s2 > 1000000) return bad("an integer in [1, 1000000]");
      r.sm_count = static_cast<int32_t>(s2), slot = 2;
    } else if (key == "peak_dram_bytes_per_s" || key == "peak_int8_ops_per_s" ||
               key == "peak_fp64_flops_per_s" || key == "l2_bytes") {
      double d = 0;
      if (!parse_number(val, &d) || !(d > 0)) return bad("a finite number > 0");
      if (key == "peak_dram_bytes_per_s") r.peak_dram_bytes_per_s = d, slot = 3;
      else if (key == "peak_int8_ops_per_s") r.peak_int8_ops_per_s = d, slot = 4;
      else if (key == "peak_fp64_flops_per_s") r.peak_fp64_flops_per_s = d, slot = 5;
      else r.l2_bytes = d, slot = 10;
    } else if (key == "peak_fp64_tc_flops_per_s") {  // v16 (§6i.5), format 2, optional
      double d = 0;
      if (!parse_number(val, &d) || d < 0) return bad("a finite number >= 0");
      r.peak_fp64_tc_flops_per_s = d, slot = kHwSlot, v2 = true;
    } else if (key == "l2_physical_bytes") {  // v30 (§6c.14), format 2, optional
      double d = 0;
      if (!parse_number(val, &d) || d < 0) return bad("a finite number >= 0");
      r.l2_physical_bytes = d, slot = kL2PhysSlot, v2 = true;
    } else if (key == "hw_family") {
      int64_t f = 0;
      if (!parse_int(val, &f) || (f != 0 && f != 80 && f != 90)) return bad("0, 80 or 90");
      r.hw_family = static_cast<int32_t>(f), slot = kHwSlot + 1, v2 = true;
    } else if (key == "cc") {  // v30 (§6c.12): "major.minor"
      const size_t dot = val.find('.');
      int64_t mj = 0, mn = 0;
      if (dot == std::string_view::npos || !parse_int(val.substr(0, dot), &mj) ||
          !parse_int(val.substr(dot + 1), &mn) || mj < 1 || mj > 99 || mn < 0 || mn > 9)
        return bad("'major.minor', major in [1, 99], minor in [0, 9]");
      r.cc_major = static_cast<int32_t>(mj), r.cc_minor = static_cast<int32_t>(mn);
      slot = kUserSlot, v2 = true;
    } else if (key == "kernels") {
      int64_t v = 0;
      if (!parse_int(val, &v) || v < 1 || v > kKernelsMax) return bad("an integer in [1, 1000000]");
      r.kernels = static_cast<int32_t>(v), slot = kUserSlot + 1, v2 = true;
    } else if (key == "library" || key == "scope") {
      const bool lib = key == "library";
      char* dst = lib ? r.library : r.scope;
      const size_t cap = lib ? sizeof r.library : sizeof r.scope;
      // scope: a token ("full"; other scopes are kept and skipped by the lookup, §6c.12)
      if (!lib && (val.empty() || val.find_first_of(" \t#=") != std::string_view::npos))
        return bad("a word such as full");
      if (val.empty()) return bad("a commit, not empty");
      if (val.size() >= cap)
        return calib_fail(err, line, IMD_PERF_CALIB_ERR_TOO_LONG, key,
                          "value is " + std::to_string(val.size()) +
                              " bytes, the field holds " + std::to_string(cap - 1));
      std::memcpy(dst, val.data(), val.size());
      dst[val.size()] = '\0';
      slot = kUserSlot + (lib ? 2 : 3), v2 = true;
    } else if (key.substr(0, 7) == "kernel.") {
      const std::string_view nm = key.substr(7);
      for (int k = 0; k < IMD_PERF_KERNEL_COUNT && slot < 0; ++k) {
        if (nm != kernel_name(k)) continue;
        double d[4];
        bool ok = parse_numbers(val, d, 4) && d[0] >= 1;
        for (int i = 0; ok && i < 4; ++i)
          ok = d[i] == std::floor(d[i]) && d[i] >= 0 && d[i] <= 1e9;
        if (!ok) return bad("4 integers 'resident regs smem threads' <= 1e9, resident >= 1");
        r.kernel[k] = {static_cast<int32_t>(d[0]), static_cast<int32_t>(d[1]),
                       static_cast<int32_t>(d[2]), static_cast<int32_t>(d[3])};
        slot = kKernelSlot + k, v2 = true;
      }
    } else if (key.substr(0, 5) == "band.") {
      double d[2];
      int idx = -1;
      for (int i = 0; i < 3 && idx < 0; ++i)
        if (key == kBandCallKeys[i]) idx = i;
      for (int cl = 0; cl < IMD_PERF_CLASS_COUNT && idx < 0; ++cl)
        if (key.substr(5) == kClassNames[cl]) idx = 3 + cl;
      if (idx >= 0) {
        if (!parse_numbers(val, d, 2) || !(d[0] > 0) || !(d[0] <= d[1]))
          return bad("two numbers 'lo hi', 0 < lo <= hi");
        double* dst = idx < 3 ? r.band_call[idx] : r.band_class[idx - 3];
        dst[0] = d[0], dst[1] = d[1];
        slot = kBandSlot + idx, v2 = true;
      }
      if (key == kSm90BandKey) {
        double* dst = r.band_class[IMD_PERF_CLASS_SM90];
        if (!parse_numbers(val, d, 2) || !(d[0] > 0) || !(d[0] <= d[1]))
          return bad("two numbers 'lo hi', 0 < lo <= hi");
        dst[0] = d[0], dst[1] = d[1];
        slot = kSm90BandSlot, v2 = true;
      }
    } else {
      for (int i = 0; i < kOptKeyCount && slot < 0; ++i)
        if (key == kOptKeys[i].key) {
          double d = 0;
          if (kOptKeys[i].field == &imd_perf_calib_t::pack_l2_planes) {
            if (!parse_number(val, &d) || (d != 0 && d != 1)) return bad("0 or 1");
          } else if (kOptKeys[i].field == &imd_perf_calib_t::dram_gather_ratio) {  // v28
            if (!parse_number(val, &d) || (d != 0 && !(d >= 1))) return bad("0 or a number >= 1");
          } else if (!parse_number(val, &d) || d < 0) {
            return bad("a finite number >= 0");
          }
          r.*(kOptKeys[i].field) = d;
          slot = kOptSlot + i, v2 = true;
        }
      if (slot < 0 && key == kKlDropKey) {  // v1.19 (§6c.9): stored in param[kKlDropIdx]
        double d = 0;
        if (!parse_number(val, &d) || !(d >= 0 && d <= 1)) return bad("a number in [0, 1]");
        r.param[kKlDropIdx] = d;
        slot = kFixed + kKlDropIdx, v2 = true;
      }
      if (slot < 0 && key == kSm90KernelsKey) {  // host API 17 (§6c.11)
        int64_t v = 0;
        if (!parse_int(val, &v) || v < 0 || v > kSm90KernelsMax) return bad("an integer in [0, 1000000]");
        r.sm90_kernels = static_cast<int32_t>(v);
        slot = kSm90BandSlot + 1, v2 = true;
      }
      for (int i = 0; i < IMD_PERF_TO_PACK_COUNT && slot < 0; ++i)  // host API 27 (§6c.13)
        if (key.substr(0, 8) == kToPackPrefix && key.substr(8) == kToPackNames[i]) {
          double d = 0;
          if (i == IMD_PERF_TO_PACK_K6_P) {
            if (!parse_number(val, &d) || !(d >= 1 && d <= kToPackPMax)) return bad("a number in [1, 64]");
          } else if (!parse_number(val, &d) || !(d > 0)) {
            return bad("a finite number > 0");
          }
          r.to_pack[i] = d;
          slot = kToPackSlot + i, v2 = true;
        }
      for (int j = 0; j < kSm90Params && slot < 0; ++j)
        if (key.substr(0, 5) == "sm90." && key.substr(5) == kSm90Names[j]) {
          const bool positive = j == kSm90Slot;  // host API 29: wave_k may be 0 (calib_valid)
          double d = 0;
          if (!parse_number(val, &d) || d < 0 || (positive && d == 0))
            return bad(positive ? "a finite number > 0" : "a finite number >= 0");
          r.param[kSm90 + j] = d;
          slot = kFixed + kSm90 + j, v2 = true;
        }
      for (int i = 0; i < kRetiredKeyCount && slot < 0; ++i)
        if (key == kRetiredKeys[i]) {  // v1.17: accepted in formats 1 and 2, discarded
          double d = 0;
          if (!parse_number(val, &d) || d < 0) return bad("a finite number >= 0");
          slot = kRetiredSlot + i;
        }
      for (int i = 0; i < kScalarKeyCount && slot < 0; ++i)
        if (key == kScalarKeys[i].key) {
          double d = 0;
          if (!parse_number(val, &d) || d < 0) return bad("a finite number >= 0");
          r.*(kScalarKeys[i].field) = d;
          slot = kScalarSlot + i, v2 = true;
        }
      for (int i = 0; i < 5 && slot < 0; ++i)
        if (key == strs[i].key) {
          if (val.size() >= strs[i].cap)
            return calib_fail(err, line, IMD_PERF_CALIB_ERR_TOO_LONG, key,
                              "value is " + std::to_string(val.size()) +
                                  " bytes, the field holds " + std::to_string(strs[i].cap - 1));
          std::memcpy(strs[i].dst, val.data(), val.size());
          strs[i].dst[val.size()] = '\0';
          slot = str_seen[i];
        }
      const size_t dot = key.find('.');
      if (slot < 0 && dot != std::string_view::npos) {
        const std::string_view cls = key.substr(0, dot), feat = key.substr(dot + 1);
        for (int cl = 0; cl < IMD_PERF_CLASS_COUNT && slot < 0; ++cl) {
          if (cls != kClassNames[cl]) continue;
          for (int j = 0; j < kP; ++j)
            if (kParamNames[cl][j] != nullptr && feat == kParamNames[cl][j]) {
              double d = 0;
              if (!parse_number(val, &d) || (cl != IMD_PERF_CLASS_CALL && d < 0))
                return bad(cl == IMD_PERF_CLASS_CALL ? "a finite number" : "a finite number >= 0");
              r.param[cl * kP + j] = d;
              slot = kFixed + cl * kP + j;
              v2 = kFormat2Param[cl][j];
            }
        }
      }
    }
    if (slot < 0) return calib_fail(err, line, IMD_PERF_CALIB_ERR_UNKNOWN_KEY, key, "unknown key");
    if (seen[slot] != 0)
      return calib_fail(err, line, IMD_PERF_CALIB_ERR_REPEATED_KEY, key,
                        "repeated key (first on line " + std::to_string(seen[slot]) + ")");
    seen[slot] = line;
    if (v2 && first_v2_line == 0) first_v2_line = line, first_v2_key = std::string(key);
    if (eol == text.size()) break;
  }
  // Required: format, gpu, sm_count, the peaks and every parameter of the format but the
  // optional kf.elem / pack.dram (v1.17); format 2
  // also every kernel, scalar and band key. A format-2 key in a format-1 file is rejected.
  const auto missing = [&](int slot) {
    return calib_fail(err, 0, IMD_PERF_CALIB_ERR_MISSING_KEY, slot_key(slot), "missing key");
  };
  for (const int i : {0, 1, 2, 3, 4, 5, 10})
    if (seen[i] == 0) return missing(i);
  const bool f2 = r.format == 2;
  if (!f2 && first_v2_line != 0)
    return calib_fail(err, first_v2_line, IMD_PERF_CALIB_ERR_FORMAT2_KEY, first_v2_key,
                      "a format-2 key in a format-1 calibration");
  for (int cl = 0; cl < IMD_PERF_CLASS_COUNT; ++cl)
    for (int j = 0; j < kP; ++j)
      if (kParamNames[cl][j] != nullptr && (f2 || !kFormat2Param[cl][j]) &&
          !optional_param(cl, j) && seen[kFixed + cl * kP + j] == 0)
        return missing(kFixed + cl * kP + j);
  if (f2) {
    for (int i = kKernelSlot; i < kOptSlot; ++i) {  // the keys from kOptSlot on are optional
      const bool hw = (i >= kKernelSlot + IMD_PERF_KERNEL_HW_PACK && i < kScalarSlot) ||
                      i >= kBandSlot + 3 + IMD_PERF_CLASS_HW_PACK;  // v16: optional
      if (seen[i] == 0 && !hw) return missing(i);
    }
    if (r.power_cap_w > 0 && !(r.clock_eff_mhz > 0 && r.clock_min_mhz > 0 &&
                               r.clock_min_mhz <= r.clock_eff_mhz))
      return calib_fail(err, 0, IMD_PERF_CALIB_ERR_INCONSISTENT, "power.clock_min_mhz",
                        "power.cap_w > 0 needs 0 < power.clock_min_mhz <= power.clock_eff_mhz");
    if (!(r.tie_ratio >= 1 && r.tie_ratio <= 1.25))
      return calib_fail(err, 0, IMD_PERF_CALIB_ERR_INCONSISTENT, "rank.tie_ratio",
                        "must be in [1, 1.25]");
    if (r.clock_boost_mhz > 0 && !(r.clock_boost_mhz >= r.clock_eff_mhz))  // v1.18
      return calib_fail(err, 0, IMD_PERF_CALIB_ERR_INCONSISTENT, "power.clock_boost_mhz",
                        "must be 0 or >= power.clock_eff_mhz");
    for (int k = IMD_PERF_KERNEL_COUNT; k < IMD_PERF_KERNEL_CAPACITY; ++k) r.kernel[k] = {};
    // v30 (§6c.12): cc and kernels, both or neither (a kernel number means nothing without its set)
    if ((seen[kUserSlot] != 0) != (seen[kUserSlot + 1] != 0))
      return missing(seen[kUserSlot] != 0 ? kUserSlot + 1 : kUserSlot);
    // host API 17 (§6c.11): the sm90 keys, all or none
    int sm90_keys = 0;
    for (int j = 0; j < kSm90Params; ++j) sm90_keys += seen[kFixed + kSm90 + j] != 0;
    for (int i = 0; i < 2; ++i) sm90_keys += seen[kSm90BandSlot + i] != 0;
    if (sm90_keys != 0) {
      for (int j = 0; j < kSm90Params; ++j)
        if (seen[kFixed + kSm90 + j] == 0) return missing(kFixed + kSm90 + j);
      for (int i = 0; i < 2; ++i)
        if (seen[kSm90BandSlot + i] == 0) return missing(kSm90BandSlot + i);
      // host API 29: no wgmma GEMM (wave_k = 0, the encode form alone) means no GEMM rate at all
      if (r.param[kSm90 + kSm90WaveK] == 0 && r.param[kSm90 + kSm90Wave] != 0)
        return calib_fail(err, 0, IMD_PERF_CALIB_ERR_INCONSISTENT, "sm90.wave_k",
                          "0 (the encode form alone) only with sm90.wave = 0");
      // a version-6 struct cannot hold the class's band or occupancy, and its format-1 view has no
      // encode or GEMM rates for these kernels
      if (out->struct_size < kCalibV7Size)
        return calib_fail(err, 0, IMD_PERF_CALIB_ERR_ARGUMENT, "",
                          "a calibration with the sm90 class needs a version-7 imd_perf_calib_t");
    }
    for (int cl = IMD_PERF_CLASS_COUNT; cl < IMD_PERF_CLASS_CAPACITY; ++cl)
      if (cl != IMD_PERF_CLASS_SM90 || sm90_keys == 0)
        r.band_class[cl][0] = r.band_class[cl][1] = 1;
    hw_defaults(&r);
    if (!user_keys_consistent(r))  // v30 (§6c.12)
      return calib_fail(err, seen[kUserSlot + 1], IMD_PERF_CALIB_ERR_INCONSISTENT, "kernels",
                        "a table for compute capability 9.0 needs the sm90 class with sm90.kernels "
                        "equal to kernels; any other card's table must not have it (10.0 may have "
                        "its encode form alone)");
  } else {
    migrate_v7_fields(&r);
  }
  // A caller compiled against version 6 has no room for the v7 fields: it gets a true
  // format-1 view (the format-2 parameters zeroed): a degraded model (DESIGN §6c.3).
  if (out->struct_size < kCalibV7Size) to_format1_params(&r);
  fold_byte_f(&r, out->struct_size);  // v7..v10 caller (API 11)
  r.struct_size = out->struct_size;
  std::memcpy(out, &r, std::min<size_t>(out->struct_size, sizeof r));
  if (err != nullptr) *err = CalibErr{};
  return IMD_STATUS_SUCCESS;
}

void append_number(std::string* s, double v) {
  char buf[64];
  const auto res = std::to_chars(buf, buf + sizeof buf, v);  // shortest round-trip form
  s->append(buf, res.ptr);
}

std::string format_calib(const imd_perf_calib_t& c) {
  const bool f2 = c.format == 2;
  std::string s;
  s += f2 ? "# immerdink performance-model calibration (docs/DESIGN.md §6c.2), format 2.\n"
          : "# immerdink performance-model calibration (docs/DESIGN.md §6c.2), format 1.\n";
  s += "# Parameters: <class>.<feature> = ns per feature unit (§6c.1).\n";
  s += f2 ? "format = 2\n" : "format = 1\n";
  const auto str = [&](const char* key, const char* v, size_t cap) {
    s += key;
    s += " = ";
    s.append(v, strnlen(v, cap));
    s += '\n';
  };
  str("gpu", c.gpu, sizeof c.gpu);
  s += "sm_count = " + std::to_string(c.sm_count) + "\n";
  str("date", c.date, sizeof c.date);
  str("version", c.version, sizeof c.version);
  str("clocks", c.clocks, sizeof c.clocks);
  str("notes", c.notes, sizeof c.notes);
  const std::pair<const char*, double> peaks[4] = {
      {"peak_dram_bytes_per_s", c.peak_dram_bytes_per_s},
      {"peak_int8_ops_per_s", c.peak_int8_ops_per_s},
      {"peak_fp64_flops_per_s", c.peak_fp64_flops_per_s},
      {"l2_bytes", c.l2_bytes}};
  for (const auto& [k, v] : peaks) {
    s += k;
    s += " = ";
    append_number(&s, v);
    s += '\n';
  }
  if (f2 && c.peak_fp64_tc_flops_per_s != 0) {  // v16: only when set (old texts unchanged)
    s += "peak_fp64_tc_flops_per_s = ";
    append_number(&s, c.peak_fp64_tc_flops_per_s);
    s += '\n';
  }
  if (f2 && c.hw_family != 0) s += "hw_family = " + std::to_string(c.hw_family) + "\n";
  if (f2 && c.kernels != 0) {  // v30 (§6c.12): only when set (old texts unchanged)
    s += "cc = " + std::to_string(c.cc_major) + "." + std::to_string(c.cc_minor) + "\n";
    s += "kernels = " + std::to_string(c.kernels) + "\n";
  }
  if (f2 && c.library[0] != '\0') str("library", c.library, sizeof c.library);
  if (f2 && c.scope[0] != '\0') str("scope", c.scope, sizeof c.scope);
  if (f2 && c.l2_physical_bytes != 0) {  // v30 (§6c.14): only when set
    s += "l2_physical_bytes = ";
    append_number(&s, c.l2_physical_bytes);
    s += '\n';
  }
  for (int cl = 0; cl < IMD_PERF_CLASS_COUNT; ++cl)
    for (int j = 0; j < kP; ++j) {
      if (kParamNames[cl][j] == nullptr || (!f2 && kFormat2Param[cl][j])) continue;
      if (optional_param(cl, j) && c.param[cl * kP + j] == 0) continue;  // v1.17: elem, dram
      s += kClassNames[cl];
      s += '.';
      s += kParamNames[cl][j];
      s += " = ";
      append_number(&s, c.param[cl * kP + j]);
      s += '\n';
    }
  if (!f2) return s;
  if (has_sm90_encode(c)) {  // host API 17 (§6c.11); 29: also the encode form alone
    s += "# H100 / H200 kernels (§6c.11): GEMM per wave and per wave and k; encode per value slot,\n"
         "# per slot and modulus, and per slot read again; kernels = the kernel set measured.\n";
    for (int j = 0; j < kSm90Params; ++j) {
      s += std::string(kSm90Prefix) + "." + kSm90Names[j] + " = ";
      append_number(&s, c.param[kSm90 + j]);
      s += '\n';
    }
    s += std::string(kSm90KernelsKey) + " = " + std::to_string(c.sm90_kernels) + "\n";
  }
  s += "# Occupancy (§6c.1): kernel.<name> = CTAs per SM, registers per thread, shared memory\n"
       "# bytes per CTA, threads per CTA (measured: imd_bench --methods occupancy).\n";
  for (int k = 0; k < IMD_PERF_KERNEL_COUNT; ++k) {
    const imd_perf_kernel_t& q = c.kernel[k];
    if (k >= IMD_PERF_KERNEL_HW_PACK) {  // v16: only a row that differs from the built-in one
      const imd_perf_kernel_t d = builtin_kernel(k);
      if (q.resident == d.resident && q.regs == d.regs && q.smem_bytes == d.smem_bytes &&
          q.threads == d.threads)
        continue;
    }
    s += "kernel.";
    s += kernel_name(k);
    s += " = " + std::to_string(q.resident) + " " + std::to_string(q.regs) + " " +
         std::to_string(q.smem_bytes) + " " + std::to_string(q.threads) + "\n";
  }
  s += "# Clock / power model and cache state (§6c.1).\n";
  for (const ScalarKey& sk : kScalarKeys) {
    s += sk.key;
    s += " = ";
    append_number(&s, c.*(sk.field));
    s += '\n';
    // v1.15 / v1.17 / v1.18: the optional keys after their anchor, only when non-zero (the
    // text of a calibration without them is unchanged)
    for (const OptKey& ok : kOptKeys) {
      if (ok.after != sk.field || c.*(ok.field) == 0) continue;
      s += ok.key;
      s += " = ";
      append_number(&s, c.*(ok.field));
      s += '\n';
    }
    if (sk.field == &imd_perf_calib_t::warm_l2byte_ns && c.param[kKlDropIdx] != 0) {  // v1.19
      s += kKlDropKey;
      s += " = ";
      append_number(&s, c.param[kKlDropIdx]);
      s += '\n';
    }
  }
  s += "# Prediction bands (§6c.1): lo hi quantiles of measured / predicted on the hold-out set\n"
       "# (bench/perf_validate.py: the narrowest pair with 80 % cross-validated coverage).\n";
  const auto band = [&](const std::string& key, const double* b) {
    s += key + " = ";
    append_number(&s, b[0]);
    s += ' ';
    append_number(&s, b[1]);
    s += '\n';
  };
  for (int i = 0; i < 3; ++i) band(kBandCallKeys[i], c.band_call[i]);
  for (int cl = 0; cl < IMD_PERF_CLASS_COUNT; ++cl) {
    if (cl >= IMD_PERF_CLASS_HW_PACK && c.band_class[cl][0] == 1 && c.band_class[cl][1] == 1)
      continue;  // v16: an absent HW band
    band(std::string("band.") + kClassNames[cl], c.band_class[cl]);
  }
  if (has_sm90_encode(c)) band(kSm90BandKey, c.band_class[IMD_PERF_CLASS_SM90]);
  if (any_to_pack(c)) {  // host API 27 (§6c.13): only the keys present
    s += "# imd_contract_to_pack (§6c.13): K6P, K6 and K6X in ns per call, row or element.\n";
    for (int i = 0; i < IMD_PERF_TO_PACK_COUNT; ++i) {
      if (c.to_pack[i] == 0) continue;
      s += std::string(kToPackPrefix) + kToPackNames[i] + " = ";
      append_number(&s, c.to_pack[i]);
      s += '\n';
    }
  }
  return s;
}

// The shipped calibration, parsed once (C++11 thread-safe initialization of a function-local
// static; immutable afterwards, so the model keeps no mutable state), with its parse error
// (host API 10: kept, so imd_perf_calib_default_ex can say why; CMake and host_c_api / host_perf
// make a failure unreachable in a correct build). A NULL calibration pointer anywhere means
// this one, at its full (v7) size: the recommended way to use it.
struct Shipped {
  imd_perf_calib_t cal;
  CalibErr err;  // reason OK, or why the embedded text did not parse (cal.format = 0)
};
Shipped parse_shipped(std::string_view text) {
  Shipped s;
  std::memset(&s.cal, 0, sizeof s.cal);
  s.cal.struct_size = sizeof s.cal;
  if (parse_calib(text, &s.cal, &s.err) != IMD_STATUS_SUCCESS) {
    s.cal.format = 0;
    s.err.message = "shipped calibration: " + s.err.message;
  }
  return s;
}
const Shipped& shipped() {
  static const Shipped kShipped =
      parse_shipped(std::string_view(kPerfCalibDefault, sizeof kPerfCalibDefault - 1));
  return kShipped;
}
// Host API 17 (§6c.11): the H200, H100 and RTX PRO 6000 tables, returned by imd_perf_calib_for_device only.
const Shipped& shipped_h200() {
  static const Shipped kShipped =
      parse_shipped(std::string_view(kPerfCalibH200, sizeof kPerfCalibH200 - 1));
  return kShipped;
}
const Shipped& shipped_h100() {
  static const Shipped kShipped =
      parse_shipped(std::string_view(kPerfCalibH100, sizeof kPerfCalibH100 - 1));
  return kShipped;
}
const Shipped& shipped_rtxpro6000() {
  static const Shipped kShipped =
      parse_shipped(std::string_view(kPerfCalibRtxPro6000, sizeof kPerfCalibRtxPro6000 - 1));
  return kShipped;
}
// Issue 109 (host API 29): the predicted B200 table (no B200 measurement), for compute capability 10.0.
const Shipped& shipped_b200() {
  static const Shipped kShipped =
      parse_shipped(std::string_view(kPerfCalibB200, sizeof kPerfCalibB200 - 1));
  return kShipped;
}
const imd_perf_calib_t* shipped_calib() { return &shipped().cal; }

// Host API 17 (§6c.11): what a calibration says about itself: provisional constants, and whether it
// was measured with this library's kernels.
// Host API 29 (issue 109): a predicted table (is_predicted) is marked so; the encode form alone counts as
// the sm90 class here (its rates are the H200 table's, scaled).
int32_t calib_marks(const imd_perf_calib_t& cal) {
  int32_t m = is_predicted(cal) ? IMD_PERF_MARK_PREDICTED : 0;
  if (has_sm90_encode(cal))
    m |= IMD_PERF_MARK_APPROXIMATE |
         (cal.sm90_kernels != IMD_PERF_SM90_KERNELS ? IMD_PERF_MARK_OTHER_KERNELS : 0);
  // v30 (§6c.12): a table that records its kernel set, measured with another one
  if (cal.kernels != 0 && cal.kernels != kernels_id(cal.cc_major, cal.cc_minor))
    m |= IMD_PERF_MARK_OTHER_KERNELS;
  if (cal.source == IMD_PERF_SOURCE_USER) m |= IMD_PERF_MARK_USER_TABLE;
  return m;
}

// The calibration a function uses: the shipped one (NULL; no copy), or the caller's,
// validated and copied into *scratch with the v7 fields of a format-1 or version-6-sized
// calibration migrated (built-in occupancy, no power model, no cache term, no bands).
imd_status_t resolve_calib(const imd_perf_calib_t* in, imd_perf_calib_t* scratch,
                           const imd_perf_calib_t** use) {
  if (in == nullptr) {
    *use = shipped_calib();
    return (*use)->format == 0 ? IMD_STATUS_INVALID_VALUE : IMD_STATUS_SUCCESS;
  }
  imd_perf_calib_t* cal = scratch;
  *use = cal;
  std::memset(cal, 0, sizeof *cal);
  if (in->struct_size < kCalibV1Size) return IMD_STATUS_INVALID_VALUE;
  std::memcpy(cal, in, std::min<size_t>(in->struct_size, sizeof *cal));
  if (in->struct_size < kCalibV7Size) {
    if (cal->format != 1 && cal->format != 2) return IMD_STATUS_INVALID_VALUE;
    cal->format = 1;
  }
  v11_pack_l2(cal, in->struct_size);
  if (cal->format == 2) hw_defaults(cal);  // v16 rows of a v7..v13-sized (or text-less) struct
  if (!calib_valid(*cal)) return IMD_STATUS_INVALID_VALUE;
  if (cal->format == 1) {
    to_format1_params(cal);
    migrate_v7_fields(cal);
  }
  cal->struct_size = sizeof *cal;
  return IMD_STATUS_SUCCESS;
}

// ---- the calibration functions (host API 10: with the reason) -----------------------------

static_assert(sizeof(imd_perf_calib_error_t) == 272, "imd_perf_calib_error_t v1 layout");
constexpr uint32_t kCalibErrMinSize = 16;  // struct_size, line, reason, reserved

imd_status_t calib_default(imd_perf_calib_t* out, CalibErr* e) {
  if (out == nullptr || out->struct_size < kCalibV1Size)
    return calib_fail(e, 0, IMD_PERF_CALIB_ERR_ARGUMENT, "", "out is NULL or undersized");
  // The parsed-once shipped calibration, the caller's struct_size bytes of it (a version-6
  // caller gets its format-1 view: the v7 fields do not fit; NULL is the full one).
  const Shipped& sh = shipped();
  if (sh.cal.format == 0) {
    if (e != nullptr) *e = sh.err;
    return IMD_STATUS_INVALID_VALUE;
  }
  imd_perf_calib_t c = sh.cal;
  if (out->struct_size < kCalibV7Size) to_format1_params(&c);
  fold_byte_f(&c, out->struct_size);  // v7..v10 caller (API 11)
  c.struct_size = out->struct_size;
  std::memcpy(out, &c, std::min<size_t>(out->struct_size, sizeof c));
  return IMD_STATUS_SUCCESS;
}

// Issue 109: the shipped calibration of a card, by its table set (the registry's selection) and, within a
// set fitted on more than one card, by the card's full name. The sm_90 set: the H100 table if its gpu is
// the card's name, else the H200 table, for compute capability 9.0 only (the tables describe sm_90a
// kernels; a generation match keeps the default). Every other set: the 4090 table (the default).
// A new table set adds its case here (the assert makes that a compile error, not a silent default).
static_assert(IMD_TABLE_COUNT == 2, "a new IMD_TABLE_* needs its case in shipped_for");
const Shipped& shipped_for(const imd_device_class_t& d, int32_t table_id) {
  // host API 29: B200 takes its predicted table whatever set the registry gives it (it has no row, so the
  // reference set today); B300 (10.3) and every other card go by the set
  if (d.cc_major == 10 && d.cc_minor == 0) return shipped_b200();
  // sm_120: the RTX PRO 6000 table for every 12.0 card (the same kernels; marked OTHER_CARD by the caller
  // unless it is the card the table was measured on); 12.0 has no table set of its own either
  if (d.cc_major == 12 && d.cc_minor == 0) return shipped_rtxpro6000();
  switch (table_id) {
    case IMD_TABLE_SM90:
      if (d.cc_major != 9 || d.cc_minor != 0) return shipped();
      return std::strcmp(d.name, shipped_h100().cal.gpu) == 0 ? shipped_h100() : shipped_h200();
    default:
      return shipped();
  }
}

// Host API 17 (§6c.11): the shipped table for a card (shipped_for). The marks say what does not fit.
imd_status_t calib_for_device(const imd_device_class_t* d, imd_perf_calib_t* out, int32_t* marks) {
  if (marks != nullptr) *marks = 0;
  if (d == nullptr || out == nullptr || out->struct_size < kCalibV13Size)  // host API 17's size
    return IMD_STATUS_INVALID_VALUE;
  imd_device_selection_t sel;
  std::memset(&sel, 0, sizeof sel);
  sel.struct_size = sizeof sel;
  if (const imd_status_t st = imd_device_select(d, &sel); st != IMD_STATUS_SUCCESS) return st;
  if (sel.match == IMD_MATCH_UNSUPPORTED) return IMD_STATUS_NOT_SUPPORTED;
  const Shipped& sh = shipped_for(*d, sel.table_id);
  if (sh.cal.format == 0) return IMD_STATUS_INVALID_VALUE;
  const uint32_t size = out->struct_size;
  std::memcpy(out, &sh.cal, std::min<size_t>(size, sizeof sh.cal));
  out->struct_size = size;
  int32_t m = calib_marks(sh.cal);
  // the table's gpu is the card's full name; a variant ("NVIDIA H200 NVL") is another card
  if (std::strcmp(d->name, sh.cal.gpu) != 0 || d->sm_count != sh.cal.sm_count)
    m |= IMD_PERF_MARK_OTHER_CARD;
  if (marks != nullptr) *marks = m;
  return IMD_STATUS_SUCCESS;
}

imd_status_t calib_parse(const char* text, size_t length, imd_perf_calib_t* out, CalibErr* e) {
  if ((text == nullptr && length > 0) || out == nullptr || out->struct_size < kCalibV1Size)
    return calib_fail(e, 0, IMD_PERF_CALIB_ERR_ARGUMENT, "",
                      "text is NULL with length > 0, or out is NULL or undersized");
  return parse_calib(std::string_view(text == nullptr ? "" : text, length), out, e);
}

imd_status_t calib_load(const char* path, imd_perf_calib_t* out, CalibErr* e) {
  if (path == nullptr || out == nullptr || out->struct_size < kCalibV1Size)
    return calib_fail(e, 0, IMD_PERF_CALIB_ERR_ARGUMENT, "",
                      "path or out is NULL, or out is undersized");
  std::FILE* f = std::fopen(path, "rb");
  if (f == nullptr)
    return calib_fail(e, 0, IMD_PERF_CALIB_ERR_FILE, "",
                      "cannot open '" + printable(path, 120) + "'");
  std::string text;
  char buf[4096];
  size_t got = 0;
  while ((got = std::fread(buf, 1, sizeof buf, f)) > 0 && text.size() < (size_t{1} << 20))
    text.append(buf, got);
  const bool rd_err = std::ferror(f) != 0;
  std::fclose(f);
  if (rd_err)
    return calib_fail(e, 0, IMD_PERF_CALIB_ERR_FILE, "",
                      "read error on '" + printable(path, 120) + "'");
  if (text.size() >= (size_t{1} << 20))
    return calib_fail(e, 0, IMD_PERF_CALIB_ERR_FILE, "",
                      "'" + printable(path, 120) + "' is 1 MiB or larger");
  return parse_calib(text, out, e);
}

// Host API 30 (§6c.12): the table for a card, a user's first. A user directory that cannot be
// read, and every file in it that is not chosen, goes to on_skip; neither is an error.
imd_status_t calib_for_device_ex(const imd_device_class_t* d, const char* user_dir,
                                 imd_perf_calib_t* out, int32_t* marks, int32_t* source,
                                 imd_perf_skip_fn on_skip, void* ctx) {
  namespace fs = std::filesystem;
  if (marks != nullptr) *marks = 0;
  if (source != nullptr) *source = 0;
  if (d == nullptr || out == nullptr || out->struct_size < kCalibV30Size) return IMD_STATUS_INVALID_VALUE;
  imd_device_selection_t sel;
  std::memset(&sel, 0, sizeof sel);
  sel.struct_size = sizeof sel;
  if (const imd_status_t st = imd_device_select(d, &sel); st != IMD_STATUS_SUCCESS) return st;
  if (sel.match == IMD_MATCH_UNSUPPORTED) return IMD_STATUS_NOT_SUPPORTED;
  const auto skip = [&](const std::string& path, int32_t reason) {
    if (on_skip != nullptr) on_skip(ctx, path.c_str(), reason);
  };
  // The user directory: the caller's ("" = none), else IMMERDINK_CALIB_DIR; no default.
  std::string dir;
  if (user_dir != nullptr) {
    dir = user_dir;
  } else if (const char* env = std::getenv("IMMERDINK_CALIB_DIR"); env != nullptr) {
    dir = env;
  }
  const int32_t want_kernels = kernels_id(d->cc_major, d->cc_minor);
  if (!dir.empty()) {
    std::error_code ec;
    std::vector<std::string> files;  // *.calib in the directory, not its subdirectories
    fs::directory_iterator it(fs::path(dir), ec), end;
    const bool open_failed = static_cast<bool>(ec);
    if (open_failed) skip(dir, IMD_PERF_SKIP_UNREADABLE);
    for (; !ec && it != end; it.increment(ec)) {
      const fs::path& p = it->path();
      if (p.extension() != ".calib") continue;
      // regular files, through links; a directory is not a table, anything else (a FIFO, a
      // device, a broken link) is never opened, so the lookup cannot block on it
      std::error_code ec2;
      const fs::file_status fst = it->status(ec2);
      if (fs::is_directory(fst)) continue;
      if (ec2 || !fs::is_regular_file(fst)) {
        skip(p.string(), IMD_PERF_SKIP_UNREADABLE);
        continue;
      }
      files.push_back(p.string());
    }
    if (ec && !open_failed) skip(dir, IMD_PERF_SKIP_UNREADABLE);  // stopped part-way
    std::sort(files.begin(), files.end());
    auto best = std::make_unique<imd_perf_calib_t>();
    auto cand = std::make_unique<imd_perf_calib_t>();
    std::string best_path;
    std::vector<std::string> superseded;
    for (const std::string& f : files) {
      std::memset(cand.get(), 0, sizeof *cand);
      cand->struct_size = sizeof *cand;
      CalibErr e;
      if (calib_load(f.c_str(), cand.get(), &e) != IMD_STATUS_SUCCESS) {
        skip(f, e.reason == IMD_PERF_CALIB_ERR_FILE ? IMD_PERF_SKIP_UNREADABLE : IMD_PERF_SKIP_INVALID);
        continue;
      }
      const imd_perf_calib_t& c = *cand;
      int32_t why = 0;
      if (c.format != 2 || c.kernels == 0) why = IMD_PERF_SKIP_NO_KEYS;
      else if (c.cc_major != d->cc_major || c.cc_minor != d->cc_minor ||
               std::strcmp(c.gpu, d->name) != 0 || c.sm_count != d->sm_count)
        why = IMD_PERF_SKIP_OTHER_CARD;
      else if (c.kernels != want_kernels ||  // the encode rates have the sm_90 kernels' own number
               (has_sm90_encode(c) && c.sm90_kernels != IMD_PERF_SM90_KERNELS))
        why = IMD_PERF_SKIP_OTHER_KERNELS;
      else if (c.scope[0] != '\0' && std::strcmp(c.scope, kScopeFull) != 0) why = IMD_PERF_SKIP_SCOPE;
      if (why != 0) {
        skip(f, why);
        continue;
      }
      // the greatest date wins; ties go to the later file (files are in name order)
      if (best_path.empty() || std::strcmp(c.date, best->date) >= 0) {
        if (!best_path.empty()) superseded.push_back(best_path);
        std::swap(best, cand);
        best_path = f;
      } else {
        superseded.push_back(f);
      }
    }
    for (const std::string& f : superseded) skip(f, IMD_PERF_SKIP_SUPERSEDED);
    if (!best_path.empty()) {
      best->source = IMD_PERF_SOURCE_USER;
      const uint32_t size = out->struct_size;
      std::memcpy(out, best.get(), std::min<size_t>(size, sizeof *best));
      out->struct_size = size;
      if (marks != nullptr) *marks = calib_marks(*best);
      if (source != nullptr) *source = IMD_PERF_SOURCE_USER;
      return IMD_STATUS_SUCCESS;
    }
  }
  int32_t m = 0;
  const imd_status_t st = calib_for_device(d, out, &m);
  if (st != IMD_STATUS_SUCCESS) return st;
  // the shipped table measured on this card, or a stand-in from another card
  const int32_t src = (m & IMD_PERF_MARK_OTHER_CARD) != 0 ? IMD_PERF_SOURCE_DEFAULT
                                                          : IMD_PERF_SOURCE_SHIPPED_CARD;
  out->source = src;
  if (marks != nullptr) *marks = m;
  if (source != nullptr) *source = src;
  return IMD_STATUS_SUCCESS;
}

// The functions without _ex: the status and error line of f's CalibErr (unchanged results).
template <class F>
imd_status_t with_line(int32_t* error_line, F&& f) {
  if (error_line != nullptr) *error_line = 0;
  return guarded([&] {
    CalibErr e;
    const imd_status_t st = f(&e);
    if (error_line != nullptr) *error_line = st == IMD_STATUS_SUCCESS ? 0 : e.line;
    return st;
  });
}

// The _ex functions: the same status and *err filled (its struct_size bytes; < 16:
// INVALID_VALUE, nothing written). An exception (allocation) leaves reason OK.
template <class F>
imd_status_t with_error(imd_perf_calib_error_t* err, F&& f) {
  if (err != nullptr && err->struct_size < kCalibErrMinSize) return IMD_STATUS_INVALID_VALUE;
  CalibErr e;
  const imd_status_t st = guarded([&] { return f(&e); });
  if (err != nullptr) {
    imd_perf_calib_error_t r;
    std::memset(&r, 0, sizeof r);
    r.struct_size = err->struct_size;
    if (st != IMD_STATUS_SUCCESS) {
      r.line = e.line;
      r.reason = e.reason;
      std::snprintf(r.key, sizeof r.key, "%s", e.key.c_str());
      std::snprintf(r.message, sizeof r.message, "%s", e.message.c_str());
    }
    std::memcpy(err, &r, std::min<size_t>(err->struct_size, sizeof r));
  }
  return st;
}

// ---- prediction ---------------------------------------------------------------------------

// What the request asks beyond the options (v7 fields: DEFAULT, COLD, no clock for a v6 one).
struct Req {
  int32_t flags = 0, k4 = -1, regime = IMD_PERF_REGIME_DEFAULT, cache = IMD_PERF_CACHE_COLD;
  double clock = 0;  // v1.15: the request's eps_fraction is validated, then ignored
  ErrReq err;  // v8 (§6f): the accuracy request (default: NORMWISE, no target)
};

// The request's cache terms (DESIGN §6c.1 "Cache state", v1.18 §6c.8): the parameters are COLD
// costs (the fitter adds the calibration records' resident-input saving back); a REPEAT / WARM
// call saves warm.l2byte per resident input byte (and v1.18 warm.call_ns once when an input is
// resident) in the phases that read them first; CLEAN credits the call phase with the
// write-back a clean L2 does not pay. COLD: no term.
struct CacheTerms {
  double inputs = 0;    // I, the call's input bytes
  double res = 0;       // resident input bytes
  double res_ns = 0;    // -res * Delta, split over the reading phases by in_bytes / I,
  double call_ns = 0;   // -c (res > 0), likewise; both clamped at 0 per phase
  double kl_keep = 1;   // v1.19: the share of res_ns a KL read keeps, 1 - warm.kl_drop
  double clean_ns = 0;  // on the call phase
};

CacheTerms cache_terms(const imd_perf_calib_t& cal, const PerfPhases& P, int32_t cache) {
  CacheTerms c;
  const double Lw = cal.warm_l2_bytes, I = P.inputs;
  const double res_repeat = std::clamp(Lw - (P.footprint - I), 0.0, I);
  // WARM is modeled as REPEAT (NOTES-B2 §6: a call whose A was the previous call's C ran
  // within -7 ... +3 % of the same call repeated; v1.18 review: the held-out pairs of §12
  // measure WARM 4.5-11.9 % below REPEAT, open). v1.18 (§6c.8): CLEAN (an L2 flushed by reads)
  // has COLD's res = 0 and a credit on the call phase for the write-back a clean L2 does not
  // pay; REPEAT / WARM save c per call when an input is resident. COLD (inputs evicted by
  // other, dirty work) is unchanged.
  const bool cold = cache == IMD_PERF_CACHE_COLD || cache == IMD_PERF_CACHE_CLEAN;
  c.inputs = I;
  c.res = cold ? 0.0 : res_repeat;
  c.res_ns = -c.res * cal.warm_l2byte_ns;
  c.call_ns = -(c.res > 0 ? cal.warm_call_ns : 0.0);
  c.kl_keep = 1.0 - cal.param[kKlDropIdx];
  c.clean_ns = cache == IMD_PERF_CACHE_CLEAN
                   ? -cal.warm_clean_byte_ns *
                         std::min(std::max(P.footprint - I, 0.0), std::max(Lw, 0.0))
                   : 0.0;
  return c;
}

// One phase's time at clock scale s = f_eff / f with the request's cache terms (the time
// prediction and the power / clock solve use this one function).
double phase_seconds(const imd_perf_calib_t& cal, const PerfPhase& p, double scale,
                     const CacheTerms& c) {
  double t = perf_phase_seconds(cal, p, scale);
  if (c.inputs > 0 && p.in_bytes > 0) {
    const bool kl = p.cls == IMD_PERF_CLASS_KL || (p.cls == IMD_PERF_CLASS_SM90 && p.phase != IMD_PERF_PHASE_K4);
    const double ns = c.res_ns * (kl ? c.kl_keep : 1.0) + c.call_ns;
    t = std::max(0.0, t + ns * 1e-9 * p.in_bytes / c.inputs);
  }
  if (p.cls == IMD_PERF_CLASS_CALL && c.clean_ns != 0) t += c.clean_ns * 1e-9;
  return t;
}

// The call's time at clock scale s in the cache state of `c` (the sum of its phases). v1.18
// review (§6c.8): the power model and the SUSTAINED clock divide by this time of the request's
// state (they used the COLD time in every state while the power fit uses the windows'
// measured REPEAT time); a default-constructed CacheTerms is COLD.
double call_seconds(const imd_perf_calib_t& cal, const PerfPhases& P, double scale,
                    const CacheTerms& c = CacheTerms()) {
  double t = 0;
  for (int i = 0; i < P.n; ++i) t += phase_seconds(cal, P.ph[i], scale, c);
  return std::max(t, P.floor_s);  // v30 (§6c.14): clock-free, so t(f) stays non-increasing
}

// The call's average power at clock f (DESIGN §6c.1 "Clock regimes", v1.15 §6c.7): idle +
// ((tensor-core, ALU and clock-scaled byte energy) (f / f_ref)^gamma + DRAM energy) / time; 0
// without a power model. With energy_byte_f_pj = 0 the added term is +0: bit-identical to v1.10.
// v1.18 (§6c.8): + the busy power P_act b (f / f_ref)^(1 + gamma), b = max(0, 1 - launches gap /
// t_burst) with the fixed COLD time at f_ref (so P stays monotone in f), and the unscaled DRAM
// energy of a call whose footprint exceeds warm.l2_bytes; both +0 with their keys 0.
double call_power(const imd_perf_calib_t& cal, const PerfPhases& P, double f, double t,
                  double t_burst) {
  if (!(cal.power_cap_w > 0) || !(cal.clock_eff_mhz > 0)) return 0;
  double tc = 0, alu = 0, bytes = 0;
  for (int i = 0; i < P.n; ++i)  // v16 (§6i.5): no power model for HWGEMM (no FP64 TC energy key)
    if (P.ph[i].cls == IMD_PERF_CLASS_HW_PACK || P.ph[i].cls == IMD_PERF_CLASS_HW_GEMM) return 0;
  for (int i = 0; i < P.n; ++i) {
    const PerfPhase& p = P.ph[i];
    bytes += p.bytes;
    if (p.peak == 1) tc += p.ops;
    else if (p.cls == IMD_PERF_CLASS_KF || p.cls == IMD_PERF_CLASS_KL ||
             p.cls == IMD_PERF_CLASS_PACK || p.cls == IMD_PERF_CLASS_K5 ||
             p.cls == IMD_PERF_CLASS_DIRECT)
      alu += p.x[2];
    else if (p.cls == IMD_PERF_CLASS_SM90)
      alu += p.x[kSm90SlotMod];  // the encode's residues, in whole waves
  }
  const double dyn = std::pow(f / cal.clock_eff_mhz, cal.energy_gamma);
  const double dram = P.footprint > cal.warm_l2_bytes ? bytes : 0.0;
  const double joules = ((cal.energy_tc_pj * tc + cal.energy_alu_pj * alu +
                          cal.energy_byte_f_pj * bytes) * dyn +
                         cal.energy_byte_pj * bytes + cal.energy_dram_pj * dram) * 1e-12;
  double act = 0;
  if (cal.power_act_w > 0 && t_burst > 0) {
    const double busy = std::max(0.0, 1 - static_cast<double>(P.launches) *
                                              cal.power_act_gap_us * 1e-6 / t_burst);
    act = cal.power_act_w * busy * dyn * (f / cal.clock_eff_mhz);
  }
  return cal.power_idle_w + act + (t > 0 ? joules / t : 0);
}

// v1.18 (§6c.8): the top of the clock range: the boost clock, else the effective clock.
double top_clock(const imd_perf_calib_t& cal) {
  return cal.clock_boost_mhz > 0 ? cal.clock_boost_mhz : cal.clock_eff_mhz;
}

// The clock-bound scale of the time at clock f: f_ref / min(f, f_ref) (v1.18: the time is flat
// above f_ref), 1 without a clock model.
double time_scale(const imd_perf_calib_t& cal, double f) {
  return f > 0 ? cal.clock_eff_mhz / std::min(f, cal.clock_eff_mhz) : 1.0;
}

// The clock of the request (DESIGN §6c.1): an explicit clock, else BURST = f_ref, SUSTAINED =
// f_ref below the cap, else the f in [f_min, f_ref] where the call's power meets the cap
// (bisection; f_min if even that is above). 0: no clock model (f_ref = 0). v1.18 (§6c.8): f_top
// (the boost clock if set) in place of f_ref as the top of the range; the time above f_ref is
// the f_ref time.
double resolve_clock(const imd_perf_calib_t& cal, const PerfPhases& P, const Req& q,
                     const CacheTerms& ct, int32_t* regime_used) {
  const bool has_power = cal.power_cap_w > 0 && cal.clock_eff_mhz > 0;
  int32_t reg = q.regime;
  if (reg == IMD_PERF_REGIME_DEFAULT) reg = has_power ? IMD_PERF_REGIME_SUSTAINED : IMD_PERF_REGIME_BURST;
  *regime_used = reg;
  if (!(cal.clock_eff_mhz > 0)) return 0;
  const double ft = top_clock(cal);
  if (q.clock > 0) return std::min(q.clock, ft);  // at or above the top clock: BURST
  if (reg == IMD_PERF_REGIME_BURST || !has_power) return ft;
  const double tb = call_seconds(cal, P, 1.0);  // t_B: the COLD time at f_ref
  const auto power_at = [&](double f) {  // t(f) in the request's state (non-increasing in f)
    return call_power(cal, P, f, call_seconds(cal, P, time_scale(cal, f), ct), tb);
  };
  if (power_at(ft) <= cal.power_cap_w) return ft;
  double lo = cal.clock_min_mhz, hi = ft;
  if (power_at(lo) >= cal.power_cap_w) return lo;
  for (int it = 0; it < 40 && hi - lo > 0.05; ++it) {  // P increases in f; 0.05 MHz
    const double mid = 0.5 * (lo + hi);
    (power_at(mid) > cal.power_cap_w ? hi : lo) = mid;
  }
  return 0.5 * (lo + hi);
}

int band_class_of(double t) { return t < 100e-6 ? IMD_PERF_BAND_SMALL : t < 1e-3 ? IMD_PERF_BAND_MID : IMD_PERF_BAND_LARGE; }

void fill_prediction(const imd_perf_calib_t& cal, const PerfPhases& P, const Req& q, imd_perf_t* r) {
  r->num_phases = P.n;
  r->k4_config = P.k4_config;
  r->uncalibrated_phases = 0;  // v16
  r->hw_tile = P.hw_tile, r->hw_slab = P.hw_slab, r->hw_slabs = P.hw_slabs;
  r->sm_count = cal.sm_count;
  r->kernel_launches = P.launches;
  int32_t regime = IMD_PERF_REGIME_BURST;
  const CacheTerms ct = cache_terms(cal, P, q.cache);
  const double f = resolve_clock(cal, P, q, ct, &regime);
  const double scale = time_scale(cal, f);
  double t = 0, bound = 0, lo = 0, hi = 0;
  for (int i = 0; i < P.n; ++i) {
    const PerfPhase& p = P.ph[i];
    imd_perf_phase_t& o = r->phase[i];
    o.phase = p.phase, o.cls = p.cls, o.launches = p.launches;
    o.time_s = phase_seconds(cal, p, scale, ct);
    o.bytes = p.bytes, o.ops = p.ops;
    const double peak = p.peak == 1 ? cal.peak_int8_ops_per_s
                        : p.peak == 2 ? cal.peak_fp64_flops_per_s
                        : p.peak == 3 ? (cal.peak_fp64_tc_flops_per_s > 0
                                             ? cal.peak_fp64_tc_flops_per_s
                                             : cal.peak_fp64_flops_per_s)
                                      : 0;
    o.bound_s = std::max(p.bytes / cal.peak_dram_bytes_per_s, peak > 0 ? p.ops / peak : 0.0);
    for (int j = 0; j < kP; ++j) o.x[j] = p.x[j];
    const bool call = p.cls == IMD_PERF_CLASS_CALL;
    // v16 (§6i.5): an uncalibrated (roofline) phase is a lower bound, its interval [t, t]; v27
    // (§6c.13): the to_pack class has no band row, its interval is [t, t] too
    const bool point = call || p.roofline || p.cls == IMD_PERF_CLASS_TO_PACK;
    const double* b = point ? nullptr : cal.band_class[p.cls];
    r->phase_lo_s[i] = point ? o.time_s : o.time_s * b[0];
    r->phase_hi_s[i] = point ? o.time_s : o.time_s * b[1];
    if (p.roofline) r->uncalibrated_phases |= 1u << i;
    t += o.time_s;
    bound += o.bound_s;
  }
  t = std::max(t, P.floor_s);  // v30 (§6c.14): the DRAM floor (0 without l2_physical_bytes)
  r->floor_s = P.floor_s;
  r->time_s = t;
  r->bound_s = bound;
  r->eps_s = 0;  // v1.15 (§6c.1): no eps path, the fields are always 0
  r->eps_fraction = 0;
  r->tflops_eq = t > 0 ? r->flops_eq / t * 1e-12 : 0;
  const double* bc = cal.band_call[band_class_of(t)];
  lo = std::max(t * bc[0], P.floor_s), hi = std::max(t * bc[1], lo);  // §6c.14: never inverted
  r->time_lo_s = lo, r->time_hi_s = hi;
  r->regime = regime;
  r->cache = q.cache;
  r->clock_mhz = f;
  r->power_w = f > 0 && P.n > 0
                   ? call_power(cal, P, f, t, call_seconds(cal, P, 1.0))  // t: this state's time
                   : 0;
  r->warm_bytes = ct.res;
}

int32_t dispatch_of(const ExecPlan& e) {
  return e.path == Path::kNoop ? IMD_DISPATCH_NOOP
         : e.k == 0            ? IMD_DISPATCH_SCALE
         : emulates(e)         ? IMD_DISPATCH_EMULATE
         : e.path == Path::kHwGemm ? IMD_DISPATCH_HWGEMM
                               : IMD_DISPATCH_DIRECT;
}

// v30 (DESIGN §6c.14): the bytes of a tensor view's distinct elements: each label once (a repeated
// label is a diagonal), a stride-0 label not at all (broadcast), and never more than the view's span
// (overlapping strides). A lower bound of what the view's reads or writes move.
double distinct_bytes(const imd_tensor_t& t) {
  if (t.rank <= 0) return 8;
  double elems = 1, span = 1;
  for (int32_t i = 0; i < t.rank; ++i) {
    const double ext = static_cast<double>(t.extent[i]);
    if (ext <= 0) return 0;
    span += std::fabs(static_cast<double>(t.stride[i])) * (ext - 1);
    if (t.stride[i] == 0) continue;
    bool seen = false;
    for (int32_t j = 0; j < i; ++j) seen = seen || (t.label[j] == t.label[i] && t.stride[j] != 0);
    if (!seen) elems *= ext;
  }
  return 8 * std::min(elems, span);
}

// v30 (§6c.14): the DRAM floor of a call moving `in` distinct input bytes and `out` output bytes: what
// does not fit in the physical L2 crosses DRAM at most at the peak rate. 0 without the key.
double dram_floor(const imd_perf_calib_t& cal, double in, double out) {
  const double l2 = cal.l2_physical_bytes, peak = cal.peak_dram_bytes_per_s;
  if (!(l2 > 0) || !(peak > 0)) return 0;
  return (std::max(0.0, in - l2) + std::max(0.0, out - l2)) / peak;
}

// The distinct bytes of the operands a contraction reads as FP64: a packed one counts none (its bytes are the
// pack call's).
double operand_bytes(const imd_tensor_t& A, const imd_tensor_t& B, const imd_packing_t* packing) {
  return (packing != nullptr && packing->A != nullptr ? 0.0 : distinct_bytes(A)) +
         (packing != nullptr && packing->B != nullptr ? 0.0 : distinct_bytes(B));
}

// The contract prediction of a lowered packing: status, and on SUCCESS *r filled.
imd_status_t predict_contract(const imd_tensor_t* A, const imd_tensor_t* B, const imd_tensor_t* C,
                              const imd_options_t* options, const imd_packing_t* packing,
                              const KAlignSel& sel, const Req& q, const imd_perf_calib_t& cal,
                              imd_perf_t* r) {
  Analysis an;
  if (const imd_status_t st = analyze_with(A, B, C, options, sel, packing, &an);
      st != IMD_STATUS_SUCCESS)
    return st;
  ExecPlan e;
  if (const imd_status_t st = plan_data(an, &e); st != IMD_STATUS_SUCCESS) return st;
  PerfPhases P;
  perf_contract_phases(an, e, q.flags, emulates(e) ? q.k4 : -1, cal, &P);
  if (e.path != Path::kNoop) {  // v30 (§6c.14): distinct inputs (a packed operand: none), the output
    // the beta-only call (alpha = 0 or k = 0, §3.7) reads neither A nor B
    const bool beta_read = (q.flags & IMD_PERF_BETA_NONZERO) != 0;
    const bool ab = (q.flags & IMD_PERF_ALPHA_ZERO) == 0 && e.k != 0;
    const double out = distinct_bytes(*C);
    const double in = (ab ? operand_bytes(*A, *B, packing) : 0.0) + (beta_read ? out : 0.0);
    P.floor_s = dram_floor(cal, in, out);
  }
  r->dispatch = dispatch_of(e);
  r->workspace_bytes = an.layout.total;
  r->plan_device_bytes = e.device_bytes;
  r->flops_eq = 2.0 * static_cast<double>(e.b) * static_cast<double>(e.m) *
                static_cast<double>(e.n) * static_cast<double>(e.k);
  fill_prediction(cal, P, q, r);
  // v8 (§6f): the error estimates of this configuration (the same function as
  // imd_err_estimate); written only into a v8-sized imd_perf_t (finish copies struct_size).
  // v16 (§6i.3): a slabbed HWGEMM call rounds each slab's sum into C (S - 1 more additions on
  // top of the k-term chain, each a rounding at most and one more product rounding by alpha):
  // gamma_{k + 2 (S - 1)}, a conservative form of the L7 chain.
  const int64_t k_err = e.path == Path::kHwGemm ? e.k + 2 * (e.hw_slabs() - 1) : e.k;
  const ErrOut eo = err_compute(e.N, an.options.rounding, r->dispatch, k_err, e.b * e.m * e.n, q.err);
  r->err_bound = eo.bound, r->err_typical = eo.typical;
  r->err_status = eo.err_status, r->err_metric = q.err.metric;
  return IMD_STATUS_SUCCESS;
}

imd_status_t predict_pack(const imd_pack_desc_t& d, const KAlignSel& sel, const Req& q,
                          const imd_perf_calib_t& cal, imd_perf_t* r) {
  PackLowered pl;
  if (const imd_status_t st = pack_lower(d, sel, &pl); st != IMD_STATUS_SUCCESS) return st;
  PerfPhases P;
  perf_pack_phases(pl, cal, &P);
  P.floor_s = dram_floor(cal, distinct_bytes(*d.tensor), static_cast<double>(pl.layout.total));  // §6c.14
  r->dispatch = IMD_DISPATCH_EMULATE;
  r->pack_bytes = pl.layout.total;
  r->pack_ws_bytes = pl.ws_bytes;
  fill_prediction(cal, P, q, r);
  return IMD_STATUS_SUCCESS;
}

// piece NULL: imd_pack_begin (§6b.12).
imd_status_t predict_pack_piece(const imd_pack_desc_t& d, const imd_piece_t* piece, const KAlignSel& sel,
                                const Req& q, const imd_perf_calib_t& cal, imd_perf_t* r) {
  PackLowered pl;
  if (const imd_status_t st = pack_lower(d, sel, &pl); st != IMD_STATUS_SUCCESS) return st;
  PerfPhases P;
  uint64_t ws = 0;
  if (piece == nullptr) {
    if (!pl.one_address) return IMD_STATUS_INVALID_VALUE;
    perf_pack_begin_phases(pl, cal, &P);
  } else {
    PieceLowered pc;
    if (const imd_status_t st = piece_lower(*d.tensor, pl, piece, &pc); st != IMD_STATUS_SUCCESS) return st;
    if (pc.rows > 0) ws = pc.view.ws_bytes;
    perf_pack_piece_phases(pc, cal, &P);
    // §6c.14: the piece's distinct elements in, its rows out (sigma, flag and the N residue planes)
    if (pc.rows > 0)
      P.floor_s = dram_floor(cal, distinct_bytes({d.tensor->rank, piece->extent, piece->stride, d.tensor->label}),
                             static_cast<double>(pc.rows) * (3 + pl.N * static_cast<double>(pl.k_hat)));
  }
  r->dispatch = IMD_DISPATCH_EMULATE;
  r->pack_bytes = pl.layout.total;
  r->pack_ws_bytes = ws;
  fill_prediction(cal, P, q, r);
  return IMD_STATUS_SUCCESS;
}

// Host API 27 (§6c.13): imd_contract_to_pack. The query's statuses and fields (host_api.cpp
// output_pack_query), then the writer's imd_contract phases with K5 replaced (perf_to_pack_phases).
imd_status_t predict_to_pack(const imd_tensor_t* A, const imd_tensor_t* B, const imd_tensor_t* C,
                             const imd_options_t* options, const imd_packing_t* packing,
                             const imd_pack_desc_t& reader, const KAlignSel& sel, const Req& q,
                             const imd_perf_calib_t& cal, imd_perf_t* r) {
  imd_output_pack_t op;
  std::memset(&op, 0, sizeof op);
  op.struct_size = sizeof op;
  OutputPackPlan pp;
  if (const imd_status_t st = output_pack_query(A, B, C, options, packing, reader, sel, &op, &pp);
      st != IMD_STATUS_SUCCESS)
    return st;
  const ExecPlan& e = pp.e;
  PerfPhases P;
  perf_contract_phases(pp.an, e, 0, q.k4, cal, &P);
  perf_to_pack_phases(e, pp.pl, op.load, op.ws_bytes, pp.an.layout.total, cal, &P);
  if (e.path != Path::kNoop)  // §6c.14: the output is the reader's pack, not C
    P.floor_s = dram_floor(cal, e.k != 0 ? operand_bytes(*A, *B, packing) : 0.0,
                           static_cast<double>(op.pack_bytes));
  r->dispatch = dispatch_of(e);
  r->workspace_bytes = op.ws_bytes;
  r->plan_device_bytes = e.device_bytes;
  r->pack_bytes = op.pack_bytes;
  r->flops_eq = 2.0 * static_cast<double>(e.b) * static_cast<double>(e.m) *
                static_cast<double>(e.n) * static_cast<double>(e.k);
  fill_prediction(cal, P, q, r);
  // The error of the product C whose imd_pack the call writes (as imd_perf_predict's, §6f).
  const ErrOut eo = err_compute(e.N, pp.an.options.rounding, r->dispatch, e.k, e.b * e.m * e.n, q.err);
  r->err_bound = eo.bound, r->err_typical = eo.typical;
  r->err_status = eo.err_status, r->err_metric = q.err.metric;
  return IMD_STATUS_SUCCESS;
}

// v1.15: still validated (NaN, > 1: invalid), then ignored
bool eps_valid(double f) { return f < 0 || (f >= 0 && f <= 1); }

bool v7_valid(int32_t regime, int32_t cache, double clock) {
  return regime >= IMD_PERF_REGIME_DEFAULT && regime <= IMD_PERF_REGIME_SUSTAINED &&
         cache >= IMD_PERF_CACHE_COLD && cache <= IMD_PERF_CACHE_CLEAN && std::isfinite(clock) &&
         clock >= 0;
}

bool request_valid(const imd_perf_request_t* req, Req* q) {
  *q = Req{};
  if (req == nullptr) return true;
  if (req->struct_size < kRequestV1Size) return false;
  if ((req->flags & ~(IMD_PERF_BETA_NONZERO | IMD_PERF_ALPHA_ZERO)) != 0) return false;
  if (req->k4_config < -1 || req->k4_config >= IMD_K4_CONFIG_COUNT) return false;
  if (!eps_valid(req->eps_fraction)) return false;
  q->flags = req->flags, q->k4 = req->k4_config;
  if (req->struct_size >= kRequestV7Size) {
    if (!v7_valid(req->regime, req->cache, req->clock_mhz)) return false;
    q->regime = req->regime, q->cache = req->cache, q->clock = req->clock_mhz;
  }
  if (req->struct_size >= kRequestV8Size && !err_request_valid(req->accuracy, &q->err))
    return false;
  return true;
}

// The common tail of predict / predict_pack: zero everything but struct_size and status on
// failure, copy struct_size bytes.
imd_status_t finish(imd_perf_t& r, imd_perf_t* out) {
  if (r.status != IMD_STATUS_SUCCESS) {
    const uint32_t size = r.struct_size;
    const int32_t st = r.status;
    std::memset(&r, 0, sizeof r);
    r.struct_size = size, r.status = st;
  }
  std::memcpy(out, &r, std::min<size_t>(out->struct_size, sizeof r));
  return static_cast<imd_status_t>(r.status);
}

}  // namespace
}  // namespace imd::detail

using imd::detail::kPerfV1Size;

extern "C" {

const char* imd_perf_class_name(int32_t cls) {
  if (cls == IMD_PERF_CLASS_SM90) return imd::detail::kSm90Prefix;  // host API 17
  if (cls == IMD_PERF_CLASS_TO_PACK) return "to_pack";               // host API 27 (§6c.13)
  return cls >= 0 && cls < IMD_PERF_CLASS_COUNT ? imd::detail::kClassNames[cls] : nullptr;
}

const char* imd_perf_param_name(int32_t cls, int32_t j) {
  if (cls == IMD_PERF_CLASS_SM90)
    return j >= 0 && j < imd::detail::kSm90Params ? imd::detail::kSm90Names[j] : nullptr;
  if (cls == IMD_PERF_CLASS_TO_PACK)  // host API 27: the to_pack.* keys by IMD_PERF_TO_PACK_* index
    return j >= 0 && j < IMD_PERF_TO_PACK_COUNT ? imd::detail::kToPackNames[j] : nullptr;
  if (cls < 0 || cls >= IMD_PERF_CLASS_COUNT || j < 0 || j >= IMD_PERF_MAX_PARAMS) return nullptr;
  return imd::detail::kParamNames[cls][j];
}

const char* imd_perf_phase_name(int32_t phase) {
  return phase >= 0 && phase < IMD_PERF_PHASE_COUNT ? imd::detail::kPhaseNames[phase] : nullptr;
}

const char* imd_perf_kernel_name(int32_t kernel) { return imd::detail::kernel_name(kernel); }

imd_status_t imd_perf_calib_default(imd_perf_calib_t* out) {
  return imd::detail::with_line(nullptr, [&](imd::detail::CalibErr* e) {
    return imd::detail::calib_default(out, e);
  });
}

imd_status_t imd_perf_calib_default_ex(imd_perf_calib_t* out, imd_perf_calib_error_t* err) {
  return imd::detail::with_error(err, [&](imd::detail::CalibErr* e) {
    return imd::detail::calib_default(out, e);
  });
}

imd_status_t imd_perf_calib_for_device(const imd_device_class_t* device, imd_perf_calib_t* out,
                                       int32_t* marks) {
  return imd::detail::guarded([&] { return imd::detail::calib_for_device(device, out, marks); });
}

int32_t imd_perf_kernels_id(int32_t cc_major, int32_t cc_minor) {
  return imd::detail::kernels_id(cc_major, cc_minor);
}

imd_status_t imd_perf_calib_for_device_ex(const imd_device_class_t* device, const char* user_dir,
                                          imd_perf_calib_t* out, int32_t* marks, int32_t* source,
                                          imd_perf_skip_fn on_skip, void* ctx) {
  return imd::detail::guarded([&] {
    return imd::detail::calib_for_device_ex(device, user_dir, out, marks, source, on_skip, ctx);
  });
}

imd_status_t imd_perf_marks(const imd_perf_calib_t* calib, const imd_perf_t* prediction,
                            int32_t* marks) {
  if (marks == nullptr) return IMD_STATUS_INVALID_VALUE;
  *marks = 0;
  if (prediction != nullptr && (prediction->struct_size < kPerfV1Size || prediction->num_phases < 0 ||
                                prediction->num_phases > IMD_PERF_MAX_PHASES))
    return IMD_STATUS_INVALID_VALUE;
  return imd::detail::guarded([&] {
    imd_perf_calib_t scratch;
    const imd_perf_calib_t* cal = nullptr;
    if (const imd_status_t st = imd::detail::resolve_calib(calib, &scratch, &cal);
        st != IMD_STATUS_SUCCESS)
      return st;
    int32_t m = imd::detail::calib_marks(*cal);
    if (prediction != nullptr && imd::detail::has_sm90_encode(*cal))  // host API 29: the encode form alone too
      for (int i = 0; i < prediction->num_phases; ++i) {
        const int32_t c = prediction->phase[i].cls;
        // v30 (§6c.12): a user's full table fitted this class on the card itself (rates present); beta stays
        // marked, its rates are K5's
        if (c != IMD_PERF_CLASS_BETA && cal->kernels != 0 && std::strcmp(cal->scope, imd::detail::kScopeFull) == 0 &&
            imd::detail::class_calibrated(*cal, c))
          continue;
        if (c == IMD_PERF_CLASS_PACK || c == IMD_PERF_CLASS_DIRECT || c == IMD_PERF_CLASS_BETA ||
            (c >= IMD_PERF_CLASS_K4_128x256 && c <= IMD_PERF_CLASS_K4_64x64))
          m |= IMD_PERF_MARK_NOT_MEASURED;
      }
    // with any table: a HWGEMM phase without rates (§6i.5), if the caller's struct has the field
    if (prediction != nullptr &&
        prediction->struct_size >= offsetof(imd_perf_t, uncalibrated_phases) + sizeof prediction->uncalibrated_phases &&
        prediction->uncalibrated_phases != 0)
      m |= IMD_PERF_MARK_NOT_MEASURED;
    *marks = m;
    return IMD_STATUS_SUCCESS;
  });
}

imd_status_t imd_perf_calib_parse(const char* text, size_t length, imd_perf_calib_t* out,
                                  int32_t* error_line) {
  return imd::detail::with_line(error_line, [&](imd::detail::CalibErr* e) {
    return imd::detail::calib_parse(text, length, out, e);
  });
}

imd_status_t imd_perf_calib_parse_ex(const char* text, size_t length, imd_perf_calib_t* out,
                                     imd_perf_calib_error_t* err) {
  return imd::detail::with_error(err, [&](imd::detail::CalibErr* e) {
    return imd::detail::calib_parse(text, length, out, e);
  });
}

imd_status_t imd_perf_calib_load(const char* path, imd_perf_calib_t* out, int32_t* error_line) {
  return imd::detail::with_line(error_line, [&](imd::detail::CalibErr* e) {
    return imd::detail::calib_load(path, out, e);
  });
}

imd_status_t imd_perf_calib_load_ex(const char* path, imd_perf_calib_t* out,
                                    imd_perf_calib_error_t* err) {
  return imd::detail::with_error(err, [&](imd::detail::CalibErr* e) {
    return imd::detail::calib_load(path, out, e);
  });
}

const char* imd_perf_calib_error_name(int32_t reason) {
  static const char* const kNames[IMD_PERF_CALIB_ERR_COUNT] = {
      "IMD_PERF_CALIB_OK",
      "IMD_PERF_CALIB_ERR_ARGUMENT",
      "IMD_PERF_CALIB_ERR_FILE",
      "IMD_PERF_CALIB_ERR_SYNTAX",
      "IMD_PERF_CALIB_ERR_UNKNOWN_KEY",
      "IMD_PERF_CALIB_ERR_REPEATED_KEY",
      "IMD_PERF_CALIB_ERR_VALUE",
      "IMD_PERF_CALIB_ERR_TOO_LONG",
      "IMD_PERF_CALIB_ERR_MISSING_KEY",
      "IMD_PERF_CALIB_ERR_FORMAT2_KEY",
      "IMD_PERF_CALIB_ERR_INCONSISTENT"};
  return reason >= 0 && reason < IMD_PERF_CALIB_ERR_COUNT ? kNames[reason] : nullptr;
}

imd_status_t imd_perf_calib_format(const imd_perf_calib_t* calib, char* buf, size_t capacity,
                                   size_t* length) {
  if (calib == nullptr || length == nullptr || (buf == nullptr && capacity > 0) ||
      calib->struct_size < imd::detail::kCalibV1Size)
    return IMD_STATUS_INVALID_VALUE;
  imd_perf_calib_t c;
  std::memset(&c, 0, sizeof c);
  std::memcpy(&c, calib, std::min<size_t>(calib->struct_size, sizeof c));
  if (calib->struct_size < imd::detail::kCalibV7Size && c.format == 2) c.format = 1;
  imd::detail::v11_pack_l2(&c, calib->struct_size);
  if (c.format == 2) imd::detail::hw_defaults(&c);  // v16: absent HW rows (v7..v13 caller)
  if (!imd::detail::calib_valid(c)) return IMD_STATUS_INVALID_VALUE;
  if (c.format == 1) imd::detail::to_format1_params(&c);
  for (const auto& [p, cap] : {std::pair<const char*, size_t>{c.gpu, sizeof c.gpu},
                               {c.date, sizeof c.date},
                               {c.version, sizeof c.version},
                               {c.clocks, sizeof c.clocks},
                               {c.notes, sizeof c.notes},
                               {c.library, sizeof c.library},  // v30 (§6c.12)
                               {c.scope, sizeof c.scope}}) {
    const size_t len = strnlen(p, cap);
    if (len == cap || std::memchr(p, '\n', len) != nullptr || std::memchr(p, '\r', len) != nullptr)
      return IMD_STATUS_INVALID_VALUE;  // unterminated, or not one line
  }
  return imd::detail::guarded([&] {
    const std::string s = imd::detail::format_calib(c);
    *length = s.size();
    if (capacity <= s.size()) return IMD_STATUS_INSUFFICIENT_WORKSPACE;
    std::memcpy(buf, s.c_str(), s.size() + 1);
    return IMD_STATUS_SUCCESS;
  });
}

imd_status_t imd_perf_predict(const imd_tensor_t* A, const imd_tensor_t* B, const imd_tensor_t* C,
                              const imd_options_t* options, const imd_packing_t* packing,
                              const imd_perf_request_t* request, const imd_perf_calib_t* calib,
                              imd_perf_t* out) {
  if (out == nullptr || out->struct_size < kPerfV1Size) return IMD_STATUS_INVALID_VALUE;
  imd::detail::Req q;
  if (!imd::detail::request_valid(request, &q)) return IMD_STATUS_INVALID_VALUE;
  imd_perf_t r;
  std::memset(&r, 0, sizeof r);
  r.struct_size = out->struct_size;
  r.status = imd::detail::guarded([&] {
    imd_perf_calib_t scratch;
    const imd_perf_calib_t* cal = nullptr;
    if (const imd_status_t st = imd::detail::resolve_calib(calib, &scratch, &cal);
        st != IMD_STATUS_SUCCESS)
      return st;
    return imd::detail::predict_contract(A, B, C, options, packing,
                                         imd::detail::k_align_sel(), q, *cal, &r);
  });
  return imd::detail::finish(r, out);
}

imd_status_t imd_perf_predict_pack(const imd_pack_desc_t* desc,
                                   const imd_perf_request_t* request,
                                   const imd_perf_calib_t* calib, imd_perf_t* out) {
  if (desc == nullptr || out == nullptr || out->struct_size < kPerfV1Size)
    return IMD_STATUS_INVALID_VALUE;
  imd::detail::Req q;
  if (!imd::detail::request_valid(request, &q)) return IMD_STATUS_INVALID_VALUE;
  q.flags = 0, q.k4 = -1;  // of the request only eps, regime, cache and clock are used
  imd_perf_t r;
  std::memset(&r, 0, sizeof r);
  r.struct_size = out->struct_size;
  r.status = imd::detail::guarded([&] {
    imd_perf_calib_t scratch;
    const imd_perf_calib_t* cal = nullptr;
    if (const imd_status_t st = imd::detail::resolve_calib(calib, &scratch, &cal);
        st != IMD_STATUS_SUCCESS)
      return st;
    return imd::detail::predict_pack(*desc, imd::detail::k_align_sel(), q, *cal, &r);
  });
  return imd::detail::finish(r, out);
}

imd_status_t imd_perf_predict_pack_piece(const imd_pack_desc_t* desc, const imd_piece_t* piece,
                                         const imd_perf_request_t* request,
                                         const imd_perf_calib_t* calib, imd_perf_t* out) {
  if (desc == nullptr || out == nullptr || out->struct_size < kPerfV1Size)
    return IMD_STATUS_INVALID_VALUE;
  imd::detail::Req q;
  if (!imd::detail::request_valid(request, &q)) return IMD_STATUS_INVALID_VALUE;
  q.flags = 0, q.k4 = -1;  // of the request only eps, regime, cache and clock are used
  imd_perf_t r;
  std::memset(&r, 0, sizeof r);
  r.struct_size = out->struct_size;
  r.status = imd::detail::guarded([&] {
    imd_perf_calib_t scratch;
    const imd_perf_calib_t* cal = nullptr;
    if (const imd_status_t st = imd::detail::resolve_calib(calib, &scratch, &cal);
        st != IMD_STATUS_SUCCESS)
      return st;
    return imd::detail::predict_pack_piece(*desc, piece, imd::detail::k_align_sel(), q, *cal, &r);
  });
  return imd::detail::finish(r, out);
}

imd_status_t imd_perf_predict_to_pack(const imd_tensor_t* A, const imd_tensor_t* B,
                                      const imd_tensor_t* C, const imd_options_t* options,
                                      const imd_packing_t* packing, const imd_pack_desc_t* reader,
                                      const imd_perf_request_t* request,
                                      const imd_perf_calib_t* calib, imd_perf_t* out) {
  // the query's first status (reader NULL), then the prediction's own arguments
  if (reader == nullptr || out == nullptr || out->struct_size < kPerfV1Size)
    return IMD_STATUS_INVALID_VALUE;
  imd::detail::Req q;
  if (!imd::detail::request_valid(request, &q) || q.flags != 0) return IMD_STATUS_INVALID_VALUE;
  imd_perf_t r;
  std::memset(&r, 0, sizeof r);
  r.struct_size = out->struct_size;
  r.status = imd::detail::guarded([&] {
    imd_perf_calib_t scratch;
    const imd_perf_calib_t* cal = nullptr;
    if (const imd_status_t st = imd::detail::resolve_calib(calib, &scratch, &cal);
        st != IMD_STATUS_SUCCESS)
      return st;
    return imd::detail::predict_to_pack(A, B, C, options, packing, *reader,
                                        imd::detail::k_align_sel(), q, *cal, &r);
  });
  return imd::detail::finish(r, out);
}

imd_status_t imd_perf_rank(const imd_tensor_t* A, const imd_tensor_t* B, const imd_tensor_t* C,
                           const imd_options_t* base, const imd_perf_rank_request_t* req,
                           const imd_perf_calib_t* calib, imd_perf_candidate_t* out,
                           int32_t capacity, int32_t* num_candidates) {
  using namespace imd::detail;
  if (A == nullptr || B == nullptr || C == nullptr || base == nullptr || req == nullptr ||
      num_candidates == nullptr || req->struct_size < kRankRequestV1Size || capacity < 0 ||
      (capacity > 0 && (out == nullptr || req->candidate_size < kCandidateV1Size)))
    return IMD_STATUS_INVALID_VALUE;
  // v16 (§6i.5): the modes mask (overrides base->mode and base->k_slab). modes = 0 (and a
  // version-8 request): the version-8 enumeration in the base's mode (EMULATE or DIRECT; N x g
  // x vec x packs); a HWGEMM base: HWGEMM alone (a version-8 request: INVALID_VALUE).
  const bool v16 = req->struct_size >= kRankRequestV16Size;
  int32_t modes = IMD_PERF_MODE_EMULATE;
  if (v16) {
    if ((req->modes & ~(IMD_PERF_MODE_EMULATE | IMD_PERF_MODE_DIRECT | IMD_PERF_MODE_HWGEMM)) != 0 ||
        req->k_slab_count < 0 || (req->k_slab_count > 0 && req->k_slabs == nullptr) ||
        (req->hw_flags & ~IMD_PERF_HW_FIT_SLAB) != 0 || req->reserved16 != 0)
      return IMD_STATUS_INVALID_VALUE;
    for (int32_t i = 0; i < req->k_slab_count; ++i)
      if (req->k_slabs[i] < 0) return IMD_STATUS_INVALID_VALUE;
    if (req->modes != 0) {
      modes = req->modes;
    } else if (base->struct_size >= sizeof(imd_options_t) && base->mode == IMD_HWGEMM) {
      modes = IMD_PERF_MODE_HWGEMM;  // EMULATE / DIRECT base: the version-8 enumeration
    }
    // A HWGEMM candidate's fields are version 16's.
    if ((modes & IMD_PERF_MODE_HWGEMM) && capacity > 0 && req->candidate_size < sizeof(imd_perf_candidate_t))
      return IMD_STATUS_INVALID_VALUE;
  }
  const bool emu = (modes & IMD_PERF_MODE_EMULATE) != 0;
  if ((emu && (req->num_moduli_count < 1 || req->num_moduli == nullptr)) ||
      req->num_moduli_count < 0 || (req->num_moduli_count > 0 && req->num_moduli == nullptr) ||
      req->residue_group_count < 0 ||
      (req->residue_group_count > 0 && req->residue_groups == nullptr) || req->reuse < 1 ||
      (req->vec_modes & ~(IMD_PERF_VEC_GENERATE | IMD_PERF_VEC_RESIDENT)) != 0 ||
      (req->pack_modes & ~(IMD_PERF_PACK_NONE | IMD_PERF_PACK_A | IMD_PERF_PACK_B |
                           IMD_PERF_PACK_AB)) != 0 ||
      (req->flags & ~IMD_PERF_BETA_NONZERO) != 0 || !eps_valid(req->eps_fraction))
    return IMD_STATUS_INVALID_VALUE;
  imd_options_t base_opts;  // host API 16: through struct_size, so each candidate copy is ours
  if (const imd_status_t st = read_options(base, &base_opts); st != IMD_STATUS_SUCCESS) return st;
  // v16 review: a version-8 request cannot rank HWGEMM (its candidates have no room for the
  // HWGEMM fields). modes = 0 keeps the version-8 enumeration for an EMULATE or DIRECT base.
  if (!v16 && base_opts.mode == IMD_HWGEMM) return IMD_STATUS_INVALID_VALUE;
  const bool legacy = !v16 || req->modes == 0;
  const int32_t legacy_mode = base_opts.mode == IMD_DIRECT ? IMD_DIRECT : IMD_EMULATE;
  Req q;
  q.flags = req->flags;
  int32_t order = IMD_PERF_ORDER_TIME;  // a version-6 request: the v6 order
  if (req->struct_size >= kRankRequestV7Size) {
    if (!v7_valid(req->regime, req->cache, req->clock_mhz) ||
        (req->order != IMD_PERF_ORDER_TIES_BY_FOOTPRINT && req->order != IMD_PERF_ORDER_TIME))
      return IMD_STATUS_INVALID_VALUE;
    q.regime = req->regime, q.cache = req->cache, q.clock = req->clock_mhz;
    order = req->order;
  }
  // v8 (§6f): the accuracy request; a target > 0 adds IMD_PERF_INFEASIBLE_ACCURACY.
  if (req->struct_size >= kRankRequestV8Size && !err_request_valid(req->accuracy, &q.err))
    return IMD_STATUS_INVALID_VALUE;
  for (int32_t i = 0; i < req->num_moduli_count; ++i)
    if (req->num_moduli[i] < 2 || req->num_moduli[i] > c::kNMax) return IMD_STATUS_INVALID_VALUE;
  for (int32_t i = 0; i < req->residue_group_count; ++i)
    if (req->residue_groups[i] < 1) return IMD_STATUS_INVALID_VALUE;
  return guarded([&] {
    imd_perf_calib_t scratch;
    const imd_perf_calib_t* calp = nullptr;
    if (const imd_status_t st = resolve_calib(calib, &scratch, &calp); st != IMD_STATUS_SUCCESS)
      return st;
    const imd_perf_calib_t& cal = *calp;
    // DESIGN §4b.5: one hook snapshot for every candidate's plan and packs.
    const KAlignSel sel = k_align_sel();
    const int32_t vec_mask = req->vec_modes != 0 ? req->vec_modes : IMD_PERF_VEC_GENERATE;
    const int32_t pack_mask = req->pack_modes != 0 ? req->pack_modes : IMD_PERF_PACK_NONE;
    struct Cand {
      imd_perf_candidate_t c;
      int64_t order;
    };
    std::vector<Cand> cands;
    // One candidate of options o (its mode, N, g, vec mode and k_slab set) and packing.
    const auto eval = [&](imd_options_t o, int32_t packed) -> Cand {
      Cand cd{};
      imd_perf_candidate_t& c = cd.c;
      cd.order = static_cast<int64_t>(cands.size());
      const bool em = o.mode == IMD_EMULATE || (legacy && o.mode == IMD_DIRECT);
      c.num_moduli = em ? o.num_moduli : 0, c.residue_group = em ? o.residue_group : 0;
      c.vec_mode = o.vec_mode, c.packed = packed;
      c.mode = o.mode, c.k_slab = o.k_slab, c.hw_tile = -1;
      // The packed operands' descriptors: the unpacked plan's orders (§6b.2).
      imd_pack_desc_t desc[2];
      std::vector<int32_t> labels[2];
      imd_status_t st = IMD_STATUS_SUCCESS;
      for (int x = 0; x < 2 && st == IMD_STATUS_SUCCESS; ++x) {
        if (!(packed & (1 << x))) continue;
        const imd_tensor_t* X = x == 0 ? A : B;
        labels[x].assign(static_cast<size_t>(std::max(X->rank, 1)), 0);
        std::memset(&desc[x], 0, sizeof desc[x]);
        desc[x].struct_size = sizeof desc[x];
        st = pack_desc_for(A, B, C, &o, sel, x, &desc[x], labels[x].data(),
                           static_cast<int32_t>(labels[x].size()));
      }
      const imd_packing_t packing = {(packed & 1) ? &desc[0] : nullptr,
                                     (packed & 2) ? &desc[1] : nullptr};
      imd_perf_t pr;
      std::memset(&pr, 0, sizeof pr);
      if (st == IMD_STATUS_SUCCESS)
        st = predict_contract(A, B, C, &o, packed ? &packing : nullptr, sel, q, cal,
                              &pr);
      double pack_s = 0, pack_lo = 0, pack_hi = 0;
      uint64_t pack_bytes = 0, pack_ws = 0;
      for (int x = 0; x < 2 && st == IMD_STATUS_SUCCESS; ++x) {
        if (!(packed & (1 << x))) continue;
        imd_perf_t pp;
        std::memset(&pp, 0, sizeof pp);
        st = predict_pack(desc[x], sel, q, cal, &pp);
        pack_s += pp.time_s;
        pack_lo += pp.time_lo_s;
        pack_hi += pp.time_hi_s;
        pack_bytes += pp.pack_bytes;
        pack_ws += pp.pack_ws_bytes;
      }
      c.status = st;
      if (st == IMD_STATUS_SUCCESS) {
        c.k4_config = pr.k4_config, c.dispatch = pr.dispatch;
        c.contract_s = pr.time_s, c.pack_s = pack_s;
        c.time_s = pr.time_s + pack_s / req->reuse;
        c.tflops_eq = c.time_s > 0 ? pr.flops_eq / c.time_s * 1e-12 : 0;
        c.eps_s = 0, c.eps_fraction = 0;  // v1.15 (§6c.1): no eps path
        c.workspace_bytes = pr.workspace_bytes;
        c.plan_device_bytes = pr.plan_device_bytes;
        c.pack_bytes = pack_bytes, c.pack_ws_bytes = pack_ws;
        uint64_t total = 0;
        const bool fits = add_u64(c.workspace_bytes, c.plan_device_bytes, &total) &&
                          add_u64(total, pack_bytes, &total) && add_u64(total, pack_ws, &total);
        c.total_bytes = fits ? total : UINT64_MAX;
        if (!(req->budget_bytes == 0 || c.total_bytes <= req->budget_bytes))
          c.infeasible |= IMD_PERF_INFEASIBLE_BUDGET;
        c.kernel_launches = pr.kernel_launches;
        c.time_lo_s = pr.time_lo_s + pack_lo / req->reuse;
        c.time_hi_s = pr.time_hi_s + pack_hi / req->reuse;
        c.clock_mhz = pr.clock_mhz, c.power_w = pr.power_w;
        // v8 (§6f): the contract's estimates (predict_contract, the request's accuracy)
        c.err_bound = pr.err_bound, c.err_typical = pr.err_typical;
        c.err_status = pr.err_status;
        c.uncalibrated_phases = pr.uncalibrated_phases;  // v16
        c.hw_tile = pr.hw_tile, c.hw_slab = pr.hw_slab, c.hw_slabs = pr.hw_slabs;
        if (pr.err_status == IMD_ERR_MISSED) c.infeasible |= IMD_PERF_INFEASIBLE_ACCURACY;
      } else {
        c.infeasible = IMD_PERF_INFEASIBLE_STATUS;
        c.err_bound = c.err_typical = std::numeric_limits<double>::infinity();  // no plan
      }
      c.feasible = c.infeasible == 0 ? 1 : 0;
      return cd;
    };
    const auto vec_on = [&](int32_t vec) {
      return (vec_mask & (vec == IMD_VEC_GENERATE ? IMD_PERF_VEC_GENERATE : IMD_PERF_VEC_RESIDENT)) != 0;
    };
    const auto push = [&](Cand cd) {
      cd.order = static_cast<int64_t>(cands.size());
      cands.push_back(cd);
    };
    for (int32_t ni = 0; emu && ni < req->num_moduli_count; ++ni) {
      const int32_t N = req->num_moduli[ni];
      std::vector<int32_t> gs;
      if (req->residue_group_count == 0)
        for (int32_t g = 1; g <= N; ++g) gs.push_back(g);
      else
        for (int32_t i = 0; i < req->residue_group_count; ++i)
          if (req->residue_groups[i] <= N) gs.push_back(req->residue_groups[i]);
      for (const int32_t g : gs)
        for (const int32_t vec : {IMD_VEC_GENERATE, IMD_VEC_RESIDENT}) {
          if (!vec_on(vec)) continue;
          for (const int32_t pm : {IMD_PERF_PACK_NONE, IMD_PERF_PACK_A, IMD_PERF_PACK_B,
                                   IMD_PERF_PACK_AB}) {
            if (!(pack_mask & pm)) continue;
            const int32_t packed = pm == IMD_PERF_PACK_NONE ? 0
                                   : pm == IMD_PERF_PACK_A  ? 1
                                   : pm == IMD_PERF_PACK_B  ? 2
                                                            : 3;
            imd_options_t o = base_opts;
            o.mode = legacy ? legacy_mode : IMD_EMULATE, o.k_slab = 0;
            o.num_moduli = N, o.residue_group = g, o.vec_mode = vec;
            push(eval(o, packed));
          }
        }
    }
    // v16 (§6i.5): DIRECT and HWGEMM ignore N, g and the pack modes (a valid N is kept so the
    // options validate); one candidate per vec mode (HWGEMM: per vec mode and k_slab).
    imd_options_t nat = base_opts;
    if (nat.num_moduli < c::kNMin || nat.num_moduli > c::kNMax) nat.num_moduli = c::kNMin;
    nat.residue_group = 0;
    if (modes & IMD_PERF_MODE_DIRECT)
      for (const int32_t vec : {IMD_VEC_GENERATE, IMD_VEC_RESIDENT}) {
        if (!vec_on(vec)) continue;
        imd_options_t o = nat;
        o.mode = IMD_DIRECT, o.k_slab = 0, o.vec_mode = vec;
        push(eval(o, 0));
      }
    if (modes & IMD_PERF_MODE_HWGEMM) {
      std::vector<int64_t> slabs;
      if (v16 && req->k_slab_count > 0) slabs.assign(req->k_slabs, req->k_slabs + req->k_slab_count);
      else slabs.push_back(0);
      bool vec_matters = true;  // a fully affine call builds no vectors: one candidate
      int64_t k_full = 0;
      {
        imd_options_t o = nat;
        // with a slab: a k over the one-GEMM limit (§6i.6) is valid only in slabs
        o.mode = IMD_HWGEMM, o.k_slab = kHwQ, o.vec_mode = IMD_VEC_GENERATE;
        Analysis an;
        ExecPlan e;
        if (analyze_with(A, B, C, &o, sel, nullptr, &an) == IMD_STATUS_SUCCESS &&
            plan_data(an, &e) == IMD_STATUS_SUCCESS) {
          if (e.path == Path::kHwGemm && e.hw.fully_affine()) vec_matters = false;
          k_full = e.k;
        }
      }
      for (const int32_t vec : {IMD_VEC_GENERATE, IMD_VEC_RESIDENT}) {
        if (!vec_on(vec)) continue;
        std::vector<int64_t> seen_L;  // k_slab values that run the same slab length: one
        const auto add = [&](int64_t ks) -> const Cand* {
          imd_options_t o = nat;
          o.mode = IMD_HWGEMM, o.k_slab = ks, o.vec_mode = vec;
          Cand cd = eval(o, 0);
          if (cd.c.status == IMD_STATUS_SUCCESS) {
            for (const int64_t L : seen_L)
              if (L == cd.c.hw_slab) return nullptr;
            seen_L.push_back(cd.c.hw_slab);
          }
          push(cd);
          return &cands.back();
        };
        for (const int64_t ks : slabs) add(ks);
        // IMD_PERF_HW_FIT_SLAB: the largest slab whose candidate fits the budget. The footprint
        // is affine in L (PA / PB by one slab, §6i.3): its slope from L = 16 and 32, the
        // closed-form L, then checked and stepped by 16 to the largest that fits.
        if (v16 && (req->hw_flags & IMD_PERF_HW_FIT_SLAB) && req->budget_bytes > 0 && k_full > 32) {
          imd_options_t o16 = nat, o32 = nat;
          o16.mode = o32.mode = IMD_HWGEMM, o16.vec_mode = o32.vec_mode = vec;
          o16.k_slab = 16, o32.k_slab = 32;
          const Cand a = eval(o16, 0), b2 = eval(o32, 0);
          if (a.c.status == IMD_STATUS_SUCCESS && b2.c.status == IMD_STATUS_SUCCESS &&
              b2.c.total_bytes > a.c.total_bytes && a.c.total_bytes <= req->budget_bytes) {
            const double slope = static_cast<double>(b2.c.total_bytes - a.c.total_bytes) / 16;
            const double room = static_cast<double>(req->budget_bytes - a.c.total_bytes);
            const int64_t top = k_full > kHwMaxK ? kHwMaxK : (k_full + 15) / 16 * 16;
            int64_t L = 16 + 16 * static_cast<int64_t>(std::floor(
                                      std::min(room / slope, static_cast<double>(top)) / 16));
            L = std::min(L, top);
            // The line is exact up to 256 bytes of alignment per pack (spec/params.py
            // cert_hw_workspace): step down to a fitting L, then up while L + 16 still fits.
            const auto fits = [&](int64_t len) {
              imd_options_t o = nat;
              o.mode = IMD_HWGEMM, o.k_slab = len, o.vec_mode = vec;
              const Cand t = eval(o, 0);
              return t.c.status == IMD_STATUS_SUCCESS && t.c.total_bytes <= req->budget_bytes;
            };
            for (int it = 0; it < 64 && L > 16 && !fits(L); ++it) L -= 16;
            for (int it = 0; it < 64 && L + 16 <= top && fits(L + 16); ++it) L += 16;
            if (fits(L)) add(L);
          } else if (k_full > kHwMaxK && a.c.status == IMD_STATUS_SUCCESS &&
                     a.c.total_bytes <= req->budget_bytes) {
            add(kHwMaxK);  // nothing packed: the footprint has no L, only the limit needs slabs
          }
        }
        if (!vec_matters) break;
      }
    }
    // The v6 order: feasible by time, then infeasible SUCCESS by time, then the rest in
    // enumeration order.
    const auto rank_of = [](const imd_perf_candidate_t& c) {
      return c.status != IMD_STATUS_SUCCESS ? 2 : c.feasible ? 0 : 1;
    };
    const auto tail = [](const imd_perf_candidate_t& x, const imd_perf_candidate_t& y) {
      if (x.num_moduli != y.num_moduli) return x.num_moduli < y.num_moduli;
      if (x.residue_group != y.residue_group) return x.residue_group < y.residue_group;
      if (x.vec_mode != y.vec_mode) return x.vec_mode < y.vec_mode;
      if (x.packed != y.packed) return x.packed < y.packed;
      if (x.mode != y.mode) return x.mode < y.mode;  // v16
      return x.k_slab < y.k_slab;
    };
    std::stable_sort(cands.begin(), cands.end(), [&](const Cand& x, const Cand& y) {
      const int rx = rank_of(x.c), ry = rank_of(y.c);
      if (rx != ry) return rx < ry;
      if (rx == 2) return x.order < y.order;
      if (x.c.time_s != y.c.time_s) return x.c.time_s < y.c.time_s;
      if (x.c.total_bytes != y.c.total_bytes) return x.c.total_bytes < y.c.total_bytes;
      return tail(x.c, y.c);
    });
    for (size_t i = 0; i < cands.size(); ++i) cands[i].c.raw_rank = static_cast<int32_t>(i);
    // v7 (DESIGN §6c.1 "Prediction intervals and ties"): in every order, the feasible
    // candidates within tie_ratio x the best's time are ties; ORDER_TIES_BY_FOOTPRINT puts them
    // first, by footprint. (A time ratio, not band overlap: candidates of one contraction share
    // most of the model's error, and overlapping 80 % bands tied candidates 1.2-1.4x apart.)
    if (!cands.empty() && rank_of(cands[0].c) == 0) {
      const double best_tie = cands[0].c.time_s * cal.tie_ratio;
      for (Cand& cd : cands)
        cd.c.tie = rank_of(cd.c) == 0 && cd.c.time_s <= best_tie ? 1 : 0;
      if (order == IMD_PERF_ORDER_TIES_BY_FOOTPRINT)
        std::stable_sort(cands.begin(), cands.end(), [&](const Cand& x, const Cand& y) {
          if (x.c.tie != y.c.tie) return x.c.tie > y.c.tie;
          if (!x.c.tie) return x.c.raw_rank < y.c.raw_rank;
          if (x.c.total_bytes != y.c.total_bytes) return x.c.total_bytes < y.c.total_bytes;
          if (x.c.time_s != y.c.time_s) return x.c.time_s < y.c.time_s;
          return tail(x.c, y.c);
        });
    }
    const size_t n = cands.size();
    if (n > static_cast<size_t>(INT32_MAX)) return IMD_STATUS_INVALID_VALUE;
    auto* dst = reinterpret_cast<unsigned char*>(out);
    for (size_t i = 0; i < std::min(n, static_cast<size_t>(capacity)); ++i)
      std::memcpy(dst + i * req->candidate_size, &cands[i].c,
                  std::min<size_t>(req->candidate_size, sizeof(imd_perf_candidate_t)));
    *num_candidates = static_cast<int32_t>(n);
    return IMD_STATUS_SUCCESS;
  });
}

}  // extern "C"
