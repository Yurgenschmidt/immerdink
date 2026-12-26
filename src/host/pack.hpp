// Packed operands (DESIGN v1.7 §6b, ROADMAP D1): the pack descriptor's lowering and
// statuses (§6b.3, §6b.5), the byte layout of formats 1 and 2 (§6b.4, v1.13 §4b: k_hat =
// ceil(k)_16 / ceil(k)_64, the pack's format is AUTO(k) of its k), the compatibility key (§6b.2)
// and the plan's view of a pack. CUDA-free; part of libimmerdink_host, the single source of
// truth of every pack size, key and status (libimmerdink's imd_pack_create / imd_pack /
// imd_plan_create_packed use exactly these functions).
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "export.hpp"
#include "k_hat.hpp"
#include "immerdink/immerdink_host.h"

namespace imd::detail {

// v1.13 §4b: there is no single pack format any more. A pack's format is that of its resolved
// A (k_hat.hpp pack_format_of); a plan's slot key carries the plan's own format.
// The pack's label classes (§6b.1): K contracted, L batch, R rows.
enum : int { kPackK = 0, kPackL = 1, kPackR = 2 };
// Regions of the packed buffer (§6b.4), in layout order.
enum : int { kPackSig = 0, kPackFlag = 1, kPackRes = 2 };

// §6b.4: sig (2 b r), flag (b r), res (N b r k_hat + (ceil(r)_16 - r) k_hat) at 256-aligned
// offsets, k_hat = ceil(k)_A with A = k_align (16: format 1, 64: format 2; the caller passes
// the resolved A); total = the sum of the aligned sizes; all 0 when b r k = 0. nullopt when a
// size or the total exceeds uint64 (INVALID_VALUE) or k_align is not 16 or 64.
struct PackLayout {
  uint64_t offset[3] = {0, 0, 0}, bytes[3] = {0, 0, 0};
  uint64_t total = 0;
};
IMD_HOST_INTERNAL std::optional<PackLayout> pack_layout(int64_t b, int64_t r, int64_t k, int N,
                                                       int32_t k_align);

// imd_pack's workspace (an implementation choice, §6b.5 pack_ws_bytes): X's scatter vectors
// (rows r, k-bar k, batches b; int64): 8 (r + k + b) aligned to 256; 0 for an empty pack.
// nullopt on uint64 overflow.
IMD_HOST_INTERNAL std::optional<uint64_t> pack_ws_bytes(int64_t b, int64_t r, int64_t k);

// One fused mode of X in a pack class: extent and X's stride (elements).
struct PackMode {
  int64_t extent = 0, stride = 0;
};

// What imd_pack_layout / imd_pack_create derive from a descriptor.
struct PackLowered {
  bool lowered = false;  // the sizes and the layout are valid (SUCCESS or NOT_SUPPORTED)
  int N = 0;
  int32_t rounding = IMD_RN;
  int64_t b = 0, r = 0, k = 0, k_hat = 0;
  int32_t k_align = 0;  // v1.13 §4b: the pack's resolved A (k_align_of(k), once): 16 or 64
  int64_t format = 0;   // its format word (1 = A16, 2 = A64), key word 0
  uint64_t kappa = 0;  // ceil(sqrt(k)), 0 for k = 0
  PackLayout layout;
  uint64_t ws_bytes = 0;
  // SUCCESS only: per class (kPackK, kPackL, kPackR) the kept labels (extent != 1) in the
  // pack's canonical order (first fastest) and X's modes fused over X's strides alone.
  std::vector<int32_t> order[3];
  std::vector<PackMode> fused[3];
  std::vector<int64_t> key;  // §6b.2 compatibility key
  bool one_address = false;  // §6b.12: no two elements of a non-empty X share an address (§5 row 4
                             // after merging repeated labels; true for an empty pack)
};

// imd_pack_layout's status and lowering of a descriptor: INVALID_VALUE (argument, label-list
// and §5 rows 1 / 5 checks on X alone, layout overflow), then NOT_SUPPORTED (§6b.3: K empty
// after lowering; RN, k >= 2 and kappa >= T), else SUCCESS. AUTO orders each class by
// (|merged stride|, first position in X's labels); GIVEN takes the lists' order. Extent-1
// labels are dropped (§5 step 4); a repeated label of X is a diagonal (strides summed).
// The pack's A is sel.of(k) (DESIGN §4b.5: sel is the API call's one hook snapshot); the
// overload without sel takes the snapshot itself (an entry point packing one descriptor).
IMD_HOST_INTERNAL imd_status_t pack_lower(const imd_pack_desc_t& d, const KAlignSel& sel,
                                          PackLowered* out);
IMD_HOST_INTERNAL imd_status_t pack_lower(const imd_pack_desc_t& d, PackLowered* out);

// §6b.12 (issue 82): a piece of X, for a SUCCESS pack_lower `pl` of the tensor X. Returns the status
// (checks 1 to 4 of imd_pack_piece): INVALID_VALUE (an argument, X's addresses, the range, row 5 on
// the piece's strides), SUCCESS for an empty piece or pack (rows = 0), NOT_SUPPORTED (bytes of a
// later struct version; CUTS_K, NOT_A_RUN: then mode, start and extent are set). spec/PackPieces.tla
// RunRule, Enclose; oracle piece_layout.
struct PieceLowered {
  int32_t reason = IMD_PIECE_OK, mode = -1;
  int64_t first_row = 0, rows = 0;      // the pack's rows the piece fills
  std::vector<int64_t> start, extent;   // refused: the smallest legal piece around it
  PackLowered view;  // rows > 0: the piece as a pack of its own for pack_exec (b, r, fused modes over the
                     // piece's strides and ws_bytes are the piece's; N, k, k_hat and the orders the pack's)
};
// The struct_size rule of the input struct imd_piece_t (§6b.12), also for a chunk (permute.cpp):
// INVALID_VALUE for NULL or a size below the first version's; NOT_SUPPORTED for non-zero bytes beyond
// the size this library knows (a field of a later version).
IMD_HOST_INTERNAL imd_status_t piece_struct_status(const imd_piece_t* piece);
IMD_HOST_INTERNAL imd_status_t piece_lower(const imd_tensor_t& X, const PackLowered& pl,
                                           const imd_piece_t* piece, PieceLowered* out);

// The §6b.2 key: FORMAT (the pack's own, or for a plan's slot key the plan's), N, rounding
// (IMD_RN 0 / IMD_TRUNC 1), b, r, k, then for the classes L, R, K (in that order) the number
// of fused modes followed by (extent, stride) per mode.
IMD_HOST_INTERNAL std::vector<int64_t> pack_key(int64_t format, int N, int32_t rounding,
                                                int64_t b, int64_t r,
                                                int64_t k, const std::vector<PackMode>& L,
                                                const std::vector<PackMode>& R,
                                                const std::vector<PackMode>& K);
// X's modes of one class fused over X's strides alone: consecutive modes merge iff
// s' = s e (§6b.2 key part 4).
IMD_HOST_INTERNAL void pack_fuse_append(std::vector<PackMode>& f, int64_t extent, int64_t stride);
// FNV-1a (64-bit) over the key words as little-endian int64 bytes (key_digest; diagnostics).
IMD_HOST_INTERNAL uint64_t key_digest(const std::vector<int64_t>& key);
// 0 if the keys are equal, else the IMD_PACK_MISMATCH_* reason of the first differing word
// after word 0 (by the slot key's structure): MODULI, ROUNDING, EXTENTS (b, r, k, mode counts
// and extents; one key a prefix of the other) or STRIDES; FORMAT only when word 0 is the one
// difference (v1.13 §4b.5: the format is compared last; oracle key_mismatch). An unknown
// format word is analyze_packed's earlier check.
IMD_HOST_INTERNAL int32_t key_mismatch(const std::vector<int64_t>& slot,
                                       const std::vector<int64_t>& pack);

// v1.26 §6j: the IMD_OUTPUT_PACK_* reason of writing a plan's output C as the pack of `reader`
// (pl, the reader's SUCCESS lowering of the tensor X), in this order: MODULI (N > 8, or the
// reader's N), ROUNDING (the plan or the reader not RN), NO_W (mode not EMULATE, or k <= 1),
// MODES (X is not C by position, or repeats a label), ROW_LENGTH (the reader's k > 2^24); else
// OK. `options` are the plan's resolved options and k its post-lowering k. imd_output_pack_layout
// and imd_contract_to_pack use this one rule.
constexpr int kToPackSmallMaxModuli = 6;                   // K6S runs in K6's place up to there (§6j "Small N")
constexpr int kToPackMaxModuli = 8;                        // P < 2^64: X fits one int64 (PROOFS L8a)
constexpr int64_t kToPackMaxRowLength = int64_t{1} << 24;  // L8c is certified up to there
IMD_HOST_INTERNAL int32_t output_pack_reason(const imd_options_t& options, int64_t k,
                                             const imd_tensor_t& C, const imd_tensor_t& X,
                                             const PackLowered& pl);

// v1.26 §6j: K6's two per-call doubles for N moduli (2..8) and the reader's row length k (1..2^24),
// as spec/to_pack.py plan_doubles computes them in exact integers: rho = RN((2T - kappa)^2 / (4 P^2)),
// kappa = ceil(sqrt(k)), and Ahat, the smallest double >= B (isqrt(k 2^120) + 1) 2^-124 >= B sqrt(k) 2^-64
// (B = b_num / b_den, constants.hpp kToPack). False outside those ranges, or if kappa >= T (no such plan).
IMD_HOST_INTERNAL bool to_pack_doubles(int N, int64_t k, double* rho, double* ahat);
// §6j "Small N": K6S's per-call double RN((2T - kappa)^2 / 4) (spec/to_pack.py rho4); same domain.
IMD_HOST_INTERNAL double to_pack_rho4(int N, int64_t k);

// v1.26 §6j: whether K6 reads its group records tg (spec/to_pack.py k6_group_records): every
// k-bar's W offset, sigma index and tau index fits int32. tv is the reader's K0 description (its K
// class, tv.first[2] .. + tv.count[2], with the writer's three units as strides). Each entry is a
// sum over those modes of digit x unit, so with every unit >= 0 the largest is the sum of
// (extent - 1) unit. A negative unit (none today) on a mode of extent >= 2 keeps the vectors.
struct VecDesc;
IMD_HOST_INTERNAL bool to_pack_group_records_fit(const VecDesc& tv);

// DESIGN §6j "How it runs": the descriptor of the index vectors tv for K6P's generator. Class 0
// (I) holds the reader's row modes, its R labels then its L labels (row q = lambda r + rho, each
// class first fastest), class 2 (K) its k-bar modes. A reader label at position p is C's mode p;
// one step of it adds, by the writer's post-swap class of that mode and its radix there (the
// product of the extents before it in the class's order):
//   I: (radix n_hat, radix, 0)   J: (radix, 0, radix)   L: (radix m n_hat, radix m, radix n)
// to (W offset, sigma index, tau index). lw and e: the writer's lowering and plan data; C its
// output, X the reader's tensor (MODES: mode p of X is mode p of C), pl the reader's lowering.
// False if a label is in no writer class (not reached: every C mode of extent >= 2 is in I, J or
// L, and MODES makes the reader's tensor C). imd_output_pack_layout and imd_contract_to_pack
// build it with this one function.
struct ExecPlan;
struct Lowered;
IMD_HOST_INTERNAL bool to_pack_vectors(const Lowered& lw, const ExecPlan& e, const imd_tensor_t& C,
                                       const imd_tensor_t& X, const PackLowered& pl, VecDesc* out);

// Host API 27 (§6j): K6's load (IMD_OUTPUT_PACK_LOAD_*) for the index vectors' descriptor tv, and
// run = the extent of the reader's fastest K mode on the WORD and SHIFT loads (0 on BYTE). SHIFT
// when that mode has units (1, 0, 1), i.e. it is the writer's fastest output mode; WORD when
// moreover its extent and the W unit of every other mode of tv are multiples of 4; BYTE
// otherwise. The query reports it and the launch uses it.
struct ToPackLoad {
  int32_t load = IMD_OUTPUT_PACK_LOAD_BYTE;
  int64_t run = 0;
};
IMD_HOST_INTERNAL ToPackLoad to_pack_load(const VecDesc& tv);

// A pack as a plan sees it (imd_pack_t's copy, or a host query's descriptor): the labels of
// the pack's X by mode position (they map onto the plan's X by position) and its lowering.
struct PackSource {
  int32_t rank = 0;
  const int32_t* label = nullptr;
  const PackLowered* pl = nullptr;
};

}  // namespace imd::detail
