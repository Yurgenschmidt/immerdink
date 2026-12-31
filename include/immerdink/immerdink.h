/* immerdink: TBLIS-style FP64 tensor contractions via Ozaki scheme II on INT8 tensor cores.
 *
 *   C[I,J,L] <- alpha * sum_K A[I,K,L] * B[K,J,L] + beta * C[I,J,L]
 *
 * C ABI of docs/DESIGN.md §6 (ctypes-friendly: plain structs, int32/int64/pointers only).
 * Semantics, statuses and their precedence: DESIGN §5 and §6; workspace: DESIGN §4a. */
#ifndef IMMERDINK_IMMERDINK_H
#define IMMERDINK_IMMERDINK_H

#include <stddef.h>
#include <stdint.h>

#include <cuda_runtime_api.h> /* cudaStream_t */

/* The CUDA-free part of the ABI (libimmerdink_host, DESIGN §6a): statuses, options,
 * imd_tensor_t, imd_options_t, imd_workspace_size, imd_status_string and the host queries
 * (imd_workspace_layout, imd_plan_bytes, imd_lowering). */
#include "immerdink/immerdink_host.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct imd_handle_st* imd_handle_t;
typedef struct imd_plan_st* imd_plan_t;

/* Device status (issue 18, docs/NOTES-18.md). imd_device_info classifies the CURRENT device (the one
 * cudaGetDevice reports, as imd_plan_create does): the device class, which table set it gets and how
 * well it matches (imd_device_select), and what kind of code every kernel of the library runs as
 * there (cudaFuncGetAttributes on each: this loads them all, once per device, and the answer is
 * cached). info->status says whether plans can be made (IMD_PLAN_UNSUPPORTED: no) and how (NATIVE,
 * APPROXIMATE, RECOMPILED); failing_kernel and cuda_error say why not. SUCCESS, INVALID_VALUE
 * (NULL, or info->struct_size < sizeof(imd_device_info_t)), CUDA_ERROR (the device could not be
 * examined). The handle is only checked for NULL. */
IMD_API imd_status_t imd_device_info(imd_handle_t handle, imd_device_info_t* info);
/* The same for a plan: the device and table set it was made with, plus its K4 configuration
 * (info->k4_config). A plan is never UNSUPPORTED (imd_plan_create returns NOT_SUPPORTED instead).
 * A plan of an empty GEMM touches no CUDA: its info is zero (only struct_size set). Only imd_plan_create
 * checks the device: imd_pack_create and imd_contract_packed on an unusable device fail at launch with
 * the raw CUDA error. Both functions keep the caller's struct_size field. */
IMD_API imd_status_t imd_plan_info(imd_plan_t plan, imd_device_info_t* info);

/* Library context (DESIGN §6 lifecycle). */
IMD_API imd_status_t imd_create(imd_handle_t* handle);
IMD_API imd_status_t imd_destroy(imd_handle_t handle);

/* Lowering, legality (§5 rows 1-5), RN acceptance (§3.2), the K4 GEMM parameters and
 * (IMD_VEC_RESIDENT) the plan's device scatter vectors. Thread safety and lifetime: DESIGN
 * §6. With IMD_VEC_GENERATE a plan may be destroyed once every imd_contract using it has
 * returned; with IMD_VEC_RESIDENT synchronize those calls' streams first. */
IMD_API imd_status_t imd_plan_create(imd_handle_t handle, const imd_tensor_t* A,
                                     const imd_tensor_t* B, const imd_tensor_t* C,
                                     const imd_options_t* options, imd_plan_t* plan);
IMD_API imd_status_t imd_plan_destroy(imd_plan_t plan);

/* Device bytes the plan owns (DESIGN §4a, v1.2): 8 (2m + 2n + 2k + 3b) with
 * IMD_VEC_RESIDENT and a non-empty output, else 0. Equal to imd_plan_bytes (immerdink_host.h)
 * for the same arguments, which answers without a plan or a GPU. */
IMD_API imd_status_t imd_plan_device_bytes(imd_plan_t plan, size_t* bytes);

/* Enqueue the contraction on `stream`: no host synchronization, no allocation, no write to
 * the plan (one plan may serve several threads and streams at once). The workspace
 * (ws_bytes >= imd_workspace_size, 256-byte aligned) belongs to at most one in-flight
 * call.
 * Kernels of your own that you launch on `stream` with programmatic dependent launch
 * (cudaLaunchAttributeProgrammaticStreamSerialization) may start before the work in front of
 * them is done. Each of their blocks must call cudaGridDependencySynchronize() before it
 * touches memory of a call and before it triggers or exits, even if it touches none (DESIGN §6). */
IMD_API imd_status_t imd_contract(imd_plan_t plan, double alpha, const double* A,
                                  const double* B, double beta, double* C, void* ws,
                                  size_t ws_bytes, cudaStream_t stream);

/* ---- Packed operands (DESIGN v1.7 §6b) --------------------------------------------------
 * imd_pack writes one operand X, scaled and reduced to all N residue planes (the §6b.4
 * layout, immerdink_host.h), into caller-owned device memory; plans created against the
 * pack (imd_plan_create_packed) read it with imd_contract_packed instead of scaling and
 * packing X themselves, and adopt its canonical orders. */
typedef struct imd_pack_s* imd_pack_t; /* immutable host object: the key and the layout */

/* imd_pack_layout's statuses (immerdink_host.h); ALLOC_FAILED (the host object). Copies the
 * descriptor (O(rank)); no device work. The device current at this call selects the kernels
 * imd_pack runs (speed only: the packed bytes are the same on every device), so create the
 * handle on the device that will pack. The handle is immutable: any number of threads may
 * pass it to imd_pack, imd_plan_create_packed and imd_contract_packed concurrently; it may
 * be destroyed once every call that was passed it has returned (no GPU work reads it). */
IMD_API imd_status_t imd_pack_create(imd_handle_t handle, const imd_pack_desc_t* desc,
                                     imd_pack_t* pack);
IMD_API imd_status_t imd_pack_destroy(imd_pack_t pack);
/* The packed buffer's bytes (§6b.4) and the workspace imd_pack needs (either may be NULL).
 * pack_bytes is nondecreasing in N from host API 13 on (DESIGN §6a F2); pack_ws_bytes is not
 * covered by that promise. */
IMD_API imd_status_t imd_pack_bytes(imd_pack_t pack, size_t* pack_bytes, size_t* pack_ws_bytes);
/* Pack X (the FP64 operand the descriptor describes) into `packed` on `stream`. Checks, in
 * order: null pointers (pack; X and packed when pack_bytes > 0; ws when pack_ws_bytes > 0)
 * -> INVALID_VALUE; pack_bytes = 0 -> SUCCESS, nothing touched; ALIASING (packed vs X; ws vs
 * X or packed); MISALIGNED (X 8 bytes, packed and ws 256); packed_bytes < pack_bytes or
 * ws_bytes < pack_ws_bytes -> INSUFFICIENT_WORKSPACE. Then it only launches kernels (two):
 * no allocation, no synchronization, capture-safe. Every byte of [packed, packed +
 * pack_bytes) is written, and no byte beyond pack_bytes is (guaranteed from host API 13 on,
 * DESIGN §6a F3). The caller orders the packed buffer: contracts that read it after this
 * call (stream order or an event), a re-pack or free after them. */
IMD_API imd_status_t imd_pack(imd_pack_t pack, const double* X, void* packed,
                              size_t packed_bytes, void* ws, size_t ws_bytes,
                              cudaStream_t stream);

/* Packing in pieces (DESIGN §6b.12): the same packed bytes as one imd_pack, but X never has to be
 * in GPU memory as a whole. Call imd_pack_begin once per fill, then imd_pack_piece for pieces that
 * together cover X, in any order (imd_pack_piece_layout in immerdink_host.h says which pieces are
 * legal and what workspace each needs). Both only launch kernels: no GPU allocation, no
 * synchronization, capture-safe.
 *
 * The caller orders, by stream or event: begin before the pieces of its fill; pieces that share a
 * row one after the other (the last one counts); begin and all pieces before any contraction that
 * reads the pack; every earlier call on the packed buffer before the next begin; and a piece
 * before its FP64 buffer or workspace is reused. Pieces without a common row may run at the same
 * time on several streams, each with its own workspace. The library does not detect a violation,
 * and the result can be a wrong finite number.
 *
 * X is known only by its indices here. So the plan must describe the operand with the same modes
 * in the same order, extents and strides as the pack descriptor; a plan that exchanges two modes
 * can match the pack's key and give wrong numbers.
 *
 * imd_pack_begin marks every row "never packed": an output that uses a row no piece has filled is
 * NaN. It is needed before every fill, also when a buffer is refilled. Checks, in order: pack
 * NULL, packed NULL with pack_bytes > 0, or X's strides break the rule C's must obey (sorted by |stride|,
 * each |stride| exceeds the span of the faster modes, so every element has its own address; DESIGN
 * §5 row 4, repeated labels merged) -> INVALID_VALUE; an empty pack -> SUCCESS; MISALIGNED (packed 256 bytes);
 * packed_bytes < pack_bytes -> INSUFFICIENT_WORKSPACE. One kernel. */
/* Compile-time mark (DESIGN §6b.12, host API 25): imd_pack_begin and imd_pack_piece exist here,
 * imd_pack_piece_layout and imd_perf_predict_pack_piece in immerdink_host.h. Undefined in libraries
 * without them. */
#define IMD_FEATURE_PACK_PIECES 1
IMD_API imd_status_t imd_pack_begin(imd_pack_t pack, void* packed, size_t packed_bytes,
                                    cudaStream_t stream);
/* Encode one piece into the rows it fills; no other byte of `packed` is written. X points to the
 * piece's first element (index `start`), in a buffer with the piece's own strides. Checks, in
 * order: pack, piece or an array NULL, a too small struct_size, rank, X's strides (as
 * imd_pack_begin), the range, overflow of the piece's strides -> INVALID_VALUE (non-zero bytes of
 * *piece beyond the size this library knows -> NOT_SUPPORTED); an empty piece or pack -> SUCCESS,
 * nothing touched; a contracted mode cut or rows that are not consecutive -> NOT_SUPPORTED; X,
 * packed or ws NULL -> INVALID_VALUE; ALIASING (the piece's buffer, ws, and the whole packed
 * buffer, pairwise); MISALIGNED (X 8 bytes, packed and ws 256); packed_bytes < pack_bytes (of the
 * whole pack) or ws_bytes < the piece's ws_bytes -> INSUFFICIENT_WORKSPACE. Two kernels.
 * ALLOC_FAILED: no host memory for the O(rank) tables of the call. */
IMD_API imd_status_t imd_pack_piece(imd_pack_t pack, const imd_piece_t* piece, const double* X,
                                    void* packed, size_t packed_bytes, void* ws, size_t ws_bytes,
                                    cudaStream_t stream);

/* imd_plan_create with packed operands (NULL pack: that operand is packed in-line; both NULL:
 * imd_plan_create): its statuses, then PACK_MISMATCH (the pack does not fit the plan:
 * imd_lowering_packed's pack_mismatch says why), then the §3.2 RN acceptance. The plan
 * adopts the packs' canonical orders and copies their keys; it keeps no reference to the
 * handles. options.num_moduli and rounding must be the packs'. */
IMD_API imd_status_t imd_plan_create_packed(imd_handle_t handle, const imd_tensor_t* A,
                                            const imd_tensor_t* B, const imd_tensor_t* C,
                                            const imd_options_t* options, imd_pack_t packA,
                                            imd_pack_t packB, imd_plan_t* plan);

/* One operand of imd_contract_packed. */
typedef struct {
  const double* data;   /* the FP64 operand; may be NULL for a packed slot of an IMD_EMULATE
                           plan ("Without the FP64 data" below)                             */
  const void* packed;   /* imd_pack's output for a packed slot of the plan, else NULL       */
  size_t packed_bytes;  /* bytes at `packed`                                                */
  imd_pack_t pack;      /* packed slot: a handle whose key equals the plan's (any handle of
                           the same pack descriptor); in-line slot: NULL                    */
} imd_operand_t;

/* imd_contract for a plan from imd_plan_create_packed. Checks, in order:
 *   1. A or B NULL -> INVALID_VALUE; an in-line slot with packed or pack non-NULL, or a
 *      packed slot whose pack is NULL or has another key -> PACK_MISMATCH;
 *   2. C NULL; ws NULL when the workspace size is > 0; `data` NULL when alpha != 0 and k != 0,
 *      except for a packed slot of an IMD_EMULATE plan; a packed slot's `packed` NULL when it
 *      is read (alpha != 0, k != 0, the emulated GEMM, pack_bytes > 0) -> INVALID_VALUE;
 *   3. an empty output -> SUCCESS, nothing touched;
 *   4. ALIASING: C vs A.data, B.data and the packed buffers [packed, packed + pack_bytes);
 *      the workspace vs all of those and C (packed buffers may overlap each other and the
 *      FP64 operands: all are only read). A NULL `data` has no bytes;
 *   5. MISALIGNED (packed buffers 256 bytes);
 *   6. ws_bytes < the packed plan's workspace size (imd_workspace_size_packed), or a
 *      non-NULL packed with packed_bytes < pack_bytes -> INSUFFICIENT_WORKSPACE.
 * Then as imd_contract (no allocation, no synchronization, capture-safe); the packed
 * buffers are only read, so any number of in-flight calls may read one. imd_contract on a
 * plan with a packed slot returns PACK_MISMATCH.
 *
 * Without the FP64 data (DESIGN §6b.12). A row of an operand is all its contracted elements for
 * one combination of kept and batch indices; an output is the product of one row of A and one
 * row of B. An output whose two rows are finite never reads `data`. If one of them, packed or
 * in-line, holds an Inf or NaN, the output is recomputed from the FP64 values of both; when a
 * `data` it would need is NULL, it is NaN instead, also where the recomputed value would be an
 * Inf. Other outputs keep the same bits. No status reports this: the call returns before the GPU
 * has run (the pack's flag bytes show which rows are affected, immerdink_host.h).
 * The memory of the FP64 operand may be reused, also for C, once imd_pack and every contraction
 * that was given its address have completed, or are ordered before the reuse. */
/* Compile-time mark of the above (DESIGN §6b.12, host API 24): imd_contract_packed accepts data = NULL
 * for a packed slot of an IMD_EMULATE plan. Undefined in libraries without it. */
#define IMD_FEATURE_PACKED_NO_DATA 1
IMD_API imd_status_t imd_contract_packed(imd_plan_t plan, double alpha, const imd_operand_t* A,
                                         const imd_operand_t* B, double beta, double* C,
                                         void* ws, size_t ws_bytes, cudaStream_t stream);

/* A product written as a reader's pack (DESIGN §6j, host API 26). imd_contract_to_pack computes
 * the plan's contraction and writes, instead of C in FP64, the pack of C under the descriptor of
 * `reader` (a later contraction that reads C as a packed operand): exactly the bytes of
 *     imd_contract(plan, 1.0, A, B, 0.0, C, ...);  imd_pack(reader, C, packed, ...)
 * with no FP64 C. Scope: IMD_EMULATE, N from 2 to 8, IMD_RN; imd_output_pack_layout
 * (immerdink_host.h) says whether a call is allowed, its pack_bytes and its workspace. A and B are
 * passed as to imd_contract_packed (the plan may be from imd_plan_create or
 * imd_plan_create_packed). It returns NOT_SUPPORTED for a call outside that scope (the query's
 * reason), and the caller falls back to the two calls. No allocation, no synchronization. */
#define IMD_FEATURE_CONTRACT_TO_PACK 1
IMD_API imd_status_t imd_contract_to_pack(imd_plan_t plan, const imd_operand_t* A,
                                          const imd_operand_t* B, imd_pack_t reader, void* packed,
                                          size_t packed_bytes, void* ws, size_t ws_bytes,
                                          cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* IMMERDINK_IMMERDINK_H */
