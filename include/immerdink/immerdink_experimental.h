/* EXPERIMENTAL calls of immerdink: opt-in, not part of the versioned API. They may change or go away
 * at any time, and IMD_HOST_API_VERSION does not cover them. immerdink.h and immerdink_host.h do not
 * include this header. It needs no CUDA header (a cudaStream_t is a struct CUstream_st*).
 *
 * Permuting an FP64 tensor chunk by chunk (docs/NOTES-PERMUTE.md). A chunk is a rectangular block of
 * a destination tensor, held in an FP64 buffer of its own. It is described by an imd_piece_t whose
 * modes are the destination's; unlike a piece of a pack it may cut any mode. */
#ifndef IMMERDINK_IMMERDINK_EXPERIMENTAL_H
#define IMMERDINK_IMMERDINK_EXPERIMENTAL_H

#include "immerdink/immerdink_host.h"

struct CUstream_st; /* cudaStream_t = struct CUstream_st* */

#ifdef __cplusplus
extern "C" {
#endif

#define IMD_EXPERIMENTAL_PERMUTE_CHUNK 1
typedef struct {
  uint32_t struct_size; /* in: sizeof(imd_chunk_layout_t) as the caller compiled it         */
  int32_t modes;        /* modes left after dropping extent 1 and merging contiguous ones   */
  int64_t elements;     /* elements the chunk copies                                        */
  int64_t src_lo, src_hi; /* it reads X[src_lo .. src_hi] (elements, inclusive; X = the chunk's
                             first element); 0, -1 for an empty chunk                       */
  int64_t dst_lo, dst_hi; /* it writes within Y[dst_lo .. dst_hi] (Y = element (0, ..., 0)) */
} imd_chunk_layout_t;
enum { IMD_CHUNK_MAX_MODES = 16 };
/* Is the chunk legal, and which addresses does it touch? Any rectangle inside `dst` is. dst->label
 * may be NULL. INVALID_VALUE: an argument or struct_size, a range outside `dst`, two elements of
 * `dst` at one address (§5 row 4's stride rule), an overflow of int64. NOT_SUPPORTED: non-zero
 * bytes of `chunk` beyond the size the library knows (a field of a later version, as
 * imd_pack_piece), a label twice in `dst`, or more than IMD_CHUNK_MAX_MODES modes left. `out` is
 * written on SUCCESS. */
IMD_API imd_status_t imd_permute_chunk_layout(const imd_tensor_t* dst, const imd_piece_t* chunk,
                                              imd_chunk_layout_t* out);

/* In libimmerdink (the CUDA library): copy one chunk of an FP64 tensor from its buffer X (any
 * strides) to its place in the destination Y, which may order the indices differently. Bits are
 * copied. Checks, in order: imd_permute_chunk_layout's statuses; an empty chunk -> SUCCESS, nothing
 * touched; X or Y NULL -> INVALID_VALUE; ALIASING (the address range read against the range
 * written); MISALIGNED (8 bytes). Then it only launches one kernel: no workspace, no allocation, no
 * synchronization. The caller orders the calls against its transfers. Elements that no chunk writes
 * keep their old contents, and nothing reports them. */
IMD_API imd_status_t imd_permute_chunk(const imd_tensor_t* dst, const imd_piece_t* chunk,
                                       const double* X, double* Y, struct CUstream_st* stream);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* IMMERDINK_IMMERDINK_EXPERIMENTAL_H */
