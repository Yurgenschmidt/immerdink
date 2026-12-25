# Permuting an FP64 tensor while it arrives in chunks (design note)

**What.** A tensor arrives on the GPU in blocks (*chunks*), for example from host memory. Each chunk
sits in a small FP64 buffer and is written to its place in a destination tensor whose indices are
stored in another order. No encoding happens here; the result is plain FP64.

**Why.** Reordering the indices after the whole tensor has arrived needs two full copies on the GPU.
Reordering chunk by chunk needs the destination plus one or two small buffers.

**Status.** Experimental prototype: one kernel, not tuned, interface not frozen. Both calls are declared in a
header of their own, `include/immerdink/immerdink_experimental.h`, which the main headers do not include;
the host API number does not cover them. They become public only when a caller needs them.

## Terms

- **Mode**: one dimension of a tensor. **Extent**: its length. **Stride**: the distance in memory, in
  elements, between neighbours along it. The *order* of the indices in memory is just their strides.
- **Chunk**: a rectangular block: a start and an extent for every mode of the destination.
- **Row** (encoding only): all contracted elements for one combination of the other indices. A row
  shares one scale when it is encoded into a **pack**, immerdink's INT8 form of an operand.

## The calls

    imd_permute_chunk_layout(dst, chunk, &out)             host only, no GPU: legal? which addresses?
    imd_permute_chunk(dst, chunk, X, Y, stream)            enqueue the copy of one chunk

`dst` (an `imd_tensor_t`) describes the whole destination. `chunk` holds `start`, `extent` and `stride`
per mode of `dst`, in an
`imd_piece_t`, the type that packing in pieces (issue 82) also uses, with the same `struct_size` rule. `X` points to the chunk's first
element, `Y` to element (0, ..., 0) of the destination. For every index i inside the chunk:

    Y[sum_d (start_d + i_d) * dst.stride_d] = X[sum_d i_d * chunk.stride_d]        (bits copied)

Example: A(a,b,c) arrives in blocks of c, stored with c fastest; Y must have a fastest. Then
`dst.stride = {1, na, na*nb}`, and a chunk has `start = {0, 0, c0}`, `extent = {na, nb, nc}`,
`stride = {nb*nc, nc, 1}`.

**Any rectangle is legal.** An element depends on nothing but its own source, so a chunk may cut any
index, in any order, unlike a pack, where a piece must hold complete rows that are consecutive in the pack.

| case | behaviour |
|---|---|
| negative strides, gaps between elements | allowed on both sides |
| extent 1 | no effect; its stride is ignored |
| extent 0 | legal, nothing is touched |
| chunk stride 0 | allowed: one source element is repeated (it is only read) |
| two destination elements at one address | refused, by the stride rule immerdink uses for an output C |
| the same label twice in `dst` | refused (NOT_SUPPORTED). In a contraction it means "the diagonal"; here every mode is an index of its own. For a diagonal, pass one mode with the sum of the strides |
| labels otherwise | not used; `label` may be NULL |

**Limits.** Neighbouring modes that are contiguous on both sides are merged. At most 16 may remain
after that, else NOT_SUPPORTED. Offsets and element counts must fit in 64 bits; there is no 2^31 limit
(`test_64bit` copies between rows more than 2^31 elements apart).

## Who owns what

- **The caller** owns the buffers, all transfers, streams and events. The call only launches a kernel:
  no allocation, no synchronization, no workspace.
- **Order:** the copy into `X` must come before the call, and the next copy into the same buffer after
  it (same stream, or an event). Reads of `Y` come after all chunks.
- **Streams:** chunks that do not overlap in the destination may run at the same time. If two overlap,
  the one ordered last counts; without an order the result is undefined.
- **Aliasing:** the address ranges of the chunk buffer and of the chunk's target may not overlap
  (ALIASING). This compares whole ranges, so interleaved buffers are refused too. In-place permutation
  is not supported.

**A missing chunk is silent.** A pack has a flag byte per row, so a missing piece gives NaN. Plain FP64
has no such place: elements that no chunk wrote keep their old contents, and no status reports it. A
caller who wants protection fills `Y` with NaN first (`cudaMemsetAsync(Y, 0xFF, bytes)`, at device
memory speed) and checks the result, or keeps a record of the chunks that arrived.

## What limits the speed

Moving one chunk of V bytes costs V over the link, and V read plus V written in GPU memory.

| card | link, one way | device memory | link time per GB | permute per GB, at memory speed |
|---|---|---|---|---|
| RTX 4090 | about 21 GB/s (PCIe 4) | 1,008 GB/s | 48 ms | 2.0 ms |
| H100 / H200 | about 55 GB/s (PCIe 5) | 3,350 / 4,800 GB/s | 18 ms | 0.6 / 0.4 ms |

The link is the limiter by a factor of 20 to 40. A permute at even a third of the memory speed is
hidden behind the next transfer, which is why the prototype is not tuned. Speed matters only when the
chunks are already on the GPU. (Link rates are measured with pinned host memory: the RTX 4090 of the measurements below, and an H200 at 55 GB/s. The H100 is assumed to match the H200. Memory rates are nominal.)

On an H200, streaming 2.1 GB in chunks through `tests/stream_permute_example.c` (NaN fill, permute and encode) took 39.5 ms against 39.2 ms for the copies alone at N = 8, and 39.4 against 39.1 ms at N = 14 (measured).

## When you do not need this

`imd_contract` and `imd_pack_piece` accept any strides. Do not permute first if the data is used

- **once**, in a contraction: pass the chunk's strides to `imd_contract`;
- **as a pack**: `imd_pack_piece` reads any layout and writes the pack's own order.

Do not permute either if the chunk already has the **index order of the destination**. Then one strided
copy from the host, `cudaMemcpy2DAsync` (or `cudaMemcpy3DAsync`), puts it in its place, without a chunk
buffer and without this kernel, also when the chunk cuts a contracted index (`docs/NOTES-82.md`,
"Chunks that are not complete rows").

cuTENSOR's tensor permutation is the general, tuned alternative for a program that already links
cuTENSOR.

This call is useful when the FP64 tensor itself is kept in a new order: to make the contracted indices
contiguous for many later calls, to feed other software, or to assemble complete rows (below).

## The kernel

A separate small kernel, `permute_chunk` in `src/permute.cu`. Those that exist do not fit:

| kernel | why not |
|---|---|
| `hw_pack_kernel`, `hw_pack_rows_kernel` (`src/hwgemm.cu`) | write only their own contiguous row layout with padding, and need index tables in a workspace |
| their faster versions and `hw_copy_c_kernel` (PR #123, not merged) | same limits; the last one reads a fixed layout |

Depending on them would add a workspace and wait for PR #123. The *method* is reused: one block of 256
threads handles a tile of up to 1,024 elements, spanned by the fastest mode of the destination and the
fastest mode of the source. Threads read along the source's fast mode, transpose the tile in shared
memory and write along the destination's, so both sides touch whole cache lines. If both sides have
the same fastest mode, the tile is copied directly. Offsets of the other modes are computed once per
tile. If permuting on the device ever matters, the pipelined loads of PR #123 are the next step.

**Prediction, written before measuring (RTX 4090, 1 GB).** The limiter is device memory. Against a
plain device-to-device copy: same order 0.9 of its speed; a transposed matrix 0.8; a reversed
three-index tensor 0.7, because its tiles jump between memory pages.

**Measured** (RTX 4090, medians of 7, two runs within 0.5 %; rates count the bytes moved once;
`tests/test_permute.py --time`):

| case | GB/s | of the plain copy | predicted |
|---|---|---|---|
| device-to-device copy | 459 | 1 | 1 |
| same order | 459 | 1.00 | 0.9 |
| matrix transpose, 11180 x 11180 | 422 | 0.92 | 0.8 |
| reversed three modes, 500^3 | 437 | 0.95 | 0.7 |

Device memory is the limiter, as expected. The predictions were too low: jumping between pages cost
little for these shapes (inferred from the small loss, not traced). Against 21 GB/s of PCIe, a permute
takes about 5 % of the transfer's time. Small chunks and modes of only 2 or 3 elements, which leave
part of a tile empty, were tested for correctness only, not timed.

## Step 3: encoding and permuting together

**Most of it exists.** `imd_pack_piece` encodes and permutes in one pass: the piece buffer may have any
strides, and the pack stores rows in the order the caller gives. The FP64 chunk can be dropped at once.

**The one gap** is a chunk that cuts a contracted index. Each row has one scale, taken from the sum of the
squares of its values (DESIGN §3.2), so no residue can be written before the whole row has been seen. Two ways to close it, for E
elements of FP64, N residue bytes per element, and buffers that are small:

| | (a) permute into complete rows, then encode | (b) two passes: row maxima, then encode |
|---|---|---|
| how | gather chunks into a staging tensor holding a block of complete rows; `imd_pack_piece`; reuse it | pass 1 keeps the sum of squares and the flag per row; pass 2 sends the data again and encodes with the final scale |
| link traffic | 8 E once | 8 E **twice** |
| GPU memory | N E + staging: 8 E / p if rows arrive in p groups, **8 E if every chunk touches all rows** | N E + a few bytes per row |
| new code | none beyond this call | new encode kernels that take a given scale and write part of a row; specification and proof work |
| same bits as one pack | yes: the encoder sees complete rows | must be shown: the sum must give the same scale when it is gathered in parts |

The worst case for (a) is data produced strictly along the contracted index: staging is then the whole
tensor, and the peak is (8 + N) E, the same as without chunks. If the *host* holds the whole tensor,
neither is needed: it can send the chunks by rows instead, through a strided copy.

**Recommendation.** Use (a) where rows arrive in groups; it needs only the two existing calls
(`tests/stream_permute_example.c`; `docs/NOTES-82.md`, "Chunks that are not complete rows"). Choose
chunks by rows where the host holds the tensor. Do not build (b) until a caller has data that arrives
only along the contracted index, is too large for staging, and can be sent twice. If other bits within a
known error bound are acceptable, such data needs neither: use one pack per range of the contracted index
(`docs/NOTES-82.md`, "One pack per K band").

## Not done

No TLA+ model, no Python wrapper, no time prediction, no graph-capture test, no run on H100. On H200 the tests and the streaming example ran, but the kernel was not tuned or compared across shapes there.
