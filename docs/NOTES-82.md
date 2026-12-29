# Issue 82: pack an operand in pieces (design note)

**What.** Encode ("pack") blocks of rows of an operand one after another into a single packed buffer, each from a small FP64 buffer, and contract without the FP64 operand.

**Why.** Today the whole FP64 operand must be on the GPU to pack it, and must stay there for the contraction. FP64 operands take 24-49 % of the memory of the large coupled-cluster calls we looked at.

This note is the contract between immerdink and its main caller, the planner ehrenfest2. Status: built. The functions are declared in `include/immerdink/immerdink.h` and `immerdink_host.h`; the design is in DESIGN §6b.12.

## Terms

- **Modulus and residue:** immerdink turns FP64 values into integers and keeps only their remainders (residues) modulo N small numbers (moduli), which fit in INT8. One INT8 matrix product (GEMM) runs per modulus, and the exact integer result is put together from the N remainders at the end.
- **Pack:** one FP64 operand already encoded for the INT8 GEMMs: for each row a scale and a flag byte, then N planes of INT8 residues.
- **Row:** all contracted elements that belong to one combination of kept and batch indices. A row has one scale, so it must be encoded whole.
- **Piece:** a block of complete rows that are also consecutive in the pack (point 1 of "The seven points" has the exact rule), held in its own small FP64 buffer on the GPU.
- **Chunk:** any rectangular block of the operand, as it arrives. It may hold only parts of rows; then it is not a piece.
- **Staging block:** an FP64 buffer on the GPU in which chunks are gathered into complete rows.
- **Stream and event** (CUDA): a stream is a queue of GPU work that runs in order; work on different streams may overlap. An event marks a point in one stream, and another stream can wait for it.
- **In-line call:** today's `imd_contract`, which encodes both operands itself.
- **Label and mode:** a mode is one dimension of a tensor; its label is the index name (a, b, Q).
- **Plan:** the prepared form of one contraction: labels, extents, strides and options.
- **K alignment:** rows are stored with their length rounded up to a multiple of 16 or 64.
- **Fast and older GEMM:** on H100 and H200 immerdink has two kernels for the INT8 GEMM. The fast one uses the `wgmma` instructions; the older one uses `mma.sync` and works for every shape. Both give the same bits.

## Who decides what

| ehrenfest2 | immerdink |
|---|---|
| which tensor is packed, and N | the byte layout inside a pack |
| g (residue planes per GEMM group), chosen per contraction; the same pack serves every g | kernel choice |
| where the pack and the piece buffers live, and when they are freed | which piece boundaries are legal |
| piece boundaries (among the legal ones) and their order | exact sizes and predicted times |
| the storage layout (strides) of the tensor and of each piece buffer | correct results for every legal layout; which layouts are faster |
| streams, events and all transfers | no transfers, GPU allocation or synchronization in these calls |

## The calls

    imd_pack_begin(pack, packed, packed_bytes, stream)                       once per fill
    imd_pack_piece(pack, piece, X, packed, packed_bytes, ws, ws_bytes, stream)  once per piece
    imd_contract_packed(...)   exists; new: data = NULL is allowed for an operand whose pack the plan reads

`piece` holds the start, extent and buffer strides for each mode of the tensor. `X` points to the first element of the piece. The whole tensor never has to exist in memory; the pack descriptor only describes it.

## The seven points

**1. Is a split legal?** A host query, `imd_pack_piece_layout` (no GPU), answers yes, or no with the reason and the mode that caused it. Rule: a piece contains every contracted index, and its rows are consecutive in the pack. With the kept and batch labels listed from fastest to slowest in the pack's order, that means complete labels, then one range, then single indices. On "no", the query also returns the smallest legal block that contains the requested one.

**2. Exact sizes before allocation.** Pack bytes: `imd_pack_layout` (exists). Workspace of a piece: `imd_pack_piece_layout` (new). Workspace of the contraction: `imd_workspace_size_packed` (exists).

**3. Predicted time.** A new host query, `imd_perf_predict_pack_piece`, for `begin` and for a piece; `imd_perf_predict` for the contraction (exists). Pieces on one stream run one after the other, so their times add up. Transfers are not included. On an RTX 4090 the query put all measured piece sizes in the right order, except where they differed by less than 2 %, and apart from very small pieces its times were 0.78 to 1.20 times the measured ones. For H200 and for H100 (the card named "NVIDIA H100 80GB HBM3") there are first, approximate tables, which also tell contiguous from split contracted indices (DESIGN §6c.11, `imd_perf_calib_for_device`). Any other card of that generation uses the H200 table, marked as another card's. The H100 table predicts split operands too fast: 0.72 to 0.90 of the measured time. With the RTX 4090 table the model is about a third too low for one long pack read across rows, and it does not see whether the contracted index is contiguous: do not use that table to choose piece layouts.

**4. What a pack is tied to.** N, rounding, the label classes and their orders, the extents, the strides in the descriptor, and the K alignment. A contraction that does not match returns `IMD_STATUS_PACK_MISMATCH` with a reason, as today. A pack is not tied to g, to the A or B role, or to the GPU class: the bytes are the same on every card. Use one descriptor for the pack and for the plan's operand: the same modes in the same order, with the same extents and strides. The label numbers may differ. They are matched by position: mode 1 of the pack is mode 1 of the operand, and so on, one to one and with the same classes (kept, contracted, batch). So one pack of B serves both operands of V(a c b d) = B(a c Q) B(b d Q). **The library cannot detect two kept modes that are exchanged between pack and operand, and without the FP64 data the result is then a wrong finite number.** Its strides must give every element its own address; `begin`, `piece` and the query will refuse others, because two different row orders could otherwise look the same.

**5. State rules.**
- `begin` is required before every fill, including a refill. It marks every row "not packed".
- Missing piece: every output that uses a missing row is NaN, whether or not FP64 data is passed. It is never a plausible number.
- Order: any. Pieces with different rows may run on several streams, each with its own workspace.
- Same rows sent twice: allowed if the second is ordered after the first; the last one counts. Overlapping pieces running at the same time are a caller error.
- The FP64 buffer and the workspace of a piece may be reused once that piece's work on its stream has finished: later work on the same stream, or an event recorded after the call.
- The caller must order `begin` before the pieces of its fill, `begin` and all pieces before any contraction that reads the pack, and every earlier call on the packed buffer before the next `begin`. The last rule includes the pieces of a fill that was given up. **The library does not detect a violation, and the result can be a wrong finite number.**
- The C library keeps no record of which pieces arrived. In Python, a `PackedBuffer` does: it refuses to contract an incomplete pack. It also refuses a refill without `begin`, but only once a contraction was given the complete pack (or after `imd_pack`). Before that, a new piece looks like a repeated one, so call `begin` yourself after giving up a fill. Raw pointers are not checked.

**6. Inf and NaN without the FP64 data.** Passing `data = NULL` is the opt-in. Outputs whose A row or B column is flagged become NaN; all others keep exactly the bits of the call with data. No status reports this, because the call returns before the GPU runs. To find out, check the result or a norm. To find the cause, read the pack's flag bytes, one per row at a public offset: 0 good, 1 held Inf or NaN, 2 never packed. An in-line operand that is flagged in the same output also leads to NaN. `data = NULL` is refused where the FP64 is always needed: in-line operands, and plans that run in native FP64.

**7. The test that defines correct.** (a) `begin` plus pieces that cover the tensor writes the same bytes as one `imd_pack`. (b) The contraction gives the same output bits as the in-line call, except the NaN cases in point 6. In ehrenfest2: the same energies and amplitudes, bit for bit, at the same tiles.

## The first user: two ladder intermediates

"V" stands for two different tensors in ehrenfest2's H200 plans. Tests, the probe and the demonstration cover both. Indices are written slowest first, so the last one is contiguous in memory.

| plan | built as | read with | kept | contracted | contiguous form |
|---|---|---|---|---|---|
| dimer QZ, dimer TZ (N=8), benzene QZ (N=6) | V(a c b d) = B(a c Q) B(b d Q) | t2(i j c d) | a, b | c, d | (a b c d) |
| benzene aug-QZ (N=8) | T(i j c b Q) = t2(i j c d) B(b d Q) | B(a c Q) | i, j, b | c, Q | (i j b c Q) |

Both can be built in blocks along b. That needs b as the slowest row label of the pack, which the caller chooses with `IMD_PACK_ORDER_GIVEN` (exists, and stays).

## Shapes that change from tile to tile

- A pack handle and a plan belong to one shape. A contraction with other extents, also smaller ones, returns `PACK_MISMATCH`.
- The memory can be reused: any packed buffer that is large enough serves a smaller pack after a new `begin`.
- Cost per new shape on the RTX 4090, once the kernels are loaded: 1.3 us for a pack handle, 8.4 us for a packed plan (medians of 59 shapes). Older records show about 0.5 ms per plan on H200 and H100, possibly with first-use costs; the probe measures it there.
- Any row count is legal. H100 and H200 serve a pack in the GEMM's B role with the fast GEMM whatever its row count (since 2026-12-25; docs/NOTES-22.md). The B200 GEMM still refuses one whose row count is not a multiple of 16 and leaves it to the older GEMM: the same bits, only slower, never an error.

## Finding a broken order

- On one stream, the GPU runs the calls in program order, so a contraction issued before the last piece gives NaN. Wrong finite numbers come from work that overlaps (several streams, or a copy on another stream that refills a piece buffer too early), or from a forgotten `begin` together with a forgotten piece.
- A copy that overwrites a piece buffer too early shows up as NaN with the fill under "Debug aid" in the streaming guide. Try that first.
- For the other cases, run once with a synchronization after every copy, piece and contraction, and compare with the normal run. Correct runs are bit-identical, so any difference is an ordering error. An error that does not show up in that run stays hidden. The comparison does not find a forgotten `begin`: both runs then give the same wrong result. The record of a Python `PackedBuffer` finds it if the old pack was contracted before the refill (point 5).
- Version 1 has no checking mode in the library: it does not see the caller's copies or events.

## Storage layout

Layout is a speed choice, never a requirement. ehrenfest2 should be able to optimize it, but cannot always guarantee a good one, and its support for choosing layouts may come later.

- immerdink accepts any strides of a piece buffer. The packed bytes do not depend on them.
- Contiguous contracted indices are faster on H100 and H200, because the fast loading path needs them. Exactly: the contracted indices form one block with stride 1, in the order the pack uses for them, and the piece starts at a 16-byte aligned address. In three plans, the contiguous layout saved 20 to 28 % of the time to build and read the two forms of V on an H200, and 21 to 28 % on an H100 (two of the plans cut smaller there, to fit its memory).
- The piece buffer may have another layout than the tensor, so one good layout there is enough, where ehrenfest2 can produce it.
- With the H100 and H200 tables, the time prediction tells the two layouts apart, so that a planner can choose.

## Streaming guide

This is the main use: an operand sits in host memory, or arrives block by block. Each block is copied to the GPU, encoded, and its FP64 copy is dropped. `tests/stream_encode_example.c` is a complete C program for it, with two fills back to back. It stores the operand in the pack's own order, so nothing is transposed.

**Do you need pieces?** They save GPU memory, not time. They pay off when all of these hold:

1. the operand is read by several contractions; for a single read, contract ordinary FP64 tiles;
2. those contractions need more of it than one block; otherwise one ordinary `imd_pack` per block, then `data = NULL`, is simpler;
3. the conversion sets the memory peak. `imd_pack` needs the FP64 operand and its pack together, 8 + N bytes per element. Pieces need the pack and the staging buffers. If a later contraction needs more than 8 + N bytes per element anyway, the peak does not fall.

**The pattern.** Two FP64 buffers, one stream for copies (`copy`), one for encoding (`enc`), and two events per buffer s:

    imd_pack_begin(..., enc)
    for each block i, with s = i mod 2:
        copy:  wait encoded[s];  copy block i into fp64[s];  record copied[s]
        enc:   wait copied[s];  imd_pack_piece(fp64[s]);  record encoded[s]
    imd_contract_packed(data = NULL, ..., enc)

- Always wait for `encoded[s]`, also for the first blocks. Before the event's first record the wait does nothing. In a refill, the last pieces of the previous fill may still read the buffers.
- Copies need not wait for `begin`, because they do not touch the pack. Only the pieces must come after it.
- All pieces on one stream share one workspace, and a contraction on that stream needs no further event.
- If the blocks first go through pinned host buffers, the host must wait for `copied[s]` (`cudaEventSynchronize`) before it overwrites the pinned buffer s, also for the first blocks of a refill.
- `begin` must also wait for every earlier contraction that reads the old contents of the pack.
- On an idle GPU the transfer is the slow stage, not the encoding. Pinned memory, and more than one thread for a staging copy on the host, matter more than the piece size, as long as the pieces fill the GPU ("Advice for callers"). Measured on an H200 with `tests/stream_encode_example.c` (2.1 GB): the copy from pinned memory took 38.9 ms and encoding 2.3 ms at N = 8 (2.7 ms at N = 14); the streamed whole took 39.1 ms. With one host thread staging into pinned buffers, the copy took about 163 ms.
- So send FP64 and encode on the GPU. A pack sent over the link instead is no smaller than the FP64 data at N = 8 and larger above it, and encoding it again from FP64 costs much less than one crossing.

**Checking a fill.** `imd_pack_piece` returns before the GPU has run, so it cannot report what the data held. Each row has one flag byte in the pack, at the `flag` region of `imd_pack_layout_t`: 0 means packed and finite, 1 that the row holds an Inf or NaN, 2 that no piece wrote it. A caller that must not discover this as NaN in an output reads the flag bytes once after the last piece: all zero means every row was packed and was finite. It does **not** find a block copied too early, too late or twice, a band that was never contracted, or two exchanged modes.

**Mistakes that give a wrong finite number and no error**

| mistake | protection |
|---|---|
| the next block is copied into an FP64 buffer before its piece has finished | the wait for `encoded[s]` |
| a chunk of a staging block never arrives ("Chunks that are not complete rows") | the NaN fill before each group |
| a chunk of one group is put into the staging block after the next group has started: it came late, or twice | close a group only when all its chunks are in, and drop later ones; **the NaN fill does not help** |
| with one pack per K band, the contraction of one band is left out | the caller's loop over the bands |
| a contraction runs while pieces of the same pack are still running | same stream, or an event after the last piece |
| `begin` and a piece are both forgotten on a refill: the old rows stay | always `begin`; Python's `PackedBuffer` refuses this once the old pack was contracted |
| a wrong block of the right shape, or the wrong pack of equal shape | the caller's bookkeeping; the library cannot see it |
| two kept modes exchanged between the pack descriptor and the plan | use one descriptor for both |

A forgotten piece after a proper `begin` is safe: its outputs are NaN.

**Debug aid.** Fill the FP64 buffer with NaN (bytes 0xFF) directly after each piece, **on the piece's stream**, and record `encoded[s]` after the fill. A piece that reads its buffer before the new block has arrived then gives NaN instead of old values. On the copy stream, the fill could overtake the piece and cause the error it should find.

It also finds a copy that comes too early. What such a copy wrote before the piece had read it is wiped by the fill, so the NaN appears in the outputs of the **next** block in that buffer. The block that was read wrongly stays finite. Two conditions: the fill covers the whole buffer, and all pieces that use the buffer are on one stream. It does not find a pinned host buffer that was overwritten too early. (`test_early_refill` in `tests/test_python_device.py` makes the mistake on purpose.)

### Chunks that are not complete rows

A row can be encoded only once all of it is there, because its scale comes from the sum of the squares of its values (DESIGN §3.2). So the path depends on how the data arrives. Below, E is the number of elements, and N the number of moduli, which is also the bytes per element of the pack.

| the data arrives as | path | GPU memory while filling, plus small chunk buffers |
|---|---|---|
| complete, consecutive rows, in any index order | `imd_pack_piece` on the chunk itself: it transposes while it encodes | N E |
| parts of rows (a contracted index is cut), but one group of rows is complete before the next starts; p groups | each chunk goes to its place in a staging block; `imd_pack_piece` encodes the block; the next group reuses it | N E + 8 E / p |
| parts of every row until the end | the second path with p = 1: staging is the whole tensor | N E + 8 E |
| the same, and other bits within a known error bound are acceptable | "One pack per K band" below: no staging | N E |

How a chunk gets to its place in the staging block depends on its index order:

- **The order of the staging block:** one strided copy from host memory, and no chunk buffer. For X(b, a, c) with c contiguous, a chunk that holds c0 to c1 goes there with one `cudaMemcpy2DAsync`: width (c1 - c0) * 8 bytes, destination pitch nc * 8 bytes, one line per pair (b, a). `cudaMemcpy3DAsync` covers one more index. Enqueue it on the `work` stream of the recipe below, so that it runs after the NaN fill and before `imd_pack_piece`. The link is then idle while a group is encoded; two staging blocks should avoid that (not measured).
- **Another order:** copy it into a chunk buffer on the GPU, then `imd_permute_chunk` (experimental: `immerdink_experimental.h`, `docs/NOTES-PERMUTE.md`). This call is C only: there is no Python wrapper yet.

A chunk that holds complete rows which are not consecutive in the pack is refused with `NOT_SUPPORTED`. Split it into several pieces, or stage it.

If the host holds the whole tensor, it can choose the order of sending, so that the first or second path applies.

The second path with `imd_permute_chunk`, and the chunk buffers handled as in "The pattern" above:

    imd_pack_begin(..., work)
    for each group of rows:
        work:  fill the staging block with NaN (bytes 0xFF)
        for each chunk:   copy:  copy it into a chunk buffer;   work:  imd_permute_chunk(staging block, chunk)
        work:  imd_pack_piece(staging block)
    imd_contract_packed(data = NULL, ..., work)

- **The NaN fill is needed, not a debug aid.** The staging block still holds the previous group. Without the fill, a chunk that never arrives leaves old numbers in its rows, and the result is wrong but finite. With it, exactly the outputs of those rows are NaN. Python's `PackedBuffer` record cannot see such a hole: it counts pieces, not chunks.
- **The fill covers only chunks that never arrive.** A chunk carries no group number. If it is permuted after its group was encoded, but before the next fill, its own rows are NaN, which is safe. If it comes after the next group's chunk for the same place, or is sent a second time then, it overwrites that group's values, and nothing is NaN (`test_late_chunk` in `tests/test_permute.py`).
- One stream (`work`) for the fill, the permutes and the encoding needs no events for the staging block.
- One staging block is enough. On an RTX 4090 (2.1 GB, N = 8, 16 groups of 4 chunks, pinned memory) the copies alone took 103.2 to 104.7 ms and the whole stream 103.4 to 105.2 ms; the GPU work alone takes 12.6 ms. A second staging block, encoded on a stream of its own, gained nothing.
- The staging block should have the contracted indices contiguous, in the pack's order: that is the fast layout for the encoder.
- `tests/stream_permute_example.c` is a complete C program for the first two paths.

### One pack per K band

**What.** Cut the contracted index (K) into S ranges, called *bands*, and give each band a pack of its own. Within a band every row is complete, so a chunk that holds one band for a block of consecutive rows is a legal piece of that band's pack. It is encoded on arrival, in any index order, and no staging block is needed. This is the streaming form of the recipe in DESIGN §3.8, "Segmented accumulation".

**When.** The data arrives along a contracted index, the FP64 tensor does not fit beside its pack, and the result need not have the bits of one call over all of K.

    for each band s:  imd_pack_begin(pack[s])
    for each chunk (a block of rows, band s), in any order:
        imd_pack_piece(pack[s], chunk)                         the chunk's FP64 buffer is free afterwards
    imd_contract_packed(band 0, data = NULL, beta = 0)
    for s = 1 to S - 1:
        imd_contract_packed(band s, data = NULL, beta = 1)     same C, same alpha, same stream, fixed order

- A band is a tensor of its own: the same modes, with the contracted extent cut to the band. The other operand T is not cut in memory: pass its address advanced by (first index of the band) x (stride of that index).
- Bands of equal length share one pack handle and one plan; only the buffers differ. Give a band at least 2 contracted values in total, because a row of one value cannot be packed. Bands whose length is a multiple of 64 have no padding.
- The order and overwrite rules of "The pattern" hold as before. A missing chunk gives NaN in the outputs of its rows. **A band whose contraction is left out gives a wrong finite number.**

**Cost.** Every contraction that reads the operand becomes S calls, and C is written S times and read S - 1 times. No time was measured for this recipe. Use few, long bands.

**The result has other bits than one call.** Each band has its own scale per row, and the S partial results are added in FP64, with one rounding per addition. The result is deterministic for fixed bands, order and N. The error is bounded (DESIGN §3.8, proof in PROOFS L7). With u = 2^-53, x the exact value of an output C, v the row of X and w the column of T that it multiplies, and v_s, w_s their parts in band s:

    |C - x| <= W * sum_s ||v_s|| ||w_s|| <= W * ||v|| ||w||

W is the largest coefficient of any band. It exceeds that of a single call with the same N by about (S - 1) u at most, compared with the bound that uses only the length of K. The statement needs finite input, alpha = 1, beta = 0 in the first call, and no overflow; if a partial result underflows, at most S * 2^-1074 is added. Like the bound of a single call, it is relative to the norms, not to |x|: where the terms cancel, the relative error of an output can be large. There one call is better at high N, because it rounds only once at the end.

`test_pack_per_band` in `tests/test_python_device.py` runs it with chunks that cut a kept index as well, in mixed order, and compares every bit with the oracle's segmented reference (`contract_segments` in `spec/oracle.py`).

## Advice for callers

- Keep the contracted indices contiguous in the piece buffer where possible.
- Choose the rows per piece so that every piece fills the GPU, ideally several times. The encode kernel handles blocks of 4096 values, and the GPU runs a fixed number of blocks at once (a **wave**). Every piece is a kernel launch of its own, so a last wave that is only partly full can cost almost as much as a full one. Rows per wave, for a row of k contracted values and a GPU with S cores (SMs; 128 on an RTX 4090, 132 on H100 and H200):

  | fastest index in the piece buffer (smallest stride) | k | rows in one wave |
  |---|---|---|
  | a contracted one | above 8192 | S |
  | a contracted one | 2049 to 8192 | 2 S |
  | a contracted one | 1025 to 2048 | 4 S; doubles each time k halves, up to 128 S |
  | a kept one | above 1024 | 8 S, see below |

  The first three lines also hold for a split tensor such as V(a c b d), if the pack lists its fastest contracted index first (here d). In the last line the kernel takes 8 neighbours along the fastest kept index into one block. A piece with only 2 indices there gets 2 S rows per wave. So give it a multiple of 8 of them, for example when the tensor is cut along that index.

  Measured on an RTX 4090, against one piece with the whole tensor: 4 pieces with full waves cost 0.99 to 1.04 times as much; 8 pieces with 2.25 waves each, 1.31 to 1.35; pieces of 48 or 64 rows, 2.3 to 9.7. In addition each piece costs about 5 to 13 us. H100 and H200 are not measured yet.

  A planner can compare piece sizes with `imd_perf_predict_pack_piece`. The H100 and H200 tables count every started wave in full. The RTX 4090 table does so only in part and can underestimate the cost of a bad cut: for the 2.25 waves above it gives 1.20 to 1.24.
- On B200, a pack used as the GEMM's B operand should have a multiple of 16 rows. Otherwise the fast GEMM is refused. On H100 and H200 any row count is served.
- Create the pack handle while the GPU that will pack is current; this selects the kernels.

## Open between the repos

- The host API number: settled. Contracting without the data is host API 24 (macro `IMD_FEATURE_PACKED_NO_DATA`, in `dev` and in the ehrenfest pin). Packing in pieces is 25 (macro `IMD_FEATURE_PACK_PIECES`); the number is final once the feature merges into `dev`. Test the macros, not the number: a higher number does not prove that a function exists.
- The name. "Packed" already means symmetric storage in ehrenfest2, so "residue copy" is suggested there.
