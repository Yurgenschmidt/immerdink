# Writing a product straight into a reader's pack (agreement with ehrenfest2)

**What.** `imd_contract_to_pack` computes a contraction C = A B and, instead of writing C in FP64, writes the
pack that a later contraction (the *reader*) will read C from. The bytes are exactly those of the two calls it
replaces:

    imd_contract(plan, α = 1, A, B, β = 0, C);  imd_pack(reader, C, packed)

**Why.** Today the caller pays for the FP64 decode of C, then a second pass that reads C back and packs it, and
keeps C's FP64 buffer alive between the two. The new call skips both: no FP64 C exists. In DF-CCSD this is the
ladder intermediate V(abcd) = X(acQ) Y(bdQ), read by t2(ijcd) V(abcd). A prototype of the conversion kernel saved
5.87 ps per element of V (one H200 at 560 W, N = 8, one ladder tile; DESIGN §6j "Predicted time", with that
prototype's limits).

**Status.** Implemented (2026-12-18): DESIGN §6j, PROOFS L8 and R7, the certificates, a bit-exact model, and the
oracle; in the library, the host query (host API 26) and `imd_contract_to_pack` (`IMD_FEATURE_CONTRACT_TO_PACK`).
The fast row kernel K6 writes every row it can decide; the few it cannot (a row whose scale sits on a step) go to
the exact path K6X. Which rows take which path never changes a byte. The call launches exactly the query's
`kernel_launches`. Not yet: the Python front end. This note is what the caller (ehrenfest2) may rely on; DESIGN §6j
is the full specification.

**Speed, measured** (`bench/to_pack_tile.cu`, N = 8, the ladder tile with c 64, Q 2976; per element of V; K6P and
K6X add 0.1 to 0.2 ps to K6):

| Card | Tile | d | K5 + `imd_pack` | K6 | Saved, whole tile |
|---|---|---|---|---|---|
| RTX 4090 at 450 W | a 256, b 8 | 1472 | 45.5 to 45.9 ps | 33.1 ps (before the group records and the bound; not re-measured) | 13.2 ps |
| RTX 4090 at 450 W | a 256, b 8 | 1470 | 45.5 to 45.9 ps | 34.3 to 34.5 ps (35.4 to 35.6 before) | 11.1 to 12.2 ps |
| H200 at 560 W | a 1024, b 16 | 1470 | 18.7 to 18.9 ps | 13.45 to 13.51 ps (14.58 to 14.67 before) | 5.10 to 5.55 ps |

"Before" is K6 with its index from the int64 vectors, the second word of a shifted load at a computed offset, and no
launch bound (DESIGN §6j "Predicted time").

The call is fast where K6 can load 4 bytes of a plane at once: the reader's fastest contracted index is the writer's
fastest output index (d above). With d a multiple of 4 that is one aligned load; otherwise two aligned loads and a
shift, about 2.5 ps slower. Where the reader's fastest contracted index is another one, K6 loads one byte per element
and the call is slower than the two calls it replaces (59.4 ps for K6P + K6 + K6X at d = 1470 when it did so); the
bytes are the same.

## Terms

- **Emulation, moduli, N.** immerdink computes an FP64 product exactly with integer arithmetic modulo N small
  pairwise coprime numbers p_l (the *moduli*: 256, 255, 253, 251, ...). P is their product.
- **Residues W.** For every output element, the N bytes `X mod p_l` of the exact integer X of the product, before
  they are turned into FP64 (the step called K5).
- **Pack.** immerdink's INT8 form of an operand: per row a shift σ, a flag byte, and N planes of residues (DESIGN
  §6b.4). A **row** is all contracted elements of one combination of the other indices; it shares one scale.
- **Writer** and **reader.** The writer is the contraction that makes C; the reader is the later contraction
  that reads C as a packed operand.
- **Flag.** A row's flag byte: 0 finite, 1 non-finite (an Inf or NaN in the row), 2 never packed.

## Who decides what

| Decision | Who |
|---|---|
| Whether to use the call, and which reader it packs for | the caller |
| The plans of writer and reader, N, the pack descriptor | the caller, as today |
| Which rows take the fast path or the exact path, the kernels and their order | immerdink, invisibly (the bytes never depend on it) |

## The calls

    imd_output_pack_layout(A, B, C, options, packing, reader, &out)   host only, no GPU: allowed? sizes?
    imd_contract_to_pack(plan, A, B, reader, packed, packed_bytes, ws, ws_bytes, stream)

The query reports `pack_bytes` (as `imd_pack_layout(reader)`), the workspace `ws_bytes`, the kernel count, and
the reader's rows and row length.

## The caller's rules

- `reader->tensor` describes C under the reader's labels: mode p of the reader's tensor is mode p of C, with the
  same extent and stride. Labels are matched by position. The reader's row classes and orders are its own.
- The plan is an ordinary one (`imd_plan_create` or `imd_plan_create_packed`), with mode EMULATE, N from 2 to 8,
  and round to nearest. A and B are passed as to `imd_contract_packed`.
- The `data` of a packed input may be NULL; it is never read.
- The workspace is the query's `ws_bytes`, 256-byte aligned, and not shared with a concurrent call.
- Stream order, as for any immerdink call: the inputs are ready before the call, and the pack is read after it.

## What is refused

The query and the call return NOT_SUPPORTED with one reason, checked in this order (after the plan's own checks
and `imd_pack_layout(reader)`):

| Order | Reason | When |
|---|---|---|
| 1 | MODULI | N > 8, or the reader's N is not the plan's |
| 2 | ROUNDING | the plan or the reader is not round to nearest |
| 3 | NO_W | the plan has no residues: mode DIRECT or HWGEMM, or k ≤ 1 |
| 4 | MODES | the reader's tensor is not C: another rank, another extent or stride at some position, a label used twice |
| 5 | ROW_LENGTH | the reader's row length k exceeds 2^24 |

On a refusal the caller falls back to the two calls. An empty output is accepted with `pack_bytes` = 0, and the
call touches nothing. The call's other statuses (INVALID_VALUE, PACK_MISMATCH, ALIASING, MISALIGNED,
INSUFFICIENT_WORKSPACE) are those of `imd_contract_packed`, applied also to `packed` (DESIGN §6j lists them in
order).

The design draft also had a refusal when a reader row does not run along a writer row (NO_RUN). It is dropped:
every order is correct, and only the speed differs (the 4-byte loads apply where the reader's fastest contracted
index is the writer's fastest output index; see "Speed, measured"). The
maintainer kept this choice (2026-12-17).

## The bytes guarantee

- After the call, `[packed, packed + pack_bytes)` holds exactly the bytes of the two calls above, for every plan,
  operand form (in-line or packed), and GPU. The pack's key equals the one `imd_pack` would give, so the reader
  accepts it unchanged and its results are the same.
- No byte outside that range is written, and no input is written.
- Every row is written, so no flag is 2. A writer row or column with flag 1 or 2 gives each reader row it meets
  flag 1, as `imd_pack` does on the NaN that the writer would have produced.

**Why the bytes are exact.** At N ≤ 8, P < 2^64, so X fits one 64-bit word and is recovered exactly from the
residues (PROOFS L8a, R7). The row's scale is decided by an interval test in FP64 whose every rounding is bounded
(L8c); a row it cannot decide takes the exact path, which repeats K5 and `imd_pack` element by element. Which rows
take it cannot be seen in the bytes (L8e).

## Workspace

The writer plan's workspace, then a 4-byte guard right after W (inside W's alignment gap, so free, unless W ends
on a multiple of 256) and four small regions: 24 bytes per reader row plus 24 per reader contracted index (index
vectors), 4 per reader contracted index (the same entries in 32 bits, one record per group of 4), one byte per reader
row (marks), and 16 bytes. DESIGN §4a and §6j give the offsets.

## What is checked, and what is not

| Claim | Evidence |
|---|---|
| Constants, no wrap, interval slack at the real parameters | `params.py` `cert_to_pack_fixed`, `cert_to_pack_interval` |
| Workspace and the partition of the pack | `cert_workspace`, `cert_pack_layout` |
| Bytes equal the two calls | oracle test (15), and the model `spec/to_pack.py` against it in `spec/test_to_pack.py`, with planted bugs, each caught |
| L8 and R7 for all inputs | hand proofs in PROOFS.md; not in Lean |
| The kernels K6P, K6 and K6X | `tests/test_contract_to_pack.py` (ctest `contract_to_pack_steps`, `_exact`, `_api`): every byte against `imd_contract_packed` + `imd_pack` and the oracle, rows of 4500 to 8192 elements on each of K6's load paths (byte, aligned, shifted) included, both index layouts of the aligned and shifted loads (the group records, and the vectors through a test hook) each where `spec/to_pack.py` `k6_group_records` says, shifted groups that read the guard after W, with K6 on and with the test hook that sends every row to K6X (`--mark-all`); compute-sanitizer memcheck and racecheck clean, and initcheck clean in the kernels (`--check-api-memory-access no`: the test itself copies back guard and workspace bytes that nothing writes) |
| K6's index layout rule at the int32 limit (a W plane over 2 GB, too large for a GPU test) | ctest `host_to_pack_index`: the host rule against brute-force maxima and at 2^31 − 1 |
| K6 decides as the model does | the same test: K6's marks equal `spec/to_pack.py`'s in every case; rows built on a scale step reach K6X (65 in the steps suite, 12 of them in rows of 4890 elements), random rows do not |
| The call launches the query's `kernel_launches` | the same test, with the allocation shim (at the production limits: a test limit on the K chunks changes the plan, not the query) |
| Every kernel launched is covered by the device-status check | `tests/check_kernel_sites.py` (ctest `device_kernel_sites`) |
| Bytes on a full ladder tile | `bench/to_pack_tile.cu` (1.5 GB pack, RTX 4090): every byte equal at d = 1470 and 1472 |
