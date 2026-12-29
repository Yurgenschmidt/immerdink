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
`kernel_launches`. Host API 27 adds the load K6 will use to the query, and `imd_perf_predict_to_pack`, which prices
the call (DESIGN §6c.13; see "Speed, predicted"). Not yet: the Python front end. This note is what the caller
(ehrenfest2) may rely on; DESIGN §6j is the full specification.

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

## Speed, predicted (host API 27)

`imd_perf_predict_to_pack` prices the call. `imd_perf_predict` plus `imd_perf_predict_pack` price the two calls it
replaces. A caller compares the two. The form and the keys are in DESIGN §6c.13. In brief, per element of C:
- K6 costs the load's rate. The rate is lower when K6's second read of W hits L2, which happens when the rows in flight
  hold less W than the L2.
- Each row pays a fixed floor of about 8 ns.
- Fewer rows than a wave pay one block's time over a row.
- K6P and K6X add a launch and a small cost per row.

**The 4090 sweep** (450 W, N 8, mixed scales, two runs per case; `bench/sweep_to_pack_calib.txt` holds the cases and
their phase times; every pack byte equal in every run). The table gives ps per element of C. "new" is K6P + K6 + K6X,
and "today" is K5 + `imd_pack`:

| Case | rows | k | load | new | today | saved |
|---|---|---|---|---|---|---|
| Ladder tile, d 1472 | 2048 | 94208 | Word | 33.5 | 45.5 | +12.0 |
| Ladder tile, d 1470 | 2048 | 94080 | Shift | 34.6 | 45.7 | +11.0 |
| Ladder tile, reader T(ijdc) | 2048 | 94208 | Byte | 84.0 | 54.1 | −30.0 |
| Short rows | 2,000,000 | 60 | Shift | 165.6 | 36.0 | −129.6 |
| | 476,160 | 252 | Shift | 45.4 | 35.3 | −10.1 |
| | 117,600 | 1020 | Shift | 20.7 | 35.2 | +14.5 |
| | 29,320 | 4092 | Shift | 19.0 | 35.1 | +16.1 |
| | 7,328 | 16380 | Shift | 30.1 | 37.9 | +7.8 |
| Few rows | 32 | 94080 | Shift | 60 to 65 | 64 to 70 | +4.1 to +5.5 |
| | 64 | 94080 | Shift | 36.7 | 44.4 | +7.7 |
| | 256 | 94080 | Shift | 33.4 | 46.5 | +13.1 |
| | 4096 | 94080 | Shift | 34.9 | 45.8 | +10.9 |
| Every row on K6X (test hook) | 2048 | 94080 | Shift | 118 | 45.6 | −72 |

Break-even: k ≈ 310; none in rows from 32 to 4096; about 13 % of the elements in marked rows. The Byte load always loses.

### Small N

For N ≤ 6 the kernel K6S runs in K6's place (DESIGN §6j "Small N"): the same reads and writes, about a third fewer instructions. ps per
element of C, K6 forced by the test hook against K6S:

| Card | Tile | Load | N 4 | N 5 | N 6 |
|---|---|---|---|---|---|
| H200, 560 W | V(ajdQ), a 16, d 978, j 42, Q 1024 | Word | 7.49 → 4.85 | 8.88 → 6.34 | 9.28 → 6.40 |
| H200, 560 W | V(ajdQ), a 16, d 1470, j 30, Q 1024 | Word | 7.97 → 5.38 | 9.58 → 7.90 | 9.89 → 6.94 |
| H200, 560 W | V(abcd), a 1024, b 16, c 64, d 1470 | Shift | 8.00 → 5.42 | 9.16 → 6.39 | 10.69 → 7.39 |
| RTX 4090, 450 W | V(abcd), a 256, b 8, c 64, d 1470 | Shift | 16.35 → 16.44 | 21.01 → 21.05 | 25.58 → 25.61 |

The H200 is bound by instructions there, so K6S gains 1.7 to 3.3 ps. The 4090 is bound by its memory, so it gains nothing. H200:
means of two passes, without the pairs whose clocks differed by more than 5 %. Every pack byte was equal in every run.
The model prices K6S by one rate, `to_pack.k6_small` (DESIGN §6c.13).

**What limits each kernel** (ncu, one call each):

| Kernel, case | DRAM bytes per element | DRAM % of peak | Limiter |
|---|---|---|---|
| K5, ladder | 15.8 | 92 | DRAM |
| `imd_pack` KL, ladder | 24.3 | 89 | DRAM |
| K6 Shift, ladder | 23.9 | 71 | DRAM, at its access pattern's efficiency |
| K6 Shift, k 4092 | 15.8 | 90 | DRAM; the second read of W hits L2 |
| K6 Shift, k 60 | 16.7 | 11 | per-row latency (15 of 256 threads busy) |
| K6 Byte, ladder | 25.1 | 31 | L2 sector traffic: 288 bytes per element from L2, 17.6 sectors per request |
| K6X, every row marked | 32.1 | 27 | latency at 34 % occupancy; W read three times |

**The gaps, explained.**
- *Short rows saved more than predicted* (k 1020 to 4092): K6 reads a row's W twice. When the 512 rows in flight
  fit in L2, the second read hits, and K6 moves 16 bytes per element instead of 24 (18 ps against 34). The model has
  this as its L2 term. `imd_pack` gains less from the same effect, because K5's 16 bytes stay.
- *Few rows lost nothing*: K6 is DRAM-bound at its pattern's efficiency, not latency-bound per block. Only below
  about 64 rows does one block per row set the time (the single-block term).
- *64 rows is predicted 14 % fast*: the model's L2 term credits half the second read there, but the kernel runs as if
  none hits. This is one point, so no term was added.
- *The Byte load* is bound by L2 sectors, not DRAM. `imd_pack` is slow there too (54 ps against 46), because it reads V
  strided.

**The baseline's prediction** (host API 28). Host API 27 predicted K5 + `imd_pack` at 39.0 ps per element on long rows
against 45.6 measured (K5 20 % fast, KL 11 % fast) and 39.0 against 54.1 on the Byte case, so its saving on long rows
was about 4 ps against 11. Host API 28 gives K5 and KL a DRAM floor (DESIGN §6c.1 "DRAM floor": their DRAM bytes at the
card's copy-stream rate, KL's re-reads that miss L2 on long rows, and a ratio for an operand read gathered). In ps per
element of C:

| Case | Measured | API 27 | API 28 |
|---|---|---|---|
| Long rows (ladder tile, 256 to 4096 rows) | 45.5 to 46.5 | 39.0 to 39.3 | 45.5 to 46.3 |
| Rows up to about 4k (k 60 to 4092) | 35.2 to 36.1 | 31.9 to 32.7 | 35.8 to 36.6 |
| Byte case | 54.1 | 39.0 | 56.0 |
| Saving on long rows (baseline − to_pack) | 10.8 to 13.1 | about 4 | 11.0 to 12.7 |

A caller should still expect two misses: k 16380 (41.4 predicted against 37.9: KL's own fit at four chunks per row) and
128 rows (44.6 against 40.5). The gather ratio rests on one measured stride.

**Other cards need their own fit.** Only the RTX 4090 and H200 tables have the to_pack keys. Without them, every K6 phase is an
uncalibrated roofline and is marked NOT_MEASURED, so a caller that requires calibrated phases never chooses the call
there. The H200 has a 50 MB L2 and 132 SMs, which move the k where the second read stops hitting L2. Its fit is the same
sweep, run with `bench/to_pack_tile.cu` and fitted with `bench/to_pack_fit.py`; the sweep took a few minutes of GPU
time on the 4090. The rates were measured at N 8 only.

## Terms

- **Emulation, moduli, N.** immerdink computes an FP64 product exactly with integer arithmetic modulo N small
  pairwise coprime numbers p_l (the *moduli*: 256, 255, 253, 251, ...). P is their product.
- **Residues W.** For every output element, the N bytes `X·J_l⁻¹ mod p_l` (`J_l = 2³² mod p_l`, DESIGN §3.5) of the exact integer X of the product, before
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
the reader's rows and row length. Host API 27 adds:
- `load`, K6's load: Byte, Word or Shift. It is Shift when the reader's fastest contracted index is the writer's
  fastest output index, Word when that run is also 4-aligned, and Byte otherwise.
- `records`, 1 when K6 reads its index from the group records.
- `imd_perf_predict_to_pack(A, B, C, options, packing, reader, request, calib, &perf)`, the predicted time.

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
| The query's `load` and `records` | `tests/test_output_pack.py` against `spec/to_pack.py` `to_pack_load`; `tests/test_contract_to_pack.py`: equal to the kernel K6 launched, on each load |
| The predicted time | `tests/test_to_pack_perf.py` (ctest `host_to_pack_perf`): parity with the query, the phases, the keys, and the 4090 table within 10 % of the sweep (64 rows: 15 %); RTX 4090 only |
