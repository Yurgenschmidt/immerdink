# immerdink roadmap

Priorities set by Eric, 2026-12-16; status updated 2026-12-24. They replace the order of 2026-10-03,
whose items are kept under "Earlier phases" because other documents refer to them by number.

immerdink contracts double-precision (FP64) tensors on GPUs: it multiplies two tensors and sums over
the indices they share (the *contracted* indices). Its default mode, *emulation*, encodes each value
as several small integers (*residues*), multiplies those on the GPU's fast INT8 units, and rebuilds
the FP64 result. Encoding an operand is called *packing*, and the encoded copy is a *pack*. *Native*
mode uses the GPU's own FP64 units instead.

Other terms used below:

- **dev**: the integration branch. Each track has a *feature branch* that merges into it.
- **Hopper**: NVIDIA's H100 and H200 (compiler target sm_90). The RTX 4090 and L40S are sm_89, the
  A100 sm_80, the B200 sm_100, the RTX PRO 6000 Blackwell sm_120.
- **SM**: one of the GPU's processors (132 on an H100 or H200). **Tile**: the block of the output
  that one group of threads computes on one SM.
- **Limiter**: what keeps a kernel (a program that runs on the GPU) from going faster, for example
  memory bandwidth or idle multiply units.
- **Time table**: a file of measured rates for one card, from which immerdink predicts how long a
  call takes.
- **cuTENSOR**: NVIDIA's library for tensor contractions, and the yardstick for native mode. It can
  run one contraction in several ways (*plans*); we compare with the fastest.
- **API number**: `IMD_HOST_API_VERSION`, how new the library is. A *feature macro* says that one
  specific capability exists.
- **ehrenfest2**: the first application that uses immerdink. It builds against a published tag,
  its *pin*: `ehrenfest-pin-20261211-89` (commit `c2ae13a`, API 24). dev contains it.

## Where things stand

- **In dev (API 28):** the pin and the first version of native mode (#76), the RTX PRO 6000 time
  table (#108), packing in pieces (#83), and writing a contraction's output directly as a pack (#136).
- **Built, waiting for GPU tests or approval:** B200 support (#145, then #110), a test-only build for
  older cards (#146), user-made time tables (#121), and a missing Python declaration (#147).
- **In progress:** the rest of native mode (#123) is being merged onto dev and those branches.
- **Next for native mode:** a run that explains the gaps to cuTENSOR (N3, waiting for a GPU), then faster
  kernels (N5). A first model of each GPU exists (N6); it can rule ideas out but not judge close ones.
- **Failed its data test:** a cheaper rebuild step for emulation, the *filtered CRT* (#117). It is not
  on the schedule; see "Not scheduled".

## Tracks

Five tracks run in parallel, each with its own GitHub milestone.

| Track | Problem | Branch and PR | Milestone | Done when |
|---|---|---|---|---|
| **P** Pieces | During packing, an operand's FP64 data and its pack had to fit on the GPU together | `pack/82-pieces` (#83), **merged** | Packing in pieces | Merged and tested on an H200. The milestone stays open until a caller uses it (#82) |
| **N** Native FP64 | dev has only the first version of the fast native mode, `IMD_HWGEMM`; even the newer version is slower than cuTENSOR on most tracked cases | `native/75-consolidate` (#123) | Native FP64 | The full mode is in dev, opt-in; each tracked case reaches 0.97 of cuTENSOR's best plan or has a named limiter. After that: faster than cuTENSOR (below) |
| **T** Per-GPU tuning | No card has met a definition of "finished"; B200 work is outside dev | `b200/109` (#145, #110), `perf/23-user-tables` (#121) | Architecture Support | Hopper passes the test below; B200 support is in dev and its run kit is rehearsed |
| **X** Generic GPUs | Untuned NVIDIA cards borrow another card's settings; there is no AMD or Intel route | none yet: `portable/generic-gpu` | Generic GPU support | Untuned cards choose settings from queried properties; a go/no-go on one non-NVIDIA card is recorded |
| **S** Streams | Nothing promises that a pack can be moved; the public permute (reordering FP64 data) is only experimental | `stream/tools`, no work of its own yet | Streaming pack tools | Moved packs give identical results; the permute is public, or Eric has stopped it |

Decided 2026-12-16:

- The pin goes into dev first (done). It changed the layout of `imd_options_t`, so every caller must
  recompile.
- The first use of pieces is encoding host data as it arrives. For the ladder case of #82 (a large,
  memory-bound coupled-cluster contraction), smaller ordinary tiles are modeled as better.
- Pieces may merge after a correctness run on Hopper (done), and B200 support before any B200 run.
  Timing follows later. New B200 kernels stay off by default.
- "Packing over streams" means data arriving in blocks. The caller owns transfers and CUDA streams.

**When a card is finished (track T, proposed).** All four hold:

1. All tests and the reference output hashes pass.
2. Hopper passes the gate of #14 against the GEMMul8 emulator: geometric mean at least 1.0, and no
   case below 0.9 after adding its measured spread, with `s_batch` reported separately. On other
   cards, no default is more than 3 % slower than what it replaced.
3. Time predictions for calls of 1 ms or more are within 5 % (median) and 15 % (90th percentile),
   or the table is marked approximate.
4. `SUPPORT.md` names what limits the worst shapes.

After that, a new tuning idea needs a written prediction of at least 3 % on two standard shapes,
and gets one measurement run.

## Native FP64: catching up with cuTENSOR, then passing it

**The goal has two steps.** First, every tracked case reaches 0.97 of cuTENSOR's best plan, or has a
named limiter with evidence. Second, if possible, native mode is faster than cuTENSOR on general
contractions. Proposed test for the second step, on H100 and on H200: a geometric mean above 1.0 over
the tracked cases, and no case below 0.97. The gains must come from kernels and rules that serve whole
families of shapes, never from settings for one benchmark.

**Where it stands.** Speed as a fraction of cuTENSOR's best plan (1.0 = equal). Measured in December
2026 on the branches that #123 collects, in two runs per card; the ranges cover H100 and H200. The
case names are those of #107 and #119.

| Kind of contraction | Cases | Fraction | Limiter |
|---|---|---|---|
| Long contracted index | `ord_plain`, `ord_cols` | 0.88 to 0.90 | One SM works about 5 % longer than the average (cause unknown), and the FP64 units idle between steps |
| Large square matrices | `sq8192` | 0.97 to 0.98 | The same two are suspected |
| Large output, short contracted index | `aqb` and its variants | 0.81 to 0.92 | A fixed cost per tile that no other work overlaps; what it consists of is not known |
| Reordered operands | `big_perm`, `ring_s` | 0.87 to 0.89 | `ring_s`: copying the operands. `big_perm`: not known |
| Batched | `batchfast`, `store64`, `zpq` | 0.96 to 0.99 | `store64`: copying the output. The others: not named |
| Already ahead | `ring`, `freebatch` | 1.00 to 1.07 | |

**What comes next.**

1. **Finish the merge (N2).** The merged code needs one correctness run on an H100 and an H200, because
   some of its kernels exist only there.
2. **Explain the gaps (N3).** The run, called *J3*, is waiting for a GPU. It tests the native
   branch as it was before the merge. For each
   card it repeats the comparison above, walks from a fast test kernel to the library's slower one in
   single changes, and tries kernel variants. The merged code needs its own correctness run (N2).
3. **Model each GPU (N6, first version done).** A time table can only price kernels that already exist. The
   GPU model starts from the card itself: how fast the FP64 units and each level of memory are, and how the
   clock drops at the power limit. Checked against 257 old comparisons on H100 and H200, it called the
   direction right in 177; a simple bound (work divided by peak rates) managed 67. But large predicted gains
   are mostly too large, and it misses NVIDIA's own FP64 kernel by 13 % in cycles. So it serves to drop weak
   ideas and to name limiters, not to choose between designs that differ by less than about 8 %. Three short
   measurements would improve it most: the clock at the power limit, the fixed cost of a tile, and the
   latency of the FP64 tensor-core instruction.
4. **Build only what the evidence supports (N5),** following [TUNING-METHOD.md](TUNING-METHOD.md): name
   the limiter, predict the gain, measure, explain the difference.

**Predictions, and what would prove them wrong.** The gains were estimated before any measurement.

| Claim | Predicted | Wrong if |
|---|---|---|
| Filling the idle steps, and closing the library's gap to our test kernel, helps long contracted indices | `ord_plain` rises to about 0.91 to 0.94, at most 0.97 | J3 finds no single change that costs speed, or filling the steps gains less than 1 % |
| A new tile shape helps `big_perm` | rises to about 0.93 to 0.98 | In J3, the same product with its operands swapped is less than 6 % faster on either card. Then the tile is not built |
| The known ideas do not bring `aqb` to 0.97 | ends at about 0.88 to 0.93 | J3 finds a change that saves at least 5,000 of the 13,000 to 15,000 clock cycles that each tile pays |
| The GPU model can predict kernels it has not seen | Its written forecasts for J3's new kernels have the right sign wherever they are 5 % or more | It gets more than one of them wrong. Then it serves only as a checklist of limiters |

So the known ideas may be enough for the first step of the goal on long contracted indices, but not
on `aqb`. Even if every prediction ends at its upper limit, the average over the tracked cases stays
just below cuTENSOR. Passing it needs a new idea, most of all for large outputs. Finding one is the
main purpose of J3.

## Work items

Resource: **GPU** = any supported card, **Hopper** = H100 or H200, **—** = no GPU.
Status: ✅ done; *open* = can be worked on; *waiting* = finished but for tests or approval; **—** = cannot
start until its needs are met.

| Item | Work | Needs | Resource | Status |
|---|---|---|---|---|
| **P1–P5** | Problem statement and streaming guide (`NOTES-82.md`), merge of dev, tests, correctness on an H200, C examples, **#83 into dev** | — | — | ✅ 2026-12-17 |
| **P6** | Time piece sizes on Hopper and update the advice. Encoding while streaming is timed on an H200: 39.1 ms, against 38.9 ms for the copy alone | — | Hopper | *open* |
| **P7** | Write a product directly as a pack: **#136 into dev** | — | — | ✅ 2026-12-19 |
| **P8** | Finish P7 for Python and the H100: the missing declaration (#147), then a Python wrapper; measured H100 rates for the time table | — | GPU, Hopper | #147 *waiting*; rest *open* |
| **P9** | Refresh part of a pack without encoding it all again. The ordering rule and its TLA+ model (a formal check) come first | — | GPU | *open* |
| **N1** | **Merge the native base into dev** (#76), with the pin | — | — | ✅ 2026-12-16 |
| **N2** | Merge dev, #110 and #121 into #123, give clashing numbers new values, correctness on both Hopper cards, **merge #123** | T1, T2 | Hopper | merge *in progress* |
| **N3** | J3: compare with cuTENSOR and explain the gaps, with predictions written first | — | Hopper | *waiting* for GPUs |
| **N4** | Fit the native rates of the time tables; name a limiter for each case below 0.97 | N3 | — | *open* |
| **N5** | Faster kernels, chosen from N3 and N6 | N3 to choose; design can start | GPU, Hopper | *open* |
| **N6** | GPU model for H100 and H200: first version and its check against old measurements ✅; three short measurements to improve it; then judge its forecasts with J3 | N3 for the judgement | Hopper | *open* |
| **N7** | Final comparison with cuTENSOR; judge both steps of the goal | N5 | Hopper | — |
| **T1** | **Merge B200 support into dev**: #145, then #110 | GPU tests, approval | GPU | *waiting* |
| **T2** | **Merge user-made time tables** (#121) | T1, approval | — | *waiting* |
| **T3** | RTX PRO 6000: its time table is in dev (#108); tuning its kernels is not done (#24) | — | that card | *open* |
| **T4** | Confirm Hopper; update `SUPPORT.md` | T1, T2 | Hopper | — |
| **T5** | Finish and rehearse the B200 run kit (#122); freeze its predictions | T1 | GPU | *open* |
| **T6** | **Merge the test-only build** for sm_75 cards (#146). It lets correctness tests run on idle older cards; it is not support for them | T1, approval | GPU | *waiting* |
| **T7** | One measurement campaign on one frozen dev commit: H100, H200, RTX PRO 6000, L40S, A100 (proposed). It checks predictions made beforehand | T1, T2, approval | all five cards | — |
| **X1** | Review #79 (RTX 3090 rows) | — | — | *open* |
| **X2** | Design study: what depends on CUDA; payoff per card from primary sources; HIP, SYCL or a thin own layer; alternatives to CUTLASS (the NVIDIA kernel templates we build on); go/no-go criteria | — | — | *open* |
| **X3** | Choose settings from queried properties on untuned NVIDIA cards; judge the rule on L40S and A100 | X1, T7 | GPU | — |
| **X4** | Go/no-go, naming one card and how to reach it | X2 | Eric | — |
| **X5** | If go: extract the thin device layer; tuned kernels must not change | X4, N2 | GPU | — |
| **X6** | If go: one prototype on that card, checked bit for bit | X5 | that card | — |
| **S1** | Design note: which tools are public, and who calls each. The permute has its note (`NOTES-PERMUTE.md`) | — | — | *open* |
| **S2** | Promise and test that a pack can be copied to the host and back | S1 | GPU | *open* |
| **S3** | A permute for data that arrives in chunks, in dev as an experimental call (came with #83) | — | — | ✅ 2026-12-17 |
| **S4** | Make the permute public and tune it, once a caller needs it | S3, a caller | GPU | — |

**Not scheduled:**

- **Filtered CRT** (#117). The idea was to rebuild most outputs cheaply and only the difficult ones
  exactly. On data from small symmetric molecules (benzene, water), 71 to 78 % of the outputs were
  difficult, and so was at least one in every group of 32 that the GPU handles together. So nothing
  would be saved. Recommendation: do not build it. It could come back for data without symmetry: with
  randomly mixed orbitals, fewer than 0.1 % were difficult.
- **One B200 run,** when access exists.
- **Automatic choice between native and emulated.** Restarts when #121 and #123 are in dev and Eric has
  settled the design.
- D3 and the other open items under "Earlier phases".

## Order of work

Start an item as soon as its own needs are met. The waves only show what can overlap. Work that needs
no GPU does not wait for a queued run.

| Wave | In parallel |
|---|---|
| **1. Now, no GPU needed** | The merge in N2; the measurement programs of N6; design for N5; X1, X2; S1; preparation of T5 |
| **2. Land what is waiting** | T1, then T6 and T2; #147 at any time |
| **3. Explain** | N3, together with the correctness run of N2; then merge #123 |
| **4. Build and measure** | N4, N5; T7 with P6, the H100 rates of P8, and T4; T5; S2 |
| **5. Close** | N7; X3; milestone closing |

**Merge order into dev:** #145 into `b200/109`, #110, #146, #121, then #123, then #122. #147 and #79 fit
anywhere. If #146 meets trouble, #121 goes first. The campaign (T7) freezes its commit after #121 and does
not wait for #123, so neither holds up the other.

**Shared numbers.** Branches do not reserve API numbers: whoever merges takes one more than the highest
number in dev or any published tag. dev has 28. In the order above, #145 takes 29 and #121 takes 30, and
#123 takes the next free one. Kernel indices, time-table phase numbers and mark bits, and `DESIGN.md`
version labels are also assigned at merge. Git does not explain such clashes: #123 has two to resolve (kernel
index 23 and phase 16). Every new capability gets a feature macro, because a higher number does not prove that a
function exists.

**Shared hardware.** GPU time is scarce. Run only the tests that a change can affect, merge gates first.
Combine Hopper work into few runs, each on one fixed commit, with predictions written first.

**A feature branch merges into dev** at each finished step, when:

1. current dev is merged in;
2. the host tests pass, and the GPU tests that the change can affect: all of them if it touches GPU
   code or shared planning code; and the sm_90 build has no warnings;
3. default results are bit-identical, and new features are opt-in;
4. code that runs on Hopper has passed a correctness run there, or its sm_90 machine code is
   unchanged;
5. numbers and macros follow the rule above, and the PR states any compatibility break;
6. Eric approves.

The other active branches then merge dev before new work.

**When a track stalls,** the others continue unless the table lists a dependency. A branch that
misses a shared run takes the next one. Without Hopper access, N2 holds at its merge gate, while N6 and
the design for N5 go on. Without B200, AMD or Intel access, T closes at "ready" and X closes after X3
and X4.

**Open decisions (Eric):**

- the merges of #145 and #110, #146, #121, #147 and #123, each when its tests pass;
- whether "faster than cuTENSOR" means the test proposed above;
- whether to run the campaign (T7);
- whether to drop the filtered CRT (#117);
- whether to publish a newer pin for ehrenfest2, which would give it pieces and direct packs.

## Where v1 stood (2026-10, DESIGN v1.3)

- **Done:** spec (TLA+ 191 models, Apalache 20, params certificates, bit-exact oracle),
  Lean blueprint/proofs, M0–M5, v1.2 (plan-time GEMM parameters, thread rules, K0 on
  device with `vec_mode`, capture-safe), v1.3 (CUDA-free `libimmerdink_host`: exact
  workspace/plan bytes and lowering summary from C and Python).
- **Performance (RTX 4090):** sq8192 ≈ 64 / 37 TFLOPS-eq at N = 8 / 14 (NOTES-D4 §5),
  permuted tensors within a few % of the matrix case, K4 at 90–98 % of its bound on large
  shapes; small (≤ 512³) calls 15–35 µs (NOTES-A5 §3.3).
- **Accuracy:** no bound violation in 520 runs; N = 14 ≈ FP64 normwise, N = 16 guaranteed.
- **Tooling:** quiet-gated benches, memcap'd heavy jobs, nsys + ncu with counters.

## Scope rules (decided)

- **Kernel level only.** Caller-owned device pointers on the caller's stream. No H2D/D2H
  data movement, no internal tiling/out-of-core, no immerdink-owned streams or graphs
  (`imd_contract` is capture-safe instead). Callers (ehrenfest) own orchestration.
- **Modular, per-plan resource options with exact footprints**; one source of truth
  (`libimmerdink_host`) for all sizing.
- **Design-first:** DESIGN + TLA+ before code; bit-exact vs the oracle always.
- **General kernel, not CC-specific**; CC/ehrenfest shapes are test context only.

---

# Earlier phases (2026-10-03)

Item numbers here (A1, B2, ...) are the ones `DESIGN.md` and the notes refer to. Sizes: S ≈ a day
of agent work, M ≈ a milestone like M2/M3, L ≈ multi-milestone or research.

## Phase A — Kernel performance (near term)

| # | Item | Addresses | Evidence | Size | Your decision |
|---|---|---|---|---|---|
| A1 ✅ | **Small-problem overhead** (done 2026-10-03: fused KF launch for k̂ ≤ 512, 7 → 3 launches; small shapes s128–s512 at N = 8 51–66 → 19–36 µs per call; docs/NOTES-A1.md) — fewer launches for small shapes (fuse K1 into the pack; one fused small-problem path; cheaper K4 setup) | ~50–70 µs/call floor on s128–s512 | sweep; nsys launch gaps | M | none (kernel sequence change ⇒ Pipeline.tla first) |
| A2 ✅ | **K4 epilogue / main-loop overlap** (done 2026-10-03: persistent K4 + register-only mod-p epilogue; K4 at k=1024 60–64% → 80–86% of bound; docs/NOTES-A2.md) at moderate k (warp-specialized or pipelined mod-p epilogue) | K4 at 60–66% of bound at k ≈ 1024: low-k, DF, batch-innermost cases | per-phase profile; ncu now available | M–L | none |
| A3 ✅ | **Shape-dependent tile selection** (done 2026-10-03: four K4 configurations 128×256 / 128×128 / 64×128 / 64×64, chosen by a fitted rule in libimmerdink_host (`k4_select`, reported by `imd_lowering` v3); K1 long rows kept in L2 (r_mm); KF extended to k̂ ≤ 1024. N = 8: s128–s512 10–26 % faster per call, r_mm 2.64 → 2.25 ms; r_skinny / r_bigk unchanged (K4 at its bound; what is left is K1 + pack: D4); docs/NOTES-A3.md) — per-plan selection function, small table (or plan-time autotune) | one K4 config for every m:n:k; skinny/small/long-k | per-phase profile of small, skinny and long-k shapes | M | plan-time autotuning implemented as the optional plan option `k4_tune` (default off): 1–24 ms of plan creation and up to 256 MiB of temporary device memory, no measurable gain over the rule on the 4090 (NOTES-A3 §5) — **decided (Eric, 2026-10-04): keep it optional, default off**; revisit on other GPUs |
| A4 ✅ | Leftovers (done 2026-10-03: K1 long rows 55 → 69 %, K5 61–75 → 82–96 % of bound; docs/NOTES-A1.md): K1 on very long rows (55% of bound), K5 tuning | few % on long-k / large | per-phase profile | S | none |
| A5 ✅ | **Small-shape polish** (done 2026-10-04, docs/NOTES-A5.md): measured first — nsys: 3 launches, ≈ 3 µs launch latency and 1.3 µs of gaps per call, the rest kernel time with K5 the outlier; the clean sweep's weak s256 / s512 numbers were per-process performance states (host core type, DVFS) sampled by 10 sequential calls, so tiny-call A/Bs need an interleaved `--methods duel` or many calls. Changes (bit-identical, same launches): K5 compiled per N with 1/2/4 outputs per thread (780 → 417 instructions per output; s512 K5 9.4 → 6.5 µs), pack residues with the 32-bit magic, §3.2 term in 64-bit words (KF s512 12.5 → 11.2 µs, sq1024 40.8 → 33.7 µs). N = 8, 300-call A/B: s128 19.4 → 15.2 µs, s256 18.7 → 16.4, s512 29.9 → 27.0, sq1024 88.1 → 79.9 (small family 4–22 % faster); full sweep no regression (large shapes 0–6 % faster). Not needed: CRT fused into a small-tile GEMM (would serialize K5 on few CTAs), K4 rule change | 20–110 µs calls; many-plans use | NOTES-A5 | M | done |
| A6 ✅ | **K4 load alignment** (DESIGN v1.13 §4b, docs/NOTES-K4ALIGN.md). Measured: CUTLASS loads a K-chunk's residue tile first, so row r's K4 loads sit at phase (r·k̂ + chunk end) mod 64. k̂ ≡ 16 / 48 (mod 64) costs +32–44 % in K4 on 128×256 and +69–94 % on 64×64; class 32 costs +3 % / +15–19 %. **Stage 0 + 1 done (2026-10-05):** one `k_hat_of` in libimmerdink_host, and K_c' = 131008 (= 2047·64, was 131056), so full chunks no longer shift the phase. This is bit-identical with no layout or API change; k̂ ∈ (j·131008, j·131056] gains a chunk. Measured: 2048² × 196608, N = 8 went from 23.5 to 32.0 TFLOPS-eq (70.1 → 51.5 ms), and 196640 from 25.8 to 31.8; the window cases were unchanged. **Threshold frozen (sweep 2026-10-05): `K_PAD64_MIN = 96`** (mean call loss 0.30 % vs per-k best; +2.8–5.6 % per call vs never padding). **Re-checked with the real A = 64 (2026-10-06, NOTES-K4ALIGN §11): 96 stays** (best k-only alternative, a per-k oracle, +0.065 % mean gain / 0.228 % mean loss vs the per-case best; padding-fraction rules lose; a per-case oracle gains only 0.29 %). **Stage 2 merged** (2026-10-06, 142b9a0; DESIGN §4b; K4Align + Pipeline + PackedOperand models, `cert_k_align`): k̂ = ⌈k⌉₆₄ for k > 96, pack format 2, host API 9 (`imd_lowering_t.k_align`), test hook `imd_test_set_k_align`, `imd_bench --k-align`; bit-identical results, the §4b.8 tests (new `host_k_align`, `contract_k_align`, `packed_k_align`). Perf model θ refit with A = 16-forced cases at k > 96 (NOTES-B2 §8, NOTES-K4ALIGN §10) and `k4_select` re-checked (no change), both merged in 142b9a0; the real-implementation threshold sweep (NOTES-K4ALIGN §11) kept `K_PAD64_MIN = 96`. **Next:** nothing open; the skinny-shape loss at k̂ ≡ 16 / 32 (−1 to −4 % per call) would need the deferred caller-chosen A = 16 pack override (DESIGN §4b.3), only if a user needs it | every k̂ ≢ 0 mod 64 (half of all k̂ pay ≥ 30 % in K4); long k (k̂ > 131008) | NOTES-K4ALIGN | M | done (threshold 96 kept) |
| A7 ✅ | **Branch-free ε in the pack emitter** (DESIGN v1.14 §3.4.1, 2026-10-06, branch `bf-eps`): |a'| held as W = 2 (N ≤ 16) or 3 (N = 17–20) u32 words, residue by W `dp4a` against byte weights 2^(8i) mod p + one `umulhi`; no ε > 0 branch, no lane-divergent `pow2_mod` load; one emitter for every N, templated on W per plan; same bytes (no format change); `cert_pack_words`, GPU unit test `pack_emitter`, contract suite `eps`. Measured: pack phases −20 to −41 % at N ≥ 15 on pack-heavy shapes (1024³ call +15–20 %, k-heavy +14–21 % at N ≥ 16), dominant-entry data no longer slower, N ≤ 13 unchanged (≤ 1 %). **Model follow-up done** (2026-10-06, branch `followups-combined`, DESIGN v1.15 §6c.1, docs/NOTES-BFEPS.md, NOTES-B2 §10): the perf model's eps path retired (`op_eps` 0, `eps_fraction` ignored, `eps_s` 0, keys optional, format 2 kept) and the shipped calibration refit . **v1.16 leftovers** (branch `emitter-w1`, NOTES-BFEPS §4): defined W = 2 shift (PTX shl), exact s maxima, W-aware occupancy query; W = 1 for N ≤ 8 evaluated and not adopted (pack −2.7 % < 3 % bar, +11 % library) | N ≥ 15 pack phases; data-dependent pack cost | eval findings/bf-eps-implementation.md, findings/openitems-emitter.md | S | done |

## Phase B — Interfaces

| # | Item | Addresses | Size | Your decision |
|---|---|---|---|---|
| B1 ✅ | **Python bindings for contraction** (done 2026-10-05, DESIGN v1.9 §6d): `python/immerdink` `Plan`, `Pack`, `PlanCache`, einsum front end `immerdink.contract`, raw entry points `contract_ptr` / `pack_ptr`. Decided by Eric: ctypes over the C ABI (no nanobind, no build dependency), any `__cuda_array_interface__` / DLPack array or raw pointer (`DeviceArray`), no array library required; float64 only; no host↔device copy, no allocation, caller's stream and workspace; calls capture-safe (tested: graph capture and replay). Exact footprints from the C library (`workspace_bytes`, `device_bytes`, `host_bytes`, `lowering`). Per-call host time on a 16³ call: bare ctypes `imd_contract` 3.9 µs, `contract_ptr` +0.05 µs, `Plan.contract` with CAI arrays +0.9–1.0 µs, `immerdink.contract` (cached plan) +1.9–2.1 µs (`bench/python_overhead.py`). Host queries on a hot path: `immerdink.planner` (DESIGN v1.11 §6e; `Planner.query_arrays` takes the device API's arrays / Layouts, 1.6–1.8 µs per workspace query vs 7.5–8.8 µs for `immerdink.workspace_size`). Test `python_device` (pytest, 26 tests, bit-exact vs the oracle incl. packed operands, threads, streams, the CAI v3 stream policy (default "check", opt-out "ignore"), plan-cache `clear()` / `freeze()`, errors; no CuPy / PyTorch needed) | usability from Python/other projects; ehrenfest integration tests | M | done |
| B2 ✅ | **Performance model** (done 2026-10-05, DESIGN v1.8 §6c, docs/NOTES-B2.md): libimmerdink_host `imd_perf_predict` / `imd_perf_predict_pack` / `imd_perf_rank` (host API v6; Python `host.predict`, `host.rank`) — per-phase and total time and TFLOPS-eq from features computed exactly from the lowering, linear in calibrated per-kernel parameters (K4: roofline of the A3 round model and DRAM bytes beyond an effective L2; a data-dependent eps-path fraction with a typical-data default and an exact bracket); ranking of N × g × vec mode × packed operands inside a memory budget with exact footprints and plan-time statuses. Shipped RTX 4090 calibration (`key = value` file, embedded), `tools/calibrate.sh` for another GPU (~12 min of GPU time). Hold-out (114 calls, disjoint shapes): median / p90 error 3.2 / 8.4 % on ≥ 1 ms calls, 5.1 / 17.5 % at 100 µs – 1 ms, 11.7 / 19.3 % below 100 µs (all targets met); e.g. sq8192 N = 14 37.05 TFLOPS-eq measured vs 37.78 predicted. Open: KF at N ≥ 15 on mid-size shapes 20–30 % low. **Fidelity follow-up** (2026-10-05, DESIGN v1.10 §6c, host API 7, calibration format 2, branch `b2-fidelity`, NOTES-B2 §6): wave / occupancy terms from launch rules shared with the kernels (measured CTAs per SM; KL / K2 / K3 memory waves, K5 DRAM term; K4's slow chunks are k̂ mod 32 = 16, unaligned residue rows), BURST / SUSTAINED regimes (power-cap model, default SUSTAINED; sustained windows median error 1.5 %), COLD / WARM cache state (COLD +4–16 % on L2-sized calls; WARM ≈ REPEAT), 80 % prediction bands (2.5 / 97.5 hold-out quantiles, 84 % cross-validated coverage) and rank ties within a fitted time-ratio window. Post-BIOS recalibration: hold-out ≥ 1 ms 1.6 / 6.2 % (median / p90), 100 µs – 1 ms 6.3 / 15.2 %, < 100 µs 6.8 / 13.4 %, all targets met. Reviewed 2026-10-05: default rank order TIME, ties opt-in. Later (NOTES-B2 §6.8): the K4 alignment kernel fix (K_c' = 131040 and k̂ padded to a multiple of 32: half of all k̂ pay 28–38 % in K4; a layout change, so DESIGN and TLA+ first), a settled-clock / hot calibration point, a clock-scaled e_byte. **Clock-scaled byte energy** (2026-10-06, DESIGN v1.15 §6c.7, host API 11, branch `hotclock`, NOTES-B2 §9.1): optional `power.byte_f_pj` (absent = 0, bit-identical), folded view for v7–v10 callers, `perf_fit --power-form scaled`, 60 s pre-heat sustained windows measured. **Combined refit** (2026-10-06, branch `followups-combined`, NOTES-B2 §10): eps path retired (DESIGN v1.15 §6c.1), shipped calibration refit on the v1.14 kernels with `power.byte_f_pj` 301 pJ/B, e_tc 0.708 pJ/op; hold-out targets met in every size class (as shipped before, the < 1 ms classes were missed on the new kernels). Open: recollect all 14 sustained windows (all ran pre-v1.14 commit 0787164) at the next sustained run; the hold-out gain is almost entirely the eps retirement (the refit is worse than old θ on < 100 µs calls; KF N = 8 and K3 predicted fast). **Model fix** (2026-10-06, DESIGN v1.17 §6c, host API 12, branch `model-fix`, NOTES-B2 §11): additive optional features `kf.elem` (KF per-element chain) and `pack.dram` with the PACK L2-hit rule (`warm.pack_l2_bytes`), format 2 kept, f_ref by parabola vertex with a nested LOO figure (1.19 %); full refit with all 14 sustained windows recollected: hold-out < 100 µs 3.8 / 12.9 %, 100 µs – 1 ms 2.6 / 9.6 %, ≥ 1 ms 2.2 / 6.6 % (median / p90), K3 phase 13.3 / 22.4 → 4.9 / 14.7 %. Open: KF roofline, W = 3 KF on tiny shapes, K4 on tiny shapes, capped-clock bias and r_mm power. **Minor items** (2026-10-06, DESIGN v1.18 §6c.8, host API 13, branch `perf-minor`, NOTES-B2 §12): cache term with a per-call REPEAT saving and a clean-L2 state (`IMD_PERF_CACHE_CLEAN`), the PACK set with K4's W planes (L_hit 1.1 × L2), busy-GPU power + DRAM energy + boost clock (γ 2.5), all optional keys; KF roofline refuted, KF read / write split and an E = 4 term not adopted; refit: hold-out 100 µs – 1 ms p90 10.3 → 6.9 %, other classes within noise of the v1.17 calibration (< 100 µs p90 +1.4; against a v1.17 refit on the same records ≥ 1 ms median 1.6 → 2.6, a trade-off), 1024³ N = 14 +14.9 → +6.3 % (in-sample for the cache term), SUSTAINED nested LOO 2.34 → 1.40 % after the review fix (power solve with the cache-state time, per-fold boost; clock 6.6 → 0.7 %, power max 81 → 10 %). **c dropped** (branch `perf-minor-noc`, independent reviewer's verdict): the per-call REPEAT saving `warm.call_ns` is not identifiable, refit with `--cache-terms delta,omega` (key kept, 0 = off): hold-out < 100 µs p90 12.2 → 10.7 %, 100 µs – 1 ms p90 6.9 → 8.2 %, 1024³ N = 14 +6.3 → +10.8 %, small COLD calls ≈ 1.2 µs faster. Open (NOTES-B2 §12): COLD unmeasured for res > 0, CLEAN / WARM possibly launch timing (with it, whether a per-call saving returns), D_dram step, unstable power coefficients. Open: streaming K2 of g < N KL calls, pre-packed g < N S, tiny-shape K4 / KF. **Hot-path planner** (2026-10-05, DESIGN v1.11 §6e, branch `planner-fast`): `immerdink.planner` (`Query`, `Planner`, opt-in `Memo`, lazy result views), bit-identical to `host.py`, per query 0.8–1.8 µs instead of 8–20 µs (C floor 0.25–0.86 µs), `rank` in one C call, a memo hit 0.6–1.0 µs; pure ctypes, no C API change, no nanobind (`bench/planner_overhead.py`, test `host_planner`). **Accuracy-aware ranking** (2026-10-05, DESIGN v1.12 §6f, host API 8, branch `b2-accuracy`, NOTES-B2 §7): `imd_err_estimate` / `imd_err_min_moduli`, predict `err_bound` / `err_typical`, rank flags candidates missing an error target as infeasible, so `rank[0]`, if feasible, is the cheapest configuration meeting it. Metrics normwise (no statistics needed), elementwise (ρ), absolute (norm bound); optional ℓ1/ℓ2 ratios tighten the bound up to ~9× on decaying / wide data. Rigorous bound = PROOFS L3c (L3a composed with the final rounding; subnormal-safe ABSOLUTE term), reference `params.error_estimate`, 0 violations in 300 held-out GPU cases (k ≤ 9.4e4, φ = 0.5–4, 2^±300 scaling). Opt-in typical estimate (Hoeffding, RN): 216 / 216 random-mantissa cases covered at the default p = 2⁻⁴⁰ (max 0.19 of it in the emulation regime), ~⅔ modulus cheaper than the bound; not valid for rows of equal entries (up to 20× above). Python `host.Accuracy`, `planner.Query.min_moduli` (~1.7 µs). Reviewed 2026-10-05 (NOTES-B2 §7.4) | callers choose N, g, vec_mode by cost; ehrenfest planning | M | done |
| B3 | **CI without a GPU**: host-only build (CUDA-free lib), oracle, params, TLC subset, Python tests on GitHub Actions; GPU tests stay local | regressions caught on every push to dev | S | OK to use GitHub Actions minutes? |
| B4 | Packaging (conda/pip for host lib + Python) | install outside this repo | S–M | when needed by ehrenfest |

## Phase C — Precision

| # | Item | Addresses | Size | Your decision |
|---|---|---|---|---|
| C1 ✅ | **Adaptive precision** — options: (a) per-call N (re-pack; simplest), (b) auto-N from the M5 elementwise rule (N grows with log‖a‖‖b‖/‖x‖), (c) **Ozaki-I slice mode** (prefix slices: one packed operand serves every precision). Design: docs/NOTES-C1.md. **Stage 0 done (2026-10-07, DESIGN v1.19 §6g):** precision phases on host API 13 (a plan and a pack per N), footprints published from API 13 on (§6a F1–F3: workspace and pack bytes nondecreasing in N and g, `imd_pack` writes nothing beyond `pack_bytes`), the re-pack-in-place rule, `PackSpec.with_moduli` and the host-side `PackedBuffer` guard; cold capture at a new N works, so no plan-time preload. **Stage 1 done (2026-10-07, DESIGN v1.19 §6g.10–§6g.12):** C1(b) on the host, Python only: `immerdink.precision.PrecisionPlan` (per-phase N from targets: per-role pack cost composed over one rank, pack-mode masks and a BUDGET status, share groups ranked jointly, an optional DIRECT level, a monotone floor) and the rigorous `rho_from_output` (`cert_rho_recipe`); the forcing rule as an example (`bench/accuracy/schedule.py`). **Stage 2, M-d1 done (2026-10-07, CPU, NOTES-C1 §4.3):** every forcing-rule ramp meets the success criterion on Jacobi, DIIS(8) with and without a reset, and PPL + ring; the lagged ρ̂ from `rho_from_output` missed in 1 of 228 MET calls (IR7 closed); the caller guidance (DIIS reset at a switch, Davidson's recompute and its +5 iterations, Krylov started tight and relaxed by a tolerance scaled with the iteration count) is in DESIGN v1.19 §6g.12. M-b done. **Stage 5 (K5 statistics + a device a-posteriori certificate) deferred (triggers T1–T3;** NOTES-C1 §4.6, IR26, DESIGN §7): T1, a consumer issues ELEMENTWISE targets per phase and `rho_from_output`'s measured cost is ≥ 3 % of its run; T2, a consumer needs a rigorous per-call elementwise certificate on every call; T3, Eric asks for it; C1 needs no stage 5. **M-c ran (2026-10-07) and failed** (binding verdict, NOTES-C1 §5.9): the < 100 µs median was missed through two effects, each necessary, a small-N optimism on the KF path (1024³ at N = 4) and narrow-n KL calls (two KL effects: the wide pack KL A keeps only part of its REPEAT credit, the narrow pack KL B is slow in every cache state); the Q24 refit not adopted, the marks kept, no partial pass. **MC-3a executed once (2026-10-09; NOTES-C1 §5.11, DESIGN §6c.9):** the DESIGN §6c text from a per-phase account of the allowed records, one optional key (`warm.kl_drop`, the share of the REPEAT saving KL reads do not get; fitted 0.70), a fresh narrow-KL hold-out committed before the refit, one refit with Q24, a fresh full M-c run. Every §6c.5 class target is met on the fresh narrow-KL hold-out (4.3 / 15.7, 2.7 / 6.6 %), the v1.18 hold-out (all cases and the 66 without a shared view: 69 minus the 3 cache pairs), `mc.jsonl` with and without the repeat, and the fresh M-c run (1.8 / 7.6, 1.8 / 7.4, 3.3 / 13.2 %), but one pre-registered in-sample condition fails under its literal reading (K4 64x128 median +1.6 and 128x128 p90 +1.0 points, from Q24's records, not from the key), so **no pass is declared**: M-c stays failed, the marks stay, the shipped calibration is unchanged, KL B is an open model defect (DESIGN §7; [GitHub issue #7](https://github.com/Yurgenschmidt/immerdink/issues/7) (label backlog)), and **MC-3 is closed without a calibration change**; independent review (2026-10-09, binding, ruling A) reads the condition against the shipped fit's table, so MC-3a does not pass, the candidate calibration stays in immerdink-eval, and C1's done condition ("M-c has passed") was amended by Eric after M-d2 (below). **M-d2 ran on 2026-10-09 and PASSES** (NOTES-C1 §5.12; driver `bench/accuracy/md2_time.py` re-registered at fce29e9 with the NaN-filled bit-exact check): the schedule against fixed N = 14, normal / decay_opp, PPL view 0.769 / 0.769 (bar 0.750; 6.0 against 4.6 TFLOPS-eq, 45.2 against 58.8 ms), DF 0.695 / 0.698 (bar 0.664; 39.3 against 27.3 TFLOPS-eq), 4096³ 0.696 / 0.692 (bar 0.673; 43.9 against 30.5), all inside their bands and bit-exact; `bench/first_call.py --sweep` re-run on the current build. **Done as amended 2026-10-09 (decision by Eric):** his decision amends the done condition (NOTES-C1 §4.11) "M-c has passed", because M-d2 passed on the shipped calibration; M-c stays FAILED, MC-3a is not a pass (ruling A), and the marks `[M, model-only, outside hold-out]` for N outside {8, 10, 14, 16} stay. Its other conditions (stages 0 and 1, the round-2 stage-0 GPU tests, M-d1, M-d2, this row) are met. **Open outside C1:** `PrecisionPlan` cannot read one share group's single pack through both roles, which the DF-CCSD self-contractions R1, R2, hh and Lld1 need; candidate member role "A=B" (DESIGN v1.19 §6g.9; NOTES-C1 M-b; not the pack mode "AB", which means two separate packs); **trigger:** the ehrenfest-side integration of the B2 performance model declaring DF-factor sharing | iterative methods that need full precision only near convergence; N = 8 is ~1.6× faster than N = 14 | L | C1 = (a) per-call N (plan + pack per N) + host-side (b) (PrecisionPlan, min_moduli/rank, rigorous ρ-from-output helper); (c) Ozaki-I slices parked with triggers (NOTES-C1 §3.3); TLA+ for slices deferred to the slice trigger — approved on Eric's behalf by the independent reviewer (NOTES-C1 IR18); Eric may overrule. Stage 5 deferred (triggers T1–T3; NOTES-C1 IR26) |
| C2 ✅ | **K-equilibration (power-of-two K-weights, guarded, staged and gated) + K-segmentation recipe; accurate mode re-rejected (NOTES-C1 §2.8)** (was: accurate-mode scaling). **Done 2026-10-07** by its definition of done (NOTES-C1 §4.11: M-a published, stage 3 shipped with L3c and L7 in Lean, the stage-4 gate decided (closed), the stage-6 gate decided (deferred), each with its trigger, this row retitled). **Stage 2, M-a done (2026-10-07, CPU; NOTES-C1 Status, §4.5, §5.6; immerdink-eval findings/c1-evidence.md):** `oracle.kweights` (the §4.5 rule, multi-partner mode) and the C2 study at realistic sizes on psi4 operands. **Stage 4 (caller-side K-equilibration, `imd_kweights`) closed: its pre-registered gate fails** (no real R1–R6 contraction has guard = 1; K-eq reaches 2–47 % lower TFLOPS-eq than fast mode there at the normwise targets, +2 % to +89 % time, N = 9–12 [M, model-only, outside hold-out], and 1–36 % lower at the ew8 ones); revival trigger: **a real-operand family meeting gate (i)** (guard = 1 and a ≥ 5 % net gain or a newly reachable elementwise target), with the re-registered (ii) and must-meet set of NOTES-C1 §4.5. **Stage 6 (library-internal weights) deferred**; trigger: a revived stage 4 that ships and passes M-e, plus a real fixture where internal weights remove ≥ 5 % of pre-scaling / scaled-copy cost (NOTES-C1 §4.7). **Stage 3 done (2026-10-07, DESIGN v1.19 §3.8 "Segmented accumulation", PROOFS L7; CPU and Lean, no ABI change):** K-segmentation is a documented caller recipe (Q15 (a), confirmed by M-a: S = 2 saves 2–4 moduli on banded anti-correlated synthetic data and at most 1 on the real operands; it needs 1–4 more moduli than K-equilibration on every guard-accepted Tier-L case, while at normwise 1e−15 it saves one modulus on several real operands where K-equilibration saves none), with its rigorous bound and request transform (`cert_kseg_composition`, `oracle.contract_segments`) and L3c + L7 in Lean; the §7 rows rewritten with M-a's figures and every trigger. Reviewed (approve-with-fixes, fixes applied; NOTES-C1 §5.7) | more bits per modulus ⇒ smaller N at equal accuracy | M | retitled as above, approved on Eric's behalf by the independent reviewer (NOTES-C1 Q7, IR18); Eric may overrule; after C1 |

## Phase D — New capabilities

| # | Item | Addresses | Size | Your decision |
|---|---|---|---|---|
| D1 ✅ | **Packed-operand reuse** — pack an operand once, use it in many contractions (kernel-level: caller owns the packed buffer). Explicit handle (decided). Design approved 2026-10-03 (all §6b.10 recommendations); **implemented 2026-10-03** (DESIGN v1.7 §6b, host API v5: `imd_pack_create` / `imd_pack` / `imd_plan_create_packed` / `imd_contract_packed`, the CUDA-free sizing and compatibility queries; bit-exact; spec: IndexMap adopted orders, Pipeline packed slot, HostAPI pack handle, PackedOperand; docs/NOTES-D1.md). §6b.11 null-pointer clarification accepted (Eric, 2026-10-04) | same integrals/amplitudes in many contractions; pack is 10–15% of large calls, more at small g | M | interacts with C1(c) |
| D2 | Complex (2M / 3M via the moduli table) | complex-valued workloads | M | needed by ehrenfest? |
| D3 | **Packed symmetric contractions**, generic permutational symmetry (DF-CCSD PPL). Eric (2026-10-03): ideally **one kernel fits all** symmetry patterns; if that gets too hard, split it into separate sub-problems. Use TLA+ to settle whether the generic design is correct before choosing. **Starts with a design/theory discussion with Eric to narrow the questions (2026-10-04); no agent work before that** | memory and flops of symmetric tensors; no generic kernels exist even without Ozaki | L–XL (research) | after D1; symmetry descriptor API |
| D4 | Fused variants (pack inside the GEMM main loop; MEMORY_MODEL §7) — **part 1 done** (2026-10-03, user decision: K1 + pack fusion for large shapes first): per-operand launch KL = K1 + group 1's pack for k̂ > 1024 (DESIGN v1.6, host API v4 `fused_large`); DRAM reads of the scale + pack phase halved at g = N (one operand read saved at any g; workspace unchanged); N = 8: r_skinny 3.02 → 2.39 ms, r_bigk 7.39 → 6.67 ms, r_mm 2.19 → 2.10 ms; sq2048–sq8192 and t_nn / t_df / t_cc / t_permout 8–18 % faster at N = 8; small shapes (KF) unchanged; docs/NOTES-D4.md | workspace and pack traffic | L | part 2 (pack inside the GEMM) **deferred** (2026-10-04): part 1 closed the targeted gaps, K4 is at 90–98 % of bound on large shapes, and D1 packed operands already cut workspace; revisit only for a memory-tight use case |

## Phase E — Hardware

| # | Item | Addresses | Size | Your decision |
|---|---|---|---|---|
| E1 | **Hopper/Blackwell back ends** (CUTLASS 3.x / wgmma) — Hopper is in dev; continued as track T | server GPUs; where emulation actually beats native FP64 | L | needs H100/B200 access |

## Phase F — Verification and write-up

| # | Item | Addresses | Size |
|---|---|---|---|
| F1 | Test gaps: compute-sanitizer racecheck; a real n̂ > 16.7M split run (sampled check) | coverage | S |
| F2 | Paper track (if wanted): clock-locked runs, H100 numbers (E1), Lean proofs completed against DESIGN v1.3, write-up. **Clock-locked comparison done (2026-10-04)** (local evaluation workspace). **Lean proofs extended for issue #12 (2026-10-11)**: R1–R6, L5, L6, and the algorithm-level capstone at the real moduli with the shipped multipliers. The remaining unmodelled machine-level details are listed in PROOFS.md "Formalization status" | credibility | L |

## Out of scope (decided)

Internal tiling / out-of-core, host↔device transfers, immerdink-owned CUDA graphs or
streams, multi-GPU orchestration, a workspace-budget option (g + the host query API
instead), the K1 two-launch split (measured slower; kept in the spec only), the pinned-host K0 copy.
