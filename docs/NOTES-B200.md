# Issue 109: B200 (sm_100a) support, designed without the hardware

Status: supported by design, never run. immerdink builds for the B200, chooses settings for it and predicts
its speed, but no B200 has been available to this project and none is expected soon. Everything here is
derived from NVIDIA's published specifications, public papers and code, compile-only checks of our own
objects, CPU models of data layouts, and TLA+ specifications. Every B200 performance number below is a
**prediction**, not a measurement.

## What and why

immerdink computes FP64 tensor contractions with the **Ozaki-II scheme**: it splits each FP64 operand into
small integer *residues* modulo N coprime *moduli* (N = 14 by default), runs one INT8 matrix product per
modulus on the tensor cores, and reconstructs the FP64 result with the Chinese Remainder Theorem (CRT).
The pipeline has three kinds of kernel: the *pack* kernels (KL, KF, K2, K3) build the residue planes;
**K4** runs the INT8 products and reduces each 32-bit integer result modulo its prime into one byte per
output (the *W planes*); **K5** does the CRT.

The NVIDIA B200 (compute capability 10.0) makes this scheme more attractive than any card immerdink
supports so far. Its datasheet gives 4.5 POPS of dense INT8 tensor throughput but 37 TFLOPS of FP64 (the
FP64 tensor-core and plain FP64 peaks are the same number), a ratio about four times Hopper's. So the
emulated path can be several times faster than native FP64 there, while tuning a native FP64 path gains
little.

## What a B200 gets today

A library built for `sm_100` or `sm_100a` runs on it with these choices (host API 29):

* **Multiply kernel (K4):** the `mma.sync` K4 that every card has. The faster `tcgen05` K4 described below exists,
  but it is off unless the build enables it and a test or benchmark asks for it.
* **Pack and CRT kernels:** the variants tuned on Hopper (the sm_90 *instruction-sequence set*, 65471). The
  model predicts 1.1 to 1.7 times the speed of the RTX 4090's variants, and the results are the same bits.
* **Other rules and constants:** the RTX 4090's table set, so the plan status is *approximate*
  ([NOTES-18.md](NOTES-18.md)).
* **Time predictions:** a table derived from the H200's and the model below, marked `PREDICTED`
  (`IMD_PERF_MARK_PREDICTED`), because nothing in it was measured on a B200.

The Hopper K4 backend ([NOTES-22.md](NOTES-22.md)) cannot be reused: its `wgmma` instruction does not exist on
sm_100a. B200's full-rate INT8 instruction is `tcgen05.mma kind::i8`; one thread issues a whole-tile product,
operands come from shared memory, and the accumulator lives in a new 256 KiB per-SM *tensor memory* (TMEM).

Two hazards shape the work:

* Some host code assumes there are exactly two table sets and that only compute capability 9.0 has a
  second K4 backend. A third table set would be silently zero-filled.
* `tcgen05.mma kind::i8` exists only for `sm_100a`-class targets, not for the B300 (`sm_103a`) or the
  `sm_100f` family target, where CUTLASS's INT8 atom compiles to a trap. Any tcgen05 code must therefore
  be gated on exactly compute capability 10.0.

## Plan in brief

Each step is a working branch `b200/109-<topic>` with a draft PR into the feature branch `b200/109`.

0. **Safety and build plumbing.** Compile-time checks on per-table arrays, an explicit table id
   wherever the K4 backend is chosen, calibration chosen by table id and card name, `sm_100a` in the
   architecture gates, and a gate that proves other cards' decisions and machine code are unchanged.
1. **Time model and predictions**, written before any B200 data exist.
2. **Device class 10.0**, with an exact compute-capability gate that keeps the B300 away from tcgen05.
3. **Pack and K5 occupancy on sm_100a** from compiler output.
4. **tcgen05 K4 design**: a TLA+ model of the tensor-memory pipeline (with its semantics quoted from the
   PTX ISA), and CPU checks of the data layouts built from the PTX tables.
5. **tcgen05 K4 backend**: used only when forced until it has been measured.
6. **A portable validation kit** for whenever B200 access appears.
7.-9. Calibration from that run, the next limiters (a fused K4 + K5, see issue 59; pack cuts), and
   native-FP64 plumbing after issue 75.

Rule for every PR: no other card changes. The machine code for sm_89, sm_90a and sm_120a, and the
host-side decisions for those cards, stay identical unless the PR says why.

## Predictions, before any B200 data

These come from a time model of each kernel. It uses B200 specifications, compiler output for sm_100a,
our own H100 and H200 profiles, and B200 measurements published by others. Nothing here has run on a
B200. All numbers assume N = 14 moduli, the Hopper instruction-sequence set on B200, and the planned
tcgen05 K4 of the plan: a tile shared by two SMs (256 × 256).

Two things learned since lower these numbers, and the table will be redone before it is frozen for a B200
run. First, published measurements show B200 holding 1.35-1.55 GHz under sustained tensor-core load,
below the model's central clock of 1.86 GHz; at 1.35 GHz the central values fall by 4-18 %. Second, the
first tcgen05 K4 actually built (version 0, below) is a one-SM tile, chosen for safety. It runs the tensor
core at the same rate but needs about 1.5 times the L2 traffic, which may cost up to about 10 % of a call.

The model has uncertain inputs, such as the INT8 rate the K4 really sustains, the L2 bandwidth and the
epilogue cost. "Range" is the lowest and highest result over every combination of those inputs at
their low, middle and high values, with the sustained INT8 rate between 2.7 and 3.654 POPS. The last
column lets that rate fall to 2.25 POPS, the lowest rate published for a large INT8 GEMM on B200.

| shape | TFLOPS-eq (central) | range | lowest if INT8 rate = 2.25 POPS |
|---|---|---|---|
| 8192³ | 177 | 134-195 | 118 |
| 4096³ | 135 | 98-147 | 89 |
| 2048² × 32768 (long k) | 118 | 93-129 | 84 |
| 8192² × 1024 (short k) | 99 | 60-111 | 57 |
| 16384 × 512 × 4096 | 75 | 56-81 | 53 |
| 16 × 1024³ (batched) | 51 | 33-62 | 32 |

Two reference points:
* Native FP64 GEMM (cuBLAS) on B200 is published at about 35.6 TFLOPS at 8192³. The prediction is 3.8 to
  5.5 times that, or 3.3 times if the INT8 rate falls to 2.25 POPS.
* Other Ozaki-scheme emulators, measured by their authors on B200 at 8192³ with 14 moduli: GEMMul8 about
  133 TFLOPS-eq (its current version, scaled from a GB200 measurement, about 142-146). EmuGEMM's
  Ozaki-II scheme: 156.

Using the Hopper sequence set with the `mma.sync` K4, without the tcgen05 K4, is predicted to give 1.1 to 1.7
times the speed of the RTX 4090's set. Its outputs are bit-identical on sm_89, sm_90 and sm_120 by test; on
sm_100 only its compilation is checked. It is the B200 default (decided 2026-12-10): the choice affects speed only.

## Design checks done without hardware

* `spec/Tcgen05Pipeline.tla` models the K4's two hand-offs: the shared-memory stages, and the
  double-buffered TMEM accumulator between the one MMA thread and the epilogue. The model follows the
  PTX ISA's completion-order, commit and fence rules. Each of 17 single mistakes, such as a missing
  wait, a missing fence or freeing TMEM too early, is caught. It also showed that every CTA of a pair
  must wait for all its stage releases before it exits.
* `spec/TmemAlloc.tla` asks whether blocking TMEM allocation can deadlock across kernels. It can for
  any CTA that waits on another SM while it holds TMEM: a 2-SM pair, or one-SM CTAs in a multicast
  cluster. A foreign kernel small enough to share our SMs (a pair of 16 KB beside the planned 2-SM K4)
  is enough. A one-SM CTA in a cluster of one never waits on another SM, so it cannot deadlock this way
  whatever the hardware does; that is why the first K4 built has that shape.
* `tests/test_tc05_desc.cu` checks CuTe's INT8 MMA instruction descriptors against the PTX ISA's
  table for every legal INT8 shape.

## The tcgen05 K4 backend, version 0 (Step 5)

**What it is.** A second K4 implementation for compute capability 10.0, beside the `mma.sync` K4, the
same way the Hopper backend sits beside it. It writes the same W bytes: the INT8 products are summed
exactly in 32-bit integers, so the order of the sums cannot change them. It is **off by default twice
over**:
- it is built only with `-DIMMERDINK_K4_TCGEN05=ON`;
- even then a plan uses it only when a test or benchmark asks for it (`IMD_TEST_K4=tcgen05` in the test
  harness, `--k4b tcgen05` in `imd_bench`). There is no B200 measurement yet, so there is no rule for
  choosing it, and a plan never picks it by itself.

**The kernel.** It is assembled from CUTLASS 4.8's sm100 GEMM (vendored and compiled, not copied) and our
own epilogue:
- one CTA per output tile of 128 × 256, with `tcgen05.mma` issued by one SM for its own tile
  (`cta_group::1`), in a cluster of one;
- 4 shared-memory stages of 48 KiB; two 256-column accumulators in tensor memory, so the epilogue of
  one tile overlaps the main loop of the next;
- an epilogue of 128 threads. Thread t reads output row t from tensor-memory lane t, 32 columns at a
  time, reduces them mod p with the same arithmetic as the other K4 kernels, and stores 32 bytes.

Why one SM and a cluster of one, rather than the faster-feeding two-SM tile: tensor memory is allocated
by a blocking instruction. A TLA+ model (`spec/TmemAlloc.tla`) shows that any CTA that waits on another SM
while it holds tensor memory can deadlock against another kernel's CTAs on the same SMs. That covers a
two-SM pair, and also a multicast cluster of one-SM CTAs. A one-SM CTA in a cluster of one never waits on
another SM, so it is safe whatever the hardware does. It runs the tensor core at the same rate; its cost
is more L2 traffic. The two-SM tile is the first candidate once a B200 run can measure both.

**What is checked without a B200.**
- `test_tc05_epilogue`: the epilogue's arithmetic on the RTX 4090, against `mma.sync`'s epilogue and a host
  reference.
- `test_tc05_epi_partition`: the epilogue's per-thread partition, on the host. Each thread holds its own
  row, read from the tensor-memory addresses the MMA wrote.
- `test_tc05_tmem` and `test_tc05_desc` (Step 4, PR #114) and `spec/TmemAlloc.tla` (PR #113): the layout
  tables from the PTX text, and the allocation model.
- `test_k4_tc05_select`: the host rules (device gate, legality, forced-only).
- `tools/check_k4_tcgen05_sass.sh`: the machine code. It checks 4 MMAs per K step and 8 tensor-memory
  loads; no other tensor-core path; no spills; and the MMA and the epilogue in separate loops.
- `tools/decision_ident.sh`: no other card's decisions change.
- `test_k4_tc05`: through the whole library on any device. On a B200 the same test is the first hardware
  check. It first builds the launch's TMA descriptors for every test shape and stops if one fails. Then
  every forced launch must be served by the tcgen05 kernel and match `mma.sync` bit for bit.
- `tools/check_tc05_build.sh`: builds the library with the backend and runs the CPU checks above; nothing
  else builds it, so run it after any change near the backend.

Launches v0 declines run on `mma.sync`, with the same bytes: add-mod launches (a K split into chunks)
and contractions with a packed operand (overlapping operand planes). A benchmark that forces tcgen05
must check the declined counter, or it may be timing `mma.sync`.

**What only a B200 can show.** That the kernel's output is right, its speed, and where it is limited.
The prediction for K4 on large multi-wave shapes is 0.63-0.71 of the INT8 peak at the central inputs,
0.32-0.79 over the whole range of the uncertain ones (the low end is a small-k shape whose epilogue does
not hide at the lowest clock), and about 0.5 if the sustained INT8 rate is as low as the lowest
published for B200. Per call, v0 is predicted at 0.96-0.99 of the planned 2-SM kernel. At the central
inputs the L2 feed limits it: its 128 x 256 tiles need about 19 TB/s of operand reads at the measured
GEMM rate, against 17-21 TB/s measured on B200. Elsewhere in the range the tensor pipe or its clock
limits it, or possibly shared-memory bandwidth, if the TMA writes and the MMA reads share it (not known).
(Time model v3, 2026-12-11, in the issue's analysis notes.)
