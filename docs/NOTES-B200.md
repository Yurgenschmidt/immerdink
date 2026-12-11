# Issue 109: B200 (sm_100a) support, designed without the hardware

Status: design. No B200 is available to this project, and none is expected soon. Everything here is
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

dev compiles for `sm_100a` without errors (checked with a compile-only build). A B200 would run correctly but
untuned: it falls back to the RTX 4090's table set (the per-card constants and rules of
[NOTES-18.md](NOTES-18.md), flagged *approximate*) and to the legacy `mma.sync` K4. The Hopper K4 backend
([NOTES-22.md](NOTES-22.md)) cannot be reused: its `wgmma` instruction does not exist on sm_100a. B200's
full-rate INT8 instruction is `tcgen05.mma kind::i8`; one thread issues a whole-tile product, operands
come from shared memory, and the accumulator lives in a new 256 KiB per-SM *tensor memory* (TMEM).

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
tcgen05 K4.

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

Using the Hopper sequence set on today's `mma.sync` K4, without the tcgen05 K4, gives 1.1 to 1.5 times
the current B200 default. Its outputs are bit-identical to the default on sm_89, sm_90 and sm_120 by test;
sm_100 code generation has not been tested yet. Whether to make it the B200 default before any data
exist is an open decision, because table-set rows normally arrive with measurements ([NOTES-18.md](NOTES-18.md)).

## Design checks done without hardware

* `spec/Tcgen05Pipeline.tla` models the K4's two hand-offs: the shared-memory stages, and the
  double-buffered TMEM accumulator between the one MMA thread and the epilogue. The model follows the
  PTX ISA's completion-order, commit and fence rules. Each of 17 single mistakes, such as a missing
  wait, a missing fence or freeing TMEM too early, is caught. It also showed that every CTA of a pair
  must wait for all its stage releases before it exits.
* `spec/TmemAlloc.tla` asks whether blocking TMEM allocation can deadlock across kernels. Two 2-SM
  kernels placed crosswise can deadlock if a pair allocates one SM at a time. The planned K4 avoids this:
  it uses 209 KB of shared memory per CTA, so only a foreign CTA of at most about 17 KB fits beside it.
  Its 1-SM variant cannot deadlock this way at all.
* `tests/test_tc05_desc.cu` checks CuTe's INT8 MMA instruction descriptors against the PTX ISA's
  table for every legal INT8 shape.
