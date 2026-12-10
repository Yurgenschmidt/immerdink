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

First estimate (N = 14, inferred from the datasheet and published B200 INT8 rates): about 147 TFLOPS-eq
at 8192³ against about 36 TFLOPS for native FP64 GEMM on B200. The estimate is being redone from a
first-principles model; this page will carry the result.
