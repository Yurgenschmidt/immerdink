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
- `test_tc05_tmem` and `test_tc05_desc` (Step 4): the layout tables from the PTX text.
- `test_k4_tc05_select`: the host rules (device gate, legality, forced-only).
- `tools/check_k4_tcgen05_sass.sh`: the machine code. It checks 4 MMAs per K step and 8 tensor-memory
  loads; no other tensor-core path; no spills; and the MMA and the epilogue in separate loops.
- `tools/decision_ident.sh`: no other card's decisions change.
- `test_k4_tc05`: through the whole library on any device. On a B200 the same test is the first hardware
  check: every forced launch must be served by the tcgen05 kernel and match `mma.sync` bit for bit.

**What only a B200 can show.** That the kernel's output is right, its speed, and where it is limited.
The prediction is 0.59-0.73 of the INT8 peak for K4 on large multi-wave shapes, limited by the tensor
pipe or by the L2 feed (about 19 TB/s needed against 17-21 TB/s measured on B200).
