# Which GPUs immerdink supports, and how well

This page is for someone who wants to know whether immerdink runs on their GPU, what the library tells
them about it, and whether emulating FP64 with INT8 beats the GPU's own FP64 there.
The design behind it is in [NOTES-18.md](NOTES-18.md).

## What the library reports

immerdink emulates 64-bit floating-point matrix products with 8-bit integer tensor-core products.
Its speed depends on constants that were measured on one card, the RTX 4090. For any other card
the library has to answer two questions at plan creation, and it tells you the answers:

* **Which constants does this card get?** (the *table match*) `exact` means a table fitted on this
  very card. `arch` means a table fitted on another card with the same compute capability.
  `generation` means one from the same major architecture generation. `default` means the RTX
  4090's table, because nothing is closer.
* **What kind of code runs?** (the *code kind*) `native` is machine code built for this exact
  architecture. `compatible` is prebuilt code of an older minor version of the same generation
  (sm_80 code on an sm_86 card). `recompiled` means the library carries only portable code (PTX)
  for this card and the driver compiled it when the first plan was made. `unusable` means the
  library cannot run on this card with this build or driver.

The two combine into one **plan status**:

| status | meaning |
|---|---|
| `native` | tables fitted on this card, code built for it |
| `approximate` | it runs, with constants fitted on another card (or older-minor code); results are exact, speed and the planner's predictions are less reliable |
| `recompiled` | like the above, and the first plan creation was slower because the driver compiled the kernels |
| `unsupported` | no plan can be made; `imd_plan_create` returns `NOT_SUPPORTED` and `imd_device_info` says which kernel failed and why |

Results never depend on the status: the INT8 sums are exact integers, so the output is bit-identical
on every card that runs. Only speed, and the accuracy of the performance predictions, differ.

Ask for it in C with `imd_device_info(handle, &info)` and `imd_plan_info(plan, &info)`, in Python with
`immerdink.device_info()` and `plan.info`. The rule itself, for a card you do not have, is
`imd_device_select` / `immerdink.host.device_select((major, minor), sm_count, name)`.

## The cards

| Card | Compute capability | SMs | L2 | Status with the default build (arch 89) | Status with the release build | K4 path | Tables |
|---|---|---|---|---|---|---|---|
| RTX 4090 | 8.9 | 128 | 72 MiB | `native` (observed, 110 kernels checked in ~80 ms) | `native` | `mma.sync` (sm_80 code path) | exact (sm89, fitted here) |
| H100, H200 | 9.0 | 132 | H100 50 MiB, H200 60 MiB (reported by the cards) | with an sm_90 build (the cluster jobs, `CMAKE_CUDA_ARCHITECTURES=90`): code `native`, 110 kernels checked (observed on both cards, R1 2026-10-19, which then reported status `approximate` because no H100 row existed); with the default build (arch 89): `recompiled`, or `unsupported` (CUDA error 222) if the driver is older than the CUDA toolkit that built the library (expected, not observed) | H100: `native` by the rule (exact row, native code; not yet observed; "native" covers the K4 costs only, the performance calibration is still the sm89 one); H200: `approximate` (same table set, matched by architecture) | `mma.sync`; Hopper's `wgmma` is the subject of issues 16, 17 and 22 | `sm90` (K4 costs fitted on an H100, issue 20; performance calibration `default` until issue 23) |
| RTX PRO 6000 (Blackwell) | 12.0 | 188 | 128 MiB | as for Hopper | `approximate` (`default`) | `mma.sync`: ptxas 13.4.92 rejects integer `wgmma` / `tcgen05` for sm_120a (checked 2026-10-12) | `default` until issue 24 |
| B200 (never run; no hardware, issue 109, [NOTES-B200.md](NOTES-B200.md)) | 10.0 | 148 (third-party figure; NVIDIA publishes none) | 126.5 MiB (third-party figure) | `recompiled` (expected) | `approximate` (`default`; expected) with `100-real` added to the release list | `mma.sync` (compiles 1:1 to `IMMA` for sm_100a, checked 2026-12-10; its B200 rate is unknown). A `tcgen05` K4 exists, off by default (`IMMERDINK_K4_TCGEN05`, and only when forced). Hopper's `wgmma` does not exist on sm_100a | `default`, with the sm_90 instruction sequences; time predictions from a derived table marked `PREDICTED` |
| RTX 5090 (not measured; synthetic profile) | 12.0 | 170 | 96 MiB | not run | `approximate` (`default`; `arch` once an sm_120 row exists) | `mma.sync` | `default` |
| RTX 3090 | 8.6 | 82 | 6 MiB | `unsupported` (the default build's PTX is for architecture 89, which an older card cannot compile); with an sm_86 build (`CMAKE_CUDA_ARCHITECTURES=86`): `approximate`, code `native`, 113 kernels checked (observed 2026-12-05 at b12307d; all 238 GPU tests pass) | not run (the measured build is the sm_86 native one to the left); expected `approximate` (`generation`: the sm89 row), with sm_80 machine code running as `compatible`, which can be slower than a native sm_86 build | `mma.sync` | `generation` |
| A100 and other sm_80 / sm_86 cards (not measured) | 8.x | varies | | `unsupported` (the default build's PTX is for architecture 89, which an older card cannot compile); `compatible` if sm_80 machine code is built (the release build), `recompiled` if PTX of architecture 80 is | `approximate` (`generation`: the sm89 row) | `mma.sync` | `generation` |
| anything below compute capability 8.0 | | | | `unsupported` | `unsupported` | - | - |

"Release build" is `-DIMMERDINK_CUDA_ARCHS="80-real;89;90-real;100-real;120-real"`: machine code for each
shipped architecture plus portable code of sm_89. Its build time and size were put at about three to
four times those of the default (four K4 configurations for each architecture) before `100-real` joined the list;
the list of five has not been measured.
Rows marked "expected" follow from the rules in [NOTES-18.md](NOTES-18.md) and the measurements in it; the
first campaign run (R1) prints the real status of each cluster card.

Native FP64 is never used as a fallback. cuTENSOR and cuBLAS cover that, and calling them is the
caller's choice.

## Where emulation beats the card's own FP64

"Crossover": the smallest square size at which immerdink at DGEMM-level accuracy (N = 14 moduli,
max normwise error at or below cuBLAS DGEMM's) is faster than cuBLAS DGEMM on the same card.
All numbers are TFLOPS-equivalent (2mnk / time) from the issue 11 cluster runs
(`scratch/runs/20261011-180837` in generalWork, commit a52bd9b of the benchmark harness; `*` marks a
record whose own timing spread was above the limit, so read it as a hint).

| Card | 256³ | 512³ | 1024³ | 2048³ | 4096³ | 8192³ | Crossover |
|---|---|---|---|---|---|---|---|
| H100 | 1.35* vs 2.46* (0.55×) | 6.66* vs 14.1* (0.47×) | 13.9* vs 40.9* (0.34×) | 28* vs 48* (0.58×) | 42.8 vs 50 (0.86×) | 54.4* vs 45.6* (1.19×) | between 4096³ and 8192³ (only the 8192³ point is above 1, and noisy) |
| H200 | 1.36* vs 2.51* (0.54×) | 6.72* vs 14.3* (0.47×) | 14.3* vs 41.1* (0.35×) | 28.1 vs 48.7 (0.58×) | 43 vs 50* (0.86×) | 53.1* vs 46.8* (1.13×) | as H100 |
| RTX PRO 6000 | 1.79* vs 0.495* (3.61×) | 8.37* vs 1.06* (7.93×) | 20.7* vs 1.43* (14.5×) | 30.8 vs 1.58 (19.5×) | 44 vs 1.58 (27.8×) | 50.5* vs 1.58* (31.9×) | none: faster at every size measured (its FP64 rate is about 1.6 TFLOPS) |
| RTX 3090 | 1.09* vs 0.377* (2.9×) | 3.04 vs 0.417 (7.3×) | 7.26* vs 0.484* (15×) | 11.6* vs 0.54* (21.6×) | 12.9* vs 0.541* (23.9×) | 14.2* vs 0.54* (26.3×) | none: faster at every size measured (its FP64 rate is about 0.54 TFLOPS) |
| RTX 4090 | 1.56 vs – | 5.76 vs – | 13.2 vs – | 22.9 vs – | 32 vs – | 37.1 vs – | DGEMM not measured in this repository; its datasheet FP64 rate is 1/64 of its FP32 rate (about 1.3 TFLOPS), as low as the RTX PRO 6000's, so expect none |

Each cell is "immerdink vs cuBLAS DGEMM (ratio)". Rows for cards not listed are "not measured".
The RTX 3090 row is from a different run than the issue 11 rows: `bench/run_metrics.sh` with
`SWEEPS="imd compare"` on a desktop RTX 3090 (sm_86 build, commit b12307d, 2026-12-05; results kept
outside the repository in `immerdink-cachy-results/20261205-rtx3090`). The display was stopped and
persistence mode on, but the clocks were not locked. A 20 ms clock log of the large cases (sq4096,
sq8192, r_lowk, t_cc; 2026-12-07, `bench/clocklog.sh`) shows the card switching between its 1950 MHz
boost at about 200 W and about 1500 MHz whenever it reaches its 350 W power cap. That switching gives
the 10–12 % timing spread, which is why most records are marked `*`. The RTX 4090 row is immerdink
alone, from an older build (commit 197cd0f, 2026-10-04; [NOTES-D4.md](NOTES-D4.md) §5), and its clock
state was not recorded; the comparison campaigns that timed its DGEMM are kept outside this
repository. Cross-card comparisons are not made: each card is different hardware.
On Hopper the best other emulator (mostly cuBLAS's own FP64 emulation) is faster than immerdink
today in 12 of 17 benchmark cases (tracking issue 14); closing that gap is the point of issues 16 to 22.
On the RTX 3090 immerdink was faster than cuBLAS's FP64 emulation in all 17 cases, both at
DGEMM-level accuracy: 1.1–1.9× in 15 of them, 2.8× at 256³ and 33× on the tiny batched case s_batch
(256 GEMMs of 64³), where the emulation is slow. cuTENSOR's INT8 emulation did not engage: its output
was bit-identical to native FP64 in every case.

### Fewer moduli: speed against accuracy (RTX 3090)

N, the number of moduli, is also the number of INT8 GEMMs per call, so lowering it trades accuracy for
speed. Same build and conditions as the RTX 3090 row above (display stopped, clocks not locked;
`sweep_imd.txt` at N = 3, 4, 8, 2026-12-07; N = 14 from the 2026-12-05 run). TFLOPS-eq:

| N | 512³ | 1024³ | 2048³ | 4096³ | 8192³ | t_cc | max normwise error | worst componentwise bits |
|---|---|---|---|---|---|---|---|---|
| 3 | 5.96* | 15.7 | 35.0 | 53.8* | 62.7* | 52.6* | 1.1e-3 | 9 |
| 4 | 5.83* | 14.0 | 29.0 | 43.8* | 49.1* | 42.8* | 6.3e-5 | 13 |
| 8 | 4.91* | 10.2 | 18.7 | 22.8* | 26.2* | 23.0* | 1.0e-9 | 29 |
| 14 | 3.01 | 7.31 | 11.7 | 12.9* | 15.3 | 13.3* | 1.0e-16 | 52 |

The errors are the worst over all 17 cases of `sweep_imd.txt`. The normwise error is
`|c − r| / (‖a_i‖₂‖b_j‖₂)`, the DESIGN §3.8 metric; "componentwise bits" is the bench's `acc_bits_cw`.
At N = 3 and 4 the relative error of single outputs that are small through cancellation reaches order 1,
so those settings only suit uses that need accuracy relative to the operands' norms. The N = 8 row
repeats the 2026-12-05 run within 2–5 % at every case. The INT8 GEMM phase (K4, from the bench's phase
marks) runs at 224–275 INT8 TOPS in the large cases, 68–84 % of the card's dense INT8 peak at 1950 MHz
(82 SMs × 2048 ops per clock); it is 52–87 % of the call, more at larger N.

With the clocks locked at 1470 MHz (`sudo nvidia-smi -lgc 1470,1470`, the value the clock check
recommends: just below where the card reaches its power cap), the same four large cases at N = 3, 4,
8, 14 repeat with a spread of at most 0.8 % and no `*`. Throughput is 0–18 % lower than unlocked: the
short calls at small N, which unlocked run mostly at the 1950 MHz boost, lose the most, and sq8192 loses
0–3 % (59.2 / 46.7 / 25.4 / 14.9 TFLOPS-eq). K4 then runs at 228–240 INT8 TOPS on the squares
and t_cc, 92–97 % of the 247 TOPS peak at that clock, and 206–208 on r_lowk (k = 1024).

## Limits new K4 configurations must fit

* At most **4 K4 configurations** (`IMD_K4_CONFIG_COUNT`), and each one's launch parameters must fit the
  **256-byte parameter block** (`kK4BlobBytes`, `src/k4/k4_ops.hpp`). Both are checked by the test
  `device_kernel_sites`; a wgmma configuration (issue 22) either fits them or changes them together with
  the stored plan layout.
* Every kernel launched anywhere in the library must appear in the device-status check
  (`src/contract.cu` `kernel_occupancy_w` / `extra_kernel_versions`, `src/k4/k4_cfg.cuh`); the same test
  fails otherwise.

## Notes

* **Driver and toolkit.** Portable code (PTX) written by CUDA toolkit X can only be compiled by a driver
  that supports X. On the development machine (toolkit 13.4, driver 595.99, CUDA 13.2) a PTX-only build is
  refused with error 222. A build with machine code for the card does not need this.
* **Latency.** The first plan on a device loads and checks every kernel of the library, about 0.1 s when
  the code is native. With `recompiled` code the driver compiles all of them then, which can take seconds.
  Later plans on that device are not affected.
* **`CUDA_MODULE_LOADING=EAGER`** loads the kernels at the first CUDA call; an unusable build then fails
  there, and the library reports it the same way (`NOT_SUPPORTED`, with the CUDA error).
