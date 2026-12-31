// IMD_HWGEMM step 5 (docs/DESIGN.md §6i.7): the own kernel's sm_90 main loop with mma.m16n8k8
// for the 128x128 and 64x128 tiles, in plain CUDA (no CUTLASS mainloop).
//
// What and why. The stage-1 configurations run DMMA m16n8k4 through CUTLASS's multistage
// mainloop. Hopper also has m16n8k8: half the mma instructions and the shared-memory loads
// feeding them in 8-wide groups. On H200 (job 16879616, immerdink-eval analysis/20261209-
// copyv2-job) this loop beat the m16n8k4 production kernel of the same tile by 3-5 % on random
// data (mostly a higher clock under the power limit) and 5-10 % on 64x128 with small data;
// m16n8k16 lost there (short-scoreboard stalls); as a stream (IMD_K8_LOOP 2, below) it wins on every tile. The loop is the prototype step5/dmma_loop.cu with
// IK = 8, ST = 3, AHEAD = 2, AF16 = 1, BF16 = 0 and the strip tile order (hw_order.cuh).
//
// The bits. C(i, j) = sum over h ascending of A(i, h) B(h, j), each product added by one FMA
// into the accumulator, out-of-range terms as +0: the summation of stage 1, the own CUTLASS
// kernel and DIRECT (step-5 gate 2 compared the loop bit for bit with the ascending chain on H200;
// tests/test_hwgemm.py compares the library's results with DIRECT).
//
// The loop. A "step" is 16 values of h: both operands' slices go to shared memory by cp.async
// (a ring of 3 buffers) and are consumed in two groups of 8, one mma per group per (16 x 8) tile
// of the warp's 32 x 64 part of C (32 x 32 on 64x128 with eight warps). Each operand is h-fastest ("K": X(r, h) at r ld + h) or
// free-index-fastest ("F": X(r, h) at r + h ld). For an F operand of A, mma rows g and g + 8
// stand for rows 2g and 2g + 1 (one 16-byte shared load gives both); the epilogue maps them back.
// XOR terms spread 8 or 16 consecutive lanes over different banks.
//
// IMD_K8_EMU: the CPU check (immerdink-eval analysis/20261209-k8/emu_k8.cpp) defines it and
// supplies namespace k8's primitives itself (each GPU thread a fiber, every shared access and copy
// checked); only HwK8's device code is compiled then.
#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>

// The main loop (experiment, issue 75): 0 = the plain loop; 1 = its interior steps interleaved; 2 = m16n8k16 as a
// stream (64x128: with IMD_K8_W64 2, else 0). All give the same bits. "Interior" is explained at interior_interleaved.
#ifndef IMD_K8_LOOP
#define IMD_K8_LOOP 2
#endif
// The 64x128 tile's warps (experiment, issue 75): 0 = four of 32 x 64, the plain loop; 1 = eight of 32 x 32, the plain
// loop; 2 = eight, the stream loop. A C with fewer tiles than twice the SMs runs one block per SM, and then four warps
// leave a scheduler empty whenever its warp waits. H200, 1024^3: 0 40.6, 1 42.6, 2 47.9 TFLOPS.
#ifndef IMD_K8_W64
#define IMD_K8_W64 2
#endif
// The 64x64 tile: 1 = four warps of 32 x 32, 2 = eight warps of 16 x 32.
#ifndef IMD_K8_S64
#define IMD_K8_S64 2
#endif
// Ring buffers of the stream loop, 3 or 6 (copies go out 2 or 5 steps ahead of their use), for the 64x64 and the 64x128
// tile. A 64x64 step takes about 0.3 us on an H200, so 2 steps do not cover a read from DRAM.
#ifndef IMD_K8_ST64
#define IMD_K8_ST64 6
#endif
#ifndef IMD_K8_ST128
#define IMD_K8_ST128 3
#endif
// The 32x64 tile (hw_rules.hpp hw_fits_32x64: a C of few tiles), eight warps of 16 x 16, see pair_step. Its ring buffers, 3 or more, of two steps each. H200, before the short start (IMD_K8_LEAN): 5 give the same speed at k = 4096 and 4 % less at k = 1024.
#ifndef IMD_K8_ST32
#define IMD_K8_ST32 4
#endif

// Experiment (off): the 32x64 tile's launches overlap with the call before them (programmatic dependent launch, compute
// capability 9.0). A block may start while the previous kernel of the stream still runs, and waits before its first read of
// global memory until that kernel has completed and its results are visible. The next kernel may start when all blocks of
// this one have passed their trigger: 1 right after that wait, 2 after the last mma, before C is written.
// Every block that touches global memory must wait first: a wait covers only the kernel directly before. A stream that is
// being captured into a graph gets ordinary launches, so that the graph keeps ordinary edges.
#ifndef IMD_K8_PDL
#define IMD_K8_PDL 0
#endif
// The short start: shorter code around the loop of the 32x64 and 128x64 tiles. The mma and their order are the same.
// Default 6 (bits 2 and 4); 0 is the code without it. On an H200 it takes 0.7 to 1.1 us off a call of 8 to 29 us on 32x64
// and 1.5 us off one of 37 us on 128x64.
// Bit 1 (off: no gain on top of bit 2, and more registers and a stack): k a multiple of 32: the last pairs without the
// guarded copies, when nothing is left to copy (whole and partial tiles).
// Bit 2: aligned operands: the copies before the loop with the loop's own pointers instead of fetch(), whose code with all
// its guards is unrolled and run once per block. Partial tiles: k >= 128. Whole tiles: k >= 96 and a multiple of 32; without that
// condition the same calls took 0.2 to 0.3 us longer on an H200, with no more instructions (cause not known).
// Bit 4: the same for the 128x64 tile: whole tiles k >= 32, partial ones k >= 80 (they need an interior step, see nfull).
#ifndef IMD_K8_LEAN
#define IMD_K8_LEAN 6
#endif
// The short store for whole tiles of a plain C, see plain_c (default 1; 0 is the code without it, with the same bits). store()
// tests bounds, tables, alignment, alpha and beta for every pair of elements; at k = 128 that was almost half of the
// instructions of a 128x128 tile. On an H200, tiles with 128 rows gained 4 to 14 % at k = 128 and 2 to 6 % at k = 256 and 512.
#ifndef IMD_K8_SHORT
#define IMD_K8_SHORT 1
#endif
#ifndef IMD_K8_EMU
#include <cuda_runtime.h>

#include "../hwgemm.hpp"
#include "hw_order.cuh"
#endif

namespace imd::kernels {

#ifndef IMD_K8_EMU
extern __shared__ __align__(16) double hw_k8_smem[];

namespace k8 {
#define IMD_K8_DV __device__ __forceinline__
#define IMD_K8_CALL __device__ __noinline__  // a function of its own in the machine code, see run_part
IMD_K8_DV double lds(int o) { return hw_k8_smem[o]; }
IMD_K8_DV double2 lds2(int o) { return *reinterpret_cast<const double2*>(hw_k8_smem + o); }
IMD_K8_DV unsigned sadr(int o) {
  return static_cast<unsigned>(__cvta_generic_to_shared(hw_k8_smem + o));
}
// cp.async with a source size: bytes past it are written as zeros (the +0 terms of the edges)
IMD_K8_DV void cp16n(int d, const double* s, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sadr(d)), "l"(s), "r"(n) : "memory");
#endif
}
IMD_K8_DV void cp16(int d, const double* s) { cp16n(d, s, 16); }
IMD_K8_DV void cp8n(int d, const double* s, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(sadr(d)), "l"(s), "r"(n) : "memory");
#endif
}
IMD_K8_DV void commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> IMD_K8_DV void wait_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
#endif
}
IMD_K8_DV void sync() { __syncthreads(); }
IMD_K8_DV void grid_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
}
IMD_K8_DV void grid_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}
IMD_K8_DV void sts64(int o, int64_t v) { *reinterpret_cast<int64_t*>(hw_k8_smem + o) = v; }
IMD_K8_DV int64_t lds64(int o) { return *reinterpret_cast<const int64_t*>(hw_k8_smem + o); }
// Special registers read again where they are needed: nothing derived from them holds a
// register through the loop (the prototype's REREAD; 241 registers at 128x128).
#define IMD_K8_SREG(f, sreg) \
  IMD_K8_DV int f() { int v; asm volatile("mov.u32 %0, " sreg ";" : "=r"(v)); return v; }
IMD_K8_SREG(tid_, "%%tid.x")
IMD_K8_SREG(cx_, "%%ctaid.x")
IMD_K8_SREG(cy_, "%%ctaid.y")
IMD_K8_SREG(cz_, "%%ctaid.z")
#undef IMD_K8_SREG
// D = A B + D, m16n8k8, FP64 (sm_90). Elsewhere unreachable: hw_own_sm90_run runs on
// hw_sm90_usable() devices only.
IMD_K8_DV void mma(double* c, const double* a, const double* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64.rn {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+d"(c[0]), "+d"(c[1]), "+d"(c[2]), "+d"(c[3])
      : "d"(a[0]), "d"(a[1]), "d"(a[2]), "d"(a[3]), "d"(b[0]), "d"(b[1]));
#else
  (void)c, (void)a, (void)b;
  __trap();
#endif
}
// The same with 16 values of K: a: 8 values (4 depths of 2 rows), b: 4.
IMD_K8_DV void mma16(double* c, const double* a, const double* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64.rn {%0,%1,%2,%3}, {%4,%5,%6,%7,%8,%9,%10,%11}, "
      "{%12,%13,%14,%15}, {%0,%1,%2,%3};"
      : "+d"(c[0]), "+d"(c[1]), "+d"(c[2]), "+d"(c[3])
      : "d"(a[0]), "d"(a[1]), "d"(a[2]), "d"(a[3]), "d"(a[4]), "d"(a[5]), "d"(a[6]), "d"(a[7]), "d"(b[0]),
        "d"(b[1]), "d"(b[2]), "d"(b[3]));
#else
  (void)c, (void)a, (void)b;
  __trap();
#endif
}
IMD_K8_DV void count_interior() {}  // the CPU check counts interior steps: without any, a pass would mean little
IMD_K8_DV void count_lean(int) {}   // ... and the blocks and pairs that took a path of IMD_K8_LEAN
IMD_K8_DV void count_short() {}     // ... and the threads that took store_whole or store_whole_ab
}  // namespace k8
#else
#define IMD_K8_DV inline
#define IMD_K8_CALL inline
#endif  // IMD_K8_EMU

template <int TM_, int TN_, bool AK, bool BK>
struct HwK8 {
  static constexpr int TM = TM_, TN = TN_, IK = 8;
  static constexpr int ST = IMD_K8_LOOP != 2 || TM_ == 128 ? 3 : TM_ == 32 ? IMD_K8_ST32 : TN_ == 64 ? IMD_K8_ST64 : IMD_K8_ST128;
  static constexpr int WM = TM_ == 32 || (TM_ == 64 && TN_ == 64 && IMD_K8_S64 == 2 && IMD_K8_LOOP == 2) ? 16 : 32, WN = TM_ == 32 ? 16 : (TM_ == 64 && (IMD_K8_W64 || TN_ == 64)) ? 32 : 64, MI = WM / 16, NJ = WN / 8;  // warp tile; mma tiles in it
  static constexpr int kThreads = TM / WM * (TN / WN) * 32;           // 256 (128x128, 64x128, 64x64, 32x64), 128 (128x64, and the others with 4 warps)
  static constexpr int KH = IK / 4, GR = 16 / IK;   // h per thread and mma row; groups per step
  static constexpr int STAGE = (TM + TN) * 16;      // one step's 16 values of K, in doubles: a ring buffer (kPair: half of one)
  static constexpr bool kPair = TM == 32;  // pair_step instead of stream_step
  static constexpr int kPdl = kPair ? IMD_K8_PDL : 0;
  static constexpr int NBUF = kPair ? 2 * ST : ST;  // steps in the ring
  static constexpr int kOff = NBUF * STAGE;         // A's and B's offsets for this lambda (2 x int64)
  static constexpr int kSmemBytes = (kOff + 2) * 8;
  static_assert(((TM == 64 || TM == 128) && (TN == 64 || TN == 128)) || (TM == 32 && TN == 64 && IMD_K8_LOOP == 2),
                "the 128x128, 64x128, 128x64, 64x64 and 32x64 tiles");
  static_assert(kThreads % 128 == 0, "fetch: the threads' rounds cover whole blocks of 16 rows");
  static constexpr bool kStream = IMD_K8_LOOP == 2 && (TM == 128 || TN == 64 || IMD_K8_W64 == 2);
  static constexpr int kPre = ST - 1;                         // steps (kPair: pairs of steps) copied before the loop

  struct Params {
    const double *A, *B;                // this lambda's operand: base + offset (in run)
    int64_t lda, ldb;
    int64_t a_bs, b_bs;                 // batch strides (when a_bat / b_bat is null)
    const int64_t *a_bat, *b_bat;       // per-lambda element offsets, or null
    int64_t a_shared, b_shared;         // > 0: a pack of this many batches, read at lambda mod it
    bool va, vb;                        // 16-byte cp.async for A / B (host: every pair aligned)
    double* C;
    int64_t c_si, c_sj, c_bs;           // affine C (when c_row / c_col / c_bat is null)
    const int64_t *c_row, *c_col, *c_bat;
    int m, n, k, steps;                 // m, n: the ends of this launch's rows / columns; steps = ceil(k / 16)
    int64_t z0, c_lam0;                 // lambda of blockIdx.z = 0; an affine C's batch is at (lambda - c_lam0) c_bs
    int i0, c_i0, j0;                   // the first row / column of this launch; affine C row i at (i - c_i0) c_si
    int tiles_n, lg_strip;              // column tiles; the strip width (log2, hw_order.cuh)
    double alpha, beta;
    bool vec2;                          // columns (j, j + 1), j even, are neighbours in C
    int c_plain;                        // plain_c(): whole tiles take store_whole (2) or store_whole_ab (1)
  };

  // The tile of this block (HwTileOrder::get_tile_offset, from the special registers each time)
  IMD_K8_DV static int m0(const Params& p) { return p.i0 + (k8::cx_() >> p.lg_strip) * TM; }
  IMD_K8_DV static int n0(const Params& p) {
    return p.j0 + ((k8::cy_() << p.lg_strip) + (k8::cx_() & ((1 << p.lg_strip) - 1))) * TN;
  }

  // Position (in doubles) of row r, depth h (0..15) in one operand's part of a buffer; X = its rows.
  template <bool KF, int X> IMD_K8_DV static int pos(int r, int h) {
    if (KF) return 16 * r + (h ^ 4 * (r & 3));
    return X * h + (r ^ 4 * (h & 3));
  }

  // Copy one step (h = 16 sf .. 16 sf + 15) of rows r0 .. r0 + X - 1 (those below `rows`).
  // Each thread copies N pairs; eight consecutive lanes cover one 128-byte line.
  template <bool KF, int X>
  IMD_K8_DV static void fetch(int dst, const double* base, int64_t ld, bool vec, int r0, int rows,
                              int k, int sf) {
    constexpr int N = X * 8 / kThreads, Q = kThreads / 8;  // pairs per thread; lines per round
    const int tid = k8::tid_(), q = tid >> 3, l = tid & 7;
    const int r = KF ? q : 16 * (q >> 4) + 2 * l, h = KF ? 2 * l : q & 15;
    const double* src =
        base + (KF ? (r0 + r) * ld + (16 * int64_t{sf} + h) : r0 + r + (16 * int64_t{sf} + h) * ld);
    const int d = dst + pos<KF, X>(r, h), left = k - 16 * sf, dd = KF ? 16 * Q : Q;
    const int64_t ds = KF ? Q * ld : int64_t{Q};
    if (vec && r0 + X <= rows && left >= 16) {  // the usual case
#pragma unroll
      for (int it = 0; it < N; ++it, src += ds) k8::cp16(d + dd * it, src);
      return;
    }
#pragma unroll
    for (int it = 0; it < N; ++it, src += ds) {  // edges, k mod 16, 8-byte alignment
      int c = KF ? left - h : rows - r0 - r - Q * it;  // elements of the pair that exist
      if (KF ? r0 + r + Q * it >= rows : h >= left) c = 0;
      c = c < 0 ? 0 : c > 2 ? 2 : c;
      // no element: no source byte is read, but the address must stay a valid one
      const double* s = c > 0 ? src : base;
      if (vec) {
        k8::cp16n(d + dd * it, s, 8 * c);
      } else {
        k8::cp8n(d + dd * it, s, c > 0 ? 8 : 0);
        k8::cp8n(d + dd * it + 1, c > 1 ? s + 1 : base, c > 1 ? 8 : 0);
      }
    }
  }

  // One depth h = h0 + t + 4 y of one fragment: A's rows of mma block mi (two values: rows x = 0, 1), and B's
  // columns nj, nj + 1 (nj even).
  IMD_K8_DV static void load_a1(double* a, int mi, int y, int sa, int h0, int g, int t) {
    const int h = h0 + t + 4 * y;
    if (AK) {
      const int o = sa + 256 * mi + pos<true, TM>(g, h);
      a[2 * y] = k8::lds(o), a[2 * y + 1] = k8::lds(o + 128);
    } else {
      const double2 v = k8::lds2(sa + 16 * mi + pos<false, TM>(2 * g, h));
      a[2 * y] = v.x, a[2 * y + 1] = v.y;
    }
  }
  IMD_K8_DV static void load_b1(double (&b)[NJ][KH], int nj, int y, int sb, int h0, int g, int t) {
    const int h = h0 + t + 4 * y;
    if (BK) {
      const int o = sb + 128 * nj + pos<true, TN>(g, h);
      b[nj][y] = k8::lds(o), b[nj + 1][y] = k8::lds(o + 128);
    } else {
      b[nj][y] = k8::lds(sb + 8 * nj + pos<false, TN>(g, h));
      b[nj + 1][y] = k8::lds(sb + 8 * nj + pos<false, TN>(g + 8, h));
    }
  }

  // The copies of the interior steps: this thread's sources (advanced one step of K at a time, so no index is computed
  // in the loop) and its places in a ring buffer. Only for a full tile with 16-byte copies, see interior(). With the short start (IMD_K8_LEAN)
  // also the copies before the loop, on partial tiles through copy_clamped and copy_part.
  static constexpr int NA = TM * 8 / kThreads, NB = TN * 8 / kThreads, Q = kThreads / 8;  // pairs per thread, as fetch
  struct Copies {
    const double *pa, *pb;
    int64_t ia, ib, sa, sb;  // per copy, per step
    int da, db;
    IMD_K8_DV Copies(const Params& p, int sf) {
      const int tid = k8::tid_(), q = tid >> 3, l = tid & 7;
      const int ra = AK ? q : 16 * (q >> 4) + 2 * l, ha = AK ? 2 * l : q & 15;
      const int rb = BK ? q : 16 * (q >> 4) + 2 * l, hb = BK ? 2 * l : q & 15;
      const int64_t ka = 16 * int64_t{sf} + ha, kb = 16 * int64_t{sf} + hb;
      const int ia0 = m0(p) + ra, jb0 = n0(p) + rb;
      pa = p.A + k8::lds64(kOff) + (AK ? ia0 * p.lda + ka : ia0 + ka * p.lda);
      pb = p.B + k8::lds64(kOff + 1) + (BK ? jb0 * p.ldb + kb : jb0 + kb * p.ldb);
      ia = AK ? Q * p.lda : int64_t{Q}, ib = BK ? Q * p.ldb : int64_t{Q};
      sa = AK ? 16 : 16 * p.lda, sb = BK ? 16 : 16 * p.ldb;
      da = pos<AK, TM>(ra, ha), db = 16 * TM + pos<BK, TN>(rb, hb);
    }
    IMD_K8_DV void copy(int e, int wr) const {  // the e-th of a step's NA + NB copies, into buffer wr
      if (e < NA) k8::cp16(wr + da + (AK ? 16 * Q : Q) * e, pa + e * ia);
      else k8::cp16(wr + db + (BK ? 16 * Q : Q) * (e - NA), pb + (e - NA) * ib);
    }
    // The same for a partial tile. Which copies exist does not change along K. The places of the others may hold
    // anything: a missing row of A or column of B only reaches the sums of that row or column, which store() skips.
    // sizes: bits 2 e and 2 e + 1 hold copy e's size in units of 8 bytes (0: no such row or column).
    IMD_K8_DV static int part_sizes(const Params& p) {
      const int tid = k8::tid_(), q = tid >> 3, l = tid & 7, rf = 16 * (q >> 4) + 2 * l;
      const int la = p.m - m0(p) - (AK ? q : rf), lb = p.n - n0(p) - (BK ? q : rf);
      int v = 0;
#pragma unroll
      for (int e = 0; e < NA + NB; ++e) {
        const int n = e < NA ? la - Q * e : lb - Q * (e - NA);  // rows / columns from this copy's first one to the end
        v |= (n <= 0 ? 0 : (e < NA ? AK : BK) || n > 1 ? 2 : 1) << 2 * e;
      }
      return v;
    }
    IMD_K8_DV void copy_part(int e, int wr, int sizes) const {
      const int n = sizes >> 2 * e & 3;
      if (n == 0) return;
      if (e < NA ? AK : BK) copy(e, wr);
      else if (e < NA) k8::cp16n(wr + da + Q * e, pa + e * ia, 8 * n);
      else k8::cp16n(wr + db + Q * (e - NA), pb + (e - NA) * ib, 8 * n);
    }
    // A partial tile with an even number of rows and columns (where they are copied in pairs), without branches: a copy
    // whose row or column does not exist reads the tile's first one instead. All its copies have 16 bytes.
    static IMD_K8_DV bool even(const Params& p) { return (AK || (p.m - m0(p)) % 2 == 0) && (BK || (p.n - n0(p)) % 2 == 0); }
    IMD_K8_DV int clamp(const Params& p) {  // bit e: copy e exists
      const int tid = k8::tid_(), q = tid >> 3, l = tid & 7, rf = 16 * (q >> 4) + 2 * l;
      const int ra = AK ? q : rf, rb = BK ? q : rf, la = p.m - m0(p) - ra, lb = p.n - n0(p) - rb;
      if (la <= 0) pa -= AK ? ra * p.lda : int64_t{ra};
      if (lb <= 0) pb -= BK ? rb * p.ldb : int64_t{rb};
      int v = 0;
#pragma unroll
      for (int e = 0; e < NA + NB; ++e) v |= (e < NA ? la - Q * e > 0 : lb - Q * (e - NA) > 0) << e;
      return v;
    }
    IMD_K8_DV void copy_clamped(int e, int wr, int have) const {
      const bool h = have >> e & 1;
      if (e < NA) k8::cp16(wr + da + (AK ? 16 * Q : Q) * e, pa + (h ? e * ia : 0));
      else k8::cp16(wr + db + (BK ? 16 * Q : Q) * (e - NA), pb + (h ? (e - NA) * ib : 0));
    }
    IMD_K8_DV void next() { pa += sa, pb += sb; }
  };
  // Whether this block has interior steps: a full tile, both operands copied 16 bytes at a time.
  IMD_K8_DV static bool interior(const Params& p) {
    return p.va && p.vb && m0(p) + TM <= p.m && n0(p) + TN <= p.n;
  }

  IMD_K8_DV static double out(const Params& p, double d, double c) {  // §3.7 store_out, as hw_own.cuh
    const double e = p.alpha == 1.0 ? d : __dmul_rn(p.alpha, d);
    return p.beta == 0.0 ? e : __fma_rn(p.beta, c, e);
  }

  // 2: C = A B into a C without tables, whose columns are contiguous and whose pairs of columns are all on 16-byte boundaries.
  // 1: such a C with alpha or beta. 0: any other.
  static int plain_c(const Params& p) {
    if (!(p.vec2 && !p.c_row && !p.c_col && !p.c_bat && p.c_sj == 1 && p.c_si % 2 == 0 && p.c_bs % 2 == 0 && p.j0 % 2 == 0 &&
          (reinterpret_cast<uintptr_t>(p.C) & 15) == 0)) return 0;
    return p.alpha == 1.0 && p.beta == 0.0 ? 2 : 1;
  }
  // The address of a thread's first pair of columns in a whole tile of such a C.
  IMD_K8_DV static double* first_pair(const Params& p, int64_t lam) {
    const int tid = k8::tid_(), g = tid >> 2 & 7, t = tid & 3, w = tid >> 5;
    const int i0 = m0(p) + w % (TM / WM) * WM, j0 = n0(p) + w / (TM / WM) * WN;
    return p.C + (lam - p.c_lam0) * p.c_bs + int64_t{i0 - p.c_i0 + (AK ? g : 2 * g)} * p.c_si + j0 + 2 * t;
  }
  // store() for a whole tile with c_plain 2: 2 MI rows of NJ pairs per thread, one row address that advances.
  IMD_K8_DV static void store_whole(const Params& p, const double (&acc)[NJ][MI][4], int64_t lam) {
    double* d = first_pair(p, lam);
#pragma unroll
    for (int e = 0; e < 2 * MI; ++e) {  // e = 2 mi + x
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj)
        *reinterpret_cast<double2*>(d + 8 * nj) = {acc[nj][e / 2][e % 2 * 2], acc[nj][e / 2][e % 2 * 2 + 1]};
      if (e + 1 < 2 * MI) d += (AK ? 8 : e % 2 ? 15 : 1) * p.c_si;
    }
  }
  // The same for c_plain 1. All old values of a row are read before the first is written: one wait for memory per row, not per pair.
  IMD_K8_DV static void store_whole_ab(const Params& p, const double (&acc)[NJ][MI][4], int64_t lam) {
    double* d = first_pair(p, lam);
#pragma unroll
    for (int e = 0; e < 2 * MI; ++e) {  // e = 2 mi + x
      double2 o[NJ];
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) o[nj] = {0.0, 0.0};
      if (p.beta != 0.0) {
#pragma unroll
        for (int nj = 0; nj < NJ; ++nj) o[nj] = *reinterpret_cast<const double2*>(d + 8 * nj);
      }
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj)
        *reinterpret_cast<double2*>(d + 8 * nj) = {out(p, acc[nj][e / 2][e % 2 * 2], o[nj].x),
                                                   out(p, acc[nj][e / 2][e % 2 * 2 + 1], o[nj].y)};
      if (e + 1 < 2 * MI) d += (AK ? 8 : e % 2 ? 15 : 1) * p.c_si;
    }
  }

  // acc[nj][mi][2x + f]: mma row 8x + g (A F: row 2g + x), column 2t + f of mma tile (mi, nj).
  IMD_K8_DV static void store(const Params& p, const double (&acc)[NJ][MI][4], int64_t lam) {
    const int tid = k8::tid_(), g = tid >> 2 & 7, t = tid & 3, w = tid >> 5;
    const int wm = w % (TM / WM), wn = w / (TM / WM);
    const int i0 = m0(p) + wm * WM, j0 = n0(p) + wn * WN;
    const int64_t cb = p.c_bat ? p.c_bat[lam] : (lam - p.c_lam0) * p.c_bs;
    int64_t cj[NJ][2];  // the offsets of this thread's columns, read once
#pragma unroll
    for (int x = 0; x < 2 * NJ; ++x) {
      const int j = j0 + 8 * (x / 2) + 2 * t + x % 2;
      cj[x / 2][x % 2] = j >= p.n ? 0 : p.c_col ? p.c_col[j] : j * p.c_sj;  // the table ends at n
    }
#pragma unroll
    for (int e = 0; e < 2 * MI; ++e) {
      const int mi = e / 2, x = e % 2, i = i0 + 16 * mi + (AK ? 8 * x + g : 2 * g + x);
      if (i >= p.m) continue;
      double* const row = p.C + cb + (p.c_row ? p.c_row[i] : int64_t{i - p.c_i0} * p.c_si);
      const auto pair = [&](int nj) {  // both elements at once
        return p.vec2 && j0 + 8 * nj + 2 * t + 1 < p.n && (reinterpret_cast<uintptr_t>(row + cj[nj][0]) & 15) == 0;
      };
      double2 o[NJ];  // the row's old values, as in store_whole_ab
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) o[nj] = {0.0, 0.0};
      if (p.beta != 0.0) {
#pragma unroll
        for (int nj = 0; nj < NJ; ++nj) {
          const int j = j0 + 8 * nj + 2 * t;  // even; the pair is (j, j + 1)
          if (j >= p.n) continue;
          if (pair(nj)) {
            o[nj] = *reinterpret_cast<const double2*>(row + cj[nj][0]);
            continue;
          }
          o[nj].x = row[cj[nj][0]];
          if (j + 1 < p.n) o[nj].y = row[cj[nj][1]];
        }
      }
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) {
        const int j = j0 + 8 * nj + 2 * t;
        if (j >= p.n) continue;
        const double2 v = {out(p, acc[nj][mi][2 * x], o[nj].x), out(p, acc[nj][mi][2 * x + 1], o[nj].y)};
        if (pair(nj)) {
          *reinterpret_cast<double2*>(row + cj[nj][0]) = v;
          continue;
        }
        row[cj[nj][0]] = v.x;
        if (j + 1 < p.n) row[cj[nj][1]] = v.y;
      }
    }
  }

#if IMD_K8_LOOP == 2
  // The streaming loop, m16n8k16: one mma covers a step's 16 values of K. Fragments are loaded a few mma ahead of
  // their use, so three half-sets of A and three columns of B are live instead of two whole groups.
  // Step s has phase U = s mod ST; buffer U holds it, so every ring offset is a constant of the phase. ST is 3 or 6; below,
  // u = s mod 3. (With six buffers, three copies of the code and a variable offset cost 3 to 6 % at k = 4096 on an H200.)
  //   A's row block 0 is in half-set (3 - u) % 3, row block 1 in (4 - u) % 3; the third is free. With one row block
  //   (MI = 1) it is in half-set u.
  //   B's column c is in slot (NJ u + c) % 3. Both maps repeat after 3 steps (3 NJ columns).
  // In step s, between single mma: the copies of step s + ST - 1 (into the buffer the last barrier released), column c + 2
  // of B, one wait and barrier after column NJ - 3 (all reads of buffer u are issued; step s + 1 has landed), then the
  // first reads of step s + 1. A register is reloaded only after the mma that follows its last use was issued.
  static constexpr int SH = 4;  // h per thread and mma row, m16n8k16
  IMD_K8_DV static void load_ah(double (&a)[2 * SH], int mi, int y0, int y1, int sa, int g, int t) {
#pragma unroll
    for (int y = y0; y < y1; ++y) load_a1(a, mi, y, sa, 0, g, t);
  }
  IMD_K8_DV static void load_bc(double (&b)[SH], int nj, int sb, int g, int t) {
#pragma unroll
    for (int y = 0; y < SH; ++y) {
      const int h = t + 4 * y;
      b[y] = BK ? k8::lds(sb + 128 * nj + pos<true, TN>(g, h))
                : k8::lds(sb + 8 * (nj & ~1) + pos<false, TN>(g + 8 * (nj & 1), h));
    }
  }
  // Whether the interior steps after the last whole turn run as such. Not with 128 rows: all registers are taken there,
  // and the second copy of the steps made the full tiles' loop spill (H200: -1.6 to -2.8 %).
  static constexpr bool kTail = TM <= 64;
  // The interior steps (kPair: pairs of steps): those whose copy, step s + kPre, is a full step of K that exists.
  // Without the tail only whole turns (ST steps) count.
  IMD_K8_DV static int nfull(const Params& p) {
    const int n = p.k / (kPair ? 32 : 16) - kPre;
    return kTail ? n : n < ST ? 0 : n - n % ST;
  }
  // f(0), f(1), ... with constant arguments, until one returns false.
  template <int... U, class F>
  IMD_K8_DV static void turn(std::integer_sequence<int, U...>, const F& f) {
    (void)(f(std::integral_constant<int, U>{}) && ...);
  }
  // One step of phase U. Full: an interior step of a full tile; Part: of a partial one with even sizes; Odd: of any
  // partial one; Edge: any size and alignment, and it may be the last one.
  enum Step { Full, Part, Odd, Edge_, Last_ };  // Last_ (IMD_K8_LEAN 1): a pair after which no copy is left
  template <int U, Step M, class F>
  IMD_K8_DV static void stream_step(double (&acc)[NJ][MI][4], double (&ah)[3][2 * SH], double (&bc)[3][SH],
                                    Copies& cp, int sizes, const F& fetch_step, bool more, int wa, int wb, int g, int t) {
    constexpr int u = U % 3, r0 = U * STAGE, r1 = (U + 1) % ST * STAGE, w2 = (U + ST - 1) % ST * STAGE;
    constexpr int A0 = MI == 1 ? u : (3 - u) % 3, A1 = (4 - u) % 3, A0n = MI == 1 ? (u + 1) % 3 : (5 - u) % 3, A1n = A0;  // half-sets, this and next step
    constexpr int NCP = (NA + NB) / 4;  // NJ = 8
    constexpr bool Edge = M == Edge_;
    const auto copy = [&](int x) {
      if (M == Part) cp.copy_clamped(x, w2, sizes);
      else if (M == Odd) cp.copy_part(x, w2, sizes);
      else cp.copy(x, w2);
    };
    if (!Edge) k8::count_interior();
#pragma unroll
    for (int c = 0; c < NJ; ++c) {
      const int k0 = (NJ * U + c) % 3, k2 = (NJ * U + c + 2) % 3;
      k8::mma16(acc[c][0], ah[A0], bc[k0]);
      if (Edge && c == 0) fetch_step();  // the guarded copies of step s + 2, commit, ring advance
      if (c < NJ - 2) {
        load_bc(bc[k2], c + 2, r0 + wb, g, t);
      } else if (more) {
        load_bc(bc[k2], c + 2 - NJ, r1 + wb, g, t);
        load_ah(ah[A0n], 0, c == NJ - 1 ? 2 : 0, c == NJ - 1 ? SH : 2, r1 + wa, g, t);
      }
      if (!Edge && NJ == 8 && c < 4) {  // all copies go out before column 4: NCP = 2 (128x128) or 3 (128x64) per column
        copy(NCP * c);
        if (NCP == 3) copy(3 * c + 2);
      }
      if (!Edge && NJ == 4 && c < 2) {  // four, six or eight copies, before column 1's wait
        constexpr int H = (NA + NB) / 2;
#pragma unroll
        for (int x = 0; x < (c == 0 ? 2 : H); ++x) copy(H * c + x);
      }
      if (!Edge && c == NJ / 2 - (NJ == 4)) k8::commit(), cp.next();
      if constexpr (MI == 2) k8::mma16(acc[c][1], ah[A1], bc[k0]);
      if (!Edge && NJ == 8 && c < 4) copy(NCP * c + 1);
      if (!Edge && NJ == 4 && c == 0) {
#pragma unroll
        for (int x = 2; x < (NA + NB) / 2; ++x) copy(x);
      }
      if (c == NJ - 3) k8::wait_group<ST - 2>(), k8::sync();
      if (MI == 2 && c == NJ - 1 && more) load_ah(ah[A1n], 1, 0, SH, r1 + wa, g, t);
    }
  }
  template <Step M, class F>
  IMD_K8_DV static void stream(const Params& p, double (&acc)[NJ][MI][4], int wa, int wb, int g, int t, int& sf,
                               int& wr, const F& fetch_step) {
    static_assert((ST == 3 || ST == 6) && (NJ == 8 ? MI == 2 && (NA + NB == 8 || NA + NB == 12) : NJ == 4 && NA + NB >= 4 && NA + NB <= 8), "the copies fit before the wait");
    double ah[3][2 * SH], bc[3][SH];
    load_ah(ah[0], 0, 0, SH, wa, g, t);
    if (MI == 2) load_ah(ah[1], 1, 0, SH, wa, g, t);
    load_bc(bc[0], 0, wb, g, t), load_bc(bc[1], 1, wb, g, t);
    Copies cp(p, sf);  // the loop's first copy is step ST - 1
    const int sizes = M == Part ? cp.clamp(p) : M == Odd ? Copies::part_sizes(p) : 0;
    int s = 0;
    const int nint = M != Full || interior(p) ? nfull(p) : 0;
    const auto e = [&](int x) { return x + 1 < p.steps; };
#pragma unroll 1
    for (; kTail ? s + ST <= nint : s < nint; s += ST) {  // whole turns: slots and ring are back at phase 0
      stream_step<0, M>(acc, ah, bc, cp, sizes, fetch_step, true, wa, wb, g, t);
      stream_step<1, M>(acc, ah, bc, cp, sizes, fetch_step, true, wa, wb, g, t);
      stream_step<2, M>(acc, ah, bc, cp, sizes, fetch_step, true, wa, wb, g, t);
      if constexpr (ST == 6) {
        stream_step<3, M>(acc, ah, bc, cp, sizes, fetch_step, true, wa, wb, g, t);
        stream_step<4, M>(acc, ah, bc, cp, sizes, fetch_step, true, wa, wb, g, t);
        stream_step<5, M>(acc, ah, bc, cp, sizes, fetch_step, true, wa, wb, g, t);
      }
    }
    sf += s;  // the ring's write position is unchanged after whole turns
#pragma unroll 1
    while (s < p.steps) {  // with kTail the last interior steps, then the guarded ones
      if constexpr (kTail) {
        turn(std::make_integer_sequence<int, ST>{}, [&](auto v) {
          if (s < nint) {
            stream_step<decltype(v)::value, M>(acc, ah, bc, cp, sizes, fetch_step, true, wa, wb, g, t);
            ++sf, wr = wr == (ST - 1) * STAGE ? 0 : wr + STAGE;
          } else {
            stream_step<decltype(v)::value, Edge_>(acc, ah, bc, cp, 0, fetch_step, e(s), wa, wb, g, t);
          }
          return ++s < p.steps;
        });
      } else {  // written out: through turn() the 128-row kernels got slower code for these steps (H200: -2 to -3 % at k = 128)
        static_assert(kTail || ST == 3, "three steps");
        stream_step<0, Edge_>(acc, ah, bc, cp, 0, fetch_step, e(s), wa, wb, g, t);
        if (++s >= p.steps) break;
        stream_step<1, Edge_>(acc, ah, bc, cp, 0, fetch_step, e(s), wa, wb, g, t);
        if (++s >= p.steps) break;
        stream_step<2, Edge_>(acc, ah, bc, cp, 0, fetch_step, e(s), wa, wb, g, t);
        ++s;
      }
    }
  }

  // The 32x64 tile's loop, eight warps of 16 x 16. A small C has one block per SM, so these are two warps per scheduler: one
  // can issue while the other waits. (H200, 256 x 256 x 4096: a step takes 331 clocks, with four warps 398. The FP64 unit
  // needs 256; the reads of shared memory and the copies into it take about 320 on their own.)
  // A warp has only two columns of mma, so its loop goes by pairs of steps: a buffer holds two steps (32 values of K), and
  // there is one wait and barrier per pair. Pair s has phase U = s mod ST and reads buffer U; mma c = 0..3 is column c & 1 of
  // the pair's step c >> 1. A's fragment of step h is in slot h, B's of mma c in slot c: every fragment of B is loaded two
  // mma before its use, A's one or two.
  // After mma 0 and 1: the second step's fragments, and the copies of pair s + ST - 1 into the buffer that the last barrier
  // released. After mma 1 also the wait and the barrier: every read of buffer U is issued, pair s + 1 has landed. After mma 2
  // and 3: the first fragments of pair s + 1.
  // `two`: the pair's second step exists. If not, its mma are left out: adding zeros could change the sign of a zero sum.
  template <int U, Step M, class F>
  IMD_K8_DV static void pair_step(double (&acc)[NJ][MI][4], double (&ah)[2][2 * SH], double (&bc)[4][SH], Copies& cp,
                                  int sizes, const F& fetch_step, bool two, bool more, int wa, int wb, int g, int t) {
    constexpr int r0 = (2 * U + 1) * STAGE, r1 = 2 * ((U + 1) % ST) * STAGE, w = 2 * ((U + ST - 1) % ST) * STAGE;
    constexpr bool Edge = M == Edge_, Copy = !Edge && M != Last_;
    if (Copy) k8::count_interior();
    if (M == Last_) k8::count_lean(0);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (c < 2 || two) k8::mma16(acc[c & 1][0], ah[c >> 1], bc[c]);
      if (Edge && c == 0) fetch_step();  // the guarded copies of pair s + ST - 1, commit, ring advance
      if (c < 2 ? two : more) {
        const int r = c < 2 ? r0 : r1, y = 2 * (c & 1);
        load_bc(bc[c ^ 2], c & 1, r + wb, g, t);
        load_ah(ah[c < 2], 0, y, y + 2, r + wa, g, t);
      }
      if (Copy && c < 2) {
#pragma unroll
        for (int x = 0; x < 3; ++x) {
          if (M == Part) cp.copy_clamped(x, w + c * STAGE, sizes);
          else if (M == Odd) cp.copy_part(x, w + c * STAGE, sizes);
          else cp.copy(x, w + c * STAGE);
        }
        cp.next();
      }
      if (c == 1) {
        if (!Edge) k8::commit();
        k8::wait_group<ST - 2>(), k8::sync();
      }
    }
  }
  template <Step M, class F>
  IMD_K8_DV static void pairs(const Params& p, double (&acc)[NJ][MI][4], int wa, int wb, int g, int t, int& sf, int& wr,
                              const F& fetch_step) {
    static_assert(ST >= 3 && NJ == 2 && MI == 1 && NA + NB == 3, "pair_step's slots and copies");
    double ah[2][2 * SH], bc[4][SH];
    load_ah(ah[0], 0, 0, SH, wa, g, t);
    load_bc(bc[0], 0, wb, g, t), load_bc(bc[1], 1, wb, g, t);
    Copies cp(p, sf);  // the loop's first copy is pair ST - 1
    const int sizes = M == Part ? cp.clamp(p) : M == Odd ? Copies::part_sizes(p) : 0;
    const int nint = M != Full || interior(p) ? nfull(p) : 0, np = (p.steps + 1) / 2;  // interior pairs, all pairs
    const bool last = (IMD_K8_LEAN & 1) && p.k % 32 == 0 && nint >= np - kPre;  // every copy belongs to an interior pair or to those before the loop
    int s = 0;
#pragma unroll 1
    for (; s + ST <= nint; s += ST)  // whole turns: the ring is back at phase 0
      turn(std::make_integer_sequence<int, ST>{}, [&](auto v) {
        pair_step<decltype(v)::value, M>(acc, ah, bc, cp, sizes, fetch_step, true, true, wa, wb, g, t);
        return true;
      });
    sf += 2 * s;
#pragma unroll 1
    while (s < np)  // the last interior pairs, then the guarded ones
      turn(std::make_integer_sequence<int, ST>{}, [&](auto v) {
        if (s < nint) {
          pair_step<decltype(v)::value, M>(acc, ah, bc, cp, sizes, fetch_step, true, true, wa, wb, g, t);
          sf += 2, wr = wr == (NBUF - 2) * STAGE ? 0 : wr + 2 * STAGE;
        } else if (last) {
          pair_step<decltype(v)::value, Last_>(acc, ah, bc, cp, 0, fetch_step, true, s + 1 < np, wa, wb, g, t);
        } else {
          pair_step<decltype(v)::value, Edge_>(acc, ah, bc, cp, 0, fetch_step, 2 * s + 1 < p.steps, s + 1 < np, wa, wb, g, t);
        }
        return ++s < np;
      });
  }

  // The tile's loop.
  template <Step M, class F>
  IMD_K8_DV static void steps(const Params& p, double (&acc)[NJ][MI][4], int wa, int wb, int g, int t, int& sf, int& wr,
                              const F& fetch_step) {
    if constexpr (kPair) pairs<M>(p, acc, wa, wb, g, t, sf, wr, fetch_step);
    else stream<M>(p, acc, wa, wb, g, t, sf, wr, fetch_step);
  }
#endif

  IMD_K8_DV static void run(const Params& p) {
    if ((k8::cy_() << p.lg_strip) + (k8::cx_() & ((1 << p.lg_strip) - 1)) >= p.tiles_n) return;
#if IMD_K8_LOOP == 2
    if (kStream && p.va && p.vb && nfull(p) > 0 && !interior(p)) return run_part(p);
#endif
    run_tile<false>(p);
  }
  // A partial tile, as a function of its own. Inlined next to the full tiles' loop it took their registers: 232 became 253
  // on 128x128, with spills inside the full tiles' loop, and full tiles lost 1 % (H200). Params by value: a reference
  // would put the kernel's parameters on the stack for full tiles too.
  IMD_K8_CALL static void run_part(Params p) { run_tile<true>(p); }

  template <bool PART>
  IMD_K8_DV static void run_tile(const Params& p) {
    if constexpr (kPdl != 0) k8::grid_wait();  // before the first read of a table, A, B, or C
    if constexpr (kPdl == 1) k8::grid_trigger();
    // The operands' offsets for this lambda, found once (a table load, a 64-bit modulo: a call) and kept in shared
    // memory, read by every step's copies: neither the call nor 4 more registers in the loop (k8 job 16885250:
    // the call in the loop cost 14 % per clock).
    if (k8::tid_() == 0) {
      const int64_t lam = p.z0 + k8::cz_();
      k8::sts64(kOff, p.a_bat ? p.a_bat[lam] : (p.a_shared ? lam % p.a_shared : lam) * p.a_bs);
      k8::sts64(kOff + 1, p.b_bat ? p.b_bat[lam] : (p.b_shared ? lam % p.b_shared : lam) * p.b_bs);
    }
    k8::sync();
    int wr = 0, sf = 0;  // ring offset written next; step fetched next
    const auto copies = [&] {
      if (sf < p.steps) {
        fetch<AK, TM>(wr, p.A + k8::lds64(kOff), p.lda, p.va, m0(p), p.m, p.k, sf);
        fetch<BK, TN>(wr + 16 * TM, p.B + k8::lds64(kOff + 1), p.ldb, p.vb, n0(p), p.n, p.k, sf);
      }
    };
    const auto fetch_step = [&] {  // kPair: a pair of steps, as one group
      if constexpr (kPair) copies(), ++sf, wr += STAGE;  // the buffer's first half: no wrap
      copies();
      k8::commit(), ++sf;  // an empty group keeps wait_group's count right
      wr = wr == (NBUF - 1) * STAGE ? 0 : wr + STAGE;
    };
    bool ahead = false;
#if IMD_K8_LOOP == 2
    if constexpr (kStream && (kPair ? IMD_K8_LEAN & 2 : TM == 128 && TN == 64 ? IMD_K8_LEAN & 4 : 0) != 0) {
      constexpr int kAhead = (kPair ? 2 : 1) * kPre;  // steps, all whole and with 16-byte copies
      const auto start = [&](auto& cp, const auto& copy) {
#pragma unroll
        for (int s = 0; s < kAhead; ++s) {
#pragma unroll
          for (int x = 0; x < NA + NB; ++x) copy(x, s * STAGE);
          cp.next();
          if (!kPair || s % 2 == 1) k8::commit();
        }
        sf = kAhead, wr = kAhead * STAGE, ahead = true;
        k8::count_lean(1);
      };
      if constexpr (PART) {  // run() comes here only with aligned operands and interior steps, so k > 16 kAhead
        Copies cp(p, 0);
        if (Copies::even(p)) {
          const int have = cp.clamp(p);
          start(cp, [&](int x, int to) { cp.copy_clamped(x, to, have); });
        } else {
          const int sizes = Copies::part_sizes(p);
          start(cp, [&](int x, int to) { cp.copy_part(x, to, sizes); });
        }
      } else if (interior(p) && (!kPair || p.k % 32 == 0) && p.k >= 16 * kAhead) {  // kPair: see IMD_K8_LEAN
        Copies cp(p, 0);
        start(cp, [&](int x, int to) { cp.copy(x, to); });
      }
    }
#endif
    if (!ahead) {
#pragma unroll
      for (int s = 0; s < kPre; ++s) fetch_step();
    }
    k8::wait_group<kPre - 1>();
    k8::sync();

    const int tid = k8::tid_(), g = tid >> 2 & 7, t = tid & 3, w = tid >> 5;
    const int wm = w % (TM / WM), wn = w / (TM / WM);
    double acc[NJ][MI][4];
#pragma unroll
    for (int x = 0; x < NJ * MI * 4; ++x) acc[x / (MI * 4)][x / 4 % MI][x % 4] = 0.0;
    const int wa = wm * WM * (AK ? 16 : 1), wb = 16 * TM + wn * WN * (BK ? 16 : 1);
#if IMD_K8_LOOP == 2
    if constexpr (kStream) {
      if constexpr (!PART) steps<Full>(p, acc, wa, wb, g, t, sf, wr, fetch_step);
      else if (kTail && Copies::even(p)) steps<Part>(p, acc, wa, wb, g, t, sf, wr, fetch_step);
      else steps<Odd>(p, acc, wa, wb, g, t, sf, wr, fetch_step);
      k8::wait_group<0>();
      if constexpr (kPdl == 2) k8::grid_trigger();
      const int64_t lam = p.z0 + k8::cz_();
      const int plain = IMD_K8_SHORT && !PART && interior(p) ? p.c_plain : 0;
      if (plain == 2) {
        k8::count_short();
        store_whole(p, acc, lam);
      } else if (plain) {
        k8::count_short();
        store_whole_ab(p, acc, lam);
      } else {
        store(p, acc, lam);
      }
      return;
    }
#endif
    double a[2][MI][2 * KH], b[2][NJ][KH];
    int rd = 0;  // ring offset of the buffer being read
    const auto load_group = [&](int c, int u) {
#pragma unroll
      for (int e = 0; e < MI * KH; ++e) load_a1(a[u][e / KH], e / KH, e % KH, rd + wa, IK * c, g, t);
#pragma unroll
      for (int e = 0; e < NJ / 2 * KH; ++e) load_b1(b[u], 2 * (e / KH), e % KH, rd + wb, IK * c, g, t);
    };
    const auto mma_x = [&](int u, int x) {  // the x-th mma of a group: the same A fragment for NJ mma in a row
      const int mi = x / NJ, y = x % NJ, nj = mi & 1 ? NJ - 1 - y : y;
      k8::mma(acc[nj][mi], a[u][mi], b[u][nj]);
    };
    load_group(0, 0);
    fetch_step();  // buffer ST - 1 is still unused
    int s = 0;
#if IMD_K8_LOOP == 1
    // The interleaved interior. The plain loop below does all of a step's boundary work (copies, loads, index
    // arithmetic) in one run without an mma, in which the FP64 unit idles. Interior steps (those whose copy, step
    // s + 3, is a full step that exists) spread it between single mma and have no branch. The order around the
    // barrier is the plain loop's: wait and barrier, then the copies into the buffer just released.
    const int nint = p.steps - ST - (p.k % 16 != 0);
    if (nint > 0 && interior(p)) {
      constexpr int UA = KH, UB = NJ / 2 * KH, NU = MI * KH + UB, MM = MI * NJ, C0 = 2;  // C0: the first copy's mma
      static_assert(NU <= MM && C0 + NA + NB <= MM, "the boundary work fits between one group's mma");
      Copies cp(p, sf);
      const auto unit = [&](int u, int e, int h0) {  // the e-th load of a group: A block 0, B, A's other blocks
        if (e < UA) load_a1(a[u][0], 0, e, rd + wa, h0, g, t);
        else if (e < UA + UB) load_b1(b[u], 2 * ((e - UA) / KH), (e - UA) % KH, rd + wb, h0, g, t);
        else load_a1(a[u][1 + (e - UA - UB) / KH], 1 + (e - UA - UB) / KH, (e - UA - UB) % KH, rd + wa, h0, g, t);
      };
#pragma unroll 1
      for (; s < nint; ++s) {
        k8::count_interior();
#pragma unroll
        for (int x = 0; x < MM; ++x) {
          mma_x(0, x);
          if (x < NU) unit(1, x, IK);
        }
        k8::wait_group<ST - 2>();
        k8::sync();
        rd = rd == (ST - 1) * STAGE ? 0 : rd + STAGE;
#pragma unroll
        for (int x = 0; x < MM; ++x) {
          mma_x(1, x);
          if (x < NU) unit(0, x, 0);
          if (x >= C0 && x < C0 + NA + NB) cp.copy(x - C0, wr);
          if (x == C0 + NA + NB - 1) {
            k8::commit(), ++sf, cp.next();
            wr = wr == (ST - 1) * STAGE ? 0 : wr + STAGE;
          }
        }
      }
    }
#endif
    for (; s < p.steps; ++s) {
#pragma unroll
      for (int c = 0; c < GR; ++c) {
        const int u = c % 2;
        if (c == GR - 1) {  // the next group is the next step's first: its buffer must have landed
          k8::wait_group<ST - 2>();
          k8::sync();  // ... and nobody reads this buffer again
          rd = rd == (ST - 1) * STAGE ? 0 : rd + STAGE;
          fetch_step();  // refill the buffer just released
        }
        if (s + 1 < p.steps || c + 1 < GR) load_group((c + 1) % GR, 1 - u);
#pragma unroll
        for (int x = 0; x < MI * NJ; ++x) mma_x(u, x);
      }
    }
    k8::wait_group<0>();
    store(p, acc, p.z0 + k8::cz_());
  }

#ifndef IMD_K8_EMU
  static cudaError_t occupancy(int32_t* out, int32_t* binary, int32_t* ptx);
  // the code versions of hw_k8_kernel<HwK8>: loads its module, for imd_device_info's device-status check
  // (hw_own_sm90_versions; docs/NOTES-18.md D4, tests/check_kernel_sites.py)
  static cudaError_t versions(int32_t* binary, int32_t* ptx);
  static imd_status_t launch(const imd::detail::HwOwnCall& c, cudaStream_t stream);
#endif
};

#ifndef IMD_K8_EMU
template <class K>
__global__ void __launch_bounds__(K::kThreads) hw_k8_kernel(typename K::Params p) {
  K::run(p);
}

template <int TM, int TN, bool AK, bool BK>
cudaError_t HwK8<TM, TN, AK, BK>::versions(int32_t* binary, int32_t* ptx) {
  cudaFuncAttributes a{};
  const cudaError_t e = cudaFuncGetAttributes(&a, hw_k8_kernel<HwK8>);
  if (e != cudaSuccess) return e;
  *binary = a.binaryVersion, *ptx = a.ptxVersion;
  return cudaSuccess;
}

template <int TM, int TN, bool AK, bool BK>
cudaError_t HwK8<TM, TN, AK, BK>::occupancy(int32_t* out, int32_t* binary, int32_t* ptx) {
  cudaFuncAttributes a{};
  cudaError_t e = cudaFuncGetAttributes(&a, hw_k8_kernel<HwK8>);
  if (e != cudaSuccess) return e;
  *binary = a.binaryVersion, *ptx = a.ptxVersion;
  e = cudaFuncSetAttribute(hw_k8_kernel<HwK8>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
  int r = 0;
  if (e == cudaSuccess)
    e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r, hw_k8_kernel<HwK8>, kThreads, kSmemBytes);
  if (e != cudaSuccess) return e;
  out[0] = r, out[1] = a.numRegs, out[2] = static_cast<int32_t>(a.sharedSizeBytes) + kSmemBytes;
  out[3] = kThreads;
  return cudaSuccess;
}

// 16-byte cp.async needs every pair (2q, 2q + 1) of the operand on a 16-byte boundary: the base,
// an even ld and even batch offsets (a stride, or a table whose offsets the host knows to be even).
inline bool hw_k8_vec(const imd::detail::HwOwnOperand& o) {
  return (reinterpret_cast<uintptr_t>(o.base) & 15) == 0 && (o.ld & 1) == 0 &&
         (o.bat != nullptr ? o.bat_even : (o.bstride & 1) == 0);
}

// One call, chunked as HwOwn::launch (<= 65535 batches on grid.z, column chunks of 65535 x 64).
template <int TM, int TN, bool AK, bool BK>
imd_status_t HwK8<TM, TN, AK, BK>::launch(const imd::detail::HwOwnCall& c, cudaStream_t stream) {
  static const cudaError_t attr = cudaFuncSetAttribute(
      hw_k8_kernel<HwK8>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
  if (attr != cudaSuccess) return IMD_STATUS_CUDA_ERROR;
  Params p{};
  p.A = c.A.base, p.B = c.B.base, p.lda = c.A.ld, p.ldb = c.B.ld;
  p.a_bs = c.A.bstride, p.b_bs = c.B.bstride, p.a_bat = c.A.bat, p.b_bat = c.B.bat;
  p.a_shared = c.A.shared, p.b_shared = c.B.shared;
  // Where rows (columns) are contiguous the first one must be even too. The host's blocks start at multiples of 32.
  p.va = hw_k8_vec(c.A) && (AK || c.i_begin % 2 == 0), p.vb = hw_k8_vec(c.B) && (BK || c.j_begin % 2 == 0);
  p.C = c.C, p.c_si = c.c_si, p.c_sj = c.c_sj, p.c_bs = c.c_bstride, p.c_lam0 = c.c_lam0;
  p.c_row = c.c_row, p.c_col = c.c_col, p.c_bat = c.c_bat;
  p.i0 = static_cast<int>(c.i_begin), p.c_i0 = static_cast<int>(c.c_i0);
  p.m = static_cast<int>(c.m), p.k = static_cast<int>(c.k);
  p.steps = static_cast<int>((c.k + 15) / 16);
  p.alpha = c.alpha, p.beta = c.beta;
  p.vec2 = c.c_pair && imd::detail::hw_own_vec2();
  bool overlap = false;
  if constexpr (kPdl != 0) {
    cudaStreamCaptureStatus cs;
    if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess) return IMD_STATUS_CUDA_ERROR;
    overlap = cs == cudaStreamCaptureStatusNone;
  }
  constexpr int64_t kMaxGrid = 65535;
  const int64_t tiles_m = (c.m - c.i_begin + TM - 1) / TM;
  if (tiles_m > INT32_MAX / kHwStrip) return IMD_STATUS_INVALID_VALUE;
  constexpr int64_t col_chunk = kMaxGrid * 64;
  for (int64_t z0 = c.z_begin; z0 < c.b; z0 += kMaxGrid) {
    const int64_t nb = c.b - z0 < kMaxGrid ? c.b - z0 : kMaxGrid;
    for (int64_t j0 = c.j_begin; j0 < c.n; j0 += col_chunk) {
      const int64_t nn = c.n - j0 < col_chunk ? c.n - j0 : col_chunk;
      p.z0 = z0, p.j0 = static_cast<int>(j0), p.n = static_cast<int>(j0 + nn), p.c_plain = plain_c(p);
      const cutlass::gemm::GemmCoord tiles(static_cast<int>(tiles_m),
                                           static_cast<int>((nn + TN - 1) / TN), static_cast<int>(nb));
      p.tiles_n = tiles.n(), p.lg_strip = HwTileOrder::get_log_tile(tiles);
      const dim3 grid = HwTileOrder::get_grid_shape(tiles);
      if constexpr (kPdl != 0) {
        cudaLaunchAttribute at{};
        at.id = cudaLaunchAttributeProgrammaticStreamSerialization, at.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid, cfg.blockDim = dim3(kThreads), cfg.dynamicSmemBytes = kSmemBytes, cfg.stream = stream;
        cfg.attrs = overlap ? &at : nullptr, cfg.numAttrs = overlap ? 1 : 0;
        if (cudaLaunchKernelEx(&cfg, hw_k8_kernel<HwK8>, p) != cudaSuccess) return IMD_STATUS_CUDA_ERROR;
      } else {
        hw_k8_kernel<HwK8><<<grid, kThreads, kSmemBytes, stream>>>(p);
      }
      if (cudaPeekAtLastError() != cudaSuccess) return IMD_STATUS_CUDA_ERROR;
    }
  }
  return IMD_STATUS_SUCCESS;
}

#endif  // IMD_K8_EMU

#undef IMD_K8_DV
#undef IMD_K8_CALL
}  // namespace imd::kernels
