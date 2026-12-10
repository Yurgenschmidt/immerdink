// IMD_HWGEMM step 5 (docs/DESIGN.md §6i.7): the own kernel's sm_90 main loop with mma.m16n8k8
// for the 128x128 and 64x128 tiles, in plain CUDA (no CUTLASS mainloop).
//
// What and why. The stage-1 configurations run DMMA m16n8k4 through CUTLASS's multistage
// mainloop. Hopper also has m16n8k8: half the mma instructions and the shared-memory loads
// feeding them in 8-wide groups. On H200 (job 16879616, immerdink-eval analysis/20261209-
// copyv2-job) this loop beat the m16n8k4 production kernel of the same tile by 3-5 % on random
// data (mostly a higher clock under the power limit) and 5-10 % on 64x128 with small data;
// m16n8k16 lost (short-scoreboard stalls). The loop is the prototype step5/dmma_loop.cu with
// IK = 8, ST = 3, AHEAD = 2, AF16 = 1, BF16 = 0 and the strip tile order (hw_order.cuh).
//
// The bits. C(i, j) = sum over h ascending of A(i, h) B(h, j), each product added by one FMA
// into the accumulator, out-of-range terms as +0: the summation of stage 1, the own CUTLASS
// kernel and DIRECT (step-5 gate 2 compared the loop bit for bit with the ascending chain on H200;
// tests/test_hwgemm.py compares the library's results with DIRECT).
//
// The loop. A "step" is 16 values of h: both operands' slices go to shared memory by cp.async
// (a ring of 3 buffers) and are consumed in two groups of 8, one mma per group per (16 x 8) tile
// of the warp's 32 x 64 part of C. Each operand is h-fastest ("K": X(r, h) at r ld + h) or
// free-index-fastest ("F": X(r, h) at r + h ld). For an F operand of A, mma rows g and g + 8
// stand for rows 2g and 2g + 1 (one 16-byte shared load gives both); the epilogue maps them back.
// XOR terms spread 8 or 16 consecutive lanes over different banks.
//
// Persistent mode (issue 75 J2, hook imd_test_set_hw_k8_ps, off by default): one wave of blocks, each walking
// the tiles x, x + G, x + 2G, ... of the same virtual grid (strip order, padding blocks skipped). At a tile's end
// thread 0 writes the next tile and its operand offsets to shared memory, the block issues that tile's first
// ST - 1 copies, and only then stores the finished tile's C: the stores and the next loads overlap, and no block
// starts cold. Each tile's arithmetic is the same code, so the bits are the same.
//
// IMD_K8_EMU: the CPU check (immerdink-eval analysis/20261209-k8/emu_k8.cpp) defines it and
// supplies namespace k8's primitives itself (each GPU thread a fiber, every shared access and copy
// checked); only HwK8's device code is compiled then.
#pragma once

#include <cstdint>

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
}  // namespace k8
#else
#define IMD_K8_DV inline
#endif  // IMD_K8_EMU

template <int TM_, bool AK, bool BK>
struct HwK8 {
  static constexpr int TM = TM_, TN = 128, ST = 3, IK = 8;
  static constexpr int WM = 32, WN = 64, MI = WM / 16, NJ = WN / 8;  // warp tile; mma tiles in it
  static constexpr int kThreads = TM / WM * (TN / WN) * 32;           // 256 (128x128), 128 (64x128)
  static constexpr int KH = IK / 4, GR = 16 / IK;   // h per thread and mma row; groups per step
  static constexpr int STAGE = (TM + TN) * 16;      // one ring buffer, in doubles
  static constexpr int kOff = ST * STAGE;           // A's and B's offsets for this lambda (2 x int64)
  static constexpr int kTile = kOff + 2;            // persistent: the tile's cx, cy, cz (cz < 0: none); walk r, z
  static constexpr int kSmemBytes = (kOff + 7) * 8;
  static_assert(TM == 64 || TM == 128, "the 64x128 and 128x128 tiles");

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
    int gx, gxy, nb, G;                 // persistent: the virtual grid (x, x * y, z) and the blocks launched
  };

  // The tile (HwTileOrder::get_tile_offset) of virtual block (cx, cy): read again where needed, from the special
  // registers (one block per tile) or from shared memory (persistent), so nothing holds a register through the loop.
  template <bool PS> IMD_K8_DV static int tcx() {
    if constexpr (PS) return static_cast<int>(k8::lds64(kTile)); else return k8::cx_();
  }
  template <bool PS> IMD_K8_DV static int tcy() {
    if constexpr (PS) return static_cast<int>(k8::lds64(kTile + 1)); else return k8::cy_();
  }
  template <bool PS> IMD_K8_DV static int tcz() {
    if constexpr (PS) return static_cast<int>(k8::lds64(kTile + 2)); else return k8::cz_();
  }
  IMD_K8_DV static int m0c(const Params& p, int cx) { return p.i0 + (cx >> p.lg_strip) * TM; }
  IMD_K8_DV static int n0c(const Params& p, int cx, int cy) {
    return p.j0 + ((cy << p.lg_strip) + (cx & ((1 << p.lg_strip) - 1))) * TN;
  }
  IMD_K8_DV static bool pad(const Params& p, int cx, int cy) {  // a padding block of the last strip
    return (cy << p.lg_strip) + (cx & ((1 << p.lg_strip) - 1)) >= p.tiles_n;
  }
  // Persistent, thread 0: from walk position (r, z) (r < gx gy, 32-bit), the first real tile at or after it; writes the
  // tile (cz = -1: none left), the walk and this lambda's operand offsets. 32-bit divisions only (no call).
  IMD_K8_DV static void walk(const Params& p, int r, int z) {
    int cx = 0, cy = 0;
    for (;; r += p.G) {
      if (r >= p.gxy) { const int q = r / p.gxy; z += q, r -= q * p.gxy; }
      if (z >= p.nb) break;
      cy = r / p.gx, cx = r - cy * p.gx;
      if (!pad(p, cx, cy)) break;
    }
    const bool none = z >= p.nb;
    k8::sts64(kTile, cx), k8::sts64(kTile + 1, cy), k8::sts64(kTile + 2, none ? -1 : z);
    k8::sts64(kTile + 3, r), k8::sts64(kTile + 4, z);
    if (!none) {  // the host sends only calls without shared batches (a_shared = b_shared = 0): no 64-bit modulo
      const int64_t lam = p.z0 + z;
      k8::sts64(kOff, p.a_bat ? p.a_bat[lam] : lam * p.a_bs);
      k8::sts64(kOff + 1, p.b_bat ? p.b_bat[lam] : lam * p.b_bs);
    }
  }
  IMD_K8_DV static void offsets(const Params& p, int64_t lam) {  // thread 0: this lambda's operand offsets
    k8::sts64(kOff, p.a_bat ? p.a_bat[lam] : (p.a_shared ? lam % p.a_shared : lam) * p.a_bs);
    k8::sts64(kOff + 1, p.b_bat ? p.b_bat[lam] : (p.b_shared ? lam % p.b_shared : lam) * p.b_bs);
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

  // One group's fragments: a[mi] (A, rows of mma block mi), b[nj], b[nj + 1] (B, nj even).
  IMD_K8_DV static void load_a(double (&a)[MI][2 * KH], int sa, int h0, int g, int t) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int y = 0; y < KH; ++y) {
        const int h = h0 + t + 4 * y;
        if (AK) {
          const int o = sa + 256 * mi + pos<true, TM>(g, h);
          a[mi][2 * y] = k8::lds(o), a[mi][2 * y + 1] = k8::lds(o + 128);
        } else {
          const double2 v = k8::lds2(sa + 16 * mi + pos<false, TM>(2 * g, h));
          a[mi][2 * y] = v.x, a[mi][2 * y + 1] = v.y;
        }
      }
  }
  IMD_K8_DV static void load_b(double (&b)[NJ][KH], int nj, int sb, int h0, int g, int t) {
#pragma unroll
    for (int y = 0; y < KH; ++y) {
      const int h = h0 + t + 4 * y;
      if (BK) {
        const int o = sb + 128 * nj + pos<true, TN>(g, h);
        b[nj][y] = k8::lds(o), b[nj + 1][y] = k8::lds(o + 128);
      } else {
        b[nj][y] = k8::lds(sb + 8 * nj + pos<false, TN>(g, h));
        b[nj + 1][y] = k8::lds(sb + 8 * nj + pos<false, TN>(g + 8, h));
      }
    }
  }

  IMD_K8_DV static double out(const Params& p, double d, double c) {  // §3.7 store_out, as hw_own.cuh
    const double e = p.alpha == 1.0 ? d : __dmul_rn(p.alpha, d);
    return p.beta == 0.0 ? e : __fma_rn(p.beta, c, e);
  }

  // acc[nj][mi][2x + f]: mma row 8x + g (A F: row 2g + x), column 2t + f of mma tile (mi, nj).
  IMD_K8_DV static void store(const Params& p, const double (&acc)[NJ][MI][4], int cx, int cy, int64_t lam) {
    const int tid = k8::tid_(), g = tid >> 2 & 7, t = tid & 3, w = tid >> 5;
    const int wm = w % (TM / WM), wn = w / (TM / WM);
    const int i0 = m0c(p, cx) + wm * WM, j0 = n0c(p, cx, cy) + wn * WN;
    const int64_t cb = p.c_bat ? p.c_bat[lam] : (lam - p.c_lam0) * p.c_bs;
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int x = 0; x < 2; ++x) {
        const int i = i0 + 16 * mi + (AK ? 8 * x + g : 2 * g + x);
        if (i >= p.m) continue;
        const int64_t ci = cb + (p.c_row ? p.c_row[i] : int64_t{i - p.c_i0} * p.c_si);
#pragma unroll
        for (int nj = 0; nj < NJ; ++nj) {
          const int j = j0 + 8 * nj + 2 * t;  // even; the pair is (j, j + 1)
          if (j >= p.n) continue;             // before c_col[j]: the table ends at n
          const double d0 = acc[nj][mi][2 * x], d1 = acc[nj][mi][2 * x + 1];
          double* const dst = p.C + ci + (p.c_col ? p.c_col[j] : j * p.c_sj);
          if (p.vec2 && j + 1 < p.n && (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
            double2 o = {0.0, 0.0};
            if (p.beta != 0.0) o = *reinterpret_cast<const double2*>(dst);
            o.x = out(p, d0, o.x), o.y = out(p, d1, o.y);
            *reinterpret_cast<double2*>(dst) = o;
            continue;
          }
          *dst = out(p, d0, p.beta == 0.0 ? 0.0 : *dst);
          if (j + 1 < p.n) {
            double* const d2 = p.C + ci + (p.c_col ? p.c_col[j + 1] : (j + 1) * p.c_sj);
            *d2 = out(p, d1, p.beta == 0.0 ? 0.0 : *d2);
          }
        }
      }
  }

  template <bool PS> IMD_K8_DV static void run(const Params& p) {
    if constexpr (!PS) {
      if (pad(p, k8::cx_(), k8::cy_())) return;
    }
    // The operands' offsets for this lambda, found once (a table load, a 64-bit modulo: a call) and kept in shared
    // memory, read by every step's copies: neither the call nor 4 more registers in the loop (k8 job 16885250:
    // the call in the loop cost 14 % per clock).
    if (k8::tid_() == 0) {
      if constexpr (PS) walk(p, k8::cx_(), 0);
      else offsets(p, p.z0 + k8::cz_());
    }
    k8::sync();
    if constexpr (PS) {
      if (tcz<PS>() < 0) return;  // more blocks than tiles
    }
    int wr = 0, sf = 0;  // ring offset written next; step fetched next
    const auto fetch_step = [&] {
      if (sf < p.steps) {
        const int cx = tcx<PS>(), cy = tcy<PS>();
        fetch<AK, TM>(wr, p.A + k8::lds64(kOff), p.lda, p.va, m0c(p, cx), p.m, p.k, sf);
        fetch<BK, TN>(wr + 16 * TM, p.B + k8::lds64(kOff + 1), p.ldb, p.vb, n0c(p, cx, cy), p.n, p.k, sf);
      }
      k8::commit(), ++sf;  // an empty group keeps wait_group's count right
      wr = wr == (ST - 1) * STAGE ? 0 : wr + STAGE;
    };
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) fetch_step();

    const int tid = k8::tid_(), g = tid >> 2 & 7, t = tid & 3, w = tid >> 5;
    const int wm = w % (TM / WM), wn = w / (TM / WM);
    double acc[NJ][MI][4], a[2][MI][2 * KH], b[2][NJ][KH];
    const int wa = wm * WM * (AK ? 16 : 1), wb = 16 * TM + wn * WN * (BK ? 16 : 1);
    int rd = 0;  // ring offset of the buffer being read
    const auto load_group = [&](int c, int u) {
      load_a(a[u], rd + wa, IK * c, g, t);
#pragma unroll
      for (int nj = 0; nj < NJ; nj += 2) load_b(b[u], nj, rd + wb, IK * c, g, t);
    };
    for (;;) {
      k8::wait_group<ST - 2>();
      k8::sync();
#pragma unroll
      for (int x = 0; x < NJ * MI * 4; ++x) acc[x / (MI * 4)][x / 4 % MI][x % 4] = 0.0;
      load_group(0, 0);
      fetch_step();  // buffer ST - 1 is still unused
      for (int s = 0; s < p.steps; ++s) {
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
          for (int mi = 0; mi < MI; ++mi)  // the same A fragment for NJ mma in a row
#pragma unroll
            for (int x = 0; x < NJ; ++x) {
              const int nj = mi & 1 ? NJ - 1 - x : x;
              k8::mma(acc[nj][mi], a[u][mi], b[u][nj]);
            }
        }
      }
      if constexpr (!PS) {
        k8::wait_group<0>();
        store(p, acc, k8::cx_(), k8::cy_(), p.z0 + k8::cz_());
        return;
      } else {
        // Every real copy of this tile has landed (each was waited for before its group was read); the ring and
        // the tile in shared memory are free once every thread is past its last read of them.
        const int cx = tcx<PS>(), cy = tcy<PS>(), cz = tcz<PS>();
        const int wr0 = static_cast<int>(k8::lds64(kTile + 3)), wz0 = static_cast<int>(k8::lds64(kTile + 4));
        k8::sync();
        if (tid == 0) walk(p, wr0 + p.G, wz0);
        k8::sync();
        const bool more = tcz<PS>() >= 0;
        wr = 0, sf = 0, rd = 0;
        if (more) {
#pragma unroll
          for (int s = 0; s < ST - 1; ++s) fetch_step();  // the next tile's first copies, in flight during the store
        }
        store(p, acc, cx, cy, p.z0 + cz);
        if (!more) break;
      }
    }
    k8::wait_group<0>();
  }

#ifndef IMD_K8_EMU
  static cudaError_t occupancy(int32_t* out, int32_t* binary, int32_t* ptx);
  static imd_status_t launch(const imd::detail::HwOwnCall& c, cudaStream_t stream);
#endif
};

#ifndef IMD_K8_EMU
template <class K, bool PS = false>
__global__ void __launch_bounds__(K::kThreads) hw_k8_kernel(typename K::Params p) {
  K::template run<PS>(p);
}

template <int TM, bool AK, bool BK>
cudaError_t HwK8<TM, AK, BK>::occupancy(int32_t* out, int32_t* binary, int32_t* ptx) {
  cudaFuncAttributes a{};
  cudaError_t e = cudaFuncGetAttributes(&a, hw_k8_kernel<HwK8, false>);
  if (e != cudaSuccess) return e;
  *binary = a.binaryVersion, *ptx = a.ptxVersion;
  e = cudaFuncSetAttribute(hw_k8_kernel<HwK8, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
  int r = 0;
  if (e == cudaSuccess)
    e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r, hw_k8_kernel<HwK8, false>, kThreads, kSmemBytes);
  if (e != cudaSuccess) return e;
  out[0] = r, out[1] = a.numRegs, out[2] = static_cast<int32_t>(a.sharedSizeBytes) + kSmemBytes;
  out[3] = kThreads;
  return cudaSuccess;
}

// 16-byte cp.async needs every pair (2q, 2q + 1) of the operand on a 16-byte boundary: the base,
// an even ld and even batch offsets. Per-lambda offsets (bat) are not checked on the host: 8-byte.
inline bool hw_k8_vec(const imd::detail::HwOwnOperand& o) {
  return (reinterpret_cast<uintptr_t>(o.base) & 15) == 0 && (o.ld & 1) == 0 && o.bat == nullptr &&
         (o.bstride & 1) == 0;
}

// One call, chunked as HwOwn::launch (<= 65535 batches on grid.z, column chunks of 65535 x 64).
template <int TM, bool AK, bool BK>
imd_status_t HwK8<TM, AK, BK>::launch(const imd::detail::HwOwnCall& c, cudaStream_t stream) {
  static const cudaError_t attr = cudaFuncSetAttribute(
      hw_k8_kernel<HwK8, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
  if (attr != cudaSuccess) return IMD_STATUS_CUDA_ERROR;
  // Persistent (hook hw_k8_ps): one wave of blocks; only without shared batches (no modulo in the walk).
  // ps_blocks: resident blocks per SM (once per process), times this device's SM count.
  const bool ps = imd::detail::hw_k8_ps() && c.A.shared == 0 && c.B.shared == 0;
  int ps_wave = 0;
  if (ps) {
    static const int per_sm = [] {
      int r = 0;
      if (cudaFuncSetAttribute(hw_k8_kernel<HwK8, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes) !=
              cudaSuccess ||
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r, hw_k8_kernel<HwK8, true>, kThreads, kSmemBytes) !=
              cudaSuccess)
        return 0;
      return r;
    }();
    int dev = 0, sms = 0;
    if (per_sm <= 0 || cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
      return IMD_STATUS_CUDA_ERROR;
    ps_wave = per_sm * sms;
  }
  Params p{};
  p.A = c.A.base, p.B = c.B.base, p.lda = c.A.ld, p.ldb = c.B.ld;
  p.a_bs = c.A.bstride, p.b_bs = c.B.bstride, p.a_bat = c.A.bat, p.b_bat = c.B.bat;
  p.a_shared = c.A.shared, p.b_shared = c.B.shared;
  p.va = hw_k8_vec(c.A), p.vb = hw_k8_vec(c.B);
  p.C = c.C, p.c_si = c.c_si, p.c_sj = c.c_sj, p.c_bs = c.c_bstride, p.c_lam0 = c.c_lam0;
  p.c_row = c.c_row, p.c_col = c.c_col, p.c_bat = c.c_bat;
  p.i0 = static_cast<int>(c.i_begin), p.c_i0 = static_cast<int>(c.c_i0);
  p.m = static_cast<int>(c.m), p.k = static_cast<int>(c.k);
  p.steps = static_cast<int>((c.k + 15) / 16);
  p.alpha = c.alpha, p.beta = c.beta;
  p.vec2 = c.c_pair && imd::detail::hw_own_vec2();
  constexpr int64_t kMaxGrid = 65535;
  const int64_t tiles_m = (c.m - c.i_begin + TM - 1) / TM;
  if (tiles_m > INT32_MAX / kHwStrip) return IMD_STATUS_INVALID_VALUE;
  constexpr int64_t col_chunk = kMaxGrid * 64;
  for (int64_t z0 = c.z_begin; z0 < c.b; z0 += kMaxGrid) {
    const int64_t nb = c.b - z0 < kMaxGrid ? c.b - z0 : kMaxGrid;
    for (int64_t j0 = c.j_begin; j0 < c.n; j0 += col_chunk) {
      const int64_t nn = c.n - j0 < col_chunk ? c.n - j0 : col_chunk;
      p.z0 = z0, p.j0 = static_cast<int>(j0), p.n = static_cast<int>(j0 + nn);
      const cutlass::gemm::GemmCoord tiles(static_cast<int>(tiles_m),
                                           static_cast<int>((nn + TN - 1) / TN), static_cast<int>(nb));
      p.tiles_n = tiles.n(), p.lg_strip = HwTileOrder::get_log_tile(tiles);
      const dim3 grid = HwTileOrder::get_grid_shape(tiles);
      if (ps) {
        // the virtual grid: x * y below 2^31 - G (the walk's 32-bit position), every block one tile at most
        const int64_t gxy = int64_t{grid.x} * grid.y, total = gxy * grid.z;
        if (gxy + ps_wave >= INT32_MAX) return IMD_STATUS_INVALID_VALUE;
        p.gx = static_cast<int>(grid.x), p.gxy = static_cast<int>(gxy), p.nb = static_cast<int>(grid.z);
        p.G = static_cast<int>(total < ps_wave ? total : ps_wave);
        hw_k8_kernel<HwK8, true><<<p.G, kThreads, kSmemBytes, stream>>>(p);
      } else {
        hw_k8_kernel<HwK8, false><<<grid, kThreads, kSmemBytes, stream>>>(p);
      }
      if (cudaPeekAtLastError() != cudaSuccess) return IMD_STATUS_CUDA_ERROR;
    }
  }
  return IMD_STATUS_SUCCESS;
}

#endif  // IMD_K8_EMU

#undef IMD_K8_DV
}  // namespace imd::kernels
