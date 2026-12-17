/* Example and test: encode an operand while it is streamed from the host (docs/NOTES-82.md, "Streaming guide").
 *
 * X(b, a, c) is in ordinary host memory, last index contiguous. It is sent in blocks of b through two pinned
 * host buffers and two FP64 device buffers; each block is encoded into one pack, and its FP64 buffer is then
 * reused. The whole X is never on the GPU. Then R(b, a, j) = sum_c X(b, a, c) T(c, j) runs from the pack alone
 * (data = NULL). The contracted index c is contiguous and the rows (a fastest, then b) are stored in the pack's
 * order, so nothing is transposed.
 *
 *   stream_encode_example          check: the same bits as imd_contract with all of X on the GPU
 *   stream_encode_example --time   timing only: copy alone, encode alone, streamed (about 5 GB of GPU memory)
 *
 * A debug aid is on in the check: after each piece its FP64 buffer is filled with NaN, on the encode stream. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <cuda_runtime_api.h>

#include "immerdink/immerdink.h"

#define CU(call) check_cuda((call), #call, __LINE__)
#define IMD(call) check_imd((call), #call, __LINE__)

static void check_cuda(cudaError_t e, const char* what, int line) {
  if (e == cudaSuccess) return;
  fprintf(stderr, "line %d: %s: %s\n", line, what, cudaGetErrorString(e));
  exit(1);
}
static void check_imd(imd_status_t s, const char* what, int line) {
  if (s == IMD_STATUS_SUCCESS) return;
  fprintf(stderr, "line %d: %s: %s\n", line, what, imd_status_string(s));
  exit(1);
}
static void* dev(size_t bytes) {
  void* p = NULL;
  CU(cudaMalloc(&p, bytes ? bytes : 1));
  return p;
}
static void* host(size_t bytes) {
  void* p = malloc(bytes);
  if (!p) { fprintf(stderr, "no host memory\n"); exit(1); }
  return p;
}
static double now_ms(void) {
  struct timespec t;
  timespec_get(&t, TIME_UTC);
  return 1e3 * (double)t.tv_sec + 1e-6 * (double)t.tv_nsec;
}
/* Deterministic values over about 40 binades. */
static void fill(double* x, int64_t n, uint64_t s) {
  for (int64_t i = 0; i < n; ++i) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    const double scale = (double)(1ull << (s >> 59)) * ((s & 1) ? 1.0 : 0x1p-20);
    x[i] = ((double)(int64_t)s * 0x1p-63) * scale;
  }
}

typedef struct {
  imd_pack_t pack;
  int64_t nb, na, nc, block;         /* extents of X, and b values per piece */
  void *packed, *ws;
  size_t packed_bytes, ws_bytes;
  double *pinned[2], *fp64[2];       /* one block each */
  cudaStream_t copy, enc;
  cudaEvent_t copied[2];             /* the copy has filled fp64[s]: the piece may read it, pinned[s] is free */
  cudaEvent_t encoded[2];            /* the piece has finished: fp64[s] is free */
} streamer_t;

enum { STAGE = 1, COPY = 2, ENCODE = 4, NAN_FILL = 8 };

/* One fill of the pack. X: host memory; pinned already unless STAGE is set. Only enqueues GPU work (with STAGE
 * the host waits until a pinned buffer is free). COPY or ENCODE alone serve the timing. */
static void stream_fill(streamer_t* f, const double* X, int what) {
  const int64_t row = f->na * f->nc;
  const int64_t stride[3] = {row, f->nc, 1};
  if (what & ENCODE) IMD(imd_pack_begin(f->pack, f->packed, f->packed_bytes, f->enc));
  for (int64_t b = 0, i = 0; b < f->nb; b += f->block, ++i) {
    const int s = (int)(i & 1);
    const int64_t n = f->nb - b < f->block ? f->nb - b : f->block;
    const size_t bytes = (size_t)(n * row) * sizeof(double);
    if (what & COPY) {
      const double* src = X + b * row;
      if (what & STAGE) {
        if (i >= 2) CU(cudaEventSynchronize(f->copied[s]));
        memcpy(f->pinned[s], src, bytes);
        src = f->pinned[s];
      }
      /* The first two copies wait for nothing, not even for begin. */
      if (i >= 2 && (what & ENCODE)) CU(cudaStreamWaitEvent(f->copy, f->encoded[s], 0));
      CU(cudaMemcpyAsync(f->fp64[s], src, bytes, cudaMemcpyHostToDevice, f->copy));
      CU(cudaEventRecord(f->copied[s], f->copy));
      if (what & ENCODE) CU(cudaStreamWaitEvent(f->enc, f->copied[s], 0));
    }
    if (what & ENCODE) {
      const int64_t start[3] = {b, 0, 0}, extent[3] = {n, f->na, f->nc};
      const imd_piece_t piece = {sizeof piece, 3, start, extent, stride};
      IMD(imd_pack_piece(f->pack, &piece, f->fp64[s], f->packed, f->packed_bytes, f->ws, f->ws_bytes, f->enc));
      if (what & NAN_FILL) CU(cudaMemsetAsync(f->fp64[s], 0xFF, bytes, f->enc));
      CU(cudaEventRecord(f->encoded[s], f->enc));
    }
  }
}

static double timed_fill(streamer_t* f, const double* X, int what) {
  CU(cudaDeviceSynchronize());
  const double t = now_ms();
  stream_fill(f, X, what);
  CU(cudaDeviceSynchronize());
  return now_ms() - t;
}

int main(int argc, char** argv) {
  const int timing = argc > 1 && !strcmp(argv[1], "--time");
  /* X(b, a, c): in the check the last block is shorter than the others. */
  const int64_t nb = timing ? 256 : 50, na = 64, nc = timing ? 16384 : 2048, nj = 48, block = 16;
  const int32_t N = 8;
  enum { LB = 1, LA = 2, LC = 3, LJ = 4 };
  const int64_t eX[3] = {nb, na, nc}, sX[3] = {na * nc, nc, 1};
  const int64_t eT[2] = {nc, nj}, sT[2] = {nj, 1}, eR[3] = {nb, na, nj}, sR[3] = {na * nj, nj, 1};
  const int32_t lX[3] = {LB, LA, LC}, lT[2] = {LC, LJ}, lR[3] = {LB, LA, LJ};
  const imd_tensor_t tX = {3, eX, sX, lX}, tT = {2, eT, sT, lT}, tR = {3, eR, sR, lR};
  const size_t x_bytes = (size_t)(nb * na * nc) * sizeof(double);

  imd_handle_t h = NULL;
  IMD(imd_create(&h));
  /* Orders are listed fastest first: b is the slowest row label, so a block of b is a run of rows. */
  const int32_t K[1] = {LC}, R[2] = {LA, LB};
  const imd_pack_desc_t desc = {.struct_size = sizeof desc, .num_moduli = N, .rounding = IMD_RN,
                                .order = IMD_PACK_ORDER_GIVEN, .tensor = &tX, .num_contracted = 1,
                                .contracted = K, .num_rows = 2, .rows = R};

  streamer_t f = {.nb = nb, .na = na, .nc = nc, .block = block};
  IMD(imd_pack_create(h, &desc, &f.pack));
  IMD(imd_pack_bytes(f.pack, &f.packed_bytes, NULL));
  {                                  /* is a block legal, and what workspace does it need? No GPU involved. */
    const int64_t start[3] = {0, 0, 0}, extent[3] = {block, na, nc}, stride[3] = {na * nc, nc, 1};
    const imd_piece_t piece = {sizeof piece, 3, start, extent, stride};
    imd_piece_layout_t lay = {.struct_size = sizeof lay};
    IMD(imd_pack_piece_layout(&desc, &piece, &lay, NULL, NULL));
    f.ws_bytes = (size_t)lay.ws_bytes;
  }
  const size_t block_bytes = (size_t)(block * na * nc) * sizeof(double);
  f.packed = dev(f.packed_bytes);
  f.ws = dev(f.ws_bytes);
  CU(cudaStreamCreate(&f.copy));
  CU(cudaStreamCreate(&f.enc));
  for (int s = 0; s < 2; ++s) {
    f.fp64[s] = dev(block_bytes);
    CU(cudaMallocHost((void**)&f.pinned[s], block_bytes));
    CU(cudaEventCreate(&f.copied[s]));
    CU(cudaEventCreate(&f.encoded[s]));
  }
  printf("X %.1f MB, FP64 buffers 2 x %.1f MB, pack %.1f MB, piece workspace %.2f MB\n", 1e-6 * (double)x_bytes,
         1e-6 * (double)block_bytes, 1e-6 * (double)f.packed_bytes, 1e-6 * (double)f.ws_bytes);

  double* X = host(x_bytes);
  fill(X, nb * na * nc, 88172645463325252ull);
  int rc = 0;
  if (timing) {
    double* Xp = NULL;               /* all of X in pinned memory: the link without the staging memcpy */
    CU(cudaMallocHost((void**)&Xp, x_bytes));
    memcpy(Xp, X, x_bytes);
    const struct { const char* name; const double* x; int what; } c[] = {
        {"copy alone, X pinned", Xp, COPY},
        {"encode alone", Xp, ENCODE},
        {"streamed, X pinned", Xp, COPY | ENCODE},
        {"copy alone, staged by one host thread", X, STAGE | COPY},
        {"streamed, staged by one host thread", X, STAGE | COPY | ENCODE}};
    for (int r = 0; r < 6; ++r)      /* round 0 warms up */
      for (int i = 0; i < (int)(sizeof c / sizeof c[0]); ++i) {
        const double ms = timed_fill(&f, c[i].x, c[i].what);
        if (r) printf("round %d  %-40s %8.2f ms  %7.1f GB/s\n", r, c[i].name, ms, 1e-6 * (double)x_bytes / ms);
      }
    CU(cudaFreeHost(Xp));
  } else {
    const size_t t_bytes = (size_t)(nc * nj) * sizeof(double), r_bytes = (size_t)(nb * na * nj) * sizeof(double);
    const imd_options_t opt = {.struct_size = sizeof opt, .num_moduli = N, .rounding = IMD_RN, .mode = IMD_EMULATE};
    double *T = host(t_bytes), *got = host(r_bytes), *want = host(r_bytes);
    fill(T, nc * nj, 362436069ull);
    double *dT = dev(t_bytes), *dR = dev(r_bytes);
    CU(cudaMemcpy(dT, T, t_bytes, cudaMemcpyHostToDevice));

    imd_plan_t plan = NULL;
    IMD(imd_plan_create_packed(h, &tX, &tT, &tR, &opt, f.pack, NULL, &plan));
    const imd_packing_t packing = {&desc, NULL};
    size_t ws_bytes = 0;
    IMD(imd_workspace_size_packed(&tX, &tT, &tR, &opt, &packing, &ws_bytes));
    void* ws = dev(ws_bytes);
    /* The contraction is on the encode stream, so it runs after begin and every piece. */
    stream_fill(&f, X, STAGE | COPY | ENCODE | NAN_FILL);
    const imd_operand_t opX = {NULL, f.packed, f.packed_bytes, f.pack}, opT = {dT, NULL, 0, NULL};
    IMD(imd_contract_packed(plan, 1.0, &opX, &opT, 0.0, dR, ws, ws_bytes, f.enc));
    CU(cudaStreamSynchronize(f.enc));
    CU(cudaMemcpy(got, dR, r_bytes, cudaMemcpyDeviceToHost));
    IMD(imd_plan_destroy(plan));
    CU(cudaFree(ws));

    /* The ordinary call, with all of X on the GPU. */
    double* dX = dev(x_bytes);
    CU(cudaMemcpy(dX, X, x_bytes, cudaMemcpyHostToDevice));
    IMD(imd_plan_create(h, &tX, &tT, &tR, &opt, &plan));
    IMD(imd_workspace_size(&tX, &tT, &tR, &opt, &ws_bytes));
    ws = dev(ws_bytes);
    IMD(imd_contract(plan, 1.0, dX, dT, 0.0, dR, ws, ws_bytes, f.enc));
    CU(cudaStreamSynchronize(f.enc));
    CU(cudaMemcpy(want, dR, r_bytes, cudaMemcpyDeviceToHost));
    IMD(imd_plan_destroy(plan));
    CU(cudaFree(ws));
    CU(cudaFree(dX));

    int64_t finite = 0;
    for (int64_t i = 0; i < nb * na * nj; ++i) finite += want[i] - want[i] == 0.0 && want[i] != 0.0;
    if (finite != nb * na * nj) rc = 1, fprintf(stderr, "FAIL: the reference has zero or non-finite outputs\n");
    if (memcmp(got, want, r_bytes)) rc = 1, fprintf(stderr, "FAIL: the streamed result has other bits\n");
    if (!rc) printf("OK: %lld outputs, bit-identical\n", (long long)(nb * na * nj));
    CU(cudaFree(dT));
    CU(cudaFree(dR));
    free(T);
    free(got);
    free(want);
  }

  for (int s = 0; s < 2; ++s) {
    CU(cudaEventDestroy(f.copied[s]));
    CU(cudaEventDestroy(f.encoded[s]));
    CU(cudaFree(f.fp64[s]));
    CU(cudaFreeHost(f.pinned[s]));
  }
  CU(cudaStreamDestroy(f.copy));
  CU(cudaStreamDestroy(f.enc));
  CU(cudaFree(f.packed));
  CU(cudaFree(f.ws));
  IMD(imd_pack_destroy(f.pack));
  IMD(imd_destroy(h));
  free(X);
  return rc;
}
