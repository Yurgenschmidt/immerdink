/* Example and test: encode an operand while it is streamed from the host (docs/NOTES-82.md, "Streaming guide").
 *
 * X(b, a, c) is in ordinary host memory, last index contiguous. It is sent in blocks of b through two pinned
 * host buffers and two FP64 device buffers; each block is encoded into one pack, and its FP64 buffer is then
 * reused. The whole X is never on the GPU. Then R(b, a, j) = sum_c X(b, a, c) T(c, j) runs from the pack alone
 * (data = NULL). The contracted index c is contiguous and the rows (a fastest, then b) are stored in the pack's
 * order, so nothing is transposed.
 *
 *   stream_encode_example          check: two fills back to back, each with the same bits as imd_contract with all
 *                                  of its X on the GPU
 *   stream_encode_example --time [N]   timing only, at N moduli (default 8): copy alone, encode alone,
 *                                  streamed (about 5 GB of GPU memory at N = 8)
 *
 * A debug aid is on in the check: after each piece its FP64 buffer is filled with NaN, on the encode stream. */
#include "stream_example.h"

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

enum { STAGE = 1, COPY = 2, ENCODE = 4, NAN_FILL = 8, SLOW = 16 };

/* SLOW, only for the check: 20 ms before each piece, on the encode stream. Encoding is then the slow stage, and a
 * missing wait gives a wrong result. Without it the encoder is always ahead, and the error stays hidden. */
static void delay(void* unused) {
  (void)unused;
  const double end = now_ms() + 20;
  while (now_ms() < end) {}
}

/* One fill of the pack. X: host memory; pinned already unless STAGE is set. Only enqueues GPU work (with STAGE
 * the host waits until a pinned buffer is free). The two waits on events are no-ops before the event's first
 * record. They are needed from the first block on: in a second fill, the buffers may still be in use by the end of
 * the first one. Copies do not wait for begin. COPY or ENCODE alone serve the timing. */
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
        CU(cudaEventSynchronize(f->copied[s]));
        memcpy(f->pinned[s], src, bytes);
        src = f->pinned[s];
      }
      if (what & ENCODE) CU(cudaStreamWaitEvent(f->copy, f->encoded[s], 0));
      CU(cudaMemcpyAsync(f->fp64[s], src, bytes, cudaMemcpyHostToDevice, f->copy));
      CU(cudaEventRecord(f->copied[s], f->copy));
      if (what & ENCODE) CU(cudaStreamWaitEvent(f->enc, f->copied[s], 0));
    }
    if (what & ENCODE) {
      const int64_t start[3] = {b, 0, 0}, extent[3] = {n, f->na, f->nc};
      const imd_piece_t piece = {sizeof piece, 3, start, extent, stride};
      if (what & SLOW) CU(cudaLaunchHostFunc(f->enc, delay, NULL));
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
  const int32_t N = timing && argc > 2 ? atoi(argv[2]) : 8;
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
  printf("N = %d, X %.1f MB, FP64 buffers 2 x %.1f MB, pack %.1f MB, piece workspace %.2f MB\n", (int)N, 1e-6 * (double)x_bytes,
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
    const problem_t p = {h, &tX, &tT, &tR, &desc};
    /* Two fills with other data, into two packs, with no synchronization between them: the first blocks of the
     * second fill reuse buffers that the last pieces of the first may still read. */
    void *const pack1 = f.packed, *const pack2 = dev(f.packed_bytes);
    double* X2 = host(x_bytes);
    fill(X2, nb * na * nc, 1181783497276652981ull);
    stream_fill(&f, X, STAGE | COPY | ENCODE | NAN_FILL | SLOW);
    f.packed = pack2;
    stream_fill(&f, X2, STAGE | COPY | ENCODE | NAN_FILL | SLOW);
    f.packed = pack1;
    /* The contractions are on the encode stream, so they run after begin and every piece. */
    rc = check_pack(&p, f.pack, pack1, f.packed_bytes, X, f.enc);
    rc |= check_pack(&p, f.pack, pack2, f.packed_bytes, X2, f.enc);
    CU(cudaFree(pack2));
    free(X2);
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
