/* Example and test: stream an operand whose chunks cut a contracted index, transposing it on the way into a pack
 * (docs/NOTES-82.md, "Chunks that are not complete rows").
 *
 * R(b, a, j) = sum_c X(b, a, c) T(c, j). X arrives in groups of b; a group arrives in chunks of c, and each chunk is
 * stored as (c, a, b) with b contiguous: another index order than the pack's. A row (all c for one b, a) needs one
 * scale, so no chunk can be encoded alone. For each group:
 *
 *   NaN-fill a staging block that holds the group's complete rows; imd_permute_chunk puts each chunk in its place;
 *   imd_pack_piece encodes the block; the next group reuses it.
 *
 * The GPU holds the pack, two chunk buffers and one staging block, never all of X. When a chunk does hold complete, consecutive
 * rows, imd_pack_piece reads it directly, in any index order, and no staging is needed: the example does both.
 *
 *   stream_permute_example          check: the same bits as imd_contract with all of X on the GPU
 *   stream_permute_example --time [N]   timing only, at N moduli (default 8): copy alone, GPU work alone,
 *                                  streamed (about 5 GB of GPU memory at N = 8) */
#include "stream_example.h"

#include "immerdink/immerdink_experimental.h"   /* imd_permute_chunk */

typedef struct {
  imd_pack_t pack;
  int64_t nb, na, nc;                /* extents of X */
  int64_t group, cut;                /* b values per group, c values per chunk (cut = nc: complete rows) */
  void *packed, *ws;
  size_t packed_bytes, ws_bytes;
  double* chunk[2];                  /* the chunks as they arrive */
  double* staging;                   /* complete rows of one group, (b, a, c) with c contiguous */
  cudaStream_t copy, work;           /* transfers; everything else */
  cudaEvent_t copied[2], freed[2];   /* chunk[s] is filled; chunk[s] has been read */
} streamer_t;

enum { COPY = 1, WORK = 2 };

/* One fill of the pack. A: the chunks in host memory, one after another in order of arrival. */
static void stream_fill(streamer_t* f, const double* A, int what) {
  const int direct = f->cut >= f->nc;
  int64_t i = 0;
  if (what & WORK) IMD(imd_pack_begin(f->pack, f->packed, f->packed_bytes, f->work));
  for (int64_t b = 0; b < f->nb; b += f->group) {
    const int64_t n = f->nb - b < f->group ? f->nb - b : f->group;
    const int64_t ext_g[3] = {n, f->na, f->nc}, str_g[3] = {f->na * f->nc, f->nc, 1};
    const imd_tensor_t block = {3, ext_g, str_g, NULL};
    if ((what & WORK) && !direct) {
      /* An element no chunk delivers stays NaN, and so do the outputs that need it. */
      CU(cudaMemsetAsync(f->staging, 0xFF, (size_t)(n * f->na * f->nc) * sizeof(double), f->work));
    }
    for (int64_t c = 0; c < f->nc; c += f->cut, ++i) {
      const int s = (int)(i & 1);
      const int64_t m = f->nc - c < f->cut ? f->nc - c : f->cut, count = m * f->na * n;
      if (what & COPY) {
        /* A no-op before the first record. A refill needs it from its first chunk on. */
        if (what & WORK) CU(cudaStreamWaitEvent(f->copy, f->freed[s], 0));
        CU(cudaMemcpyAsync(f->chunk[s], A, (size_t)count * sizeof(double), cudaMemcpyHostToDevice, f->copy));
        CU(cudaEventRecord(f->copied[s], f->copy));
        if (what & WORK) CU(cudaStreamWaitEvent(f->work, f->copied[s], 0));
      }
      A += count;
      if (!(what & WORK)) continue;
      const int64_t ext[3] = {n, f->na, m}, str[3] = {1, n, n * f->na};   /* of the chunk: b contiguous */
      if (direct) {
        const int64_t at[3] = {b, 0, 0};
        const imd_piece_t piece = {sizeof piece, 3, at, ext, str};
        IMD(imd_pack_piece(f->pack, &piece, f->chunk[s], f->packed, f->packed_bytes, f->ws, f->ws_bytes, f->work));
      } else {
        const int64_t at[3] = {0, 0, c};                                  /* its place in the staging block */
        const imd_piece_t chunk = {sizeof chunk, 3, at, ext, str};
        IMD(imd_permute_chunk(&block, &chunk, f->chunk[s], f->staging, f->work));
      }
      CU(cudaEventRecord(f->freed[s], f->work));
    }
    if ((what & WORK) && !direct) {
      const int64_t at[3] = {b, 0, 0};
      const imd_piece_t piece = {sizeof piece, 3, at, ext_g, str_g};
      IMD(imd_pack_piece(f->pack, &piece, f->staging, f->packed, f->packed_bytes, f->ws, f->ws_bytes, f->work));
    }
  }
}

static double timed_fill(streamer_t* f, const double* A, int what) {
  CU(cudaDeviceSynchronize());
  const double t = now_ms();
  stream_fill(f, A, what);
  CU(cudaDeviceSynchronize());
  return now_ms() - t;
}

/* The host's copy of X in the order and layout in which the chunks arrive. */
static void arrange(const streamer_t* f, const double* X, double* A) {
  for (int64_t b = 0; b < f->nb; b += f->group) {
    const int64_t n = f->nb - b < f->group ? f->nb - b : f->group;
    for (int64_t c = 0; c < f->nc; ++c)
      for (int64_t a = 0; a < f->na; ++a)
        for (int64_t i = 0; i < n; ++i) *A++ = X[((b + i) * f->na + a) * f->nc + c];
  }
}

int main(int argc, char** argv) {
  const int timing = argc > 1 && !strcmp(argv[1], "--time");
  /* In the check the last group and the last chunk of each group are shorter than the others. */
  const int64_t nb = timing ? 256 : 50, na = 64, nc = timing ? 16384 : 2048, nj = 48, group = 16;
  const int64_t cut = timing ? 4096 : 600;
  const int32_t N = timing && argc > 2 ? atoi(argv[2]) : 8;
  enum { LB = 1, LA = 2, LC = 3, LJ = 4 };
  const int64_t eX[3] = {nb, na, nc}, sX[3] = {na * nc, nc, 1};
  const int64_t eT[2] = {nc, nj}, sT[2] = {nj, 1}, eR[3] = {nb, na, nj}, sR[3] = {na * nj, nj, 1};
  const int32_t lX[3] = {LB, LA, LC}, lT[2] = {LC, LJ}, lR[3] = {LB, LA, LJ};
  const imd_tensor_t tX = {3, eX, sX, lX}, tT = {2, eT, sT, lT}, tR = {3, eR, sR, lR};
  const size_t x_bytes = (size_t)(nb * na * nc) * sizeof(double);
  /* Orders are listed fastest first: b is the slowest row label, so a group of b is a run of rows. */
  const int32_t K[1] = {LC}, R[2] = {LA, LB};
  const imd_pack_desc_t desc = {.struct_size = sizeof desc, .num_moduli = N, .rounding = IMD_RN,
                                .order = IMD_PACK_ORDER_GIVEN, .tensor = &tX, .num_contracted = 1,
                                .contracted = K, .num_rows = 2, .rows = R};
  imd_handle_t h = NULL;
  IMD(imd_create(&h));
  streamer_t f = {.nb = nb, .na = na, .nc = nc, .group = group, .cut = cut};
  IMD(imd_pack_create(h, &desc, &f.pack));
  IMD(imd_pack_bytes(f.pack, &f.packed_bytes, &f.ws_bytes));   /* imd_pack's workspace is enough for any piece */
  f.packed = dev(f.packed_bytes);
  f.ws = dev(f.ws_bytes);
  CU(cudaStreamCreate(&f.copy));
  CU(cudaStreamCreate(&f.work));
  /* The direct path receives whole groups, so the check allocates chunk buffers of that size. */
  const size_t group_bytes = (size_t)(group * na * nc) * sizeof(double);
  const size_t chunk_bytes = timing ? (size_t)(group * na * cut) * sizeof(double) : group_bytes;
  f.staging = dev(group_bytes);
  for (int s = 0; s < 2; ++s) {
    f.chunk[s] = dev(chunk_bytes);
    CU(cudaEventCreate(&f.copied[s]));
    CU(cudaEventCreate(&f.freed[s]));
  }
  double *X = host(x_bytes), *A = NULL;
  CU(cudaMallocHost((void**)&A, x_bytes));
  fill(X, nb * na * nc, 88172645463325252ull);
  arrange(&f, X, A);
  printf("N = %d, X %.1f MB, chunk buffers 2 x %.1f MB, staging block %.1f MB, pack %.1f MB\n", (int)N, 1e-6 * (double)x_bytes,
         1e-6 * (double)chunk_bytes, 1e-6 * (double)group_bytes, 1e-6 * (double)f.packed_bytes);
  int rc = 0;
  if (timing) {
    const struct { const char* name; int what; } c[] = {
        {"copy alone", COPY},
        {"NaN fill + permute + encode alone", WORK},
        {"streamed", COPY | WORK}};
    for (int r = 0; r < 8; ++r)      /* round 0 warms up */
      for (int i = 0; i < (int)(sizeof c / sizeof c[0]); ++i) {
        const double ms = timed_fill(&f, A, c[i].what);
        if (r) printf("round %d  %-36s %8.2f ms  %7.1f GB/s\n", r, c[i].name, ms, 1e-6 * (double)x_bytes / ms);
      }
  } else {
    const problem_t p = {h, &tX, &tT, &tR, &desc};
    printf("chunks of %lld of %lld c values, through the staging block:\n  ", (long long)f.cut, (long long)nc);
    stream_fill(&f, A, COPY | WORK);
    rc |= check_pack(&p, f.pack, f.packed, f.packed_bytes, X, f.work);
    f.cut = nc;
    CU(cudaMemsetAsync(f.packed, 0, f.packed_bytes, f.work));   /* nothing of the first fill may help */
    printf("complete rows in another index order, encoded directly:\n  ");
    stream_fill(&f, A, COPY | WORK);
    rc |= check_pack(&p, f.pack, f.packed, f.packed_bytes, X, f.work);
  }
  for (int s = 0; s < 2; ++s) {
    CU(cudaEventDestroy(f.copied[s]));
    CU(cudaEventDestroy(f.freed[s]));
    CU(cudaFree(f.chunk[s]));
  }
  CU(cudaStreamDestroy(f.copy));
  CU(cudaStreamDestroy(f.work));
  CU(cudaFree(f.staging));
  CU(cudaFree(f.packed));
  CU(cudaFree(f.ws));
  CU(cudaFreeHost(A));
  IMD(imd_pack_destroy(f.pack));
  IMD(imd_destroy(h));
  free(X);
  return rc;
}
