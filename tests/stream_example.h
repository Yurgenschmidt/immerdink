/* What the streaming examples share (stream_encode_example.c, stream_permute_example.c): error checks, host
 * helpers, and the comparison of a contraction from the pack alone with the ordinary call. */
#ifndef IMD_STREAM_EXAMPLE_H
#define IMD_STREAM_EXAMPLE_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <cuda_runtime_api.h>

#include "immerdink/immerdink.h"

#define CU(call) check_cuda((call), #call, __LINE__)
#define IMD(call) check_imd((call), #call, __LINE__)

static inline void check_cuda(cudaError_t e, const char* what, int line) {
  if (e == cudaSuccess) return;
  fprintf(stderr, "line %d: %s: %s\n", line, what, cudaGetErrorString(e));
  exit(1);
}
static inline void check_imd(imd_status_t s, const char* what, int line) {
  if (s == IMD_STATUS_SUCCESS) return;
  fprintf(stderr, "line %d: %s: %s\n", line, what, imd_status_string(s));
  exit(1);
}
static inline void* dev(size_t bytes) {
  void* p = NULL;
  CU(cudaMalloc(&p, bytes ? bytes : 1));
  return p;
}
static inline void* host(size_t bytes) {
  void* p = malloc(bytes);
  if (!p) { fprintf(stderr, "no host memory\n"); exit(1); }
  return p;
}
static inline double now_ms(void) {
  struct timespec t;
  timespec_get(&t, TIME_UTC);
  return 1e3 * (double)t.tv_sec + 1e-6 * (double)t.tv_nsec;
}
/* Deterministic values over about 40 binades. */
static inline void fill(double* x, int64_t n, uint64_t s) {
  for (int64_t i = 0; i < n; ++i) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    const double scale = (double)(1ull << (s >> 59)) * ((s & 1) ? 1.0 : 0x1p-20);
    x[i] = ((double)(int64_t)s * 0x1p-63) * scale;
  }
}

/* R = X T, dense tensors with the last mode contiguous. `pack` describes the pack of X. */
typedef struct {
  imd_handle_t h;
  const imd_tensor_t *X, *T, *R;
  const imd_pack_desc_t* pack;
} problem_t;

static inline int64_t elements(const imd_tensor_t* t) {
  int64_t n = 1;
  for (int32_t d = 0; d < t->rank; ++d) n *= t->extent[d];
  return n;
}

/* Enqueues R = X T on `stream` from the packed X alone (data = NULL), then runs the ordinary call with all of
 * X on the GPU. 0: the same bits. */
static inline int check_pack(const problem_t* p, imd_pack_t pack, const void* packed, size_t packed_bytes, const double* X,
                             cudaStream_t stream) {
  const int64_t nr = elements(p->R);
  const size_t x_bytes = (size_t)elements(p->X) * sizeof(double), t_bytes = (size_t)elements(p->T) * sizeof(double),
               r_bytes = (size_t)nr * sizeof(double);
  const imd_options_t opt = {.struct_size = sizeof opt, .num_moduli = p->pack->num_moduli,
                             .rounding = p->pack->rounding, .mode = IMD_EMULATE};
  double *T = host(t_bytes), *got = host(r_bytes), *want = host(r_bytes);
  fill(T, elements(p->T), 362436069ull);
  double *dT = dev(t_bytes), *dR = dev(r_bytes);
  CU(cudaMemcpy(dT, T, t_bytes, cudaMemcpyHostToDevice));

  imd_plan_t plan = NULL;
  const imd_packing_t packing = {p->pack, NULL};
  size_t ws_bytes = 0;
  IMD(imd_plan_create_packed(p->h, p->X, p->T, p->R, &opt, pack, NULL, &plan));
  IMD(imd_workspace_size_packed(p->X, p->T, p->R, &opt, &packing, &ws_bytes));
  void* ws = dev(ws_bytes);
  const imd_operand_t opX = {NULL, packed, packed_bytes, pack}, opT = {dT, NULL, 0, NULL};
  IMD(imd_contract_packed(plan, 1.0, &opX, &opT, 0.0, dR, ws, ws_bytes, stream));
  CU(cudaStreamSynchronize(stream));
  CU(cudaMemcpy(got, dR, r_bytes, cudaMemcpyDeviceToHost));
  IMD(imd_plan_destroy(plan));
  CU(cudaFree(ws));

  double* dX = dev(x_bytes);
  CU(cudaMemcpy(dX, X, x_bytes, cudaMemcpyHostToDevice));
  IMD(imd_plan_create(p->h, p->X, p->T, p->R, &opt, &plan));
  IMD(imd_workspace_size(p->X, p->T, p->R, &opt, &ws_bytes));
  ws = dev(ws_bytes);
  IMD(imd_contract(plan, 1.0, dX, dT, 0.0, dR, ws, ws_bytes, stream));
  CU(cudaStreamSynchronize(stream));
  CU(cudaMemcpy(want, dR, r_bytes, cudaMemcpyDeviceToHost));
  IMD(imd_plan_destroy(plan));
  CU(cudaFree(ws));
  CU(cudaFree(dX));

  int rc = 0;
  int64_t finite = 0;
  for (int64_t i = 0; i < nr; ++i) finite += want[i] - want[i] == 0.0 && want[i] != 0.0;
  if (finite != nr) rc = 1, fprintf(stderr, "FAIL: the reference has zero or non-finite outputs\n");
  if (memcmp(got, want, r_bytes)) rc = 1, fprintf(stderr, "FAIL: the streamed result has other bits\n");
  if (!rc) printf("OK: %lld outputs, bit-identical\n", (long long)nr);
  CU(cudaFree(dT));
  CU(cudaFree(dR));
  free(T);
  free(got);
  free(want);
  return rc;
}

#endif
