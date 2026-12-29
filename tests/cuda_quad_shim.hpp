// Just enough of CUDA's device language, as plain C++, to run the wgmma K4 epilogue (src/k4/hopper/epilogue_wg.cuh) on the CPU without a
// CUDA toolkit (tests/test_k4_epilogue_cpu.cpp). Include it before the epilogue. The epilogue's only communication is __shfl_xor_sync by 1 and
// 2 inside a quad of four lanes, so four fibers per quad are enough: a shuffle posts the lane's value, lets the other three lanes reach
// the same shuffle, and then reads the partner's.
#pragma once

#include <ucontext.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

#if defined(__CUDACC__)
#  error "cuda_quad_shim.hpp is for the host compiler only"
#endif

#define __device__
#define __forceinline__ inline
#define __constant__ __attribute__((unused))

struct alignas(16) uint4 {
  uint32_t x, y, z, w;
};
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t sel) {  // CUDA's definition: selector nibble i picks byte i of the result
  uint32_t r = 0;
  for (int i = 0; i < 4; ++i) {
    const uint32_t s = (sel >> (4 * i)) & 7u, word = s < 4 ? a : b;
    r |= ((word >> (8 * (s & 3u))) & 255u) << (8 * i);
  }
  return r;
}

namespace quad_shim {

struct Quad {
  static constexpr std::size_t kStack = std::size_t{256} << 10;
  ucontext_t main{}, ctx[4]{};
  std::vector<char> stack[4];
  std::function<void(int)> fn;
  uint32_t slot[2][4] = {};
  int phase[4] = {}, lane = 0;
  bool done[4] = {};
};
inline Quad& quad() {
  static Quad q;
  return q;
}
inline void entry() {
  Quad& q = quad();
  const int me = q.lane;
  q.fn(me);
  q.done[me] = true;
  swapcontext(&q.ctx[me], &q.main);
}
// Run fn(0..3) as the four lanes of a quad.
inline void run(std::function<void(int)> fn) {
  Quad& q = quad();
  q.fn = std::move(fn);
  for (int i = 0; i < 4; ++i) {
    q.stack[i].resize(Quad::kStack);
    q.done[i] = false, q.phase[i] = 0;
    getcontext(&q.ctx[i]);
    q.ctx[i].uc_stack.ss_sp = q.stack[i].data();
    q.ctx[i].uc_stack.ss_size = Quad::kStack;
    q.ctx[i].uc_link = nullptr;
    makecontext(&q.ctx[i], &entry, 0);
  }
  while (!(q.done[0] && q.done[1] && q.done[2] && q.done[3]))
    for (q.lane = 0; q.lane < 4; ++q.lane)
      if (!q.done[q.lane]) swapcontext(&q.main, &q.ctx[q.lane]);
  for (int i = 1; i < 4; ++i)
    if (q.phase[i] != q.phase[0]) {
      std::fprintf(stderr, "quad_shim: the lanes made different numbers of shuffles\n");
      std::exit(2);
    }
}

}  // namespace quad_shim

inline uint32_t __shfl_xor_sync(uint32_t mask, uint32_t value, int partner) {
  quad_shim::Quad& q = quad_shim::quad();
  const int me = q.lane;
  if (mask != 0xffffffffu || partner < 0 || partner > 3) std::abort();
  const int buf = q.phase[me]++ & 1;  // the lanes are at most one shuffle apart, so two buffers are enough
  q.slot[buf][me] = value;
  swapcontext(&q.ctx[me], &q.main);
  return q.slot[buf][me ^ partner];
}
