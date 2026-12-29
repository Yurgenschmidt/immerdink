#!/usr/bin/env bash
# Issue 109: the check build of the B200 tcgen05 K4 backend. The backend is OFF in every default build (forced-only, no B200
# measurement yet), so nothing else compiles it; run this after any change to src/k4/sm100/, the K4 dispatch, CUTLASS or the
# toolkit, so the backend cannot rot unseen. CPU only: no GPU is used.
#   tools/check_tc05_build.sh [build-dir]        (default build/check-tc05)
# It configures the library with IMMERDINK_K4_TCGEN05=ON for sm_89 + sm_100a (the B200 default path and the tcgen05 object),
# with warnings as errors, builds it under nice / tools/memcap.sh with at most 4 jobs, then runs the host-only checks of the
# backend: k4_tc05_select (host rules), tc05_epi_partition (epilogue thread mapping), k4_tc05_sass (machine code of the
# tcgen05 object) and k4_wgmma_select (backend values). The bit-identity test needs a GPU and is not run here.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
build="${1:-$root/build/check-tc05}"
env_dir="${IMMERDINK_ENV:-$HOME/miniforge3/envs/immerdink}"
[ -x "$env_dir/bin/nvcc" ] && export PATH="$env_dir/bin:$PATH"
command -v nvcc >/dev/null || { echo "no nvcc on PATH" >&2; exit 2; }
cutlass="${IMMERDINK_CUTLASS_DIR:-$root/third_party/cutlass}"
if [ ! -f "$cutlass/include/cutlass/cutlass.h" ] && [ -z "${IMMERDINK_CUTLASS_DIR:-}" ]; then   # a git worktree: the main checkout's
  cutlass="$(dirname "$(git -C "$root" rev-parse --path-format=absolute --git-common-dir)")/third_party/cutlass"
fi
[ -f "$cutlass/include/cutlass/cutlass.h" ] || { echo "no CUTLASS at $cutlass: set IMMERDINK_CUTLASS_DIR" >&2; exit 2; }
cfg=(-S "$root" -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="89-real;100a-real"
     -DIMMERDINK_K4_TCGEN05=ON -DIMMERDINK_WERROR=ON -DIMMERDINK_BUILD_TESTS=ON
     -DIMMERDINK_CUTLASS_DIR="$cutlass")
command -v ninja >/dev/null && cfg+=(-G Ninja)
cmake "${cfg[@]}" > "$build.configure.log" 2>&1 || { tail -20 "$build.configure.log" >&2; exit 1; }
nice -n 19 "$root/tools/memcap.sh" cmake --build "$build" -j "$(( ${JOBS:-4} < 4 ? ${JOBS:-4} : 4 ))" \
  --target immerdink test_k4_tc05_select test_k4_wgmma_select test_tc05_epi_partition
ctest --test-dir "$build" --output-on-failure -R '^(k4_tc05_select|k4_wgmma_select|tc05_epi_partition|k4_tc05_sass)$'
echo "tcgen05 check build: PASS ($build)"
