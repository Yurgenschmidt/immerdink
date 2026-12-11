#!/usr/bin/env bash
# Issue 109, Step 6: build the portable run kit, a tarball of prebuilt binaries for one pinned commit, so a rented B200 only
# executes (docs/CAMPAIGN.md "Run kit"). CPU only here: nothing is run on a GPU.
#
#   tools/build_kit.sh [out-dir]            (default build/kit)
#
# The kit (immerdink-kit-<commit>.tar.gz, with immerdink-kit-<commit>.sha256 beside it) holds:
#   src/        the commit's tracked files (git archive): the campaign runner, preflight, analysis, test scripts
#   builds/<b>/ each build of the matrix below: its binaries and, for a test build, tests.json (ctest --show-only=json-v1),
#               the test list a host without ctest runs through bench/campaign/kit_tests.py
#   kit.json    commit, toolkit, minimum driver, the build-time paths that kit_tests.py rewrites, and per build its options
#   SHA256SUMS  every file of the kit
#
# Build matrix (plan-v2 Step 6; each one a manifest row's binary):
#   tests-default  library + tests, KIT_ARCH, tcgen05 K4 OFF          tests.core (with IMD_ALLOW_NO_TCGEN05=1)
#   tests-tc       library + tests, KIT_ARCH, tcgen05 K4 ON           tc.exact (bit identity on the binary that is timed)
#   tests-jit      library + tests, sm_89 + its PTX, no 100 code      tests.jit (the PTX JIT path B200 users run today)
#   bench-tc       imd_bench + imd_ceiling, KIT_ARCH, tcgen05 K4 ON   ceil.*, k4.duel, k4.khat, e2e, floor, sustain
#   bench-jit      imd_bench, sm_89 + PTX                             seq.hash on the JIT path
#   bench-kfminb3, bench-kfminb4   imd_bench with -DIMD_KF_MINB=3 / 4 duel.seq (the Step 3 launch-bound builds)
# Not built yet (later commits): the progress-recorder build, the instruction-counter build, the kit-only K4 variants.
#
# Environment:
#   KIT_ARCH        CMAKE_CUDA_ARCHITECTURES of the B200 builds (default 100a-real). KIT_REHEARSAL=1 adds 89-real to every
#                   build (and tests-jit / bench-jit keep 89), so the same kit runs on an RTX 4090 for the G-K3 rehearsal,
#                   with tcgen05 refused by preflight.
#   KIT_BUILDS      space-separated subset of the matrix (default: all)
#   IMMERDINK_ENV   conda env with the toolkit (default ~/miniforge3/envs/immerdink); the kit records its CUDA version
#   IMMERDINK_CUTLASS_DIR   CUTLASS checkout (default: the submodule, or the main checkout's for a git worktree)
#   JOBS            compile jobs per build (at most 4; builds run one after another, under nice and tools/memcap.sh)
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
out="$(mkdir -p "${1:-$root/build/kit}" && cd "${1:-$root/build/kit}" && pwd)"
env_dir="${IMMERDINK_ENV:-$HOME/miniforge3/envs/immerdink}"
[ -x "$env_dir/bin/nvcc" ] || { echo "no nvcc in $env_dir (set IMMERDINK_ENV)" >&2; exit 2; }
export PATH="$env_dir/bin:$PATH"
unset GCC_EXEC_PREFIX COMPILER_PATH
[ -z "$(git -C "$root" status --porcelain --untracked-files=no)" ] || { echo "the tree has uncommitted changes: a kit is built from a commit" >&2; exit 2; }
commit="$(git -C "$root" rev-parse HEAD)"
short="${commit:0:12}"
cutlass="${IMMERDINK_CUTLASS_DIR:-$root/third_party/cutlass}"
if [ ! -f "$cutlass/include/cutlass/cutlass.h" ] && [ -z "${IMMERDINK_CUTLASS_DIR:-}" ]; then
  cutlass="$(dirname "$(git -C "$root" rev-parse --path-format=absolute --git-common-dir)")/third_party/cutlass"
fi
[ -f "$cutlass/include/cutlass/cutlass.h" ] || { echo "no CUTLASS at $cutlass: set IMMERDINK_CUTLASS_DIR" >&2; exit 2; }
cutlass_rev="$(git -C "$cutlass" rev-parse HEAD 2>/dev/null || echo unknown)"
arch="${KIT_ARCH:-100a-real}"
jit_arch="89"
if [ "${KIT_REHEARSAL:-0}" = 1 ]; then arch="89-real;$arch"; fi
builds="${KIT_BUILDS:-tests-default tests-tc tests-jit bench-tc bench-jit bench-kfminb3 bench-kfminb4}"
jobs="$(( ${JOBS:-4} < 4 ? ${JOBS:-4} : 4 ))"
bdir="$out/b-$short"
log="$out/build-$short.log"
: > "$log"
common=(-DCMAKE_BUILD_TYPE=Release -DIMMERDINK_WERROR=ON -DIMMERDINK_CUTLASS_DIR="$cutlass"
        -DCMAKE_C_COMPILER="$env_dir/bin/gcc" -DCMAKE_CXX_COMPILER="$env_dir/bin/g++"
        -DCMAKE_CUDA_COMPILER="$env_dir/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$env_dir/bin/g++"
        -DPython3_EXECUTABLE="$env_dir/bin/python3" -DCMAKE_CUDA_RUNTIME_LIBRARY=Static)
command -v ninja >/dev/null && common+=(-G Ninja)

build_one() {   # name source-dir archs tcgen05 extra-cuda-flags targets...
  local name="$1" src="$2" archs="$3" tc="$4" flags="$5"; shift 5
  local d="$bdir/$name"
  echo "== $name: archs $archs, tcgen05 $tc${flags:+, $flags}" | tee -a "$log"
  local cfg=(-S "$src" -B "$d" "${common[@]}" -DCMAKE_CUDA_ARCHITECTURES="$archs" -DIMMERDINK_K4_TCGEN05="$tc"
             -DCMAKE_CUDA_FLAGS="$flags")
  [ "$src" = "$root" ] && cfg+=(-DIMMERDINK_BUILD_TESTS=ON)
  cmake "${cfg[@]}" >> "$log" 2>&1 || { tail -30 "$log" >&2; exit 1; }
  local t=(); for x in "$@"; do t+=(--target "$x"); done
  nice -n 19 "$root/tools/memcap.sh" cmake --build "$d" -j "$jobs" "${t[@]}" >> "$log" 2>&1 || { tail -40 "$log" >&2; exit 1; }
  if [ "$src" = "$root" ]; then ctest --test-dir "$d" --show-only=json-v1 > "$d/tests.json"; fi
}

for b in $builds; do
  case "$b" in
    tests-default) build_one "$b" "$root" "$arch" OFF "" all ;;
    tests-tc)      build_one "$b" "$root" "$arch" ON "" all ;;
    tests-jit)     build_one "$b" "$root" "$jit_arch" OFF "" all ;;
    bench-tc)      build_one "$b" "$root/bench" "$arch" ON "" imd_bench imd_ceiling ;;
    bench-jit)     build_one "$b" "$root/bench" "$jit_arch" OFF "" imd_bench ;;
    bench-kfminb3) build_one "$b" "$root/bench" "$arch" ON "-DIMD_KF_MINB=3" imd_bench ;;
    bench-kfminb4) build_one "$b" "$root/bench" "$arch" ON "-DIMD_KF_MINB=4" imd_bench ;;
    *) echo "unknown build $b" >&2; exit 2 ;;
  esac
done

# Stage: the source tree, then each build without its object files and build-system state.
name="immerdink-kit-$short"
stage="$out/stage/$name"
rm -rf "$out/stage"
mkdir -p "$stage/src" "$stage/builds"
git -C "$root" archive "$commit" | tar -x -C "$stage/src"
for b in $builds; do
  (cd "$bdir/$b" && find . -type f ! -path '*/CMakeFiles/*' ! -name '*.o' ! -name '*.ninja' ! -name '.ninja_*' \
     ! -name 'CMakeCache.txt' ! -name '*.cmake' ! -name '*.a' -print0 | tar --null -T - -cf -) | (mkdir -p "$stage/builds/$b" && tar -x -C "$stage/builds/$b")
  cp "$bdir/$b/CMakeCache.txt" "$stage/builds/$b/CMakeCache.txt"   # for the record: the exact options
done
nvcc_version="$(nvcc --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')"
python3 - "$stage/kit.json" <<EOF
import json, sys
maj, mnr = (int(x) for x in "$nvcc_version".split("."))
json.dump({
  "kit": "$name", "commit": "$commit", "cutlass": "$cutlass_rev", "toolkit": "$nvcc_version",
  "driver_min": maj * 1000, "driver_full": maj * 1000 + mnr * 10,
  "note": "cudart is linked statically; a driver of the same major version runs the kit through minor-version compatibility",
  "rehearsal": "${KIT_REHEARSAL:-0}" == "1", "arch": "$arch", "jit_arch": "$jit_arch",
  "paths": {"src": "$root", "builds": "$bdir", "python": "$env_dir/bin/python3", "cmake": "$env_dir/bin/cmake"},
  "builds": "$builds".split(),
}, open(sys.argv[1], "w"), indent=1)
EOF
(cd "$stage" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
tar -C "$out/stage" -czf "$out/$name.tar.gz" "$name"
(cd "$out" && sha256sum "$name.tar.gz" > "$name.sha256")
rm -rf "$out/stage"
echo "kit: $out/$name.tar.gz ($(du -h "$out/$name.tar.gz" | cut -f1)); builds kept in $bdir; log $log"
