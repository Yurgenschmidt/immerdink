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
#   bench-base     imd_bench + imd_ceiling WITH the vendor baselines      base (only where preflight finds cuBLAS / cuTENSOR)
# Every other bench build has IMMERDINK_BENCH_BASELINES=OFF: it needs no vendor library, so it starts on a bare host.
#
# Portability (found by the first rehearsal kit, 2026-12-11): the kit must run on a host that has only the NVIDIA driver.
#   - glibc: the build env compiles against a glibc 2.28 sysroot (env immerdink-kit: conda sysroot_linux-64=2.28), so the
#     binaries need glibc >= 2.28, not the build machine's (2.43 here: the immerdink env's 2.39 sysroot gave GLIBC_2.38).
#   - shared libraries: lib/ carries libcudart, libstdc++ and libgcc_s from the env; binaries find it and their own build's
#     libraries through $ORIGIN-relative RPATHs only (an absolute one is an error of the check below). A check after staging fails the kit if any binary needs a library that is
#     neither in the kit nor in the host list (libc, libm, libdl, librt, libpthread, ld-linux, libcuda, libnvidia-ml); for
#     bench-base, cuBLAS / cuBLASLt / cuTENSOR are allowed and recorded as that build's host requirements.
# Not built yet (later commits): the progress-recorder build, the instruction-counter build, the kit-only K4 variants.
#
# Environment:
#   KIT_ARCH        CMAKE_CUDA_ARCHITECTURES of the B200 builds (default 100a-real). KIT_REHEARSAL=1 adds 89-real to every
#                   build (and tests-jit / bench-jit keep 89), so the same kit runs on an RTX 4090 for the G-K3 rehearsal,
#                   with tcgen05 refused by preflight.
#   KIT_BUILDS      space-separated subset of the matrix (default: all)
#   IMMERDINK_ENV   conda env with the toolkit and a glibc 2.28 sysroot (default ~/miniforge3/envs/immerdink-kit; created with
#                   conda create -n immerdink-kit -c conda-forge python numpy cmake ninja gcc=15.3 gxx=15.3
#                   sysroot_linux-64=2.28 cuda-version=13.4 cuda-nvcc cuda-cudart-dev cuda-cudart-static libcublas-dev cutensor
#                   cuda-cuobjdump cuda-nvdisasm); the kit records its CUDA version
#   IMMERDINK_CUTLASS_DIR   CUTLASS checkout (default: the submodule, or the main checkout's for a git worktree)
#   JOBS            compile jobs per build (at most 4; builds run one after another, under nice and tools/memcap.sh)
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
out="$(mkdir -p "${1:-$root/build/kit}" && cd "${1:-$root/build/kit}" && pwd)"
env_dir="${IMMERDINK_ENV:-$HOME/miniforge3/envs/immerdink-kit}"
[ -x "$env_dir/bin/nvcc" ] || { echo "no nvcc in $env_dir (set IMMERDINK_ENV)" >&2; exit 2; }
export PATH="$env_dir/bin:$PATH"
# A shell with a conda env active exports compiler flags (CXXFLAGS with -isystem <base>/include, LDFLAGS with -rpath
# <base>/lib) that CMake would read at configure time: the kit's builds must not depend on the shell they start from.
unset GCC_EXEC_PREFIX COMPILER_PATH CFLAGS CXXFLAGS CPPFLAGS LDFLAGS LDFLAGS_LD CUDAFLAGS NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
command -v patchelf >/dev/null || { echo "no patchelf in $env_dir (conda install -n immerdink-kit -c conda-forge patchelf)" >&2; exit 2; }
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
builds="${KIT_BUILDS:-tests-default tests-tc tests-jit bench-tc bench-jit bench-kfminb3 bench-kfminb4 bench-base}"
jobs="$(( ${JOBS:-4} < 4 ? ${JOBS:-4} : 4 ))"
bdir="$out/b-$short"
log="$out/build-$short.log"
: > "$log"
common=(-DCMAKE_BUILD_TYPE=Release -DIMMERDINK_WERROR=ON -DIMMERDINK_CUTLASS_DIR="$cutlass"
        -DCMAKE_C_COMPILER="$env_dir/bin/gcc" -DCMAKE_CXX_COMPILER="$env_dir/bin/g++"
        -DCMAKE_CUDA_COMPILER="$env_dir/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$env_dir/bin/g++"
        -DPython3_EXECUTABLE="$env_dir/bin/python3"
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=OFF
        '-DCMAKE_INSTALL_RPATH=$ORIGIN;$ORIGIN/..;$ORIGIN/immerdink;$ORIGIN/../../lib;$ORIGIN/../../../lib')
# Only $ORIGIN-relative RPATHs: the binary's own directory, its parent (tests/ next to the library), immerdink/ (the bench's
# library), and the kit's lib/ two or three levels up (builds/<b>/x, builds/<b>/tests/x). No absolute path of this machine:
# CMake's default build RPATH also lists the link directories (the conda env), which would hide a missing kit library here.
command -v ninja >/dev/null && common+=(-G Ninja)

build_one() {   # name source-dir archs tcgen05 extra-cuda-flags baselines targets...
  local name="$1" src="$2" archs="$3" tc="$4" flags="$5" base="$6"; shift 6
  local d="$bdir/$name"
  echo "== $name: archs $archs, tcgen05 $tc${flags:+, $flags}" | tee -a "$log"
  local cfg=(-S "$src" -B "$d" "${common[@]}" -DCMAKE_CUDA_ARCHITECTURES="$archs" -DIMMERDINK_K4_TCGEN05="$tc"
             -DCMAKE_CUDA_FLAGS="$flags")
  if [ "$src" = "$root" ]; then cfg+=(-DIMMERDINK_BUILD_TESTS=ON); else cfg+=(-DIMMERDINK_BENCH_BASELINES="$base"); fi
  cmake "${cfg[@]}" >> "$log" 2>&1 || { tail -30 "$log" >&2; exit 1; }
  local t=(); for x in "$@"; do t+=(--target "$x"); done
  nice -n 19 "$root/tools/memcap.sh" cmake --build "$d" -j "$jobs" "${t[@]}" >> "$log" 2>&1 || { tail -40 "$log" >&2; exit 1; }
  if [ "$src" = "$root" ]; then ctest --test-dir "$d" --show-only=json-v1 > "$d/tests.json"; fi
}

for b in $builds; do
  case "$b" in
    tests-default) build_one "$b" "$root" "$arch" OFF "" - all ;;
    tests-tc)      build_one "$b" "$root" "$arch" ON "" - all ;;
    tests-jit)     build_one "$b" "$root" "$jit_arch" OFF "" - all ;;
    bench-tc)      build_one "$b" "$root/bench" "$arch" ON "" OFF imd_bench imd_ceiling ;;
    bench-jit)     build_one "$b" "$root/bench" "$jit_arch" OFF "" OFF imd_bench ;;
    bench-kfminb3) build_one "$b" "$root/bench" "$arch" ON "-DIMD_KF_MINB=3" OFF imd_bench ;;
    bench-kfminb4) build_one "$b" "$root/bench" "$arch" ON "-DIMD_KF_MINB=4" OFF imd_bench ;;
    bench-base)    build_one "$b" "$root/bench" "$arch" ON "" ON imd_bench imd_ceiling ;;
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
# conda-forge's gcc adds -rpath <env>/lib to every link by itself, so the staged binaries are rewritten to keep only their
# $ORIGIN-relative entries (the dynamic section only; code and SASS are untouched). kit_deps.py below checks the result.
while IFS= read -r -d '' f; do
  [ "$(head -c 4 "$f" | od -An -c | tr -d ' ')" = '177ELF' ] || continue
  rp="$(patchelf --print-rpath "$f" 2>/dev/null)" || continue
  [ -n "$rp" ] || continue
  keep="$(tr ':' '\n' <<< "$rp" | grep '^\$ORIGIN' | paste -sd: -)"
  [ "$keep" = "$rp" ] || patchelf --set-rpath "$keep" "$f"
done < <(find "$stage/builds" -type f -print0)
mkdir -p "$stage/lib"
for l in libcudart.so.13 libstdc++.so.6 libgcc_s.so.1; do   # the runtime libraries the binaries link from the env
  [ -e "$env_dir/lib/$l" ] || { echo "no $env_dir/lib/$l" >&2; exit 1; }
  cp -L "$env_dir/lib/$l" "$stage/lib/$l"
done
python3 "$root/tools/kit_deps.py" "$stage" "$bdir" > "$out/deps-$short.json" || { echo "kit dependency check failed: $out/deps-$short.json" >&2; exit 1; }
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
  "deps": json.load(open("$out/deps-$short.json")),
}, open(sys.argv[1], "w"), indent=1)
EOF
(cd "$stage" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
tar -C "$out/stage" -czf "$out/$name.tar.gz" "$name"
(cd "$out" && sha256sum "$name.tar.gz" > "$name.sha256")
rm -rf "$out/stage"
echo "kit: $out/$name.tar.gz ($(du -h "$out/$name.tar.gz" | cut -f1)); builds kept in $bdir; log $log"
