#!/usr/bin/env bash
# Decision identity (issue 109, docs/NOTES-B200.md, gate G0): does this tree make the same plan-time decisions as a base commit?
# Builds libimmerdink_host host-only (CPU only: no nvcc, no GPU) from the base commit and from this tree, compiles THIS tree's
# tests/decision_dump.cpp against each, and diffs what they print: per synthetic card the registry selection, sequence set, wgmma
# permission and calibration; per canonical contraction the KL rule, K4 configuration, wgmma picks and the performance model's
# phases (doubles in %a, so equal text is equal bits). tools/sass_ident.sh checks the machine code; this checks the host side.
#
#   tools/decision_ident.sh <base-ref>        e.g. origin/dev, or the PR's base branch
#   env: IMMERDINK_ENV (default ~/miniforge3/envs/immerdink: cmake, g++), DECISION_OUT (default <repo>/build/decision-ident),
#        DECISION_JOBS (default 4)
# Exit 0 and "IDENTICAL" when the dumps agree; exit 1 and a unified diff when they do not. A PR that means to change a decision
# names the lines it changes. Exit 2, no verdict: a dump had shapes without decisions.
set -euo pipefail
[ $# -eq 1 ] || { sed -n '2,12p' "$0"; exit 2; }
base_ref="$1"
root="$(cd "$(dirname "$0")/.." && pwd)"
env_dir="${IMMERDINK_ENV:-$HOME/miniforge3/envs/immerdink}"
[ -d "$env_dir/bin" ] && export PATH="$env_dir/bin:$PATH"
out="${DECISION_OUT:-$root/build/decision-ident}"
jobs="${DECISION_JOBS:-4}"
rm -rf "$out/base-src"
mkdir -p "$out/base-src"
git -C "$root" archive "$base_ref" | tar -x -C "$out/base-src"
echo "base $(git -C "$root" rev-parse --short "$base_ref") ($base_ref), head $(git -C "$root" rev-parse --short HEAD) + working tree"

build() {  # <source dir> <build dir> <tag>
  local src="$1" bld="$2" tag="$3"
  cmake -S "$src" -B "$bld" -DIMMERDINK_HOST_ONLY=ON -DIMMERDINK_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release > "$bld.configure.log" 2>&1 \
    || { echo "configure $tag failed: $bld.configure.log"; exit 1; }
  nice -n 10 cmake --build "$bld" --target immerdink_host -j "$jobs" > "$bld.build.log" 2>&1 \
    || { echo "build $tag failed: $bld.build.log"; exit 1; }
  local gen="$bld/generated/include"
  [ -d "$gen" ] || gen="$src/include"
  nice -n 10 g++ -std=c++20 -O1 -I"$gen" -I"$src/include" -I"$src/src" -I"$src/src/host" "$root/tests/decision_dump.cpp" \
    -L"$bld" -limmerdink_host -Wl,-rpath,"$bld" -o "$bld/decision_dump"
  "$bld/decision_dump" > "$out/$tag.txt" || { echo "decision_dump ($tag) failed: no verdict"; exit 2; }
  echo "$tag: $(wc -l < "$out/$tag.txt") lines"
}
build "$out/base-src" "$out/base-build" base
build "$root" "$out/head-build" head
if diff -u "$out/base.txt" "$out/head.txt" > "$out/diff.txt"; then
  echo "decisions: IDENTICAL"
else
  echo "decisions: DIFFERENT ($(grep -c '^[-+][^-+]' "$out/diff.txt") changed lines; $out/diff.txt)"
  head -60 "$out/diff.txt"
  exit 1
fi
