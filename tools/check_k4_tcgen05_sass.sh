#!/usr/bin/env bash
# Machine-code gate of the B200 tcgen05 K4 backend in a built libimmerdink.so (issue 109, Step 5; design-k4-v0.md §4). Nothing runs:
# the sm_100a image runs on compute capability 10.0 only. Our own objects only (no vendor binary is disassembled). Per tcgen05 K4
# kernel of the library's sm_100a image:
#   - UTCIMMA (tcgen05.mma) count = 4 per 128-byte K step (the k32 instruction), so a trap that replaced an MMA shows as a deficit;
#   - LDTM (tcgen05.ld) present: one per 32-column chunk of the epilogue (8 for the 256-column tile);
#   - no IMMA / HMMA / IGMMA / HGMMA (no other tensor-core path), no local memory (LDL / STL: spills);
#   - BPT.TRAP count = the reviewed baseline (2: CUTLASS's unreachable-path traps of the sm100 kernel);
#   - structure: the innermost loop that holds the UTCIMMA holds no LDTM, and the innermost loop that holds the LDTM holds no UTCIMMA
#     (the static form of "the epilogue warps and the MMA warp are separate loops, so the epilogue can overlap the k-loop").
#   tools/check_k4_tcgen05_sass.sh build/libimmerdink.so
# env: IMMERDINK_ENV (conda env with cuobjdump).
set -uo pipefail
lib="${1:-}"
[ -f "$lib" ] || { echo "usage: $0 libimmerdink.so" >&2; exit 2; }
env_dir="${IMMERDINK_ENV:-$HOME/miniforge3/envs/immerdink}"
[ -x "$env_dir/bin/cuobjdump" ] && export PATH="$env_dir/bin:$PATH"
command -v cuobjdump >/dev/null || { echo "no cuobjdump (set IMMERDINK_ENV)" >&2; exit 2; }
sass="$(mktemp)"
trap 'rm -f "$sass"' EXIT
if ! cuobjdump -sass -arch sm_100a "$lib" > "$sass" 2>/dev/null || ! grep -q 'Function :' "$sass"; then
  echo "FAIL  $lib has no sm_100a image (built without IMMERDINK_K4_TCGEN05)"
  exit 1
fi
python3 - "$sass" <<'PY'
import re, sys
MMA_PER_KSTEP, CHUNKS, TRAPS = 4, 8, 2
funcs, cur = {}, None
for line in open(sys.argv[1]):
    m = re.match(r"\s+Function : (\S+)", line)
    if m:
        cur = m.group(1); funcs[cur] = []; continue
    m = re.match(r"\s+/\*([0-9a-f]{4,})\*/\s+(\S.*?)\s*;", line)
    if m and cur:
        funcs[cur].append((int(m.group(1), 16), m.group(2)))
def has(t, op): return re.search(r"(^|\s)" + op + r"(\.|\s|$)", t) is not None
def innermost(ins, op):
    best = None
    for a, t in ins:
        m = re.match(r"(?:@!?U?P\w+\s+)?BRA\s+(?:\S+,\s*)?0x([0-9a-f]+)", t)
        if not m: continue
        tgt = int(m.group(1), 16)
        if tgt >= a: continue
        body = [x for x in ins if tgt <= x[0] <= a]
        if any(has(x[1], op) for x in body) and (best is None or len(body) < len(best)): best = body
    return best or []
fail, n = 0, 0
for name, ins in funcs.items():
    cnt = lambda op: sum(1 for _, t in ins if has(t, op))
    mma = cnt("UTCIMMA")
    if mma == 0: continue
    n += 1
    ldtm, trap = cnt("LDTM"), cnt("BPT.TRAP")
    other = sum(cnt(o) for o in ("IMMA", "HMMA", "IGMMA", "HGMMA"))
    local = cnt("LDL") + cnt("STL")
    lm, le = innermost(ins, "UTCIMMA"), innermost(ins, "LDTM")
    bad = []
    if mma % MMA_PER_KSTEP: bad.append(f"UTCIMMA {mma} not a multiple of {MMA_PER_KSTEP}")
    if ldtm != CHUNKS: bad.append(f"LDTM {ldtm} != {CHUNKS}")
    if other: bad.append(f"{other} other tensor-core instructions")
    if local: bad.append(f"{local} local-memory instructions")
    if trap != TRAPS: bad.append(f"BPT.TRAP {trap} != baseline {TRAPS}")
    if not lm or any(has(t, "LDTM") for _, t in lm): bad.append("the UTCIMMA loop holds LDTM (or no loop)")
    if not le or any(has(t, "UTCIMMA") for _, t in le): bad.append("the LDTM loop holds UTCIMMA (or no loop)")
    fail |= bool(bad)
    print(f"{'ok' if not bad else 'FAIL':5} UTCIMMA {mma} (loop {len(lm)} instr.) LDTM {ldtm} (loop {len(le)} instr.) traps {trap} "
          f"{'; '.join(bad)}  {name[:70]}")
if n == 0:
    print("FAIL  no tcgen05 (UTCIMMA) kernel in the sm_100a image"); sys.exit(1)
if not fail: print(f"PASS  {n} tcgen05 K4 kernel(s): MMA count, TMEM loads, no other MMA path, no local memory, trap baseline, MMA and epilogue in separate loops")
sys.exit(1 if fail else 0)
PY
