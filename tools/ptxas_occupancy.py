#!/usr/bin/env python3
"""Static occupancy per kernel from `ptxas -v` output, one column per architecture (issue 109 step 3).

    nvcc ... -Xptxas -v -c src/contract.cu 2> ptxas.txt      (several --generate-code at once is fine)
    tools/ptxas_occupancy.py ptxas.txt [--threads 256] [--match REGEX] [--arch sm_90a --arch sm_100a ...]
    tools/ptxas_occupancy.py --selftest      (CPU only; ctest ptxas_occupancy_selftest)

What it answers: how many blocks of each kernel fit on one SM of each architecture, and what limits them (registers,
shared memory, threads or the block cap). That is the number to compare across architectures before any run.
What it cannot see: dynamic shared memory (ptxas reports static shared memory only; pass --dyn BYTES for kernels that
take more at launch), and whether the occupancy matters (a latency-bound kernel gains from it, an issue-bound one may not).

Limits per compute capability: CUDA C++ Programming Guide 13.x, section 5.1.3 "Features and Technical Specifications"
(resident blocks / threads per SM, shared memory per SM and per block, 64 K registers per SM, 255 per thread).
Two rules that table does not state, taken from the CUDA occupancy calculator's model and treated as assumptions:
registers are allocated per warp in units of 256, and every resident block reserves 1 KB of shared memory.
"""
import argparse
import collections
import re
import subprocess
import sys

# compute capability -> (max resident blocks, max resident threads, shared memory per SM in KB)
LIMITS = {
    "75": (16, 1024, 64), "80": (32, 2048, 164), "86": (16, 1536, 100), "87": (16, 1536, 164), "89": (24, 1536, 100),
    "90": (32, 2048, 228), "100": (32, 2048, 228), "103": (32, 2048, 228), "110": (24, 1536, 228), "120": (24, 1536, 100),
}
REGS_PER_SM = 65536
REG_UNIT = 256          # registers per warp allocation unit (assumption, see the docstring)
SMEM_RESERVED = 1024    # bytes reserved per resident block (assumption)


def cc_of(arch):
    m = re.fullmatch(r"sm_(\d+)[af]?", arch)
    if not m or m.group(1) not in LIMITS:
        sys.exit(f"unknown architecture {arch}: add it to LIMITS")
    return m.group(1)


def parse(lines):
    """-> list of dicts: name, arch, regs, smem (static bytes), stack, spill_st, spill_ld"""
    recs, cur = [], None
    for l in lines:
        m = re.search(r"Compiling entry function '(\S+)' for '(\w+)'", l)
        if m:
            cur = dict(name=m.group(1), arch=m.group(2), regs=0, smem=0, stack=0, spill_st=0, spill_ld=0)
            recs.append(cur)
            continue
        if cur is None:
            continue
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", l)
        if m:
            cur["stack"], cur["spill_st"], cur["spill_ld"] = map(int, m.groups())
        m = re.search(r"Used (\d+) registers", l)
        if m:
            cur["regs"] = int(m.group(1))
        m = re.search(r"(\d+) bytes smem", l)
        if m:
            cur["smem"] = int(m.group(1))
    return recs


def occupancy(arch, regs, smem, threads):
    """-> (blocks per SM, limiter)"""
    bmax, tmax, smem_kb = LIMITS[cc_of(arch)]
    warps = -(-threads // 32)
    per_warp = -(-max(regs, 1) * 32 // REG_UNIT) * REG_UNIT
    by = {
        "blocks": bmax,
        "threads": tmax // (warps * 32),
        "regs": (REGS_PER_SM // per_warp) // warps,
        "smem": (smem_kb * 1024) // (smem + SMEM_RESERVED) if smem else bmax,
    }
    lim = min(by, key=lambda k: (by[k], k != "regs"))
    return by[lim], lim


def demangle(names):
    try:
        out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True, check=True).stdout
        return out.splitlines()
    except (OSError, subprocess.CalledProcessError):
        return list(names)


def short(d):
    d = re.sub(r"^void ", "", d)
    d = re.sub(r"imd::(detail|kernels|hopper)::(\(anonymous namespace\)::)?", "", d)
    return re.sub(r"\(.*\)$", "", d)


def selftest():
    # hand-derived: 64 regs x 256 threads on sm_90a = 2048 regs per warp, 32 warps, 4 blocks; 126 regs = 4096 per warp,
    # 16 warps, 2 blocks; 80 regs = 2560, 25 warps, 3 blocks; sm_89 caps threads at 1536 (6 blocks of 256); 40000 B of
    # static shared memory on sm_89: 102400 / (40000 + 1024) = 2 blocks
    cases = [(("sm_90a", 64, 0, 256), (4, "regs")), (("sm_100a", 126, 0, 256), (2, "regs")), (("sm_100a", 80, 0, 256), (3, "regs")),
             (("sm_89", 32, 0, 256), (6, "threads")), (("sm_89", 32, 40000, 256), (2, "smem")), (("sm_100", 16, 0, 32), (32, "blocks"))]
    bad = [(c, occupancy(*c), w) for c, w in cases if occupancy(*c) != w]
    text = ["ptxas info    : Compiling entry function '_Z1kv' for 'sm_100a'",
            "ptxas info    : Function properties for _Z1kv", "    8 bytes stack frame, 12 bytes spill stores, 16 bytes spill loads",
            "ptxas info    : Used 80 registers, used 1 barriers, 2048 bytes smem, 896 bytes cmem[0]"]
    r = parse(text)
    want = [dict(name="_Z1kv", arch="sm_100a", regs=80, smem=2048, stack=8, spill_st=12, spill_ld=16)]
    if r != want:
        bad.append(("parse", r, want))
    for b in bad:
        print("FAIL", b)
    print("PASS" if not bad else "FAIL", f"ptxas_occupancy selftest: {len(cases)} occupancy cases, 1 parse case")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ptxas", nargs="?", help="ptxas -v output (stderr of nvcc -Xptxas -v)")
    ap.add_argument("--selftest", action="store_true", help="check the occupancy rule and the parser on hand-derived cases")
    ap.add_argument("--threads", type=int, default=256, help="threads per block (default 256, contract.cu's kThreads)")
    ap.add_argument("--dyn", type=int, default=0, help="dynamic shared memory per block in bytes, added to every kernel")
    ap.add_argument("--match", default="", help="only kernels whose printed name (namespaces and parameters dropped) matches this regex")
    ap.add_argument("--arch", action="append", help="architectures to show, in order (default: all in the file)")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if not a.ptxas:
        ap.error("the ptxas file is required")
    recs = parse(open(a.ptxas, errors="replace").read().splitlines())
    if not recs:
        sys.exit("no 'Compiling entry function' lines: was -Xptxas -v passed?")
    names = sorted({r["name"] for r in recs})
    dem = dict(zip(names, demangle(names)))
    archs = a.arch or list(collections.OrderedDict.fromkeys(r["arch"] for r in recs))
    table = collections.defaultdict(dict)
    for r in recs:
        if r["arch"] in archs and re.search(a.match, short(dem[r["name"]])):
            table[short(dem[r["name"]])][r["arch"]] = r
    print(f"threads per block {a.threads}, dynamic shared memory {a.dyn} B; cell = registers / blocks per SM (limiter)"
          " [spill store+load B]")
    print("| kernel | " + " | ".join(archs) + " |")
    print("|---|" + "---|" * len(archs))
    for k in sorted(table):
        cells = []
        for ar in archs:
            r = table[k].get(ar)
            if r is None:
                cells.append("-")
                continue
            b, lim = occupancy(ar, r["regs"], r["smem"] + a.dyn, a.threads)
            sp = r["spill_st"] + r["spill_ld"]
            cells.append(f"{r['regs']} / {b} ({lim})" + (f" [{sp}]" if sp else ""))
        print(f"| `{k}` | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
