#!/usr/bin/env python3
"""Gate G2, the architecture gate: CPU only, no GPU. Compiles every library source for the target architectures, records
what ptxas says (registers, stack, spills) and which tensor-core instructions the SASS holds, and compares it with a
committed table. A change must be intended: it shows up here, offline, before a cluster run depends on it.

    archgate.py check  --build-dir DIR [--archs sm_89,sm_90a,sm_100a,sm_120a] [--table FILE] [--jobs 3]
    archgate.py update --build-dir DIR [...]        rewrite the table (after an intended change)
    archgate.py facts                               the toolchain facts the design relies on (wgmma needs sm_90a,
                                                    tcgen05 kind::i8 needs sm_100a: issue 109)

DIR is a configured immerdink build directory (its compile_commands.json supplies the exact flags of each source). Each
source is re-compiled with only the target architecture swapped (-cubin, -Xptxas -v). Checks against the table: a kernel's
registers / stack / spills (a spill that the table does not have is an error), the set of kernels, the count of each
tensor-core instruction family in the SASS; plus the table's rules: instruction families a (source, architecture) must
contain or must not contain (for example wgmma instructions only in sm_90a code, none in sm_89 or sm_120a code).
Compile time is a few seconds per source (measured 2.2 s for the heaviest K4 instantiation on sm_90a).
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DEFAULT_TABLE = os.path.join(HERE, "arch_table.json")
DEFAULT_ARCHS = ("sm_89", "sm_90a", "sm_100a", "sm_120a")
# Issue 109: the Blackwell datacenter (sm_100a) tcgen05 families (UTC*MMA = tcgen05.mma; LDTM / STTM = tcgen05.ld / st of tensor
# memory) and BPT, the trap: CUTLASS compiles an MMA atom that the target lacks into BPT.TRAP without a diagnostic (the S8 tcgen05
# atom for sm_103a / sm_100f), so a trap in library code is an error on every architecture, with two reviewed exceptions
# (below): trap_stubs, kernels that are never launched on that architecture, and trap_baseline: every CUTLASS sm100 GEMM kernel has
# exactly 2 traps of its own, at the tensor-memory dealloc ownership check
# (plan-v2 Step 0b), so a tcgen05 K4 source must hold exactly that many traps AND a UTCIMMA (a missing atom compiles to a trap and
# no UTCIMMA, which this still catches).
FAMILIES = ("IMMA", "HMMA", "HGMMA", "IGMMA", "QGMMA", "UTMALDG", "UTMASTG", "UTMACMDFLUSH", "SYNCS", "LDGSTS", "LDSM",
            "UTCIMMA", "UTCHMMA", "UTCQMMA", "UTCOMMA", "LDTM", "STTM", "BPT")
# The mangled name of a kernel in an anonymous namespace carries a per-translation-unit hash (_GLOBAL__N__<8 hex>_<len><file>_<8 hex>)
# that changes between builds; the table keys on the name with that hash removed (issue 109: the committed table had gone stale on it).
ANON_RE = re.compile(r"_GLOBAL__N__[0-9a-f]{8}_\d+\w*?_[0-9a-f]{8}")


def kernel_key(mangled):
    return ANON_RE.sub("_GLOBAL__N_", mangled)


SASS_RE = re.compile(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)")


# Sources of the architecture-specific object libraries (CMakeLists.txt: imd_k4_hopper is built as 90a-real only), compiled here
# only for their own architecture: on any other one they are never built, and compiling them there gives trap stubs (issue 109).
OBJECT_ARCHS = {"src/k4/hopper/": ("sm_90a",), "src/k4/sm100/": ("sm_100a",)}


def built_for(rel, arch):
    for prefix, archs in OBJECT_ARCHS.items():
        if rel.startswith(prefix):
            return arch in archs
    return True


def gencode(arch):
    n = arch[3:]
    return f"--generate-code=arch=compute_{n},code=sm_{n}"


def sources(build_dir):
    """{relative source path: compile command words} for the .cu / .cpp files of the library target in compile_commands.json."""
    cc = json.load(open(os.path.join(build_dir, "compile_commands.json")))
    out = {}
    src_root = os.path.join(ROOT, "src") + os.sep
    for e in cc:
        f = os.path.realpath(e["file"])
        if f.startswith(src_root) and f.endswith(".cu") and "/src/host/" not in f:
            out[os.path.relpath(f, ROOT)] = (shlex.split(e["command"]), e.get("directory", build_dir))
    # the INT8 ceiling bench is a bench target, which compile_commands.json does not list: take the flags of a library source
    # (same toolchain, includes and CUTLASS), with C++20 and the ceiling source swapped in
    ceiling = os.path.join(ROOT, "bench", "ceiling", "int8_ceiling.cu")
    base = out.get("src/contract.cu")
    if base and os.path.exists(ceiling):
        words = []
        it = iter(base[0])
        for x in it:
            if x in ("-Dimmerdink_EXPORTS", "-DIMMERDINK_PROFILE=1"):
                continue
            words.append("-std=c++20" if x == "-std=c++17" else x)
        words[words.index("-c") + 1] = ceiling
        words += ["--expt-relaxed-constexpr"] if "--expt-relaxed-constexpr" not in words else []
        out["bench/ceiling/int8_ceiling.cu"] = (words, base[1])
    return out


def compile_one(rel, words_dir, arch, tmp, nvcc_wrap):
    words, cwd = words_dir
    out, i = [], 0
    cubin = os.path.join(tmp, f"{rel.replace('/', '_')}.{arch}.cubin")
    while i < len(words):
        x = words[i]
        if x == "-DIMD_CEIL_HOPPER":
            pass                                   # re-added below for sm_90a only (wgmma exists nowhere else)
        elif x.startswith("--generate-code="):
            out.append(gencode(arch))
            if rel.startswith("bench/ceiling/") and arch == "sm_90a":
                out.append("-DIMD_CEIL_HOPPER")
        elif x == "-c":
            out.append("-cubin")
        elif x == "-o":
            out += ["-o", cubin, "-Xptxas", "-v"]
            i += 1
        elif x.startswith("-Werror"):
            pass
        else:
            out.append(x)
        i += 1
    r = subprocess.run(nvcc_wrap + out, capture_output=True, text=True, cwd=cwd)
    if r.returncode != 0:
        return rel, arch, None, r.stderr[-1500:]
    kernels, cur = {}, None
    for line in r.stderr.splitlines():
        m = re.search(r"Compiling entry function '([^']+)' for", line)
        if m:
            cur = kernel_key(m.group(1))
            kernels[cur] = {}
            continue
        if cur is None:
            continue
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m:
            kernels[cur].update(stack=int(m.group(1)), spill_st=int(m.group(2)), spill_ld=int(m.group(3)))
        m = re.search(r"Used (\d+) registers", line)
        if m:
            kernels[cur]["regs"] = int(m.group(1))
        m = re.search(r"(\d+) bytes smem", line)
        if m:
            kernels[cur]["smem"] = int(m.group(1))
    sass = subprocess.run(["cuobjdump", "-sass", cubin], capture_output=True, text=True)
    counts = {k: 0 for k in FAMILIES}
    for line in sass.stdout.splitlines():
        m = SASS_RE.search(line)
        if m and m.group(1) in counts:
            counts[m.group(1)] += 1
    os.remove(cubin)
    return rel, arch, {"kernels": dict(sorted(kernels.items())), "sass": {k: v for k, v in counts.items() if v}}, None


def collect(build_dir, archs, jobs):
    srcs = sources(build_dir)
    if not srcs:
        raise SystemExit(f"no library sources in {build_dir}/compile_commands.json")
    nvcc_wrap = ["nice", "-n", "19"]
    memcap = os.path.join(ROOT, "tools", "memcap.sh")
    if os.path.exists(memcap):
        nvcc_wrap.append(memcap)
    table, errors = {a: {} for a in archs}, []
    with tempfile.TemporaryDirectory() as tmp, cf.ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(compile_one, rel, wd, a, tmp, nvcc_wrap) for rel, wd in sorted(srcs.items()) for a in archs
                if built_for(rel, a)]
        for f in futs:
            rel, arch, data, err = f.result()
            if err:
                errors.append(f"{rel} for {arch}: {err}")
            else:
                table[arch][rel] = data
    return table, errors


DEFAULT_RULES = {
    # family -> {arch -> [source globs that must / must not contain it]}; extended when a wgmma source exists
    "must_contain": {"sm_89": {"src/k4/k4_cfg0.cu": ["IMMA"], "bench/ceiling/int8_ceiling.cu": ["IMMA"]},
                     "sm_90a": {"src/k4/k4_cfg0.cu": ["IMMA"], "bench/ceiling/int8_ceiling.cu": ["IGMMA", "UTMALDG", "IMMA"]},
                     "sm_100a": {"src/k4/k4_cfg0.cu": ["IMMA"], "bench/ceiling/int8_ceiling.cu": ["IMMA"]},
                     "sm_120a": {"src/k4/k4_cfg0.cu": ["IMMA"], "bench/ceiling/int8_ceiling.cu": ["IMMA"]}},
    "must_not_contain": {"sm_89": ["HGMMA", "IGMMA", "QGMMA", "UTMALDG", "UTCIMMA", "LDTM", "BPT"],
                         "sm_90a": ["UTCIMMA", "LDTM", "BPT"],
                         "sm_100a": ["HGMMA", "IGMMA", "QGMMA", "BPT"],
                         "sm_120a": ["HGMMA", "IGMMA", "QGMMA", "UTCIMMA", "LDTM", "BPT"]},
    # arch -> {source prefix: exact BPT count per source}; such a source must also contain UTCIMMA. One kernel per source: a
    # source with a second tcgen05 kernel needs a reviewed baseline of its own.
    "trap_baseline": {"sm_100a": {"src/k4/sm100/": 2}},
    # arch -> sources that are built for every architecture but launched only on a Hopper: on sm_89 CUTLASS's Sm90 FP64 atoms are
    # traps, and hwgemm.cu's sm90_here() (compute capability 9.x and sm_90 code) keeps every launch away from them.
    "trap_stubs": {"sm_89": ["src/hwgemm/hw_sm90.cu", "src/hwgemm/hw_own_sm90.cu"]},
}


def trap_baseline(rules, arch, rel):
    """The reviewed BPT count of (arch, source), or None when traps are not allowed there."""
    for prefix, n in rules.get("trap_baseline", {}).get(arch, {}).items():
        if rel.startswith(prefix):
            return n
    return None


def compare(new, old, rules):
    """List of differences between a fresh table and the committed one (empty = identical and rules hold)."""
    diffs = []
    for arch, files in new.items():
        for rel, d in files.items():
            o = old.get("table", {}).get(arch, {}).get(rel)
            if o is None:
                diffs.append(f"{arch} {rel}: not in the committed table")
                continue
            for k, v in d["kernels"].items():
                ok = o["kernels"].get(k)
                short = k if len(k) < 90 else k[:60] + "..." + k[-25:]
                if ok is None:
                    diffs.append(f"{arch} {rel}: new kernel {short}")
                    continue
                if v.get("spill_st", 0) or v.get("spill_ld", 0) or v.get("stack", 0):
                    if (v.get("spill_st", 0), v.get("spill_ld", 0), v.get("stack", 0)) != \
                            (ok.get("spill_st", 0), ok.get("spill_ld", 0), ok.get("stack", 0)):
                        diffs.append(f"{arch} {rel}: {short} SPILLS/stack {v.get('stack', 0)}/{v.get('spill_st', 0)}/{v.get('spill_ld', 0)} "
                                     f"(table {ok.get('stack', 0)}/{ok.get('spill_st', 0)}/{ok.get('spill_ld', 0)})")
                if v != ok and not any("SPILLS" in x and short in x for x in diffs):
                    diffs.append(f"{arch} {rel}: {short} changed: {ok} -> {v}")
            for k in o["kernels"]:
                if k not in d["kernels"]:
                    diffs.append(f"{arch} {rel}: kernel gone: {k[:80]}")
            if d["sass"] != o["sass"]:
                diffs.append(f"{arch} {rel}: SASS instruction families changed: {o['sass']} -> {d['sass']}")
    for arch, per in rules.get("must_contain", {}).items():
        for rel, fams in per.items():
            got = new.get(arch, {}).get(rel)
            for fam in fams:
                if got is not None and not got["sass"].get(fam):
                    diffs.append(f"rule: {arch} {rel} must contain {fam} instructions")
    for arch, fams in rules.get("must_not_contain", {}).items():
        for rel, d in new.get(arch, {}).items():
            base = trap_baseline(rules, arch, rel)
            for fam in fams:
                if fam == "BPT" and (base is not None or rel in rules.get("trap_stubs", {}).get(arch, [])):
                    continue
                if d["sass"].get(fam):
                    diffs.append(f"rule: {arch} {rel} must not contain {fam} instructions")
    for arch, files in new.items():
        for rel, d in files.items():
            base = trap_baseline(rules, arch, rel)
            if base is None:
                continue
            if d["sass"].get("BPT", 0) != base:
                diffs.append(f"rule: {arch} {rel} must contain exactly {base} BPT (the reviewed CUTLASS sm100 baseline), "
                             f"has {d['sass'].get('BPT', 0)}")
            if not d["sass"].get("UTCIMMA"):
                diffs.append(f"rule: {arch} {rel} must contain UTCIMMA (its traps are allowed only beside a tcgen05 MMA)")
    return diffs


# Issue 109: one tcgen05.mma kind::i8 (INT8 x INT8 -> INT32 in tensor memory). PTX ISA: kind::i8 is an sm_100a / sm_101a / sm_110a
# feature, in neither the family target sm_100f nor the B300's sm_103a; sm_120a has no tcgen05 at all. Our own probe; nothing runs.
TC05_I8 = (
    'extern "C" __global__ void k(unsigned long long da, unsigned long long db, unsigned idesc, unsigned* o) {\n'
    '  __shared__ unsigned t;\n'
    '  if (threadIdx.x < 32) asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;"\n'
    '                                     :: "r"((unsigned)__cvta_generic_to_shared(&t)));\n'
    '  __syncthreads();\n'
    '  if (threadIdx.x == 0) asm volatile("{ .reg .pred p; setp.ne.b32 p, %3, 0;\\n"\n'
    '                                     "tcgen05.mma.cta_group::1.kind::i8 [%0], %1, %2, %3, p; }"\n'
    '                                     :: "r"(t), "l"(da), "l"(db), "r"(idesc));\n'
    '  __syncthreads();\n'
    '  if (threadIdx.x < 32) { asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");\n'
    '                          asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;" :: "r"(t)); }\n'
    '  o[threadIdx.x] = t;\n'
    '}\n')
FACTS = (
    ("wgmma.fence", 'extern "C" __global__ void k(int* o) { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); o[threadIdx.x] = 1; }\n',
     {"sm_89": False, "sm_90": False, "sm_90a": True, "sm_100a": False, "sm_120": False, "sm_120a": False}),
    ("tcgen05.mma kind::i8", TC05_I8,
     {"sm_90a": False, "sm_100": False, "sm_100a": True, "sm_100f": False, "sm_103a": False, "sm_120a": False}),
)


def facts():
    """Toolchain facts the design relies on, checked by assembling a small kernel per target. Returns (ok, lines)."""
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return False, ["no nvcc on PATH"]
    lines, ok = [], True
    with tempfile.TemporaryDirectory() as tmp:
        for name, text, expect in FACTS:
            src = os.path.join(tmp, "w.cu")
            with open(src, "w") as f:
                f.write(text)
            for arch, want in expect.items():
                r = subprocess.run([nvcc, "-cubin", f"-arch={arch}", "-o", os.path.join(tmp, "w.cubin"), src], capture_output=True, text=True)
                got = r.returncode == 0
                lines.append(f"{name} assembles for {arch}: {got} (expected {want})" + ("" if got == want else "   <-- DIFFERENT"))
                ok &= got == want
    return ok, lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["check", "update", "facts"])
    p.add_argument("--build-dir")
    p.add_argument("--archs", default=",".join(DEFAULT_ARCHS))
    p.add_argument("--table", default=DEFAULT_TABLE)
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args(argv)
    if a.cmd == "facts":
        ok, lines = facts()
        print("\n".join(lines))
        return 0 if ok else 1
    if not a.build_dir:
        p.error("--build-dir is required")
    archs = a.archs.split(",")
    new, errors = collect(os.path.abspath(a.build_dir), archs, a.jobs)
    for e in errors:
        print("COMPILE ERROR", e, file=sys.stderr)
    if errors:
        return 1
    if a.cmd == "update":
        old = json.load(open(a.table)) if os.path.exists(a.table) else {}
        old_table = old.get("table", {})
        old_table.update(new)
        out = {"note": "Written by archgate.py update (nvcc/ptxas as in the env of the day). Compare: archgate.py check.",
               "rules": old.get("rules", DEFAULT_RULES), "table": old_table}
        with open(a.table, "w") as f:
            json.dump(out, f, indent=1, sort_keys=True)
            f.write("\n")
        print(f"wrote {a.table}: {sum(len(v) for v in new.values())} (arch, source) entries")
        return 0
    old = json.load(open(a.table))
    diffs = compare(new, old, old.get("rules", DEFAULT_RULES))
    for d in diffs:
        print("DIFF", d)
    print(f"G2 architecture gate: {len(diffs)} difference(s) from {os.path.relpath(a.table, ROOT)} for {', '.join(archs)}")
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
