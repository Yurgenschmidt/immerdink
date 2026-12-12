#!/usr/bin/env python3
"""Run-kit dependency check (issue 109, tools/build_kit.sh): can every binary of a staged kit start on a host that has only
the NVIDIA driver? Runs on the build machine (needs binutils' readelf), before the tarball is made.

    kit_deps.py STAGE-DIR        prints JSON; exit 1 when a check fails

For every ELF file under STAGE/builds and STAGE/lib:
  - each NEEDED library must be in the kit (STAGE/lib, or a shared library of the same build) or on the host list below;
    for the bench-base build, cuBLAS / cuBLASLt / cuTENSOR are allowed and reported as that build's host requirements;
  - every RPATH / RUNPATH entry must be $ORIGIN-relative: an absolute one is a path of the build machine (its build tree or
    conda env), which on the build machine itself would hide a library missing from the kit;
  - the highest GLIBC symbol version is reported as glibc_min (the oldest host glibc that can run the kit); above
    KIT_GLIBC_MAX (default 2.28, the build env's sysroot) it is an error: the kit was built with the wrong env.
"""
import json
import os
import re
import subprocess
import sys

HOST = {"libc.so.6", "libm.so.6", "libdl.so.2", "librt.so.1", "libpthread.so.0", "ld-linux-x86-64.so.2", "libcuda.so.1",
        "libnvidia-ml.so.1"}
OPTIONAL = {"bench-base": {"libcublas.so.13", "libcublasLt.so.13", "libcutensor.so.2"}}


def is_elf(path):
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"\x7fELF"
    except OSError:
        return False


def dynamic(path):
    out = subprocess.run(["readelf", "-dW", path], capture_output=True, text=True).stdout
    needed = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", out)
    rpath = []
    for m in re.findall(r"\((?:RPATH|RUNPATH)\)\s+Library r(?:un)?path: \[([^\]]*)\]", out):
        rpath += [p for p in m.split(":") if p]
    return needed, rpath


def glibc_versions(path):
    out = subprocess.run(["readelf", "-VW", path], capture_output=True, text=True).stdout
    return set(re.findall(r"Name: (GLIBC_[0-9.]+)", out)), set(re.findall(r"Name: (GLIBCXX_[0-9.]+)", out))


def vkey(v):
    return tuple(int(x) for x in v.split("_", 1)[1].split("."))


def check(stage, build_roots=()):
    errors, optional, files = [], {}, 0
    glibc, glibcxx = set(), set()
    kit_lib = set(os.listdir(os.path.join(stage, "lib"))) if os.path.isdir(os.path.join(stage, "lib")) else set()
    groups = [("lib", os.path.join(stage, "lib"))]
    bdir = os.path.join(stage, "builds")
    if os.path.isdir(bdir):
        groups += [(b, os.path.join(bdir, b)) for b in sorted(os.listdir(bdir))]
    for name, top in groups:
        elves = [os.path.join(d, f) for d, _, fs in os.walk(top) for f in fs if is_elf(os.path.join(d, f))]
        own = {os.path.basename(p) for p in elves if ".so" in os.path.basename(p)}
        for p in elves:
            files += 1
            rel = os.path.relpath(p, stage)
            needed, rpath = dynamic(p)
            g, gx = glibc_versions(p)
            glibc |= g
            glibcxx |= gx
            for lib in needed:
                if lib in kit_lib or lib in own or lib in HOST:
                    continue
                if lib in OPTIONAL.get(name, ()):
                    optional.setdefault(name, set()).add(lib)
                    continue
                errors.append(f"{rel}: needs {lib}, which is neither in the kit nor on the host list")
            for r in rpath:
                if not r.startswith("$ORIGIN"):
                    where = " (the build tree)" if any(r == b or r.startswith(b.rstrip("/") + "/") for b in build_roots) else ""
                    errors.append(f"{rel}: RPATH {r} is an absolute path of the build machine{where}")
    have_cxx = set()
    if "libstdc++.so.6" in kit_lib:
        out = subprocess.run(["readelf", "-VW", os.path.join(stage, "lib", "libstdc++.so.6")], capture_output=True, text=True).stdout
        have_cxx = set(re.findall(r"Name: (GLIBCXX_[0-9.]+)", out))
    gmax = os.environ.get("KIT_GLIBC_MAX", "2.28")
    if glibc and vkey(max(glibc, key=vkey)) > vkey("GLIBC_" + gmax):
        worst = max(glibc, key=vkey)
        errors.append(f"needs {worst}, above KIT_GLIBC_MAX {gmax}: build with the glibc 2.28 sysroot env (immerdink-kit)")
    missing_cxx = sorted(v for v in glibcxx if have_cxx and v not in have_cxx)
    if missing_cxx:
        errors.append(f"the kit's libstdc++ lacks {missing_cxx}")
    return {
        "elf_files": files,
        "glibc_min": max(glibc, key=vkey).split("_", 1)[1] if glibc else None,
        "glibcxx_max": max(glibcxx, key=vkey).split("_", 1)[1] if glibcxx else None,
        "host_libraries": sorted(HOST),
        "optional_host_libraries": {k: sorted(v) for k, v in optional.items()},
        "errors": errors,
    }


def main(argv):
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    stage = argv[1]
    roots = []
    kj = os.path.join(stage, "kit.json")
    if os.path.exists(kj):
        roots = [json.load(open(kj))["paths"]["builds"]]
    roots += argv[2:]
    r = check(stage, roots)
    print(json.dumps(r, indent=1))
    return 1 if r["errors"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
