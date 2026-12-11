#!/usr/bin/env python3
"""Preflight: what this GPU session can be trusted to measure, decided before any experiment runs (issue 109, Step 6).

    preflight.py --out DIR [--build BUILD]          writes DIR/preflight.json; exit 0 = go, 5 = stop

The runner calls it (manifest key `preflight_argv`) at the start and at every resume. It gathers facts (compute
capability, SM count, driver and toolkit versions, MIG, other processes on the GPU, ECC and retired pages, the profiling
permission) and turns them into *capabilities*, names an experiment can list in `requires`:

  gpu         a CUDA context opens and a device memset completes (driver API; no libcudart needed)
  sm100       the device is compute capability 10.0 (B200 / GB200): the B200 branches of the kit apply
  tcgen05     sm100, a real device (not spoofed), no MIG: the tcgen05 K4 may be launched
  exclusive   no other process has a context on the GPU and MIG is off: timings are not shared with anyone
  clean       no uncorrected volatile ECC errors and no pending retired pages / remaps
  counters    ncu may read performance counters (RmProfilingAdminOnly is 0, or we are root)

A missing capability skips the experiments that need it, with the reason in COMPLETE.json; only a GPU that cannot be
used at all (no context) stops the run. The facts and the decision are separate functions, so the rules are tested
with recorded facts (test_preflight.py) on any machine.

Rehearsal on another GPU: IMD_KIT_SPOOF_CC=10.0 makes the run look like a B200 for `sm100` (so the B200 manifest's
branches run), never for `tcgen05` (a spoofed device must not launch tcgen05 code). The library never reads it.
"""
import argparse
import ctypes
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

STOP = 5
CAPS = ("gpu", "sm100", "tcgen05", "exclusive", "clean", "counters")


def _run(argv, timeout=20):
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"error: {e}"


def _int(s):
    try:
        return int(str(s).strip())
    except ValueError:
        return None


def _toolkit_version(build):
    """The CUDA toolkit the build was compiled with, as the driver API encodes it (12.9 -> 12090). CMake writes it to
    CMakeFiles/<cmake version>/CMakeCUDACompiler.cmake (set(CMAKE_CUDA_COMPILER_VERSION "12.9.86")); older caches carry it too."""
    if not build:
        return None
    pat = re.compile(r'CMAKE_CUDA_COMPILER_VERSION(?::\w+=|\s+")(\d+)\.(\d+)')
    paths = sorted(glob.glob(os.path.join(build, "CMakeFiles", "*", "CMakeCUDACompiler.cmake"))) + [os.path.join(build, "CMakeCache.txt")]
    for path in paths:
        try:
            with open(path) as f:
                for line in f:
                    m = pat.search(line)
                    if m:
                        return int(m.group(1)) * 1000 + int(m.group(2)) * 10
        except OSError:
            continue
    return None


def gather(build=None):
    """Facts about device 0 of CUDA_VISIBLE_DEVICES. Every lookup that fails leaves None and a note in `errors`."""
    f = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "errors": [], "is_root": os.geteuid() == 0,
         "toolkit_version": _toolkit_version(build), "spoof_cc": os.environ.get("IMD_KIT_SPOOF_CC")}
    # The driver API only (libcuda.so.1 comes with every NVIDIA driver): the kit's binaries link cudart statically, so a host
    # need not have libcudart on its library path (found on the 4090 rehearsal, 2026-12-11).
    f["context"] = False
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError as e:
        f["driver_version"] = None
        f["errors"].append(f"libcuda: {e}")
        cuda = None
    if cuda is not None:
        v = ctypes.c_int(0)
        f["driver_version"] = v.value if cuda.cuDriverGetVersion(ctypes.byref(v)) == 0 else None
        rc = cuda.cuInit(0)
        dev = ctypes.c_int(0)
        if rc == 0:
            rc = cuda.cuDeviceGet(ctypes.byref(dev), 0)
        if rc != 0:
            f["errors"].append(f"cuInit / cuDeviceGet: CUresult {rc}")
        else:
            def attr(a):
                x = ctypes.c_int(-1)
                return x.value if cuda.cuDeviceGetAttribute(ctypes.byref(x), a, dev) == 0 else None
            f["cc"] = (attr(75), attr(76))
            f["sms"] = attr(16)
            ctx = ctypes.c_void_p()
            rc = cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev)
            if rc == 0:
                rc = cuda.cuCtxSetCurrent(ctx)
                p = ctypes.c_uint64(0)
                if rc == 0:
                    rc = cuda.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(1 << 20))
                if rc == 0:
                    rc = cuda.cuMemsetD8_v2(p, ctypes.c_ubyte(0), ctypes.c_size_t(1 << 20)) or cuda.cuCtxSynchronize()
                    cuda.cuMemFree_v2(p)
                cuda.cuDevicePrimaryCtxRelease_v2(dev)
            f["context"] = rc == 0
            if rc:
                f["errors"].append(f"device touch failed: CUresult {rc}")
    if shutil.which("nvidia-smi"):
        cv = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
        sel = [f"--id={cv}"] if cv.strip() else ["--id=0"]
        q = "name,uuid,mig.mode.current,ecc.errors.uncorrected.volatile.total,retired_pages.pending,clocks.max.sm,power.limit"
        rc, out = _run(["nvidia-smi", *sel, f"--query-gpu={q}", "--format=csv,noheader,nounits"])
        row = [x.strip() for x in out.splitlines()[0].split(",")] if rc == 0 and out else []
        f["smi"] = dict(zip(q.split(","), row)) if len(row) == len(q.split(",")) else {"error": out}
        rc, out = _run(["nvidia-smi", *sel, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
        f["compute_apps"] = [l.strip() for l in out.splitlines() if l.strip()] if rc == 0 else None
        rc, out = _run(["nvidia-smi", *sel, "-q", "-d", "ROW_REMAPPER"])
        f["remap_pending"] = bool(re.search(r"Pending\s*:\s*Yes", out)) if rc == 0 else None
    else:
        f["smi"], f["compute_apps"], f["remap_pending"] = {"error": "no nvidia-smi"}, None, None
    try:
        with open("/proc/driver/nvidia/params") as fh:
            m = re.search(r"RmProfilingAdminOnly:\s*(\d+)", fh.read())
            f["profiling_admin_only"] = int(m.group(1)) if m else None
    except OSError:
        f["profiling_admin_only"] = None
    return f


def decide(f, own_pid=None):
    """Capabilities and notes from the facts. Pure: the tests call it with recorded facts."""
    caps, notes, stop = [], [], None
    own_pid = os.getpid() if own_pid is None else own_pid
    if not f.get("context"):
        stop = "no usable CUDA context: " + "; ".join(f.get("errors", [])) if f.get("errors") else "no usable CUDA context"
        return {"capabilities": caps, "notes": notes, "stop": stop}
    caps.append("gpu")
    cc = tuple(f.get("cc") or (None, None))
    spoof = f.get("spoof_cc")
    if spoof:
        notes.append(f"compute capability spoofed to {spoof} (real {cc[0]}.{cc[1]}): sm100 granted for the rehearsal, tcgen05 never")
        if spoof.strip() == "10.0":
            caps.append("sm100")
    elif cc == (10, 0):
        caps.append("sm100")
    smi = f.get("smi") or {}
    mig = smi.get("mig.mode.current", "")
    mig_on = mig.strip().lower() == "enabled"
    if mig_on:
        notes.append("MIG is enabled: a MIG slice is not the whole GPU; no tcgen05 or timing rows")
    if cc == (10, 0) and not spoof and not mig_on:
        caps.append("tcgen05")
    apps = f.get("compute_apps")
    others = None
    if apps is not None:
        others = [a for a in apps if _int(a.split(",")[0]) != own_pid]
        if others:
            notes.append(f"{len(others)} other process(es) on the GPU: {others[:4]}")
    if apps is not None and not others and not mig_on:
        caps.append("exclusive")
    elif apps is None:
        notes.append("cannot list the GPU's processes (nvidia-smi): exclusive not granted")
    ecc = _int(smi.get("ecc.errors.uncorrected.volatile.total", ""))
    retired = smi.get("retired_pages.pending", "").strip().lower()
    dirty = (ecc is not None and ecc > 0) or retired == "yes" or f.get("remap_pending") is True
    if dirty:
        notes.append(f"memory errors: uncorrected volatile ECC {ecc}, retired pages pending {retired or '?'}, "
                     f"row remap pending {f.get('remap_pending')}")
    else:
        caps.append("clean")
    pa = f.get("profiling_admin_only")
    if f.get("is_root") or pa == 0:
        caps.append("counters")
    else:
        notes.append(f"performance counters need admin (RmProfilingAdminOnly {pa}): ncu rows are skipped")
    drv, tk = f.get("driver_version"), f.get("toolkit_version")
    if drv and tk and drv < tk:
        notes.append(f"driver supports CUDA {drv // 1000}.{drv % 1000 // 10}, the build is {tk // 1000}.{tk % 1000 // 10}: "
                     "it ran here (minor-version compatibility), but a failure later may be this")
    return {"capabilities": caps, "notes": notes, "stop": stop}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--build")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    facts = gather(a.build)
    res = decide(facts)
    rec = {**res, "facts": facts}
    tmp = os.path.join(a.out, ".preflight.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=list)
    os.replace(tmp, os.path.join(a.out, "preflight.json"))
    print(f"preflight: {' '.join(res['capabilities']) or '(none)'}" + (f"; STOP: {res['stop']}" if res["stop"] else ""))
    for n in res["notes"]:
        print(f"  note: {n}")
    return STOP if res["stop"] else 0


if __name__ == "__main__":
    sys.exit(main())
