#!/usr/bin/env python3
"""Run a kit build's tests without ctest (issue 109, the B200 run kit; tools/build_kit.sh).

A rented host has the NVIDIA driver, bash and python3, but usually no CMake, and the kit is unpacked at a different path
than where it was built. tools/build_kit.sh saves each test build's list as tests.json (ctest --show-only=json-v1); this
runs it with the build-time paths rewritten to the unpacked kit's:

    kit_tests.py --kit DIR --build tests-default --out results.jsonl [--gpu-only] [-R REGEX] [-E REGEX]
                 [--env NAME=VALUE ...] [--timeout-default SECONDS] [--list]

Rewrites (from kit.json "paths"): the source root to DIR/src, the build root to DIR/builds, the build-time python to this
python. A test whose command still needs the build-time cmake or compiler cannot run on the host: it is recorded as
skipped with that reason. --gpu-only drops the CPU-only tests (the cpu_only list of tools/test.sh, read from the kit's
source), which already ran on the build machine for the same commit.

Each test runs in its own process group with its ctest TIMEOUT (or --timeout-default), killed as a group on timeout. One
JSON line per test: name, status (passed / failed / timeout / skipped), rc, seconds, the log file. Exit 0 when nothing
failed or timed out, 1 otherwise, 2 on a usage error.
"""
import argparse
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time


def cpu_only_regex(src):
    """The cpu_only regular expression of tools/test.sh (one source of truth for which tests need no GPU)."""
    with open(os.path.join(src, "tools", "test.sh")) as f:
        for line in f:
            m = re.match(r"\s*cpu_only='([^']+)'", line)
            if m:
                return m.group(1)
    raise ValueError("no cpu_only= line in tools/test.sh")


def load(kit, build):
    with open(os.path.join(kit, "kit.json")) as f:
        meta = json.load(f)
    with open(os.path.join(kit, "builds", build, "tests.json")) as f:
        tests = json.load(f).get("tests", [])
    return meta, tests


def rewriter(meta, kit, python):
    """A function rewriting one string: build-time paths -> the unpacked kit's. Longest prefix first (the build root may sit
    inside the source root)."""
    p = meta["paths"]
    pairs = sorted([(p["python"], python), (p["builds"], os.path.join(kit, "builds")), (p["src"], os.path.join(kit, "src"))],
                   key=lambda kv: -len(kv[0]))

    def rw(s):
        for old, new in pairs:
            s = s.replace(old, new)
        return s
    return rw


def prepare(test, meta, kit, python, build, default_timeout):
    """One runnable test: command, environment, working directory, timeout; or a skip reason."""
    rw = rewriter(meta, kit, python)
    props = {p["name"]: p["value"] for p in test.get("properties", [])}
    cmd = [rw(c) for c in test.get("command") or []]
    if not cmd:
        return {"skip": "no command (a test the build disabled)"}
    if props.get("DISABLED"):
        return {"skip": "disabled"}
    for c in cmd:
        if meta["paths"].get("cmake") and c == meta["paths"]["cmake"]:
            return {"skip": "needs cmake, not on the host"}
    for i, c in enumerate(cmd[:-1]):   # python -m <module>: a module the host python lacks (pytest) is a skip, not a failure
        if c == "-m" and cmd[0] == python and importlib.util.find_spec(cmd[i + 1]) is None:
            return {"skip": f"needs the python module {cmd[i + 1]}, not on the host"}
    exe = cmd[0]
    if os.path.isabs(exe) and not os.path.exists(exe):
        return {"skip": f"{exe} is not in the kit"}
    env = {}
    for e in props.get("ENVIRONMENT", []) or []:
        k, _, v = e.partition("=")
        env[k] = rw(v)
    wd = rw(props.get("WORKING_DIRECTORY", os.path.join(kit, "builds", build)))
    timeout = float(props.get("TIMEOUT") or default_timeout)
    return {"cmd": cmd, "env": env, "cwd": wd, "timeout": timeout}


def run_one(prep, extra_env, log_path):
    env = dict(os.environ)
    env.update(prep["env"])
    env.update(extra_env)
    t0 = time.monotonic()
    with open(log_path, "w") as log:
        try:
            p = subprocess.Popen(prep["cmd"], cwd=prep["cwd"], env=env, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        except OSError as e:
            log.write(f"could not start: {e}\n")
            return "failed", None, time.monotonic() - t0
        try:
            rc = p.wait(timeout=prep["timeout"])
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
            return "timeout", None, time.monotonic() - t0
    return ("passed" if rc == 0 else "failed"), rc, time.monotonic() - t0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kit", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--out", help="JSON lines, one per test (required unless --list)")
    ap.add_argument("--gpu-only", action="store_true")
    ap.add_argument("-R", dest="include")
    ap.add_argument("-E", dest="exclude")
    ap.add_argument("--env", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--timeout-default", type=float, default=1500.0)
    ap.add_argument("--list", action="store_true", help="print what would run (and what is skipped), run nothing")
    a = ap.parse_args(argv)
    kit = os.path.abspath(a.kit)
    try:
        meta, tests = load(kit, a.build)
    except (OSError, ValueError, KeyError) as e:
        print(f"kit_tests: {e}", file=sys.stderr)
        return 2
    if not a.list and not a.out:
        print("kit_tests: --out is required", file=sys.stderr)
        return 2
    extra = {}
    for kv in a.env:
        k, sep, v = kv.partition("=")
        if not sep:
            print(f"kit_tests: --env {kv}: expected NAME=VALUE", file=sys.stderr)
            return 2
        extra[k] = v
    drop = re.compile(cpu_only_regex(os.path.join(kit, "src"))) if a.gpu_only else None
    inc = re.compile(a.include) if a.include else None
    exc = re.compile(a.exclude) if a.exclude else None
    chosen = [t for t in tests if not (drop and drop.search(t["name"])) and not (inc and not inc.search(t["name"]))
              and not (exc and exc.search(t["name"]))]
    logs = os.path.join(os.path.dirname(os.path.abspath(a.out)) if a.out else ".", f"kit_tests-{a.build}")
    bad = 0
    sink = open(a.out, "a") if a.out and not a.list else None
    try:
        for i, t in enumerate(chosen, 1):
            prep = prepare(t, meta, kit, sys.executable, a.build, a.timeout_default)
            if a.list:
                print(f"{t['name']}: " + (f"skip ({prep['skip']})" if "skip" in prep else " ".join(prep["cmd"])))
                continue
            rec = {"name": t["name"], "build": a.build}
            if "skip" in prep:
                rec.update(status="skipped", reason=prep["skip"])
            else:
                os.makedirs(logs, exist_ok=True)
                log_path = os.path.join(logs, re.sub(r"[^A-Za-z0-9_.-]", "_", t["name"]) + ".log")
                status, rc, secs = run_one(prep, extra, log_path)
                rec.update(status=status, rc=rc, seconds=round(secs, 3), log=log_path)
                bad += status in ("failed", "timeout")
            sink.write(json.dumps(rec) + "\n")
            sink.flush()
            print(f"[{i}/{len(chosen)}] {t['name']}: {rec['status']}" + (f" ({rec.get('reason')})" if "reason" in rec else ""),
                  flush=True)
    finally:
        if sink:
            sink.close()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
