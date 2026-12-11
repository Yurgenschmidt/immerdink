#!/usr/bin/env python3
"""Fit the IMD_HWGEMM classes of the performance model (issue 75, DESIGN §6i.5).

    python3 bench/hw_fit.py records.jsonl... --family 90 --peak-dram 3.35e12 --peak-fp64-tc 6.7e13 \\
        -o hw-h100.keys [--base table.calib --merge out.calib] [--lib libimmerdink_host.so]

IMD_HWGEMM runs a contraction as a native FP64 GEMM on the GPU's tensor cores. Its time model has
two kernel classes: hw_pack (copy an operand into a contiguous buffer) and hw_gemm. They share
nothing with the INT8 emulation classes, so they are fitted here alone, from a run of
bench/sweep_hw_calib.txt, without redoing the rest of a calibration (bench/perf_fit.py).

Output: the HW keys as calibration text (-o). --merge also writes --base with these keys; it
refuses a base table of another GPU, whose other classes would be wrong for this one.

Model (the features come from the C library, so no formula is repeated here):
    hw_pack: launch + sector + write + chain
    hw_gemm: launch + call + max(flop + wave + own, byte)
hw_gemm.call is fitted last, on what the timed call takes beyond its phases. Cases named hwv_* are
never fitted: they are the hold-out, reported separately. Standard library and numpy; no GPU.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "python")]
import perf_fit  # noqa: E402
from immerdink import host  # noqa: E402

GEMM, K0 = "HWGEMM gemm", "K0 vec"
BYTE, CALL = 3, 5               # hw_gemm slots: the DRAM arm, the per-call term
ARM = (1, 2, 4)                 # the compute arm: flop, wave, own
HOLDOUT = "hwv_"


def set_key(text, key, value):
    """The calibration text with `key = value`, replaced or appended."""
    line = f"{key} = {value}"
    new, n = re.subn(rf"(?m)^{re.escape(key)} = .*$", lambda _: line, text)
    return new if n else text.rstrip("\n") + f"\n{line}\n"


def device_table(base, rec, a, lib):
    """The base table's text describing the measured device: the features depend on its SM count
    and kernel occupancy. Another GPU's cache terms are switched off."""
    text = base.format()
    same = base.meta["gpu"] == rec["gpu"]
    for k, v in (("gpu", rec["gpu"]), ("sm_count", int(rec["sm_count"])), ("hw_family", a.family),
                 ("peak_fp64_tc_flops_per_s", repr(a.peak_fp64_tc)),
                 ("peak_dram_bytes_per_s", repr(a.peak_dram))):
        text = set_key(text, k, v)
    if not same:
        text = re.sub(r"(?m)^(warm\.\w+) = .*$", r"\1 = 0", text)
    return text, same


def slab_of(rec):
    m = re.search(r"\bkslab=(\d+)", rec.get("variant", ""))
    return int(m.group(1)) if m else 0


class Call:
    """One measured HWGEMM call: the library's features and the measured seconds."""

    def __init__(self, rec, cal, lib):
        self.rec, self.lib = rec, lib
        self.case = rec["case"]
        self.vec = "RESIDENT" if "vec=resident" in rec["variant"] else "GENERATE"
        self.pred = self.predict(cal)
        if self.pred.status != "SUCCESS" or self.pred.dispatch != "HWGEMM":
            raise ValueError(f"{self.case}: no HWGEMM prediction ({self.pred.status})")
        self.timed = float(rec["median_s"])
        self.meas = {k: v["ms"] * 1e-3 for k, v in rec["phases"].items() if v.get("ms")}
        # a renamed timing mark must not silently drop a phase from the fit
        missing = [p.name for p in self.pred.phases if p.name not in self.meas]
        if missing:
            raise ValueError(f"{self.case}: no measured time for {missing}; has {sorted(self.meas)}")

    def predict(self, cal, cache="REPEAT"):
        return host.predict(self.rec["spec"], perf_fit.parse_ext(self.rec["ext"]),
                            N=int(self.rec["N"]), mode="HWGEMM", vec_mode=self.vec,
                            k_slab=slab_of(self.rec), regime="BURST", cache=cache, calib=cal,
                            lib=self.lib)


def fit_gemm(X, t, peak_dram):
    """theta >= 0 of launch + max(flop + wave + own, byte), least squares of the relative error.
    For a fixed choice of the binding arm per row the model is linear: alternate between the
    choice and the NNLS, from several starting bandwidths, and keep the best. Returns (theta,
    rows bound by DRAM). Without any such row the DRAM rate is the datasheet's: an unmeasured
    arm must not predict zero."""
    def value(th):
        return th[0] * X[:, 0] + np.maximum(X[:, ARM] @ th[list(ARM)], th[BYTE] * X[:, BYTE])

    best = None
    for share in (None, 0.95, 0.85, 0.75, 0.6, 0.45):
        mem = np.zeros(len(t), bool) if share is None else X[:, BYTE] / (share * peak_dram) > 0.7 * t
        for _ in range(30):
            Y = np.zeros_like(X)
            Y[:, 0] = X[:, 0]
            Y[np.ix_(~mem, ARM)] = X[np.ix_(~mem, ARM)]
            Y[mem, BYTE] = X[mem, BYTE]
            th = perf_fit.nnls_relative(Y, t)
            if th[BYTE] == 0:
                th[BYTE] = 1.0 / peak_dram
            err = float(np.sum(((value(th) - t) / t) ** 2))
            if best is None or err < best[0] - 1e-15:
                best = (err, th)
            new = th[BYTE] * X[:, BYTE] > X[:, ARM] @ th[list(ARM)]
            if np.array_equal(new, mem):
                break
            mem = new
    th = best[1]
    return th, int(np.sum(th[BYTE] * X[:, BYTE] > X[:, ARM] @ th[list(ARM)]))


def fit(calls, text, names, peak_dram, lib):
    """The HW parameters {key: ns per unit}. Two passes: the second adds the cache saving of the
    repeated call (known once there is a fit) back, so the parameters are cold costs."""
    params, saving = {}, [dict() for _ in calls]
    for _ in range(2):
        rows = {"hw_pack": [], "hw_gemm": []}
        for c, sv in zip(calls, saving):
            for p in c.pred.phases:
                if p.cls in rows:
                    rows[p.cls].append((np.array(p.x), c.meas[p.name] + sv.get(p.name, 0.0)))
        if not rows["hw_gemm"]:
            sys.exit("no HWGEMM phases to fit")
        X, t = (np.array(v) for v in zip(*rows["hw_gemm"]))
        th, bound = fit_gemm(X, t, peak_dram)
        for j, n in enumerate(names["hw_gemm"]):
            params[f"hw_gemm.{n}"] = 1e9 * float(th[j])
        if rows["hw_pack"]:
            X, t = (np.array(v) for v in zip(*rows["hw_pack"]))
            used = [j for j, n in enumerate(names["hw_pack"]) if n]
            th = perf_fit.nnls_relative(X[:, used], t)
            for j, v in zip(used, th):
                params[f"hw_pack.{names['hw_pack'][j]}"] = 1e9 * float(v)
        params["hw_gemm.call"] = 0.0
        cal = table(text, params, lib)
        # K0 is measured, not predicted: its parameters belong to the base table
        num = den = 0.0
        for c in calls:
            q = c.predict(cal)
            rest = c.timed - sum(c.meas[K0] if p.name == K0 else p.time_s for p in q.phases)
            num, den = num + rest / c.timed ** 2, den + 1 / c.timed ** 2
        params["hw_gemm.call"] = max(0.0, 1e9 * num / den)
        cal = table(text, params, lib)
        for c, sv in zip(calls, saving):
            for cold, rep in zip(c.predict(cal, "COLD").phases, c.predict(cal).phases):
                sv[cold.name] = cold.time_s - rep.time_s
    return params, bound


def table(text, params, lib):
    for k, v in params.items():
        text = set_key(text, k, repr(v))
    return host.Calibration.parse(text, lib)


def errors(calls, cal):
    """Relative error of each call's total; K0 as measured (see fit)."""
    out = []
    for c in calls:
        t = sum(c.meas[K0] if p.name == K0 else p.time_s for p in c.predict(cal).phases)
        out.append((t - c.timed) / c.timed)
    return np.array(out)


def report(title, calls, err):
    if not len(err):
        return print(f"{title}: no calls")
    a = np.abs(err)
    print(f"{title}: {len(a)} calls, median |err| {100 * np.median(a):.1f} %, "
          f"p90 {100 * np.percentile(a, 90):.1f} %, max {100 * a.max():.1f} %")
    for c, e in zip(calls, err):
        fl = c.pred.flops_eq
        print(f"    {c.case:<14} {c.rec['variant'][:34]:<34} {fl / c.timed / 1e12:7.2f} TFLOPS "
              f"{1e3 * c.timed:9.4f} ms  tile {c.pred.hw_tile}  {100 * e:+6.1f} %")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("records", nargs="+")
    ap.add_argument("-o", "--out", required=True, help="the fitted HW keys (calibration text)")
    ap.add_argument("--family", type=int, choices=(80, 90), required=True,
                    help="kernel family measured: 90 on H100 / H200, 80 on sm_80 / sm_89")
    ap.add_argument("--peak-dram", type=float, required=True, help="datasheet DRAM bytes/s")
    ap.add_argument("--peak-fp64-tc", type=float, required=True, help="datasheet FP64 tensor-core flops/s")
    ap.add_argument("--base", help="calibration the keys belong to (default: the shipped one)")
    ap.add_argument("--merge", help="also write the base table with the HW keys")
    ap.add_argument("--lib", default=None, help="libimmerdink_host.so")
    a = ap.parse_args(argv)
    records = []
    for name in a.records:
        with open(name) as f:
            records += [json.loads(x) for x in f if x.strip()]
    recs = [r for r in records if r.get("status") == "ok" and r.get("method") == "imd"
            and perf_fit.is_hw(r) and "phases" in r]
    if not recs:
        sys.exit("no usable records (imd_bench --mode hwgemm, profiling build)")
    if len({r["gpu"] for r in recs}) != 1:
        sys.exit(f"records of several GPUs: {sorted({r['gpu'] for r in recs})}")
    base = host.Calibration.load(a.base, a.lib) if a.base else host.Calibration.default(a.lib)
    if base.file_format != 2:
        sys.exit("the base table must be format 2")
    text, same = device_table(base, recs[0], a, a.lib)
    if a.merge and not same:
        sys.exit(f"--merge: the base table is for {base.meta['gpu']}, the records for {recs[0]['gpu']}")
    occ = perf_fit.occupancy_from_records(records, a.lib) or {}
    kernels = {f"kernel.{k}": " ".join(map(str, v)) for k, v in occ.items()
               if k.startswith("hw_") and v[0] > 0}
    if not kernels:
        print("WARNING: no occupancy record: the built-in CTAs per SM are used", file=sys.stderr)
    for k, v in kernels.items():
        text = set_key(text, k, v)
    cal0 = host.Calibration.parse(text, a.lib)
    calls = [Call(r, cal0, a.lib) for r in recs]
    train = [c for c in calls if not c.case.startswith(HOLDOUT)]
    hold = [c for c in calls if c.case.startswith(HOLDOUT)]
    if not train:
        sys.exit("only hold-out records")
    names = host.param_names(a.lib)
    params, bound = fit(train, text, names, a.peak_dram, a.lib)
    if not bound:
        print("WARNING: no GEMM was limited by DRAM: hw_gemm.byte is the datasheet rate", file=sys.stderr)
    cal = table(text, params, a.lib)
    for k, v in params.items():
        print(f"  {k} = {v:.6g}")
    if params["hw_gemm.flop"] > 0:
        print(f"GEMM rate with every SM busy: {1e-3 / params['hw_gemm.flop']:.1f} TFLOPS; "
              f"DRAM {1e-3 / params['hw_gemm.byte']:.2f} TB/s ({bound} calls limited by it)")
    report("fitted calls", train, errors(train, cal))
    report("hold-out", hold, errors(hold, cal))
    keys = {"hw_family": a.family, "peak_fp64_tc_flops_per_s": repr(a.peak_fp64_tc), **kernels,
            **{k: repr(v) for k, v in params.items()}}
    with open(a.out, "w") as f:
        f.write(f"# IMD_HWGEMM keys of {recs[0]['gpu']}, commit {recs[0].get('commit', '?')}, "
                f"{len(train)} calls (bench/hw_fit.py)\n")
        f.writelines(f"{k} = {v}\n" for k, v in keys.items())
    if a.merge:
        out = base.format()
        for k, v in keys.items():
            out = set_key(out, k, v)
        with open(a.merge, "w") as f:
            f.write(host.Calibration.parse(out, a.lib).format())
    print(f"wrote {a.out}" + (f" and {a.merge}" if a.merge else ""))


if __name__ == "__main__":
    main()
