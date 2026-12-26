#!/usr/bin/env python3
"""Fit the to_pack.* keys of a calibration (DESIGN §6c.13) from a sweep of imd_contract_to_pack.

Usage: to_pack_fit.py [--data bench/sweep_to_pack_calib.txt] [--sms 128] [--l2-bytes 22649241.6]
                      [--host-lib path/to/libimmerdink_host.so]

The sweep is a data file in the form of bench/sweep_to_pack_calib.txt: one case per line with the
reader's rows and row length k, K6's load, and the measured K6P, K6, and K6X times (microseconds,
bench/to_pack_tile.cu with IMD_PROF). Each key comes from the cases that isolate it:

  k6x_launch, k6x_row   least squares of K6X on (1, rows) in relative error, every case without marked rows
  k6p_*                 the smallest-rows case (launch), the shortest-k case (row), and the slope over
                        the long-row cases with at least one full wave (elem); three equations, solved
  k6_row, k6_p, k6_hit  the Shift cases whose full wave of W fits in l2_bytes (h = 1): a grid
                        search for the least worst relative error of K6
  k6_shift, k6_word     the long-row case of that load with the most rows: the DRAM rate a_dram of
                        a = hit + (1 - h)(a_dram - hit) that reproduces K6 there
  k6_byte               the same for the Byte case (no L2 term)
  k6_block              the case with the fewest rows: K6 / (ceil(rows / R) k)
  k6x_marked            the mark-all case: (K6X - k6x_launch - k6x_row rows) / E (documented only)

It prints the fitted keys next to the shipped ones (--host-lib: the library's default calibration)
and the fidelity of both on every case: model / measured - 1 of K6P + K6 + K6X. With --host-lib
it also prints the library's own prediction (imd_perf_predict_to_pack) with the shipped keys, which
must equal this script's model. The fitted values are a starting point, not a table: write them to
the card's calibration file by hand, with their source.
"""
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("k6p_launch", "k6p_row", "k6p_elem", "k6_row", "k6_p", "k6_byte", "k6_word", "k6_shift",
        "k6_hit", "k6_block", "k6x_launch", "k6x_row", "k6x_marked")
SMALL = "k6_small"   # K6S per element and modulus (host API 31): set by hand, as the sweep file has N 8 only
SMALL_MAX_N = 6      # K6S runs up to there (src/host/pack.hpp kToPackSmallMaxModuli)
ROWS_PER_SM = 4  # K6's resident blocks per SM (src/contract.cu kK6MinBlocks), as in src/host/perf.cpp


def load_cases(path):
    """The cases of a sweep data file: dicts with name, labels, extents, N, markall, load, rows, k,
    the six times (us), and tol (None: not a fidelity case)."""
    cases = []
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        f = [x.strip() for x in line.split("|")]
        if len(f) != 9:
            raise ValueError(f"{path}: expected 9 fields: {line}")
        name, labels, ext, N, mk, load, rk, times, tol = f
        rows, k = map(int, rk.split())
        t = list(map(float, times.split()))
        cases.append(dict(name=name, labels=labels.split(), extents=ext, N=int(N), markall=int(mk),
                          load=load, rows=rows, k=k, k6p=t[0], k6=t[1], k6x=t[2], k5=t[3],
                          pack_prep=t[4], pack_kl=t[5], tol=None if tol == "-" else float(tol)))
    return cases


def l2_hit(rows, k, N, sms, l2_bytes):
    """h = min(1, l2_bytes / F), F = min(rows, R) k N: the share of K6's second read of W from L2."""
    F = min(rows, ROWS_PER_SM * sms) * k * N
    return min(1.0, l2_bytes / F)


def model_us(c, rows, k, N, load, sms, l2_bytes):
    """(K6P, K6, K6X) in microseconds with the keys c (ns), the form of DESIGN §6c.13."""
    E = rows * k
    R = ROWS_PER_SM * sms
    k6p = c["k6p_launch"] + c["k6p_row"] * rows + c["k6p_elem"] * E
    h = l2_hit(rows, k, N, sms, l2_bytes)
    a = c["k6_byte"] if load == "byte" else c["k6_hit"] + (1 - h) * (c["k6_" + load] - c["k6_hit"])
    block = c["k6_block"]
    if N <= SMALL_MAX_N and load != "byte" and c.get(SMALL, 0) > 0:
        small = N * c[SMALL] / c["k6_" + load]
        a, block = a * small, block * small
    p = c["k6_p"]
    k6 = max(rows * (c["k6_row"] ** p + (a * k) ** p) ** (1 / p), math.ceil(rows / R) * k * block)
    k6x = c["k6x_launch"] + c["k6x_row"] * rows
    return k6p / 1e3, k6 / 1e3, k6x / 1e3


def _lstsq(A, y):
    import numpy as np
    return np.linalg.lstsq(np.array(A, float), np.array(y, float), rcond=None)[0]


def _solve_rate(f, target, lo=1e-4, hi=1.0):
    """The a in [lo, hi] (ns) with f(a) = target, f increasing (bisection)."""
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def fit(cases, sms, l2_bytes):
    import numpy as np
    plain = [c for c in cases if not c["markall"]]
    R = ROWS_PER_SM * sms
    out = {}
    # K6X: launch + row x rows (us -> ns), each case weighted by 1 / measured (relative error)
    out["k6x_launch"], out["k6x_row"] = _lstsq([[1 / c["k6x"], c["rows"] / c["k6x"]] for c in plain],
                                                [1e3 for c in plain])
    # K6P: three equations (fewest rows, shortest k, the long-row slope)
    few = min(plain, key=lambda c: c["rows"])
    short = min(plain, key=lambda c: c["k"])
    long_k = max(c["k"] for c in plain)
    waves = sorted((c for c in plain if c["k"] >= 0.5 * long_k and c["load"] == "shift" and c["rows"] >= R),
                   key=lambda c: c["rows"])
    a0, a1 = waves[0], waves[-1]
    A = [[1, few["rows"], few["rows"] * few["k"]], [1, short["rows"], short["rows"] * short["k"]],
         [0, a1["rows"] - a0["rows"], a1["rows"] * a1["k"] - a0["rows"] * a0["k"]]]
    y = [few["k6p"] * 1e3, short["k6p"] * 1e3, (a1["k6p"] - a0["k6p"]) * 1e3]
    out["k6p_launch"], out["k6p_row"], out["k6p_elem"] = np.linalg.solve(np.array(A, float), np.array(y, float))
    # K6 per row on the full-hit Shift cases: (c6^p + (hit k)^p)^(1/p), grid search on max |rel err|
    hits = [c for c in plain if c["load"] == "shift" and c["rows"] >= R
            and l2_hit(c["rows"], c["k"], c["N"], sms, l2_bytes) >= 1.0]
    ks = np.array([c["k"] for c in hits], float)
    per_row = np.array([c["k6"] * 1e3 / c["rows"] for c in hits])
    best = None
    for p in np.arange(1.5, 5.0001, 0.02):
        for c6 in np.arange(2.0, 16.0001, 0.05):
            hit = np.arange(0.010, 0.030, 0.00005)[:, None]
            pred = (c6 ** p + (hit * ks[None, :]) ** p) ** (1 / p)
            err = np.abs(pred / per_row[None, :] - 1).max(axis=1)
            i = int(err.argmin())
            if best is None or err[i] < best[0]:
                best = (float(err[i]), float(p), float(c6), float(hit[i, 0]))
    out["k6_p"], out["k6_row"], out["k6_hit"] = best[1], best[2], best[3]
    # DRAM rates: the long-row case of each load with the most rows
    for load in ("shift", "word", "byte"):
        cs = [c for c in plain if c["load"] == load and c["k"] >= 0.5 * long_k]
        if not cs:
            continue
        c = max(cs, key=lambda c: c["rows"])
        trial = dict(out, k6_block=0.0, k6_byte=0.0, k6_word=0.0, k6_shift=0.0)

        def k6_of(a, c=c, load=load, trial=trial):
            trial["k6_" + load] = a
            return model_us(trial, c["rows"], c["k"], c["N"], load, sms, l2_bytes)[1]
        out["k6_" + load] = _solve_rate(k6_of, c["k6"])
    out["k6_block"] = few["k6"] * 1e3 / (math.ceil(few["rows"] / R) * few["k"])
    marked = [c for c in cases if c["markall"]]
    if marked:
        c = marked[0]
        out["k6x_marked"] = (c["k6x"] * 1e3 - out["k6x_launch"] - out["k6x_row"] * c["rows"]) / (c["rows"] * c["k"])
    return {k: float(v) for k, v in out.items()}, best[0]


def fidelity(cases, keys, sms, l2_bytes):
    rows = []
    for c in cases:
        if c["markall"] or c["tol"] is None or any(k not in keys for k in KEYS[:-1]):
            continue
        p = model_us(keys, c["rows"], c["k"], c["N"], c["load"], sms, l2_bytes)
        rows.append((c, p, sum(p) / (c["k6p"] + c["k6"] + c["k6x"]) - 1))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.join(HERE, "sweep_to_pack_calib.txt"))
    ap.add_argument("--sms", type=int, default=None, help="SM count (default: the calibration's)")
    ap.add_argument("--l2-bytes", type=float, default=None, help="l2_bytes (default: the calibration's)")
    ap.add_argument("--host-lib", default=None, help="libimmerdink_host for the shipped keys and its predictions")
    a = ap.parse_args(argv)
    cases = load_cases(a.data)
    shipped, H, calib = {}, None, None
    if a.host_lib:
        sys.path.insert(0, os.path.join(HERE, "..", "python"))
        from immerdink import host as H
        calib = H.Calibration.default(lib=a.host_lib)
        shipped = {k.split(".", 1)[1]: v for k, v in calib.to_pack.items()}
        a.sms = a.sms or calib.meta["sm_count"]
        a.l2_bytes = a.l2_bytes or calib.meta["l2_bytes"]
    a.sms = a.sms or 128
    a.l2_bytes = a.l2_bytes or 22649241.6
    fitted, err = fit(cases, a.sms, a.l2_bytes)
    print(f"# sms {a.sms}, l2_bytes {a.l2_bytes:.0f}; k6_row/k6_p/k6_hit worst error {err:.3f} on the full-hit cases")
    print(f"{'key':12s} {'fitted':>12s} {'shipped':>12s}")
    for k in KEYS:
        print(f"{k:12s} {fitted.get(k, float('nan')):12.6g} {shipped.get(k, float('nan')):12.6g}")
    print(f"\n{'case':9s} {'load':5s} {'rows':>8s} {'k':>6s} {'measured':>9s} {'fitted':>7s} {'shipped':>7s}"
          + (" library" if H else "") + "   (us; fidelity = model / measured - 1 of K6P + K6 + K6X)")
    fs = {c["name"]: f for c, _, f in fidelity(cases, fitted, a.sms, a.l2_bytes)}
    ss = {c["name"]: f for c, _, f in fidelity(cases, shipped, a.sms, a.l2_bytes)} if shipped else {}
    for c in cases:
        if c["markall"]:
            continue
        m = c["k6p"] + c["k6"] + c["k6x"]
        line = (f"{c['name']:9s} {c['load']:5s} {c['rows']:8d} {c['k']:6d} {m:9.1f} {fs.get(c['name'], float('nan')):+7.3f}"
                f" {ss.get(c['name'], float('nan')):+7.3f}")
        if H:
            ext = dict(x.split("=") for x in c["extents"].split(","))
            ext = {k: int(v) for k, v in ext.items()}
            X, Y, V, T, A = c["labels"]
            rd = H.pack_desc_for(f"{T},{V}->{A}", ext, operand=1, N=c["N"], lib=a.host_lib)
            pr = H.predict_to_pack(f"{X},{Y}->{V}", ext, reader=rd, N=c["N"], calib=calib, lib=a.host_lib)
            t = sum(p.time_s for p in pr.phases if p.cls == "to_pack") * 1e6
            line += f" {t / m - 1:+7.3f}"
        print(line)


if __name__ == "__main__":
    main()
