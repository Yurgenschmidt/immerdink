#!/usr/bin/env python3
"""imd_perf_predict_to_pack (DESIGN §6c.13, host API 27): the predicted imd_contract_to_pack. CPU only.

    python3 tests/test_to_pack_perf.py --host-lib build/libimmerdink_host.so

  - Status parity: on random contractions, packings and readers (tests/test_output_pack.py's), the
    status is imd_output_pack_layout's, and on SUCCESS workspace_bytes == ws_bytes, pack_bytes ==
    pack_bytes and kernel_launches == kernel_launches.
  - The phases before K5 are imd_perf_predict's, bit for bit; then "K6 prep", "K6", "K6X" (class
    to_pack, interval [t, t]) and the call term; no K5. An empty output has no K6 phases.
  - Monotone: the K6 phases' time does not fall when the row count or the row length grows, for
    each load (Word, Shift, Byte).
  - Calibration: a missing to_pack.* key leaves the phases that need it uncalibrated (their bit in
    uncalibrated_phases, imd_perf_marks NOT_MEASURED) and changes no other phase; k6x_marked is
    documented only; a v26-sized calibration (3760 bytes) leaves every K6 phase uncalibrated. The keys
    survive a format / parse round trip; a key out of range, repeated, or in a format-1 file is an
    error. Bad arguments: out or reader NULL, a short struct_size, request flags.
  - Fidelity: the shipped table (RTX 4090) reproduces the measured K6P + K6 + K6X within each case's
    tolerance on bench/sweep_to_pack_calib.txt, and the library equals bench/to_pack_fit.py's model.
  - K6S (host API 31, N <= 6): to_pack.k6_small changes the K6 phase alone, for N <= 6 on the Word and
    Shift loads alone; without it the rates of N 8 hold. The shipped tables (RTX 4090, H200) reproduce
    the measured K6S times (SMALL_CASES).
  - Baseline (host API 28): imd_perf_predict's K5 plus imd_perf_predict_pack's prep and KL is within
    5 % of the measured K5 + imd_pack on the long-row, short-row and Byte cases, and the predicted
    saving on long rows is within 2.5 ps per element of the measured one.
"""

import argparse
import ctypes as C
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "bench"))
import test_output_pack as top  # noqa: E402
import to_pack_fit  # noqa: E402  (bench/to_pack_fit.py: the sweep file and the model's form)
from immerdink import host  # noqa: E402

K6 = ("K6 prep", "K6", "K6X")
V26_CALIB_SIZE = 3760          # imd_perf_calib_t before host API 27 (no to_pack tail)
NEEDS = {                      # the keys each phase needs, by load (perf.cpp perf_to_pack_phases)
    "K6 prep": {"k6p_launch", "k6p_row", "k6p_elem"},
    "K6": {"byte": {"k6_row", "k6_p", "k6_block", "k6_byte"},
           "word": {"k6_row", "k6_p", "k6_block", "k6_hit", "k6_word"},
           "shift": {"k6_row", "k6_p", "k6_block", "k6_hit", "k6_shift"}},
    "K6X": {"k6x_launch", "k6x_row"},
}


class Fail(Exception):
    pass


def raw_predict(lib, descs, N, g, rnd, mode, vec, packing, reader, calib=None, size=None, flags=0,
                null_reader=False, null_out=False):
    """The C call: (status, imd_perf_t)."""
    call = host._Call(host._operands(descs, None, None), N, g, rnd, mode, vec, packing)
    rd = host._PackArg(reader)
    req = host._PerfRequest(C.sizeof(host._PerfRequest), flags, -1, 0, -1.0, 0, 0, 0.0, None)
    r = host._Perf()
    r.struct_size = C.sizeof(host._Perf) if size is None else size
    pk = C.byref(call.packing) if packing is not None else None
    st = lib.imd_perf_predict_to_pack(*call.args(), pk, None if null_reader else C.byref(rd.d),
                                      C.byref(req), host._calib_arg(calib), None if null_out else C.byref(r))
    return st, r


def predict(descs, N, g, rnd, mode, vec, packing, reader, calib=None, regime="BURST"):
    """At BURST (the reference clock) unless asked: the default regime's clock is the call's own (its
    power), so a phase's time there depends on the other phases (DESIGN §6c.1)."""
    return host.predict_to_pack(descs, N=N, g=g, rounding=rnd, mode=mode, vec_mode=vec, packing=packing,
                                reader=reader, calib=calib, regime=regime)


def check_case(lib, case, what, seen):
    """Parity with imd_output_pack_layout and the phase structure on one case."""
    q = top.query(lib, *case)
    st, r = raw_predict(lib, *case)
    if host.STATUS[st] != q[0]:
        raise Fail(f"{what}: predict_to_pack {host.STATUS[st]}, imd_output_pack_layout {q[0]}; {case}")
    seen[q[0]] = seen.get(q[0], 0) + 1
    if q[0] != "SUCCESS":
        if r.num_phases or r.time_s:
            raise Fail(f"{what}: {q[0]} with phases or a time")
        return
    if (r.workspace_bytes, r.pack_bytes, r.kernel_launches) != (q[4], q[3], q[2]):
        raise Fail(f"{what}: workspace/pack/launches {(r.workspace_bytes, r.pack_bytes, r.kernel_launches)}"
                   f", query {(q[4], q[3], q[2])}")
    p = predict(*case)
    names = [x.name for x in p.phases]
    if q[3] == 0:                      # an empty output (no element of C): no phase of K6
        if any(n in K6 for n in names):
            raise Fail(f"{what}: an empty output has K6 phases {names}")
        seen["empty"] = seen.get("empty", 0) + 1
        return
    descs, N, g, rnd, mode, vec, packing, _ = case
    w = host.predict(descs, N=N, g=g, rounding=rnd, mode=mode, vec_mode=vec, packing=packing, regime="BURST")
    wn = [x.name for x in w.phases]
    i = wn.index("K5 crt")
    if tuple(p.phases[:i]) != tuple(w.phases[:i]):
        raise Fail(f"{what}: the phases before K5 differ from imd_perf_predict's: {p.phases[:i]} {w.phases[:i]}")
    # the default regime: the same phases (features and bytes); the times follow the call's clock
    pd = predict(*case, regime="DEFAULT")
    wd = host.predict(descs, N=N, g=g, rounding=rnd, mode=mode, vec_mode=vec, packing=packing)
    if [(x.name, x.x, x.bytes) for x in pd.phases[:i]] != [(x.name, x.x, x.bytes) for x in wd.phases[:i]]:
        raise Fail(f"{what}: the default regime's phases before K5 differ from imd_perf_predict's")
    rows, k = q[5], q[6]
    if p.phases[i].x != (1, rows, rows * k, 0, 0, 0) or p.phases[i + 2].x != (1, rows, 0, 0, 0, 0) or \
            p.phases[i + 1].x[:2] != (rows, k) or p.phases[i + 1].x[4] != top.LOADS.index(q[7]):
        raise Fail(f"{what}: K6 features {[x.x for x in p.phases[i:i + 3]]}, rows {rows} k {k} {q[7]}")
    if names[i:] != list(K6) + ["call"] or "K5 crt" in names:
        raise Fail(f"{what}: phases {names}")
    for x in p.phases[i:i + 3]:
        if x.cls != "to_pack" or x.lo_s != x.time_s or x.hi_s != x.time_s or x.uncalibrated or x.time_s <= 0:
            raise Fail(f"{what}: {x}")
    if sum(x.launches for x in p.phases) != q[2] or p.uncalibrated_phases:
        raise Fail(f"{what}: launches {sum(x.launches for x in p.phases)} != {q[2]}, bits {p.uncalibrated_phases}")
    seen[f"load {q[7]}"] = seen.get(f"load {q[7]}", 0) + 1


def ladder(a, d, Q=64, c=2, o=2, load="shift", N=8):
    """The ladder writer V(abcd) = X(acQ) Y(bdQ) and its reader T(ijcd) V(abcd) -> A(ijab) (Byte:
    T(ijdc)), as a case tuple."""
    ext = dict(a=a, b=8, c=c, d=d, Q=Q, i=o, j=o)
    T = "ijdc" if load == "byte" else "ijcd"
    rd = host.pack_desc_for(f"{T},abcd->ijab", ext, operand=1, N=N)
    descs = host._operands("acQ,bdQ->abcd", ext, None)
    return (descs, N, 0, "RN", "EMULATE", "GENERATE", None, rd)


def k6_time(p):
    return sum(x.time_s for x in p.phases if x.name in K6)


def check_monotone(lib):
    """The K6 phases' time does not fall as k grows at fixed rows, or as rows grow at fixed k. Byte:
    T(ijdc) with o 48, so that the plan keeps T's contracted order (the reader's fastest contracted
    index c is not V's fastest d) while V is the smaller operand."""
    n = 0

    def case(a, d, load):
        cs = ladder(a, d, c=64, o=48, load=load) if load == "byte" else ladder(a, d, load=load)
        got = top.query(lib, *cs)[7]
        if got != load:
            raise Fail(f"ladder a {a} d {d}: load {got}, want {load}")
        return cs
    for load, ds, As in (("shift", (30, 126, 510, 2046, 8190, 32766), (1, 2, 4, 16, 64, 65, 128, 512, 2048)),
                         ("word", (32, 128, 512, 2048, 8192, 32768), (1, 2, 4, 16, 64, 65, 128, 512, 2048)),
                         ("byte", (32, 128, 512, 2048, 8192), (1, 2, 4, 16, 64))):
        for a in As[::2]:              # k grows at fixed rows
            ts = [k6_time(predict(*case(a, d, load))) for d in ds]
            if any(y < x for x, y in zip(ts, ts[1:])):
                raise Fail(f"{load} a {a}: K6 time falls as k grows: {ts}")
            n += len(ts)
        for d in ds[1::2]:             # rows grow at fixed k
            ts = [k6_time(predict(*case(a, d, load))) for a in As]
            if any(y < x for x, y in zip(ts, ts[1:])):
                raise Fail(f"{load} d {d}: K6 time falls as rows grow: {ts}")
            n += len(ts)
    return n


def without(text, key):
    out = [ln for ln in text.splitlines(True) if not ln.startswith(f"to_pack.{key} =")]
    if len(out) != len(text.splitlines(True)) - 1:
        raise Fail(f"to_pack.{key} is not one line of the shipped text")
    return "".join(out)


def check_calibration(lib):
    ship = host.Calibration.default()
    text = ship.format()
    keys = {k.split(".", 1)[1] for k in ship.to_pack}
    if keys != set(to_pack_fit.KEYS) | {to_pack_fit.SMALL}:
        raise Fail(f"the shipped table has to_pack keys {sorted(keys)}")
    # round trip: format -> parse bit-exact
    back = host.Calibration.parse(text)
    if bytes(back._raw) != bytes(ship._raw) or back.format() != text:
        raise Fail("to_pack keys: format / parse round trip")
    # a v26 file (no to_pack keys) is a valid calibration
    v26 = "".join(ln for ln in text.splitlines(True) if not ln.startswith("to_pack."))
    host.Calibration.parse(v26)
    n = 2
    cases = {ld: ladder(256, {"shift": 1470, "word": 1472, "byte": 1472}[ld], Q=2976, c=64, o=48, load=ld)
             for ld in ("shift", "word", "byte")}
    base = {ld: predict(*c) for ld, c in cases.items()}
    for key in to_pack_fit.KEYS:
        cal = host.Calibration.parse(without(text, key))
        for ld, c in cases.items():
            p = predict(*c, calib=cal)
            want = {nm for nm, need in NEEDS.items() if key in (need[ld] if isinstance(need, dict) else need)}
            got = {x.name for x in p.phases if x.uncalibrated}
            if got != want:
                raise Fail(f"without to_pack.{key} ({ld}): uncalibrated {sorted(got)}, want {sorted(want)}")
            bits = sum(1 << i for i, x in enumerate(p.phases) if x.name in want)
            if p.uncalibrated_phases != bits:
                raise Fail(f"without to_pack.{key} ({ld}): bits {p.uncalibrated_phases:#x}, want {bits:#x}")
            marked = "NOT_MEASURED" in host.perf_marks(p, calib=cal)
            if marked != bool(want) or "NOT_MEASURED" in host.perf_marks(base[ld]):
                raise Fail(f"without to_pack.{key} ({ld}): NOT_MEASURED {marked}")
            for x, y in zip(p.phases, base[ld].phases):
                if x.name not in want and x.name != "call" and x != y:
                    raise Fail(f"without to_pack.{key} ({ld}): phase {x.name} changed")
                if x.name in want and not (x.time_s > 0 and x.lo_s == x.time_s == x.hi_s):
                    raise Fail(f"without to_pack.{key} ({ld}): the roofline {x}")
            n += 1
    # a v26-sized calibration: every K6 phase uncalibrated, the other phases as with the full table
    small = host._PerfCalib.from_buffer_copy(bytes(ship._raw))
    small.struct_size = V26_CALIB_SIZE
    c26 = host.Calibration(small, host.load())
    for ld, c in cases.items():
        p = predict(*c, calib=c26)
        got = {x.name for x in p.phases if x.uncalibrated}
        if got != set(K6) or "NOT_MEASURED" not in host.perf_marks(p, calib=c26):
            raise Fail(f"v26-sized calibration ({ld}): uncalibrated {sorted(got)}")
        for x, y in zip(p.phases, base[ld].phases):
            if x.name not in K6 and x.name != "call" and x != y:
                raise Fail(f"v26-sized calibration ({ld}): phase {x.name} changed")
        n += 1
    # parse errors: out of range, repeated, in a format-1 file
    v6 = host.Calibration.load(os.path.join(ROOT, "tests/data/perf_calib_v6_format1.calib"))
    bad = {"zero": (without(text, "k6_shift") + "to_pack.k6_shift = 0\n", "k6_shift"),
           "negative": (without(text, "k6_row") + "to_pack.k6_row = -1\n", "k6_row"),
           "not a number": (without(text, "k6_hit") + "to_pack.k6_hit = x\n", "k6_hit"),
           "p below 1": (without(text, "k6_p") + "to_pack.k6_p = 0.5\n", "k6_p"),
           "p above 64": (without(text, "k6_p") + "to_pack.k6_p = 65\n", "k6_p"),
           "repeated": (text + "to_pack.k6_word = 1\n", "k6_word"),
           "format 1": (v6.format() + "to_pack.k6_word = 1\n", "k6_word")}
    for why, (t, key) in bad.items():
        try:
            host.Calibration.parse(t)
            raise Fail(f"accepted to_pack.{key}: {why}")
        except host.CalibrationError as e:
            if e.key != f"to_pack.{key}":
                raise Fail(f"to_pack.{key} {why}: key {e.key} ({e.reason})")
        n += 1
    return n


# Measured K6S times, ps per element of C (docs/NOTES-contract-to-pack.md "Small N"): the table, its tolerance, K6's
# load, the tile's labels (X, Y, V, T, A) and extents, and {N: time}. The H200's one rate misses tiles by up to 20 %.
SMALL_CASES = (
    ("rtx4090_sm89", 0.03, "shift", "acQ bdQ abcd ijcd ijab", dict(a=256, b=8, c=64, d=1470, i=48, j=48, Q=2976),
     {4: 16.44, 5: 21.05, 6: 25.61}),
    ("h200_sm90", 0.22, "word", "jcd acQ ajdQ bdQ baj", dict(a=16, b=978, c=978, d=978, j=42, Q=1024),
     {4: 4.85, 5: 6.34, 6: 6.40}),
    ("h200_sm90", 0.22, "word", "jcd acQ ajdQ bdQ baj", dict(a=16, b=1470, c=1470, d=1470, j=30, Q=1024),
     {4: 5.38, 5: 7.90, 6: 6.94}),
    ("h200_sm90", 0.22, "shift", "acQ bdQ abcd ijcd ijab", dict(a=1024, b=16, c=64, d=1470, i=16, j=16, Q=2976),
     {4: 5.42, 5: 6.39, 6: 7.30}),
)


def check_small(lib):
    """K6S's rate: which cases it changes, and the shipped tables against the measured times."""
    ship = host.Calibration.default()
    old = host.Calibration.parse(without(ship.format(), to_pack_fit.SMALL))
    n = 0
    for ld, d in (("shift", 1470), ("word", 1472), ("byte", 1472)):
        for N in range(4, 9):
            c = ladder(256, d, Q=2976, c=64, o=48, load=ld, N=N)
            if top.query(lib, *c)[7] != ld:
                raise Fail(f"K6S {ld} N {N}: load {top.query(lib, *c)[7]}")
            p, q = predict(*c), predict(*c, calib=old)
            want = {"K6"} if N <= to_pack_fit.SMALL_MAX_N and ld != "byte" else set()
            got = {x.name for x, y in zip(p.phases, q.phases) if x != y} - {"call"}
            if got != want or q.uncalibrated_phases:
                raise Fail(f"to_pack.k6_small at {ld} N {N}: changes {sorted(got)}, want {sorted(want)}")
            n += 1
    fid = []
    for table, tol, load, labels, ext, times in SMALL_CASES:
        cal = host.Calibration.load(os.path.join(ROOT, "src", "host", "calib", f"{table}.calib"))
        X, Y, V, T, A = labels.split()
        for N, ps in times.items():
            rd = host.pack_desc_for(f"{T},{V}->{A}", ext, operand=1, N=N)
            case = (host._operands(f"{X},{Y}->{V}", ext, None), N, 0, "RN", "EMULATE", "GENERATE", None, rd)
            q = top.query(lib, *case)
            k6 = next(x for x in predict(*case, calib=cal).phases if x.name == "K6")
            f = k6.time_s * 1e12 / (q[5] * q[6]) / ps - 1
            if q[7] != load or abs(f) > tol:
                raise Fail(f"K6S {table} N {N}: load {q[7]}, fidelity {f:+.3f}, tolerance {tol}")
            fid.append((f"{table[:4]} N{N}", f))
    return n, fid


def check_arguments(lib):
    case = ladder(16, 126)
    for what, kw, want in (("out NULL", dict(null_out=True), "INVALID_VALUE"),
                           ("reader NULL", dict(null_reader=True), "INVALID_VALUE"),
                           ("struct_size 8", dict(size=8), "INVALID_VALUE"),
                           ("flags 1", dict(flags=1), "INVALID_VALUE"),
                           ("flags 2", dict(flags=2), "INVALID_VALUE"),
                           ("plain", {}, "SUCCESS")):
        st, _ = raw_predict(lib, *case, **kw)
        if host.STATUS[st] != want:
            raise Fail(f"{what}: {host.STATUS[st]}, want {want}")
    return 6


def check_fidelity(lib, data):
    ship = host.Calibration.default()
    keys = {k.split(".", 1)[1]: v for k, v in ship.to_pack.items()}
    sms, l2 = ship.meta["sm_count"], ship.meta["l2_bytes"]
    rows = []
    for c in to_pack_fit.load_cases(data):
        if c["tol"] is None:
            continue
        ext = {k: int(v) for k, v in (x.split("=") for x in c["extents"].split(","))}
        X, Y, V, T, A = c["labels"]
        rd = host.pack_desc_for(f"{T},{V}->{A}", ext, operand=1, N=c["N"])
        case = (host._operands(f"{X},{Y}->{V}", ext, None), c["N"], 0, "RN", "EMULATE", "GENERATE", None, rd)
        q = top.query(lib, *case)
        if (q[5], q[6], q[7]) != (c["rows"], c["k"], c["load"]):
            raise Fail(f"{c['name']}: query rows {q[5]} k {q[6]} load {q[7]}, data {c['rows']} {c['k']} {c['load']}")
        p = predict(*case)
        got = [next(x.time_s for x in p.phases if x.name == n) * 1e6 for n in K6]
        model = to_pack_fit.model_us(keys, c["rows"], c["k"], c["N"], c["load"], sms, l2)
        if any(abs(g / m - 1) > 1e-12 for g, m in zip(got, model)):
            raise Fail(f"{c['name']}: library {got} us, bench/to_pack_fit.py {model}")
        meas = c["k6p"] + c["k6"] + c["k6x"]
        f = sum(got) / meas - 1
        if abs(f) > c["tol"]:
            raise Fail(f"{c['name']}: predicted {sum(got):.1f} us, measured {meas:.1f} (fidelity {f:+.3f}, "
                       f"tolerance {c['tol']})")
        rows.append((c["name"], f))
    if len(rows) < 16:
        raise Fail(f"{len(rows)} fidelity cases")
    return rows


# Host API 28 (DESIGN §6c.1 "DRAM floor", §6c.13 "The baseline"): the cases of each regime whose
# baseline, imd_perf_predict's K5 plus imd_perf_predict_pack's prep and KL, is checked against the
# measured K5 + imd_pack within BASE_TOL; the others are reported only (k 16380 and 64 / 128 rows:
# KL's own fit, not the floor; §6c.13 "Gaps").
BASE_CASES = ("word", "shift", "byte", "k60", "k252", "k1020", "k4092",
              "rows256", "rows512", "rows1024", "rows2048", "rows4096")
BASE_TOL = 0.05
LONG_ROWS = ("word", "shift", "rows256", "rows512", "rows1024", "rows2048", "rows4096")
SAVING_TOL_PS = 2.5   # the saving (baseline - to_pack) per element of C on long rows (rows256: 2.0 off,
                      # 1.1 of it the to_pack model)


def check_baseline(data):
    out = []
    for c in to_pack_fit.load_cases(data):
        if c["tol"] is None:
            continue
        ext = {k: int(v) for k, v in (x.split("=") for x in c["extents"].split(","))}
        X, Y, V, T, A = c["labels"]
        rd = host.pack_desc_for(f"{T},{V}->{A}", ext, operand=1, N=c["N"])
        w = host.predict(f"{X},{Y}->{V}", ext, N=c["N"])
        pk = host.predict_pack(rd)
        tp = host.predict_to_pack(f"{X},{Y}->{V}", ext, reader=rd, N=c["N"])
        got = w.phase("K5 crt").time_s + pk.phase("pack prep").time_s + pk.phase("pack KL").time_s
        meas = (c["k5"] + c["pack_prep"] + c["pack_kl"]) * 1e-6
        f = got / meas - 1
        if c["name"] in BASE_CASES and abs(f) > BASE_TOL:
            raise Fail(f"{c['name']}: baseline predicted {got * 1e6:.1f} us, measured {meas * 1e6:.1f} "
                       f"({f:+.3f}, tolerance {BASE_TOL})")
        if c["name"] in LONG_ROWS:
            E = c["rows"] * c["k"]
            to_pack = sum(x.time_s for x in tp.phases if x.name in K6)
            s_pred = (got - to_pack) / E * 1e12
            s_meas = (meas - (c["k6p"] + c["k6"] + c["k6x"]) * 1e-6) / E * 1e12
            if abs(s_pred - s_meas) > SAVING_TOL_PS:
                raise Fail(f"{c['name']}: saving {s_pred:+.1f} ps per element predicted, {s_meas:+.1f} measured")
        out.append((c["name"], f))
    if {n for n, _ in out} < set(BASE_CASES) | set(LONG_ROWS):
        raise Fail("baseline cases missing from the sweep file")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host-lib", required=True)
    ap.add_argument("--cases", type=int, default=600)
    ap.add_argument("--seed", type=int, default=27)
    ap.add_argument("--data", default=os.path.join(ROOT, "bench", "sweep_to_pack_calib.txt"))
    a = ap.parse_args()
    lib = host.load(a.host_lib).lib
    host._loaded[None] = host._loaded[a.host_lib]     # host.* calls use this library too
    if lib.imd_host_api_version() < 27:
        raise Fail("host API below 27")
    rng = random.Random(a.seed)
    seen, n = {}, 0
    while n < a.cases:
        case = top.random_case(rng)
        if case is None:
            continue
        check_case(lib, case, f"random[{n}]", seen)
        n += 1
    need = {"SUCCESS", "NOT_SUPPORTED", "empty", "load byte", "load word", "load shift"}
    if need - set(seen):
        raise Fail(f"random cases: none of {sorted(need - set(seen))}; seen {seen}")
    print(f"  ok  parity and phases: {n} random cases ({', '.join(f'{k} {v}' for k, v in sorted(seen.items()))})")
    print(f"  ok  monotone in rows and k: {check_monotone(lib)} predictions")
    print(f"  ok  calibration keys: {check_calibration(lib)} checks")
    print(f"  ok  arguments: {check_arguments(lib)} checks")
    if lib.imd_host_api_version() >= 31:
        n, small = check_small(lib)
        print(f"  ok  K6S: {n} cases; fidelity: " + ", ".join(f"{k} {f:+.3f}" for k, f in small))
    fid = check_fidelity(lib, a.data)
    print(f"  ok  fidelity ({len(fid)} cases): " + ", ".join(f"{k} {f:+.3f}" for k, f in fid))
    if lib.imd_host_api_version() >= 28:
        base = check_baseline(a.data)
        print(f"  ok  baseline K5 + imd_pack ({len(base)} cases, {len(BASE_CASES)} checked): " +
              ", ".join(f"{k} {f:+.3f}" for k, f in base))
    print("imd_perf_predict_to_pack: PASS")


if __name__ == "__main__":
    try:
        main()
    except (Fail, top.Fail) as e:
        print(f"FAIL {e}", file=sys.stderr)
        sys.exit(1)
