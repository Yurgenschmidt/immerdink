#!/usr/bin/env python3
"""imd_contract_to_pack (DESIGN §6j) on the GPU: every byte of the reader's pack.

    python3 tests/test_contract_to_pack.py [--lib build/libimmerdink.so] [--shim ...] [--suite NAME ...]

Each case writes the pack into a buffer poisoned with 0xA5 (guard zones around it and around the
workspace) and compares EVERY byte of [packed, packed + pack_bytes) with
  - the GPU's own imd_contract_packed (alpha = 1, beta = 0) into an FP64 C, then imd_pack(reader, C);
  - spec/oracle.py contract_to_pack (pack(contract_tensor(...))).
It checks the query (imd_output_pack_layout: SUCCESS, pack_bytes, ws_bytes, and host API 27's load
and records: the load K6 ran with and the index it read, as spec/to_pack.py to_pack_load says), that no byte outside
the pack and the workspace is written, that the inputs (A, B and their packs) are unchanged, and,
with the allocation shim, that the call allocates nothing and launches the plan's kernels with K5
replaced by K6P, K6 and K6X (the query's kernel_launches). It reads K6P's state ts and K6's marks
tm back from the workspace: the rows K6 leaves to K6X are exactly spec/to_pack.py's at K6's
lanes = 256 and group = 4, and every byte of the pack is also the model's.
--mark-all: the test hook makes K6 mark every row (K6X writes the whole pack); the same bytes.
With IMD_TEST_POISON=0 the pack and the workspace are fresh allocations (compute-sanitizer
initcheck then reports a kernel reading a byte nobody wrote) and the guard checks are skipped.
Suites:
  exact  N = 2 to 8; batches; the role swap; in-line, one or both operands packed (data dropped
         too, rows never packed); several K chunks and residue groups; reader k not a multiple
         of 16 or 64 and r not a multiple of 16; scale steps and ties (integers, powers of two);
         zero rows; extreme shifts (subnormal and overflowing outputs); writer flags (Inf, NaN);
         the reader's classes and orders over C's modes in many ways (AUTO and GIVEN); rows longer
         than one K6 step (4 x 256) on each of K6's loads: byte, aligned word, and shifted words;
         shifted loads that read the guard wg after W; both of K6's index layouts (the group records
         tg, and the vectors tv through the test hook), each as spec/to_pack.py's rule says
  steps  rows on and next to a step of the shift rule (spec/test_to_pack.py "norm on a step"):
         the interval straddles the step, so K6 leaves them to K6X (at least one row must; also in
         rows of 4890 elements), and
         random rows, which K6 decides (the undecided count is reported)
  api    every refusal reason (the query's status and reason, nothing written), and the
         INVALID_VALUE, PACK_MISMATCH, ALIASING, MISALIGNED and INSUFFICIENT_WORKSPACE statuses
         and the empty output (SUCCESS, nothing written)
"""

import argparse
import ctypes as C
import math
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "spec"))
sys.path.insert(0, HERE)
import oracle as o  # noqa: E402
import harness as hz  # noqa: E402
import test_contract as tc  # noqa: E402
import test_packed as tp  # noqa: E402
import to_pack as tpk  # noqa: E402  (spec/to_pack.py)

Fail = tc.Fail
I, J, K, L, X, Y, Z = tc.I, tc.J, tc.K, tc.L, tc.X, tc.Y, tc.Z
GUARD = tc.GUARD
POISON_P, POISON_W = 0xA5, 0x5A
MARK_ALL = False   # --mark-all: the test hook (K6 marks every row)
FORCE_TV = [False]  # the test hook: K6 reads the index vectors tv where its group records fit
CURRENT = [""]     # the suite running (undecided rows per suite)
REASONS = ["OK", "NO_W", "MODULI", "ROUNDING", "MODES", "ROW_LENGTH"]
STATS = {"cases": 0, "bytes": 0, "rows": 0, "flag1_rows": 0, "zero_rows": 0, "roles": set(),
         "formats": set(), "refusals": set(), "statuses": set(), "rows_ts": 0, "rows_undecided": 0,
         "word_cases": 0, "shift_cases": 0, "long_loads": set(), "k6_index": set(), "query_loads": set(),
         "small_paths": set()}
K6_LOADS, K6_INDEX = ("byte", "word", "shift"), ("tv", "tg")
SUITE_UNDECIDED = {}


class OutputPack(C.Structure):   # imd_output_pack_t (host API 27)
    _fields_ = [("struct_size", C.c_uint32), ("status", C.c_int32), ("reason", C.c_int32),
                ("kernel_launches", C.c_int32), ("pack_bytes", C.c_uint64),
                ("ws_bytes", C.c_uint64), ("rows", C.c_int64), ("row_length", C.c_int64),
                ("load", C.c_int32), ("records", C.c_int32)]


def bind(lib):
    L_ = lib.lib
    L_.imd_contract_to_pack.argtypes = [C.c_void_p, C.POINTER(hz.Operand), C.POINTER(hz.Operand),
                                        C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t,
                                        C.c_void_p]
    L_.imd_contract_to_pack.restype = C.c_int
    L_.imd_output_pack_layout.argtypes = [C.POINTER(hz.Tensor)] * 3 + \
        [C.POINTER(hz.Options), C.c_void_p, C.POINTER(hz.PackDesc), C.POINTER(OutputPack)]
    L_.imd_output_pack_layout.restype = C.c_int
    if lib.has_test_hooks:
        L_.imd_test_set_to_pack_mark_all.argtypes = [C.c_int]
        L_.imd_test_set_to_pack_mark_all.restype = C.c_int
        L_.imd_test_to_pack_doubles.argtypes = [C.c_int, C.c_int64, C.POINTER(C.c_double)]
        L_.imd_test_to_pack_doubles.restype = C.c_int
        L_.imd_test_set_to_pack_small.argtypes = [C.c_int]
        L_.imd_test_set_to_pack_small.restype = C.c_int
        L_.imd_test_set_to_pack_vectors.argtypes = [C.c_int]
        L_.imd_test_set_to_pack_vectors.restype = C.c_int
        L_.imd_test_k6_launch_counts.argtypes = [C.c_int, C.POINTER(C.c_int64)]
        L_.imd_test_k6_launch_counts.restype = C.c_int
        L_.imd_test_k6s_launch_count.argtypes = [C.c_int]
        L_.imd_test_k6s_launch_count.restype = C.c_int64


def k6_launches(lib):
    """K6 launches since the last call as {(load, index): count} (the test hook; zeroes them)."""
    out = (C.c_int64 * 6)()
    if lib.lib.imd_test_k6_launch_counts(1, out) != 0:
        raise Fail("imd_test_k6_launch_counts")
    return {(K6_LOADS[i // 2], K6_INDEX[i % 2]): out[i] for i in range(6) if out[i]}


def to_pack(lib, plan, opA, opB, reader, packed, packed_bytes, ws, ws_bytes):
    return hz.STATUS[lib.lib.imd_contract_to_pack(plan, C.byref(opA) if opA is not None else None,
                                                  C.byref(opB) if opB is not None else None,
                                                  reader, packed, packed_bytes, ws, ws_bytes, None)]


def query(lib, tA, tB, tC, N, g, rnd, mode, pk_arg, rdesc, vec=hz.VEC_GENERATE):
    out = OutputPack(C.sizeof(OutputPack))
    st = lib.lib.imd_output_pack_layout(C.byref(tA), C.byref(tB), C.byref(tC),
                                        C.byref(hz.Options(N, g, rnd, mode, vec)),
                                        pk_arg, C.byref(rdesc), C.byref(out))
    return hz.STATUS[st], out


def reader(Cd, N, K_pos, L_pos=(), order="AUTO", rows_order=None, rounding="RN", relabel=True):
    """The reader's pack descriptor of C: its tensor is C's modes (labels renamed by position when
    `relabel`, so matching is by position); K and L given as positions of C, R the rest (GIVEN:
    in the order of rows_order, else of C)."""
    lab = [100 + p for p in range(len(Cd.label))] if relabel else list(Cd.label)
    R = [p for p in range(len(lab)) if p not in K_pos and p not in L_pos]
    if rows_order is not None:
        R = list(rows_order)
    return o.PackDesc(o.Desc(list(Cd.extent), list(Cd.stride), lab), N, rounding, order,
                      [lab[p] for p in K_pos], [lab[p] for p in L_pos],
                      None if order == "AUTO" else [lab[p] for p in R])


def random_reader(rng, Cd, N):
    """K a random subset of C's modes with at least two elements (a reader needs k >= 2), L some of
    the rest, AUTO or GIVEN with a random row order."""
    r = len(Cd.extent)
    while True:
        perm = rng.sample(range(r), r)
        nk = rng.randint(1, r)
        Kp, rest = perm[:nk], perm[nk:]
        if math.prod(Cd.extent[p] for p in Kp) >= 2:
            break
    Lp = [p for p in rest if rng.random() < 0.3]
    given = rng.random() < 0.5
    Rp = [p for p in rest if p not in Lp]
    rng.shuffle(Rp)
    return reader(Cd, N, Kp, Lp, "GIVEN" if given else "AUTO", Rp if given else None)


def download(cuda, addr, n):
    got = np.empty(n, dtype=np.uint8)
    if n:
        cuda.download_raw(got, addr)
    return got


def run_case(lib, cuda, name, A, B, Cd, TA, TB, N, pd, which="", order="desc_for", drop="",
             g=0, k_chunk=0, never=None, rng=None, verbose=False, vec=hz.VEC_GENERATE):
    """One call against imd_contract_packed + imd_pack and the oracle (the module doc)."""
    rng = rng or random.Random(0)
    bufA, baseA = tc.scatter(TA, A, tc.gen(rng, (tc.buffer_for(A)[0],), "uniform"))
    bufB, baseB = tc.scatter(TB, B, tc.gen(rng, (tc.buffer_for(B)[0],), "uniform"))
    lenC, baseC = tc.buffer_for(Cd)
    T = (o.Tensor(bufA.tolist(), baseA, A), o.Tensor(bufB.tolist(), baseB, B))
    ods = tp.pack_descs(A, B, Cd, o.EMULATE, N, "RN", which, order) if which else [None, None]
    made = [o.pack(T[x], ods[x]) if ods[x] is not None else None for x in (0, 1)]
    datas = list(made)
    for x, rows in (never or {}).items():
        datas[x] = tp.never_packed(ods[x], datas[x], rows, rng)
    Tw = tuple(o.Tensor(None, t.base, t.desc) if c in drop else t for c, t in zip("AB", T))
    packs = tuple(o.PackedOperand(ods[x], datas[x]) if ods[x] is not None else None for x in (0, 1))
    t0 = time.time()
    trace = {}
    want = o.contract_to_pack(Tw[0], Tw[1], Cd, pd, N, g or None, packs=packs if which else None,
                              trace=trace)
    t_oracle = time.time() - t0
    pv = o.pack_lower(pd)
    tA, tB, tC = (hz.make_tensor(d.extent, d.stride, d.label) for d in (A, B, Cd))
    rdesc = hz.make_pack_desc(pd)
    pk_arg, keep = tp.packing_arg(ods)
    st, q = query(lib, tA, tB, tC, N, g, hz.RN, hz.EMULATE, pk_arg if which else None, rdesc, vec)
    if st != "SUCCESS" or q.pack_bytes != len(want) or q.pack_bytes != pv.pack_bytes:
        raise Fail(f"{name}: imd_output_pack_layout {st} reason {REASONS[q.reason]} pack_bytes "
                   f"{q.pack_bytes}, oracle {len(want)}")
    pb, wsb = q.pack_bytes, q.ws_bytes
    dA, dB = cuda.malloc(bufA.nbytes), cuda.malloc(bufB.nbytes)
    cuda.upload(dA, bufA)
    cuda.upload(dB, bufB)
    pA, pB = dA.value + 8 * baseA, dB.value + 8 * baseB
    handles, dPs, pbs = [None, None], [None, None], [0, 0]
    allocs = []
    st_r, rh = lib.pack_create(rdesc)
    if st_r != "SUCCESS":
        raise Fail(f"{name}: imd_pack_create(reader) {st_r}")
    plan = None
    try:
        for x in (0, 1):
            if ods[x] is not None:
                handles[x], dPs[x], pbs[x] = tp.device_pack(lib, cuda, ods[x], made[x], (pA, pB)[x],
                                                            f"{name} [pack {'AB'[x]}]")
                if datas[x] is not made[x]:
                    cuda.upload_raw(dPs[x].value + GUARD, np.frombuffer(bytes(datas[x]), np.uint8))
        if k_chunk:
            lib.set_limits(k_chunk=k_chunk)
        try:
            st, plan = lib.plan_create_packed(tA, tB, tC, N, handles[0], handles[1], g, hz.RN,
                                              hz.EMULATE, vec)
        finally:
            if k_chunk:
                lib.set_limits()
        if st != "SUCCESS":
            raise Fail(f"{name}: imd_plan_create_packed {st}")
        opA = hz.Operand(None if "A" in drop else pA, dPs[0].value + GUARD if dPs[0] else None,
                         pbs[0], handles[0])
        opB = hz.Operand(None if "B" in drop else pB, dPs[1].value + GUARD if dPs[1] else None,
                         pbs[1], handles[1])
        dP, dW = cuda.malloc(pb + 2 * GUARD), cuda.malloc(wsb + 2 * GUARD)
        allocs += [dP, dW]
        if tc.POISON:   # IMD_TEST_POISON=0 (initcheck): fresh memory, so a read of an unwritten byte is reported
            cuda.memset(dP, POISON_P, pb + 2 * GUARD)
            cuda.memset(dW, POISON_W, wsb + 2 * GUARD)
        a0, l0 = lib.alloc_count(), lib.launch_count()
        if lib.has_test_hooks:
            k6_launches(lib)
            lib.lib.imd_test_k6s_launch_count(1)
        st = to_pack(lib, plan, opA, opB, rh, dP.value + GUARD, pb, dW.value + GUARD, wsb)
        if st != "SUCCESS":
            raise Fail(f"{name}: imd_contract_to_pack {st}")
        if a0 is not None and lib.alloc_count() != a0:
            raise Fail(f"{name}: imd_contract_to_pack allocated")
        if l0 is not None and lib.has_test_hooks:
            # imd_contract_packed's launches with K5 (and k5_nan) replaced by K6P, K6 and K6X: the
            # query's kernel_launches. The query counts at the production limits, so it is compared
            # only when no test limit (k_chunk) changed the plan's K chunks.
            want_l = lib.plan_kernels(plan)[1] - (2 if which else 1) + 3
            if lib.launch_count() - l0 != want_l or (not k_chunk and q.kernel_launches != want_l):
                raise Fail(f"{name}: {lib.launch_count() - l0} launches, query {q.kernel_launches}, "
                           f"expected {want_l}")
        cuda.sync()
        got = download(cuda, dP.value, pb + 2 * GUARD)
        wsg = download(cuda, dW.value, wsb + 2 * GUARD)
        if tc.POISON and ((got[:GUARD] != POISON_P).any() or (got[GUARD + pb:] != POISON_P).any()):
            raise Fail(f"{name}: bytes outside [packed, packed + pack_bytes) were written")
        if tc.POISON and ((wsg[:GUARD] != POISON_W).any() or (wsg[GUARD + wsb:] != POISON_W).any()):
            raise Fail(f"{name}: bytes outside [ws, ws + ws_bytes) were written")
        got = got[GUARD:GUARD + pb]
        # K6P's state after the writer's regions (§4a): ts (the last 256 bytes), and K6's marks
        # tm: the model's at K6's lanes and group (all rows when ts sends them, or the hook)
        img, rows = wsg[GUARD:GUARD + wsb], pv.b * pv.r
        ts = img[wsb - 256:wsb - 240].view(np.int32)
        tm_at = wsb - 256 - -(-rows // 256) * 256
        wsim = tpk.ws_from_trace(trace, N)
        er, emax, bad = tpk.k6p_state(wsim["sigma"], wsim["tau"], wsim["fA"], wsim["fB"])
        flagged = int(any(wsim["fA"]) or any(wsim["fB"]))
        if list(ts) != [er, emax, flagged, 0]:
            raise Fail(f"{name}: ts {list(ts)}, expected {[er, emax, flagged, 0]}")
        marks = []
        model = tpk.contract_to_pack(trace["view"], Cd.label, pv, pd.tensor.label, wsim, lanes=tpk.K6_LANES,
                                     group=tpk.K6_GROUP, mark_all=MARK_ALL, marks=marks)
        rv, kv = tpk.index_vectors(trace["view"], Cd.label, pv, pd.tensor.label)
        if lib.has_test_hooks:
            # K6's index layout: the group records tg where spec/to_pack.py's rule says they fit
            # (word and shifted loads; the hook can force tv), else the vectors tv
            k6 = k6_launches(lib)
            (ld, ix), = k6 if len(k6) == 1 and sum(k6.values()) == 1 else [(None, None)]
            want_ix = "tg" if ld != "byte" and not FORCE_TV[0] and tpk.k6_group_records(kv) else "tv"
            if ld is None or ix != want_ix:
                raise Fail(f"{name}: K6 launches {k6}, expected one with index {want_ix}")
            STATS["k6_index"].add((ld, ix))
            small, want_small = lib.lib.imd_test_k6s_launch_count(1), int(N <= tpk.SMALL_N_MAX)  # which row kernel ran
            if small != want_small:
                raise Fail(f"{name}: N={N}, {small} launches of K6S, expected {want_small}")
            STATS["small_paths"].update([(ld, ix, pv.k > 4 * tpk.K6_LANES)] * small)
            # host API 27: the query's load is the kernel's, and its records are the index K6 reads
            # without the test hook; both are spec/to_pack.py to_pack_load's
            sl, sr = tpk.to_pack_load(trace["view"], Cd.label, pv, pd.tensor.label)
            want_rec = int(ld != "byte" and tpk.k6_group_records(kv))  # the hook FORCE_TV aside
            if (K6_LOADS[q.load], q.records) != (ld, want_rec) or (K6_LOADS[sl], int(sr)) != (ld, want_rec):
                raise Fail(f"{name}: query load {K6_LOADS[q.load]} records {q.records}, K6 ran {ld} {ix}, "
                           f"spec {K6_LOADS[sl]} {int(sr)}")
            STATS["query_loads"].add(ld)
        # K6's loads (the launcher's rule, seen in the index vectors): Shift when the first run of
        # k-bar (h, 0, h) has length >= 4, Word when moreover every group is aligned and in a run
        run = next((h for h in range(1, pv.k) if tuple(kv[h]) != (kv[0][0] + h, kv[0][1], kv[0][2] + h)), pv.k)
        load = "byte"
        if pv.k % 4 == 0 and all(r[0] % 4 == 0 for r in rv) and all(
                kv[h][0] == kv[h - h % 4][0] + h % 4 and kv[h][0] % 4 == h % 4 and kv[h][1] == kv[h - h % 4][1]
                and kv[h][2] == kv[h - h % 4][2] + h % 4 for h in range(pv.k)):
            STATS["word_cases"] += 1   # four consecutive k-bar are four aligned consecutive W bytes
            load = "word"
        elif run >= 4:
            STATS["shift_cases"] += 1
            load = "shift"
        if pv.k > 4 * tpk.K6_LANES:   # a thread takes more than one group: K6's multi-step paths
            STATS["long_loads"].add(load)
        tm = img[tm_at:tm_at + rows]
        if set(np.nonzero(tm)[0].tolist()) != set(marks) or ((tm != 0) & (tm != 1)).any():
            raise Fail(f"{name}: K6 marked rows {np.nonzero(tm)[0].tolist()[:8]} ({int((tm != 0).sum())}), "
                       f"spec/to_pack.py {sorted(marks)[:8]} ({len(marks)})")
        if bad or MARK_ALL:
            STATS["rows_ts"] += len(marks)
        else:
            STATS["rows_undecided"] += len(marks)
            SUITE_UNDECIDED[CURRENT[0]] = SUITE_UNDECIDED.get(CURRENT[0], 0) + len(marks)
        # the GPU's two calls: imd_contract_packed into C, then imd_pack(reader, C)
        dC = cuda.malloc(8 * lenC)
        allocs.append(dC)
        cuda.memset(dC, 0x7F, 8 * lenC)
        st = lib.contract_packed(plan, 1.0, opA, opB, 0.0, dC.value + 8 * baseC, dW.value + GUARD, wsb)
        if st != "SUCCESS":
            raise Fail(f"{name}: imd_contract_packed {st}")
        _, pws = lib.pack_bytes(rh)
        dP2, dPW = cuda.malloc(pb), cuda.malloc(max(pws, 1))
        allocs += [dP2, dPW]
        st = lib.pack(rh, dC.value + 8 * baseC, dP2.value, pb, dPW.value if pws else None, pws)
        if st != "SUCCESS":
            raise Fail(f"{name}: imd_pack(reader) {st}")
        cuda.sync()
        two = download(cuda, dP2.value, pb)
        want = np.frombuffer(bytes(want), dtype=np.uint8)
        regs = {nm: off for nm, (off, _) in pv.regs.items()}
        model = np.frombuffer(bytes(model), dtype=np.uint8)
        for what, ref in (("imd_contract_packed + imd_pack", two), ("the oracle", want),
                          ("spec/to_pack.py", model)):
            bad = np.nonzero(got != ref)[0]
            if len(bad):
                i = int(bad[0])
                raise Fail(f"{name}: {len(bad)}/{pb} bytes differ from {what}; first at {i} "
                           f"(regions {regs}): {got[i]} against {ref[i]}")
        # inputs unchanged
        for d, buf in ((dA, bufA), (dB, bufB)):
            back = np.empty_like(buf)
            cuda.download(back, d)
            if not np.array_equal(back.view(np.uint64), buf.view(np.uint64)):
                raise Fail(f"{name}: an FP64 operand changed")
        for x in (0, 1):
            if ods[x] is not None:
                tp.check_packed_bytes(cuda, dPs[x], pbs[x], datas[x], f"{name} [pack {'AB'[x]}]")
        fl = got[regs["flag"]:regs["flag"] + rows]
        sg = got[regs["sig"]:regs["sig"] + 2 * rows].view(np.int16)
        STATS["flag1_rows"] += int((fl == 1).sum())
        STATS["zero_rows"] += int(((fl == 0) & (sg == 0)).sum())
        STATS["rows"] += rows
        STATS["bytes"] += pb
        STATS["formats"].add(pv.k_hat % 64 == 0 and pv.k > 96)
        STATS["roles"] |= set((trace.get("packed") or {}).get("packed_roles", ()))
        STATS["cases"] += 1
        del keep
    finally:
        for d in allocs + [dA, dB] + [d for d in dPs if d is not None]:
            cuda.free(d)
        for h in handles + [rh]:
            if h is not None:
                lib.pack_destroy(h)
        if plan is not None:
            lib.plan_destroy(plan)
    if verbose:
        v = trace.get("view")
        print(f"  ok  {name}: N={N} m={v.m} n={v.n} k={v.k} b={v.b} swap={v.swapped} reader b={pv.b} "
              f"r={pv.r} k={pv.k} k_hat={pv.k_hat} ({pb} bytes; oracle {t_oracle:.2f}s)", flush=True)


# ---------------------------------------------------------------------------------------
# Suites
# ---------------------------------------------------------------------------------------

def suite_exact(lib, cuda, verbose):
    rng = random.Random(135)

    def T(ext, lab, order=None, neg=0.0, pad=0.0):
        return o.Desc(ext, tc.layout(rng, ext, order=order, neg=neg, pad=pad), lab)

    # Matrices: every N, packings, the role swap (C i-fastest), the reader's K = j (rows i), i
    # (rows j), or both (one row); data of every kind.
    for t in range(28):
        N = 2 + t % 7
        m, n = rng.randint(2, 21), rng.randint(2, 21)   # the reader's k is m, n or m n: >= 2
        k = rng.choice((2, 3, 17, 40, 100, 150))
        A, B, Cd = tc.matrix(rng, m, n, k, c_jfast=rng.random() < 0.6, neg=0.2, pad=0.2)
        kind = rng.choice(("uniform", "phi", "wide", "ints", "huge", "tiny"))
        TA, TB = tc.gen(rng, (m, k), kind), tc.gen(rng, (k, n), kind)
        if t % 4 == 1:
            tc.inject(rng, TA if rng.random() < 0.5 else TB, 0.03)
        if t % 5 == 2:
            TA[rng.randrange(m)] = 0.0
        Kp = ((1,), (0,), (0, 1), (1, 0))[t % 4]
        pd = reader(Cd, N, Kp, order="GIVEN" if t % 3 == 0 else "AUTO",
                    rows_order=[p for p in (0, 1) if p not in Kp])
        which = ("", "A", "B", "AB")[(t // 2) % 4]
        run_case(lib, cuda, f"matrix[{t}] {kind} {which or 'in-line'}", A, B, Cd, TA, TB, N, pd,
                 which, order=("desc_for", "auto")[t % 2], g=rng.choice((0, 1, rng.randint(1, N))),
                 k_chunk=64 if k == 150 and t % 2 else 0, rng=rng, verbose=verbose)

    # Tensors: batches, permuted and padded C, the swap, readers over every split of C's modes.
    m, n, k, b = 5, 7, 19, 3
    cases = [
        ("ikl,kjl->ijl", T([m, k, b], [I, K, L]), T([k, n, b], [K, J, L]), T([m, n, b], [I, J, L])),
        ("ikl,kjl->ijl (neg/pad)", T([m, k, b], [I, K, L], neg=0.5, pad=0.5),
         T([k, n, b], [K, J, L], neg=0.5, pad=0.5), T([m, n, b], [I, J, L], neg=0.5, pad=0.5)),
        ("kai,bkj->jbai (swap)", T([k, 3, m], [K, X, I]), T([2, k, n], [Y, K, J]),
         T([n, 2, 3, m], [J, Y, X, I])),
        ("acQ,bdQ->acbd", T([3, 4, 23], [I, X, K]), T([2, 5, 23], [J, Y, K]),
         T([3, 4, 2, 5], [I, X, J, Y])),
        ("acQ,bdQ->abcd (ladder-like)", T([6, 5, 30], [I, X, K]), T([4, 7, 30], [J, Y, K]),
         T([6, 4, 5, 7], [I, J, X, Y])),
        ("ikl,kjl->lji (C l outer)", T([m, k, 4], [I, K, L]), T([k, n, 4], [K, J, L]),
         T([4, n, m], [L, J, I], order=[2, 1, 0])),
        ("ik1j (extent-1 modes)", T([m, 1, k], [I, Z, K]), T([k, 1, n], [K, Y, J]),
         T([m, 1, n], [I, Y, J])),
    ]
    for ci, (nm, A, B, Cd) in enumerate(cases):
        splits = [random_reader(rng, Cd, 0) for _ in range(4)]
        for si, sp in enumerate(splits):
            N = rng.choice((2, 3, 4, 5, 6, 7, 8))
            pd = o.PackDesc(sp.tensor, N, "RN", sp.order, sp.contracted, sp.batch, sp.rows)
            kind = ("phi", "wide", "ints", "uniform")[(ci + si) % 4]
            TA, TB = tc.gen(rng, A.extent, kind), tc.gen(rng, B.extent, kind)
            if (ci + si) % 3 == 0:
                tc.inject(rng, TA, 0.02)
            which = ("", "A", "B", "AB")[(ci + si) % 4]
            run_case(lib, cuda, f"{nm} reader[{si}] K={sp.contracted} L={sp.batch} {which or 'in-line'}",
                     A, B, Cd, TA, TB, N, pd, which, order=("desc_for", "auto")[si % 2],
                     g=rng.choice((0, 1)), rng=rng, verbose=verbose)

    # Reader rows of k not a multiple of 16 / 64, k > 96 (k_hat a multiple of 64), r not a
    # multiple of 16, and K across the writer's I, J and L modes.
    A, B, Cd = T([13, 9, 3], [I, K, L]), T([9, 11, 3], [K, J, L]), T([13, 11, 3], [I, J, L])
    for N, Kp, Lp in ((8, (0, 1), ()), (5, (1, 2), ()), (3, (0, 2), (1,)), (7, (0, 1, 2), ())):
        TA, TB = tc.gen(rng, A.extent, "phi"), tc.gen(rng, B.extent, "phi")
        run_case(lib, cuda, f"long rows K={Kp} L={Lp} N={N}", A, B, Cd, TA, TB, N,
                 reader(Cd, N, Kp, Lp), "AB" if N == 5 else "", rng=rng, verbose=verbose)

    # Rows longer than one K6 step (4 x 256 k-bar), so each thread loops: the byte loads (the
    # reader's K is the writer's i), the word loads (K = j, extent a multiple of 4), the shifted
    # loads (K = j of extent 6001, and the ladder-like c d with d = 30 and misaligned groups).
    for nm, (m, n, k), Kp, N in (("bytes", (5000, 3, 4), (0,), 8), ("words", (3, 8192, 4), (1,), 8),
                                 ("shift", (3, 6001, 4), (1,), 5)):
        A, B, Cd = tc.matrix(rng, m, n, k, c_jfast=True)
        TA, TB = tc.gen(rng, (m, k), "wide"), tc.gen(rng, (k, n), "wide")
        run_case(lib, cuda, f"long {nm} k-bar={(m, n)[Kp[0]]} N={N}", A, B, Cd, TA, TB, N, reader(Cd, N, Kp),
                 rng=rng, verbose=verbose)
    A, B, Cd = T([2, 150, 8], [I, X, K]), T([3, 30, 8], [J, Y, K]), T([2, 3, 150, 30], [I, J, X, Y])
    TA, TB = tc.gen(rng, A.extent, "phi"), tc.gen(rng, B.extent, "phi")
    run_case(lib, cuda, "long shift ladder-like K=(c, d) d=30", A, B, Cd, TA, TB, 8,
             reader(Cd, 8, (2, 3), rows_order=[0, 1]), rng=rng, verbose=verbose)
    # Shifted loads (K = (c, d), d not a multiple of 4) where n = c d is a multiple of 16: the last
    # group of the last row is aligned, so its unused second word is the 4 bytes after W, the guard
    # wg. W = N m n bytes ends off (720, 1200) and on (3072) a multiple of 256; under initcheck
    # (IMD_TEST_POISON=0) a guard left unwritten is reported.
    for m, c, d, N in ((5, 8, 6, 3), (3, 16, 5, 5), (8, 16, 3, 8)):
        A, B = T([m, 7], [I, K]), T([7, c, d], [K, J, Y])
        Cd = T([m, c, d], [I, J, Y])
        TA, TB = tc.gen(rng, A.extent, "phi"), tc.gen(rng, B.extent, "phi")
        run_case(lib, cuda, f"shift to W's end m={m} K=(c, d)=({c}, {d}) N={N}", A, B, Cd, TA, TB, N,
                 reader(Cd, N, (1, 2)), rng=rng, verbose=verbose)
    # The same loads through K6S (N <= 6), which has loops of its own; own random numbers, so the cases below stay as they were.
    rng2 = random.Random(3301)
    for nm, (m, n, k), Kp, N in (("bytes", (5000, 3, 4), (0,), 6), ("bytes", (5000, 3, 4), (0,), 4), ("words", (3, 8192, 4), (1,), 6),
                                 ("words", (3, 8192, 4), (1,), 3)):
        A, B, Cd = tc.matrix(rng2, m, n, k, c_jfast=True)
        TA, TB = tc.gen(rng2, (m, k), "wide"), tc.gen(rng2, (k, n), "wide")
        run_case(lib, cuda, f"long {nm} k-bar={(m, n)[Kp[0]]} N={N}", A, B, Cd, TA, TB, N, reader(Cd, N, Kp),
                 rng=rng2, verbose=verbose)
    if not MARK_ALL and STATS["long_loads"] != {"byte", "word", "shift"}:
        raise Fail(f"long rows: K6's loads {sorted(STATS['long_loads'])}, not byte, word and shift")
    # Both of K6's index layouts on the word and shifted loads: the long rows and a group that reads
    # the guard again, with the test hook keeping the vectors tv where the records tg fit (no case
    # here has an entry past int32: that needs a W plane over 2 GB).
    if lib.has_test_hooks:
        FORCE_TV[0] = lib.lib.imd_test_set_to_pack_vectors(1) == 0
        try:
            for (m, n, k), N in (((3, 8192, 4), 8), ((3, 6001, 4), 5)):
                A, B, Cd = tc.matrix(rng, m, n, k, c_jfast=True)
                TA, TB = tc.gen(rng, (m, k), "wide"), tc.gen(rng, (k, n), "wide")
                run_case(lib, cuda, f"long k-bar={n} N={N}, index tv", A, B, Cd, TA, TB, N, reader(Cd, N, (1,)),
                         rng=rng, verbose=verbose)
            A, B, Cd = tc.matrix(rng2, 3, 8192, 4, c_jfast=True)   # K6S, word load
            run_case(lib, cuda, "long k-bar=8192 N=4, index tv", A, B, Cd, tc.gen(rng2, (3, 4), "wide"), tc.gen(rng2, (4, 8192), "wide"), 4,
                     reader(Cd, 4, (1,)), rng=rng2, verbose=verbose)
            A, B = T([5, 7], [I, K]), T([7, 8, 6], [K, J, Y])
            Cd = T([5, 8, 6], [I, J, Y])
            TA, TB = tc.gen(rng, A.extent, "phi"), tc.gen(rng, B.extent, "phi")
            run_case(lib, cuda, "shift to W's end K=(8, 6) N=3, index tv", A, B, Cd, TA, TB, 3,
                     reader(Cd, 3, (1, 2)), rng=rng, verbose=verbose)
        finally:
            lib.lib.imd_test_set_to_pack_vectors(0)
            FORCE_TV[0] = False
        both = {(ld, ix) for ld in ("word", "shift") for ix in K6_INDEX}
        if not both <= STATS["k6_index"]:
            raise Fail(f"K6's index layouts: {sorted(STATS['k6_index'])} lack {sorted(both - STATS['k6_index'])}")
        both = {(ld, ix, True) for ld in ("word", "shift") for ix in K6_INDEX} | {("byte", "tv", True)}
        if tpk.SMALL_N_MAX and not both <= STATS["small_paths"]:
            raise Fail(f"K6S's paths on long rows lack {sorted(both - STATS['small_paths'])}")

    # Several K chunks and residue groups (writer k = 300, K_c 64, g < N).
    A, B, Cd = tc.matrix(rng, 9, 12, 300)
    TA, TB = tc.gen(rng, (9, 300), "phi"), tc.gen(rng, (300, 12), "phi")
    for N, g, which in ((8, 3, ""), (6, 2, "A"), (4, 1, "AB")):
        run_case(lib, cuda, f"K chunks g={g} N={N} {which or 'in-line'}", A, B, Cd, TA, TB, N,
                 reader(Cd, N, (1,)), which, g=g, k_chunk=64, rng=rng, verbose=verbose)

    # Scale steps and ties: integer products and powers of two put a' on halves (ties to even)
    # and rows on the boundaries of the shift rule; whole-row zeros; one dominant element.
    m, n, k = 12, 20, 8
    A, B, Cd = tc.matrix(rng, m, n, k, c_jfast=True)
    for t in range(6):
        TA = np.array([[float(rng.choice((0, 1, -1, 2, 3, 4, -8, 0.5))) * 2.0**rng.randint(-3, 3)
                        for _ in range(k)] for _ in range(m)])
        TB = np.array([[float(rng.choice((0, 1, -1, 3, 0.25))) for _ in range(n)] for _ in range(k)])
        TA[t % m] = 0.0
        TB[:, (3 * t) % n] = 0.0
        TB[rng.randrange(k), rng.randrange(n)] = 2.0**rng.randint(5, 40)
        run_case(lib, cuda, f"ties[{t}]", A, B, Cd, TA, TB, 2 + t, reader(Cd, 2 + t, (1,) if t % 2 else (0,)),
                 rng=rng, verbose=verbose)

    # Extreme shifts: rows and columns scaled far apart, so E spans hundreds of binades;
    # outputs that overflow (Inf: flag 1) and that are subnormal.
    m, n, k = 10, 9, 6
    A, B, Cd = tc.matrix(rng, m, n, k)
    for t, (ea, eb) in enumerate(((500, 500), (-540, -530), (1000, -1000), (-1060, 30))):
        TA = tc.gen(rng, (m, k), "uniform") * np.array([[2.0**(ea * (i % 2))] for i in range(m)])
        TB = tc.gen(rng, (k, n), "uniform") * np.array([[2.0**(eb * (j % 3 == 0)) for j in range(n)]])
        run_case(lib, cuda, f"extreme shifts[{t}] 2^{ea}, 2^{eb}", A, B, Cd, TA, TB, 8,
                 reader(Cd, 8, (0, 1) if t % 2 else (1,)), "B" if t == 2 else "", rng=rng,
                 verbose=verbose)

    # Packed operands without their FP64 data (§6b.12), and rows never packed (flag 2): the
    # writer's flags give flag 1 in every reader row they meet.
    A, B, Cd = tc.matrix(rng, 11, 8, 37)
    for t, (which, drop, never) in enumerate((("A", "A", None), ("AB", "AB", None),
                                              ("B", "B", {1: [2, 5]}), ("AB", "", {0: [0], 1: [7]}))):
        TA, TB = tc.gen(rng, (11, 37), "phi"), tc.gen(rng, (37, 8), "phi")
        if t % 2 == 0:
            tc.inject(rng, TA, 0.02)
        run_case(lib, cuda, f"nodata[{t}] packed {which} dropped {drop or '-'} never {never}", A, B,
                 Cd, TA, TB, 7, reader(Cd, 7, (0,) if t % 2 else (1,)), which, drop=drop,
                 never=never, rng=rng, verbose=verbose)

    # The resident vectors of the writer (no K0): the same bytes.
    A, B, Cd = tc.matrix(rng, 7, 9, 33)
    TA, TB = tc.gen(rng, (7, 33), "phi"), tc.gen(rng, (33, 9), "phi")
    run_case(lib, cuda, "vec resident", A, B, Cd, TA, TB, 6, reader(Cd, 6, (1, 0)), "A", rng=rng,
             verbose=verbose, vec=hz.VEC_RESIDENT)


def suite_steps(lib, cuda, verbose):
    """Rows on a step of the shift rule: one nonzero D = (2T - kappa) 2^j (the norm at which sigma'
    changes, spec/test_to_pack.py "norm on a step"), and next to it, (2T - kappa) 2^j + delta 2^(j - s).
    The interval straddles the step for the rows on it, so K6 must leave some to K6X; every byte and
    the marks are checked by run_case. Then random rows of several shapes and data, which K6
    decides (the undecided count is reported). And K6's two doubles against the model's."""
    rng = random.Random(1355)
    if lib.has_test_hooks:
        out = (C.c_double * 2)()
        for N in range(2, 9):
            c = tpk.Const(N)
            for k in sorted({1, 2, 3, 4, 15, 16, 17, 94080, 2**20 - 1, 2**24, rng.randint(1, 2**24)}):
                if tpk.ceil_sqrt(k) >= c.T:      # refused by the plan's RN acceptance (kappa >= T)
                    if lib.lib.imd_test_to_pack_doubles(N, k, out) != 1:
                        raise Fail(f"to_pack_doubles N={N} k={k}: kappa >= T accepted")
                    continue
                if lib.lib.imd_test_to_pack_doubles(N, k, out) != 0 or (out[0], out[1]) != tpk.plan_doubles(c, k):
                    raise Fail(f"to_pack_doubles N={N} k={k}: {(out[0], out[1])}, model {tpk.plan_doubles(c, k)}")
        for bad_arg in ((1, 5), (9, 5), (8, 0), (8, 2**24 + 1)):
            if lib.lib.imd_test_to_pack_doubles(*bad_arg, out) != 1:
                raise Fail(f"to_pack_doubles {bad_arg}: accepted")
        if verbose:
            print("  ok  K6's doubles rho and Ahat equal spec/to_pack.py plan_doubles", flush=True)
    before = STATS["rows_undecided"]
    for t in range(14):
        N = 2 + t % 7
        c = tpk.Const(N)
        m, n = rng.choice((8, 12, 20)), rng.choice((1, 3, 4, 5, 9, 16, 40))
        n = max(n, 2)
        A, B, Cd = tc.matrix(rng, m, n, 2, c_jfast=t % 3 != 2)
        base = 2 * c.T - tpk.ceil_sqrt(n)
        TA = np.zeros((m, 2))
        for i in range(m):
            j = rng.randint(-40, 40)
            s_ = rng.choice((0, 0, 0, 4, 8, 12, 16))
            delta = rng.choice((0, 0, -1, 1)) if s_ else 0
            TA[i, 0] = math.ldexp(base * 2**s_ + delta, j - s_) * rng.choice((1, -1))
        TB = np.zeros((2, n))
        TB[0, rng.randrange(n)] = 1.0
        if t % 2:
            TB[1, rng.randrange(n)] = 2.0**rng.randint(-200, -120)   # one tiny second element in some rows
            TA[:, 1] = [rng.choice((0.0, 1.0)) for _ in range(m)]
        run_case(lib, cuda, f"steps[{t}] N={N} n={n}", A, B, Cd, TA, TB, N, reader(Cd, N, (1,)),
                 rng=rng, verbose=verbose)
    # Long rows on a step (k-bar 4890 > one K6 step, shifted loads): the multi-step sum must mark
    # them as the model does. ceil_sqrt(4890) = 70; with an odd ceil_sqrt (as at 4998) these rows
    # are all decided.
    N, m, n = 8, 12, 4890
    c = tpk.Const(N)
    A, B, Cd = tc.matrix(rng, m, n, 2, c_jfast=True)
    base = 2 * c.T - tpk.ceil_sqrt(n)
    TA = np.zeros((m, 2))
    for i in range(m):
        s_ = rng.choice((0, 4, 8))
        TA[i, 0] = math.ldexp(base * 2**s_ + (rng.choice((-1, 0, 1)) if s_ else 0), rng.randint(-40, 40) - s_)
    TB = np.zeros((2, n))
    TB[0, rng.randrange(n)] = 1.0
    u0 = STATS["rows_undecided"]
    run_case(lib, cuda, f"steps long N={N} n={n}", A, B, Cd, TA, TB, N, reader(Cd, N, (1,)), rng=rng,
             verbose=verbose)
    if not MARK_ALL and STATS["rows_undecided"] == u0:
        raise Fail("steps long: K6 decided every row on a step; none reached K6X")
    if not MARK_ALL and STATS["rows_undecided"] == before:
        raise Fail("steps: K6 decided every row on a step; none reached K6X")
    SUITE_UNDECIDED["steps (on a step)"] = STATS["rows_undecided"] - before
    CURRENT[0] = "steps (random)"
    for t in range(12):
        N = 2 + t % 7
        m, n, k = rng.choice((16, 33, 64)), rng.choice((16, 40, 64, 100)), rng.choice((7, 64, 300))
        A, B, Cd = tc.matrix(rng, m, n, k, c_jfast=t % 4 != 3)
        kind = ("uniform", "phi", "wide", "ints")[t % 4]
        TA, TB = tc.gen(rng, (m, k), kind), tc.gen(rng, (k, n), kind)
        run_case(lib, cuda, f"random[{t}] {kind} N={N}", A, B, Cd, TA, TB, N,
                 reader(Cd, N, ((1,), (0,), (0, 1))[t % 3]), rng=rng, verbose=verbose)


def suite_api(lib, cuda, verbose):
    rng = random.Random(1350)
    m, n, k = 6, 9, 20
    A, B, Cd = tc.matrix(rng, m, n, k, c_jfast=True)
    tA, tB, tC = (hz.make_tensor(d.extent, d.stride, d.label) for d in (A, B, Cd))

    def refused(name, pd, N=8, rnd=hz.RN, mode=hz.EMULATE, tens=(tA, tB, tC), want=None, plan_N=None):
        """The query's status and reason, the call's status, and nothing written."""
        rdesc = hz.make_pack_desc(pd)
        st, q = query(lib, *tens, plan_N or N, 0, rnd, mode, None, rdesc)
        if (st, REASONS[q.reason]) != want:
            raise Fail(f"{name}: query {st} {REASONS[q.reason]}, expected {want}")
        sp, plan = lib.plan_create(*tens, plan_N or N, 0, rnd, mode)
        if sp != "SUCCESS":
            raise Fail(f"{name}: imd_plan_create {sp}")
        sr, rh = lib.pack_create(rdesc)
        if sr != "SUCCESS":
            raise Fail(f"{name}: imd_pack_create {sr}")
        dP, dW, dX = cuda.malloc(1 << 16), cuda.malloc(1 << 16), cuda.malloc(1 << 16)
        try:
            cuda.memset(dP, POISON_P, 1 << 16)
            cuda.memset(dW, POISON_W, 1 << 16)
            op = hz.Operand(dX.value, None, 0, None)
            got = to_pack(lib, plan, op, op, rh, dP.value + 256, (1 << 16) - 512, dW.value + 256,
                          (1 << 16) - 512)
            cuda.sync()
            if got != want[0]:
                raise Fail(f"{name}: imd_contract_to_pack {got}, the query {want[0]}")
            if (download(cuda, dP.value, 1 << 16) != POISON_P).any() or \
                    (download(cuda, dW.value, 1 << 16) != POISON_W).any():
                raise Fail(f"{name}: a refused call wrote")
        finally:
            for d in (dP, dW, dX):
                cuda.free(d)
            lib.pack_destroy(rh)
            lib.plan_destroy(plan)
        STATS["refusals"].add(want[1])
        if verbose:
            print(f"  ok  {name}: {want}", flush=True)

    refused("MODULI (N = 9)", reader(Cd, 9, (1,)), N=9, want=("NOT_SUPPORTED", "MODULI"))
    refused("MODULI (reader N 7, plan 8)", reader(Cd, 7, (1,)), plan_N=8, want=("NOT_SUPPORTED", "MODULI"))
    refused("ROUNDING (plan TRUNC)", reader(Cd, 8, (1,)), rnd=hz.TRUNC, want=("NOT_SUPPORTED", "ROUNDING"))
    refused("ROUNDING (reader TRUNC)", reader(Cd, 8, (1,), rounding="TRUNC"),
            want=("NOT_SUPPORTED", "ROUNDING"))
    refused("NO_W (DIRECT)", reader(Cd, 8, (1,)), mode=hz.DIRECT, want=("NOT_SUPPORTED", "NO_W"))
    refused("NO_W (K empty)", reader(Cd, 8, (1,)),
            tens=(hz.make_tensor([m], [1], [I]), hz.make_tensor([n], [1], [J]), tC),
            want=("NOT_SUPPORTED", "NO_W"))
    bad = reader(Cd, 8, (1,))
    bad.tensor.stride[0] += 1
    refused("MODES (a stride)", bad, want=("NOT_SUPPORTED", "MODES"))
    # a label twice: a square C read on its diagonal (imd_pack_layout accepts it, the query does not)
    As, Bs, Cs = tc.matrix(rng, 6, 6, k, c_jfast=True)
    refused("MODES (a label twice)", o.PackDesc(o.Desc([6, 6], list(Cs.stride), [100, 100]), 8, "RN",
                                                "AUTO", [100], [], None),
            tens=tuple(hz.make_tensor(d.extent, d.stride, d.label) for d in (As, Bs, Cs)),
            want=("NOT_SUPPORTED", "MODES"))
    # ROW_LENGTH: a reader row of 4097^2 > 2^24 elements; refused before anything is read
    big = 4097
    Cb = o.Desc([big, big], [big, 1], [I, J])
    refused("ROW_LENGTH", reader(Cb, 8, (0, 1)),
            tens=(hz.make_tensor([big, 2], [2, 1], [I, K]), hz.make_tensor([2, big], [big, 1], [K, J]),
                  hz.make_tensor([big, big], [big, 1], [I, J])),
            want=("NOT_SUPPORTED", "ROW_LENGTH"))

    # The statuses of the call (§6j order), on one legal case.
    N = 8
    TA, TB = tc.gen(rng, (m, k), "phi"), tc.gen(rng, (k, n), "phi")
    bufA, baseA = tc.scatter(TA, A, None)
    bufB, baseB = tc.scatter(TB, B, None)
    pd = reader(Cd, N, (1,))
    rdesc = hz.make_pack_desc(pd)
    st, q = query(lib, tA, tB, tC, N, 0, hz.RN, hz.EMULATE, None, rdesc)
    pb, wsb = q.pack_bytes, q.ws_bytes
    big_alloc = cuda.malloc(1 << 20)
    base = big_alloc.value
    dA, dB = base, base + (64 << 10)                      # FP64 operands
    dP, dW = base + (128 << 10), base + (256 << 10)       # pack, workspace
    cuda.upload_raw(dA, bufA.view(np.uint8))
    cuda.upload_raw(dB, bufB.view(np.uint8))
    sp, plan = lib.plan_create(tA, tB, tC, N)
    sr, rh = lib.pack_create(rdesc)
    try:
        opA, opB = hz.Operand(dA + 8 * baseA, None, 0, None), hz.Operand(dB + 8 * baseB, None, 0, None)

        def call(name, want, plan_=plan, a=opA, b=opB, r=rh, P=dP, Pb=pb, W=dW, Wb=wsb, nothing=True):
            cuda.memset(big_alloc, POISON_P, 1 << 20)
            cuda.upload_raw(dA, bufA.view(np.uint8))
            cuda.upload_raw(dB, bufB.view(np.uint8))
            got = to_pack(lib, plan_, a, b, r, P, Pb, W, Wb)
            cuda.sync()
            if got != want:
                raise Fail(f"api {name}: {got}, expected {want}")
            if nothing:
                img = download(cuda, base, 1 << 20)
                if (img[128 << 10:] != POISON_P).any():
                    raise Fail(f"api {name}: the call wrote")
            STATS["statuses"].add(want)
            if verbose:
                print(f"  ok  api {name}: {want}", flush=True)

        call("plan NULL", "INVALID_VALUE", plan_=None)
        call("A NULL", "INVALID_VALUE", a=None)
        call("B NULL", "INVALID_VALUE", b=None)
        call("reader NULL", "INVALID_VALUE", r=None)
        call("packed operand for an in-line slot", "PACK_MISMATCH",
             a=hz.Operand(dA + 8 * baseA, dW, 256, None))
        call("a pack handle for an in-line slot", "PACK_MISMATCH", b=hz.Operand(dB + 8 * baseB, None, 0, rh))
        call("data NULL (in-line)", "INVALID_VALUE", a=hz.Operand(None, None, 0, None))
        call("packed NULL", "INVALID_VALUE", P=None)
        call("ws NULL", "INVALID_VALUE", W=None)
        call("packed over A", "ALIASING", P=dA - 256)
        call("packed over ws", "ALIASING", P=dW + 256)
        call("ws over B", "ALIASING", W=dB - 256)
        call("packed misaligned", "MISALIGNED", P=dP + 8)
        call("ws misaligned", "MISALIGNED", W=dW + 16)
        call("A misaligned", "MISALIGNED", a=hz.Operand(dA + 8 * baseA + 4, None, 0, None))
        call("packed_bytes short", "INSUFFICIENT_WORKSPACE", Pb=pb - 1)
        call("ws_bytes short", "INSUFFICIENT_WORKSPACE", Wb=wsb - 1)
        call("legal", "SUCCESS", nothing=False)
        # an empty output: SUCCESS, nothing touched (no pack bytes, no workspace)
        Ae, Be, Ce = o.Desc([0, k], [k, 1], [I, K]), o.Desc([k, n], [n, 1], [K, J]), o.Desc([0, n], [n, 1], [I, J])
        te = [hz.make_tensor(d.extent, d.stride, d.label) for d in (Ae, Be, Ce)]
        pde = reader(Ce, N, (1,))
        rde = hz.make_pack_desc(pde)
        st, qe = query(lib, *te, N, 0, hz.RN, hz.EMULATE, None, rde)
        if st != "SUCCESS" or qe.pack_bytes or qe.ws_bytes:
            raise Fail(f"api empty output: query {st} {qe.pack_bytes} {qe.ws_bytes}")
        se, plan_e = lib.plan_create(*te, N)
        se2, rh_e = lib.pack_create(rde)
        try:
            call("empty output", "SUCCESS", plan_=plan_e, r=rh_e, P=None, Pb=0, W=None, Wb=0)
        finally:
            lib.pack_destroy(rh_e)
            lib.plan_destroy(plan_e)
    finally:
        lib.pack_destroy(rh)
        lib.plan_destroy(plan)
        cuda.free(big_alloc)

    # A packed slot: its pack must be passed (PACK_MISMATCH without it), not NULL, not short,
    # aligned, and not under the output pack.
    odA = o.pack_desc_for(A, B, Cd, o.EMULATE, 0, N, "RN")
    dXA = cuda.malloc(bufA.nbytes)
    cuda.upload(dXA, bufA)
    hA, dPA, pbA = tp.device_pack(lib, cuda, odA, o.pack(o.Tensor(bufA.tolist(), baseA, A), odA),
                                  dXA.value + 8 * baseA, "api pack A")
    dXB = cuda.malloc(bufB.nbytes)
    cuda.upload(dXB, bufB)
    sp, plan = lib.plan_create_packed(tA, tB, tC, N, hA, None)
    sr, rh = lib.pack_create(rdesc)
    dP, dW = cuda.malloc(pb), cuda.malloc(wsb)
    try:
        pA = dPA.value + GUARD
        opB = hz.Operand(dXB.value + 8 * baseB, None, 0, None)
        for name, a, want, P in (
                ("packed slot without its pack", hz.Operand(dXA.value, None, 0, None), "PACK_MISMATCH", dP.value),
                ("packed slot, packed NULL", hz.Operand(None, None, pbA, hA), "INVALID_VALUE", dP.value),
                ("packed slot, packed short", hz.Operand(None, pA, pbA - 1, hA), "INSUFFICIENT_WORKSPACE", dP.value),
                ("packed slot, misaligned", hz.Operand(None, pA + 16, pbA, hA), "MISALIGNED", dP.value),
                ("output over the input pack", hz.Operand(None, pA, pbA, hA), "ALIASING", pA + 256),
                ("packed slot, data NULL", hz.Operand(None, pA, pbA, hA), "SUCCESS", dP.value)):
            got = to_pack(lib, plan, a, opB, rh, P, pb, dW.value, wsb)
            cuda.sync()
            if got != want:
                raise Fail(f"api {name}: {got}, expected {want}")
            STATS["statuses"].add(want)
            if verbose:
                print(f"  ok  api {name}: {want}", flush=True)
        tp.check_packed_bytes(cuda, dPA, pbA, o.pack(o.Tensor(bufA.tolist(), baseA, A), odA), "api pack A")
    finally:
        for d in (dP, dW, dXA, dXB, dPA):
            cuda.free(d)
        lib.pack_destroy(rh)
        lib.pack_destroy(hA)
        lib.plan_destroy(plan)


SUITES = {"exact": suite_exact, "steps": suite_steps, "api": suite_api}


def main():
    global MARK_ALL
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lib", default=hz.default_lib())
    ap.add_argument("--shim", help="tests/alloc_shim.c, already in LD_PRELOAD")
    ap.add_argument("--suite", action="append", choices=sorted(SUITES))
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--mark-all", action="store_true", help="the test hook: K6 marks every row")
    ap.add_argument("--small", type=int, choices=(0, 1), default=0,
                    help="the test hook: 0 K6S for N <= 6 (the rule), 1 K6 at every N")
    args = ap.parse_args()
    lib, cuda = hz.Library(args.lib), hz.Cuda()
    bind(lib)
    if args.mark_all:
        if not lib.has_test_hooks or lib.lib.imd_test_set_to_pack_mark_all(1) != 0:
            print("FAIL  --mark-all needs a library with the test hooks")
            return 1
        MARK_ALL = True
    if args.small:
        if not lib.has_test_hooks or lib.lib.imd_test_set_to_pack_small(args.small) != 0:
            print("FAIL  --small needs a library with the test hooks")
            return 1
        tpk.SMALL_N_MAX = 0
    if args.shim:
        lib.load_alloc_shim(args.shim)
    t0 = time.time()
    try:
        for s in args.suite or list(SUITES):
            t1 = time.time()
            CURRENT[0] = s
            SUITES[s](lib, cuda, args.verbose)
            print(f"PASS  {s:8s} {time.time() - t1:6.1f}s", flush=True)
    except Fail as e:
        print(f"FAIL  {e}")
        return 1
    print(f"{STATS['cases']} calls, {STATS['bytes']} pack bytes and {STATS['rows']} rows "
          f"({STATS['flag1_rows']} with flag 1, {STATS['zero_rows']} zero) equal to imd_contract_packed "
          f"+ imd_pack and to spec/oracle.py; packed roles {sorted(STATS['roles'])}; k_hat of 64 "
          f"{sorted(STATS['formats'])}; refusals {sorted(STATS['refusals'])}; statuses "
          f"{sorted(STATS['statuses'])} in {time.time() - t0:.1f}s")
    print(f"K6X rows: {STATS['rows_ts']} sent by ts{' or the hook' if MARK_ALL else ''} (a writer flag, E out of "
          f"range), {STATS['rows_undecided']} undecided by K6 {dict(SUITE_UNDECIDED)}; marks equal to spec/to_pack.py "
          f"in every case; {STATS['word_cases']} cases with K6's 4-byte loads possible, "
          f"{STATS['shift_cases']} with shifted loads")
    if STATS["k6_index"]:
        print(f"K6 index layouts equal to spec/to_pack.py k6_group_records: {sorted(STATS['k6_index'])}")
        print(f"query load and records equal to the launch and to spec/to_pack.py to_pack_load on the loads "
              f"{sorted(STATS['query_loads'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
