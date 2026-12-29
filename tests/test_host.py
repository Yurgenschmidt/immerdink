#!/usr/bin/env python3
"""libimmerdink_host (DESIGN §6a) tests: the Python wrapper, the C ABI, the independent
spec (spec/params.py, spec/oracle.py) and real libimmerdink plans must agree exactly.

    python3 tests/test_host.py --host-lib build/libimmerdink_host.so --suite host
    python3 tests/test_host.py --host-lib ... --lib build/libimmerdink.so --suite plan

Suites:
  host  CPU only. On random descriptors (legal and illegal, every vec_mode, mode, rounding,
        g = 1..N): python/immerdink/host.py == direct C calls (own ctypes declarations) ==
        spec: status (oracle.lower + oracle.Plan, incl. the kappa >= T rule), m n k b swap,
        k_hat n_hat kappa, dispatch, groups, K4 chunks and launches (counted here from
        oracle.Plan.groups()), workspace bytes and regions (params.workspace_size /
        region_offsets), plan device bytes (params.plan_device_bytes). Plus the einsum front
        end and g_tradeoff.
  perf  CPU only. The performance model (DESIGN v1.8 §6c): the shipped calibration, format /
        parse round trips, every phase's features == an independent transcription of the
        §6c.1 table, K4 features x the A3 constants == the k4_select estimate, monotonicity,
        statuses, packed predictions, and imd_perf_rank's exact footprints, budget and order.
  plan  GPU. imd_plan_create on random descriptors (also K-chunked, batch-split and
        n-hat-split shapes): the plan's GEMM view, workspace layout, device bytes, K4
        parameter sets and launches, and host payload (test hook imd_test_plan_sizes) ==
        imd_lowering / imd_plan_bytes / imd_workspace_layout.
"""

import argparse
import itertools
import ctypes as C
import dataclasses
import math
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "spec"))
sys.path.insert(0, os.path.join(ROOT, "python"))
import oracle  # noqa: E402
import params  # noqa: E402
from immerdink import host  # noqa: E402

STATUS = host.STATUS
RN, TRUNC = "RN", "TRUNC"
# DESIGN v1.13 §4b: the K-alignment policy the C library runs and the spec side models.
# "AUTO" (the library's rule) unless a test forces A with set_k_align (the C hook
# imd_test_set_k_align and params / oracle.K_ALIGN_POLICY move together).
HOOK = "AUTO"


def set_k_align(a):
    """Force A (16 / 64) or restore AUTO ("AUTO" / 0) in the C library AND in params / oracle,
    so every spec default (k_hat_of, workspace_size, pack_layout, lower_packed) follows."""
    global HOOK
    a = "AUTO" if a in (0, "AUTO") else int(a)
    host.test_set_k_align(0 if a == "AUTO" else a)
    HOOK = params.K_ALIGN_POLICY = oracle.K_ALIGN_POLICY = a


def plan_k_align(k, dispatch):
    """The lowering's k_align (§4b.5): the resolved A of a plan with residue rows (EMULATE),
    16 for NOOP, SCALE, DIRECT and K-empty."""
    return params.k_align_of(k, HOOK) if dispatch == "EMULATE" else 16


class Fail(Exception):
    pass


# ---------------------------------------------------------------------------------------
# Direct C access, declared independently of python/immerdink/host.py.

class CT(C.Structure):
    _fields_ = [("rank", C.c_int32), ("extent", C.c_void_p), ("stride", C.c_void_p),
                ("label", C.c_void_p)]


class CO(C.Structure):   # imd_options_t, host API 16 (struct_size first, filled here)
    _fields_ = [("struct_size", C.c_uint32), ("N", C.c_int32), ("g", C.c_int32),
                ("rnd", C.c_int32), ("mode", C.c_int32), ("vec", C.c_int32),
                ("k4_tune", C.c_int32), ("dtype", C.c_int32), ("compute", C.c_int32),
                ("reserved0", C.c_int32), ("k_slab", C.c_int64)]

    def __init__(self, *args, **kw):
        super().__init__(C.sizeof(type(self)), *args, **kw)


LOWERING_FIELDS = ["status", "lowered", "dispatch", "swapped", "num_moduli", "residue_group",
                   "num_groups", "m", "n", "k", "b", "n_hat", "k_hat", "vec_entries",
                   "k_chunks", "gemm_launches", "kappa", "workspace_bytes",
                   "plan_device_bytes", "plan_host_bytes", "fused", "kernel_launches",
                   "sm_count", "k4_config", "k4_tune_bytes", "fused_large", "packed",
                   "pack_mismatch", "k_align", "table_id"]
# sizeof(imd_lowering_t) per host API version (DESIGN §6a; v5: §6b; v6: v1.13 §4b)
V1, V2, V3, V4, V5, V6, V7 = 136, 152, 168, 176, 184, 192, 200


class CPD(C.Structure):
    """imd_pack_desc_t (DESIGN v1.7 §6b.5), declared independently of the wrapper."""
    _fields_ = [("size", C.c_uint32), ("N", C.c_int32), ("rnd", C.c_int32), ("order", C.c_int32),
                ("tensor", C.c_void_p), ("nk", C.c_int32), ("k", C.c_void_p),
                ("nl", C.c_int32), ("l", C.c_void_p), ("nr", C.c_int32), ("r", C.c_void_p)]


class Direct:
    def __init__(self, path):
        self.lib = C.CDLL(path)
        self.keep = None

    def _args(self, descs, opts):
        """C arguments of one call; the arrays stay alive (self.keep) until the next."""
        arrays, ts = [], []
        for e, s, lab in descs:
            r = len(e)
            arrs = ((C.c_int64 * r)(*e), (C.c_int64 * r)(*s), (C.c_int32 * r)(*lab))
            arrays.append(arrs)
            ts.append(CT(r, *(C.cast(a, C.c_void_p) for a in arrs)))
        o = CO(*opts)
        self.keep = (arrays, ts, o)
        return [C.byref(t) for t in ts] + [C.byref(o)]

    def workspace(self, descs, opts):
        out = C.c_size_t(7)
        st = self.lib.imd_workspace_size(*self._args(descs, opts), C.byref(out))
        return st, out.value

    def layout(self, descs, opts):
        buf = (C.c_uint64 * 20)()
        cnt, tot = C.c_int32(0), C.c_size_t(0)
        st = self.lib.imd_workspace_layout(*self._args(descs, opts), buf, C.c_int32(10),
                                           C.byref(cnt), C.byref(tot))
        return st, tot.value, [(buf[2 * r], buf[2 * r + 1]) for r in range(10)]

    def plan_bytes(self, descs, opts):
        d, h = C.c_size_t(0), C.c_size_t(0)
        st = self.lib.imd_plan_bytes(*self._args(descs, opts), C.byref(d), C.byref(h))
        return st, d.value, h.value

    def _packing(self, packing):
        """An imd_packing_t of (PackSpec or None, PackSpec or None); arrays kept alive."""
        keep, ptrs = [], []
        for p in packing:
            if p is None:
                ptrs.append(None)
                continue
            X = p.tensor
            r = len(X.extent)
            arrs = ((C.c_int64 * max(r, 1))(*X.extent), (C.c_int64 * max(r, 1))(*X.stride),
                    (C.c_int32 * max(r, 1))(*X.label))
            t = CT(r, *(C.cast(a, C.c_void_p) for a in arrs))
            lists = [(C.c_int32 * max(len(x), 1))(*x) for x in (p.contracted, p.batch, p.rows)]
            d = CPD(C.sizeof(CPD), p.num_moduli, 0 if p.rounding == RN else 1,
                    0 if p.order == "AUTO" else 1, C.cast(C.pointer(t), C.c_void_p),
                    len(p.contracted), C.cast(lists[0], C.c_void_p) if p.contracted else None,
                    len(p.batch), C.cast(lists[1], C.c_void_p) if p.batch else None,
                    len(p.rows), C.cast(lists[2], C.c_void_p) if p.rows else None)
            keep.append((arrs, t, lists, d))
            ptrs.append(C.cast(C.pointer(d), C.c_void_p))
        pk = (C.c_void_p * 2)(*ptrs)
        return pk, keep

    def workspace_packed(self, descs, opts, packing):
        pk, keep = self._packing(packing)
        out = C.c_size_t(7)
        st = self.lib.imd_workspace_size_packed(*self._args(descs, opts), pk, C.byref(out))
        del keep
        return st, out.value

    def layout_packed(self, descs, opts, packing):
        pk, keep = self._packing(packing)
        buf = (C.c_uint64 * 20)()
        cnt, tot = C.c_int32(0), C.c_size_t(0)
        st = self.lib.imd_workspace_layout_packed(*self._args(descs, opts), pk, buf,
                                                  C.c_int32(10), C.byref(cnt), C.byref(tot))
        del keep
        return st, tot.value, [(buf[2 * r], buf[2 * r + 1]) for r in range(10)]

    def lowering(self, descs, opts, size=V7, sm_count=0, packing=None, table_id=0):
        """imd_lowering (imd_lowering_packed with `packing`) into a raw struct of `size`
        bytes (200: version 7; 192: version 6; 184 / 176 / 168 / 152 / 136: a version-5 / -4 / -3 / -2 / -1 caller,
        whose struct must come back with its fields only). sm_count: the v3 input field
        (written only into a struct of version 3 or later)."""
        raw = (C.c_uint8 * (size + 16))(*([0xEE] * (size + 16)))
        C.c_uint32.from_buffer(raw, 0).value = size
        if size >= V3:
            C.c_int32.from_buffer(raw, V2).value = sm_count
        if size >= V7:
            C.c_int32.from_buffer(raw, V6).value = table_id
        if packing is None:
            st = self.lib.imd_lowering(*self._args(descs, opts), raw)
        else:
            pk, keep = self._packing(packing)
            st = self.lib.imd_lowering_packed(*self._args(descs, opts), pk, raw)
            del keep
        if any(raw[i] != 0xEE for i in range(size, size + 16)):
            raise Fail("imd_lowering wrote past struct_size")
        i32 = [C.c_int32.from_buffer(raw, 4 * i).value for i in range(8)]
        i64 = [C.c_int64.from_buffer(raw, 32 + 8 * i).value for i in range(9)]
        u64 = [C.c_uint64.from_buffer(raw, 104 + 8 * i).value for i in range(4)]
        v2, v3, v4, v5, v6, v7 = [], [], [], [], [], []
        if size >= V2:
            v2 = [C.c_int32.from_buffer(raw, 136).value, C.c_int64.from_buffer(raw, 144).value]
        if size >= V3:
            v3 = [C.c_int32.from_buffer(raw, 152).value, C.c_int32.from_buffer(raw, 156).value,
                  C.c_uint64.from_buffer(raw, 160).value]
        if size >= V4:
            v4 = [C.c_int32.from_buffer(raw, 168).value]
            if C.c_int32.from_buffer(raw, 172).value != 0:
                raise Fail("imd_lowering: reserved4 != 0")
        if size >= V5:
            v5 = [C.c_int32.from_buffer(raw, 176).value, C.c_int32.from_buffer(raw, 180).value]
        if size >= V6:
            v6 = [C.c_int32.from_buffer(raw, 184).value]
            if C.c_int32.from_buffer(raw, 188).value != 0:
                raise Fail("imd_lowering: reserved6 != 0")
        if size >= V7:
            v7 = [C.c_int32.from_buffer(raw, 192).value]
            if C.c_int32.from_buffer(raw, 196).value != 0:
                raise Fail("imd_lowering: reserved7 != 0")
        return st, dict(zip(LOWERING_FIELDS, i32[1:] + i64 + u64 + v2 + v3 + v4 + v5 + v6 + v7))


# ---------------------------------------------------------------------------------------
# Independent expectation from spec/

def spec_expect(descs, N, g, rnd, mode, vec):
    """(status, dict) from spec/oracle.py and spec/params.py alone."""
    A, B, Cd = (oracle.Desc(*d) for d in descs)
    omode = oracle.EMULATE if mode == "EMULATE" else oracle.DIRECT
    try:
        v = oracle.lower(A, B, Cd, mode=omode, build_vec=False)
    except oracle.InvalidValue:
        return "INVALID_VALUE", None
    except oracle.NotSupported:
        return "NOT_SUPPORTED", None
    pmode = params.EMULATE if mode == "EMULATE" else params.DIRECT
    pvec = params.VEC_GENERATE if vec == "GENERATE" else params.VEC_RESIDENT
    A_res = params.k_align_of(v.k, HOOK)   # v1.13 §4b.5: resolved once per call
    try:
        ws = params.workspace_size(v.m, v.n, v.k, v.b, N, g, pmode, pvec, k_align=A_res)
    except OverflowError:
        return "INVALID_VALUE", None
    m, n, k, b = v.m, v.n, v.k, v.b
    gg = N if g == 0 else g
    noop = b * m * n == 0
    dispatch = ("NOOP" if noop else "SCALE" if k == 0 else
                "DIRECT" if (mode == "DIRECT" or k == 1) else "EMULATE")
    k_align = plan_k_align(k, dispatch)
    k_hat, n_hat = params.k_hat_of(k, k_align), params.align_up(n, 16)
    exp = dict(m=m, n=n, k=k, b=b, swapped=bool(v.swapped), n_hat=n_hat, k_hat=k_hat,
               k_align=k_align,
               kappa=oracle.ceil_sqrt(k) if k > 0 else 0, workspace_bytes=ws,
               dispatch=dispatch, num_moduli=N, residue_group=gg,
               vec_entries=0 if noop else 2 * m + 2 * n + 2 * k + 3 * b,
               regions=params.region_offsets(m, n, k, b, N, g, pmode, pvec, k_align=A_res),
               plan_device_bytes=params.plan_device_bytes(m, n, k, b, pvec),
               num_groups=0, k_chunks=0, gemm_launches=0)
    status = "SUCCESS"
    if dispatch == "EMULATE":
        try:
            plan = oracle.Plan(N, k, rnd, g)
            groups = plan.groups()
        except oracle.NotSupported:
            status = "NOT_SUPPORTED"
            groups = [list(range(s, min(s + gg, N))) for s in range(0, N, gg)]
        chunks = -(-k_hat // params.K_C_PRIME)
        nparts = -(-n_hat // (65535 * 256))
        exp.update(num_groups=len(groups), k_chunks=chunks,
                   gemm_launches=sum(chunks * -(-len(grp) * b // 65535) * nparts
                                     for grp in groups))
    # v1.4 (DESIGN §4, §6a): the fused launch KF iff EMULATE and k_hat <= 1024; v1.6: else
    # KL for both operands on EMULATE, issue 21: less an operand read along rows whose KL grid
    # is starved (params.fused_large; the reference table set and 128 SMs); kernel launches per
    # call with alpha != 0.
    k0 = 0 if vec == "RESIDENT" else 1
    fused = dispatch == "EMULATE" and k_hat <= 1024   # 512 until v1.5 (A3)
    fused_large = (params.fused_large(True, k_hat, 0, b, m, n, [v.pivot(0), v.pivot(1)], 0, 128)
                   if dispatch == "EMULATE" else 0)
    if dispatch == "NOOP":
        launches = 0
    elif dispatch != "EMULATE":
        launches = k0 + 1                          # K0 + DIRECT / beta kernel
    else:
        zero_rows = 1 if n_hat > n else 0
        per_group = 2 + zero_rows                  # K2, K3 (+ B padding rows)
        group1 = 0 if fused else ((0 if fused_large & 1 else 1)
                                  + (0 if fused_large & 2 else 1 + zero_rows))
        launches = ((1 if fused else k0 + 2) + (exp["num_groups"] - 1) * per_group + group1
                    + exp["gemm_launches"] + 1)
    exp.update(fused=int(fused), kernel_launches=launches, fused_large=fused_large,
               pivot=[v.pivot(0), v.pivot(1)] if dispatch == "EMULATE" else None)
    # v1.5 (DESIGN §4, §6 k4_tune, §6a): the K4 rule for the reference 128 SMs and the
    # autotuning scratch bytes (both only with the emulated GEMM).
    emu = dispatch == "EMULATE"
    exp.update(sm_count=128, table_id=0,
               k4_config=spec_k4_config(m, n_hat, k_hat, b, N, gg, 128) if emu else 0,
               k4_tune_bytes=spec_k4_tune_bytes(m, n_hat, k_hat, b, gg) if emu else 0)
    return status, exp


def spec_k4_tune_bytes(m, n_hat, k_hat, b, g):
    """Group 1's RA, RB and W planes, each 256-aligned; 0 above 256 MiB (DESIGN v1.5 §6)."""
    regs = [g * b * m * k_hat, g * b * n_hat * k_hat, g * b * m * n_hat]
    total = sum(params.align_up(r, 256) for r in regs)
    return 0 if total > 256 << 20 else total


# DESIGN v1.5 §4 "K4 configurations": (tile_m, tile_n, CTAs per SM) and the model constants
# (round_ns, mac_fs by concurrency q = 1..CTAs per SM), transcribed from the DESIGN table.
K4_TILES = [(128, 256, 1), (128, 128, 2), (64, 128, 2), (64, 64, 3)]
K4_COSTS = [(2716, (418,)), (2550, (453, 456)), (1424, (505, 612)), (1333, (944, 1088, 802))]
K4_MARGIN = 50   # permille
SAT = (1 << 127) - 1


def spec_k4_estimate(c, m, n_hat, k_hat, gb, sms):
    """The estimate in fs: the busiest SM's j tiles in full rounds of `occ` concurrent CTAs
    and one round of the rest; every intermediate clamped at 2^127 - 1 (as the C++ does)."""
    tm, tn, occ = K4_TILES[c]
    rnd_ns, mac_fs = K4_COSTS[c]
    tiles = min(min(-(-m // tm) * -(-n_hat // tn), SAT) * gb, SAT)
    j = -(-tiles // sms)
    tile_macs = min(tm * tn * k_hat, SAT)

    def round_fs(q):
        return min(min(rnd_ns * 1000000, SAT) + min(min(tile_macs * q, SAT) * mac_fs[q - 1], SAT),
                   SAT)

    full, rest = divmod(j, occ)
    est = min(full * round_fs(occ), SAT) if full else 0
    return min(est + round_fs(rest), SAT) if rest else est


def spec_k4_config(m, n_hat, k_hat, b, N, g, sms):
    """DESIGN v1.5 §4 "K4 configurations": the selection rule, written independently of
    src/host/k4_config.cpp."""
    sms = sms if sms > 0 else 128
    gb = min(g, N) * b
    est = [spec_k4_estimate(c, m, n_hat, k_hat, gb, sms) for c in range(4)]
    best, best_est = 0, est[0]
    for c in range(1, 4):
        if min(est[c] * 1000, SAT) < min(est[0] * (1000 - K4_MARGIN), SAT) and est[c] < best_est:
            best, best_est = c, est[c]
    return best


# ---------------------------------------------------------------------------------------
# Random descriptors

def dense(ext, order, sign):
    st, acc = [0] * len(ext), 1
    for d in order:
        st[d] = acc
        acc *= max(ext[d], 1)
    return [s * g for s, g in zip(st, sign)]


def random_descs(rng, legal_bias=0.85):
    nlab = rng.randint(0, 7)
    labs = list(range(30, 30 + nlab))
    ext = {l: rng.choice([0, 1, 2, 3, 5, 16, 17, 40, 300] if rng.random() > 0.85
                         else [1, 2, 3, 5, 16, 17, 40]) for l in labs}
    mem = {l: rng.choice(("AB", "AC", "BC", "ABC", "ABC", "A", "B", "C", "AAB", "ABB"))
           for l in labs}
    descs = []
    for X in "ABC":
        lab = []
        for l in labs:
            lab += [l] * mem[l].count(X)
        rng.shuffle(lab)
        e = [ext[l] for l in lab]
        order = list(range(len(e)))
        rng.shuffle(order)
        st = dense(e, order, [rng.choice((1, -1)) for _ in e])
        if rng.random() > legal_bias and st:
            st[rng.randrange(len(st))] = rng.choice((0, 1, 2))
        descs.append((e, st, lab))
    return descs


def random_opts(rng, N=None, g=None, vec=None):
    N = N or rng.randint(2, 20)
    g = rng.randint(0, N) if g is None else g
    return (N, g, rng.choice((RN, RN, TRUNC)), rng.choice(("EMULATE", "EMULATE", "DIRECT")),
            vec or rng.choice(("GENERATE", "RESIDENT")))


def c_opts(N, g, rnd, mode, vec):
    return (N, g, 0 if rnd == RN else 1, 0 if mode == "EMULATE" else 1,
            0 if vec == "GENERATE" else 1)


# ---------------------------------------------------------------------------------------
# Suite host

def check_case(direct, descs, opts, what):
    N, g, rnd, mode, vec = opts
    co = c_opts(*opts)
    kw = dict(N=N, g=g, rounding=rnd, mode=mode, vec_mode=vec)
    want_st, exp = spec_expect(descs, N, g, rnd, mode, vec)

    # Python wrapper == direct C, for every query; a version-1 caller gets the same v1 fields.
    st_c, low_c = direct.lowering(descs, co)
    st_1, low_1 = direct.lowering(descs, co, size=V1)
    st_2, low_2 = direct.lowering(descs, co, size=V2)
    st_3, low_3 = direct.lowering(descs, co, size=V3)
    st_4, low_4 = direct.lowering(descs, co, size=V4)
    st_5, low_5 = direct.lowering(descs, co, size=V5)
    if st_5 != st_c or any(low_5[f] != low_c[f] for f in low_5) or "k_align" in low_5:
        raise Fail(f"{what}: a version-5 imd_lowering_t differs from version 6")
    if st_1 != st_c or any(low_1[f] != low_c[f] for f in low_1):
        raise Fail(f"{what}: a version-1 imd_lowering_t differs from version 5")
    if st_2 != st_c or any(low_2[f] != low_c[f] for f in low_2):
        raise Fail(f"{what}: a version-2 imd_lowering_t differs from version 5")
    if st_3 != st_c or any(low_3[f] != low_c[f] for f in low_3):
        raise Fail(f"{what}: a version-3 imd_lowering_t differs from version 5")
    if st_4 != st_c or any(low_4[f] != low_c[f] for f in low_4):
        raise Fail(f"{what}: a version-4 imd_lowering_t differs from version 5")
    if low_c["packed"] != 0 or low_c["pack_mismatch"] != 0:
        raise Fail(f"{what}: imd_lowering reports packed operands")
    # v1.5: k4_tune changes no host query; sm_count is the rule's input.
    st_t, low_t = direct.lowering(descs, co[:5] + (1,))
    if st_t != st_c or low_t != low_c:
        raise Fail(f"{what}: imd_lowering differs with k4_tune = ON")
    lw = host.lowering(descs, **kw)
    if lw.status != STATUS[st_c]:
        raise Fail(f"{what}: wrapper status {lw.status}, C {STATUS[st_c]}")
    for f in LOWERING_FIELDS[1:]:
        got = getattr(lw, f)
        want = low_c[f]
        if f == "dispatch":
            want = host.DISPATCH[want]
        if f == "pack_mismatch":
            want = host.PACK_MISMATCH[want]
        if got != want and not (isinstance(got, bool) and got == bool(want)):
            raise Fail(f"{what}: wrapper {f} = {got}, C {want}")
    ws_st, ws = direct.workspace(descs, co)
    lay_st, lay_tot, lay = direct.layout(descs, co)
    pb_st, pdev, phost = direct.plan_bytes(descs, co)
    if ws_st == 0:
        if host.workspace_size(descs, **kw) != ws:
            raise Fail(f"{what}: wrapper workspace_size differs")
        L = host.workspace_layout(descs, **kw)
        if L.total != lay_tot or L.regions != {host.REGIONS[r]: lay[r] for r in range(10)
                                               if lay[r][1]}:
            raise Fail(f"{what}: wrapper workspace_layout differs")
    if pb_st == 0 and host.plan_bytes(descs, **kw) != (pdev, phost):
        raise Fail(f"{what}: wrapper plan_bytes differs")
    if not (ws_st == lay_st) or (ws_st == 0 and lay_tot != ws):
        raise Fail(f"{what}: imd_workspace_layout disagrees with imd_workspace_size")

    # C == spec.
    workspace_status = want_st if exp is None else "SUCCESS"
    if STATUS[ws_st] != workspace_status:
        raise Fail(f"{what}: workspace status {STATUS[ws_st]}, spec {workspace_status}")
    if STATUS[st_c] != want_st or STATUS[pb_st] != want_st:
        raise Fail(f"{what}: plan-time status {STATUS[st_c]} / {STATUS[pb_st]}, spec {want_st}")
    if exp is None:
        if low_c["lowered"] != 0:
            raise Fail(f"{what}: lowered = 1 for an illegal descriptor")
        return want_st, None
    if low_c["lowered"] != 1:
        raise Fail(f"{what}: lowered = 0")
    for f in ("m", "n", "k", "b", "n_hat", "k_hat", "kappa", "workspace_bytes", "num_moduli",
              "residue_group", "vec_entries", "num_groups", "k_chunks", "gemm_launches",
              "fused", "kernel_launches", "sm_count", "k4_config", "k4_tune_bytes",
              "fused_large", "k_align"):
        if low_c[f] != exp[f]:
            raise Fail(f"{what}: {f} = {low_c[f]}, spec {exp[f]}")
    if exp["dispatch"] == "EMULATE":   # the rule for other devices (sm_count is an input)
        for sms in (16, 46, 82, 132, 170, 188):
            st_s, low_s = direct.lowering(descs, co, sm_count=sms)
            want = spec_k4_config(exp["m"], exp["n_hat"], exp["k_hat"], exp["b"], N,
                                  exp["residue_group"], sms)
            if st_s != st_c or low_s["sm_count"] != sms or low_s["k4_config"] != want:
                raise Fail(f"{what}: sm_count {sms}: k4_config {low_s['k4_config']}, spec {want}")
            # issue 21 klstarve: the KL operands follow the SM count as well
            want_fl = params.fused_large(True, exp["k_hat"], 0, exp["b"], exp["m"], exp["n"],
                                         exp["pivot"], 0, sms)
            if low_s["fused_large"] != want_fl:
                raise Fail(f"{what}: sm_count {sms}: fused_large {low_s['fused_large']}, spec {want_fl}")
    if bool(low_c["swapped"]) != exp["swapped"] or host.DISPATCH[low_c["dispatch"]] != exp["dispatch"]:
        raise Fail(f"{what}: swap / dispatch differ from the spec")
    regs = [(host.REGIONS[r], o, o + nb) for r, (o, nb) in enumerate(lay) if nb]
    if regs != [tuple(x) for x in exp["regions"]]:
        raise Fail(f"{what}: regions {regs}, spec {exp['regions']}")
    if want_st == "SUCCESS":
        if pdev != exp["plan_device_bytes"] or low_c["plan_device_bytes"] != pdev:
            raise Fail(f"{what}: plan device bytes {pdev}, spec {exp['plan_device_bytes']}")
        if phost == 0 or low_c["plan_host_bytes"] != phost:
            raise Fail(f"{what}: plan host bytes {phost} / {low_c['plan_host_bytes']}")
    return want_st, exp


# ---------------------------------------------------------------------------------------
# Packed operands (DESIGN v1.7 §6b): host queries vs the oracle and params.py

def oracle_pack(p):
    """oracle.PackDesc of a host.PackSpec."""
    return oracle.PackDesc(oracle.Desc(list(p.tensor.extent), list(p.tensor.stride),
                                       list(p.tensor.label)), p.num_moduli, p.rounding,
                           p.order, list(p.contracted), list(p.batch),
                           None if p.order == "AUTO" else list(p.rows))


def spec_pack_status(p):
    try:
        return "SUCCESS", oracle.pack_lower(oracle_pack(p))
    except oracle.InvalidValue:
        return "INVALID_VALUE", None
    except oracle.NotSupported:
        return "NOT_SUPPORTED", None


def check_pack_layout(p, what):
    """host.pack_layout == the oracle (pack_lower) == params.pack_layout / pack_ws_bytes."""
    want_st, pv = spec_pack_status(p)
    try:
        lay = host.pack_layout(p)
    except host.ImmerdinkError as e:
        if want_st != e.status:
            raise Fail(f"{what}: imd_pack_layout {e.status}, oracle {want_st}") from e
        return want_st, None
    if lay.status != want_st:
        raise Fail(f"{what}: imd_pack_layout {lay.status}, oracle {want_st}")
    A = params.k_align_of(lay.k, HOOK)        # v1.13 §4b: the pack's resolved A and format
    fmt = params.pack_format_of(A)
    regs, total = params.pack_layout(lay.b, lay.r, lay.k, p.num_moduli, fmt)
    want_regs = {n: (o, nb) for n, o, nb in regs} or {n: (0, 0) for n in ("sig", "flag", "res")}
    if lay.regions != want_regs or lay.pack_bytes != total or \
            lay.pack_ws_bytes != params.pack_ws_bytes(lay.b, lay.r, lay.k) or \
            lay.k_hat != params.k_hat_of(lay.k, A) or lay.format != fmt:
        raise Fail(f"{what}: pack layout {lay} vs params {regs} {total}")
    if want_st == "SUCCESS":
        if (lay.b, lay.r, lay.k, lay.kappa) != (pv.b, pv.r, pv.k, pv.kappa) or \
                lay.key_digest != pv.digest:
            raise Fail(f"{what}: pack sizes / key digest differ from the oracle")
    return want_st, pv


def check_piece(p, start, extent, strides, what, seen):
    """host.pack_piece_layout == the oracle (piece_layout, and pack_piece's overflow rule)."""
    od = oracle_pack(p)
    merged = {}
    for l, s in zip(od.tensor.label, strides):
        merged[l] = merged.get(l, 0) + s
    big = 2**63 - 1
    try:
        first, rows, ws = oracle.piece_layout(od, start, extent)
        if rows and (any(abs(s) > big for s in merged.values()) or
                     sum(abs(s) * (e - 1) for s, e in zip(strides, extent)) > big):
            raise oracle.InvalidValue("row 5")
        want = ("SUCCESS", "OK", -1, first, rows, ws, None, None)
    except oracle.PieceRefused as x:
        want = ("NOT_SUPPORTED", x.reason, x.mode, 0, 0, 0, tuple(x.start), tuple(x.extent))
        if any(abs(s) > big for s in merged.values()) or \
                sum(abs(s) * (e - 1) for s, e in zip(strides, extent)) > big:
            want = ("INVALID_VALUE",)
    except oracle.InvalidValue:
        want = ("INVALID_VALUE",)
    except oracle.NotSupported:
        want = ("NOT_SUPPORTED", "PACK", -1, 0, 0, 0, None, None)
    bad_pack = False
    try:
        oracle._piece_parent(od, None)
    except (oracle.InvalidValue, oracle.NotSupported):
        bad_pack = True
    # The C call itself: every output field, and the legal box written only for a refused piece.
    n, arg = len(extent), host._PackArg(p)
    V = C.c_int64 * n
    r, ls, le = host._PieceLayout(C.sizeof(host._PieceLayout)), V(*[-9] * n), V(*[-9] * n)
    pc = host._Piece(C.sizeof(host._Piece), n, V(*start), V(*extent), V(*strides))
    st = host.load().lib.imd_pack_piece_layout(C.byref(arg.d), C.byref(pc), C.byref(r), ls, le)
    full = want if len(want) > 1 else (want[0], "PACK" if bad_pack else "INVALID", -1, 0, 0, 0, None, None)
    raw = (host.STATUS[st], host.PIECE_REASONS[r.reason], r.mode, r.first_row, r.rows, r.ws_bytes) + \
        tuple(None if list(x) == [-9] * n else tuple(x) for x in (ls, le))
    if raw != full or r.status != st:
        raise Fail(f"{what}: piece {start} {extent} {strides} of {p}: C call {raw}, oracle {full}")
    try:
        r = host.pack_piece_layout(p, start, extent, strides)
        got = (r.status, r.reason, r.mode, r.first_row, r.rows, r.ws_bytes, r.legal_start, r.legal_extent)
    except host.ImmerdinkError as e:
        got = (e.status,)
    if got != want:
        raise Fail(f"{what}: piece {start} {extent} {strides} of {p}: {got}, oracle {want}")
    kind = got[0] if len(got) == 1 else got[1] if got[1] != "OK" else "OK" if got[4] else "empty"
    seen[kind] = seen.get(kind, 0) + 1


def check_pieces(rng, cases):
    """DESIGN §6b.12, imd_pack_piece_layout: every box of small packs, then random ones (repeated
    labels, batches, both orders, empty pieces, ranges outside X, strides near the int64 limit)."""
    seen = {}
    for t in range(cases):
        n = rng.randint(1, 5)
        labels = [rng.choice(range(1, n + 1)) if rng.random() < 0.15 else d + 1 for d in range(n)]
        ext = {l: rng.choice((1, 2, 3, 4) if t % 9 else (0, 1, 2, 5)) for l in labels}
        extent = [ext[l] for l in labels]
        order, stride, acc = rng.sample(range(n), n), [0] * n, 1
        for d in order:
            stride[d] = acc * rng.choice((1, 1, -1))
            acc = acc * max(extent[d], 1) + rng.choice((0, 0, 2))
        if rng.random() < 0.1:
            stride[rng.randrange(n)] = rng.choice((0, 1))        # two elements may share an address
        distinct = rng.sample(sorted(ext), len(ext))
        K = distinct[:rng.randint(1, max(1, len(distinct) // 2))]
        L = [l for l in distinct[len(K):] if rng.random() < 0.3]
        R = [l for l in distinct if l not in K + L]
        given = rng.random() < 0.5
        p = host.PackSpec(host.Desc(tuple(extent), tuple(stride), tuple(labels)), rng.randint(2, 20),
                          rng.choice(("RN", "TRUNC")), "GIVEN" if given else "AUTO", tuple(K), tuple(L),
                          tuple(R) if given else ())
        spans = [[(a, e) for a in range(x + 1) for e in range(x - a + 1)] for x in extent]
        boxes = list(itertools.product(*spans)) if math.prod(map(len, spans)) <= 200 else \
            [tuple(rng.choice(s) for s in spans) for _ in range(60)]
        for bx in boxes:
            at = dict(zip(labels, bx))
            bx = [at[l] for l in labels] if rng.random() < 0.9 else list(bx)
            if rng.random() < 0.02:
                bx[rng.randrange(n)] = rng.choice(((-1, 1), (0, 6), (2**63 - 1, 1), (1, 2**63 - 1), (0, -1)))
            st = [rng.choice((1, 3, -7, 0)) for _ in range(n)]
            if rng.random() < 0.05:
                st[rng.randrange(n)] = rng.choice((2**63 - 1, -2**63, 2**62, -2**62))
            check_piece(p, [a for a, _ in bx], [e for _, e in bx], st, f"pieces[{t}]", seen)
    missing = {"OK", "empty", "CUTS_K", "NOT_A_RUN", "PACK", "INVALID_VALUE"} - set(seen)
    if missing:
        raise Fail(f"pieces: no case of {missing}")


def spec_packed_expect(descs, opts, packing):
    """(status, reason, roles, view) of a packed plan from the oracle (lower_packed, Plan)."""
    N, g, rnd, mode, vec = opts
    A, B, Cd = (oracle.Desc(*d) for d in descs)
    omode = oracle.EMULATE if mode == "EMULATE" else oracle.DIRECT
    try:
        v, info = oracle.lower_packed(A, B, Cd, omode,
                                      tuple(oracle_pack(p) if p else None for p in packing), N, rnd,
                                      build_vec=False)
    except oracle.InvalidValue:
        return "INVALID_VALUE", 0, None, None
    except oracle.NotSupported:
        return "NOT_SUPPORTED", 0, None, None
    except oracle.PackMismatch as e:
        return "PACK_MISMATCH", e.reason, None, None
    if mode == "EMULATE" and not v.empty_output() and v.k > 1:
        try:
            oracle.Plan(N, v.k, rnd, g)
        except oracle.NotSupported:
            return "NOT_SUPPORTED", 0, info["packed_roles"], v
    return "SUCCESS", 0, info["packed_roles"], v


def check_packed(direct, descs, opts, rng, what):
    """For the caller's A and B: imd_pack_desc_for == oracle.pack_desc_for, the layouts, and
    the packed queries (lowering, workspace size / layout) == oracle + params, wrapper == C,
    for desc_for packs, AUTO packs, both packed and mismatching packs."""
    N, g, rnd, mode, vec = opts
    kw = dict(N=N, g=g, rounding=rnd, mode=mode, vec_mode=vec)
    co = c_opts(*opts)
    A, B, Cd = (oracle.Desc(*d) for d in descs)
    omode = oracle.EMULATE if mode == "EMULATE" else oracle.DIRECT
    try:
        v0 = oracle.lower(A, B, Cd, omode, build_vec=False)
    except (oracle.InvalidValue, oracle.NotSupported):
        return {}
    seen = {}
    specs = []
    for x in (0, 1):
        p = host.pack_desc_for(descs, operand=x, **kw)
        od = oracle.pack_desc_for(A, B, Cd, omode, x, N, rnd)
        if (list(p.contracted), list(p.batch), list(p.rows)) != (od.contracted, od.batch, od.rows):
            raise Fail(f"{what}: imd_pack_desc_for({x}) {p} vs oracle {od.__dict__}")
        st, _ = check_pack_layout(p, f"{what} pack {x}")
        specs.append(p if st == "SUCCESS" else None)
        X = descs[x]
        xl = list(dict.fromkeys(X[2]))
        auto = host.PackSpec(host.Desc(*map(tuple, X)), N, rnd, "AUTO",
                             tuple(lab for lab in xl if lab not in descs[2][2]),
                             tuple(lab for lab in xl if lab in descs[2][2] and lab in descs[1 - x][2]))
        check_pack_layout(auto, f"{what} auto pack {x}")
        specs.append(auto if spec_pack_status(auto)[0] == "SUCCESS" else None)
    pA, aA, pB, aB = specs
    variants = [(pA, None), (None, pB), (pA, pB), (aA, None), (None, aB), (aA, aB)]
    if pA is not None:   # mismatching packs: another N, the other rounding
        variants.append((host.PackSpec(pA.tensor, N + 1 if N < 20 else N - 1, rnd, "GIVEN",
                                       pA.contracted, pA.batch, pA.rows), None))
        variants.append((host.PackSpec(pA.tensor, N, TRUNC if rnd == RN else RN, "GIVEN",
                                       pA.contracted, pA.batch, pA.rows), pB))
        Xn = host.Desc(pA.tensor.extent, tuple(-s for s in pA.tensor.stride), pA.tensor.label)
        variants.append((host.PackSpec(Xn, N, rnd, "GIVEN", pA.contracted, pA.batch, pA.rows),
                         None))     # another tensor (negated strides): STRIDES
    for packing in variants:
        if packing == (None, None) or any(p is None for p in packing) and \
                not any(p is not None for p in packing):
            continue
        if all(p is None for p in packing):
            continue
        want_st, reason, roles, v = spec_packed_expect(descs, opts, packing)
        st, low = direct.lowering(descs, co, packing=packing)
        lw = host.lowering(descs, packing=packing, **kw)
        if STATUS[st] != want_st or lw.status != want_st:
            raise Fail(f"{what}: packed plan status {STATUS[st]} / {lw.status}, oracle {want_st} "
                       f"(packing {packing})")
        seen[want_st if not reason else host.PACK_MISMATCH[reason]] = 1
        for f in LOWERING_FIELDS[1:]:
            got, want = getattr(lw, f), low[f]
            if f == "dispatch":
                want = host.DISPATCH[want]
            if f == "pack_mismatch":
                want = host.PACK_MISMATCH[want]
            if got != want and not (isinstance(got, bool) and got == bool(want)):
                raise Fail(f"{what}: packed wrapper {f} = {got}, C {want}")
        if low["pack_mismatch"] != reason:
            raise Fail(f"{what}: pack_mismatch {low['pack_mismatch']}, oracle {reason}")
        want_bits = (1 if packing[0] else 0) | (2 if packing[1] else 0)
        if want_st in ("SUCCESS", "NOT_SUPPORTED", "PACK_MISMATCH") and low["lowered"] and \
                low["packed"] != want_bits:
            raise Fail(f"{what}: packed bits {low['packed']}, want {want_bits}")
        ws_st, ws = direct.workspace_packed(descs, co, packing)
        lay_st, lay_tot, lay = direct.layout_packed(descs, co, packing)
        ws_want = want_st if want_st != "NOT_SUPPORTED" or v is None else "SUCCESS"
        if STATUS[ws_st] != ws_want or STATUS[lay_st] != ws_want:
            raise Fail(f"{what}: packed workspace status {STATUS[ws_st]} / {STATUS[lay_st]}, "
                       f"want {ws_want}")
        if v is None:
            continue
        pmode = params.EMULATE if mode == "EMULATE" else params.DIRECT
        pvec = params.VEC_GENERATE if vec == "GENERATE" else params.VEC_RESIDENT
        A_res = params.k_align_of(v.k, HOOK)
        want_ws = params.workspace_size(v.m, v.n, v.k, v.b, N, g, pmode, pvec, packed=roles,
                                        k_align=A_res)
        want_regs = params.region_offsets(v.m, v.n, v.k, v.b, N, g, pmode, pvec, packed=roles,
                                          k_align=A_res)
        if ws != want_ws or lay_tot != want_ws or low["workspace_bytes"] != want_ws or \
                host.workspace_size(descs, packing=packing, **kw) != want_ws:
            raise Fail(f"{what}: packed workspace {ws} / {lay_tot}, params {want_ws}")
        if [(host.REGIONS[r], o, o + nb) for r, (o, nb) in enumerate(lay) if nb] != \
                [tuple(x) for x in want_regs]:
            raise Fail(f"{what}: packed regions {lay}, params {want_regs}")
        # launches and fused paths of the packed plan (DESIGN §6b.5)
        emu = mode == "EMULATE" and not v.empty_output() and v.k > 1
        if low["lowered"] and low["k_align"] != (A_res if emu else 16):
            raise Fail(f"{what}: packed k_align {low['k_align']}, want {A_res if emu else 16}")
        n_hat, k_hat = params.align_up(v.n, 16), params.k_hat_of(v.k, A_res)
        pbits = (1 if "A" in roles else 0) | (2 if "B" in roles else 0)
        fused = emu and k_hat <= 1024 and pbits != 3
        fl = params.fused_large(emu, k_hat, pbits, v.b, v.m, v.n, [v.pivot(0), v.pivot(1)], 0, 128)
        if emu:
            k0 = 0 if vec == "RESIDENT" else 1
            zr = 1 if n_hat > v.n else 0
            pa, pb = (0 if pbits & 1 else 1), (0 if pbits & 2 else 1 + zr)
            head = 1 if fused else k0 + (0 if pbits & 1 else 1) + (0 if pbits & 2 else 1)
            group1 = 0 if fused else (0 if fl & 1 else pa) + (0 if fl & 2 else pb)
            want_l = head + (low["num_groups"] - 1) * (pa + pb) + group1 + low["gemm_launches"] + 1 \
                + (1 if pbits else 0)          # K5; §6b.12: and k5_nan
            if low["kernel_launches"] != want_l or low["fused"] != int(fused) or \
                    low["fused_large"] != fl:
                raise Fail(f"{what}: packed launches {low['kernel_launches']} fused "
                           f"{low['fused']} / {low['fused_large']}, spec {want_l} {fused} {fl}")
        if want_st == "SUCCESS":
            un_st, un = direct.lowering(descs, co)
            for f in ("m", "n", "k", "b", "swapped", "k4_config", "gemm_launches", "k4_tune_bytes"):
                if un[f] != low[f]:
                    raise Fail(f"{what}: packed {f} {low[f]} != unpacked {un[f]}")
            if low["plan_host_bytes"] <= 0:
                raise Fail(f"{what}: packed plan host bytes 0")
    return seen


def check_kl_strided(direct):
    """Issue 21 klstrided (analysis.hpp kKlStridedTable, kKlStridedNcMin = 64): on the sm_90 table set an in-line operand whose k is
    not the unit stride (KL reads it along rows, 512 k per chunk) loses its KL bit when ceil(k_hat / 512) >= 64; the sm_89 set keeps
    KL for both. Rows 1032 / 1040 (KL tiles 129 / 130 > 128 / 2): klstarve drops nothing, so this isolates the nc rule. Workspace and
    plan bytes do not depend on the table set."""
    n_cases = 0
    M, Nn = 1032, 1040
    for k in (16000, 32256, 32768, 33000, 100000):
        for a_strided, b_strided in ((0, 0), (1, 0), (0, 1), (1, 1)):
            A = ([k, M], [M, 1], [3, 1]) if a_strided else ([M, k], [k, 1], [1, 3])
            B = ([k, Nn], [Nn, 1], [3, 2]) if b_strided else ([Nn, k], [k, 1], [2, 3])
            descs = [A, B, ([M, Nn], [Nn, 1], [1, 2])]
            co = c_opts(14, 0, TRUNC, "EMULATE", "GENERATE") + (0,)
            st0, l0 = direct.lowering(descs, co, table_id=0)
            st1, l1 = direct.lowering(descs, co, table_id=1)
            if st0 != 0 or st1 != 0:
                raise Fail(f"klstrided k={k} {a_strided}{b_strided}: imd_lowering {st0} / {st1}")
            strided = [a_strided, b_strided]
            if l1["swapped"]:
                strided.reverse()
            long_rows = -(-l1["k_hat"] // 512) >= 64
            want1 = 3 & ~sum(1 << x for x in (0, 1) if strided[x] and long_rows)
            if l0["fused_large"] != 3 or l1["fused_large"] != want1:
                raise Fail(f"klstrided k={k} (k_hat {l1['k_hat']}) strided {strided}: fused_large {l0['fused_large']} (sm_89) / "
                           f"{l1['fused_large']} (sm_90), want 3 / {want1}")
            for f in ("workspace_bytes", "plan_device_bytes", "plan_host_bytes", "k_hat", "swapped"):
                if l0[f] != l1[f]:
                    raise Fail(f"klstrided k={k}: {f} {l0[f]} (sm_89) != {l1[f]} (sm_90)")
            n_cases += 1
    return n_cases


def check_kl_starved(direct):
    """Issue 21 klstarve (analysis.hpp kKlStarvedTable, kKlStarvedNcMin = 4): on both table sets an in-line operand read along rows
    loses its KL bit when its KL grid has 2 tiles <= SMs (tiles = ceil(b rows / 8)) and nc = ceil(k_hat / 512) >= 4. The edge at
    128 and 132 SMs (64 / 66 tiles), the nc floor (k 1536: nc 3), batched rows, and the k-contiguous operand (never dropped)."""
    n_cases = 0
    co = c_opts(14, 0, TRUNC, "EMULATE", "GENERATE") + (0,)
    for sms in (128, 132):
        edge = 8 * (sms // 2)
        for rows in (8, edge - 8, edge, edge + 1, edge + 8, 4096):
            for k in (1536, 2048, 8192):
                for bat in (1, 2):
                    # B read along rows (n fastest), A k-contiguous; the batch L outermost on both
                    if bat == 1:
                        A, B = ([64, k], [k, 1], [1, 3]), ([k, rows], [rows, 1], [3, 2])
                        Cd = ([64, rows], [rows, 1], [1, 2])
                    else:
                        A = ([2, 64, k], [64 * k, k, 1], [4, 1, 3])
                        B = ([2, k, rows], [k * rows, rows, 1], [4, 3, 2])
                        Cd = ([2, 64, rows], [64 * rows, rows, 1], [4, 1, 2])
                    for table in (0, 1):
                        st, lw = direct.lowering([A, B, Cd], co, sm_count=sms, table_id=table)
                        if st != 0:
                            raise Fail(f"klstarve rows={rows} k={k} b={bat}: imd_lowering {st}")
                        if lw["sm_count"] != sms:
                            raise Fail(f"klstarve: sm_count {lw['sm_count']} != {sms}")
                        x = 0 if lw["swapped"] else 1   # the post-swap role of the rows-read operand
                        nc = -(-lw["k_hat"] // 512)
                        tiles = -(-(bat * rows) // 8)
                        if lw["k_hat"] <= 1024:
                            want = 0
                        else:
                            drop = nc >= 4 and 2 * tiles <= sms or (table == 1 and nc >= 64)
                            want = 3 & ~((1 << x) if drop else 0)
                        if lw["fused_large"] != want:
                            raise Fail(f"klstarve sms={sms} table={table} rows={rows} k={k} b={bat} (k_hat {lw['k_hat']}, "
                                       f"tiles {tiles}, swapped {lw['swapped']}): fused_large {lw['fused_large']}, want {want}")
                        n_cases += 1
    return n_cases


def suite_host(args):
    direct = Direct(args.host_lib)
    host.load(args.host_lib)  # the wrapper's default library: the one under test
    os.environ["IMMERDINK_HOST_LIB"] = args.host_lib
    rng = random.Random(20261004)
    by = {}
    check_kl_strided(direct)
    check_kl_starved(direct)
    # Random descriptors and options; every 4th also with packed operands (DESIGN §6b).
    check_pieces(random.Random(82), args.cases // 10)
    packed_seen = {}
    for t in range(args.cases):
        descs, opts = random_descs(rng), random_opts(rng)
        st, _ = check_case(direct, descs, opts, f"random[{t}]")
        by[st] = by.get(st, 0) + 1
        if t % 4 == 0:
            for key in check_packed(direct, descs, opts, rng, f"random[{t}] packed"):
                packed_seen[key] = packed_seen.get(key, 0) + 1
    for need in ("SUCCESS", "MODULI", "ROUNDING", "CLASSES", "ORDER", "STRIDES"):
        if need not in packed_seen:
            raise Fail(f"packed host queries: no {need} case among {packed_seen}")
    # Every g = 1..N and every vec_mode on legal descriptors.
    n_sweep = 0
    for t in range(args.cases // 20):
        descs = random_descs(rng, legal_bias=1.0)
        N = rng.randint(2, 20)
        rnd, mode = rng.choice((RN, TRUNC)), rng.choice(("EMULATE", "DIRECT"))
        for g in range(1, N + 1):
            for vec in ("GENERATE", "RESIDENT"):
                check_case(direct, descs, (N, g, rnd, mode, vec), f"sweep[{t}] g={g} {vec}")
                n_sweep += 1
    # The kappa >= T boundary (RN): N = 2 (T = 180), k = 179^2 + 1 .. 180^2.
    for k in (179 * 179, 179 * 179 + 1, 180 * 180 - 1, 180 * 180, 180 * 180 + 1):
        descs = [([3, k], [k, 1], [1, 3]), ([k, 5], [5, 1], [3, 2]), ([3, 5], [5, 1], [1, 2])]
        for rnd in (RN, TRUNC):
            st, _ = check_case(direct, descs, (2, 0, rnd, "EMULATE", "GENERATE"), f"kappa k={k}")
            want = "NOT_SUPPORTED" if rnd == RN and math.isqrt(k - 1) + 1 >= 180 else "SUCCESS"
            if st != want:
                raise Fail(f"kappa k={k} {rnd}: {st}, expected {want}")
    # Multi-chunk K, batch split, n-hat split, large shapes (closed-form K4 counts).
    big = [(1, 2, 262200, 1), (3, 17, 131057, 2), (1, 1, 393168, 1), (2, 3, 5, 70000),
           (3, 2, 131056, 2), (1, 3, 131009, 1), (2, 1, 262112, 1),
           (1, 2**24 + 16, 2, 1), (5, 7, 300000, 40000)]
    for (m, n, k, b) in big:
        descs = [([m, k, b], [k * b, b, 1], [1, 3, 4]), ([k, n, b], [n * b, b, 1], [3, 2, 4]),
                 ([m, n, b], [n * b, b, 1], [1, 2, 4])]
        for g in (1, 3, 20):
            check_case(direct, descs, (20, g, TRUNC, "EMULATE", "GENERATE"), f"big {m},{n},{k},{b}")
    # v1.13 §4b K_c' = 131008: the lowering's K-chunks and K4 launches at the boundary k (one
    # more chunk exactly for k_hat in (j K_c', j 131056]), vs params and vs literals.
    want_chunks = {131008: 1, 131009: 2, 131050: 2, 131056: 2, 131057: 2, 131072: 2,
                   196608: 2, 262016: 2, 262017: 3, 262112: 3, 262113: 3, 393024: 3, 393025: 4}
    for k, chunks in want_chunks.items():
        descs = [([3, k], [k, 1], [1, 3]), ([k, 5], [5, 1], [3, 2]), ([3, 5], [5, 1], [1, 2])]
        for g in (1, 4, 9):
            st, _ = check_case(direct, descs, (9, g, TRUNC, "EMULATE", "GENERATE"), f"K_c' k={k} g={g}")
            lw = host.lowering(descs, N=9, g=g, rounding=TRUNC)
            ngroups = -(-9 // g)
            if st != "SUCCESS" or lw.k_chunks != chunks or lw.k_align != params.k_align_of(k) or \
                    lw.k_chunks != -(-params.k_hat_of(k, lw.k_align) // params.K_C_PRIME) or \
                    lw.gemm_launches != chunks * ngroups:
                raise Fail(f"K_c' boundary k={k} g={g}: {st}, k_chunks {lw.k_chunks} (want {chunks}), "
                           f"gemm_launches {lw.gemm_launches} (want {chunks * ngroups})")
    # The einsum front end == explicit descriptors; g_tradeoff == params for every g.
    spec, ext = "kjbc,kiac->abij", dict(a=24, b=20, c=16, i=12, j=10, k=8)
    descs = host.contraction(spec, ext)
    cc = [(list(d.extent), list(d.stride), list(d.label)) for d in descs]
    if cc[0] != ([8, 10, 20, 16], [3200, 320, 16, 1], [ord(x) for x in "kjbc"]):
        raise Fail(f"contraction(): A = {cc[0]}")
    lw = host.lowering(spec, ext, N=14)
    if (lw.m, lw.n, lw.k, lw.b) != (24 * 12, 20 * 10, 16 * 8, 1) and \
            (lw.n, lw.m, lw.k, lw.b) != (24 * 12, 20 * 10, 16 * 8, 1):
        raise Fail(f"einsum lowering {lw}")
    for row in host.g_tradeoff(spec, ext, N=14):
        want = params.workspace_size(lw.m, lw.n, lw.k, lw.b, 14, row["g"])
        if row["workspace"] != want:
            raise Fail(f"g_tradeoff g={row['g']}: {row['workspace']}, params {want}")
    a_cm = host.Desc((8, 10, 20, 16), (1, 8, 80, 1600), descs[0].label)
    if host.workspace_size(spec, ext, strides=(a_cm.stride, None, None), N=9) != \
            host.workspace_size((a_cm, descs[1], descs[2]), N=9):
        raise Fail("einsum strides")
    try:
        host.workspace_size(spec, dict(ext, b=-1), N=9)
        raise Fail("negative extent accepted")
    except host.ImmerdinkError as e:
        if e.status != "INVALID_VALUE":
            raise Fail(f"negative extent: {e.status}") from e
    n_kal = suite_k_align(direct, rng, max(args.cases // 10, 40))
    if args.verbose:
        print(f"  ok  {args.cases} random cases {by}, {n_sweep} g/vec sweep cases, kappa "
              f"boundary, {len(big)} K4-split shapes, {len(want_chunks)} K_c' boundary k, einsum front end, g_tradeoff; packed "
              f"queries {packed_seen}; k alignment (v1.13 §4b): {n_kal}")


# ---------------------------------------------------------------------------------------
# DESIGN v1.13 §4b stage 2: the per-plan K alignment in the host queries

K_ALIGN_BOUNDARY = (1, 16, 17, 64, 65, 95, 96, 97, 112, 113, 128, 129, 144, 145, 1023, 1024,
                    1025, 1040, 4080, 131008, 131009, 131072, 196608, 196624, 262017, 392961,
                    393008, 393009)


def gemm_descs(m, n, k, b=1):
    """C[i,j,l] = A[i,k,l] B[k,j,l], dense, last mode fastest (l fastest: no role swap)."""
    return [([m, k, b], [k * b, b, 1], [1, 3, 4]), ([k, n, b], [n * b, b, 1], [3, 2, 4]),
            ([m, n, b], [n * b, b, 1], [1, 2, 4])]


def suite_k_align(direct, rng, n_random):
    """Every host query under AUTO and with the hook at 16 and 64 vs params / oracle at the same
    policy: random cases and packed queries, the boundary k list, the k_align of every
    dispatch, the add-key merge (393008), the k4_tune cap, a k = 96 pack against a k = 97 plan
    (EXTENTS), the v5 / v6 struct mirror, and accuracy / kappa independent of A."""
    counts = {}
    co = lambda o: c_opts(*o)  # noqa: E731
    if (host._Lowering.k_align.offset, host._Lowering.reserved6.offset,
            C.sizeof(host._Lowering)) != (184, 188, V7):
        raise Fail("host.py imd_lowering_t v6 mirror")
    if (host.PACK_FORMAT_A16, host.PACK_FORMAT_A64, host.PACK_FORMAT) != (1, 2, 2) or \
            params.PACK_FORMAT != 2 or oracle.PACK_FORMAT != 2:
        raise Fail("pack format constants")
    try:
        host.test_set_k_align(32)
        raise Fail("hook accepted 32")
    except ValueError:
        pass
    try:
        for hook in (16, 64, "AUTO"):
            set_k_align(hook)
            for t in range(n_random):
                descs, opts = random_descs(rng, legal_bias=1.0), random_opts(rng)
                st, _ = check_case(direct, descs, opts, f"hook {hook} random[{t}]")
                counts[st] = counts.get(st, 0) + 1
                if t % 3 == 0:
                    for key in check_packed(direct, descs, opts, rng, f"hook {hook} random[{t}] packed"):
                        counts["packed " + key] = counts.get("packed " + key, 0) + 1
            for k in K_ALIGN_BOUNDARY:
                for (m, n, b, g) in ((3, 5, 1, 1), (17, 33, 2, 4)):
                    if k > 4096 and (m, n, b) != (3, 5, 1):
                        continue
                    descs = gemm_descs(m, n, k, b)
                    for opts in ((9, g, TRUNC, "EMULATE", "GENERATE"),
                                 (9, g, TRUNC, "DIRECT", "RESIDENT")):
                        st, exp = check_case(direct, descs, opts, f"hook {hook} k={k} {opts[3]}")
                        want = plan_k_align(k, "EMULATE" if opts[3] == "EMULATE" and k > 1 else "DIRECT")
                        if st != "SUCCESS" or exp["k_align"] != want or \
                                host.lowering(descs, N=9, g=g, rounding=TRUNC,
                                              mode=opts[3]).k_align != want:
                            raise Fail(f"hook {hook} k={k}: {st}, k_align {exp and exp['k_align']}")
                        counts["boundary"] = counts.get("boundary", 0) + 1
            # K-empty, SCALE and NOOP: k_align 16 whatever the hook
            for descs, disp in (([([3], [1], [1]), ([5], [1], [2]), ([3, 5], [5, 1], [1, 2])], "DIRECT"),
                                (gemm_descs(3, 5, 0), "SCALE"), (gemm_descs(0, 5, 200), "NOOP")):
                st, exp = check_case(direct, descs, (9, 0, RN, "EMULATE", "GENERATE"),
                                     f"hook {hook} {disp}")
                lw = host.lowering(descs, N=9)
                if lw.dispatch != disp or lw.k_align != 16 or exp["k_align"] != 16:
                    raise Fail(f"hook {hook} {disp}: k_align {lw.k_align}")
            # accuracy and kappa use the logical k: identical across A
            acc = host.Accuracy(metric="NORMWISE", target=1e-12)
            for k in (97, 1000, 4080):
                p = host.predict(gemm_descs(64, 48, k), N=14, accuracy=acc)
                r = host.rank(gemm_descs(64, 48, k), N=[8, 14], accuracy=acc)
                lw = host.lowering(gemm_descs(64, 48, k), N=14)
                key = (p.err_bound, p.err_typical, p.err_status, lw.kappa,
                       tuple((c.num_moduli, c.err_bound, c.err_typical, c.feasible) for c in r))
                prev = counts.setdefault(("acc", k), key)
                if prev != key:
                    raise Fail(f"hook {hook} k={k}: accuracy / kappa differ across A: {key} vs {prev}")
    finally:
        set_k_align("AUTO")
    # add-key merge (DESIGN §4b.3): k = 393008 has one add-mod shape key fewer at A = 64;
    # 393009 and 262016 do not differ. Plan host bytes per add key: kK4AddEntryBytes = 280.
    for k, diff in ((393008, 280), (392961, 280), (393009, 0), (392960, 0), (262016, 0)):
        hb = {}
        for hook in (16, 64):
            set_k_align(hook)
            hb[hook] = host.plan_bytes(gemm_descs(3, 5, k), N=9, rounding=TRUNC)[1]
            if hook == 64 and params.k4_add_chunk_keys(params.k_hat_of(k, 16)) - \
                    params.k4_add_chunk_keys(params.k_hat_of(k, 64)) != diff // 280:
                raise Fail(f"params add keys at k={k}")
        set_k_align("AUTO")
        if hb[16] - hb[64] != diff:
            raise Fail(f"k={k}: plan host bytes A16 {hb[16]} - A64 {hb[64]} != {diff}")
    # the k4_tune cap: post-swap (m, n, k, b, g) = (2000000, 1 or 2 (n_hat 16), 97, 1, 1):
    # 256001792 B at A = 16, over 256 MiB (0) at A = 64 (j fastest in C: no swap)
    tdescs = [([2000000, 97], [97, 1], [1, 3]), ([97, 2], [2, 1], [3, 2]),
              ([2000000, 2], [2, 1], [1, 2])]
    tune = {}
    for hook in (16, 64, "AUTO"):
        set_k_align(hook)
        lw = host.lowering(tdescs, N=2, g=1, rounding=TRUNC)
        tune[hook] = lw.k4_tune_bytes
        if (lw.m, lw.n_hat) != (2000000, 16) or \
                lw.k4_tune_bytes != params.k4_tune_bytes(lw.m, lw.n, lw.k_hat, lw.b, 1):
            raise Fail(f"k4_tune cap view {lw}")
    set_k_align("AUTO")
    if tune != {16: 256001792, 64: 0, "AUTO": 0}:
        raise Fail(f"k4_tune cap: {tune}")
    # a pack of k = 96 (format 1) offered to a plan of k = 97 (format 2): EXTENTS, not FORMAT
    for kp, kq in ((96, 97), (97, 96)):
        X = host.Desc((3, kp, 1), (kp, 1, 1), (1, 3, 4))
        pk = host.PackSpec(X, 9, RN, "AUTO", (3,), (4,))
        if host.pack_layout(pk).format != (2 if kp > 96 else 1):
            raise Fail(f"pack format at k={kp}")
        lw = host.lowering(gemm_descs(3, 5, kq), N=9, packing=(pk, None))
        st, low = direct.lowering(gemm_descs(3, 5, kq), co((9, 0, RN, "EMULATE", "GENERATE")),
                                  packing=(pk, None))
        if lw.status != "PACK_MISMATCH" or lw.pack_mismatch != "EXTENTS" or \
                low["pack_mismatch"] != 5:
            raise Fail(f"k={kp} pack, k={kq} plan: {lw.status} {lw.pack_mismatch}")
    counts["acc"] = len([k for k in counts if isinstance(k, tuple)])
    return {k: v for k, v in counts.items() if not isinstance(k, tuple)}


# ---------------------------------------------------------------------------------------
# Suite perf (DESIGN v1.8 §6c): the performance model, CPU only

L32 = [0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5]  # §2: CRT limbs per N
MODULI = [256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191,
          181, 179, 173]  # DESIGN §2
K_C_PRIME = params.K_C_PRIME  # §3.5 131008 (v1.13)


def spec_k4_features(c, m, n_hat, k_hat, b, N, g, sms, k_chunks, l2, tail_mod=64):
    """K4 features (rounds, MACs at q = 1..3 concurrent CTAs) over the groups and K-chunks,
    written from DESIGN §6c.1 independently of src/host/perf.cpp."""
    tm, tn, occ = K4_TILES[c]
    x = [0.0] * 6
    groups = [g] * (N // g) + ([N % g] if N % g else [])
    last = k_hat - (k_chunks - 1) * K_C_PRIME
    chunks = [K_C_PRIME] * (k_chunks - 1) + [last]
    for gs in groups:
        for ci, kc in enumerate(chunks):
            tiles = -(-m // tm) * -(-n_hat // tn) * gs * b
            j = -(-tiles // sms)
            full, rest = divmod(j, occ)
            # v1.13 §4b.6: a chunk's MMA work is ceil(kc)_64 (CUTLASS runs the residue tile as a
            # full zero-filled 64-wide tile), the same for A = 16 and A = 64
            mma = -(-kc // 64) * 64
            x[0] += full + (1 if rest else 0)
            x[occ] += full * occ * tm * tn * mma
            if rest:
                x[rest] += rest * tm * tn * mma
            # format 1: a partial 64-wide K tile; format 2 (v1.10): the chunk's residue rows
            # start mid-sector (row stride k_hat, chunk offset ci K_c'): the MACs again
            slow = kc % 64 if tail_mod == 64 else (k_hat % 32 or (ci * K_C_PRIME) % 32)
            if slow:
                x[5] += (full * occ + rest) * tm * tn * mma
    for gs in groups:  # the DRAM term: a group's operands and W planes beyond L2
        x[4] += max(0, gs * b * (m + n_hat) * k_hat + gs * b * m * n_hat * (2 * k_chunks - 1)
                    - l2)
    return x


def spec_launch_blocks(work, per=256):
    return min(max(-(-work // per), 1), 1 << 20)


def spec_chain(gx, gy, units, u, resident, sms):
    """The busiest SM's per-thread chain of one launch (DESIGN v1.10 §6c.1 "Waves and
    occupancy"): ceil(B / (S r)) waves x ceil(units / grid_x) grid-stride steps x u."""
    if units <= 0 or gx <= 0:
        return 0
    return -(-(gx * gy) // (sms * resident)) * -(-units // gx) * u


def spec_parts(tiles, gsize, sms):
    return 1 if tiles >= 2 * sms else min(gsize, -(-2 * sms // tiles))


def spec_kf_chain(rows, k_hat, g, sms, r16=2, r4=4, elem=False):
    """KF's busiest-SM chain (DESIGN §6c.1), for operands read along k-bar (radix 1): tiles of
    4096 values (E = 16, r16 blocks per SM) or, below 16 blocks per SM even with all moduli
    split, 1024 (E = 4, r4 per SM); moduli parts when tiles < 2 SMs. elem (v1.17, kf.elem):
    the per-element chain, E steps per tile instead of E ceil(g / parts)."""
    tk = 16
    while tk < k_hat:
        tk *= 2
    tiles = sum(-(-r // (4096 // tk)) for r in rows)
    small = tiles * g < 16 * sms
    if small:
        tiles = sum(-(-r // max(1024 // tk, 1)) for r in rows)
    parts = spec_parts(tiles, g, sms)
    return spec_chain(spec_launch_blocks(tiles, 1), parts, tiles,
                      (4 if small else 16) * (1 if elem else -(-g // parts)),
                      r4 if small else r16, sms)


def spec_phases(lw, vec, along_rows, l2, beta=False, occ=None, sms=128, tail_mod=64, l_hit=0.0,
                planes=False, kl_chain=False):
    """[(name, launches, x)] of one imd_contract (DESIGN §6c.1 table) from the lowering
    summary and the operands' read direction (along rows: KL tiles of 512). occ: kernel name ->
    CTAs per SM (the calibration's occupancy table); the chains assume radix 1 (operands read
    along k-bar) and j-bar-fastest K5: callers compare them only for such cases. l_hit (v1.17):
    the calibration's warm.pack_l2_bytes (the PACK hit rule; both operands in-line); planes
    (v1.18, DESIGN §6c.8): S counts one group's W planes, g b m n_hat (2 k_chunks - 1)."""
    m, n, k, b, nh, kh = lw.m, lw.n, lw.k, lw.b, lw.n_hat, lw.k_hat
    N, g = lw.num_moduli, lw.residue_group
    V = lw.vec_entries
    res = vec == "RESIDENT"
    outb = 8 * b * m * n * (2 if beta else 1)
    occ = occ or {}
    r = lambda name: occ.get(name, 2)  # noqa: E731

    def grid_chain(name, outputs, u):
        return spec_chain(spec_launch_blocks(outputs), 1, -(-outputs // 256), u, r(name), sms)

    k0 = ("K0 vec", 1, [1, 8 * V, grid_chain("k0", V, 1), 0, 0, 0])
    ph = []
    if lw.dispatch in ("DIRECT", "SCALE"):
        if not res:
            ph.append(k0)
        if lw.dispatch == "SCALE":
            ph.append(("K5 beta-only", 1, [1, outb, grid_chain("beta", b * m * n, 1), 0, 0, 0]))
        else:
            ph.append(("DIRECT", 1, [1, 8 * b * (m * k + n * k) + outb, 2 * b * m * n * k,
                                     grid_chain("direct", b * m * n, k), 0, 0]))
        return ph + [("call", 0, [1, lw.kernel_launches, 0, 0, 0, 0])]
    rows, pad = [b * m, b * n], [b * m, b * nh]
    # v1.15 (DESIGN §6c.1 "The eps path — retired"): no eps fraction; the op_eps slots are 0
    # and the chains carry no (1 + f) factor (wide = 0 keeps the v1.10 transcription's shape)
    wide = 0.0
    if not lw.fused and not res:
        ph.append(k0)
    if lw.fused:
        byts = (0 if res else 8 * V) + sum(8 * rows[x] * k + g * pad[x] * kh + 3 * rows[x]
                                           for x in (0, 1))
        ops = g * (rows[0] + rows[1]) * k
        # v1.17: slot 4 = the per-element chain (kf.elem)
        ph.append(("KF fused", 1, [1, byts, ops, rows[0] + rows[1],
                                   spec_kf_chain(rows, kh, g, sms, r("kf16"), r("kf4"), elem=True),
                                   (1 + wide) * spec_kf_chain(rows, kh, g, sms, r("kf16"),
                                                              r("kf4"))]))
    else:
        for x, name in ((0, "KL A"), (1, "KL B")):
            if not (lw.fused_large >> x) & 1:   # issue 21: KL dropped (K1 is folded into the pack phase)
                continue
            lg_tk = 9 if along_rows[x] else min(12, max(6, (kh - 1).bit_length()))
            tk = 1 << lg_tk
            th = 4096 // tk
            nc = -(-kh // tk)
            tiles = -(-rows[x] // th)
            values = 4 if nc > 2 else 8
            wave = spec_chain(min(tiles, 1 << 20), 1, tiles, nc,
                              r("kl4" if values == 4 else "kl8"), sms)
            # v1.20 (§6c.10): slot 4 = the busiest SM's nc x g steps, only with kl.chain > 0
            chain = (spec_chain(min(tiles, 1 << 20), 1, tiles, nc * g,
                                r("kl4" if values == 4 else "kl8"), sms) if kl_chain else 0)
            ph.append((name, 1, [1, 8 * rows[x] * k + g * pad[x] * kh + 3 * rows[x],
                                 g * rows[x] * k, 16 * rows[x] * max(0, kh - 2 * tk),
                                 chain, wave]))
    G = lw.num_groups
    sizes = [g] * (N // g) + ([N % g] if N % g else [])
    # v1.17: the PACK hit rule: the group working set (both operands, one group's residues)
    S = sum(8 * rows[y] * k + g * pad[y] * kh for y in (0, 1))
    if planes:
        S += g * b * m * nh * (2 * lw.k_chunks - 1)
    hit = 0 < l_hit and S <= l_hit
    for x, name in ((0, "K2 pack A"), (1, "K3 pack B")):
        # issue 21: an operand without KF or KL takes K1 (folded in here: one launch, two reads, the
        # second an L2 re-read, sigma and the flag) and packs every group
        k1 = not lw.fused and not (lw.fused_large >> x) & 1
        groups = G if k1 else G - 1
        if groups > 0:
            per = 2 if (x == 1 and nh > n) else 1
            chain = wave = 0
            for gs in (sizes if k1 else sizes[1:]):  # group 1 is KF's / KL's
                tiles = -(-rows[x] // 64) * -(-kh // 64)
                parts = spec_parts(tiles, gs, sms)
                chain += spec_chain(spec_launch_blocks(tiles, 1), parts, tiles,
                                    16 * -(-gs // parts), r("pack"), sms)
                wave += spec_chain(spec_launch_blocks(tiles, 1), parts, tiles, 1, r("pack"), sms)
            moduli = N if k1 else N - g
            byts = groups * 8 * rows[x] * k + moduli * pad[x] * kh
            if k1:
                byts += 16 * rows[x] * k + 3 * rows[x]
            # v1.17: slot 3 = the bytes that are not L2-hit re-reads (group 1 is KF's / KL's,
            # so every pack read is a re-read; with K1, its first read is the operand's first)
            rr = (groups + 1 if hit else 1) if k1 else (groups if hit else 0)
            launches = groups * per + (1 if k1 else 0)
            ph.append((name, launches, [launches, byts, moduli * rows[x] * k,
                                        byts - rr * 8 * rows[x] * k, (1 + wide) * chain, wave]))
    ph.append(("K4 gemm", lw.gemm_launches,
               spec_k4_features(lw.k4_config, m, nh, kh, b, N, g, sms, lw.k_chunks, l2,
                                tail_mod)))
    mn = b * m * n
    e = 1 if mn <= 1024 * sms else 2 if mn <= 8 * 2048 * sms else 4
    work = b * m * -(-n // e)
    k5c = spec_chain(spec_launch_blocks(work), 1, -(-work // 256), e * N * L32[N],
                     r(f"k5_n{N}_e{e}"), sms)
    ph.append(("K5 crt", 1, [1, N * b * m * nh + 3 * b * (m + n) + outb, N * L32[N] * b * m * n,
                             k5c, max(0, N * b * m * nh - l2), 0]))
    return ph + [("call", 0, [1, lw.kernel_launches, 0, 0, 0, 0])]


# The slot of each phase's v1.10 chain feature (compared only when spec_phases' assumptions
# hold: radix 1, j-bar-fastest K5).
CHAIN_SLOT = {"K0 vec": 2, "KF fused": 5, "KL A": 5, "KL B": 5, "K2 pack A": 4, "K3 pack B": 4,
              "K5 crt": 3, "DIRECT": 3, "K5 beta-only": 2}


def close(a, b, rel=1e-12):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1.0)


# DESIGN v1.10 §6c.1: the feature slots whose time scales with the SM clock (an independent
# transcription of "ops, chains, L2 traffic, K4's round model; not DRAM bytes, launches, call").
SPEC_CLOCK_BOUND = {
    # v1.17: not kf.elem (slot 4), pack.dram (slot 3); v1.20: kl slot 4 is kl.chain (clock-bound)
    "k0": (2,), "kf": (2, 3, 5), "kl": (2, 3, 4), "pack": (2, 4), "k5": (2, 3),  # not pack.wave
    "direct": (2, 3), "beta": (2,), "call": ()}


def synthetic_v2(cal, names, rng):
    """A format-2 calibration: the shipped parameters, random chain parameters, a power model
    (cap 450 W), a cache term and bands."""
    params = dict(cal.params)
    for key in sorted(host.FORMAT2_PARAMS):  # sorted: independent of the string hash seed
        params[key] = rng.choice((0.0, rng.random() * 0.05))
    extra = {f"kernel.{n}": (v[0] + rng.randint(0, 2), 64, 4096, v[3])
             for n, v in cal.kernels.items()}
    extra.update({"power.clock_eff_mhz": 2800.0, "power.clock_min_mhz": 1400.0,
                  "power.cap_w": 450.0, "power.idle_w": 60.0, "power.tc_pj": 0.7,
                  "power.alu_pj": 5.0, "power.byte_pj": 20.0, "power.gamma": 2.0,
                  "warm.l2_bytes": 3.0e7, "warm.l2byte": 3e-4, "rank.tie_ratio": 1.08,
                  "band.call_small": (0.85, 1.2), "band.call_mid": (0.9, 1.12),
                  "band.call_large": (0.95, 1.06)})
    for c in host.PERF_CLASSES:
        extra[f"band.{c}"] = (1.0, 1.0) if c == "call" else (0.8, 1.25)
    return host.Calibration.from_values(cal.meta, params, extra=extra), params, extra


def phase_ns(params, names, q, scale=1.0):
    """A phase's time (ns) from its features and the parameters, the clock-bound terms times
    scale (DESIGN §6c.1; K4: max of the round model and the DRAM term)."""
    if q.cls.startswith("k4_"):
        rounds = sum(params.get(f"{q.cls}.{n}", 0.0) * x for j, (n, x) in
                     enumerate(zip(names[q.cls], q.x)) if n and j != 4)
        return max(rounds * scale, params.get(f"{q.cls}.byte", 0.0) * q.x[4])
    terms = [params.get(f"{q.cls}.{n}", 0.0) * x * (scale if j in SPEC_CLOCK_BOUND[q.cls] else 1)
             if n else 0.0 for j, (n, x) in enumerate(zip(names[q.cls], q.x))]
    if q.cls == "kl" and params.get("kl.chain", 0.0) > 0:  # v1.20 (§6c.10): byte arm vs chain arm
        return sum(terms) - terms[1] - terms[4] + max(terms[1], terms[4])
    return sum(terms)


def suite_perf_v110(cal, names, rng):
    count = 0
    shapes = [("ik,jk->ij", dict(i=64, j=64, k=64)), ("ik,jk->ij", dict(i=300, j=200, k=1000)),
              ("ik,jk->ij", dict(i=2048, j=1000, k=3000)), ("ik,jk->ij", dict(i=1000, j=64, k=50000)),
              ("ik,jk->ij", dict(i=8192, j=8192, k=8192)), ("lik,ljk->lij", dict(l=6, i=100, j=60, k=1500)),
              ("i,j->ij", dict(i=300, j=200))]
    # (1) a format-1 file (the v6 shipped one) predicts exactly the v6 formulas: no chain terms,
    # no clock scaling, no cache term, zero-width bands, and is written back as format 1.
    v6_path = os.path.join(ROOT, "tests/data/perf_calib_v6_format1.calib")
    v6 = host.Calibration.load(v6_path)
    if v6.file_format != 1 or host.Calibration.parse(v6.format()).format() != v6.format() or \
            "format = 1" not in v6.format() or "kernel." in v6.format():
        raise Fail("format-1 round trip")
    for spec, ext in shapes:
        for N, g in ((8, 0), (16, 5)):
            for regime in ("DEFAULT", "SUSTAINED"):
                for cache in ("COLD", "WARM"):
                    p = host.predict(spec, ext, N=N, g=g, regime=regime, cache=cache, calib=v6)
                    if p.status != "SUCCESS":
                        continue
                    for q in p.phases:
                        if not close(q.time_s, 1e-9 * phase_ns(v6.params, names, q), 1e-12) or \
                                q.lo_s != q.time_s or q.hi_s != q.time_s:
                            raise Fail(f"format 1 is not v6: {spec} {ext} {q}")
                    want_regime = "BURST" if regime == "DEFAULT" else regime
                    if p.regime != want_regime or p.clock_mhz != 0 or p.power_w != 0 or \
                            p.time_lo_s != p.time_s or p.time_hi_s != p.time_s:
                        raise Fail(f"format 1 v7 fields: {p}")
                    count += 1
    # (2) format 2: round trip, parse errors
    syn, params, extra = synthetic_v2(cal, names, rng)
    text = syn.format()
    again = host.Calibration.parse(text)
    if again.file_format != 2 or again.format() != text or again.params != syn.params or \
            again.extra != syn.extra or "format = 2" not in text:
        raise Fail("format-2 round trip")
    lines = text.splitlines()
    bad = {
        "missing kernel line": "\n".join(l for l in lines if not l.startswith("kernel.kf4 ")),
        "band p10 > p90": text.replace("band.call_mid = 0.9 1.12", "band.call_mid = 1.2 1.1"),
        "resident 0": "\n".join(("kernel.k0 = 0 64 4096 256" if l.startswith("kernel.k0 ") else l)
                                for l in lines),
        "format-2 key in format 1": v6.format() + "power.cap_w = 1\n",
        "chain in format 1": v6.format() + "k0.chain = 1\n",
        "missing chain in format 2": "\n".join(l for l in lines if not l.startswith("k5.chain")),
        "three numbers in a band": text.replace("band.call_mid = 0.9 1.12", "band.call_mid = 0.9 1 2"),
    }
    for why, t in bad.items():
        try:
            host.Calibration.parse(t)
            raise Fail(f"accepted a calibration with {why}")
        except ValueError:
            pass
    # (3) clock regimes, (4) cache states, (5) bands
    for spec, ext in shapes:
        for N, g in ((8, 0), (14, 4), (16, 0)):
            kw = dict(N=N, g=g, calib=syn)
            pb = host.predict(spec, ext, regime="BURST", cache="COLD", **kw)
            if pb.status != "SUCCESS" or not pb.phases:
                continue
            if pb.clock_mhz != 2800.0:
                raise Fail(f"BURST clock {pb.clock_mhz}")
            pr = host.predict(spec, ext, clock_mhz=2800.0, cache="COLD", **kw)
            if not close(pr.time_s, pb.time_s):
                raise Fail("clock_mhz = f_ref differs from BURST")
            p2 = host.predict(spec, ext, clock_mhz=1400.0, cache="COLD", **kw)
            for q, q2 in zip(pb.phases, p2.phases):  # clock-bound terms double
                if not close(q2.time_s, 1e-9 * phase_ns(params, names, q, 2.0), 1e-9) or \
                        not close(q.time_s, 1e-9 * phase_ns(params, names, q), 1e-9):
                    raise Fail(f"clock scaling {spec} {ext} {q.name}: {q2.time_s} vs "
                               f"{1e-9 * phase_ns(params, names, q, 2.0)}")
            if p2.time_s < pb.time_s * (1 - 1e-12):
                raise Fail("a lower clock predicts a shorter time")
            p3 = host.predict(spec, ext, clock_mhz=5600.0, cache="COLD", **kw)  # clamped: BURST
            if p3.clock_mhz != 2800.0 or not close(p3.time_s, pb.time_s):
                raise Fail(f"clock above the effective clock is not BURST: {p3.clock_mhz}")
            ps = host.predict(spec, ext, regime="SUSTAINED", cache="COLD", **kw)
            pd = host.predict(spec, ext, cache="COLD", **kw)
            if pd.regime != "SUSTAINED" or not close(pd.time_s, ps.time_s):
                raise Fail("DEFAULT is not SUSTAINED with a power model")
            if ps.time_s < pb.time_s * (1 - 1e-12) or ps.clock_mhz > 2800.0:
                raise Fail("SUSTAINED faster than BURST")
            if pb.power_w <= 450.0:
                if ps.clock_mhz != 2800.0 or not close(ps.time_s, pb.time_s):
                    raise Fail("SUSTAINED below the cap differs from BURST")
            elif ps.clock_mhz > 1400.0:
                # v1.17: the bisection stops at 0.05 MHz, so the solved clock brackets the cap
                # (a 1e-9 equality held only by chance for flat P(f); with the random v1.17
                # terms it does not)
                lo, hi = (host.predict(spec, ext, clock_mhz=ps.clock_mhz + d, cache="COLD",
                                       **kw).power_w for d in (-0.05, 0.05))
                if not (lo <= 450.0 <= hi and abs(ps.power_w - 450.0) <= hi - lo):
                    raise Fail(f"SUSTAINED power {ps.power_w} W at {ps.clock_mhz} MHz "
                               f"({lo} .. {hi} W)")
            cold, rep, warm = (host.predict(spec, ext, regime="BURST", cache=c, **kw).time_s
                               for c in ("COLD", "REPEAT", "WARM"))
            if not (cold >= rep * (1 - 1e-12) and close(rep, warm)):  # WARM = REPEAT
                raise Fail(f"cache order {cold} {rep} {warm}")
            lo, hi = extra[("band.call_small", "band.call_mid", "band.call_large")[
                0 if pb.time_s < 1e-4 else 1 if pb.time_s < 1e-3 else 2]]
            if not (close(pb.time_lo_s, lo * pb.time_s) and close(pb.time_hi_s, hi * pb.time_s)):
                raise Fail("call band")
            for q in pb.phases:
                blo, bhi = extra[f"band.{q.cls}"]
                if not (close(q.lo_s, blo * q.time_s) and close(q.hi_s, bhi * q.time_s)):
                    raise Fail("phase band")
            count += 1
    # (6) rank: ties by footprint, raw_rank = the v6 time order, ORDER_TIME = that order
    for spec, ext in (("ik,jk->ij", dict(i=2048, j=1000, k=3000)),
                      ("kjbc,kiac->abij", dict(a=24, b=20, c=16, i=12, j=10, k=8))):
        kw = dict(N=[8, 14], vec_modes=("GENERATE", "RESIDENT"), packs=("NONE", "A", "B", "AB"),
                  reuse=3, calib=syn)
        by_time = host.rank(spec, ext, **kw)  # the default order is TIME
        if by_time != host.rank(spec, ext, order="TIME", **kw):
            raise Fail("rank default order is not TIME")
        banded = host.rank(spec, ext, order="TIES_BY_FOOTPRINT", **kw)
        if [c.tie for c in sorted(banded, key=lambda c: c.raw_rank)] != [c.tie for c in by_time]:
            raise Fail("tie differs between the orders")
        if [c.raw_rank for c in by_time] != list(range(len(by_time))):
            raise Fail("raw_rank of the time order")
        if sorted(c.raw_rank for c in banded) != list(range(len(banded))):
            raise Fail("raw_rank is not a permutation")
        if [(c.num_moduli, c.residue_group, c.vec_mode, c.packed) for c in
                sorted(banded, key=lambda c: c.raw_rank)] != \
                [(c.num_moduli, c.residue_group, c.vec_mode, c.packed) for c in by_time]:
            raise Fail("raw_rank does not reproduce the time order")
        best = by_time[0]
        ties = [c for c in banded if c.tie]
        want = [c for c in by_time if c.feasible and c.status == "SUCCESS" and
                c.time_s <= best.time_s * 1.08]
        if len(ties) != len(want) or banded[:len(ties)] != ties or not best.tie:
            raise Fail("rank ties")
        for a_, b_ in zip(ties, ties[1:]):
            if a_.total_bytes > b_.total_bytes:
                raise Fail("ties not ordered by footprint")
        if banded[len(ties):] != [c for c in by_time if not c.tie]:
            raise Fail("rank: the non-tied candidates keep the time order")
        for c in banded:
            if c.status == "SUCCESS" and not (c.time_lo_s <= c.time_s <= c.time_hi_s):
                raise Fail("candidate band")
        count += 1
    # (7) occupancy table names
    kn = host.kernel_names()
    if len(kn) != 95 or kn[0] != "k0" or kn[14] != "k5_n2_e1" or kn[89] != "k5b_n20" or \
            kn[90:] != ["hw_pack", "hw_pack_rows", "hw_gemm_128x128", "hw_gemm_64x128",
                        "hw_gemm_64x64"] or \
            len(set(kn)) != len(kn):
        raise Fail(f"kernel names {kn[:3]} ... {kn[-3:]}")
    return count


def _sized_calib(fn, size, *args):
    """Call a C calibration function (host API 10 _ex form) with a struct whose struct_size is
    `size` (a caller compiled against an older API): the bytes beyond it are poisoned and must
    stay untouched. Returns (status, raw, error)."""
    h = host.load()
    raw = host._PerfCalib()
    C.memset(C.byref(raw), 0x5A, C.sizeof(raw))
    raw.struct_size = size
    e = host._PerfCalibError()
    e.struct_size = C.sizeof(e)
    st = getattr(h.lib, fn)(*args, C.byref(raw), C.byref(e))
    tail = bytes(raw)[size:]
    if tail != b"\x5a" * len(tail):
        raise Fail(f"{fn} wrote beyond struct_size {size}")
    return st, raw, e


V10_CALIB_SIZE = 3672  # sizeof(imd_perf_calib_t) of host API 7..10 (v9 and v10: the same)


def suite_perf_v115(cal):
    """DESIGN v1.15 §6c.7 (host API 11): the optional power.byte_f_pj, the folded v7..v10 view,
    identity at byte_f = 0, monotonicity of the SUSTAINED clock."""
    count = 0
    shapes = [("ik,jk->ij", dict(i=512, j=512, k=512)), ("ik,jk->ij", dict(i=1500, j=96, k=40000)),
              ("ik,jk->ij", dict(i=4096, j=4096, k=4096)), ("ik,jk->ij", dict(i=8192, j=8192, k=8192)),
              ("ik,jk->ij", dict(i=12288, j=384, k=1040)),
              ("acQ,bdQ->acbd", dict(a=64, b=64, c=64, d=64, Q=2048))]
    regimes = (("BURST", 0.0), ("SUSTAINED", 0.0), ("DEFAULT", 0.0), ("DEFAULT", 2200.0))

    def preds(c):
        return [host.predict(sp, ex, N=N, regime=rg, clock_mhz=ck, cache=cc, calib=c)
                for sp, ex in shapes for N in (8, 14, 16) for rg, ck in regimes
                for cc in ("COLD", "REPEAT")]

    # The shipped calibration of the combined refit (NOTES-B2 §10) carries power.byte_f_pj:
    # it formats with the key and parses back bit-exactly; the checks below use its byte_f = 0
    # variant (the calibration without the key) as their base.
    # v1.17: and without the PACK hit rule (warm.pack_l2_bytes = 0), which the v7..v10 view
    # below cannot hold either (suite_perf_v117 checks that key).
    ship = cal
    if ship.power["power.byte_f_pj"] != 0.0 or ship.warm["warm.pack_l2_bytes"] != 0.0 or \
            any(ship.extra[kk] != 0.0 for kk in PRE30_KEYS):
        ts = ship.format()
        if bytes(host.Calibration.parse(ts)._raw) != bytes(ship._raw):
            raise Fail("the shipped calibration does not round trip")
        if ship.power["power.byte_f_pj"] != 0.0 and "power.byte_f_pj = " not in ts:
            raise Fail("the shipped power.byte_f_pj is not written")
        e0 = dict(ship.extra)
        e0["power.byte_f_pj"] = 0.0
        e0["warm.pack_l2_bytes"] = 0.0
        e0.update({kk: 0.0 for kk in PRE30_KEYS})  # v1.18: the v7..v10 view has none of them
        cal = host.Calibration.from_values(ship.meta, ship.params, extra=e0)
        count += 1
    # (1) without byte_f the text has no key; an explicit 0 is the same calibration, bit for
    # bit, formats to the same text and predicts identically (every regime, cache, shape).
    t0 = cal.format()
    if "power.byte_f_pj" in t0 or cal.power["power.byte_f_pj"] != 0.0:
        raise Fail("a calibration with byte_f = 0 writes power.byte_f_pj")
    c0 = host.Calibration.parse(t0.replace("power.gamma = ", "power.byte_f_pj = 0\npower.gamma = "))
    if bytes(c0._raw) != bytes(cal._raw) or c0.format() != t0:
        raise Fail("power.byte_f_pj = 0 is not the calibration without the key")
    p_ship = preds(cal) if ship is not cal else preds(None)
    if preds(c0) != p_ship or preds(cal) != p_ship:
        raise Fail("byte_f = 0 does not predict bit-identically to the shipped calibration")
    count += len(p_ship)
    # (2) round trip with the key (format -> parse bit-exact; written after power.byte_pj)
    ex = dict(cal.extra)
    ex.update({"power.byte_pj": 100.0, "power.byte_f_pj": 235.5})
    c2 = host.Calibration.from_values(cal.meta, cal.params, extra=ex)
    t2 = c2.format()
    if "power.byte_pj = 100\npower.byte_f_pj = 235.5\n" not in t2:
        raise Fail("power.byte_f_pj is not written after power.byte_pj")
    back = host.Calibration.parse(t2)
    if bytes(back._raw) != bytes(c2._raw) or back.format() != t2 or \
            back.power["power.byte_f_pj"] != 235.5:
        raise Fail("power.byte_f_pj round trip")
    # (3) parse errors: format 1, negative, repeated, not a number
    v6 = host.Calibration.load(os.path.join(ROOT, "tests/data/perf_calib_v6_format1.calib"))
    bad = {"format-2 key in format 1": (v6.format() + "power.byte_f_pj = 1\n", "FORMAT2_KEY"),
           "negative": (t0 + "power.byte_f_pj = -1\n", "VALUE"),
           "not a number": (t0 + "power.byte_f_pj = x\n", "VALUE"),
           "repeated": (t2 + "power.byte_f_pj = 1\n", "REPEATED_KEY")}
    for why, (t, reason) in bad.items():
        try:
            host.Calibration.parse(t)
            raise Fail(f"accepted power.byte_f_pj: {why}")
        except host.CalibrationError as e:
            if e.reason != reason or e.key != "power.byte_f_pj":
                raise Fail(f"power.byte_f_pj {why}: {e.reason} {e.key}")
        count += 1
    # (4) the folded view of a v7..v10-sized struct: energy_byte_pj = byte + byte_f, the rest
    # the same bytes; parse, load and default (byte_f = 0: the full calibration's prefix).
    h = host.load()
    data = t2.encode()
    want = host._PerfCalib.from_buffer_copy(bytes(c2._raw))
    want.energy_byte_pj = 100.0 + 235.5
    want.struct_size = V10_CALIB_SIZE
    st, v10, _ = _sized_calib("imd_perf_calib_parse_ex", V10_CALIB_SIZE, data, len(data))
    if st != 0 or bytes(v10)[:V10_CALIB_SIZE] != bytes(want)[:V10_CALIB_SIZE]:
        raise Fail("folded v10 view (parse)")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "f.calib")
        with open(path, "w") as f:
            f.write(t2)
        st, v10l, _ = _sized_calib("imd_perf_calib_load_ex", V10_CALIB_SIZE, os.fsencode(path))
        if st != 0 or bytes(v10l)[:V10_CALIB_SIZE] != bytes(want)[:V10_CALIB_SIZE]:
            raise Fail("folded v10 view (load)")
    st, v10d, _ = _sized_calib("imd_perf_calib_default_ex", V10_CALIB_SIZE)
    full = host._PerfCalib.from_buffer_copy(bytes(ship._raw))
    full.struct_size = V10_CALIB_SIZE
    full.energy_byte_pj = ship.power["power.byte_pj"] + ship.power["power.byte_f_pj"]
    if st != 0 or bytes(v10d)[:V10_CALIB_SIZE] != bytes(full)[:V10_CALIB_SIZE]:
        raise Fail("v10 view of the shipped calibration differs from its folded view")
    # its predictions = the unscaled form with e_byte = byte + byte_f (a file without the key);
    # read with byte_f = 0 although the poisoned tail is beyond its size
    # (a v10-sized struct has no v27 tail: none of the to_pack.* keys, DESIGN §6c.13; nor the
    # v28 one: none of the dram.* keys, §6c.1 "DRAM floor")
    ex_fold = {k: v for k, v in ex.items() if not k.startswith(("to_pack.", "dram."))}
    ex_fold.update({"power.byte_pj": 100.0 + 235.5, "power.byte_f_pj": 0.0})
    # v1.17 review (§6c.3): a v7..v11-sized struct reads L_hit = warm.l2_bytes when pack.dram > 0
    if cal.params["pack.dram"] > 0:
        ex_fold["warm.pack_l2_bytes"] = ex_fold["warm.l2_bytes"]
    c_fold = host.Calibration.from_values(cal.meta, cal.params, extra=ex_fold)
    p_fold = preds(c_fold)
    if preds(host.Calibration(v10, h)) != p_fold:
        raise Fail("the v10 view does not predict as the folded (unscaled) calibration")
    if preds(c2) == p_fold:
        raise Fail("byte_f > 0 predicts as the folded calibration (no capped shape?)")
    # imd_perf_calib_format of a v10-sized struct: read with byte_f = 0 (no key written)
    if host.Calibration(v10, h).format() != c_fold.format():
        raise Fail("format of a v10-sized struct")
    count += len(p_fold)
    # (5) monotonicity of the SUSTAINED clock (gamma = 1; f_s < f_ref: the scaled term is the
    # smaller one there): moving byte energy into byte_f never lowers the clock, raising byte_f
    # never raises it, and the 2026-10-05 refit pair lowers it for tensor-core-heavy calls.
    def mk(tc, byte, byte_f):
        e = dict(cal.extra)
        e.update({"power.tc_pj": tc, "power.byte_pj": byte, "power.byte_f_pj": byte_f,
                  "power.gamma": 1.0})
        return host.Calibration.from_values(cal.meta, cal.params, extra=e)

    tc0, b0 = cal.power["power.tc_pj"], cal.power["power.byte_pj"]
    fref, cmin = cal.power["power.clock_eff_mhz"], cal.power["power.clock_min_mhz"]
    for sp, ext in shapes:
        for N in (8, 14, 16):
            def sus(c):
                return host.predict(sp, ext, N=N, regime="SUSTAINED", cache="COLD", calib=c)
            moved = [sus(mk(tc0, b0 * (1 - a), b0 * a)) for a in (0.0, 0.25, 0.5, 0.75, 1.0)]
            for x, y in zip(moved, moved[1:]):
                if y.clock_mhz < x.clock_mhz or y.time_s > x.time_s * (1 + 1e-12):
                    raise Fail(f"moving e_byte to e_byte^f lowered the clock: {sp} {ext} N={N}")
            raised = [sus(mk(tc0, b0, bf)) for bf in (0.0, 50.0, 150.0, 400.0, 1000.0)]
            for x, y in zip(raised, raised[1:]):
                if y.clock_mhz > x.clock_mhz or y.time_s < x.time_s * (1 - 1e-12):
                    raise Fail(f"raising e_byte^f raised the clock: {sp} {ext} N={N}")
            # a capped solve brackets the cap within the bisection's 0.05 MHz
            for bf in (150.0, 1000.0):
                c = mk(tc0, b0, bf)
                q = sus(c)
                if cmin < q.clock_mhz < fref:
                    lo, hi = (host.predict(sp, ext, N=N, clock_mhz=q.clock_mhz + d, cache="COLD",
                                           calib=c).power_w for d in (-0.05, 0.05))
                    if not lo <= 450.0 <= hi:
                        raise Fail(f"SUSTAINED clock {q.clock_mhz} MHz does not meet the cap "
                                   f"({lo} .. {hi} W) with byte_f {bf}")
            count += 10
    for ext in (dict(i=8192, j=8192, k=8192), dict(i=16384, j=16384, k=16384)):
        old = host.predict("ik,jk->ij", ext, N=14, regime="SUSTAINED", calib=mk(0.6498, 335.0, 0.0))
        new = host.predict("ik,jk->ij", ext, N=14, regime="SUSTAINED", calib=mk(0.691, 0.0, 296.0))
        if not (old.clock_mhz < fref and new.clock_mhz < old.clock_mhz and new.time_s > old.time_s):
            raise Fail(f"refit pair: clock {old.clock_mhz} -> {new.clock_mhz} at {ext}")
        count += 1
    return count


V11_CALIB_SIZE = 3680  # sizeof(imd_perf_calib_t) of host API 11


def suite_perf_v117(cal):
    """DESIGN v1.17 §6c.1 / §6c.2 (host API 12): kf.elem, pack.dram and warm.pack_l2_bytes
    optional (absent = 0, written only when non-zero, format-2 keys); the new terms are
    additive (with their parameters 0 the features change but no time does); pack.dram with
    L_hit 0 charges every byte; a v11-sized struct reads L_hit as warm.l2_bytes when
    pack.dram > 0, else 0 (review 2026-10-06: exact for a v1.17-style file; v1.18 review: for
    the v1.18 shipped file exactly the documented degraded view)."""
    count = 0
    shapes = [("ik,jk->ij", dict(i=1024, j=1024, k=1024)), ("ik,jk->ij", dict(i=1472, j=1472, k=1472)),
              ("ik,jk->ij", dict(i=1792, j=1792, k=1792)), ("ik,jk->ij", dict(i=1024, j=96, k=4096)),
              ("ik,jk->ij", dict(i=4096, j=96, k=4096)), ("kjbc,kiac->abij",
                                                           dict(a=48, b=48, c=48, i=12, j=12, k=12)),
              ("acQ,bdQ->acbd", dict(a=64, b=64, c=64, d=64, Q=2048))]

    def preds(c, gs=(0, 2, 4)):
        return [host.predict(sp, ex, N=N, g=g, regime=rg, cache=cc, calib=c)
                for sp, ex in shapes for N in (8, 14, 20) for g in gs
                for rg in ("BURST", "SUSTAINED") for cc in ("COLD", "REPEAT")]

    keys = ("kf.elem", "pack.dram", "warm.pack_l2_bytes")
    # (1) the base: the shipped calibration without the three (an API-11 calibration)
    params = dict(cal.params, **{"kf.elem": 0.0, "pack.dram": 0.0})
    extra = dict(cal.extra, **{"warm.pack_l2_bytes": 0.0})
    extra.update({kk: 0.0 for kk in PRE30_KEYS})  # v1.18: the v11 view has none of them
    extra = {k: v for k, v in extra.items() if not k.startswith(("to_pack.", "dram."))}  # nor v27 or v28 keys
    base = host.Calibration.from_values(cal.meta, params, extra=extra)
    tb = base.format()
    if any(f"\n{kk} = " in tb for kk in keys):
        raise Fail("v1.17 keys written although 0")
    stripped = "\n".join(l for l in tb.split("\n") if l.split(" = ")[0] not in keys)
    if bytes(host.Calibration.parse(stripped)._raw) != bytes(base._raw):
        raise Fail("v1.17 keys: absent is not 0")
    p0 = preds(base)
    # (2) additive: L_hit > 0 (and its features) without pack.dram, kf.elem features without
    # kf.elem: the same times, bit for bit
    lh = host.Calibration.from_values(cal.meta, params,
                                      extra=dict(extra, **{"warm.pack_l2_bytes": 6.04e7}))
    p1 = preds(lh)
    if [(q.time_s, q.time_lo_s, q.time_hi_s, q.clock_mhz) for q in p1] != \
            [(q.time_s, q.time_lo_s, q.time_hi_s, q.clock_mhz) for q in p0]:
        raise Fail("L_hit without pack.dram changes a prediction")
    hits = sum(1 for p in p1 for q in p.phases if q.cls == "pack" and q.x[3] < q.x[1])
    elems = sum(1 for p in p1 for q in p.phases if q.cls == "kf" and q.x[4] > 0)
    if not hits or not elems:
        raise Fail(f"v1.17 features not exercised: {hits} hit pack phases, {elems} KF elem")
    count += len(p0)
    # (3) pack.dram with L_hit 0: x3 = x1 in every pack phase; with L_hit, x3 = x1 - re-reads
    # exactly when S <= L_hit, and a hit never makes a call slower than no hit
    pd = dict(params, **{"pack.dram": 4e-4, "kf.elem": 300.0})
    c_nohit = host.Calibration.from_values(cal.meta, pd, extra=extra)
    c_hit = host.Calibration.from_values(cal.meta, pd, extra=dict(extra, **{"warm.pack_l2_bytes": 6.04e7}))
    for a, b in zip(preds(c_nohit), preds(c_hit)):
        if a.status != "SUCCESS":
            continue
        for q in a.phases:
            if q.cls == "pack" and q.x[3] != q.x[1]:
                raise Fail("pack.dram feature with L_hit 0 is not every byte")
        if b.time_s > a.time_s * (1 + 1e-12):
            raise Fail("an L2 hit made a call slower")
        count += 1
    # (4) round trip with the keys, written only when non-zero, format-1 / negative / repeated
    t2 = c_hit.format()
    for kk in keys:
        if f"\n{kk} = " not in t2:
            raise Fail(f"{kk} not written")
    if bytes(host.Calibration.parse(t2)._raw) != bytes(c_hit._raw) or \
            host.Calibration.parse(t2).format() != t2:
        raise Fail("v1.17 keys round trip")
    v6 = host.Calibration.load(os.path.join(ROOT, "tests/data/perf_calib_v6_format1.calib"))
    for kk in keys:
        bad = {"format-2 key in format 1": (v6.format() + f"{kk} = 1\n", "FORMAT2_KEY"),
               "negative": (tb + f"{kk} = -1\n", "VALUE"),
               "repeated": (t2 + f"{kk} = 1\n", "REPEATED_KEY")}
        for why, (t, reason) in bad.items():
            try:
                host.Calibration.parse(t)
                raise Fail(f"accepted {kk}: {why}")
            except host.CalibrationError as e:
                if e.reason != reason or e.key != kk:
                    raise Fail(f"{kk} {why}: {e.reason} {e.key}")
            count += 1
    # (5) a v11-sized struct: parse / default leave the field alone, and a struct of that size
    # predicts and formats with L_hit = warm.l2_bytes when pack.dram > 0, else 0 (DESIGN §6c.3
    # [review 2026-10-06])
    data = t2.encode()
    st, v11, _ = _sized_calib("imd_perf_calib_parse_ex", V11_CALIB_SIZE, data, len(data))
    want = host._PerfCalib.from_buffer_copy(bytes(c_hit._raw))
    want.struct_size = V11_CALIB_SIZE
    if st != 0 or bytes(v11)[:V11_CALIB_SIZE] != bytes(want)[:V11_CALIB_SIZE]:
        raise Fail("v11 view (parse)")
    lw = c_hit.warm["warm.l2_bytes"]
    if not (lw > 0 and lw != 6.04e7):
        raise Fail(f"v11 view: the test needs warm.l2_bytes > 0 and != L_hit ({lw})")
    c_lw = host.Calibration.from_values(cal.meta, pd, extra=dict(extra, **{"warm.pack_l2_bytes": lw}))
    v11c = host.Calibration(v11, host.load())
    if preds(v11c) != preds(c_lw) or preds(v11c) == preds(c_nohit):
        raise Fail("a v11-sized struct with pack.dram > 0 does not predict with L_hit = warm.l2_bytes")
    if v11c.format() != c_lw.format():
        raise Fail("a v11-sized struct with pack.dram > 0 does not format with L_hit = warm.l2_bytes")
    count += 2
    # pack.dram = 0 (every file before v1.17): L_hit 0, the text gains no key
    data0 = tb.encode()
    st, v11b, _ = _sized_calib("imd_perf_calib_parse_ex", V11_CALIB_SIZE, data0, len(data0))
    v11bc = host.Calibration(v11b, host.load())
    if st != 0 or preds(v11bc) != p0 or v11bc.format() != tb:
        raise Fail("a v11-sized struct with pack.dram = 0 is not the calibration without the keys")
    count += 1
    # v1.18 review: the fallback is exact for a v1.17-style file (L_hit = warm.l2_bytes, no
    # v1.18 keys): its v11 view predicts as the full calibration
    if cal.params["pack.dram"] > 0:
        c117 = host.Calibration.from_values(cal.meta, cal.params, extra=dict(cal.extra, **dict(
            {kk: 0.0 for kk in PRE30_KEYS + V28_KEYS}, **{"warm.pack_l2_bytes": cal.warm["warm.l2_bytes"]})))
        t117 = c117.format().encode()
        st, v11e, _ = _sized_calib("imd_perf_calib_parse_ex", V11_CALIB_SIZE, t117, len(t117))
        if st != 0 or preds(host.Calibration(v11e, host.load())) != preds(c117):
            raise Fail("a v1.17-style file's v11 view does not predict as the file")
        count += 1
    # the shipped calibration's v11 default view: exactly the documented degraded view (the
    # v1.18 fields 0, L_hit = warm.l2_bytes when pack.dram > 0); since v1.18 not NULL's model
    st, v11d, _ = _sized_calib("imd_perf_calib_default_ex", V11_CALIB_SIZE)
    if st != 0:
        raise Fail("v11 view (default)")
    deg = host.Calibration.from_values(cal.meta, cal.params, extra=dict(cal.extra, **dict(
        {kk: 0.0 for kk in PRE30_KEYS + V28_KEYS},
        **{"warm.pack_l2_bytes": cal.warm["warm.l2_bytes"] if cal.params["pack.dram"] > 0 else 0.0})))
    if preds(host.Calibration(v11d, host.load())) != preds(deg):
        raise Fail("the shipped calibration's v11 view is not the documented degraded view")
    count += 1
    return count


V118_KEYS = ("power.clock_boost_mhz", "power.act_w", "power.act_gap_us", "power.dram_pj",
             "warm.call_ns", "warm.clean_byte", "warm.pack_l2_planes")
# the keys a struct view from before host API 30 cannot hold: V118_KEYS and the v30 DRAM-floor key
# (DESIGN §6c.14), so such a view predicts without the floor
PRE30_KEYS = V118_KEYS + ("l2_physical_bytes",)
V12_CALIB_SIZE = 3688  # sizeof(imd_perf_calib_t) of host API 12
V28_KEYS = ("dram.stream_bytes_per_s", "dram.gather_ratio")  # host API 28 (§6c.1 "DRAM floor")


def suite_perf_v118(cal):
    """DESIGN v1.18 §6c.8 (host API 13): the seven optional keys (absent = 0 predicts
    bit-identically), their grammar, the cache terms (CLEAN credit on the call phase, the
    per-call REPEAT saving only when res > 0), the S rule with K4's planes, the boost clock
    (BURST at f_top with the f_ref time), the busy power and DRAM energy (monotone P(f), the
    capped solve brackets the cap) and the v12-sized view (the fields read as 0)."""
    count = 0
    shapes = [("ik,jk->ij", dict(i=256, j=256, k=256)), ("ik,jk->ij", dict(i=1024, j=1024, k=1024)),
              ("ik,jk->ij", dict(i=2048, j=2048, k=2048)), ("ik,jk->ij", dict(i=4096, j=4096, k=512)),
              ("ik,jk->ij", dict(i=1500, j=96, k=40000)), ("ik,jk->ij", dict(i=8192, j=8192, k=8192))]
    caches = ("COLD", "REPEAT", "WARM", "CLEAN")
    regs = (("BURST", 0.0), ("SUSTAINED", 0.0), ("DEFAULT", 2200.0))

    def preds(c, gs=(0, 4)):
        return [host.predict(sp, ex, N=N, g=g, regime=rg, clock_mhz=ck, cache=cc, calib=c)
                for sp, ex in shapes for N in (8, 14) for g in gs for rg, ck in regs
                for cc in caches]

    # (1) the base: the shipped calibration without the seven keys (an API-12 calibration)
    extra0 = dict({k: v for k, v in cal.extra.items() if not k.startswith(("to_pack.", "dram."))},  # nor v27 or v28
                  **{kk: 0.0 for kk in PRE30_KEYS})  # v30: and no DRAM floor of the call
    base = host.Calibration.from_values(cal.meta, cal.params, extra=extra0)
    tb = base.format()
    if any(f"\n{kk} = " in tb for kk in V118_KEYS):
        raise Fail("v1.18 keys written although 0")
    stripped = "\n".join(l for l in tb.split("\n") if l.split(" = ")[0] not in V118_KEYS)
    explicit = tb + "".join(f"{kk} = 0\n" for kk in V118_KEYS)
    if bytes(host.Calibration.parse(stripped)._raw) != bytes(base._raw) or \
            bytes(host.Calibration.parse(explicit)._raw) != bytes(base._raw):
        raise Fail("v1.18 keys: absent / explicit 0 is not the calibration without them")
    p0 = preds(base)
    if preds(host.Calibration.parse(explicit)) != p0:
        raise Fail("v1.18 keys explicitly 0 do not predict bit-identically")
    for a, b in zip(p0[0::4], p0[3::4]):  # COLD vs CLEAN with omega = 0
        if repr(a) != repr(b).replace("cache='CLEAN'", "cache='COLD'"):
            raise Fail("CLEAN without warm.clean_byte differs from COLD")
    count += len(p0)
    # (2) grammar: optional format-2 keys, >= 0, planes 0 / 1, boost 0 or >= clock_eff
    vals = {"power.clock_boost_mhz": 2790.0, "power.act_w": 160.0, "power.act_gap_us": 1.0,
            "power.dram_pj": 80.0, "warm.call_ns": 1400.0, "warm.clean_byte": 1.9e-4,
            "warm.pack_l2_planes": 1.0}
    full = host.Calibration.from_values(cal.meta, cal.params, extra=dict(extra0, **vals))
    tf = full.format()
    for kk in V118_KEYS:
        if f"\n{kk} = " not in tf:
            raise Fail(f"{kk} not written")
    back = host.Calibration.parse(tf)
    if bytes(back._raw) != bytes(full._raw) or back.format() != tf:
        raise Fail("v1.18 keys round trip")
    if any(full.extra[kk] != v for kk, v in vals.items()):
        raise Fail("v1.18 keys: Calibration.power / .warm")
    v6 = host.Calibration.load(os.path.join(ROOT, "tests/data/perf_calib_v6_format1.calib"))
    fe = full.power["power.clock_eff_mhz"]
    for kk in V118_KEYS:
        bad = {"format-2 key in format 1": (v6.format() + f"{kk} = 1\n", "FORMAT2_KEY", kk),
               "negative": (tb + f"{kk} = -1\n", "VALUE", kk),
               "repeated": (tf + f"{kk} = 1\n", "REPEATED_KEY", kk)}
        if kk == "warm.pack_l2_planes":
            bad["not 0 or 1"] = (tb + f"{kk} = 0.5\n", "VALUE", kk)
        if kk == "power.clock_boost_mhz":
            bad["below clock_eff"] = (tb + f"{kk} = {fe - 1}\n", "INCONSISTENT", kk)
        for why, (t, reason, key) in bad.items():
            try:
                host.Calibration.parse(t)
                raise Fail(f"accepted {kk}: {why}")
            except host.CalibrationError as e:
                if e.reason != reason or e.key != key:
                    raise Fail(f"{kk} {why}: {e.reason} {e.key}")
            count += 1
    # (3) the cache terms: REPEAT = COLD - (Delta res + c [res > 0]) (unclamped: small Delta, c),
    # CLEAN = COLD - omega min(F - I, L_w) on the call phase only
    lw, dl, cc, om = 6.0e7, 1e-4, 300.0, 2e-4
    cw = host.Calibration.from_values(cal.meta, cal.params, extra=dict(
        extra0, **{"warm.l2_bytes": lw, "warm.l2byte": dl, "warm.call_ns": cc,
                   "warm.clean_byte": om}))
    n_res = [0, 0]
    for sp, ex in shapes:
        for N in (8, 14):
            pc, pr, pk = (host.predict(sp, ex, N=N, regime="BURST", cache=st, calib=cw)
                          for st in ("COLD", "REPEAT", "CLEAN"))
            if pc.status != "SUCCESS":
                continue
            res = pr.warm_bytes
            n_res[res > 0] += 1
            want = pc.time_s - 1e-9 * (dl * res + (cc if res > 0 else 0.0))
            if not close(pr.time_s, want, 1e-9) or (res == 0 and pr.time_s != pc.time_s):
                raise Fail(f"REPEAT cache term {sp} {ex} N={N}: {pr.time_s} vs {want}")
            out = 8 * ex["i"] * ex["j"]  # F - I = workspace + the output (no packed buffers)
            credit = 1e-9 * om * min(pc.workspace_bytes + out, lw)
            for a, b in zip(pc.phases, pk.phases):
                if a.name == "call":
                    if not close(b.time_s, a.time_s - credit, 1e-9):
                        raise Fail(f"CLEAN credit {sp} {ex} N={N}: {b.time_s} vs {a.time_s - credit}")
                elif a.time_s != b.time_s:
                    raise Fail(f"CLEAN changed phase {a.name}")
            if pk.warm_bytes != 0 or pk.cache != "CLEAN":
                raise Fail("CLEAN reports resident bytes")
            count += 1
    if not (n_res[0] and n_res[1]):
        raise Fail(f"cache terms not exercised on both sides: {n_res}")
    # (4) the S rule with planes: 4096^2 x 512 at g = 4 hits by the v1.17 proxy, misses with planes
    ext = dict(i=4096, j=4096, k=512)
    for pl, want_hit in ((0.0, True), (1.0, False)):
        c = host.Calibration.from_values(cal.meta, cal.params, extra=dict(
            extra0, **{"warm.pack_l2_bytes": 8.3e7, "warm.pack_l2_planes": pl}))
        p = host.predict("ik,jk->ij", ext, N=14, g=4, calib=c)
        hit = any(q.cls == "pack" and q.x[3] < q.x[1] for q in p.phases)
        if hit != want_hit:
            raise Fail(f"S rule with planes={pl}: hit {hit}")
        count += 1
    # (5) power: boost clock, busy power, DRAM energy
    pw = dict(extra0, **{"power.clock_eff_mhz": 2500.0, "power.clock_min_mhz": 1500.0,
                         "power.cap_w": 450.0, "power.idle_w": 60.0, "power.gamma": 2.5})
    c_nb = host.Calibration.from_values(cal.meta, cal.params, extra=pw)
    c_b = host.Calibration.from_values(cal.meta, cal.params, extra=dict(pw, **{
        "power.clock_boost_mhz": 2790.0, "power.act_w": 160.0, "power.act_gap_us": 1.0,
        "power.dram_pj": 80.0}))
    c_b0 = host.Calibration.from_values(cal.meta, cal.params, extra=dict(pw, **{
        "power.clock_boost_mhz": 2790.0}))
    n_cap = [0, 0]
    for sp, ex in shapes:
        for N in (8, 14):
            kw = dict(N=N, cache="COLD")
            bnb = host.predict(sp, ex, regime="BURST", calib=c_nb, **kw)
            if bnb.status != "SUCCESS":
                continue
            bb = host.predict(sp, ex, regime="BURST", calib=c_b, **kw)
            if bb.clock_mhz != 2790.0 or bb.time_s != bnb.time_s or bnb.clock_mhz != 2500.0:
                raise Fail(f"BURST with a boost: clock {bb.clock_mhz}, time {bb.time_s} vs {bnb.time_s}")
            hi = host.predict(sp, ex, clock_mhz=3500.0, calib=c_b, **kw)
            mid = host.predict(sp, ex, clock_mhz=2600.0, calib=c_b, **kw)
            if hi.clock_mhz != 2790.0 or hi.time_s != bb.time_s or mid.time_s != bb.time_s or \
                    mid.clock_mhz != 2600.0 or not mid.power_w <= hi.power_w:
                raise Fail("clock_mhz above f_ref: time not flat or not clamped to the boost")
            # P(f) monotone in f; the busy and DRAM terms only add power
            prev = None
            for f in (1500.0, 1900.0, 2300.0, 2500.0, 2650.0, 2790.0):
                q = host.predict(sp, ex, clock_mhz=f, calib=c_b, **kw)
                q0 = host.predict(sp, ex, clock_mhz=f, calib=c_b0, **kw)
                if prev is not None and q.power_w < prev * (1 - 1e-12):
                    raise Fail(f"P(f) not monotone: {sp} {ex} N={N} at {f} MHz")
                if q.power_w < q0.power_w * (1 - 1e-12) or \
                        q.power_w - q0.power_w > 160.0 * (f / 2500.0) ** 3.5 + 1e-9 + \
                        80.0 * 1e-12 * sum(ph.bytes for ph in q.phases) / q.time_s:
                    raise Fail(f"busy / DRAM power out of range at {f} MHz: {q.power_w} vs {q0.power_w}")
                prev = q.power_w
            ps = host.predict(sp, ex, regime="SUSTAINED", calib=c_b, **kw)
            if ps.time_s < bb.time_s * (1 - 1e-12) or ps.clock_mhz > 2790.0:
                raise Fail("SUSTAINED faster than BURST with a boost")
            if bb.power_w <= 450.0:
                n_cap[0] += 1
                if ps.clock_mhz != 2790.0 or ps.time_s != bb.time_s:
                    raise Fail("SUSTAINED below the cap is not BURST with a boost")
            elif ps.clock_mhz > 1500.0:
                n_cap[1] += 1
                lo_, hi_ = (host.predict(sp, ex, clock_mhz=ps.clock_mhz + d, calib=c_b, **kw).power_w
                            for d in (-0.05, 0.05))
                if not lo_ <= 450.0 <= hi_:
                    raise Fail(f"SUSTAINED with busy power: {ps.clock_mhz} MHz ({lo_} .. {hi_} W)")
            count += 1
    if not (n_cap[0] and n_cap[1]):
        raise Fail(f"boost / cap not exercised on both sides: {n_cap}")
    # a call whose footprint fits warm.l2_bytes pays no DRAM energy
    small = ("ik,jk->ij", dict(i=256, j=256, k=256))
    cd = host.Calibration.from_values(cal.meta, cal.params, extra=dict(pw, **{
        "power.dram_pj": 500.0, "warm.l2_bytes": 6.0e7}))
    c0 = host.Calibration.from_values(cal.meta, cal.params, extra=dict(pw, **{"warm.l2_bytes": 6.0e7}))
    if host.predict(*small, N=8, regime="BURST", calib=cd).power_w != \
            host.predict(*small, N=8, regime="BURST", calib=c0).power_w:
        raise Fail("DRAM energy charged to a call that fits the L2")
    big = ("ik,jk->ij", dict(i=8192, j=8192, k=8192))
    if not host.predict(*big, N=8, regime="BURST", calib=cd).power_w > \
            host.predict(*big, N=8, regime="BURST", calib=c0).power_w:
        raise Fail("DRAM energy not charged to a call beyond the L2")
    count += 2
    # (5b) v1.18 review: the power divides by the request's cache-state time (energy / t of the
    # state, so (P - idle) t is the same in every state at a given clock), and the SUSTAINED
    # solve of a REPEAT / CLEAN request brackets the cap with that state's power
    c_e = host.Calibration.from_values(cal.meta, cal.params, extra=dict(pw, **{
        "warm.call_ns": 1200.0, "warm.clean_byte": 1.7e-4}))
    c_ec = host.Calibration.from_values(cal.meta, cal.params, extra=dict(pw, **{
        "warm.call_ns": 1200.0, "warm.clean_byte": 1.7e-4, "power.clock_boost_mhz": 2790.0,
        "power.act_w": 160.0, "power.act_gap_us": 1.0, "power.dram_pj": 80.0}))
    n_faster = 0
    for sp, ex in shapes:
        for N in (8, 14):
            pc = host.predict(sp, ex, N=N, clock_mhz=2400.0, cache="COLD", calib=c_e)
            if pc.status != "SUCCESS":
                continue
            for cc in ("REPEAT", "WARM", "CLEAN"):
                pq = host.predict(sp, ex, N=N, clock_mhz=2400.0, cache=cc, calib=c_e)
                ec, eq = (pc.power_w - 60.0) * pc.time_s, (pq.power_w - 60.0) * pq.time_s
                if abs(eq - ec) > 1e-9 * ec:
                    raise Fail(f"{cc} power not energy / its own time: {sp} {ex} N={N}")
                if pq.time_s < pc.time_s * (1 - 1e-9):
                    n_faster += 1
                    if not pq.power_w > pc.power_w:
                        raise Fail(f"a faster {cc} call does not draw more power")
                ps = host.predict(sp, ex, N=N, regime="SUSTAINED", cache=cc, calib=c_ec)
                if 1500.0 < ps.clock_mhz < 2790.0:
                    lo_, hi_ = (host.predict(sp, ex, N=N, clock_mhz=ps.clock_mhz + d, cache=cc,
                                             calib=c_ec).power_w for d in (-0.05, 0.05))
                    if not lo_ <= 450.0 <= hi_:
                        raise Fail(f"SUSTAINED {cc}: {ps.clock_mhz} MHz ({lo_} .. {hi_} W)")
                count += 1
    if not n_faster:
        raise Fail("no REPEAT / CLEAN call faster than COLD: the state-time check is vacuous")
    # (6) a v12-sized struct: parse leaves the tail alone; it predicts as the calibration without
    # the seven keys
    data = tf.encode()
    st, v12, _ = _sized_calib("imd_perf_calib_parse_ex", V12_CALIB_SIZE, data, len(data))
    want = host._PerfCalib.from_buffer_copy(bytes(full._raw))
    want.struct_size = V12_CALIB_SIZE
    if st != 0 or bytes(v12)[:V12_CALIB_SIZE] != bytes(want)[:V12_CALIB_SIZE]:
        raise Fail("v12 view (parse)")
    no118 = host.Calibration.from_values(cal.meta, cal.params, extra=extra0)
    if preds(host.Calibration(v12, host.load())) != preds(no118):
        raise Fail("a v12-sized struct does not predict as the calibration without the v1.18 keys")
    if host.Calibration(v12, host.load()).format() != no118.format():
        raise Fail("a v12-sized struct formats with v1.18 keys")
    count += 1
    return count


V119_KEY = "warm.kl_drop"


def suite_perf_v120(cal):
    """DESIGN v1.20 §6c.10 (no struct growth): the optional key kl.chain (KL slot 4, ns per unit
    of s = waves x ceil(tiles / grid) x nc x g). Absent or 0 predicts bit-identically and the KL
    features stay what they were (x[4] = 0); format 2 only, >= 0, written only when non-zero,
    round trip, in param[16]; with it a KL phase costs launch + wave + l2byte + op + max(byte
    arm, chain arm x clock scale), the feature x[4] is s (an independent transcription), only
    chain-bound KL phases change, and the prediction is non-decreasing in k_hat (through nc
    2 -> 3 and the tile doublings), in rows (through 128 / 129 and 256 / 257 CTAs), g and N."""
    count = 0
    key = "kl.chain"
    # issue 21 klstarve: an along-rows B of <= 8 x SMs / 2 rows at nc >= 4 takes K1 + K3, no KL phase,
    # so the narrow KL B cases have 536 rows (67 tiles)
    shapes = [("ik,kj->ij", dict(i=1600, k=1600, j=536)),     # KL B narrow, nc 4
              ("ik,kj->ij", dict(i=1408, k=1408, j=96)),      # nc 3
              ("ik,kj->ij", dict(i=1024, k=1536, j=1032)),    # 129 CTAs: two waves
              ("ik,jk->ij", dict(i=1536, j=96, k=4608)),      # B along k, nc 2 (KL8)
              ("abcd,cdij->abij", dict(a=40, b=40, c=40, d=40, i=67, j=8)),
              ("ik,jk->ij", dict(i=256, j=256, k=256)),       # KF: no KL phase
              ("ik,jk->ij", dict(i=2048, j=2048, k=2048))]    # wide KL: DRAM-bound
    caches = ("COLD", "REPEAT")

    def preds(c, **kw):
        return [host.predict(sp, ex, N=N, g=g, regime=rg, cache=cc, calib=c, **kw)
                for sp, ex in shapes for N in (4, 8, 14) for g in (0, 4)
                for rg in ("BURST", "SUSTAINED") for cc in caches]

    # (1) absent == explicit 0 == the calibration without the key, bit for bit, and x[4] = 0
    # the shipped calibration has kl.chain (v1.20): the baseline is the same file with it absent
    base = host.Calibration.from_values(cal.meta, dict(cal.params, **{key: 0.0}),
                                        extra=cal.extra or None)
    tb = base.format()
    if "kl.chain" in tb:
        raise Fail("kl.chain written although 0")
    explicit = host.Calibration.parse(tb + f"{key} = 0\n")
    if bytes(explicit._raw) != bytes(base._raw) or explicit.format() != tb:
        raise Fail("kl.chain: explicit 0 is not the calibration without it")
    p0 = preds(base)
    if preds(explicit) != p0:
        raise Fail("kl.chain explicitly 0 does not predict bit-identically")
    if any(q.x[4] != 0 for p in p0 for q in p.phases if q.cls == "kl"):
        raise Fail("kl.chain absent but a KL feature x[4] is not 0")
    count += len(p0) + 2
    # (2) grammar and storage
    c1 = 250.5
    full = host.Calibration.from_values(cal.meta, dict(cal.params, **{key: c1}),
                                        extra=cal.extra or None)
    tf = full.format()
    if f"\n{key} = {c1}\n" not in tf or full.params[key] != c1:
        raise Fail("kl.chain not written or not in Calibration.params")
    back = host.Calibration.parse(tf)
    if bytes(back._raw) != bytes(full._raw) or back.format() != tf:
        raise Fail("kl.chain round trip")
    slot = host.PERF_CLASSES.index("kl") * host._PERF_MAX_PARAMS + 4
    if slot != 16 or full._raw.param[slot] != c1 or any(
            full._raw.param[i] != base._raw.param[i] for i in range(host._PERF_PARAM_CAPACITY)
            if i != slot):
        raise Fail("kl.chain is not in param[16] alone")
    if [ln for ln in tf.splitlines() if ln not in tb.splitlines()] != [f"{key} = {c1}"]:
        raise Fail("kl.chain: the text differs from the calibration without it by more than "
                   "the key's line")
    for bad, why in ((f"{key} = -1\n", "negative"), (f"{key} = nan\n", "nan"),
                     (f"{key} = 1\n{key} = 1\n", "repeated")):
        try:
            host.Calibration.parse(tb + bad)
        except host.CalibrationError:
            continue
        raise Fail(f"kl.chain accepted ({why})")
    v6 = host.Calibration.load(os.path.join(ROOT, "tests/data/perf_calib_v6_format1.calib"))
    try:
        host.Calibration.parse(v6.format() + f"{key} = 1\n")
    except host.CalibrationError as e:
        if e.reason != "FORMAT2_KEY":
            raise Fail(f"kl.chain in a format-1 file: reason {e.reason}")
    else:
        raise Fail("kl.chain accepted in a format-1 file")
    if host.Calibration.parse(full.format()).params[key] != c1 or "kl.chain" in (
            host.Calibration.parse(tf.replace("format = 2", "format = 2")).extra):
        raise Fail("kl.chain round trip through parse")
    count += 6
    # (3) the model: x[4] = s (spec transcription), the max form, locality
    names = host.param_names()
    sms = cal.meta["sm_count"]
    occ = {n: v[0] for n, v in cal.kernels.items()}
    n_bound = n_same = 0
    for chain in (50.0, 300.0, 3000.0):
        cc = host.Calibration.from_values(cal.meta, dict(cal.params, **{key: chain}),
                                          extra=cal.extra or None)
        params = dict(cal.params, **{key: chain})
        for (sp, ex), N, g in itertools.product(shapes, (4, 8, 14), (0, 4)):
            for rg, cache in (("BURST", "REPEAT"), ("BURST", "COLD")):
                lw = host.lowering(sp, ex, N=N, g=g, sm_count=sms)  # issue 21: the model's KL rule is at its SM count
                pb = host.predict(sp, ex, N=N, g=g, regime=rg, cache=cache, calib=base)
                pc = host.predict(sp, ex, N=N, g=g, regime=rg, cache=cache, calib=cc)
                if pb.status != pc.status:
                    raise Fail("kl.chain changes a status")
                if pb.status != "SUCCESS":
                    continue
                for qb, qc in zip(pb.phases, pc.phases):
                    if qb.cls != "kl":
                        if repr(qb) != repr(qc):
                            raise Fail(f"kl.chain changes a non-KL phase {qb.name}")
                        continue
                    byte_arm = params["kl.byte"] * qc.x[1]
                    chain_arm = chain * qc.x[4]
                    want = phase_ns(params, names, qc) * 1e-9
                    # the cache terms act on the phase after (§6c.8): compare the COLD phase time
                    if cache == "COLD" and not close(qc.time_s, want, 1e-9):
                        raise Fail(f"kl.chain: {sp} {ex} N={N} g={g} {qc.name}: "
                                   f"{qc.time_s} vs spec {want}")
                    if chain_arm > byte_arm:
                        n_bound += 1
                        if qc.time_s < qb.time_s * (1 - 1e-12):
                            raise Fail("kl.chain made a phase faster")
                    else:
                        n_same += 1
                        if not close(qc.time_s, qb.time_s, 1e-9):
                            raise Fail(f"kl.chain changed a byte-bound KL phase: {sp} {ex}")
                    if qc.x[:4] != qb.x[:4] or qc.x[5] != qb.x[5] or qc.x[4] < 0:
                        raise Fail("kl.chain changed the other KL features")
                if cache == "COLD" and rg == "BURST":
                    along = (False, False) if sp.split(",")[0].endswith("k") and \
                        sp.split(",")[1].startswith("j") else None
                    if along is not None:
                        want_ph = spec_phases(lw, "GENERATE", along, cal.meta["l2_bytes"], occ=occ,
                                              sms=sms, tail_mod=32, kl_chain=True)
                        got_kl = [list(q.x) for q in pc.phases if q.cls == "kl"]
                        want_kl = [ph[2] for ph in want_ph if ph[0] in ("KL A", "KL B")]
                        if got_kl and got_kl != want_kl:
                            raise Fail(f"kl.chain: KL features {got_kl} vs spec {want_kl}")
    # the chain arm is clock-bound (twice the time at half the reference clock), the byte arm not
    fref = cal.power["power.clock_eff_mhz"]
    cs = host.Calibration.from_values(cal.meta, dict(cal.params, **{key: 300.0}), extra=cal.extra)
    n_clk = 0
    for (sp, ex), N in itertools.product(shapes, (4, 8)):
        kw = dict(N=N, g=0, calib=cs, cache="COLD")
        pf = host.predict(sp, ex, clock_mhz=fref, **kw)
        ph = host.predict(sp, ex, clock_mhz=fref / 2, **kw)
        if pf.status != "SUCCESS":
            continue
        for qf, qh in zip(pf.phases, ph.phases):
            if qf.cls == "kl" and not close(qh.time_s, 1e-9 * phase_ns(dict(cal.params, **{key: 300.0}),
                                                                      names, qf, 2.0), 1e-9):
                raise Fail(f"kl.chain clock scaling: {sp} {ex} {qf.name}: {qh.time_s}")
            n_clk += qf.cls == "kl" and 300.0 * qf.x[4] > cal.params["kl.byte"] * qf.x[1]
    if n_clk == 0:
        raise Fail("kl.chain: no chain-bound KL phase in the clock check")
    count += n_clk
    if n_bound == 0 or n_same == 0:
        raise Fail(f"kl.chain: no chain-bound ({n_bound}) or no byte-bound ({n_same}) KL phase")
    count += n_bound + n_same
    # (4) monotonicity of the KL phases in k_hat, rows, g and N with a strong chain arm
    strong = host.Calibration.from_values(cal.meta, dict(cal.params, **{key: 300.0}),
                                          extra=cal.extra or None)

    def kl_time(sp, ex, N, g, which="KL B"):
        p = host.predict(sp, ex, N=N, g=g, regime="BURST", cache="COLD", calib=strong)
        q = p.phase(which) if p.status == "SUCCESS" else None
        return None if q is None else q.time_s

    def check_mono(label, series):
        prev = None
        for key_, t in series:
            if t is None:
                continue
            if prev is not None and t < prev[1] * (1 - 1e-12):
                raise Fail(f"kl.chain monotonicity ({label}): {key_} {t} < {prev[0]} {prev[1]}")
            prev = (key_, t)
        return len([1 for _, t in series if t is not None])

    for N, g in ((8, 0), (8, 3), (14, 4)):
        count += check_mono(f"k_hat, N={N} g={g}", [
            (k, kl_time("ik,kj->ij", dict(i=512, k=k, j=536), N, g)) for k in range(1040, 4400, 16)])
        count += check_mono(f"k_hat along k, N={N} g={g}", [
            (k, kl_time("ik,jk->ij", dict(i=512, j=96, k=k), N, g)) for k in range(1040, 9000, 64)])
        for lo, hi in ((900, 1100), (1980, 2100), (400, 520)):
            count += check_mono(f"rows {lo}..{hi}, N={N} g={g}", [
                (j, kl_time("ik,kj->ij", dict(i=512, k=1536, j=j), N, g)) for j in range(lo, hi, 4)])
    count += check_mono("g", [(g, kl_time("ik,kj->ij", dict(i=512, k=1792, j=536), 14, g))
                              for g in range(1, 15)])
    count += check_mono("N", [(N, kl_time("ik,kj->ij", dict(i=512, k=1792, j=536), N, 0))
                              for N in range(2, 21)])
    return count


def suite_perf_v28(cal):
    """Host API 28 (DESIGN §6c.1 "DRAM floor"): dram.stream_bytes_per_s and dram.gather_ratio.
    Optional keys (absent: the v27 predictions bit for bit); a K5 or KL phase takes the max of its
    linear time and its DRAM bytes at the stream rate (at a fixed clock, BURST: in SUSTAINED a
    longer phase lowers the power and so moves the clock of the others); a gathered KL operand's floor x the ratio;
    a v27-sized struct has no floor; grammar."""
    n = 0
    text = cal.format()
    ship_dram = cal.extra
    if ship_dram.get("dram.stream_bytes_per_s") != 9e11 or ship_dram.get("dram.gather_ratio") != 1.34:
        raise Fail(f"shipped dram.* keys: {cal.dram}")
    lines = text.splitlines(True)
    nofloor = host.Calibration.parse("".join(l for l in lines if not l.startswith("dram.")))
    noratio = host.Calibration.parse("".join(l for l in lines if not l.startswith("dram.gather_ratio")))
    if nofloor.dram or host.Calibration.parse(nofloor.format()).format() != nofloor.format():
        raise Fail("a calibration without dram.* keys")
    stream = 9e11
    l2 = cal.meta["l2_bytes"]
    L = cal.extra["warm.l2_bytes"]
    res4 = cal.extra["kernel.kl4"][0]
    sms = cal.meta["sm_count"]
    # the ladder tile's writer and its reader's pack (bench/sweep_to_pack_calib.txt): Shift and Byte
    ext = dict(a=256, b=8, c=64, d=1470, Q=2976, i=48, j=48)
    for reader, gathered in (("ijcd,abcd->ijab", False), ("ijdc,abcd->ijab", True)):
        rd = host.pack_desc_for(reader, ext, operand=1, N=8)
        p, p0, pr = (host.predict_pack(rd, calib=c, regime="BURST") for c in (None, nofloor, noratio))
        kl, kl0, klr = (q.phase("pack KL") for q in (p, p0, pr))
        if kl.x != kl0.x:
            raise Fail("dram.* keys changed the pack KL features")
        # spec: KL4 rows of one tile each (k_hat > 4096), resident res4 per SM
        rows, k_hat = 256 * 8, 64 * 1470
        F = min(rows, sms * res4) * k_hat * (8 + 8)
        h = min(1.0, L / F)
        floor = (kl.x[1] + (1 - h) * kl.x[3]) / stream
        want = max(kl0.time_s, floor * (1.34 if gathered else 1.0))
        if not close(kl.time_s, want) or not close(klr.time_s, max(kl0.time_s, floor)):
            raise Fail(f"pack KL ({reader}): {kl.time_s} / {klr.time_s}, want {want} / {max(kl0.time_s, floor)}")
        if not kl.time_s > kl0.time_s:
            raise Fail(f"pack KL ({reader}): the floor does not bind on the ladder tile")
        for q, q0 in zip(p.phases, p0.phases):
            if q.name != "pack KL" and q.name != "call" and q != q0:
                raise Fail(f"dram.* keys changed the pack phase {q.name}")
        n += 3
    # K5 of the writer: x1 minus the planes left in L2 (here x4 > 0: min(planes, l2) = l2)
    w, w0 = (host.predict("acQ,bdQ->abcd", ext, N=8, calib=c, regime="BURST") for c in (None, nofloor))
    k5, k50 = w.phase("K5 crt"), w0.phase("K5 crt")
    if not (k5.x[4] > 0) or not close(k5.time_s, max(k50.time_s, (k5.x[1] - l2) / stream)) or \
            not k5.time_s > k50.time_s:
        raise Fail(f"K5 floor: {k5.time_s}, without {k50.time_s}, x {k5.x}")
    for q, q0 in zip(w.phases, w0.phases):
        if q.name not in ("K5 crt", "KL A", "KL B", "call") and q != q0:
            raise Fail(f"dram.* keys changed the phase {q.name}")
        if q.name in ("K5 crt", "KL A", "KL B") and not q.time_s >= q0.time_s:
            raise Fail(f"the floor lowered {q.name}")
    n += 2
    # a small call is not DRAM-bound: no phase moves
    for spec, e2 in (("ik,jk->ij", dict(i=256, j=256, k=256)), ("kjbc,kiac->abij", dict(a=24, b=20, c=16, i=12, j=10, k=8))):
        if host.predict(spec, e2, N=8).phases != host.predict(spec, e2, N=8, calib=nofloor).phases:
            raise Fail(f"the floor moved the small call {spec}")
        n += 1
    # a v27-sized struct (3888 bytes) has no floor: it predicts as the file without the keys
    small = host._PerfCalib.from_buffer_copy(bytes(cal._raw))
    small.struct_size = 3888
    c27 = host.Calibration(small, host.load())
    if host.predict("acQ,bdQ->abcd", ext, N=8, calib=c27, regime="BURST").phases != w0.phases:
        raise Fail("a v27-sized calibration has a floor")
    n += 1
    # grammar: >= 0; the ratio 0 or >= 1; format 2 only; once
    v6 = host.Calibration.load(os.path.join(ROOT, "tests/data/perf_calib_v6_format1.calib"))
    base = nofloor.format()
    for t, key in ((base + "dram.stream_bytes_per_s = -1\n", "dram.stream_bytes_per_s"),
                   (base + "dram.stream_bytes_per_s = x\n", "dram.stream_bytes_per_s"),
                   (base + "dram.gather_ratio = 0.5\n", "dram.gather_ratio"),
                   (base + "dram.gather_ratio = -1\n", "dram.gather_ratio"),
                   (text + "dram.gather_ratio = 2\n", "dram.gather_ratio"),
                   (v6.format() + "dram.stream_bytes_per_s = 9e11\n", "dram.stream_bytes_per_s")):
        try:
            host.Calibration.parse(t)
            raise Fail(f"accepted {key}: {t.splitlines()[-1]}")
        except host.CalibrationError as e:
            if e.key != key:
                raise Fail(f"{key}: error on {e.key} ({e.reason})")
        n += 1
    if host.Calibration.parse(base + "dram.gather_ratio = 0\n").dram:
        raise Fail("dram.gather_ratio = 0 is not absent")
    return n + 1


def suite_perf_user_tables(cal):
    """DESIGN §6c.12 (host API 30): time tables made by users. The keys cc / kernels / library /
    scope (grammar, the sm90 rule, round trip, marks), imd_perf_kernels_id and the lookup
    imd_perf_calib_for_device_ex on temporary directories. Returns the number of checks."""
    count = 0

    def refused(text, reason):
        try:
            host.Calibration.parse(text)
        except host.CalibrationError as e:
            if e.reason != reason:
                raise Fail(f"refused with {e.reason}, want {reason}: {e}")
            return
        raise Fail(f"accepted, want {reason}")

    bw_name, h100_name, rtx = ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA H100 80GB HBM3",
                               "NVIDIA GeForce RTX 4090")
    bw, _ = host.Calibration.for_device((12, 0), 188, bw_name)
    h100, _ = host.Calibration.for_device((9, 0), 132, h100_name)
    # (1) kernel numbers by table set
    for cc, want in (((8, 0), 2), ((8, 6), 2), ((8, 9), 2), ((12, 0), 2), ((9, 0), 3), ((7, 5), 0),
                     ((10, 0), 2)):
        if host.perf_kernels_id(cc) != want:
            raise Fail(f"perf_kernels_id({cc}) = {host.perf_kernels_id(cc)}, want {want}")
        count += 1

    k90, k12 = host.perf_kernels_id((9, 0)), host.perf_kernels_id((12, 0))  # k12: every card but 9.0

    def user(base, date="2026-12-10T21:00:00Z", **keys):
        ex = dict(base.extra, **keys)
        return host.Calibration.from_values(dict(base.meta, date=date), base.params, None, ex)

    # (2) grammar and round trip
    u = user(bw, cc="12.0", kernels=k12, library="d7017b1", scope="full")
    t = u.format()
    for line in ("cc = 12.0\n", f"kernels = {k12}\n", "library = d7017b1\n", "scope = full\n"):
        if line not in t:
            raise Fail(f"format lacks {line!r}")
        count += 1
    if host.Calibration.parse(t).format() != t or bytes(host.Calibration.parse(t)._raw) != bytes(u._raw):
        raise Fail("a user table does not round trip")
    if u.extra["cc"] != "12.0" or u.extra["kernels"] != k12 or u.source is not None:
        raise Fail(f"extra / source of a parsed user table: {u.extra.get('cc')} {u.source}")
    if bw.format() == t or "kernels =" in bw.format() or "cc =" in cal.format():
        raise Fail("a shipped table gained a user key")
    count += 3
    refused(t.replace(f"kernels = {k12}\n", ""), "MISSING_KEY")
    refused(t.replace("cc = 12.0\n", ""), "MISSING_KEY")
    for bad in ("12", "12.10", "0.0", "100.0", "a.b", "12.0.1"):
        refused(t.replace("cc = 12.0", f"cc = {bad}"), "VALUE")
    for bad in ("0", "-1", "1000001", "1.5"):
        refused(t.replace(f"kernels = {k12}\n", f"kernels = {bad}\n"), "VALUE")
    refused(t.replace("library = d7017b1", "library = " + "x" * 48), "TOO_LONG")
    refused(t.replace("library = d7017b1", "library ="), "VALUE")
    refused(t.replace("scope = full", "scope = two words"), "VALUE")
    refused(t.replace("format = 2", "format = 1"), "FORMAT2_KEY")
    host.Calibration.parse(t.replace("scope = full", "scope = quick:ehrenfest"))  # kept, skipped later
    count += 16
    # the sm90 rule: a 9.0 table has the sm90 class with the same number; no other card's has it
    hu = user(h100, cc="9.0", kernels=k90, scope="full", **{"sm90.kernels": k90})  # as if measured with this build
    if not hu.has_sm90 or host.Calibration.parse(hu.format()).format() != hu.format():
        raise Fail("an H100 user table")
    refused(hu.format().replace(f"\nkernels = {k90}\n", f"\nkernels = {k90 + 1}\n"), "INCONSISTENT")  # not sm90.kernels
    refused(hu.format().replace("cc = 9.0", "cc = 12.0"), "INCONSISTENT")
    refused(t.replace("cc = 12.0", "cc = 9.0"), "INCONSISTENT")
    count += 4
    # marks: a number of another build is OTHER_KERNELS; the keys alone mark nothing
    if host.perf_marks(calib=u) != frozenset():
        raise Fail(f"marks of a user table read from text: {host.perf_marks(calib=u)}")
    if host.perf_marks(calib=host.Calibration.parse(t.replace(f"kernels = {k12}\n", "kernels = 7\n"))) != {"OTHER_KERNELS"}:
        raise Fail("a table of other kernels is not marked")
    count += 2

    # (3) the lookup
    def lookup(d, name=bw_name, cc=(12, 0), sms=188):
        c, m, src, sk = host.Calibration.for_device_ex(cc, sms, name, d)
        return c, m, src, {os.path.basename(p): r for p, r in sk}

    old_env = os.environ.pop("IMMERDINK_CALIB_DIR", None)
    try:
        with tempfile.TemporaryDirectory() as d:
            def put(name, text):
                with open(os.path.join(d, name), "w") as f:
                    f.write(text)
            put("a.calib", t)
            put("b-older.calib", user(bw, date="2026-12-09T08:00:00Z", cc="12.0", kernels=k12).format())
            put("noke.calib", bw.format())
            put("bad.calib", "nonsense\n")
            put("k-other.calib", t.replace(f"kernels = {k12}\n", f"kernels = {k12 + 1}\n"))
            put("sm170.calib", t.replace("sm_count = 188", "sm_count = 170"))
            put("other.calib", t.replace(bw_name, "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"))
            put("quick.calib", t.replace("scope = full", "scope = quick:ehrenfest"))
            put("ignored.txt", t)
            os.mkdir(os.path.join(d, "dir.calib"))
            fifo = hasattr(os, "mkfifo")
            if fifo:
                os.mkfifo(os.path.join(d, "fifo.calib"))  # never opened: the lookup cannot block
            c, m, src, sk = lookup(d)
            want = {"b-older.calib": "SUPERSEDED", "noke.calib": "NO_KEYS", "bad.calib": "INVALID",
                    "k-other.calib": "OTHER_KERNELS", "sm170.calib": "OTHER_CARD", "other.calib": "OTHER_CARD",
                    "quick.calib": "SCOPE"}
            if fifo:
                want["fifo.calib"] = "UNREADABLE"
            if src != "USER" or m != {"USER_TABLE"} or c.meta["date"] != "2026-12-10T21:00:00Z" or \
                    c.source != "USER" or sk != want:
                raise Fail(f"lookup: {src} {m} {c.meta['date']} {sk}")
            if host.perf_marks(calib=c) != {"USER_TABLE"} or c.format() != t:
                raise Fail("the chosen table's marks or text")
            count += 3
            # a tie on the date goes to the greater file name; a newer date wins over the name
            put("z-same.calib", t.replace("library = d7017b1", "library = zzz"))
            c, _, _, sk = lookup(d)
            if c.extra["library"] != "zzz" or sk.get("a.calib") != "SUPERSEDED":
                raise Fail(f"tie: {c.extra['library']} {sk.get('a.calib')}")
            put("0-newest.calib", user(bw, date="2026-12-11T00:00:00Z", cc="12.0", kernels=k12).format())
            c, _, _, sk = lookup(d)
            if c.meta["date"] != "2026-12-11T00:00:00Z" or sk.get("z-same.calib") != "SUPERSEDED":
                raise Fail("the newest date does not win")
            count += 2
            # another card: nothing of its own here, its shipped table; the 5090 a stand-in
            c, m, src, sk = lookup(d, rtx, (8, 9), 128)
            if src != "SHIPPED_CARD" or m != frozenset() or c.format() != cal.format() or \
                    set(sk.values()) - {"OTHER_CARD", "INVALID", "NO_KEYS", "UNREADABLE"}:
                raise Fail(f"4090 with a Blackwell directory: {src} {m} {sk}")
            c, m, src, _ = lookup(d, "NVIDIA GeForce RTX 5090", (12, 0), 170)
            if src != "DEFAULT" or m != {"OTHER_CARD"} or c.format() != bw.format():
                raise Fail(f"5090: {src} {m}")
            count += 2
            # "" = no directory; None = the environment variable, unset = none
            _, _, src, sk = lookup("")
            _, _, src2, sk2 = lookup(None)
            os.environ["IMMERDINK_CALIB_DIR"] = d
            _, m3, src3, _ = lookup(None)
            os.environ["IMMERDINK_CALIB_DIR"] = ""
            _, _, src4, _ = lookup(None)
            del os.environ["IMMERDINK_CALIB_DIR"]
            if (src, sk, src2, sk2, src3, m3, src4) != ("SHIPPED_CARD", {}, "SHIPPED_CARD", {}, "USER",
                                                        {"USER_TABLE"}, "SHIPPED_CARD"):
                raise Fail(f"directory choice: {src} {src2} {src3} {src4}")
            count += 4
        # a directory that does not exist: reported, not an error
        _, _, src, sk = lookup("/nonexistent/immerdink-calib")
        if src != "SHIPPED_CARD" or list(sk.values()) != ["UNREADABLE"]:
            raise Fail(f"missing directory: {src} {sk}")
        # an H100 user table is chosen for the H100, with the sm90 class's own mark
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "h100.calib"), "w") as f:
                f.write(hu.format())
            c, m, src, sk = lookup(d, h100_name, (9, 0), 132)
            if src != "USER" or m != {"USER_TABLE", "APPROXIMATE"} or not c.has_sm90 or sk:
                raise Fail(f"H100 user table: {src} {m} {sk}")
            _, _, src, sk = lookup(d, "NVIDIA H200", (9, 0), 132)
            if src != "SHIPPED_CARD" or sk != {"h100.calib": "OTHER_CARD"}:
                raise Fail(f"H200 with an H100 user table: {src} {sk}")
        # B200 (host API 29): its predicted table until a user's own is there; the bits do not mix
        b200, _ = host.Calibration.for_device((10, 0), 148, "NVIDIA B200")
        with tempfile.TemporaryDirectory() as d:
            c, m, src, _ = lookup(d, "NVIDIA B200", (10, 0), 148)
            if src != "SHIPPED_CARD" or m != {"APPROXIMATE", "PREDICTED"} or c.format() != b200.format():
                raise Fail(f"B200 without a user table: {src} {m}")
            mine = host.Calibration.from_values(
                dict(cal.meta, gpu="NVIDIA B200", sm_count=148, date="2026-12-23"), cal.params, None,
                dict(cal.extra, cc="10.0", kernels=k12, scope="full"))
            with open(os.path.join(d, "b200.calib"), "w") as f:
                f.write(mine.format())
            c, m, src, sk = lookup(d, "NVIDIA B200", (10, 0), 148)
            if src != "USER" or m != {"USER_TABLE"} or c.format() != mine.format() or sk:
                raise Fail(f"B200 with a user table: {src} {m} {sk}")
            # its encode form alone: chosen only with the sm_90 kernels' number, and only for a 10.0 card
            enc = host.Calibration.from_values(dict(b200.meta, version="mine", date="2026-12-24"), b200.params, None,
                                               dict(b200.extra, cc="10.0", kernels=k12, scope="full")).format()
            for num, want in ((k90, "USER"), (7, "OTHER_KERNELS")):
                with open(os.path.join(d, "enc.calib"), "w") as f:
                    f.write(enc.replace(f"\nsm90.kernels = {k90}\n", f"\nsm90.kernels = {num}\n"))
                c, m, src, sk = lookup(d, "NVIDIA B200", (10, 0), 148)
                if (sk.get("enc.calib", "USER") != want or src != "USER" or "OTHER_KERNELS" in m or
                        (c.meta["version"] == "mine") != (num == k90)):
                    raise Fail(f"B200 encode form with sm90.kernels {num}: {src} {m} {sk}")
            for cc in ("8.9", "10.3", "12.0"):
                refused(enc.replace("\ncc = 10.0\n", f"\ncc = {cc}\n"), "INCONSISTENT")
            count += 5
        # NOT_MEASURED: not for a class the user's full table has rates for, except beta; the shipped table keeps it
        sq = {"i": 4096, "j": 4096, "k": 512}
        for cal_, beta_only, want in ((h100, False, True), (hu, False, False), (hu, True, True)):
            p = host.predict("ik,jk->ij", sq, N=8, mode="DIRECT", calib=cal_, alpha_zero=beta_only, beta=beta_only)
            if ("NOT_MEASURED" in host.perf_marks(p, calib=cal_)) != want:
                raise Fail(f"NOT_MEASURED of {[q.cls for q in p.phases]}: {host.perf_marks(p, calib=cal_)}")
            count += 1
        # the user keys next to the to_pack.* and dram.* keys (host API 27, 28): all survive
        both = user(cal, cc="8.9", kernels=k12, scope="full")
        if not both.to_pack or both.to_pack != cal.to_pack or not both.dram or both.dram != cal.dram or \
                bytes(host.Calibration.parse(both.format())._raw) != bytes(both._raw):
            raise Fail("a user table with to_pack.* and dram.* keys")
        count += 6
    finally:
        if old_env is None:
            os.environ.pop("IMMERDINK_CALIB_DIR", None)
        else:
            os.environ["IMMERDINK_CALIB_DIR"] = old_env
    return count

def suite_perf_v119(cal):
    """DESIGN v1.19 §6c.9 (host API 13, no struct growth): the optional key warm.kl_drop, the
    share of the REPEAT / WARM saving that KL reads do not get (stored in the last parameter
    slot past the classes). Absent or 0 predicts bit-identically; format 2 only, a number in
    [0, 1], written only when non-zero, round trip; KL phases keep (1 - d) of the saving, every
    other phase, COLD and CLEAN are unchanged; d = 1 puts a KL read at its COLD time."""
    count = 0
    shapes = [("ik,kj->ij", dict(i=1600, k=1600, j=100)),     # KL, narrow n, inputs resident
              ("abcd,cdij->abij", dict(a=40, b=40, c=40, d=40, i=10, j=10)),  # the Jacobi view
              ("ik,jk->ij", dict(i=1024, j=1024, k=1024)),   # KF, inputs resident
              ("ik,jk->ij", dict(i=256, j=256, k=256)),
              ("ik,jk->ij", dict(i=2048, j=2048, k=2048)),   # KL, nothing resident
              ("ik,jk->ij", dict(i=1500, j=96, k=40000))]
    caches = ("COLD", "REPEAT", "WARM", "CLEAN")

    def preds(c):
        return [host.predict(sp, ex, N=N, g=g, regime=rg, cache=cc, calib=c)
                for sp, ex in shapes for N in (4, 8, 14) for g in (0, 4)
                for rg in ("BURST", "SUSTAINED") for cc in caches]

    # (1) absent == explicit 0 == the calibration without the key, bit for bit
    extra0 = dict(cal.extra, **{V119_KEY: 0.0})
    base = host.Calibration.from_values(cal.meta, cal.params, extra=extra0)
    tb = base.format()
    if f"\n{V119_KEY} = " in tb:
        raise Fail("warm.kl_drop written although 0")
    explicit = host.Calibration.parse(tb + f"{V119_KEY} = 0\n")
    if bytes(explicit._raw) != bytes(base._raw) or explicit.format() != tb:
        raise Fail("warm.kl_drop: explicit 0 is not the calibration without it")
    p0 = preds(base)
    if preds(explicit) != p0:
        raise Fail("warm.kl_drop explicitly 0 does not predict bit-identically")
    count += len(p0) + 1
    # (2) grammar: optional, format 2 only, a number in [0, 1], not repeated
    d1 = 0.35
    full = host.Calibration.from_values(cal.meta, cal.params, extra=dict(extra0, **{V119_KEY: d1}))
    tf = full.format()
    if f"\n{V119_KEY} = " not in tf or full.warm[V119_KEY] != d1 or full.extra[V119_KEY] != d1:
        raise Fail("warm.kl_drop not written or not in Calibration.warm / .extra")
    back = host.Calibration.parse(tf)
    if bytes(back._raw) != bytes(full._raw) or back.format() != tf:
        raise Fail("warm.kl_drop round trip")
    # the slot is the named constant (the last slot); the file names the key, so the text does
    # not depend on it: the key's line is the only difference to the calibration without it
    if (host._PERF_PARAM_KL_DROP_SLOT != host._PERF_PARAM_CAPACITY - 1 or
            host._PERF_PARAM_KL_DROP_SLOT < len(host.PERF_CLASSES) * host._PERF_MAX_PARAMS or
            full._raw.param[host._PERF_PARAM_KL_DROP_SLOT] != d1 or
            any(full._raw.param[i] != base._raw.param[i]
                for i in range(host._PERF_PARAM_CAPACITY) if i != host._PERF_PARAM_KL_DROP_SLOT)):
        raise Fail("warm.kl_drop is not in param[IMD_PERF_PARAM_KL_DROP_SLOT] alone")
    if [ln for ln in tf.splitlines() if ln not in tb.splitlines()] != [f"{V119_KEY} = {d1}"]:
        raise Fail("warm.kl_drop: the text differs from the calibration without it by more "
                   "than the key's line")
    count += 2
    v6 = host.Calibration.load(os.path.join(ROOT, "tests/data/perf_calib_v6_format1.calib"))
    for why, (t, reason) in {"format-2 key in format 1": (v6.format() + f"{V119_KEY} = 0.5\n",
                                                          "FORMAT2_KEY"),
                             "negative": (tb + f"{V119_KEY} = -0.1\n", "VALUE"),
                             "above 1": (tb + f"{V119_KEY} = 1.01\n", "VALUE"),
                             "not a number": (tb + f"{V119_KEY} = nan\n", "VALUE"),
                             "repeated": (tf + f"{V119_KEY} = 0.5\n", "REPEATED_KEY")}.items():
        try:
            host.Calibration.parse(t)
            raise Fail(f"accepted warm.kl_drop: {why}")
        except host.CalibrationError as e:
            if e.reason != reason or e.key != V119_KEY:
                raise Fail(f"warm.kl_drop {why}: {e.reason} {e.key}")
        count += 1
    for ok in (0.0, 1.0, 0.75):
        host.Calibration.parse(tb + f"{V119_KEY} = {ok}\n")
        count += 1
    # (3) the rule: with a small Delta nothing is clamped, so a KL phase's REPEAT time is
    # COLD - (1 - d) (COLD - REPEAT at d = 0); every other phase, COLD and CLEAN are unchanged
    lw, dl = 6.0e7, 1e-4
    cw = host.Calibration.from_values(cal.meta, cal.params, extra=dict(
        extra0, **{"warm.l2_bytes": lw, "warm.l2byte": dl}))
    n_seen = {"kl": 0, "kf": 0, "kl_none": 0}
    for d in (0.25, 0.8, 1.0):
        cd = host.Calibration.from_values(cal.meta, cal.params, extra=dict(
            extra0, **{"warm.l2_bytes": lw, "warm.l2byte": dl, V119_KEY: d}))
        for sp, ex in shapes:
            for N in (4, 8, 14):
                for g in (0, 4):
                    kw = dict(N=N, g=g, regime="BURST")
                    c0 = {st: host.predict(sp, ex, cache=st, calib=cw, **kw) for st in caches}
                    cx = {st: host.predict(sp, ex, cache=st, calib=cd, **kw) for st in caches}
                    if c0["COLD"].status != "SUCCESS":
                        continue
                    if repr(cx["COLD"]) != repr(c0["COLD"]) or repr(cx["CLEAN"]) != repr(c0["CLEAN"]):
                        raise Fail(f"warm.kl_drop changed COLD / CLEAN: {sp} {ex} N={N} g={g}")
                    if [q.time_s for q in cx["WARM"].phases] != [q.time_s for q in cx["REPEAT"].phases]:
                        raise Fail("WARM is not REPEAT with warm.kl_drop")
                    for a, b, r in zip(c0["COLD"].phases, c0["REPEAT"].phases, cx["REPEAT"].phases):
                        if a.cls == "kl":
                            want = a.time_s - (1 - d) * (a.time_s - b.time_s)
                            if not close(r.time_s, want, 1e-12):
                                raise Fail(f"KL phase {r.name}: {r.time_s} vs {want} (d={d})")
                            n_seen["kl" if a.time_s != b.time_s else "kl_none"] += 1
                            if d == 1.0 and r.time_s != a.time_s:
                                raise Fail("d = 1: a KL read keeps part of the saving")
                        else:
                            if r.time_s != b.time_s:
                                raise Fail(f"warm.kl_drop changed the non-KL phase {r.name}")
                            n_seen["kf"] += a.cls == "kf" and a.time_s != b.time_s
                    count += 1
    if not (n_seen["kl"] and n_seen["kf"] and n_seen["kl_none"]):
        raise Fail(f"warm.kl_drop: the rule is not exercised on all sides: {n_seen}")
    return count


def suite_calib_errors(cal, lib_path):
    """Host API 10 (DESIGN §6c.3): every calibration rejection as a CalibrationError with its
    line, reason, key and message; the shipped calibration loads (no error kept); the
    generation-time checks of bench/perf_fit.py (check_meta, fit_text, --check) on a notes
    value one byte over its field and on other malformed metadata."""
    import tempfile
    sys.path.insert(0, os.path.join(ROOT, "bench"))
    import perf_fit
    n = 0
    text = cal.format()
    lines = text.split("\n")
    nl = len(lines)            # the line after the last ("...\n" ends with an empty item)
    ln = {l.split(" = ")[0]: i + 1 for i, l in enumerate(lines) if " = " in l}
    notes128 = "n" * 128

    def drop(key):
        return "\n".join(l for l in lines if not l.startswith(key + " = "))

    def subst(key, value):
        return "\n".join((f"{key} = {value}" if l.startswith(key + " = ") else l) for l in lines)

    cases = [  # (text, reason, line, key, message part)
        (subst("notes", notes128), "TOO_LONG", ln["notes"], "notes",
         "notes: value is 128 bytes, the field holds 127"),
        (subst("gpu", "g" * 64), "TOO_LONG", ln["gpu"], "gpu", "the field holds 63"),
        (subst("clocks", "§" * 64), "TOO_LONG", ln["clocks"], "clocks",
         "value is 128 bytes"),    # UTF-8 bytes, not characters
        (text + "bogus.key = 1\n", "UNKNOWN_KEY", nl, "bogus.key", "unknown key"),
        (text + "k5.byte = 1\n", "REPEATED_KEY", nl, "k5.byte",
         f"repeated key (first on line {ln['k5.byte']})"),
        (drop("k5.byte"), "MISSING_KEY", 0, "k5.byte", "missing key"),
        (drop("band.call_mid"), "MISSING_KEY", 0, "band.call_mid", "missing key"),
        (drop("gpu"), "MISSING_KEY", 0, "gpu", "missing key"),
        (subst("format", "3"), "VALUE", ln["format"], "format", "(want 1 or 2)"),
        (subst("kl.byte", "-1"), "VALUE", ln["kl.byte"], "kl.byte", "invalid value '-1'"),
        (subst("sm_count", "0"), "VALUE", ln["sm_count"], "sm_count", "[1, 1000000]"),
        (subst("band.call_mid", "1.2 1.1"), "VALUE", ln["band.call_mid"], "band.call_mid",
         "lo <= hi"),
        ("kl.byte\n" + text, "SYNTAX", 1, "", "'kl.byte' is not"),
        (subst("rank.tie_ratio", "2"), "INCONSISTENT", 0, "rank.tie_ratio", "[1, 1.25]"),
    ]
    if cal.power["power.cap_w"] > 0:
        cases.append((subst("power.clock_min_mhz", "1e9"), "INCONSISTENT", 0,
                      "power.clock_min_mhz", "power.cap_w > 0 needs"))
    if cal.file_format == 2:
        cases.append((subst("format", "1"), "FORMAT2_KEY", None, None,
                      "a format-2 key in a format-1 calibration"))
    for t, reason, line, key, msg in cases:
        try:
            host.Calibration.parse(t)
            raise Fail(f"accepted a calibration ({reason}, {key})")
        except host.CalibrationError as e:
            if (e.reason != reason or (line is not None and e.line != line) or
                    (key is not None and e.key != key) or msg not in e.message or
                    not isinstance(e, ValueError) or msg not in str(e)):
                raise Fail(f"{reason} {key}: got {e.reason} line {e.line} key {e.key!r}: "
                           f"{e.message!r}")
        n += 1
    # 127 bytes fit
    if host.Calibration.parse(subst("notes", "n" * 127)).meta["notes"] != "n" * 127:
        raise Fail("a 127-byte notes value")
    # load: a missing file, the committed over-long test vector (line 9)
    try:
        host.Calibration.load("/nonexistent/x.calib")
        raise Fail("loaded a missing file")
    except host.CalibrationError as e:
        if e.reason != "FILE" or e.line != 0 or "cannot open" not in e.message:
            raise Fail(f"missing file: {e}")
    vec = os.path.join(ROOT, "tests/data/perf_calib_notes_too_long.calib")
    try:
        host.Calibration.load(vec)
        raise Fail("loaded the over-long notes vector")
    except host.CalibrationError as e:
        if (e.reason, e.line, e.key) != ("TOO_LONG", 9, "notes"):
            raise Fail(f"over-long notes vector: {e}")
    # the shipped calibration parses: nothing kept, predict with calib=None works
    h = host.load(lib_path)
    if h.shipped_calib_error is not None:
        raise Fail(f"shipped calibration: {h.shipped_calib_error}")
    h.check_shipped_calib()
    n += 4
    # perf_fit: the generation-time checks
    good = dict(cal.meta)
    if perf_fit.check_meta(good):
        raise Fail(f"check_meta on the shipped metadata: {perf_fit.check_meta(good)}")
    bad_meta = {"notes": notes128, "gpu": "a\nb", "version": " v", "clocks": "§" * 64,
                "date": "2026-10-06 "}
    probs = perf_fit.check_meta(bad_meta)
    for want in ("notes: 128 bytes, the calibration field holds 127", "gpu: contains a line break",
                 "version: leading or trailing blank", "clocks: 128 bytes",
                 "date: leading or trailing blank"):
        if not any(want in p for p in probs):
            raise Fail(f"check_meta missed {want!r}: {probs}")
    cut = perf_fit.fit_text("§" * 100, "notes")      # 200 bytes -> 63 characters, 126 bytes
    if cut != "§" * 63 or perf_fit.fit_text("short", "notes") != "short":
        raise Fail(f"fit_text: {cut!r}")
    if perf_fit.check_meta({"notes": perf_fit.fit_text("x" * 500 + " ", "notes")}):
        raise Fail("fit_text output does not pass check_meta")
    with tempfile.TemporaryDirectory() as d:
        ok_path = os.path.join(d, "ok.calib")
        with open(ok_path, "w") as f:
            f.write(text)
        if perf_fit.check_calibration_file(ok_path, lib_path):
            raise Fail(f"--check on a good file: {perf_fit.check_calibration_file(ok_path)}")
        probs = perf_fit.check_calibration_file(vec, lib_path)
        if (len(probs) != 2 or ":9: notes: 128 bytes" not in probs[0] or
                "[TOO_LONG]" not in probs[1]):
            raise Fail(f"--check on the over-long vector: {probs}")
        for argv, code in ((["--check", ok_path], 0), (["--check", ok_path, vec], 1)):
            try:
                perf_fit.main(argv + ["--lib", lib_path])
                raise Fail(f"perf_fit {argv}: no exit")
            except SystemExit as e:
                if e.code != code:
                    raise Fail(f"perf_fit {argv}: exit {e.code}, want {code}")
    return n + 8


def sm90_expect(th, descs, ext, N, g, pack_b=False, l2byte=0.0):
    """Issue 23 (DESIGN §6c.11), written from the text and not from perf.cpp: the encode and GEMM
    phases of a two-operand GEMM C[j + n i (+ batch)] with descs = (A, B) in the GEMM's roles, each
    (along_rows, direct); l2byte = kl.l2byte. Returns {phase: ns} and whether an mma.sync phase is
    expected."""
    S = 132
    b, m, n, k = ext
    k_hat, n_hat = -(-k // 64) * 64, -(-n // 16) * 16
    out, mma = {}, False
    for x, (rows, (along, direct)) in enumerate(zip((m, n), descs)):
        if x == 1 and pack_b:
            continue
        tk = 512 if along else min(4096, max(64, 2 ** math.ceil(math.log2(k_hat))))
        nc, per = -(-k_hat // tk), S * (2 if -(-k_hat // tk) <= 2 else 1)
        blocks = -(-(b * rows) // (4096 // tk))  # one pivot: no radix in these shapes
        slots = -(-blocks // per) * per * 4096 * nc
        out["KL A" if x == 0 else "KL B"] = slots * (th["slot"] + th["slot_mod"] * min(g, N) + (
            8 * l2byte if direct else th["reread"]) * max(nc - 2, 0) / nc)
    gemm = 0.0
    for g0 in range(0, N, g):
        z = min(g, N - g0) * b
        for k0 in range(0, k_hat, 131008):
            kc = min(131008, k_hat - k0)
            tm, tn, kt = -(-m // 128), -(-n_hat // 256), -(-kc // 128)
            w = tm * tn * z / S
            gain = -(1.98 + w * (-0.45 - 0.53 * kt))
            fast = (min(m, n_hat) >= 256 and kc >= 128 and tm * tn * z >= (0.5 if kt > 1 else 8) * S and
                    gain >= max(0.75, 0.10 * 1.13 * w * kt))  # a pack in the B role included, for any n (§6b.4)
            if fast:
                gemm += -(-(tm + tm % 2) * tn * z // S) * (th["wave"] + th["wave_k"] * kc)
            mma |= not fast
    out["K4 gemm"] = gemm
    return out, mma


def suite_perf_b200(cal):
    """Issue 109 (DESIGN §6c.11, host API 29): the predicted B200 table. Its canonical text and round trip,
    its marks, the encode form alone (sm90.wave = sm90.wave_k = 0: KL priced by the sm90 encode terms, K4 by
    the mma.sync k4_* classes and the reference rules), and PREDICTED from the version text only."""
    count = 0
    b200, marks = host.Calibration.for_device((10, 0), 148, "NVIDIA B200")
    with open(os.path.join(ROOT, "src/host/calib/b200_sm100_predicted.calib")) as f:
        text = f.read()
    if b200.format() != text or bytes(host.Calibration.parse(text)._raw) != bytes(b200._raw):
        raise Fail("the B200 table is not its canonical text, or does not round trip")
    if host.Calibration.from_values(b200.meta, b200.params, extra=b200.extra).format() != text:
        raise Fail("from_values of the B200 table")
    if marks != {"APPROXIMATE", "PREDICTED"} or b200.meta["gpu"] != "NVIDIA B200" or b200.meta["sm_count"] != 148:
        raise Fail(f"for_device(B200): {b200.meta['gpu']} {marks}")
    if b200.has_sm90 or not b200.has_sm90_encode or b200.params["sm90.wave"] != 0:
        raise Fail("the B200 table must have the encode form alone")
    if host.perf_marks(calib=b200) != {"APPROXIMATE", "PREDICTED"}:
        raise Fail("perf_marks of the B200 table")
    # the DRAM floor (§6c.14): this bandwidth-bound call was predicted 1.7x faster than its bytes allow
    ext = {"i": 21, "a": 978, "j": 21, "b": 978}
    p = host.predict("ia,jb->iajb", ext, N=8, calib=b200)
    want = (8 * 21**2 * 978**2 - 132644864) / 7.7e12  # A and B fit in the L2; C's excess at the peak rate
    if abs(p.floor_s / want - 1) > 1e-12 or p.time_s != p.floor_s:
        raise Fail(f"B200 DRAM floor {p.floor_s}, expected {want}; time {p.time_s}")
    count += 6
    # the encode form alone: KL phases of class sm90, K4 of an mma.sync class, the reference table set's K4 rule
    h200, _ = host.Calibration.for_device((9, 0), 132, "NVIDIA H200")
    for spec, ext in (("ik,jk->ij", {"i": 4096, "j": 4096, "k": 4096}), ("ik,jk->ij", {"i": 2048, "j": 2048, "k": 32768}),
                      ("ik,jk->ij", {"i": 1000, "j": 64, "k": 50000})):
        p = host.predict(spec, ext, N=14, calib=b200)
        cls = {q.name: q.cls for q in p.phases}
        if cls.get("KL A") != "sm90" or not cls.get("K4 gemm", "").startswith("k4_"):
            raise Fail(f"B200 phases {ext}: {cls}")
        if host.perf_marks(p, calib=b200) != {"APPROXIMATE", "PREDICTED", "NOT_MEASURED"}:  # a k4_* phase
            raise Fail(f"B200 prediction marks {ext}")
        # same K4 configuration as the default (reference) table at the same SM count
        ref = host.Calibration.from_values({**cal.meta, "sm_count": 148}, cal.params, extra=cal.extra)
        if p.k4_config != host.predict(spec, ext, N=14, calib=ref).k4_config:
            raise Fail(f"B200 K4 configuration {ext}: not the reference rule")
        # the encode phase is the H200 form: the same features as with the H200 table at 148 SMs
        h148 = host.Calibration.from_values({**h200.meta, "sm_count": 148}, h200.params, extra=h200.extra)
        q = host.predict(spec, ext, N=14, calib=h148)
        if [x.x for x in p.phases if x.name == "KL A"] != [x.x for x in q.phases if x.name == "KL A"]:
            raise Fail(f"B200 encode features {ext}")
        count += 3
    # PREDICTED comes from the version text alone; a measured H200 table renamed is not predicted
    pv = host.Calibration.from_values({**h200.meta, "version": "predicted, a test"}, h200.params, extra=h200.extra)
    if host.perf_marks(calib=pv) != {"APPROXIMATE", "OTHER_KERNELS", "PREDICTED"} or \
            host.perf_marks(calib=h200) != {"APPROXIMATE", "OTHER_KERNELS"}:
        raise Fail("PREDICTED from the version text")
    d4 = host.Calibration.from_values({**cal.meta, "version": "predicted 4090"}, cal.params, extra=cal.extra)
    if host.perf_marks(calib=d4) != {"PREDICTED"}:
        raise Fail("PREDICTED on a table without the sm90 class")
    return count + 2


def suite_perf_floor(cal):
    """DESIGN §6c.14 (host API 30): the call-level DRAM floor. The key l2_physical_bytes (grammar,
    round trip, written only when set), no key = no floor (bit-identical predictions), the floor's
    formula on an outer product and a pack, time_s / time_lo_s at least it, a packed operand and a
    broadcast read count no bytes. Returns the number of checks."""
    count = 0
    ex = dict(cal.extra)
    ex.pop("l2_physical_bytes", None)
    nofl = host.Calibration.from_values(cal.meta, cal.params, extra=ex)
    l2, peak = 50.0 * 2**20, cal.meta["peak_dram_bytes_per_s"]
    fl = host.Calibration.from_values(cal.meta, cal.params, extra=dict(ex, l2_physical_bytes=l2))
    t0, t1 = nofl.format(), fl.format()
    if "l2_physical_bytes" in t0 or f"\nl2_physical_bytes = {int(l2)}\n" not in t1:
        raise Fail("l2_physical_bytes written although 0, or not written")
    back = host.Calibration.parse(t1)
    if bytes(back._raw) != bytes(fl._raw) or back.format() != t1:
        raise Fail("l2_physical_bytes round trip")
    if bytes(host.Calibration.parse(t0 + "l2_physical_bytes = 0\n")._raw) != bytes(nofl._raw):
        raise Fail("l2_physical_bytes = 0 is not the calibration without the key")
    for bad, reason in (("-1", "VALUE"), ("x", "VALUE")):
        try:
            host.Calibration.parse(t0 + f"l2_physical_bytes = {bad}\n")
            raise Fail(f"accepted l2_physical_bytes = {bad}")
        except host.CalibrationError as e:
            if e.reason != reason or e.key != "l2_physical_bytes":
                raise Fail(f"l2_physical_bytes = {bad}: {e.reason} {e.key}")
    count += 5
    # the outer product ia,jb->iajb of the T103 finding (3.37 GB written): bandwidth-bound
    ext = {"i": 21, "a": 978, "j": 21, "b": 978}
    p0 = host.predict("ia,jb->iajb", ext, N=8, calib=nofl)
    p1 = host.predict("ia,jb->iajb", ext, N=8, calib=fl)
    inp, out = 8.0 * 2 * 21 * 978, 8.0 * 21 * 978 * 21 * 978
    want = (max(0.0, inp - l2) + max(0.0, out - l2)) / peak
    if p0.floor_s != 0 or abs(p1.floor_s - want) > 1e-12 * want:
        raise Fail(f"outer product floor {p1.floor_s} != {want} (or nonzero without the key)")
    if p1.time_s != max(p0.time_s, want) or p1.time_lo_s < p1.floor_s or p1.time_hi_s < p1.time_s:
        raise Fail("time_s / band not clamped at the floor")
    count += 2
    # a floor that binds (peak DRAM 0.4 TB/s): time = floor, band low = floor, band high from it
    slow = host.Calibration.from_values(dict(cal.meta, peak_dram_bytes_per_s=0.4e12), cal.params,
                                        extra=dict(ex, l2_physical_bytes=l2))
    q0 = host.predict("ia,jb->iajb", ext, N=8, calib=nofl)
    q1 = host.predict("ia,jb->iajb", ext, N=8, calib=slow)
    wq = (max(0.0, inp - l2) + max(0.0, out - l2)) / 0.4e12
    if abs(q1.floor_s - wq) > 1e-12 * wq or not q1.floor_s > q0.time_s * 1.5:
        raise Fail("the binding case does not bind")
    if q1.time_s != q1.floor_s or q1.time_lo_s != q1.floor_s or not q1.time_hi_s >= q1.time_s or \
            abs(sum(p.time_s for p in q1.phases) - sum(p.time_s for p in q0.phases)) > 1e-15:
        raise Fail("a binding floor: time / band not clamped, or the phases changed")
    # an edited band below 1 (the parser allows it): the interval never inverts
    bad = dict(slow.extra, **{k: (0.5, 0.9) for k in slow.extra if k.startswith("band.call")})
    q2 = host.predict("ia,jb->iajb", ext, N=8, calib=host.Calibration.from_values(
        slow.meta, slow.params, extra=bad))
    if not (q2.time_lo_s <= q2.time_s <= q2.time_hi_s):
        raise Fail("a band below 1 inverts the floored interval")
    count += 3
    # format 1 has no floor (the key is format 2): a format-1 struct with the field set predicts as
    # its own format-1 text does
    raw = host._PerfCalib.from_buffer_copy(bytes(fl._raw))
    raw.format = 1
    f1 = host.Calibration(raw, host.load())
    if host.predict("ia,jb->iajb", ext, N=8, calib=f1).floor_s != 0:
        raise Fail("a format-1 calibration predicts with the DRAM floor")
    count += 1
    # §6c.12 strings: what would not parse back is refused (a line break would inject a key)
    # (set in the struct: from_values assembles text, where a line break is already a new line)
    for kk, v in (("library", b"abc\nl2_physical_bytes = 1e30"), ("scope", b"my scope"),
                  ("library", b" padded")):
        raw = host._PerfCalib.from_buffer_copy(bytes(nofl._raw))
        setattr(raw, kk, v)
        try:
            host.Calibration(raw, host.load()).format()
            raise Fail(f"{kk} = {v!r} formatted")
        except host.ImmerdinkError:
            pass
        count += 1
    # small and compute-bound calls: the floor does not bind; predictions identical to no key
    for spec, e in (("ik,jk->ij", {"i": 512, "j": 512, "k": 512}),
                    ("ik,jk->ij", {"i": 4096, "j": 4096, "k": 4096})):
        a, b = host.predict(spec, e, N=8, calib=nofl), host.predict(spec, e, N=8, calib=fl)
        if a.time_s != b.time_s or a.time_lo_s != b.time_lo_s or b.floor_s > b.time_s:
            raise Fail(f"floor changed a non-bound call {e}")
        count += 1
    fls0 = host.Calibration.from_values(cal.meta, cal.params, extra=dict(ex, l2_physical_bytes=2.0**20))
    # a packed A: its bytes are read from the pack (§6c.14 counts the pack call's own floor)
    e = {"i": 65536, "j": 64, "k": 16384}
    pa = host.pack_desc_for("ik,jk->ij", e, operand=0, N=8)
    pp = host.predict("ik,jk->ij", e, N=8, packing=(pa, None), calib=fl)
    pu = host.predict("ik,jk->ij", e, N=8, calib=fl)
    bb, cc = 8.0 * 64 * 16384, 8.0 * 65536 * 64
    if abs(pp.floor_s - (max(0, bb - l2) + max(0, cc - l2)) / peak) > 1e-15 or not pu.floor_s > pp.floor_s:
        raise Fail("a packed operand's bytes are counted in the contract floor")
    pk = host.predict_pack(pa, calib=fl)
    a_bytes = 8.0 * 65536 * 16384
    if abs(pk.floor_s - (max(0, a_bytes - l2) + max(0, pk.pack_bytes - l2)) / peak) > 1e-15:
        raise Fail("the pack floor is not (operand, pack buffer)")
    count += 2
    # a product written as a reader's pack: the output is the pack, not C (host API 27's prediction)
    e3 = {"i": 4096, "j": 4096, "k": 64, "l": 8}
    rd = host.pack_desc_for("ij,lj->il", e3, operand=0, N=8)
    tp0 = host.predict_to_pack("ik,jk->ij", e3, reader=rd, N=8, calib=nofl)
    tp1 = host.predict_to_pack("ik,jk->ij", e3, reader=rd, N=8, calib=fls0)
    wt = (max(0.0, 2 * 8.0 * 4096 * 64 - 2.0**20) + max(0.0, tp1.pack_bytes - 2.0**20)) / peak
    if tp1.status != "SUCCESS" or tp0.floor_s != 0 or abs(tp1.floor_s - wt) > 1e-12 * wt or \
            tp1.time_s != max(tp0.time_s, wt):
        raise Fail(f"to_pack floor {tp1.floor_s} != {wt} ({tp1.status})")
    # a piece of a pack: its own elements in, its rows out; imd_pack_begin has no floor
    lay = host.pack_layout(rd)
    whole = host.predict_pack(rd, calib=fls0)
    parts = 0.0
    for start, n in ((0, 1024), (1024, 3072)):
        pc = host.predict_pack_piece(rd, (start, 0), (n, 4096), calib=fls0)
        wp = (max(0.0, 8.0 * n * 4096 - 2.0**20) + max(0.0, n * (3.0 + 8 * lay.k_hat) - 2.0**20)) / peak
        if pc.status != "SUCCESS" or abs(pc.floor_s - wp) > 1e-12 * wp or not pc.time_s >= wp:
            raise Fail(f"piece floor {pc.floor_s} != {wp} ({pc.status})")
        parts += pc.floor_s
    if not 0 < parts <= whole.floor_s:
        raise Fail(f"the pieces' floors {parts} exceed the pack's {whole.floor_s}")
    if host.predict_pack_begin(rd, calib=fls0).floor_s != 0:
        raise Fail("imd_pack_begin has a call floor")
    count += 5
    # beta != 0 reads C: its bytes join the inputs
    pb = host.predict("ia,jb->iajb", ext, N=8, beta=True, calib=fl)
    if abs(pb.floor_s - (max(0.0, inp + out - l2) + max(0.0, out - l2)) / peak) > 1e-12 * pb.floor_s:
        raise Fail("beta != 0: C's read is not in the floor")
    # alpha = 0 (the beta-only call, §3.7) reads neither A nor B
    l2s = float(2**20)  # 1 MiB: below B (2 MiB) and C (4 MiB), so each byte counted shows
    fls = host.Calibration.from_values(cal.meta, cal.params, extra=dict(ex, l2_physical_bytes=l2s))
    big = {"i": 8192, "a": 4096, "j": 64}
    pz0 = host.predict("ia,ja->ij", big, N=8, alpha_zero=True, beta=True, calib=fls)
    cz = 8.0 * 8192 * 64
    wa = (max(0.0, cz - l2s) + max(0.0, cz - l2s)) / peak
    if abs(pz0.floor_s - wa) > 1e-12 * wa:
        raise Fail("alpha = 0: A or B counted, or C's read missing, in the floor")
    count += 2
    # a broadcast operand (stride 0) reads one element per broadcast row
    A = ((21, 978), (978, 0), (0, 1))
    B = ((21, 978), (978, 1), (2, 3))
    Cd = ((21, 978, 21, 978), (978 * 21 * 978, 21 * 978, 978, 1), (0, 1, 2, 3))
    l2b = 262144.0  # 256 KiB: above A's 21 distinct elements + B, below A counted in full + B
    flb = host.Calibration.from_values(cal.meta, cal.params, extra=dict(ex, l2_physical_bytes=l2b))
    pz = host.predict((A, B, Cd), N=8, calib=flb)
    if pz.status != "SUCCESS":
        raise Fail(f"broadcast operand: {pz.status}")
    if pz.status == "SUCCESS":
        wz = (max(0.0, 8.0 * (21 + 21 * 978) - l2b) + max(0.0, out - l2b)) / peak
        if abs(pz.floor_s - wz) > 1e-12 * wz:
            raise Fail("a stride-0 label is counted in the floor")
        count += 1
    return count


def suite_perf_sm90(cal):
    """Issue 23 (DESIGN §6c.11, host API 17): the optional sm90 class, the H200 table, its choice by
    card, the encode and GEMM terms against sm90_expect, and the marks."""
    count = 0
    h200, marks = host.Calibration.for_device((9, 0), 132, "NVIDIA H200")
    with open(os.path.join(ROOT, "src/host/calib/h200_sm90.calib")) as f:
        text = f.read()
    if h200.format() != text or bytes(host.Calibration.parse(text)._raw) != bytes(h200._raw):
        raise Fail("the H200 table is not its canonical text, or does not round trip")
    if marks != {"APPROXIMATE", "OTHER_KERNELS"} or not h200.has_sm90 or h200.meta["gpu"] != "NVIDIA H200":
        raise Fail(f"for_device(H200): {marks}")
    rebuilt = host.Calibration.from_values(h200.meta, h200.params, extra=h200.extra)
    if rebuilt.format() != text:
        raise Fail("from_values of the H200 table")
    # the H100 table: canonical text, round trip, picked by its card's full name
    h100, marks = host.Calibration.for_device((9, 0), 132, "NVIDIA H100 80GB HBM3")
    with open(os.path.join(ROOT, "src/host/calib/h100_sm90.calib")) as f:
        text100 = f.read()
    if h100.format() != text100 or bytes(host.Calibration.parse(text100)._raw) != bytes(h100._raw):
        raise Fail("the H100 table is not its canonical text, or does not round trip")
    if marks != {"APPROXIMATE", "OTHER_KERNELS"} or not h100.has_sm90 or h100.meta["gpu"] != "NVIDIA H100 80GB HBM3":
        raise Fail(f"for_device(H100): {marks}")
    if text100 == text:
        raise Fail("the H100 and H200 tables are the same text")
    with open(os.path.join(ROOT, "src/host/calib/b200_sm100_predicted.calib")) as f:
        b200_text = f.read()
    # the RTX PRO 6000 Blackwell table: canonical text, round trip, no sm90 class, no marks on its own card
    bw, marks = host.Calibration.for_device((12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell Server Edition")
    with open(os.path.join(ROOT, "src/host/calib/rtxpro6000_sm120.calib")) as f:
        textbw = f.read()
    if bw.format() != textbw or bytes(host.Calibration.parse(textbw)._raw) != bytes(bw._raw):
        raise Fail("the RTX PRO 6000 table is not its canonical text, or does not round trip")
    if marks != set() or bw.has_sm90 or bw.meta["gpu"] != "NVIDIA RTX PRO 6000 Blackwell Server Edition":
        raise Fail(f"for_device(RTX PRO 6000): {marks}")
    if textbw == cal.format():
        raise Fail("the RTX PRO 6000 table is the default table's text")
    # (1) which table a card gets
    for cc, sms, name, table, want in (
            ((9, 0), 132, "NVIDIA H100 80GB HBM3", text100, {"APPROXIMATE", "OTHER_KERNELS"}),
            ((9, 0), 114, "NVIDIA H100 80GB HBM3", text100, {"APPROXIMATE", "OTHER_KERNELS", "OTHER_CARD"}),
            ((9, 0), 114, "NVIDIA H100 PCIe", text, {"APPROXIMATE", "OTHER_KERNELS", "OTHER_CARD"}),
            ((9, 0), 132, "NVIDIA H200", text, {"APPROXIMATE", "OTHER_KERNELS"}),
            ((9, 0), 132, "NVIDIA H200 NVL", text, {"APPROXIMATE", "OTHER_KERNELS", "OTHER_CARD"}),
            ((9, 0), 114, "NVIDIA H200", text, {"APPROXIMATE", "OTHER_KERNELS", "OTHER_CARD"}),
            ((8, 9), 128, "NVIDIA GeForce RTX 4090", cal.format(), set()),
            ((8, 9), 80, "NVIDIA GeForce RTX 4080", cal.format(), {"OTHER_CARD"}),
            ((8, 9), 132, "NVIDIA H100 80GB HBM3", cal.format(), {"OTHER_CARD"}),
            ((12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell Server Edition", textbw, set()),
            ((12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", textbw, {"OTHER_CARD"}),
            ((12, 0), 170, "NVIDIA GeForce RTX 5090", textbw, {"OTHER_CARD"}),
            ((8, 9), 188, "NVIDIA RTX PRO 6000 Blackwell Server Edition", cal.format(), {"OTHER_CARD"}),
            # issue 109 (host API 29): B200 the predicted table (another 10.0 name: OTHER_CARD); B300 none
            ((10, 0), 148, "NVIDIA B200", b200_text, {"APPROXIMATE", "PREDICTED"}),
            ((10, 0), 152, "NVIDIA GB200", b200_text, {"APPROXIMATE", "PREDICTED", "OTHER_CARD"}),
            ((10, 3), 148, "NVIDIA B300", cal.format(), {"OTHER_CARD"})):
        c, mk = host.Calibration.for_device(cc, sms, name)
        if mk != want or c.format() != table:
            raise Fail(f"for_device({cc}, {sms}, {name}): {mk}")
        count += 1
    try:
        host.Calibration.for_device((7, 5), 72, "TITAN RTX")
        raise Fail("for_device accepted compute capability 7.5")
    except host.ImmerdinkError:
        pass
    # (2) grammar: all keys or none, format 2 only, rates that must be > 0
    L = h200._lib.lib
    keys = [f"sm90.{n}" for n in host.PERF_SM90_PARAMS] + ["sm90.kernels", "band.sm90"]
    if [L.imd_perf_param_name(15, j) for j in range(6)] != \
            [n.encode() for n in host.PERF_SM90_PARAMS] + [None] or \
            [L.imd_perf_class_name(i) for i in range(12, 18)] != [b"hw_pack", b"hw_gemm", None, b"sm90", b"to_pack", None]:
        raise Fail("names of the sm90 class")
    lines = text.splitlines(keepends=True)
    for key in keys:
        line = next(ln for ln in lines if ln.startswith(key + " = "))
        wrong = [("".join(ln for ln in lines if ln != line), "MISSING_KEY"), (text + line, "REPEATED_KEY"),
                 (text.replace(line, f"{key} = -1\n"), "VALUE"),
                 (cal.format() + line, "MISSING_KEY")]
        if key == "sm90.slot":
            wrong.append((text.replace(line, f"{key} = 0\n"), "VALUE"))
        if key == "sm90.wave_k":  # host API 29: 0 is the encode form alone, with sm90.wave = 0 only
            wrong.append((text.replace(line, f"{key} = 0\n"), "INCONSISTENT"))
        for t, reason in wrong:
            try:
                host.Calibration.parse(t)
            except host.CalibrationError as e:
                if reason not in str(e.reason) or e.key != key and t != cal.format() + line:
                    raise Fail(f"{key}: {e.reason} {e.key}, want {reason}")
                count += 1
                continue
            raise Fail(f"accepted a calibration with a wrong {key}")
    with open(os.path.join(ROOT, "tests/data/perf_calib_v6_format1.calib")) as f:
        v6 = f.read()
    try:
        host.Calibration.parse(v6 + "sm90.slot = 1\n")
        raise Fail("sm90.slot accepted in format 1")
    except host.CalibrationError as e:
        if "FORMAT2_KEY" not in str(e.reason):
            raise Fail(f"sm90.slot in format 1: {e.reason}")
    if any(k.startswith("sm90") or k == "band.sm90" for k in {**cal.params, **cal.extra}):
        raise Fail("the default calibration has sm90 keys")
    # (3) encode and GEMM against the transcription: both layouts of each operand, batches, groups,
    # K chunks, a packed right operand
    th = {n: h200.params[f"sm90.{n}"] for n in host.PERF_SM90_PARAMS}
    rng = random.Random(23)
    seen = set()
    for it in range(400):
        m, n = rng.randint(1100, 9000), rng.randint(1100, 9000)
        k1, k2 = rng.choice(((32, 40), (40, 100), (64, 200), (96, 400), (200, 700)))
        b = rng.choice((1, 1, 1, 3))
        k, N = k1 * k2, rng.choice((6, 8, 14))
        g = rng.choice((N, N, 4))
        ops, kinds = [], []
        for rows in (m, n):  # labels 0 batch, 1 i / 2 j, 3 and 4 the K pair (3 fastest)
            kind = rng.choice(("direct", "split", "along"))
            if kind == "direct":
                st = {"k1": 1, "k2": k1, "r": k, "b": k * rows}
            elif kind == "split":
                st = {"k1": 1, "r": k1, "k2": k1 * rows, "b": k * rows}
            else:
                st = {"r": 1, "k1": rows, "k2": rows * k1, "b": k * rows}
            ops.append(st)
            kinds.append((kind == "along", kind == "direct"))
        A = host.Desc((b, m, k1, k2), tuple(ops[0][q] for q in ("b", "r", "k1", "k2")), (0, 1, 3, 4))
        B = host.Desc((b, n, k1, k2), tuple(ops[1][q] for q in ("b", "r", "k1", "k2")), (0, 2, 3, 4))
        Cd = host.Desc((b, m, n), (m * n, n, 1), (0, 1, 2))
        if b == 1:
            A, B, Cd = (host.Desc(d[0][1:], d[1][1:], d[2][1:]) for d in
                        ((x.extent, x.stride, x.label) for x in (A, B, Cd)))
        lw = host.lowering((A, B, Cd), N=N, g=g)
        if (lw.swapped, lw.m, lw.n, lw.k, lw.b) != (False, m, n, k, b):
            raise Fail(f"sm90 test shape: {lw}")
        pack_b = rng.random() < 0.25
        packing = None
        if pack_b:
            packing = (None, host.pack_desc_for((A, B, Cd), N=N, g=g, operand=1))
        p = host.predict((A, B, Cd), N=N, g=g, calib=h200, packing=packing)
        if p.status != "SUCCESS":
            raise Fail(f"sm90 test: {p.status}")
        want, mma = sm90_expect(th, kinds, (b, m, n, k), N, g, pack_b)
        # operands read across long or few rows take K1 + K2 (klstrided, klstarve): no KL phase
        for name, ns in want.items():
            got = sum(q.time_s for q in p.phases if q.name == name and q.cls == "sm90") * 1e9
            x = {"KL A": 0, "KL B": 1}.get(name)
            if x is not None and not any(q.name == name for q in p.phases):
                rows, nc = (m, n)[x], -(-(-(-k // 64) * 64) // 512)
                if not (kinds[x][0] and (nc >= 64 or nc >= 4 and 2 * -(-b * rows // 8) <= 132)):
                    raise Fail(f"sm90: no {name} phase for {kinds} {(b, m, n, k)}")
                seen.add("K1")
                continue
            if not close(got, ns, 1e-12):
                raise Fail(f"sm90 {name}: {got} ns, want {ns}; {kinds} {(b, m, n, k, N, g, pack_b)}")
        if any(q.cls.startswith("k4_") for q in p.phases) != mma:
            raise Fail(f"sm90: mma.sync phase for {(b, m, n, k, N, g, pack_b)}")
        # (4) marks
        mk = host.perf_marks(p, calib=h200)
        measured = not any(q.cls == "pack" or q.cls.startswith("k4_") for q in p.phases)
        if mk != ({"APPROXIMATE", "OTHER_KERNELS"} if measured else {"APPROXIMATE", "OTHER_KERNELS", "NOT_MEASURED"}):
            raise Fail(f"sm90 marks {mk}")
        seen |= {"mma" if mma else "wgmma", "groups" if g < N else "all", "pack" if pack_b else "inline"}
        if pack_b and n % 16 and not mma:
            seen.add("pack of odd rows")  # served by the wgmma kernel like the padded operand (§6b.4)
        count += 1
    # K chunks, and small shapes that the wgmma kernel does not serve
    for (b, m, n, k), N in (((1, 4096, 4096, 300000), 8), ((1, 2048, 1536, 131008), 14), ((1, 1200, 128, 4096), 8),
                            ((1, 4096, 4096, 64 * 2047 + 1), 8)):
        d = (host.Desc((m, k), (k, 1), (1, 3)), host.Desc((n, k), (k, 1), (2, 3)), host.Desc((m, n), (n, 1), (1, 2)))
        p = host.predict(d, N=N, calib=h200)
        want, mma = sm90_expect(th, [(False, True)] * 2, (b, m, n, k), N, N)
        for name, ns in want.items():
            got = sum(q.time_s for q in p.phases if q.name == name and q.cls == "sm90") * 1e9
            if not close(got, ns, 1e-12):
                raise Fail(f"sm90 {name} {(m, n, k)}: {got}, want {ns}")
        if any(q.cls.startswith("k4_") for q in p.phases) != mma:
            raise Fail(f"sm90: mma.sync phase for {(m, n, k)}")
        seen.add("mma" if mma else "wgmma")
        # a forced K4 configuration is the mma.sync kernel
        f = host.predict(d, N=N, calib=h200, k4_config=0)
        if {q.cls for q in f.phases if q.name == "K4 gemm"} != {"k4_128x256"}:
            raise Fail("sm90: a forced K4 configuration")
        count += 2
    if not {"mma", "wgmma", "groups", "all", "pack", "pack of odd rows", "inline", "K1"} <= seen:
        raise Fail(f"sm90: cases not covered, only {seen}")
    # (5) imd_pack: the same term with every modulus; a split operand costs more than a contiguous one
    rows, k1, k2 = 2000, 64, 200
    t = {}
    for kind, st in (("direct", (k1 * k2, 1, k1)), ("split", (k1, 1, k1 * rows))):
        q = host.predict_pack(host.PackSpec(host.Desc((rows, k1, k2), st, (1, 3, 4)), 8, contracted=(3, 4)), calib=h200)
        want = sm90_expect(th, [(False, kind == "direct")] * 2, (1, rows, rows, k1 * k2), 8, 8)[0]["KL A"]
        t[kind] = q.phase("pack KL").time_s * 1e9
        if q.phase("pack KL").cls != "sm90" or not close(t[kind], want, 1e-12):
            raise Fail(f"sm90 pack {kind}: {t[kind]}, want {want}")
    if not t["split"] > 1.2 * t["direct"]:
        raise Fail("sm90 pack: layouts not told apart")
    # (6) the shipped tables were measured with kernel set 1, the library has set 3: marked; set 3 predicts the same, unmarked
    new = host.Calibration.parse(text.replace("sm90.kernels = 1\n", "sm90.kernels = 3\n"))
    if host.perf_marks(calib=new) != {"APPROXIMATE"} or host.perf_marks() or \
            host.predict(d, N=8, calib=new) != host.predict(d, N=8, calib=h200):
        raise Fail("sm90.kernels mismatch")
    # (7) the phases that use another card's rates are marked; K0 alone does not count
    for kw in (dict(mode="DIRECT"), dict(alpha_zero=True), dict(k4_config=0)):
        if "NOT_MEASURED" not in host.perf_marks(host.predict(d, N=8, calib=h200, **kw), calib=h200):
            raise Fail(f"sm90: {kw} not marked NOT_MEASURED")
    # a native FP64 phase without rates is marked with every table; on H200 its bound uses the tensor cores' peak
    sq = dict(i=4096, j=4096, k=4096)
    for c, want in ((h200, {"APPROXIMATE", "OTHER_KERNELS", "NOT_MEASURED"}), (cal, {"NOT_MEASURED"})):
        p = host.predict("ik,jk->ij", sq, N=8, mode="HWGEMM", calib=c)
        if not p.uncalibrated_phases or host.perf_marks(p, calib=c) != want:
            raise Fail(f"HWGEMM without rates: marks {host.perf_marks(p, calib=c)}, want {want}")
        if c is h200 and (p.hw_tile != 0 or not 2 * 4096**3 / 6.7e13 <= p.phases[0].time_s < 1.01 * 2 * 4096**3 / 6.7e13):
            raise Fail(f"HWGEMM on H200: tile {p.hw_tile}, {p.phases[0].time_s} s")
        count += 1
    # (8) the keys shared with the other classes act on the sm90 phases too
    def with_keys(**kv):
        return host.Calibration.from_values(h200.meta, h200.params, extra={**h200.extra, **{
            k.replace("__", "."): v for k, v in kv.items()}})
    d2 = (host.Desc((1500, 2000), (2000, 1), (1, 3)), host.Desc((1500, 2000), (2000, 1), (2, 3)),
          host.Desc((1500, 1500), (1500, 1), (1, 2)))
    kl = {}
    for drop in (0.0, 1.0):
        c = with_keys(warm__l2_bytes=1e9, warm__l2byte=1e-4, warm__kl_drop=drop)
        kl[drop] = [host.predict(d2, N=8, calib=c, cache=s).phase("KL A").time_s for s in ("COLD", "REPEAT")]
    if not (kl[0.0][1] < kl[0.0][0] and kl[1.0][1] == kl[1.0][0] == kl[0.0][0]):
        raise Fail(f"sm90: warm.kl_drop {kl}")
    pw = with_keys(power__cap_w=560.0, power__clock_eff_mhz=1980.0, power__clock_min_mhz=1200.0, power__alu_pj=5.0)
    ps = host.PackSpec(host.Desc((2000, 12800), (12800, 1), (1, 3)), 8, contracted=(3,))
    if not host.predict_pack(ps, calib=pw).power_w > 0:
        raise Fail("sm90: no encode energy")
    # kl.l2byte: the second read of long rows loaded directly, and of nothing else
    c2 = host.Calibration.parse(text.replace("kl.l2byte = 0\n", "kl.l2byte = 0.00031\n"))
    for k1, k2, rises in ((64, 200, True), (64, 500, True), (64, 128, False)):  # 4, 8 and 2 blocks per row
        for kind, st in (("direct", (k1 * k2, 1, k1)), ("split", (k1, 1, k1 * rows))):
            q = host.PackSpec(host.Desc((rows, k1, k2), st, (1, 3, 4)), 8, contracted=(3, 4))
            t0, t1 = (host.predict_pack(q, calib=c).phase("pack KL").time_s * 1e9 for c in (h200, c2))
            want = sm90_expect(th, [(False, kind == "direct")] * 2, (1, rows, rows, k1 * k2), 8, 8, l2byte=3.1e-4)[0]["KL A"]
            if not close(t1, want, 1e-12) or (t1 > t0) != (rises and kind == "direct"):
                raise Fail(f"sm90 kl.l2byte {kind} {k1 * k2}: {t0} -> {t1}, want {want}")
            count += 1
    # (9) hand-built structs: what is accepted can be written and read back
    def accepted(change):
        c = host.Calibration.parse(text)
        change(c._raw)
        try:
            t = c.format()
        except host.ImmerdinkError:
            return False
        return bytes(host.Calibration.parse(t)._raw) == bytes(c._raw)
    f1 = host.Calibration.parse(text)
    f1._raw.format = 1
    if host.predict(d, N=8, calib=f1).status != "INVALID_VALUE":
        raise Fail("sm90 rates accepted in a format-1 struct")
    if not accepted(lambda r: setattr(r, "sm90_kernels", 1000000)):
        raise Fail("sm90_kernels = 1000000 does not round trip")
    for what, change in (("kernels", lambda r: setattr(r, "sm90_kernels", 1000001)),
                         ("format 1", lambda r: setattr(r, "format", 1)),
                         ("band", lambda r: r.band_class[15].__setitem__(0, 0.0)),
                         ("rate", lambda r: r.param.__setitem__(94, -1.0))):
        if accepted(change):
            raise Fail(f"sm90: accepted a struct with a wrong {what}")
    return count + 15


def check_piece_predictions(cal):
    """DESIGN §6b.12, imd_perf_predict_pack_piece: a piece costs what KL costs on its rows alone,
    partly filled waves included; begin is one launch."""
    h200, h100 = (host.Calibration.load(os.path.join(ROOT, f"src/host/calib/{n}_sm90.calib")) for n in ("h200", "h100"))
    # X(l, i, j, c, k): rows i, j, batch l, contracted c, k; contiguous, across rows, split
    ext = (3, 40, 12, 8, 500)
    for st in ((1920000, 48000, 4000, 500, 1), (240000, 6000, 1, 12, 480000 * 3), (1, 1500, 60000, 720000, 3)):
        for N, (cname, c) in itertools.product((8, 14), (("4090", cal), ("h200", h200), ("h100", h100))):
            what = f"piece prediction {st} N={N} {cname}"
            X = host.Desc(ext, st, (9, 1, 2, 3, 4))
            ps = host.PackSpec(X, N, "RN", "GIVEN", (4, 3), (9,), (2, 1))   # j fastest, then i, then l
            whole, pack = host.predict_pack_piece(ps, (0,) * 5, ext, st, calib=c), host.predict_pack(ps, calib=c)
            if whole.phase("pack KL") != pack.phase("pack KL") or whole.phase("call") != pack.phase("call") or \
                    not whole.phase("pack prep").time_s <= pack.phase("pack prep").time_s or \
                    (whole.pack_bytes, whole.pack_ws_bytes) != (pack.pack_bytes, pack.pack_ws_bytes):
                raise Fail(f"{what}: one whole piece {whole}, imd_pack {pack}")
            for start, e in (((1, 8, 0, 0, 0), (1, 16, 12, 8, 500)), ((2, 5, 3, 0, 0), (1, 1, 7, 8, 500)),
                             ((1, 0, 0, 0, 0), (2, 40, 12, 8, 500))):
                got = host.predict_pack_piece(ps, start, e, st, calib=c)
                alone = host.predict_pack(dataclasses.replace(ps, tensor=host.Desc(e, st, X.label)), calib=c)
                lay = host.pack_piece_layout(ps, start, e, st)
                if [q.name for q in got.phases] != ["pack prep", "pack KL", "call"] or \
                        got.phase("pack KL") != alone.phase("pack KL") or got.pack_bytes != pack.pack_bytes or \
                        got.pack_ws_bytes != lay.ws_bytes or not 0 < got.time_s < pack.time_s:
                    raise Fail(f"{what}: {start} {e}: {got}, alone {alone}")
            b = host.predict_pack_begin(ps, calib=c)
            if [q.name for q in b.phases] != ["pack prep", "call"] or b.kernel_launches != 1 or \
                    b.pack_ws_bytes != 0 or b.pack_bytes != pack.pack_bytes or not 0 < b.time_s < whole.time_s:
                raise Fail(f"{what}: begin {b}")
    # The piece's own strides count, not the tensor's: a split tensor from a contiguous buffer, and back
    e, split, dense = (300, 64, 200), (64, 1, 64 * 300), (12800, 1, 64)
    t = {}
    for tensor, buffer in itertools.product((split, dense), repeat=2):
        p = host.PackSpec(host.Desc(e, tensor, (1, 3, 4)), 8, contracted=(3, 4))
        t[tensor, buffer] = host.predict_pack_piece(p, (0, 0, 0), e, buffer, calib=h200).phase("pack KL").time_s
    if not (t[split, dense] == t[dense, dense] and t[split, split] == t[dense, split] > 1.2 * t[dense, dense]):
        raise Fail(f"piece prediction: strides {t}")
    # H200, 132 SMs, rows of 3 x 4096 values: one block per SM and row, so 132 rows fill a wave
    ps = host.PackSpec(host.Desc((1320, 12288), (12288, 1), (1, 3)), 8, contracted=(3,))
    kl = {r: sum(host.predict_pack_piece(ps, (i, 0), (min(r, 1320 - i), 12288), calib=h200).phase("pack KL").time_s
                 for i in range(0, 1320, r)) for r in (1320, 264, 132, 110)}
    if not (close(kl[264], kl[1320], 1e-12) and close(kl[132], kl[1320], 1e-12) and
            close(kl[110], 1.2 * kl[1320], 1e-12)):
        raise Fail(f"piece prediction: waves {kl}")
    empty = host.predict_pack_piece(ps, (5, 0), (0, 12288))
    if empty.status != "SUCCESS" or empty.phases or empty.time_s != 0 or empty.pack_ws_bytes != 0:
        raise Fail(f"piece prediction: empty {empty}")
    shared = host.PackSpec(host.Desc((4, 5), (1, 1), (1, 3)), 8, contracted=(3,))
    for got, want in ((host.predict_pack_piece(ps, (0, 0), (8, 100)), "NOT_SUPPORTED"),
                      (host.predict_pack_piece(ps, (1319, 0), (2, 12288)), "INVALID_VALUE"),
                      (host.predict_pack_piece(shared, (0, 0), (4, 5)), "INVALID_VALUE"),
                      (host.predict_pack_begin(shared), "INVALID_VALUE"), (host.predict_pack(shared), "SUCCESS")):
        if got.status != want:
            raise Fail(f"piece prediction: {got.status}, want {want}")


def suite_perf(args):
    host.load(args.host_lib)
    os.environ["IMMERDINK_HOST_LIB"] = args.host_lib
    # --- calibration: shipped file == default; format -> parse is bit-exact ---------------
    cal = host.Calibration.default()
    shipped = host.Calibration.load(os.path.join(ROOT, "src/host/calib/rtx4090_sm89.calib"))
    if cal.params != shipped.params or cal.meta != shipped.meta:
        raise Fail("the shipped calibration file differs from imd_perf_calib_default")
    if cal.meta["sm_count"] != 128 or "4090" not in cal.meta["gpu"]:
        raise Fail(f"shipped calibration: {cal.meta}")
    again = host.Calibration.parse(cal.format())
    if again.params != cal.params or again.meta != cal.meta or again.format() != cal.format():
        raise Fail("format -> parse round trip")
    names = host.param_names()
    if sorted(cal.params) != sorted(f"{c}.{n}" for c, ns in names.items() for n in ns
                                    if n and (cal.file_format == 2 or
                                              f"{c}.{n}" not in host.FORMAT2_PARAMS)):
        raise Fail("params keys")
    rng = random.Random(6)
    vals = {k: rng.choice((0.0, rng.random() * 10 ** rng.randint(-6, 4))) for k in cal.params}
    vals["call.launch"] = -1.5
    cv = host.Calibration.from_values(cal.meta, vals, extra=cal.extra or None)
    if cv.params != vals or host.Calibration.parse(cv.format()).params != vals:
        raise Fail("from_values / round trip of arbitrary values")
    for bad in ("format = 1\n", cal.format().replace("k5.op =", "k5.ops ="),
                cal.format() + "gpu = again\n", cal.format().replace("kl.byte = ", "kl.byte = -")):
        try:
            host.Calibration.parse(bad)
            raise Fail(f"accepted an invalid calibration: {bad[-40:]!r}")
        except ValueError:
            pass
    n_err = suite_calib_errors(cal, args.host_lib)  # host API 10 (DESIGN §6c.3)
    if args.verbose:
        print(f"  ok  calibration errors: {n_err} checks (reasons, lines, keys, messages; "
              f"perf_fit generation checks and --check)")
    # --- features == the independent transcription; K4 == the A3 estimate ----------------
    cases = [  # spec, extents, along_rows (A, B) of the post-swap operands
        ("ik,jk->ij", dict(i=64, j=64, k=64), (False, False)),
        ("ik,jk->ij", dict(i=300, j=200, k=1000), (False, False)),
        ("ik,jk->ij", dict(i=2048, j=1000, k=3000), (False, False)),
        ("ik,jk->ij", dict(i=1000, j=64, k=50000), (False, False)),
        ("ki,kj->ij", dict(i=512, j=384, k=5000), (True, True)),     # issue 21 klstarve: K1 + K2/K3 for both
        ("ki,kj->ij", dict(i=1032, j=1040, k=5000), (True, True)),   # 129 / 130 KL tiles: KL for both
        ("ik,jk->ij", dict(i=5, j=7, k=300000), (False, False)),
        ("lik,ljk->lij", dict(l=6, i=100, j=60, k=1500), (False, False)),
        ("ikl,kjl->ijl", dict(i=128, j=96, k=2500, l=4), (True, True)),
        ("i,j->ij", dict(i=300, j=200), (False, False)),
    ]
    n_feat = 0
    occ = {n: v[0] for n, v in cal.kernels.items()}
    # v1.17: the PACK hit rule on both sides (the shipped L_hit, none, and 60.4 MB: the cases'
    # group working sets range from < 1 MB to ~110 MB)
    # v1.18: and with S counting K4's W planes (warm.pack_l2_planes), at 83 MB too
    hit_cals = [(cal, cal.warm["warm.pack_l2_bytes"] if cal.file_format == 2 else 0.0,
                 cal.file_format == 2 and cal.warm["warm.pack_l2_planes"] == 1.0)]
    if cal.file_format == 2:
        for lh, pl in ((0.0, 0.0), (6.04e7, 0.0), (6.04e7, 1.0), (8.3e7, 1.0)):
            hit_cals.append((host.Calibration.from_values(
                cal.meta, cal.params, extra=dict(cal.extra, **{"warm.pack_l2_bytes": lh,
                                                               "warm.pack_l2_planes": pl})),
                lh, pl == 1.0))
    n_hit = [0, 0]
    for (hcal, lh, pl), (spec, ext, along) in itertools.product(hit_cals, cases):
        for N, g in ((8, 0), (14, 4), (20, 7), (3, 1)):
            for vec in ("GENERATE", "RESIDENT"):
                for mode in ("EMULATE", "DIRECT"):
                    lw = host.lowering(spec, ext, N=N, g=g, vec_mode=vec, mode=mode,
                                       sm_count=hcal.meta["sm_count"])  # issue 21: the model's SM count
                    p = host.predict(spec, ext, N=N, g=g, vec_mode=vec, mode=mode, calib=hcal)
                    if p.status != lw.status:
                        raise Fail(f"{spec} {ext}: status {p.status} vs lowering {lw.status}")
                    if p.status != "SUCCESS":
                        continue
                    want = spec_phases(lw, vec, along, cal.meta["l2_bytes"], occ=occ,
                                       tail_mod=64 if cal.file_format == 1 else 32, l_hit=lh,
                                       planes=pl, kl_chain=cal.params.get("kl.chain", 0) > 0)
                    for q in p.phases:
                        if q.cls == "pack":
                            n_hit[q.x[3] < q.x[1]] += 1
                    got = [(q.name, q.launches, list(q.x)) for q in p.phases]
                    if along != (False, False):  # the chains' transcription assumes radix 1
                        for ph in want + got:
                            if ph[0] in CHAIN_SLOT and ph[0] != "KF fused":
                                ph[2][CHAIN_SLOT[ph[0]]] = 0.0
                                if ph[0] in ("K2 pack A", "K3 pack B"):
                                    ph[2][5] = 0.0  # pack.wave
                    ok = len(want) == len(got) and all(
                        a[0] == b[0] and a[1] == b[1] and all(close(u, v) for u, v in zip(a[2], b[2]))
                        for a, b in zip(want, got))
                    if not ok:
                        raise Fail(f"features {spec} {ext} N={N} g={g} {vec} {mode}:\n  "
                                   f"got  {got}\n  want {want}")
                    if p.kernel_launches != lw.kernel_launches or p.k4_config != lw.k4_config or \
                            p.workspace_bytes != lw.workspace_bytes or \
                            p.plan_device_bytes != lw.plan_device_bytes:
                        raise Fail(f"summary {spec} {ext}: {p} vs {lw}")
                    if not close(p.time_s, sum(q.time_s for q in p.phases)):
                        raise Fail("time_s != sum of phases")
                    if not close(p.tflops_eq, p.flops_eq / p.time_s * 1e-12):
                        raise Fail("tflops_eq")
                    n_feat += 1
    if len(hit_cals) > 1 and not (n_hit[0] and n_hit[1]):
        raise Fail(f"PACK hit rule not exercised on both sides: {n_hit}")
    # K4 features x the A3 constants == the k4_select estimate (one chunk; G equal groups)
    a3 = {"k4_128x256.round": 2716, "k4_128x256.mac1": 418e-6,
          "k4_128x128.round": 2550, "k4_128x128.mac1": 453e-6, "k4_128x128.mac2": 456e-6,
          "k4_64x128.round": 1424, "k4_64x128.mac1": 505e-6, "k4_64x128.mac2": 612e-6,
          "k4_64x64.round": 1333, "k4_64x64.mac1": 944e-6, "k4_64x64.mac2": 1088e-6,
          "k4_64x64.mac3": 802e-6}
    for (m, n, k, b) in ((64, 64, 64, 1), (1000, 64, 50000, 1), (4096, 4096, 4096, 1),
                         (300, 200, 1000, 7), (16384, 512, 4096, 1)):
        spec, ext = "lik,ljk->lij", dict(l=b, i=m, j=n, k=k)
        lw = host.lowering(spec, ext, N=14, g=7)
        for c in range(4):
            p = host.predict(spec, ext, N=14, g=7, k4_config=c)
            q = p.phase("K4 gemm")
            ns = sum(a3.get(f"{q.cls}.{nm}", 0.0) * x for nm, x in zip(names[q.cls][:4], q.x) if nm)
            est = 2 * spec_k4_estimate(c, lw.m, lw.n_hat, lw.k_hat, 7 * lw.b, 128) / 1e6
            if q.cls != host.PERF_CLASSES[4 + c] or not close(ns, est, 1e-9):
                raise Fail(f"K4 {m},{n},{k},{b} config {c}: {ns} ns vs A3 estimate {est} ns")
    # --- monotonicity: a bigger shape never takes less time (same K4 configuration, path) -
    # Against the shipped (fitted) calibration and a synthetic one with large v1.17 terms
    # (kf.elem, pack.dram, L_hit 60.4 MB) and the retired op_eps keys in its text (v1.15 /
    # v1.17: accepted and discarded; every request eps fraction predicts the same time).
    heavy = dict(cal.params)
    for key in ("kf.elem", "pack.dram"):
        heavy[key] = 50 * (heavy[key] + 1e-4)
    hx = dict(cal.extra or {}, **{"warm.pack_l2_bytes": 6.04e7})
    mono = 0
    for which, cb in (("shipped", None), ("heavy v1.17", host.Calibration.from_values(
            cal.meta, heavy, extra=hx))):
        for t in range(120):
            # n a multiple of 16: doubling n then keeps n_hat = n (no zero-rows launch appears
            # or disappears; one launch less can be a real saving)
            m, n = rng.randint(1, 4000), 16 * rng.randint(1, 250)
            k = rng.choice((rng.randint(2, 1000), rng.randint(1100, 60000)))
            N = rng.randint(2, 20)
            g = rng.randint(1, N)
            for eps in (0.0, 1.0, None):
                base = host.predict("ik,jk->ij", dict(i=m, j=n, k=k), N=N, g=g, eps_fraction=eps,
                                    calib=cb)
                if base.status != "SUCCESS":
                    continue
                for ext in (dict(i=2 * m, j=n, k=k), dict(i=m, j=2 * n, k=k)) + \
                        ((dict(i=m, j=n, k=2 * k),) if k > 1024 else ()):
                    big = host.predict("ik,jk->ij", ext, N=N, g=g, k4_config=base.k4_config,
                                       eps_fraction=eps, calib=cb)
                    if big.status != "SUCCESS":
                        continue
                    floor = base.time_s
                    if big.time_s < floor * (1 - 1e-12):
                        raise Fail(f"monotonicity ({which}, eps {eps}): {ext} N={N} g={g}: "
                                   f"{big.time_s} < {floor} ({m},{n},{k})")
                    mono += 1
            more_n = host.predict("ik,jk->ij", dict(i=m, j=n, k=k), N=min(N + 1, 20), g=0, calib=cb)
            same = host.predict("ik,jk->ij", dict(i=m, j=n, k=k), N=N, g=0,
                                k4_config=more_n.k4_config, calib=cb)
            if more_n.status == same.status == "SUCCESS" and more_n.time_s < same.time_s:
                raise Fail(f"monotonicity in N ({which}): {m},{n},{k} N={N}")
    # v1.15 / v1.17 (DESIGN §6c.1 "The eps path — retired", §6c.2, §6c.4): every request
    # fraction predicts bit-identically, eps_s / eps_fraction are 0, and the retired op_eps
    # keys in a calibration's text are accepted and have no effect (not stored, not written).
    opk = ("kf.op_eps", "kl.op_eps", "pack.op_eps")

    def with_op_eps(c, vals=(5e-4, 7e-4, 9e-4)):
        return host.Calibration.parse(c.format() + "".join(
            f"{kk} = {v!r}\n" for kk, v in zip(opk, vals)))
    zc = host.Calibration.parse(cal.format())
    hv = with_op_eps(cal)
    if bytes(hv._raw) != bytes(zc._raw) or any(f"{kk} = " in hv.format() for kk in opk):
        raise Fail("retired op_eps keys: stored or written")
    n_eps = 0
    for N in range(2, 21):
        for k in (16, 64, 300, 1024, 4096, 50000):
            ext = dict(i=256, j=192, k=k)
            for rg in ("BURST", "SUSTAINED"):
                ref = host.predict("ik,jk->ij", ext, N=N, regime=rg, calib=zc)
                if ref.status != "SUCCESS":
                    continue
                for f in (None, -1.0, 0.0, 0.5, 1.0):
                    for cb in (None, hv, zc):
                        p = host.predict("ik,jk->ij", ext, N=N, eps_fraction=f, regime=rg, calib=cb)
                        if repr(p) != repr(ref):
                            raise Fail(f"eps retired: N={N} k={k} {rg} f={f}: prediction differs")
                        if p.eps_s != 0 or p.eps_fraction != 0:
                            raise Fail(f"eps retired: eps_s {p.eps_s} / eps_fraction {p.eps_fraction}")
                        for q in p.phases:
                            if q.cls == "kl" and q.x[4] != 0 and not (
                                    (cb or cal).params.get("kl.chain", 0) > 0):  # v1.20: s
                                raise Fail(f"eps retired: kl slot 4 feature {q.x[4]}")
                        n_eps += 1
            pk = host.pack_desc_for("ik,jk->ij", ext, operand=0, N=N)
            pp = [host.predict_pack(pk, eps_fraction=f, regime="BURST", calib=zc)
                  for f in (None, 0.0, 1.0)]
            if pp[0].status == "SUCCESS" and (repr(pp[1]) != repr(pp[0]) or repr(pp[2]) != repr(pp[0])
                                               or pp[0].eps_s != 0):
                raise Fail(f"eps retired: predict_pack N={N} k={k}")
    rk = [host.rank("ik,jk->ij", dict(i=512, j=512, k=2048), N=[14, 16], packs=("NONE", "A"),
                    eps_fraction=f, calib=hv) for f in (None, 0.0, 1.0)]
    if repr(rk[0]) != repr(rk[1]) or repr(rk[0]) != repr(rk[2]) or any(c.eps_s != 0 or c.eps_fraction != 0 for c in rk[0]):
        raise Fail("eps retired: rank depends on eps_fraction or reports eps terms")
    for bad in (1.5, float("nan")):
        try:
            st = host.predict("ik,jk->ij", dict(i=8, j=8, k=8), N=16, eps_fraction=bad).status
        except Exception:
            continue
        if st == "INVALID_VALUE":
            continue
        raise Fail(f"eps retired: eps_fraction {bad} accepted (still validated)")
    # the retired keys in format 1 too (the v6 test vector), and the v1.15 shipped file
    # (with its op_eps keys absent) still loads
    v6 = host.Calibration.load(os.path.join(ROOT, "tests/data/perf_calib_v6_format1.calib"))
    if bytes(with_op_eps(v6)._raw) != bytes(v6._raw):
        raise Fail("retired op_eps keys in format 1")
    for bad, why in (("kf.op_eps = -1\n", "negative"), ("kf.op_eps = 1\nkf.op_eps = 1\n", "repeated")):
        try:
            host.Calibration.parse(cal.format() + bad)
            raise Fail(f"retired op_eps key accepted ({why})")
        except host.CalibrationError:
            pass
    n_eps += 1
    # DESIGN v1.15 §6c.2 "Not backward-readable" (review 2026-10-06): the shipped file omits
    # the op_eps keys (MISSING_KEY in API <= 10) and carries keys an older library rejects
    # (v1.15: power.byte_f_pj; v1.18: the busy-power / boost / cache keys, unknown in API <= 12);
    # if either changes, the format note in §6c.2 must be revisited.
    with open(os.path.join(ROOT, "src/host/calib/rtx4090_sm89.calib")) as f:
        shipped_keys = {l.split(" = ")[0].strip() for l in f if " = " in l and not l.startswith("#")}
    if shipped_keys & set(opk) or not shipped_keys & ({"power.byte_f_pj"} | set(V118_KEYS)):
        raise Fail("shipped calibration: op_eps / optional keys differ from DESIGN §6c.2's "
                   "backward-readability note")
    n_eps += 1
    print(f"  ok  eps retired (v1.15 / v1.17):{n_eps} predictions independent of eps_fraction; "
          "retired op_eps keys accepted and discarded")
    # --- statuses: kappa >= T (N = 2, T = 180) gives the plan-time status and no time -------
    p = host.predict("ik,jk->ij", dict(i=3, j=5, k=180 * 180), N=2)
    if p.status != "NOT_SUPPORTED" or p.time_s != 0 or p.phases:
        raise Fail(f"kappa >= T: {p}")
    p = host.predict("ik,jk->ij", dict(i=3, j=0, k=5), N=8)
    if p.status != "SUCCESS" or p.time_s != 0 or p.phases or p.dispatch != "NOOP":
        raise Fail(f"empty output: {p}")
    if host.predict("ik,jk->ij", dict(i=3, j=5, k=7), N=8, k4_config=9).status != "INVALID_VALUE":
        raise Fail("k4_config 9 accepted")
    # --- packed predictions: no KF / KL share or pack launches for a packed operand --------
    spec, ext = "ik,jk->ij", dict(i=2048, j=1000, k=3000)
    pa = host.pack_desc_for(spec, ext, operand=0, N=14)
    p = host.predict(spec, ext, N=14, packing=(pa, None))
    if p.phase("KL A") is not None or p.phase("KL B") is None or p.phase("K2 pack A"):
        raise Fail(f"packed A: {[q.name for q in p.phases]}")
    if p.phase("call").x[1] != p.kernel_launches - 1:  # §6b.12: k5_nan is not in the call term
        raise Fail(f"packed A: call {p.phase('call').x}, {p.kernel_launches} launches")
    p0 = host.predict(spec, ext, N=14, packing=(pa, None), alpha_zero=True)  # K0 and beta only
    if p0.phase("call").x[1] != p0.kernel_launches:
        raise Fail(f"packed A, alpha = 0: call {p0.phase('call').x}, {p0.kernel_launches} launches")
    pp = host.predict_pack(pa)
    lay = host.pack_layout(pa)
    if [q.name for q in pp.phases] != ["pack prep", "pack KL", "call"] or \
            pp.pack_bytes != lay.pack_bytes or pp.pack_ws_bytes != lay.pack_ws_bytes:
        raise Fail(f"predict_pack: {pp}")
    check_piece_predictions(cal)
    # --- rank: exact footprints, budget, order --------------------------------------------
    n_rank = 0
    for spec, ext in (("ik,jk->ij", dict(i=2048, j=1000, k=3000)),
                      ("kjbc,kiac->abij", dict(a=24, b=20, c=16, i=12, j=10, k=8)),
                      ("lik,ljk->lij", dict(l=6, i=100, j=60, k=1500))):
        Ns = [8, 14]
        allc = host.rank(spec, ext, N=Ns, vec_modes=("GENERATE", "RESIDENT"),
                         packs=("NONE", "A", "B", "AB"), reuse=3)
        if len(allc) != sum(N for N in Ns) * 2 * 4:
            raise Fail(f"rank: {len(allc)} candidates")
        foot = sorted(c.total_bytes for c in allc if c.status == "SUCCESS")
        budget = foot[len(foot) // 3]
        ranked = host.rank(spec, ext, N=Ns, vec_modes=("GENERATE", "RESIDENT"),
                           packs=("NONE", "A", "B", "AB"), reuse=3, budget=budget,
                           order="TIME")  # the v6 order (ORDER_BAND: suite_perf_v110)
        seen_bad = False
        for i, c in enumerate(ranked):
            pk = [host.pack_desc_for(spec, ext, operand=x, N=c.num_moduli)
                  if c.packed in (("A", "AB"), ("B", "AB"))[x] else None for x in (0, 1)]
            kw = dict(N=c.num_moduli, g=c.residue_group, vec_mode=c.vec_mode)
            if c.status != "SUCCESS":
                seen_bad = True
                continue
            if seen_bad:
                raise Fail("rank: a SUCCESS candidate after a failed one")
            ws = host.workspace_size(spec, ext, packing=tuple(pk) if any(pk) else None, **kw)
            dev, _ = host.plan_bytes(spec, ext, **kw)
            pb = sum(host.pack_layout(x).pack_bytes for x in pk if x)
            pw = sum(host.pack_layout(x).pack_ws_bytes for x in pk if x)
            if (c.workspace_bytes, c.plan_device_bytes, c.pack_bytes, c.pack_ws_bytes,
                    c.total_bytes) != (ws, dev, pb, pw, ws + dev + pb + pw):
                raise Fail(f"rank footprint {c} vs {(ws, dev, pb, pw)}")
            if c.feasible != (c.total_bytes <= budget):
                raise Fail(f"rank feasibility {c}")
            ps = sum(host.predict_pack(x).time_s for x in pk if x)
            pc = host.predict(spec, ext, packing=tuple(pk) if any(pk) else None, **kw).time_s
            if not (close(c.contract_s, pc) and close(c.pack_s, ps) and
                    close(c.time_s, pc + ps / 3)):
                raise Fail(f"rank times {c}: contract {pc}, pack {ps}")
            if i > 0 and ranked[i - 1].status == "SUCCESS":
                prev = ranked[i - 1]
                if prev.feasible < c.feasible or (prev.feasible == c.feasible and
                                                  prev.time_s > c.time_s):
                    raise Fail(f"rank order: {prev} before {c}")
            n_rank += 1
    n_v110 = suite_perf_v110(cal, names, rng)  # DESIGN v1.10 (host API 7, format 2)
    if args.verbose:
        print(f"  ok  v1.10: {n_v110} checks (format 1 = v6, format 2, regimes, cache, bands, "
              f"rank ties)")
    n_v115 = suite_perf_v115(cal)  # DESIGN v1.15 §6c.7 (host API 11)
    if args.verbose:
        print(f"  ok  v1.15: {n_v115} checks (power.byte_f_pj optional, round trip, errors, "
              f"folded v10 view, identity at 0, clock monotonicity)")
    n_v117 = suite_perf_v117(cal)  # DESIGN v1.17 §6c.1 / §6c.2 (host API 12)
    if args.verbose:
        print(f"  ok  v1.17: {n_v117} checks (kf.elem / pack.dram / warm.pack_l2_bytes optional "
              f"and additive, round trip, errors, v11 view)")
    n_v118 = suite_perf_v118(cal)  # DESIGN v1.18 §6c.8 (host API 13)
    if args.verbose:
        print(f"  ok  v1.18: {n_v118} checks (seven optional keys, grammar, CLEAN / REPEAT cache "
              f"terms, S with planes, boost clock, busy power, DRAM energy, v12 view)")
    n_sm90 = suite_perf_sm90(cal)  # DESIGN §6c.11 (host API 17, the H100 / H200 time model)
    if args.verbose:
        print(f"  ok  sm90 class and H200 table: {n_sm90} checks")
    n_b200 = suite_perf_b200(cal)  # DESIGN §6c.11 (host API 29, issue 109: the predicted B200 table)
    if args.verbose:
        print(f"  ok  predicted B200 table: {n_b200} checks")
    n_user = suite_perf_user_tables(cal)  # DESIGN §6c.12 (host API 30, tables made by users)
    if args.verbose:
        print(f"  ok  user tables: {n_user} checks")
    n_floor = suite_perf_floor(cal)  # DESIGN §6c.14 (host API 30, the DRAM floor)
    if args.verbose:
        print(f"  ok  DRAM floor: {n_floor} checks")
    n_v119 = suite_perf_v119(cal)  # DESIGN v1.19 §6c.9 (host API 13, warm.kl_drop)
    n_v120 = suite_perf_v120(cal)  # DESIGN v1.20 §6c.10 (kl.chain)
    n_v28 = suite_perf_v28(cal)  # host API 28, DESIGN §6c.1 "DRAM floor"
    if args.verbose:
        print(f"  ok  host API 28: {n_v28} checks (dram.* optional, K5 / KL floor vs spec, gathered "
              f"ratio, v27-sized struct, grammar)")
    if args.verbose:
        print(f"  ok  v1.20: {n_v120} checks (kl.chain optional, grammar, bit-identical at 0, "
              f"max form vs spec, only chain-bound KL phases change, monotone scans)")
    if args.verbose:
        print(f"  ok  v1.19: {n_v119} checks (warm.kl_drop optional, grammar, KL share of the "
              f"REPEAT saving, COLD / CLEAN / non-KL phases unchanged)")
    if args.verbose:
        print(f"  ok  calibration round trip, {n_feat} feature transcriptions, K4 == A3 "
              f"estimate, {mono} monotonicity pairs, statuses, packed, {n_rank} ranked "
              f"candidates with exact footprints")


# ---------------------------------------------------------------------------------------
# Suite plan (GPU)

def suite_plan(args):
    sys.path.insert(0, HERE)
    import harness
    lib = harness.Library(args.lib)
    if not lib.has_test_hooks:
        raise Fail("libimmerdink was built without test hooks")
    f = lib.lib.imd_test_plan_sizes
    f.argtypes = [C.c_void_p, C.POINTER(C.c_int64), C.c_int64, C.POINTER(C.c_int64)]
    f.restype = C.c_int
    lib.set_limits()  # production launch limits (the host queries use them)
    direct = Direct(args.host_lib)
    host.load(args.host_lib)
    os.environ["IMMERDINK_HOST_LIB"] = args.host_lib
    hdl = C.c_void_p()
    assert lib.lib.imd_create(C.byref(hdl)) == 0
    rng = random.Random(20261005)
    n_plans, n_k4, n_tuned = 0, 0, 0
    path_of = {0: "NOOP", 1: "EMULATE", 2: "DIRECT"}  # imd::detail::Path order (k = 0: SCALE)

    def plan_info(plan):
        """imd_plan_info: the plan's table set (issue 21's klstrided KL rule depends on it) and the K4 configurations its
        device can run (from its compute capability and shared memory per block)."""
        raw = (C.c_uint8 * 168)()
        C.c_uint32.from_buffer(raw, 0).value = 168
        assert lib.lib.imd_plan_info(plan, raw) == 0
        i32 = lambda off: C.c_int32.from_buffer(raw, off).value  # noqa: E731
        return i32(160), harness.k4_configs((i32(12), i32(16)), C.c_uint64.from_buffer(raw, 40).value)

    def one(descs, opts, what, tune=0):
        nonlocal n_plans, n_k4, n_tuned
        co = c_opts(*opts) + (tune,)
        st, low = direct.lowering(descs, co)
        T = [harness.make_tensor(*d) for d in descs]
        plan = C.c_void_p()
        pst = lib.lib.imd_plan_create(hdl, *[C.byref(t) for t in T],
                                      C.byref(harness.Options(*co)), C.byref(plan))
        if pst != st:
            lib.lib.imd_plan_destroy(plan)
            raise Fail(f"{what}: imd_plan_create {STATUS[pst]}, imd_lowering {STATUS[st]}")
        if pst != 0:
            return
        try:
            cnt = C.c_int64(0)
            buf = (C.c_int64 * 64)()
            assert f(plan, buf, 64, C.byref(cnt)) == 0 and cnt.value <= 64
            v = list(buf)[:cnt.value]
            path, sw, m, n, k, b, nh, kh, N, g, total = v[:11]
            regs = [(v[11 + 2 * r], v[12 + 2 * r]) for r in range(8)]
            regs += [(v[41 + 2 * r], v[42 + 2 * r]) for r in range(2)]   # PA, PB (issue #75 stage 2)
            dev, store, add, launches, hbytes, fused, kernels = v[27:34]
            cfg, k4p_cfg, sms, fused_large = v[34:38]
            _, ltot, lay = direct.layout(descs, co)
            _, pdev, phost = direct.plan_bytes(descs, co)
            # v1.5: the plan runs the rule's K4 configuration for its device's SM count (any
            # configuration with k4_tune) if the device can (DESIGN §6h.7), and holds that
            # configuration's parameters.
            _, low_s = direct.lowering(descs, co, sm_count=sms)
            table, k4_configs = plan_info(plan)
            if path == 1 and k > 0:
                ok = cfg == k4p_cfg and cfg in k4_configs and \
                    (tune or cfg == harness.k4_plan_config(low_s["k4_config"], k4_configs))
                n_tuned += bool(tune and low_s["k4_tune_bytes"])
            else:
                ok = cfg == k4p_cfg == -1
            if not ok or (sms and low_s["sm_count"] != sms):   # a NOOP plan reads no SM count
                raise Fail(f"{what}: plan K4 configuration {cfg} / {k4p_cfg} on {sms} SMs, "
                           f"host query {low_s['k4_config']} (k4_tune {tune})")
            dsz = C.c_size_t(0)
            assert lib.lib.imd_plan_device_bytes(plan, C.byref(dsz)) == 0
            got = dict(dispatch="SCALE" if k == 0 and path else path_of[path], swapped=sw, m=m, n=n, k=k, b=b, n_hat=nh,
                       k_hat=kh, num_moduli=N, residue_group=g, workspace_bytes=total,
                       gemm_launches=launches, plan_device_bytes=dev, plan_host_bytes=hbytes,
                       fused=fused, kernel_launches=kernels, fused_large=fused_large)
            if path == 1 and k > 0:   # the device's table set and SM count (issue 21: the KL rule is per class and SM count)
                low = direct.lowering(descs, co, sm_count=sms, table_id=table)[1]
            want = dict(low, dispatch=host.DISPATCH[low["dispatch"]])
            for key, val in got.items():
                if val != want[key]:
                    raise Fail(f"{what}: plan {key} = {val}, host query {want[key]}")
            if regs != lay or total != ltot or dev != pdev or hbytes != phost or dsz.value != dev:
                raise Fail(f"{what}: plan layout / bytes differ from the host queries")
            n_plans += 1
            n_k4 += path == 1
            del store, add  # counted in the host payload (hbytes)
        finally:
            lib.lib.imd_plan_destroy(plan)

    n_packed = {}

    def one_packed(descs, opts, what):
        """v1.7 (DESIGN §6b): real packed plans (imd_pack_create + imd_plan_create_packed)
        == imd_lowering_packed / imd_workspace_layout_packed: status, view, layout, launches,
        fused paths, packed slots, pack bytes and the host payload (incl. the copied keys)."""
        N, g, rnd, mode, vec = opts
        A, B, Cd = (oracle.Desc(*d) for d in descs)
        omode = oracle.EMULATE if mode == "EMULATE" else oracle.DIRECT
        try:
            oracle.lower(A, B, Cd, omode, build_vec=False)
        except (oracle.InvalidValue, oracle.NotSupported):
            return
        co = c_opts(*opts)
        for which in ((0,), (1,), (0, 1)):
            for order in ("desc_for", "auto"):
                specs = [None, None]
                for x in which:
                    if order == "desc_for":
                        specs[x] = host.pack_desc_for(descs, operand=x, N=N, g=g, rounding=rnd,
                                                      mode=mode, vec_mode=vec)
                    else:
                        X = descs[x]
                        xl = list(dict.fromkeys(X[2]))
                        specs[x] = host.PackSpec(host.Desc(*map(tuple, X)), N, rnd, "AUTO",
                                                 tuple(lab for lab in xl if lab not in descs[2][2]),
                                                 tuple(lab for lab in xl if lab in descs[2][2]
                                                       and lab in descs[1 - x][2]))
                if any(s is not None and spec_pack_status(s)[0] != "SUCCESS" for s in specs):
                    continue
                handles = [None, None]
                try:
                    for x in which:
                        hst, handles[x] = lib.pack_create(harness.make_pack_desc(oracle_pack(specs[x])))
                        if hst != "SUCCESS":
                            raise Fail(f"{what}: imd_pack_create {hst}")
                    st, low = direct.lowering(descs, co, packing=specs)
                    T = [harness.make_tensor(*d) for d in descs]
                    plan = C.c_void_p()
                    pst = lib.lib.imd_plan_create_packed(hdl, *[C.byref(t) for t in T],
                                                         C.byref(harness.Options(*co, 0)),
                                                         handles[0], handles[1], C.byref(plan))
                    if pst != st:
                        lib.lib.imd_plan_destroy(plan)
                        raise Fail(f"{what} packed {which} {order}: imd_plan_create_packed "
                                   f"{STATUS[pst]}, imd_lowering_packed {STATUS[st]}")
                    n_packed[STATUS[st]] = n_packed.get(STATUS[st], 0) + 1
                    if pst != 0:
                        continue
                    try:
                        cnt = C.c_int64(0)
                        buf = (C.c_int64 * 64)()
                        assert f(plan, buf, 64, C.byref(cnt)) == 0 and cnt.value <= 64
                        v = list(buf)[:cnt.value]
                        path, sw, m, n, k, b, nh, kh, NN, gg, total = v[:11]
                        regs = [(v[11 + 2 * r], v[12 + 2 * r]) for r in range(8)]
                        regs += [(v[41 + 2 * r], v[42 + 2 * r]) for r in range(2)]   # PA, PB (issue #75 stage 2)
                        dev, store, add, launches, hbytes, fused, kernels = v[27:34]
                        fused_large, slots, pbA, pbB = v[37:41]
                        _, ltot, lay = direct.layout_packed(descs, co, specs)
                        if path == 1 and k > 0:   # the device's table set and SM count (issue 21)
                            low = direct.lowering(descs, co, packing=specs, sm_count=v[36],
                                                  table_id=plan_info(plan)[0])[1]
                        got = dict(swapped=sw, m=m, n=n, k=k, b=b, n_hat=nh, k_hat=kh,
                                   workspace_bytes=total, gemm_launches=launches,
                                   plan_device_bytes=dev, plan_host_bytes=hbytes, fused=fused,
                                   kernel_launches=kernels, fused_large=fused_large, packed=slots)
                        for key, val in got.items():
                            if val != low[key]:
                                raise Fail(f"{what} packed {which} {order}: plan {key} = {val}, "
                                           f"imd_lowering_packed {low[key]}")
                        if regs != lay or total != ltot:
                            raise Fail(f"{what} packed: plan layout differs from the host query")
                        roles = [(x == 0) != bool(sw) for x in (0, 1)]   # True: post-swap A
                        want_pb = [0, 0]
                        for x in which:
                            want_pb[0 if roles[x] else 1] = host.pack_layout(specs[x]).pack_bytes
                        if [pbA, pbB] != want_pb:
                            raise Fail(f"{what} packed: plan pack bytes {pbA, pbB}, {want_pb}")
                    finally:
                        lib.lib.imd_plan_destroy(plan)
                finally:
                    for h in handles:
                        if h is not None:
                            lib.pack_destroy(h)

    for t in range(args.cases):
        descs = random_descs(rng)
        # v1.5: every 8th plan with k4_tune (its sizes must still equal the host queries).
        one(descs, random_opts(rng), f"random[{t}]", tune=int(t % 8 == 7))
        if t % 4 == 0:
            one_packed(descs, random_opts(rng), f"random[{t}]")
    for t in range(max(1, args.cases // 40)):
        descs = random_descs(rng, legal_bias=1.0)
        N = rng.randint(2, 20)
        for g in range(1, N + 1):
            for vec in ("GENERATE", "RESIDENT"):
                one(descs, (N, g, TRUNC, "EMULATE", vec), f"sweep[{t}] g={g} {vec}")
    # K-chunked, batch-split and n-hat-split plans (no data is touched by plan creation).
    for (m, n, k, b) in [(1, 2, 262200, 1), (3, 17, 131057, 2), (2, 3, 5, 70000),
                         (3, 2, 131056, 2), (1, 3, 131009, 1), (2, 1, 262112, 1),
                         (1, 2**24 + 16, 2, 1), (5, 7, 300000, 40000)]:
        descs = [([m, k, b], [k * b, b, 1], [1, 3, 4]), ([k, n, b], [n * b, b, 1], [3, 2, 4]),
                 ([m, n, b], [n * b, b, 1], [1, 2, 4])]
        for g in (1, 3, 20):
            one(descs, (20, g, TRUNC, "EMULATE", "GENERATE"), f"big {m},{n},{k},{b} g={g}")
    lib.lib.imd_destroy(hdl)
    if args.verbose:
        print(f"  ok  {n_plans} plans ({n_k4} emulated, {n_tuned} autotuned) sized exactly as the "
              f"host queries say, K4 configurations as the rule says; packed plans {n_packed}")
    if n_packed.get("SUCCESS", 0) < 50:
        raise Fail(f"too few packed plans: {n_packed}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host-lib", required=True)
    ap.add_argument("--lib", help="libimmerdink.so (suite plan)")
    ap.add_argument("--suite", choices=("host", "perf", "plan"), required=True)
    ap.add_argument("--cases", type=int, default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    if args.cases is None:
        args.cases = 4000 if args.suite == "host" else 400
    try:
        {"host": suite_host, "perf": suite_perf, "plan": suite_plan}[args.suite](args)
    except Fail as e:
        print(f"FAIL {e}")
        return 1
    print(f"PASS {args.suite}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
