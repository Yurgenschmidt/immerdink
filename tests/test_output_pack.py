#!/usr/bin/env python3
"""imd_output_pack_layout (DESIGN §6j, host API 26 and 27) against the spec. CPU only.

    python3 tests/test_output_pack.py --host-lib build/libimmerdink_host.so

  - The refusal reasons one at a time and in pairs, in §6j's order (MODULI, ROUNDING, NO_W, MODES,
    ROW_LENGTH), after the plan's statuses and the reader's (imd_pack_layout), N = 9 included.
  - On random contractions, packings and readers: status and reason == oracle.output_pack_layout;
    on SUCCESS pack_bytes == imd_pack_layout(reader).pack_bytes, ws_bytes ==
    params.to_pack_workspace, rows and row_length == the reader's b r and k, and kernel_launches
    == imd_lowering_packed's with K5 (and k5_nan) replaced by three kernels, and (host API 27)
    load and records == spec/to_pack.py to_pack_load, each load seen in packed and in-line plans.
  - An API-26 caller (struct_size 48 to 55): nothing written past byte 48.
  - The worked example of params.cert_workspace (§6j part) and the argument checks.
"""

import argparse
import ctypes as C
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "spec"))
sys.path.insert(0, os.path.join(ROOT, "python"))
import oracle  # noqa: E402
import params  # noqa: E402
import to_pack  # noqa: E402  (spec/to_pack.py)
from immerdink import host  # noqa: E402

REASONS = ["OK", "NO_W", "MODULI", "ROUNDING", "MODES", "ROW_LENGTH"]


class OutputPack(C.Structure):   # imd_output_pack_t (host API 27; 26: the first 48 bytes)
    _fields_ = [("struct_size", C.c_uint32), ("status", C.c_int32), ("reason", C.c_int32),
                ("kernel_launches", C.c_int32), ("pack_bytes", C.c_uint64),
                ("ws_bytes", C.c_uint64), ("rows", C.c_int64), ("row_length", C.c_int64),
                ("load", C.c_int32), ("records", C.c_int32)]


assert C.sizeof(OutputPack) == 56 and OutputPack.load.offset == 48
LOADS = to_pack.LOADS


class Fail(Exception):
    pass


def query(lib, descs, N, g, rnd, mode, vec, packing, reader, size=None):
    """The C call: (status, reason, kernel_launches, pack_bytes, ws_bytes, rows, row_length, load,
    records)."""
    call = host._Call(host._operands(descs, None, None), N, g, rnd, mode, vec, packing)
    rd = host._PackArg(reader)
    out = OutputPack(C.sizeof(OutputPack) if size is None else size)
    pk = C.byref(call.packing) if packing is not None else None
    st = lib.imd_output_pack_layout(*call.args(), pk, C.byref(rd.d), C.byref(out))
    if out.status != st and (size is None or size >= 48):
        raise Fail(f"status {st} but out.status {out.status}")
    return (host.STATUS[st], REASONS[out.reason], out.kernel_launches, out.pack_bytes,
            out.ws_bytes, out.rows, out.row_length, LOADS[out.load], out.records)


def oracle_pack(p):
    return oracle.PackDesc(oracle.Desc(list(p.tensor.extent), list(p.tensor.stride),
                                       list(p.tensor.label)), p.num_moduli, p.rounding, p.order,
                           list(p.contracted), list(p.batch),
                           None if p.order == "AUTO" else list(p.rows))


def expect(descs, N, g, rnd, mode, vec, packing, reader):
    """The spec's answer, in the C call's shape."""
    A, B, Cd = (oracle.Desc(*map(list, d)) for d in descs)
    omode = oracle.EMULATE if mode == "EMULATE" else oracle.DIRECT
    packs = tuple(oracle_pack(p) if p else None for p in (packing or (None, None)))
    try:
        reason, v, pv = oracle.output_pack_layout(A, B, Cd, omode, oracle_pack(reader), N, rnd,
                                                  packs=packs)
    except oracle.InvalidValue:
        return ("INVALID_VALUE", "OK", 0, 0, 0, 0, 0, "byte", 0)
    except oracle.PackMismatch:
        return ("PACK_MISMATCH", "OK", 0, 0, 0, 0, 0, "byte", 0)
    except oracle.NotSupported:
        return ("NOT_SUPPORTED", "OK", 0, 0, 0, 0, 0, "byte", 0)
    if reason != oracle.OUT_PACK_OK:
        return ("NOT_SUPPORTED", REASONS[reason], 0, 0, 0, 0, 0, "byte", 0)
    roles = ()
    if any(p is not None for p in packs):
        roles = oracle.lower_packed(A, B, Cd, omode, packs, N, rnd, build_vec=False)[1]["packed_roles"]
    rows, k_r = pv.b * pv.r, pv.k
    pvec = params.VEC_GENERATE if vec == "GENERATE" else params.VEC_RESIDENT
    _, ws = params.to_pack_workspace(v.m, v.n, v.k, v.b, N, g or N, rows, k_r, pvec,
                                     packed=tuple(sorted(roles)), k_align=params.k_align_of(v.k))
    pack_bytes = host.pack_layout(reader).pack_bytes          # imd_pack_layout, the C call
    if pack_bytes != pv.pack_bytes:
        raise Fail(f"imd_pack_layout {pack_bytes}, oracle {pv.pack_bytes}")
    launches = 0
    if v.b * v.m * v.n:
        lw = host.lowering(descs, N=N, g=g, rounding=rnd, mode=mode, vec_mode=vec, packing=packing)
        launches = lw.kernel_launches - (2 if roles else 1) + 3
    load, records = to_pack.to_pack_load(v, list(Cd.label), pv, list(reader.tensor.label))
    return ("SUCCESS", "OK", launches, pack_bytes, ws, rows, k_r, LOADS[load], int(records))


def dense(ext, perm, sign):
    st, acc = [0] * len(ext), 1
    for d in perm:
        st[d] = acc * sign[d]
        acc *= max(ext[d], 1)
    return st


def reader_of(Cd, N, rnd, rng, relabel=True):
    """A pack descriptor of C (labels renamed by position, so matching is by position): K a
    non-empty random subset of C's modes, L some of the rest, AUTO or GIVEN."""
    ext, st, lab = Cd
    lab2 = [100 + p for p in range(len(lab))] if relabel else list(lab)
    order = rng.sample(lab2, len(lab2))
    nk = rng.randint(1, len(order))
    K = order[:nk]
    L = [x for x in order[nk:] if rng.random() < 0.3]
    R = [x for x in order[nk:] if x not in L]
    given = rng.random() < 0.4
    return host.PackSpec(host.Desc(tuple(ext), tuple(st), tuple(lab2)), N, rnd,
                         "GIVEN" if given else "AUTO", tuple(K), tuple(L), tuple(R) if given else ())


def random_case(rng):
    """A random contraction (labels I, J, K, L; any dense strides and signs), options, a packing
    and a reader, with some readers perturbed (MODES) or at another N or rounding."""
    nI, nJ, nK, nL = rng.randint(0, 2), rng.randint(0, 2), rng.randint(0, 2), rng.randint(0, 1)
    labs = {"I": [1, 2][:nI], "J": [3, 4][:nJ], "K": [5, 6][:nK], "L": [7][:nL]}
    ext = {x: rng.choice((1, 2, 3, 5, 7, 16, 33) if rng.random() < 0.95 else (0, 100, 1000))
           for x in range(1, 8)}
    if rng.random() < 0.03:
        ext[5] = 40000                     # k = 40000: kappa >= T at N = 2 (plan NOT_SUPPORTED)

    def desc(ls):
        ls = rng.sample(ls, len(ls))
        e = [ext[x] for x in ls]
        perm = rng.sample(range(len(ls)), len(ls))
        return (tuple(e), tuple(dense(e, perm, [rng.choice((1, 1, -1)) for _ in ls])), tuple(ls))

    A = desc(labs["I"] + labs["K"] + labs["L"])
    B = desc(labs["J"] + labs["K"] + labs["L"])
    Cd = desc(labs["I"] + labs["J"] + labs["L"])
    if not Cd[2]:
        return None                        # a rank-0 C has no reader
    N = rng.choice((2, 3, 5, 8, 8, 8, 9, 10))
    g = rng.choice((0, 1, N))
    rnd = "RN" if rng.random() < 0.85 else "TRUNC"
    mode = "EMULATE" if rng.random() < 0.85 else "DIRECT"
    vec = rng.choice(("GENERATE", "RESIDENT"))
    rN = N if rng.random() < 0.9 else rng.choice((2, 4, 8, 9))
    rr = rnd if rng.random() < 0.92 else ("TRUNC" if rnd == "RN" else "RN")
    reader = reader_of(Cd, rN, rr, rng)
    u = rng.random()
    t = reader.tensor
    if u < 0.04 and len(t.extent) > 0:     # another stride at a position
        p = rng.randrange(len(t.extent))
        st = list(t.stride)
        st[p] = st[p] * 2 + 1
        reader = host.PackSpec(host.Desc(t.extent, tuple(st), t.label), *list(reader.__dict__.values())[1:])
    elif u < 0.07 and len(t.extent) > 1:   # modes exchanged (another extent or stride per position)
        reader = host.PackSpec(host.Desc(t.extent[::-1], t.stride[::-1], t.label), *list(reader.__dict__.values())[1:])
    packing = None
    if mode == "EMULATE" and rng.random() < 0.3:
        packing = []
        for x in (0, 1):
            if rng.random() < 0.5:
                try:
                    packing.append(host.pack_desc_for((A, B, Cd), operand=x, N=N, g=g, rounding=rnd,
                                                      mode=mode, vec_mode=vec))
                except host.ImmerdinkError:
                    packing.append(None)
            else:
                packing.append(None)
        packing = tuple(packing) if any(packing) else None
    return (A, B, Cd), N, g, rnd, mode, vec, packing, reader


def check(lib, case, what, seen):
    got = query(lib, *case)
    want = expect(*case)
    if got != want:
        raise Fail(f"{what}: C {got}, spec {want}; case {case}")
    key = got[1] if got[1] != "OK" else got[0] if got[0] != "SUCCESS" else \
        ("SUCCESS empty" if got[3] == 0 else "SUCCESS packed" if case[6] else "SUCCESS")
    seen[key] = seen.get(key, 0) + 1
    if got[0] == "SUCCESS" and got[3] > 0:
        key = f"load {got[7]}{' packed' if case[6] else ''}"
        seen[key] = seen.get(key, 0) + 1
    return got


def fixed_cases(lib):
    """Each reason alone, the pairs that show the order, the statuses before the reasons, and the
    §6j worked example. Returns the number of cases."""
    # C[i,j,l] = sum_k A[i,k,l] B[k,j,l]: params.cert_workspace's (17, 33, 5, 3) at N = 8, g = 2.
    A = ((17, 5, 3), (15, 3, 1), (1, 3, 4))
    B = ((5, 33, 3), (99, 3, 1), (3, 2, 4))
    Cd = ((17, 33, 3), (99, 3, 1), (1, 2, 4))
    descs = (A, B, Cd)
    X = host.Desc(*Cd)

    def rd(N=8, rnd="RN", K=(2,), L=(), tensor=X):
        return host.PackSpec(tensor, N, rnd, "AUTO", K, L)

    base = (descs, 8, 2, "RN", "EMULATE", "GENERATE", None)
    n = 0

    def run(case, want_status, want_reason, what):
        nonlocal n
        got = query(lib, *case)
        spec = expect(*case)
        if got != spec or got[:2] != (want_status, want_reason):
            raise Fail(f"{what}: C {got}, spec {spec}, want {want_status} {want_reason}")
        n += 1
        return got

    # The worked example: 51 reader rows of 33 (K = j); writer W at 8448, wg 28032, tv 28160, tg 30208, total 30976.
    got = run(base + (rd(),), "SUCCESS", "OK", "worked example")
    if got[3:] != (host.pack_layout(rd()).pack_bytes, 30976, 51, 33, "shift", 1):
        raise Fail(f"worked example: {got}")
    # ... with both operands packed (post-swap A and B): 24320 for 99 rows of 17 (K = i).
    pk = tuple(host.pack_desc_for(descs, operand=x, N=8, g=2, rounding="RN", mode="EMULATE",
                                  vec_mode="GENERATE") for x in (0, 1))
    got = run((descs, 8, 2, "RN", "EMULATE", "GENERATE", pk, rd(K=(1,))), "SUCCESS", "OK",
              "worked example, packed")
    if got[4:7] != (24320, 99, 17):
        raise Fail(f"worked example, packed: {got}")
    lw = host.lowering(descs, N=8, g=2, rounding="RN", mode="EMULATE", vec_mode="GENERATE")
    if got[2] != host.lowering(descs, N=8, g=2, packing=pk).kernel_launches - 2 + 3 or \
            run(base + (rd(),), "SUCCESS", "OK", "launches")[2] != lw.kernel_launches + 2:
        raise Fail("kernel_launches")

    # Each reason alone.
    run((descs, 9, 2, "RN", "EMULATE", "GENERATE", None, rd(N=9)), "NOT_SUPPORTED", "MODULI", "N = 9")
    run((descs, 10, 0, "RN", "EMULATE", "GENERATE", None, rd(N=10)), "NOT_SUPPORTED", "MODULI", "N = 10")
    run(base + (rd(N=7),), "NOT_SUPPORTED", "MODULI", "reader N 7")
    run((descs, 8, 2, "TRUNC", "EMULATE", "GENERATE", None, rd(rnd="TRUNC")), "NOT_SUPPORTED",
        "ROUNDING", "plan and reader TRUNC")
    run((descs, 8, 2, "TRUNC", "EMULATE", "GENERATE", None, rd()), "NOT_SUPPORTED", "ROUNDING", "plan TRUNC")
    run(base + (rd(rnd="TRUNC"),), "NOT_SUPPORTED", "ROUNDING", "reader TRUNC")
    run((descs, 8, 2, "RN", "DIRECT", "GENERATE", None, rd()), "NOT_SUPPORTED", "NO_W", "DIRECT")
    A1 = ((17, 1, 3), (3, 1, 1), (1, 3, 4))
    B1 = ((1, 33, 3), (99, 3, 1), (3, 2, 4))
    run(((A1, B1, Cd), 8, 2, "RN", "EMULATE", "GENERATE", None, rd()), "NOT_SUPPORTED", "NO_W", "K empty")
    A0 = ((17, 0, 3), (3, 3, 1), (1, 3, 4))
    B0 = ((0, 33, 3), (99, 3, 1), (3, 2, 4))
    run(((A0, B0, Cd), 8, 2, "RN", "EMULATE", "GENERATE", None, rd()), "NOT_SUPPORTED", "NO_W", "k = 0")
    swapped = host.Desc((33, 17, 3), (3, 99, 1), (1, 2, 4))
    run(base + (rd(tensor=swapped, K=(1,)),), "NOT_SUPPORTED", "MODES", "modes exchanged")
    run(base + (rd(tensor=host.Desc((17, 33, 3), (99, 3, 2), (1, 2, 4)), K=(2,)),),
        "NOT_SUPPORTED", "MODES", "a stride")
    run(base + (rd(tensor=host.Desc((17, 33), (99, 3), (1, 2)), K=(2,)),),
        "NOT_SUPPORTED", "MODES", "another rank")
    sq = (((3, 5), (5, 1), (1, 3)), ((5, 3), (3, 1), (3, 2)), ((3, 3), (3, 1), (1, 2)))
    run((sq, 8, 0, "RN", "EMULATE", "GENERATE", None,
         host.PackSpec(host.Desc((3, 3), (3, 1), (1, 1)), 8, "RN", "AUTO", (1,), ())),
        "NOT_SUPPORTED", "MODES", "a label twice (C's diagonal)")
    run(base + (rd(tensor=host.Desc((17, 33, 3), (99, 3, 1), (7, 8, 9)), K=(8,)),),
        "SUCCESS", "OK", "other labels, matched by position")
    # ROW_LENGTH: a reader row of 2^24 + 1 (sizes only; no data). C[i, j] = A[i, k] B[k, j].
    big = 2**24 + 1
    Ab = ((2, 3), (3, 1), (1, 3))
    Bb = ((3, big), (big, 1), (3, 2))
    Cb = ((2, big), (big, 1), (1, 2))
    rb = host.PackSpec(host.Desc(*Cb), 8, "RN", "AUTO", (2,), ())
    run(((Ab, Bb, Cb), 8, 0, "RN", "EMULATE", "GENERATE", None, rb), "NOT_SUPPORTED", "ROW_LENGTH",
        "k = 2^24 + 1")
    Cs = ((2, 2**24), (2**24, 1), (1, 2))
    Bs = ((3, 2**24), (2**24, 1), (3, 2))
    got = run(((Ab, Bs, Cs), 8, 0, "RN", "EMULATE", "GENERATE", None,
               host.PackSpec(host.Desc(*Cs), 8, "RN", "AUTO", (2,), ())), "SUCCESS", "OK", "k = 2^24")

    # The order, two reasons at a time: the first one is reported.
    run((descs, 9, 2, "TRUNC", "DIRECT", "GENERATE", None, rd(N=9, rnd="TRUNC", tensor=swapped)),
        "NOT_SUPPORTED", "MODULI", "MODULI before ROUNDING, NO_W, MODES")
    run((descs, 8, 2, "TRUNC", "DIRECT", "GENERATE", None, rd(tensor=swapped, K=(1,))),
        "NOT_SUPPORTED", "ROUNDING", "ROUNDING before NO_W, MODES")
    run((descs, 8, 2, "RN", "DIRECT", "GENERATE", None, rd(tensor=swapped, K=(1,))),
        "NOT_SUPPORTED", "NO_W", "NO_W before MODES")
    Cbad = host.Desc((2, big), (big, 2), (1, 2))
    run(((Ab, Bb, Cb), 8, 0, "RN", "EMULATE", "GENERATE", None,
         host.PackSpec(Cbad, 8, "RN", "AUTO", (2,), ())), "NOT_SUPPORTED", "MODES", "MODES before ROW_LENGTH")
    # The statuses before the reasons: the plan's (RN acceptance), then the reader's.
    Ak = ((17, 40000, 3), (120000, 3, 1), (1, 3, 4))
    Bk = ((40000, 33, 3), (99, 3, 1), (3, 2, 4))
    run(((Ak, Bk, Cd), 2, 0, "RN", "EMULATE", "GENERATE", None, rd(N=9, K=(1, 1))), "NOT_SUPPORTED",
        "OK", "plan kappa >= T before the reader and the reasons")
    run(base + (rd(N=9, K=(2, 2)),), "INVALID_VALUE", "OK", "the reader's INVALID_VALUE before MODULI")
    run(((Ab, Bb, Cb), 9, 0, "RN", "EMULATE", "GENERATE", None,
         host.PackSpec(host.Desc(*Cb), 2, "RN", "AUTO", (2,), ())), "NOT_SUPPORTED", "OK",
        "the reader's NOT_SUPPORTED (kappa >= T) before MODULI and ROW_LENGTH")
    # An empty output: SUCCESS, nothing to write.
    Ce = ((17, 0, 3), (0, 3, 1), (1, 2, 4))
    Be = ((5, 0, 3), (0, 3, 1), (3, 2, 4))
    got = run(((A, Be, Ce), 8, 2, "RN", "EMULATE", "GENERATE", None,
               host.PackSpec(host.Desc(*Ce), 8, "RN", "AUTO", (1,), ())), "SUCCESS", "OK", "empty output")
    if got[2:] != (0, 0, 0, 0, 17, "byte", 0):
        raise Fail(f"empty output: {got}")

    # Host API 27: K6's load, one case each (C[i, j] = sum_k A[i, k] B[k, j], j C's fastest mode).
    def gemm(mi, nj, k=5):
        return (((mi, k), (k, 1), (1, 3)), ((k, nj), (nj, 1), (3, 2)), ((mi, nj), (nj, 1), (1, 2)))

    for mn, K, want, what in (((7, 8), (2,), ("word", 1), "word: K = j of 8, rows 16 bytes apart"),
                                  ((7, 6), (2,), ("shift", 1), "shift: K = j of 6 (d mod 4 = 2)"),
                                  ((7, 8), (1,), ("byte", 0), "byte: K = i, not the writer's fastest mode"),
                                  ((7, 6), (2, 1), ("shift", 1), "shift: K = (j, i), groups across runs of j")):
        g3 = gemm(*mn)
        got = run((g3, 8, 0, "RN", "EMULATE", "GENERATE", None,
                   host.PackSpec(host.Desc(*g3[2]), 8, "RN", "AUTO", K, ())), "SUCCESS", "OK", what)
        if got[7:] != want:
            raise Fail(f"{what}: {got[7:]}")

    # HWGEMM: no residues (the oracle has no HWGEMM; the expected answer is §6j's).
    for N, want in ((8, "NO_W"), (9, "MODULI")):
        got = query(lib, descs, N, 0, "RN", "HWGEMM", "GENERATE", None, rd(N=N))
        if got[:2] != ("NOT_SUPPORTED", want):
            raise Fail(f"HWGEMM N = {N}: {got}")
        n += 1

    # Arguments: reader or out NULL, struct_size below 48 (out untouched), a larger struct.
    call = host._Call(host._operands(descs, None, None), 8, 2, "RN", "EMULATE", "GENERATE")
    rarg = host._PackArg(rd())
    out = OutputPack(C.sizeof(OutputPack))
    if lib.imd_output_pack_layout(*call.args(), None, None, C.byref(out)) != 1 or \
            lib.imd_output_pack_layout(*call.args(), None, C.byref(rarg.d), None) != 1:
        raise Fail("NULL reader / out")
    small = OutputPack(47)
    small.status = -5
    if lib.imd_output_pack_layout(*call.args(), None, C.byref(rarg.d), C.byref(small)) != 1 or \
            small.status != -5:
        raise Fail("struct_size 47")
    for size in (48, 52, 55):           # an API-26 caller: the 48 bytes of 26, nothing past them
        old = OutputPack(size)
        old.load, old.records = -7, -9
        if lib.imd_output_pack_layout(*call.args(), None, C.byref(rarg.d), C.byref(old)) != 0 or \
                old.ws_bytes != 30976 or (old.load, old.records) != (-7, -9) or old.struct_size != size:
            raise Fail(f"struct_size {size}: load {old.load}, records {old.records}, ws {old.ws_bytes}")

    class Bigger(C.Structure):
        _fields_ = [("o", OutputPack), ("later", C.c_uint64)]
    bg = Bigger()
    bg.o.struct_size, bg.later = C.sizeof(Bigger), 77
    if lib.imd_output_pack_layout(*call.args(), None, C.byref(rarg.d), C.byref(bg)) != 0 or \
            bg.later != 77 or bg.o.ws_bytes != 30976 or bg.o.struct_size != C.sizeof(Bigger):
        raise Fail("a larger struct: the library writes its own 56 bytes only")
    if lib.imd_host_api_version() != 27:
        raise Fail(f"host API {lib.imd_host_api_version()}")
    return n + 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host-lib", required=True)
    ap.add_argument("--cases", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=135)
    a = ap.parse_args()
    lib = host.load(a.host_lib).lib
    host.load(a.host_lib)
    host._loaded[None] = host._loaded[a.host_lib]     # host.* calls use this library too
    n_fixed = fixed_cases(lib)
    rng = random.Random(a.seed)
    seen, n = {}, 0
    while n < a.cases:
        case = random_case(rng)
        if case is None:
            continue
        check(lib, case, f"random[{n}]", seen)
        n += 1
    need = {"SUCCESS", "SUCCESS packed", "SUCCESS empty", "MODULI", "ROUNDING", "NO_W", "MODES",
            "NOT_SUPPORTED"} | {f"load {x}{p}" for x in LOADS for p in ("", " packed")}
    if need - set(seen):
        raise Fail(f"random cases: none of {sorted(need - set(seen))}; seen {seen}")
    print(f"imd_output_pack_layout: {n_fixed} fixed cases and {n} random ones == spec "
          f"({', '.join(f'{k} {v}' for k, v in sorted(seen.items()))})")


if __name__ == "__main__":
    try:
        main()
    except Fail as e:
        print(f"FAIL {e}", file=sys.stderr)
        sys.exit(1)
