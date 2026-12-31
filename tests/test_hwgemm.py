#!/usr/bin/env python3
"""IMD_HWGEMM stages 1 and 2 (DESIGN v1.21 §6i, issue #75): bit-exact GPU tests against DIRECT.

    python3 tests/test_hwgemm.py [--lib build/libimmerdink.so] [--quick]

Why DIRECT is the oracle: an unslabbed HWGEMM tile starts its accumulator at +0 and adds one
fma per K element in ascending canonical order, which is exactly DIRECT's native_dot
(§6i.4; measured on sm_89, H100 and H200 by bench/hwgemm_bitid.cu). With the §3.7 output
scaling done by the same operations (store_out), every C element must match DIRECT bit for
bit (NaN == NaN regardless of payload), and the elements C's descriptor does not address
must stay untouched.

Each case builds strided A, B, C descriptors, fills them with mixed data (wide exponents,
signed zeros, subnormals, and in some cases Inf / NaN), runs a DIRECT plan and a HWGEMM plan
on identical inputs and compares the whole C buffers (the sign of a zero element may differ
when k is not a multiple of the K tile: §6i.4; those elements are counted and reported). It also checks the plan-level
contract: workspace 0 and dispatch HWGEMM for fully affine calls, DIRECT / SCALE dispatch for
K-empty and k = 0, and the batch / column chunking. Stage 2 (suite stage2): packed operands,
scattered C and multi-mode batches against DIRECT (zero signs exact when both operands are
packed: §6i.4's -0 pads); suite own: the own kernel against stage 1's CUTLASS kernel, bit for
bit.
"""

import argparse
import ctypes as C
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "spec"))
import harness as hz  # noqa: E402
import oracle  # noqa: E402

HWGEMM = 2
DISPATCH = {0: "NOOP", 1: "EMULATE", 2: "DIRECT", 3: "SCALE", 4: "HWGEMM"}
TILES = {0: "128x128", 1: "64x128", 2: "64x64", 3: "128x64", 4: "32x64"}


class Fail(Exception):
    pass


def setup_hooks(lib):
    L = lib.lib
    L.imd_test_set_hw_tile.argtypes = [C.c_int32]
    L.imd_test_set_hw_tile.restype = C.c_int
    L.imd_test_plan_hw_tile.argtypes = [C.c_void_p, C.POINTER(C.c_int32)]
    L.imd_test_plan_hw_tile.restype = C.c_int
    L.imd_test_set_hw_own.argtypes = [C.c_int32]
    L.imd_test_set_hw_own.restype = None
    L.imd_test_set_hw_own_vec2.argtypes = [C.c_int32]
    L.imd_test_set_hw_own_vec2.restype = None
    L.imd_test_set_hw_narrow.argtypes = [C.c_int32]
    L.imd_test_set_hw_narrow.restype = C.c_int
    L.imd_test_plan_hw_narrow.argtypes = [C.c_void_p, C.POINTER(C.c_int64)]
    L.imd_test_plan_hw_narrow.restype = C.c_int
    L.imd_test_plan_hw_narrow_tile.argtypes = [C.c_void_p, C.POINTER(C.c_int32)]
    L.imd_test_plan_hw_narrow_tile.restype = C.c_int
    L.imd_test_set_hw_stage.argtypes = [C.c_int64]
    L.imd_test_set_hw_stage.restype = None
    L.imd_test_plan_hw_stage.argtypes = [C.c_void_p, C.POINTER(C.c_int64)]
    L.imd_test_plan_hw_stage.restype = C.c_int
    L.imd_test_set_hw_stage_rows.argtypes = [C.c_int64]
    L.imd_test_set_hw_stage_rows.restype = None
    L.imd_test_set_hw_k8.argtypes = [C.c_int32]
    L.imd_test_set_hw_k8.restype = None
    L.imd_test_set_hw_route.argtypes = [C.c_int64]
    L.imd_test_set_hw_route.restype = None
    L.imd_test_plan_hw_route.argtypes = [C.c_void_p, C.POINTER(C.c_int32)]
    L.imd_test_plan_hw_route.restype = C.c_int


NARROW_SEEN = []  # (case, tile, the plan's narrow columns, their tile or -1) of every HWGEMM plan run_case made


def plan_narrow(lib, plan):
    r = C.c_int64(-9)
    assert lib.lib.imd_test_plan_hw_narrow(plan, C.byref(r)) == 0
    return r.value


def plan_narrow_tile(lib, plan):
    t = C.c_int32(-9)
    assert lib.lib.imd_test_plan_hw_narrow_tile(plan, C.byref(t)) == 0
    return t.value


STAGE_SEEN = []  # (case, the plan's batches per staged group, 0: direct store)
LAUNCHES_SEEN = [0]  # HWGEMM calls whose kernel launches were checked against the plan (--shim)


def plan_stage(lib, plan):
    g = C.c_int64(-9)
    assert lib.lib.imd_test_plan_hw_stage(plan, C.byref(g)) == 0
    return g.value


def plan_tile(lib, plan):
    t = C.c_int32(-9)
    assert lib.lib.imd_test_plan_hw_tile(plan, C.byref(t)) == 0
    return t.value


def device_cc(cuda):
    major = C.c_int(0)
    cuda.rt.cudaDeviceGetAttribute.argtypes = [C.POINTER(C.c_int), C.c_int, C.c_int]
    cuda.check(cuda.rt.cudaDeviceGetAttribute(C.byref(major), 75, 0), "cc major")  # cudaDevAttrComputeCapabilityMajor
    return major.value


# ---------------------------------------------------------------------------------------
# Descriptors and data
# ---------------------------------------------------------------------------------------

class Desc:
    """A strided tensor: labels, extents, strides (elements, any sign), as an imd_tensor_t."""

    def __init__(self, labels, ext, stride):
        self.labels, self.extent, self.stride = list(labels), list(ext), list(stride)
        self.t = hz.make_tensor(self.extent, self.stride, self.labels)

    def empty(self):
        return any(e == 0 for e in self.extent)

    def span(self):
        """(length, base offset) of the smallest buffer holding every element."""
        if self.empty() or not self.extent:
            return 1, 0
        lo = sum(min(0, s * (e - 1)) for e, s in zip(self.extent, self.stride))
        hi = sum(max(0, s * (e - 1)) for e, s in zip(self.extent, self.stride))
        return hi - lo + 1, -lo


def strides(ext, order, neg=(), gap=None):
    """Dense strides with order[0] fastest; modes in `neg` get a negative sign; gap[d] adds
    padding before mode d."""
    st, acc = [0] * len(ext), 1
    for d in order:
        acc += (gap or {}).get(d, 0)
        st[d] = -acc if d in neg else acc
        acc *= max(ext[d], 1)
    return st


def mixed(rng, n, specials=False):
    """Doubles over a wide exponent range, with signed zeros and subnormals; optionally Inf /
    NaN (a few)."""
    mant = np.array([rng.uniform(1.0, 2.0) for _ in range(n)])
    expo = np.array([rng.randint(-60, 60) for _ in range(n)])
    sign = np.array([rng.choice((-1.0, 1.0)) for _ in range(n)])
    x = sign * np.ldexp(mant, expo)
    for _ in range(max(1, n // 50)):
        x[rng.randrange(n)] = rng.choice((0.0, -0.0, 5e-324, -2.5e-310, 1e-300))
    if specials:
        for v in (np.inf, -np.inf, np.nan):
            x[rng.randrange(n)] = v
    return x


ZERO_SIGN = {"elements": 0}   # zero elements whose sign differs (§6i.4 allowance), counted


def bit_mismatches(got, want, exact_zero=False):
    """Indices where got and want differ in bits, with NaN == NaN (any payload) and, per
    DESIGN §6i.4, +0 == -0: CUTLASS zero-fills a partial K tile with +0 * +0 products, and
    -0 + (+0) = +0, so a zero sum that DIRECT returns as -0 may come back as +0 when k is
    not a multiple of the kernel's K tile (every other value is unchanged by x + (+0))."""
    gb, wb = got.view(np.uint64), want.view(np.uint64)
    zs = (gb != wb) & (got == 0) & (want == 0)
    if exact_zero:  # both operands packed: the -0 / +0 K-tail pads keep the sign (§6i.4)
        zs[:] = False
    ZERO_SIGN["elements"] += int(np.count_nonzero(zs))
    return np.nonzero((gb != wb) & ~(np.isnan(got) & np.isnan(want)) & ~zs)[0]


# ---------------------------------------------------------------------------------------
# One case
# ---------------------------------------------------------------------------------------

def run_case(lib, cuda, name, A, B, Cd, alphas_betas, rng, expect="HWGEMM", launches=None,
             specials=False, tiles=(-1,), c_fill_nan=False, verbose=False, affine=True,
             exact_zero=False, own=False, vec=hz.VEC_GENERATE, c_shift=0):
    """Plans DIRECT and HWGEMM for (A, B, C); expect = HWGEMM / DIRECT / SCALE (dispatch of
    the HWGEMM plan) or NOT_SUPPORTED (plan creation). Compares every (alpha, beta).
    affine = False: a stage-2 call (packs, scattered C or a multi-mode batch: workspace may be
    nonzero). exact_zero: zero signs must match too. own: the reference is the same HWGEMM
    plan on stage 1's CUTLASS kernel and the tested run uses the own kernel (hook), bit for
    bit including zero signs. vec: the HWGEMM plan's offset tables (RESIDENT: built once, owned
    by the plan; its device bytes must then match the tables it holds). c_shift: C starts that
    many elements into its buffer (1: not on a 16-byte boundary)."""
    st, ws = lib.workspace_size(A.t, B.t, Cd.t, 14, mode=HWGEMM, vec=vec)
    if expect == "NOT_SUPPORTED":
        if st != "NOT_SUPPORTED":
            raise Fail(f"{name}: workspace_size {st}, want NOT_SUPPORTED")
        st, plan = lib.plan_create(A.t, B.t, Cd.t, 14, mode=HWGEMM)
        if st != "NOT_SUPPORTED":
            raise Fail(f"{name}: plan_create {st}, want NOT_SUPPORTED")
        return 0
    if st != "SUCCESS":
        raise Fail(f"{name}: workspace_size {st}")
    if expect == "HWGEMM" and affine and ws != 0:
        raise Fail(f"{name}: HWGEMM workspace {ws} bytes, want 0 (fully affine)")
    st, wsd = lib.workspace_size(A.t, B.t, Cd.t, 14, mode=hz.DIRECT)
    assert st == "SUCCESS", st

    la, ba = A.span()
    lb, bb = B.span()
    lc, bc = Cd.span()
    lc, bc = lc + c_shift, bc + c_shift
    hA, hB = mixed(rng, la, specials), mixed(rng, lb, specials)
    hC0 = np.full(lc, np.nan) if c_fill_nan else mixed(rng, lc)
    dA, dB, dC = cuda.malloc(8 * la), cuda.malloc(8 * lb), cuda.malloc(8 * lc)
    dW = cuda.malloc(max(ws, wsd, 256))
    cuda.upload(dA, hA)
    cuda.upload(dB, hB)
    off = lambda p, base: C.c_void_p(p.value + 8 * base)  # noqa: E731
    compared = 0
    try:
        st, pd = lib.plan_create(A.t, B.t, Cd.t, 14, mode=hz.DIRECT)
        assert st == "SUCCESS", f"{name}: DIRECT plan {st}"
        for tile in tiles:
            lib.lib.imd_test_set_hw_tile(tile)
            if own:  # a routed plan would run the own kernel as its own reference
                lib.lib.imd_test_set_hw_route(-2)
            st, ph = lib.plan_create(A.t, B.t, Cd.t, 14, mode=HWGEMM, vec=vec)
            lib.lib.imd_test_set_hw_tile(-1)
            if own:
                lib.lib.imd_test_set_hw_route(-1)
                r = C.c_int32(-9)
                if st == "SUCCESS" and (lib.lib.imd_test_plan_hw_route(ph, C.byref(r)) != 0 or r.value != 0):
                    raise Fail(f"{name}: the reference plan does not run stage 1 (route {r.value})")
            if st != "SUCCESS":
                raise Fail(f"{name}: HWGEMM plan {st}")
            try:
                if expect == "HWGEMM" and vec == hz.VEC_RESIDENT:
                    # checked before the run: without the tables the kernel would write them
                    # over the packs (or through a null workspace pointer)
                    dev, entries = lib.plan_vec(ph)
                    _, nbytes = lib.plan_device_bytes(ph)
                    if (dev is not None) == affine or nbytes != (0 if affine else 8 * entries):
                        raise Fail(f"{name}: resident tables at {dev}, {entries} entries, plan "
                                   f"device bytes {nbytes}, {'fully affine' if affine else 'needed'}")
                got_tile = plan_tile(lib, ph)
                NARROW_SEEN.append((name, got_tile, plan_narrow(lib, ph), plan_narrow_tile(lib, ph)))
                STAGE_SEEN.append((name, plan_stage(lib, ph)))
                if expect == "HWGEMM" and tile >= 0 and got_tile != tile:
                    raise Fail(f"{name}: plan tile {got_tile}, want {tile}")
                if expect != "HWGEMM" and got_tile != -1:
                    raise Fail(f"{name}: {expect} plan reports tile {got_tile}")
                for alpha, beta in alphas_betas:
                    want, got = np.empty(lc), np.empty(lc)
                    runs = (((ph, want, ws, 0), (ph, got, ws, 1)) if own
                            else ((pd, want, wsd, 0), (ph, got, ws, 0)))
                    for plan, out, wsb, own_on in runs:
                        cuda.upload(dC, hC0)
                        lib.lib.imd_test_set_hw_own(own_on)
                        launches0 = lib.launch_count()
                        try:
                            s = lib.contract(plan, alpha, off(dA, ba), off(dB, bb), beta,
                                             off(dC, bc), dW if wsb else None, wsb)
                        finally:
                            lib.lib.imd_test_set_hw_own(0)
                        if s != "SUCCESS":
                            raise Fail(f"{name}: contract {s} (alpha {alpha}, beta {beta})")
                        # the plan's launch count (plan_launches, DESIGN §6i.6) is what the call
                        # launches: checked with the LD_PRELOAD shim (--shim), alpha != 0
                        if launches0 is not None and plan is ph and expect == "HWGEMM" and alpha != 0:
                            seen, said = lib.launch_count() - launches0, lib.plan_kernels(ph)[1]
                            LAUNCHES_SEEN[0] += 1
                            if seen != said:
                                raise Fail(f"{name} tile {TILES.get(got_tile, got_tile)}"
                                           f"{' own' if own_on else ''}: imd_contract launched {seen} "
                                           f"kernels, the plan says {said}")
                        cuda.sync()
                        cuda.download(out, dC)
                    bad = bit_mismatches(got, want, exact_zero=exact_zero or own)
                    if len(bad):
                        i = bad[0]
                        raise Fail(f"{name} tile {TILES.get(got_tile, got_tile)} alpha {alpha} "
                                   f"beta {beta}: {len(bad)} of {lc} elements differ, first at "
                                   f"{i}: {got[i]!r} vs {'stage 1' if own else 'DIRECT'} {want[i]!r}")
                    compared += lc
            finally:
                lib.plan_destroy(ph)
        lib.plan_destroy(pd)
    finally:
        for p in (dA, dB, dC, dW):
            cuda.free(p)
    if verbose:
        print(f"  ok  {name}: {compared} elements")
    return compared


# ---------------------------------------------------------------------------------------
# Suites
# ---------------------------------------------------------------------------------------

AB_FULL = [(1.0, 0.0), (1.0, 1.0), (-0.5, 0.0), (3.0, -2.0), (0.0, 0.5), (0.0, 0.0)]
AB_QUICK = [(1.0, 0.0), (3.0, -2.0), (0.0, 0.5)]


def gemm_case(i_, j_, k_, b_, lay_a, lay_b, lay_c, batch=False, gap=0, bneg=False):
    """An (optionally batched) GEMM with per-tensor layouts: 'r' = second index contiguous
    (A: K, B: J... see below), 'c' = first index contiguous. A is (i, k), B is (k, j), C is
    (i, j); a batch label l is outermost (negative in C when bneg)."""
    I, J, K, L = 1, 2, 3, 4

    def mk(labels, ext, lay, inner_last):
        # lay 'r': the LAST of the two matrix modes fastest; 'c': the first.
        order = [1, 0] if lay == "r" else [0, 1]
        if batch:
            labels, ext = [L] + labels, [b_] + ext
            order = [d + 1 for d in order] + [0]
        g = {order[1]: gap} if gap else None
        neg = (0,) if (batch and bneg and inner_last) else ()
        return Desc(labels, ext, strides(ext, order, neg=neg, gap=g))

    A = mk([I, K], [i_, k_], lay_a, False)
    B = mk([K, J], [k_, j_], lay_b, False)
    Cd = mk([I, J], [i_, j_], lay_c, True)
    return A, B, Cd


def suite_layouts(lib, cuda, rng, ab, quick, verbose):
    """Every A / B / C layout combination (the four CUTLASS layout pairs plus the C^T swap,
    and the lowering's own role swap), with odd shapes, padding and batches."""
    n = 0
    shapes = [(64, 64, 16, 1), (129, 65, 1000, 1), (200, 136, 333, 3)]
    if not quick:
        shapes += [(1, 70, 33, 2), (70, 1, 33, 2), (37, 41, 2, 5), (256, 256, 4097, 1)]
    for (i_, j_, k_, b_) in shapes:
        for la in "rc":
            for lb in "rc":
                for lc in "rc":
                    A, B, Cd = gemm_case(i_, j_, k_, b_, la, lb, lc, batch=b_ > 1,
                                         gap=3 if (i_ + j_) % 2 else 0, bneg=lc == "c")
                    n += run_case(lib, cuda, f"gemm {i_}x{j_}x{k_} b{b_} A{la} B{lb} C{lc}",
                                  A, B, Cd, ab, rng, verbose=verbose)
    return n


def suite_values(lib, cuda, rng, ab, quick, verbose):
    """Inf / NaN propagation; beta = 0 must not read C (C prefilled with NaN)."""
    n = 0
    A, B, Cd = gemm_case(96, 80, 257, 2, "r", "c", "r", batch=True)
    n += run_case(lib, cuda, "specials", A, B, Cd, ab, rng, specials=True, verbose=verbose)
    n += run_case(lib, cuda, "beta 0, C NaN", A, B, Cd, [(1.0, 0.0), (-2.0, 0.0), (0.0, 0.0)],
                  rng, c_fill_nan=True, verbose=verbose)
    return n


def suite_tensor(lib, cuda, rng, ab, quick, verbose):
    """Tensor-shaped affine calls: fused multi-label groups, broadcast (stride-0) batch, a
    C-only label, k = 1 (DIRECT) and k = 0 (SCALE) in HWGEMM mode, and non-affine calls
    (NOT_SUPPORTED in stage 1)."""
    I1, I2, J1, K1, K2, L = 1, 2, 3, 4, 5, 6
    n = 0
    # (i1 i2) fuse in A and C, (k1 k2) in A and B: one mode each -> affine
    A = Desc([K1, K2, I1, I2], [5, 7, 3, 11], strides([5, 7, 3, 11], [0, 1, 2, 3]))
    B = Desc([J1, K1, K2], [13, 5, 7], strides([13, 5, 7], [1, 2, 0]))
    Cd = Desc([I1, I2, J1], [3, 11, 13], strides([3, 11, 13], [2, 0, 1]))
    n += run_case(lib, cuda, "fused groups", A, B, Cd, ab, rng, verbose=verbose)
    # broadcast batch: A's batch stride 0
    sa = strides([9, 17], [1, 0])
    A = Desc([L, I1, K1], [4, 9, 17], [0] + sa)
    B = Desc([L, K1, J1], [4, 17, 6], strides([4, 17, 6], [2, 1, 0]))
    Cd = Desc([L, I1, J1], [4, 9, 6], strides([4, 9, 6], [2, 1, 0]))
    n += run_case(lib, cuda, "broadcast batch (A stride 0)", A, B, Cd, ab, rng, verbose=verbose)
    # K-empty: outer product -> DIRECT dispatch also in HWGEMM mode
    A = Desc([I1], [40], [1])
    B = Desc([J1], [30], [1])
    Cd = Desc([I1, J1], [40, 30], [30, 1])
    n += run_case(lib, cuda, "outer product (DIRECT)", A, B, Cd, ab, rng, expect="DIRECT",
                  verbose=verbose)
    # k = 0 -> SCALE
    A = Desc([I1, K1], [8, 0], [1, 8])
    B = Desc([K1, J1], [0, 5], [5, 1])
    Cd = Desc([I1, J1], [8, 5], [5, 1])
    n += run_case(lib, cuda, "k = 0 (SCALE)", A, B, Cd, ab, rng, expect="SCALE", verbose=verbose)
    # not affine: K split into two non-fusable modes in A (a gap) -> A packed -> stage 1 NO
    A = Desc([I1, K1, K2], [6, 4, 5], [1, 7, 40])
    B = Desc([K1, K2, J1], [4, 5, 3], strides([4, 5, 3], [0, 1, 2]))
    Cd = Desc([I1, J1], [6, 3], [3, 1])
    n += run_case(lib, cuda, "A not affine", A, B, Cd, ab, rng, affine=False, verbose=verbose)
    # not affine: negative K stride
    A = Desc([I1, K1], [6, 9], [9, -1])
    B = Desc([K1, J1], [9, 3], [3, 1])
    Cd = Desc([I1, J1], [6, 3], [3, 1])
    n += run_case(lib, cuda, "negative K stride", A, B, Cd, ab, rng, affine=False,
                  verbose=verbose)
    # not affine: two batch modes that do not fuse
    # (A's gap of 1 before mode L keeps (L, L+1) from fusing into one batch mode)
    A = Desc([L, L + 1, I1, K1], [2, 3, 4, 5], strides([2, 3, 4, 5], [3, 2, 1, 0], gap={0: 1}))
    B = Desc([L + 1, L, K1, J1], [3, 2, 5, 6], strides([3, 2, 5, 6], [3, 2, 0, 1]))
    Cd = Desc([L, L + 1, I1, J1], [2, 3, 4, 6], strides([2, 3, 4, 6], [3, 2, 1, 0]))
    n += run_case(lib, cuda, "multi-mode batch", A, B, Cd, ab, rng, affine=False,
                  verbose=verbose)
    return n


def suite_stage2(lib, cuda, rng, ab, quick, verbose, cc_major):
    """Stage 2 (§6i.2): packed operands (one or both; both: GEMM on k_hat with -0 / +0 pads,
    zero signs exact), scattered C, multi-mode batches, their combinations, every tile, with
    k on and off the K tile."""
    I1, J1, K1, K2, L = 1, 2, 3, 4, 6
    tiles = (0, 1, 2, 4) if cc_major == 9 else (2,)
    n = 0
    shapes = [(6, 3, 9, 1), (70, 33, 17, 1), (130, 200, 64, 2)]
    if not quick:
        shapes += [(257, 129, 1001, 1), (65, 66, 2, 3)]
    for (i_, j_, k_, b_) in shapes:
        ext = dict(i=i_, j=j_, k=k_)
        # A packed: no unit stride (i stride 2, k stride 2 i_ + 1)
        pa = [2, 2 * i_ + 1]
        # B packed: K stride 3, J stride 3 k_ + 2
        pb = [3, 3 * k_ + 2]
        # C scattered: i stride 2, j stride 2 i_ + 3
        pc = [2, 2 * i_ + 3]
        for what, sa, sb, sc in (("A packed", pa, None, None), ("B packed", None, pb, None),
                                 ("both packed", pa, pb, None), ("C scattered", None, None, pc),
                                 ("all three", pa, pb, pc)):
            def mk(labels, ex, st, fallback):
                if b_ > 1:  # batch outermost, stride past the matrix
                    span = 1 + sum(abs(x) * (e - 1) for x, e in zip(st or fallback, ex))
                    return Desc([L] + labels, [b_] + ex, [span + 5] + list(st or fallback))
                return Desc(labels, ex, list(st or fallback))
            A = mk([I1, K1], [i_, k_], [pa[0], pa[1]] if sa else None, [k_, 1])
            B = mk([K1, J1], [k_, j_], [pb[0], pb[1]] if sb else None, [j_, 1])
            Cd = mk([I1, J1], [i_, j_], [pc[0], pc[1]] if sc else None, [j_, 1])
            n += run_case(lib, cuda, f"{what} {i_}x{j_}x{k_} b{b_}", A, B, Cd, ab, rng,
                          affine=False, exact_zero=bool(sa and sb), tiles=tiles, verbose=verbose)
    # multi-mode batch (A in place, offsets from the vectors) with B packed and C scattered
    A = Desc([L, L + 1, I1, K1], [2, 3, 40, 21], strides([2, 3, 40, 21], [3, 2, 1, 0], gap={0: 1}))
    B = Desc([L + 1, L, K1, J1], [3, 2, 21, 35], [3 * 21 * 35 * 2 + 7, 21 * 35 + 1, 1, 21 + 2])
    Cd = Desc([L, L + 1, I1, J1], [2, 3, 40, 35], strides([2, 3, 40, 35], [2, 3, 1, 0]))
    n += run_case(lib, cuda, "multi-batch + B packed + C cols", A, B, Cd, ab, rng, affine=False,
                  tiles=tiles, verbose=verbose)
    # K split over two non-fusable modes in both operands (both packed), specials
    A = Desc([I1, K1, K2], [33, 4, 5], [1, 37, 160])
    B = Desc([K1, K2, J1], [4, 5, 19], [1, 9, 47])
    Cd = Desc([I1, J1], [33, 19], [19, 1])
    n += run_case(lib, cuda, "two K modes, both packed, specials", A, B, Cd, ab, rng,
                  affine=False, exact_zero=True, specials=True, verbose=verbose)
    n += run_case(lib, cuda, "both packed, beta 0, C NaN", A, B, Cd,
                  [(1.0, 0.0), (0.0, 0.0)], rng, affine=False, exact_zero=True,
                  c_fill_nan=True, verbose=verbose)
    # the tiled pack along a row mode that is not the first fused one (pack_pivot radix 7):
    # C orders I2 before I1, A has I1 fastest (stride 1) and K next (stride 5); not fusable
    I2 = 5
    A = Desc([I1, I2, K1], [5, 7, 9], [1, 48, 5])
    B = Desc([K1, J1], [9, 6], [6, 1])
    Cd = Desc([I1, I2, J1], [5, 7, 6], [42, 6, 1])
    n += run_case(lib, cuda, "A packed along its 2nd row mode (radix 7)", A, B, Cd, ab, rng,
                  affine=False, tiles=tiles, verbose=verbose)
    # large packs, K fastest (over 8 * 256 elements per SM: several elements per thread in flight):
    # long rows, and rows so short that one step of 256 elements crosses rows and batches
    for what, j_, k_, b_ in (("long rows", 1100, 1001, 1), ("short rows", 3, 9, 7001)):
        A = Desc([L, I1, K1], [b_, 5, k_], strides([b_, 5, k_], [2, 1, 0]))
        B = Desc([L, J1, K1], [b_, j_, k_], [(3 * k_ + 2) * j_ + 5, 3 * k_ + 2, 3])
        Cd = Desc([L, I1, J1], [b_, 5, j_], strides([b_, 5, j_], [2, 1, 0]))
        n += run_case(lib, cuda, f"large pack, {what}", A, B, Cd, [(1.0, 0.0), (3.0, -2.0)], rng,
                      affine=False, tiles=tiles, verbose=verbose)
    # the tiled pack's tile fitted to the operand: 2, 3 or 16 batches as the fastest index (2 x 512
    # ... 16 x 64), and a short K with many rows (64 x 16); K on and off the tile, several tiles
    for b_, i_, k_ in ((2, 37, 1040), (3, 37, 1001), (16, 21, 333), (1, 300, 9), (70, 33, 5)):
        A = Desc([I1, K1, L], [i_, k_, b_], strides([i_, k_, b_], [2, 1, 0]))
        if b_ == 1:
            A = Desc([I1, K1, L], [i_, k_, b_], [2, 2 * i_ + 1, 1])
        B = Desc([K1, J1, L], [k_, 35, b_], strides([k_, 35, b_], [2, 1, 0]))
        Cd = Desc([I1, J1, L], [i_, 35, b_], strides([i_, 35, b_], [2, 1, 0]))
        n += run_case(lib, cuda, f"tiled pack, {b_} batches fastest, {i_}x35x{k_}", A, B, Cd, ab, rng,
                      affine=False, tiles=tiles, verbose=verbose)
    # multi-mode batch beyond one grid.z
    A = Desc([L, L + 1, I1, K1], [7, 10001, 2, 3], [1, 8, 7 * 10001 * 8, 7 * 10001 * 8 * 2 + 1])
    B = Desc([L, L + 1, K1, J1], [7, 10001, 3, 2], strides([7, 10001, 3, 2], [3, 2, 1, 0]))
    Cd = Desc([L, L + 1, I1, J1], [7, 10001, 2, 2], strides([7, 10001, 2, 2], [3, 2, 1, 0]))
    n += run_case(lib, cuda, "70007 batches, A packed", A, B, Cd, [(1.0, 0.0), (3.0, -2.0)], rng,
                  affine=False, verbose=verbose)
    return n


def suite_orders(lib, cuda, rng, ab, quick, verbose, cc_major):
    """Row orders (§6i.2): an operand that is contiguous in its own row order, not in C's, is read
    in place, and C is stored through its scatter vectors. Rows, columns, both, with batches, K on
    and off the K tile; C's first column mode even (paired 16-byte stores), odd, and not unit
    stride. The workspace must be the vectors alone (no pack). Then INT8 packs given to a HWGEMM
    plan: checked and ignored, whatever order they prescribe."""
    I1, I2, I3, J1, J2, J3, K1, L = 1, 2, 3, 4, 5, 6, 7, 8
    tiles = (0, 1, 2, 4) if cc_major == 9 else (2,)
    n = 0

    def vec_only(name, A, B, Cd):
        ext = {}
        for d in (A, B, Cd):
            ext.update(zip(d.labels, d.extent))
        inn = [set(d.labels) for d in (A, B, Cd)]
        size = lambda g: int(np.prod([ext[x] for x in g], dtype=np.int64))  # noqa: E731
        b, k = size(inn[0] & inn[1] & inn[2]), size((inn[0] & inn[1]) - inn[2])
        mn = size((inn[0] & inn[2]) - inn[1]) + size((inn[1] & inn[2]) - inn[0])
        want = (8 * (2 * mn + 2 * k + 3 * b) + 255) // 256 * 256
        st, ws = lib.workspace_size(A.t, B.t, Cd.t, 14, mode=HWGEMM)
        if st != "SUCCESS" or ws != want:
            raise Fail(f"{name}: workspace {st} {ws} bytes, want the vectors alone, {want}")

    for k_ in ((64, 45) if not quick else (45,)):
        for what, ea, ej, b_ in (("rows", (6, 5, 7), (34,), 1), ("rows, odd n", (6, 5, 7), (67,), 1),
                                 ("rows, batch", (4, 9, 3), (6, 11), 3),
                                 ("rows, C columns in an odd first mode", (4, 9, 3), (5, 14), 1)):
            # A: K slowest, rows (I3 I2 I1) dense; C: rows in the order I2 I3 I1, columns gapped
            # between the J modes so that they do not fuse
            i1, i2, i3 = ea
            A = Desc([L, K1, I1, I2, I3], [b_, k_, i1, i2, i3], strides([b_, k_, i1, i2, i3], [4, 3, 2, 1, 0]))
            jl, je = [J1, J2][:len(ej)], list(ej)
            B = Desc([L, K1] + jl, [b_, k_] + je, strides([b_, k_] + je, [1] + list(range(2, 2 + len(je))) + [0]))
            ce = [b_, i1, i2, i3] + je
            nj = len(je)
            gap = {5: 2} if nj == 2 else {}
            Cd = Desc([L, I1, I2, I3] + jl, ce, strides(ce, list(range(4, 4 + nj)) + [2, 3, 1, 0], gap=gap))
            name = f"{what} {ea}x{ej}x{k_} b{b_}"
            vec_only(name, A, B, Cd)
            n += run_case(lib, cuda, name, A, B, Cd, ab, rng, affine=False, tiles=tiles,
                          verbose=verbose)
            n += run_case(lib, cuda, name + " resident", A, B, Cd, [(3.0, -2.0)], rng, affine=False,
                          vec=hz.VEC_RESIDENT, verbose=verbose)
        # columns: B dense in (J1 J2 J3); C's fastest is J2 (p = the extent of J1) or J1 (p = 1)
        for what, order in (("columns, neighbours apart", [1, 0, 2]), ("columns, neighbours kept", [0, 2, 1])):
            ej = [4, 6, 5]
            A = Desc([I1, K1], [33, k_], [k_, 1])
            B = Desc([J1, J2, J3, K1], ej + [k_], strides(ej + [k_], [0, 1, 2, 3]))
            Cd = Desc([J1, J2, J3, I1], ej + [33], strides(ej + [33], order + [3]))
            vec_only(what, A, B, Cd)
            n += run_case(lib, cuda, f"{what} k{k_}", A, B, Cd, ab, rng, affine=False, tiles=tiles,
                          specials=True, verbose=verbose)
    # C base at an odd element: the pairs are not 16-byte aligned
    A = Desc([K1, I1, I2], [45, 6, 7], strides([45, 6, 7], [1, 2, 0]))
    B = Desc([J1, K1], [34, 45], [1, 34])
    Cd = Desc([I1, I2, J1], [6, 7, 34], [35 * 7, 35, 1])
    vec_only("rows, odd row starts in C", A, B, Cd)
    n += run_case(lib, cuda, "rows, odd row starts in C", A, B, Cd, ab, rng, affine=False, tiles=tiles,
                  verbose=verbose)
    # INT8 packs given to a HWGEMM plan. A is in place with rows (I2 I1); the pack prescribes
    # (I1 I2); C (column stride 2) goes through the vectors, which must stay in A's order.
    A = Desc([I1, I2, K1], [6, 7, 45], strides([6, 7, 45], [2, 1, 0]))
    B = Desc([J1, K1], [34, 45], strides([34, 45], [1, 0]))
    Cd = Desc([I1, I2, J1], [6, 7, 34], [7 * 68, 68, 2])
    n += run_ignored_pack(lib, cuda, A, B, Cd, [K1], [I1, I2], rng)
    return n


def suite_batches(lib, cuda, rng, ab, quick, verbose, cc_major):
    """Free indices as batches (§6i.2): the operand is read in place, a pack of the other one is
    shared by the new batches. The workspace, written out by hand, proves that the index moved.
    Then slabs, resident tables, both kernels on a fully affine call, and an INT8 pack whose row
    index is a batch in the plan: its key is that of the descriptors, so it is accepted."""
    tiles = (0, 1, 2, 4) if cc_major == 9 else (2,)
    up = lambda x: (x + 255) // 256 * 256  # noqa: E731
    vec = lambda b, m, n, k: up(8 * (2 * (m + n + k) + 3 * b))  # noqa: E731

    def dense(spec, ext, gap=0):
        """Three descriptors, the last index fastest; gap: unused elements between A's rows."""
        a, rest = spec.split(",")
        b, c = rest.split("->")
        out = []
        for x, labels in enumerate((a, b, c)):
            e = [ext[q] for q in labels]
            st = strides(e, list(range(len(e)))[::-1], gap={len(e) - 2: gap} if gap and x == 0 else None)
            out.append(Desc([ord(q) for q in labels], e, st))
        return out

    n = 0
    s = dict(x=8, y=8, a=64, i=64, j=3)
    for name, spec, ext, gap, ws in (
            ("one batch", "ijk,jr->irk", dict(i=3, j=45, k=64, r=64), 0, 0),
            ("one batch, partial tiles", "ijk,jr->irk", dict(i=5, j=45, k=113, r=61), 7, 0),
            ("shared pack", "xay,jxyi->aji", s, 0, vec(3, 64, 64, 64) + up(8 * 64 * 64)),
            ("shared pack, old batch", "wxay,wjxyi->waji", dict(s, w=2), 0,
             vec(6, 64, 64, 64) + up(8 * 2 * 64 * 64)),
            # n = 192 > m = 64 sorts K by B; after the move m = n = 64 would sort it by A
            ("K keeps its order", "waxy,wjyxi->wjai", dict(s, w=2), 0,
             vec(6, 64, 64, 64) + up(8 * 2 * 64 * 64)),
            ("both operands", "aki,bkj->abij", dict(a=3, b=2, i=64, j=64, k=33), 0, vec(6, 64, 64, 33))):
        A, B, Cd = dense(spec, ext, gap)
        st, got = lib.workspace_size(A.t, B.t, Cd.t, 14, mode=HWGEMM)
        if st != "SUCCESS" or got != ws:
            raise Fail(f"batches, {name}: workspace {st} {got}, want {ws}")
        kw = dict(tiles=tiles, specials=True, verbose=verbose, affine=ws == 0)
        n += run_case(lib, cuda, f"batches, {name}", A, B, Cd, ab, rng, **kw)
        n += run_case(lib, cuda, f"batches, {name}, resident", A, B, Cd, ab[:2], rng,
                      vec=hz.VEC_RESIDENT, **kw)
        if ws == 0:
            n += run_case(lib, cuda, f"batches, {name}, own kernel", A, B, Cd, ab[:2], rng, own=True, **dict(kw, tiles=tiles[:3]))
    # slabs: A = rk at stride 2 stays packed and shared, B = ikj gives up i
    A = Desc([ord("r"), ord("k")], [64, 100], [2, 131])
    B, Cd = dense("ikj,r->irj", dict(i=3, k=100, j=64, r=64))[0::2]
    for k_slab, L in ((0, 100), (16, 16), (40, 48)):
        st, got = lib.workspace_size(A.t, B.t, Cd.t, 14, mode=HWGEMM, k_slab=k_slab)
        want = vec(3, 64, 64, 100) + up(8 * 64 * ((L + 15) // 16 * 16))
        if st != "SUCCESS" or got != want:
            raise Fail(f"batches, slabs {k_slab}: workspace {st} {got}, want {want}")
        n += run_slab_case(lib, cuda, "batches, shared pack in slabs", A, B, Cd, (1, 1), k_slab, L, ab,
                           rng, tiles=tiles, verbose=verbose)
    A, B, Cd = dense("ijk,jr->irk", dict(i=3, j=45, k=64, r=64))
    n += run_ignored_pack(lib, cuda, A, B, Cd, [ord("j")], [ord("i"), ord("k")], rng)
    return n


def run_ignored_pack(lib, cuda, A, B, Cd, contracted, rows, rng):
    """imd_plan_create_packed in HWGEMM mode with a pack of A in a GIVEN row order: the workspace
    and C are those of the plan without packs (the pack's bytes are garbage: never read)."""
    od = oracle.PackDesc(oracle.Desc(A.extent, A.stride, A.labels), 14, "RN", oracle.ORDER_GIVEN,
                         contracted, [], rows)
    st, h = lib.pack_create(hz.make_pack_desc(od))
    if st != "SUCCESS":
        raise Fail(f"ignored pack: pack_create {st}")
    pb, _ = lib.pack_bytes(h)
    (la, _), (lb, _), (lc, _) = A.span(), B.span(), Cd.span()
    bufs = [cuda.malloc(8 * x) for x in (la, lb, lc)] + [cuda.malloc(pb)]
    dA, dB, dC, dP = bufs
    cuda.memset(dP, 0xA5, pb)
    cuda.upload(dA, mixed(rng, la))
    cuda.upload(dB, mixed(rng, lb))
    hC = mixed(rng, lc)
    st, ws = lib.workspace_size(A.t, B.t, Cd.t, 14, mode=HWGEMM)
    assert st == "SUCCESS", st
    dW = cuda.malloc(max(ws, 256))
    bufs.append(dW)
    plans, out = [], []
    try:
        for packed in (False, True):
            st, plan = (lib.plan_create_packed(A.t, B.t, Cd.t, 14, h, None, mode=HWGEMM) if packed
                        else lib.plan_create(A.t, B.t, Cd.t, 14, mode=HWGEMM))
            if st != "SUCCESS":
                raise Fail(f"ignored pack: plan {st} (packed {packed})")
            plans.append(plan)
            cuda.upload(dC, hC)
            if packed:
                st = lib.contract_packed(plan, 3.0, hz.Operand(dA.value, dP.value, pb, h),
                                         hz.Operand(dB.value, None, 0, None), -2.0, dC, dW, ws)
            else:
                st = lib.contract(plan, 3.0, dA, dB, -2.0, dC, dW, ws)
            if st != "SUCCESS":
                raise Fail(f"ignored pack: contract {st} (packed {packed})")
            cuda.sync()
            out.append(np.empty(lc))
            cuda.download(out[-1], dC)
        bad = bit_mismatches(out[1], out[0], exact_zero=True)
        if len(bad):
            raise Fail(f"ignored pack: {len(bad)} of {lc} elements differ from the plan without packs")
    finally:
        for p in plans:
            lib.plan_destroy(p)
        lib.pack_destroy(h)
        for p in bufs:
            cuda.free(p)
    return lc


def run_slab_case(lib, cuda, name, A, B, Cd, kmode, k_slab, L, alphas_betas, rng, tiles=(-1,),
                  exact_zero=False, verbose=False):
    """K slabs (host API 16, DESIGN §6i.3): HWGEMM with k_slab against the slab chain written
    out with DIRECT, one plan per slab on the sub-descriptors of A and B (K mode `kmode`, one
    per operand: its index in A and in B) from K position h0 = s L: slab 0 with the caller's
    beta, the later slabs with beta = 1, alpha on each (alpha = 0: the beta-only call, once).
    Bit-identical (zero signs when exact_zero). Also: workspace_size(k_slab) <= unslabbed."""
    ia, ib = kmode
    k = A.extent[ia]
    st, ws = lib.workspace_size(A.t, B.t, Cd.t, 14, mode=HWGEMM, k_slab=k_slab)
    if st != "SUCCESS":
        raise Fail(f"{name}: workspace_size(k_slab {k_slab}) {st}")
    st, ws1 = lib.workspace_size(A.t, B.t, Cd.t, 14, mode=HWGEMM)
    assert st == "SUCCESS", st
    if ws > ws1:
        raise Fail(f"{name}: slabbed workspace {ws} > unslabbed {ws1}")
    slabs = []
    for h0 in range(0, k, L):
        ln = min(L, k - h0)
        ea, eb = list(A.extent), list(B.extent)
        ea[ia], eb[ib] = ln, ln
        sa, sb = Desc(A.labels, ea, A.stride), Desc(B.labels, eb, B.stride)
        st, wsd = lib.workspace_size(sa.t, sb.t, Cd.t, 14, mode=hz.DIRECT)
        assert st == "SUCCESS", st
        slabs.append((h0, sa, sb, wsd))
    la, ba = A.span()
    lb, bb = B.span()
    lc, bc = Cd.span()
    hA, hB, hC0 = mixed(rng, la), mixed(rng, lb), mixed(rng, lc)
    wmax = max([ws, 256] + [w for _, _, _, w in slabs])
    dA, dB, dC, dW = cuda.malloc(8 * la), cuda.malloc(8 * lb), cuda.malloc(8 * lc), cuda.malloc(wmax)
    cuda.upload(dA, hA)
    cuda.upload(dB, hB)
    off = lambda p, base: C.c_void_p(p.value + 8 * base)  # noqa: E731
    compared, plans = 0, []
    try:
        for h0, sa, sb, wsd in slabs:
            st, pd = lib.plan_create(sa.t, sb.t, Cd.t, 14, mode=hz.DIRECT)
            assert st == "SUCCESS", f"{name}: DIRECT slab plan {st}"
            plans.append((pd, h0, wsd))
        for tile in tiles:
            lib.lib.imd_test_set_hw_tile(tile)
            st, ph = lib.plan_create(A.t, B.t, Cd.t, 14, mode=HWGEMM, k_slab=k_slab)
            lib.lib.imd_test_set_hw_tile(-1)
            if st != "SUCCESS":
                raise Fail(f"{name}: HWGEMM plan (k_slab {k_slab}) {st}")
            STAGE_SEEN.append((name, plan_stage(lib, ph)))
            try:
                for alpha, beta in alphas_betas:
                    want, got = np.empty(lc), np.empty(lc)
                    cuda.upload(dC, hC0)
                    for s, (pd, h0, wsd) in enumerate(plans if alpha != 0.0 else plans[:1]):
                        r = lib.contract(pd, alpha, off(dA, ba + h0 * A.stride[ia]),
                                         off(dB, bb + h0 * B.stride[ib]), beta if s == 0 else 1.0,
                                         off(dC, bc), dW if wsd else None, wsd)
                        assert r == "SUCCESS", f"{name}: DIRECT slab {s}: {r}"
                    cuda.sync()
                    cuda.download(want, dC)
                    cuda.upload(dC, hC0)
                    r = lib.contract(ph, alpha, off(dA, ba), off(dB, bb), beta, off(dC, bc),
                                     dW if ws else None, ws)
                    if r != "SUCCESS":
                        raise Fail(f"{name}: contract {r} (alpha {alpha}, beta {beta})")
                    cuda.sync()
                    cuda.download(got, dC)
                    bad = bit_mismatches(got, want, exact_zero=exact_zero)
                    if len(bad):
                        i = bad[0]
                        raise Fail(f"{name} k_slab {k_slab} tile {tile} alpha {alpha} beta {beta}: "
                                   f"{len(bad)} of {lc} elements differ, first at {i}: "
                                   f"{got[i]!r} vs DIRECT slab chain {want[i]!r}")
                    compared += lc
            finally:
                lib.plan_destroy(ph)
    finally:
        for pd, _, _ in plans:
            lib.plan_destroy(pd)
        for p in (dA, dB, dC, dW):
            cuda.free(p)
    if verbose:
        print(f"  ok  {name} (k_slab {k_slab}, {len(slabs)} slabs): {compared} elements")
    return compared


def suite_slabs(lib, cuda, rng, ab, quick, verbose, cc_major):
    """K slabs (§6i.3) on both paths: stage 1 (fully affine, one GemmUniversal per slab, A and
    B from the slab's first K position) and stage 2 (per slab the packs into the slab-sized
    PA / PB, then the own GEMM), against the DIRECT slab chain; k_slab rounded up to 16 and
    a last slab shorter than L."""
    I1, J1, K1, L = 1, 2, 3, 6
    tiles = (0, 2, 4) if cc_major == 9 else (2,)
    n = 0
    for (i_, j_, k_, b_) in [(70, 33, 100, 1), (130, 65, 257, 2)][: 1 if quick else 2]:
        def mk(labels, ex, st):
            if b_ > 1:
                span = 1 + sum(abs(x) * (e - 1) for x, e in zip(st, ex))
                return Desc([L] + labels, [b_] + ex, [span + 5] + list(st))
            return Desc(labels, ex, list(st))
        ka = 1 if b_ == 1 else 2  # index of K in A (I1, K1) / B (K1, J1), after the batch mode
        kb = 0 if b_ == 1 else 1
        aff_a, aff_b, aff_c = [k_, 1], [1, k_], [j_, 1]       # A row, B col (K fastest), C row
        pa, pb, pc = [2, 2 * i_ + 1], [3, 3 * k_ + 2], [2, 2 * i_ + 3]
        for what, sa, sb, sc, ez in (("affine", aff_a, aff_b, aff_c, False),
                                     ("A packed", pa, aff_b, aff_c, False),
                                     ("both packed", pa, pb, aff_c, True),
                                     ("both packed, C scattered", pa, pb, pc, True)):
            A = mk([I1, K1], [i_, k_], sa)
            B = mk([K1, J1], [k_, j_], sb)
            Cd = mk([I1, J1], [i_, j_], sc)
            for k_slab, Lr in ((16, 16), (40, 48)):
                n += run_slab_case(lib, cuda, f"slabs {what} {i_}x{j_}x{k_} b{b_}", A, B, Cd,
                                   (ka, kb), k_slab, Lr, ab, rng, tiles=tiles, exact_zero=ez,
                                   verbose=verbose)
    return n


def suite_own(lib, cuda, rng, ab, quick, verbose, cc_major):
    """The own kernel (hw_own.cuh) on fully affine calls equals stage 1's CUTLASS
    GemmUniversal bit for bit (zero signs included) on every tile and layout pair: the probe
    of the epilogue's accumulator coordinates."""
    tiles = (0, 1, 2) if cc_major == 9 else (2,)
    n = 0
    for (i_, j_, k_, b_) in ((64, 64, 16, 1), (129, 65, 33, 1), (200, 136, 333, 3)):
        for la in "rc":
            for lb in "rc":
                for lc in "rc":
                    A, B, Cd = gemm_case(i_, j_, k_, b_, la, lb, lc, batch=b_ > 1)
                    n += run_case(lib, cuda, f"own {i_}x{j_}x{k_} b{b_} A{la} B{lb} C{lc}", A, B,
                                  Cd, ab, rng, tiles=tiles, own=True, verbose=verbose)
    # the element-wise epilogue store (the paired 16-byte store off: the timing knob)
    lib.lib.imd_test_set_hw_own_vec2(0)
    try:
        A, B, Cd = gemm_case(129, 65, 33, 1, "r", "r", "r", batch=False)
        n += run_case(lib, cuda, "own 129x65x33 element-wise C stores", A, B, Cd, ab, rng,
                      tiles=tiles, own=True, verbose=verbose)
    finally:
        lib.lib.imd_test_set_hw_own_vec2(1)
    return n


def suite_k8(lib, cuda, rng, ab, quick, verbose, cc_major):
    """Step 5 (§6i.7): the m16n8k8 loop (hw_k8.cuh: the own kernel's sm_90 128x128 and 64x128
    tiles) equals stage 1's CUTLASS kernel bit for bit, zero signs included, at every edge: rows
    and columns past the tile, k mod 16 and k < 16, odd leading dimensions (8-byte copies), every
    layout pair, batches; and with the loop switched off (hook) the m16n8k4 own kernel. sm_8x: none."""
    if cc_major != 9:
        return 0
    n = 0
    shapes = [(128, 128, 16, 1, 0), (129, 127, 17, 1, 1), (65, 300, 7, 2, 0), (300, 65, 250, 3, 1),
              (1, 1, 3, 1, 0), (250, 130, 1000, 1, 2)]  # HWGEMM needs k >= 2
    for (i_, j_, k_, b_, gap) in shapes:
        for la in "rc":
            for lb in "rc":
                lc = "c" if (la, lb) == ("c", "c") else "r"
                A, B, Cd = gemm_case(i_, j_, k_, b_, la, lb, lc, batch=b_ > 1, gap=gap)
                n += run_case(lib, cuda, f"k8 {i_}x{j_}x{k_} b{b_} gap{gap} A{la} B{lb} C{lc}", A, B,
                              Cd, ab, rng, tiles=(0, 1), own=True, verbose=verbose)
                if lc == "r":  # 128x64 and 32x64 (tiles 3, 4): stage 1 has no such tile, so against DIRECT
                    n += run_case(lib, cuda, f"k8 own tiles {i_}x{j_}x{k_} b{b_} gap{gap} A{la} B{lb}", A, B, Cd, ab, rng,
                                  tiles=(3, 4), verbose=verbose)
    # K past every special first and last step of the main loop, full tiles and edge tiles
    for k_ in (48, 64, 80, 96, 112, 128, 145, 240):
        for (la, lb) in ("rr", "rc", "cr", "cc"):
            A, B, Cd = gemm_case(130, 258, k_, 1, la, lb, "r", gap=k_ % 2)
            n += run_case(lib, cuda, f"k8 130x258x{k_} A{la} B{lb}", A, B, Cd, ab[:2], rng, tiles=(0, 1),
                          own=True, verbose=verbose)
            n += run_case(lib, cuda, f"k8 own tiles 130x258x{k_} A{la} B{lb}", A, B, Cd, ab[:2], rng, tiles=(3, 4),
                          verbose=verbose)
    # a plain C that starts 8 bytes off a 16-byte boundary: whole tiles must not write pairs of columns with one store
    for k_ in (16, 64):
        A, B, Cd = gemm_case(130, 258, k_, 1, "r", "c", "r")
        n += run_case(lib, cuda, f"k8 130x258x{k_} C off 16 bytes", A, B, Cd, ab, rng, tiles=(0, 1), own=True, c_shift=1, verbose=verbose)
        n += run_case(lib, cuda, f"k8 own tiles 130x258x{k_} C off 16 bytes", A, B, Cd, ab, rng, tiles=(3, 4), c_shift=1, verbose=verbose)
    # 32x64 goes by pairs of steps, four in its ring: one and two whole turns of it, the pairs after them, an odd number of
    # steps (half a pair at the end), row counts around the tile's
    for (i_, k_) in ((32, 224), (32, 288), (33, 304), (46, 333), (32, 352), (31, 416), (34, 464), (64, 1040), (45, 1040)):
        for (la, lb) in ("rr", "rc", "cr", "cc"):
            A, B, Cd = gemm_case(i_, 70, k_, 1, la, lb, "r", gap=i_ % 2)
            n += run_case(lib, cuda, f"k8 32x64 {i_}x70x{k_} A{la} B{lb}", A, B, Cd, ab[:2], rng, tiles=(4,), verbose=verbose)
    for (la, lb) in ("rr", "rc", "cr", "cc"):  # odd rows and columns, even leading dimensions: 16-byte copies of partial tiles
        A, B, Cd = gemm_case(33, 69, 333, 1, la, lb, "r", gap=1)
        n += run_case(lib, cuda, f"k8 32x64 33x69x333 A{la} B{lb}", A, B, Cd, ab[:2], rng, tiles=(4,), verbose=verbose)
    for (la, lb) in ("rr", "rc", "cr", "cc"):  # 64x64: full tiles, many turns of its six ring buffers, 16-byte copies
        A, B, Cd = gemm_case(128, 130, 1040, 1, la, lb, "r")
        n += run_case(lib, cuda, f"k8 64x64 128x130x1040 A{la} B{lb}", A, B, Cd, ab[:2], rng, tiles=(2,), verbose=verbose)
        if plan_route(lib, A, B, Cd, 2) != 1:
            raise Fail("k8 64x64: k 1040 does not run the own kernel")
    # two batch modes that do not fuse, both operands in place: their offsets come from tables. All offsets even
    # (16-byte copies), and one mode with an odd stride (8-byte copies: a 16-byte copy would be misaligned)
    I1, J1, K1, L1, L2 = 1, 2, 3, 4, 5
    for odd in (0, 1):
        i_, j_, k_ = 130, 140, 100
        s2 = k_ * i_ + odd
        A = Desc([I1, K1, L1, L2], [i_, k_, 3, 2], [k_, 1, 2 * s2, s2])
        B = Desc([K1, J1, L1, L2], [k_, j_, 3, 2], strides([k_, j_, 3, 2], [0, 1, 2, 3]))
        Cd = Desc([I1, J1, L1, L2], [i_, j_, 3, 2], strides([i_, j_, 3, 2], [1, 0, 2, 3]))
        n += run_case(lib, cuda, f"k8 batch tables, {'odd' if odd else 'even'} offsets", A, B, Cd, ab, rng,
                      affine=False, tiles=(0, 1, 3, 4), verbose=verbose)
    lib.lib.imd_test_set_hw_k8(0)
    try:
        A, B, Cd = gemm_case(129, 127, 17, 2, "r", "c", "r", batch=True)
        n += run_case(lib, cuda, "k8 off: own m16n8k4 129x127x17 b2", A, B, Cd, ab, rng,
                      tiles=(0, 1), own=True, verbose=verbose)
        A, B, Cd = gemm_case(130, 127, 600, 1, "r", "c", "r")
        n += run_case(lib, cuda, "k8 off: a 32x64 plan runs 64x64", A, B, Cd, ab[:2], rng, tiles=(4,), verbose=verbose)
    finally:
        lib.lib.imd_test_set_hw_k8(1)
    return n


def plan_route(lib, A, B, Cd, tile):
    """Whether a HWGEMM plan for (A, B, C) on this tile (-1: the rule) runs through the own kernel."""
    lib.lib.imd_test_set_hw_tile(tile)
    st, ph = lib.plan_create(A.t, B.t, Cd.t, 14, mode=HWGEMM)
    lib.lib.imd_test_set_hw_tile(-1)
    if st != "SUCCESS":
        raise Fail(f"route: HWGEMM plan {st}")
    r = C.c_int32(-9)
    assert lib.lib.imd_test_plan_hw_route(ph, C.byref(r)) == 0
    lib.plan_destroy(ph)
    return r.value


def suite_route(lib, cuda, rng, ab, quick, verbose, cc_major):
    """Step 2 (§6i.7 routing, hook imd_test_set_hw_route): fully affine plans with row-major C on
    every tile and k >= kmin run through the own kernel (k8 on sm_90). Which plans
    route: by default k >= 16 on 128x128 and k >= 1024 on 64x128 and 64x64 (hw_rules.hpp; set_hw_route(-1) restores it, -2
    turns routing off), never with k < kmin or outside compute capability 9.x. A column-major C routes too: the lowering swaps A and B when C's fastest index is one of
    A's, so the GEMM's own C is row-major (index_map.cpp; only an empty I or J leaves it column-
    major). The routed calls are bit-identical to DIRECT (every layout of A, B and C, narrow
    columns, batches, alpha = 0 included), and with --shim launch the plan's count."""
    n = 0
    sm90 = 1 if cc_major == 9 else 0
    for (tile, k_, want) in ((0, 15, 0), (0, 16, sm90), (1, 1023, 0), (1, 1024, sm90),
                             (2, 1023, 0), (2, 1024, sm90)):
        A, B, Cd = gemm_case(300, 260, k_, 1, "r", "c", "r")
        if plan_route(lib, A, B, Cd, tile) != want:
            raise Fail(f"route: tile {tile} k {k_} at the default limit: {1 - want}, want {want}")
    lib.lib.imd_test_set_hw_route(-2)
    try:
        A, B, Cd = gemm_case(300, 260, 1024, 1, "r", "c", "r")
        if plan_route(lib, A, B, Cd, 0) != 0:
            raise Fail("route: k 1024 routes with routing off (-2)")
    finally:
        lib.lib.imd_test_set_hw_route(-1)
    lib.lib.imd_test_set_hw_route(0)
    try:
        for (la, lb, lc, tile, want) in (("r", "c", "r", 0, sm90), ("c", "r", "r", 1, sm90),
                                         ("r", "r", "c", 0, sm90), ("r", "c", "r", 2, sm90)):
            A, B, Cd = gemm_case(300, 260, 64, 1, la, lb, lc)
            got = plan_route(lib, A, B, Cd, tile)
            if got != want:
                raise Fail(f"route A{la} B{lb} C{lc} tile {tile}: {got}, want {want}")
        lib.lib.imd_test_set_hw_route(65)
        A, B, Cd = gemm_case(300, 260, 64, 1, "r", "c", "r")
        if plan_route(lib, A, B, Cd, 0) != 0:
            raise Fail("route: k 64 < kmin 65 routes")
        lib.lib.imd_test_set_hw_route(0)
        tiles = (0, 1, 2) if cc_major == 9 else (2,)
        shapes = [(129, 127, 17, 1, 0), (300, 260, 250, 3, 1), (65, 700, 64, 2, 0)]
        for (i_, j_, k_, b_, gap) in shapes[: 2 if quick else 3]:
            for la in "rc":
                for lb in "rc":
                    for lc in "rc":
                        A, B, Cd = gemm_case(i_, j_, k_, b_, la, lb, lc, batch=b_ > 1, gap=gap)
                        n += run_case(lib, cuda, f"route {i_}x{j_}x{k_} b{b_} A{la} B{lb} C{lc}", A, B,
                                      Cd, ab, rng, tiles=tiles, verbose=verbose)
        # narrow last columns on a routed plan (the hook: whenever possible)
        lib.lib.imd_test_set_hw_narrow(1 if cc_major == 9 else 2)
        try:
            A, B, Cd = gemm_case(260, 700, 33, 2, "r", "c", "r", batch=True)
            n += run_case(lib, cuda, "route narrow 260x700x33 b2", A, B, Cd, ab, rng, tiles=tiles,
                          verbose=verbose)
        finally:
            lib.lib.imd_test_set_hw_narrow(-1)
    finally:
        lib.lib.imd_test_set_hw_route(-1)
    return n


def suite_resident(lib, cuda, rng, ab, quick, verbose, cc_major):
    """IMD_VEC_RESIDENT: the offset tables live in the plan, not in the workspace. One call per
    reason to need them (packed A, scattered C: workspace 0, several batch modes) and a fully
    affine call, which has none."""
    I1, J1, K1, L = 1, 2, 3, 6
    tiles = (0, 1, 2, 4) if cc_major == 9 else (2,)
    kw = dict(vec=hz.VEC_RESIDENT, tiles=tiles, verbose=verbose)
    A0, B0, C0 = (Desc([I1, K1], [70, 33], [33, 1]), Desc([K1, J1], [33, 41], [41, 1]),
                  Desc([I1, J1], [70, 41], [41, 1]))
    Ap = Desc([I1, K1], [70, 33], [2, 141])
    Cs = Desc([I1, J1], [70, 41], [2, 143])
    n = run_case(lib, cuda, "resident: A packed", Ap, B0, C0, ab, rng, affine=False, **kw)
    n += run_case(lib, cuda, "resident: C scattered", A0, B0, Cs, ab, rng, affine=False, **kw)
    A = Desc([L, L + 1, I1, K1], [2, 3, 4, 5], strides([2, 3, 4, 5], [3, 2, 1, 0], gap={0: 1}))
    B = Desc([L + 1, L, K1, J1], [3, 2, 5, 6], strides([3, 2, 5, 6], [3, 2, 0, 1]))
    Cd = Desc([L, L + 1, I1, J1], [2, 3, 4, 6], strides([2, 3, 4, 6], [3, 2, 1, 0]))
    n += run_case(lib, cuda, "resident: multi-mode batch", A, B, Cd, ab, rng, affine=False, **kw)
    n += run_case(lib, cuda, "resident: fully affine", A0, B0, C0, ab, rng, **kw)
    return n


def suite_order(lib, cuda, rng, ab, quick, verbose, cc_major):
    """The tile order (§6i.7, hw_order.cuh): every number of column tiles from 1 to 17 (strips of
    1, 2, 4 and 8, with and without padding), both routes (A packed: the own kernel), beta != 0: a
    tile computed twice, or never, is wrong. C column-major runs as C^T: the row tiles are in strips."""
    I1, J1, K1 = 1, 2, 3
    n = 0
    for w, tiles in (((64, (2,)), (128, (0, 1))) if cc_major == 9 else ((64, (2,)),)):
        for t in range(1, 18):
            i_, j_, k_ = 2 * w + 5, t * w - (t % 3), 3
            kw = dict(tiles=tiles, verbose=verbose)
            for lc in "rc":
                A, B, Cd = gemm_case(*((i_, j_) if lc == "r" else (j_, i_)), k_, 1, "r", "r", lc)
                n += run_case(lib, cuda, f"order {t} x {w} C{lc}", A, B, Cd, [(3.0, -2.0)], rng, **kw)
            A = Desc([I1, K1], [i_, k_], [2, 2 * i_ + 1])
            B = Desc([K1, J1], [k_, j_], [j_, 1])
            Cd = Desc([I1, J1], [i_, j_], [j_, 1])
            n += run_case(lib, cuda, f"order {t} x {w} own", A, B, Cd, [(3.0, -2.0)], rng,
                          affine=False, **kw)
    return n


def suite_chunks(lib, cuda, rng, ab, quick, verbose, cc_major):
    """Batches beyond one grid.z (65535) and columns beyond one grid.y chunk (65535 * 64), the
    latter also through the own kernel on every tile: 65535 * 64 is not a multiple of 128, so a
    128-wide tile straddles the chunk border and must store only its own chunk's columns (with
    beta != 0 a column stored twice is wrong)."""
    tiles = (0, 1, 2) if cc_major == 9 else (2,)
    n = 0
    A, B, Cd = gemm_case(2, 3, 5, 70000, "r", "r", "r", batch=True)
    n += run_case(lib, cuda, "70000 batches", A, B, Cd, [(1.0, 0.0), (3.0, -2.0)], rng,
                  verbose=verbose)
    if cc_major == 9:  # the k8 loop, whose second launch starts at batch 65535
        A, B, Cd = gemm_case(2, 3, 16, 70000, "r", "r", "r", batch=True)
        n += run_case(lib, cuda, "70000 batches, 128x64", A, B, Cd, [(1.0, 0.0), (3.0, -2.0)], rng, tiles=(3,), verbose=verbose)
    if not quick:
        # DIRECT's scatter vectors are 67 MB here, just over harness.plan_create's 64 MiB guard
        saved, lib.MAX_PLAN_VEC = lib.MAX_PLAN_VEC, 128 << 20
        try:
            A, B, Cd = gemm_case(1, 65535 * 64 + 100, 2, 1, "r", "r", "r")
            n += run_case(lib, cuda, "4.19M columns", A, B, Cd, [(1.0, 1.0)], rng,
                          verbose=verbose)
            n += run_case(lib, cuda, "4.19M columns, own kernel", A, B, Cd, [(3.0, -2.0)], rng,
                          tiles=tiles, own=True, verbose=verbose)
        finally:
            lib.MAX_PLAN_VEC = saved
    return n


def suite_tiles(lib, cuda, rng, ab, quick, verbose, cc_major):
    """Every tile the device has (compute capability 9.x: three; any other: 64x64) is bit-identical."""
    tiles = (0, 1, 2) if cc_major == 9 else (2,)
    n = 0
    # The plan's own tile (src/api.cpp): 2048^2 is 256 tiles of 128x128, enough for 128x128 on any
    # SM count up to 512, but only compute capability 9.x has that tile (on sm_120 the Sm90 kernels
    # failed to launch, PR #100). Then the call runs with it.
    # For k = 16 to 64 it takes 128x64 instead, and from k = 16 on both run on the own kernel (hw_rules.hpp).
    for k_, own_tile, routed in ((15, 0, 0), (16, 3, 1), (64, 3, 1), (65, 0, 1)):
        A, B, Cd = gemm_case(2048, 2048, k_, 1, "r", "r", "r")
        st, ph = lib.plan_create(A.t, B.t, Cd.t, 14, mode=HWGEMM)
        if st != "SUCCESS":
            raise Fail(f"plan tile: HWGEMM plan {st}")
        got, want = plan_tile(lib, ph), own_tile if cc_major == 9 else 2
        lib.plan_destroy(ph)
        if got != want:
            raise Fail(f"plan tile of 2048 x 2048 x {k_} on compute capability {cc_major}: {got}, want {want}")
        if (got := plan_route(lib, A, B, Cd, -1)) != (routed if cc_major == 9 else 0):
            raise Fail(f"2048 x 2048 x {k_} on compute capability {cc_major}: route {got}")
        n += run_case(lib, cuda, f"2048x2048x{k_}, the plan's own tile", A, B, Cd, ab[:2], rng, verbose=verbose)
    # a C of few tiles: 32x64 from k = 256, on the own kernel (hw_rules.hpp hw_fits_32x64)
    for k_, own_tile in ((255, 2), (256, 4)):
        A, B, Cd = gemm_case(256, 250, k_, 1, "r", "c", "r")
        n += run_case(lib, cuda, f"256x250x{k_}, the plan's own tile", A, B, Cd, ab[:1], rng, verbose=verbose)
        if NARROW_SEEN[-1][1] != (own_tile if cc_major == 9 else 2):
            raise Fail(f"256 x 250 x {k_} on compute capability {cc_major}: tile {NARROW_SEEN[-1][1]}")
        if plan_route(lib, A, B, Cd, -1) != (1 if cc_major == 9 and own_tile == 4 else 0):
            raise Fail(f"256 x 250 x {k_} on compute capability {cc_major}: route")
    # C 64 columns wide and long: 128x64 (issue 75), on the own kernel whatever k is
    A, B, Cd = gemm_case(65536, 64, 40, 1, "r", "c", "r")
    if (got := plan_route(lib, A, B, Cd, -1)) != (1 if cc_major == 9 else 0):
        raise Fail(f"65536 x 64 on compute capability {cc_major}: route {got}")
    n += run_case(lib, cuda, "65536x64x40, the plan's own tile", A, B, Cd, ab[:1], rng, verbose=verbose)
    if NARROW_SEEN[-1][1] != (3 if cc_major == 9 else 2):
        raise Fail(f"65536 x 64 on compute capability {cc_major}: tile {NARROW_SEEN[-1][1]}")
    for shape in ((130, 260, 77, 2), (300, 129, 1000, 1)):
        A, B, Cd = gemm_case(*shape, "c", "r", "r", batch=shape[3] > 1)
        n += run_case(lib, cuda, f"tiles {shape}", A, B, Cd, ab, rng, tiles=tiles, verbose=verbose)
    return n


def suite_narrow(lib, cuda, rng, ab, quick, verbose, cc_major):
    """§6i.7 the narrow last columns: with a 128-wide tile and n mod 128 in 1..64 the last
    columns run as a second launch of 64x64 tiles (hook: whenever possible). Against DIRECT,
    C filled with NaN for beta = 0 (a column neither launch writes stays NaN); both C layouts
    (column-major C: the GEMM's n is C's rows), batches, the own kernel against stage 1,
    stage 2 (packed A, scattered C) and K slabs. sm_8x (64x64 only): the hook's mode 2 splits that tile
    too, so the offsets run on every card; the rule never splits there."""
    I1, J1, K1, L = 1, 2, 3, 6
    tiles = (0, 1) if cc_major == 9 else (2,)
    n, first = 0, len(NARROW_SEEN)
    abn = [(1.0, 0.0), (3.0, -2.0), (0.0, 0.5)]
    # 1: whenever possible (sm_90: tiles 128x128, 64x128); 2: also a 64-wide tile, so that the
    # split's offsets run on every card (sm_8x: 64x64, then 64x64)
    lib.lib.imd_test_set_hw_narrow(1 if cc_major == 9 else 2)
    try:
        # (i, j, k, b, C layout): the GEMM's n is j for a row-major C, i for a column-major one
        for (i_, j_, k_, b_, lc) in ((130, 129, 77, 1, "r"), (100, 192, 50, 2, "r"),
                                    (128, 700, 64, 3, "r"), (60, 800, 33, 2, "r"),
                                    (700, 130, 40, 2, "c"), (65, 140, 300, 1, "r")):
            for la, lb in (("r", "c"), ("c", "r")):
                A, B, Cd = gemm_case(i_, j_, k_, b_, la, lb, lc, batch=b_ > 1)
                nm = f"narrow {i_}x{j_}x{k_} b{b_} A{la} B{lb} C{lc}"
                n += run_case(lib, cuda, nm, A, B, Cd, abn, rng, tiles=tiles, c_fill_nan=True,
                              verbose=verbose)
                n += run_case(lib, cuda, nm + " own", A, B, Cd, abn, rng, tiles=tiles, own=True,
                              verbose=verbose)
        # stage 2: A packed, C scattered (the own kernel's column range and paired stores)
        for (i_, j_, k_) in ((136, 190, 17), (160, 140, 40)):  # both sides split: the lowering may swap
            A = Desc([I1, K1], [i_, k_], [2, 2 * i_ + 1])
            B = Desc([K1, J1], [k_, j_], [j_, 1])
            for what, sc in (("C row", [j_, 1]), ("C scattered", [2, 2 * i_ + 3])):
                Cd = Desc([I1, J1], [i_, j_], sc)
                n += run_case(lib, cuda, f"narrow stage 2 A packed {what} {i_}x{j_}x{k_}", A, B,
                              Cd, abn, rng, affine=False, tiles=tiles, c_fill_nan=True,
                              verbose=verbose)
        # K slabs on both paths
        A, B = Desc([I1, K1], [70, 100], [100, 1]), Desc([K1, J1], [100, 150], [1, 100])
        Cd = Desc([I1, J1], [70, 150], [150, 1])
        n += run_slab_case(lib, cuda, "narrow slabs affine 70x150x100", A, B, Cd, (1, 0), 40, 48,
                           ab, rng, tiles=tiles, verbose=verbose)
        A = Desc([I1, K1], [70, 100], [2, 141])
        n += run_slab_case(lib, cuda, "narrow slabs A packed 70x150x100", A, B, Cd, (1, 0), 40, 48,
                           ab, rng, tiles=tiles, verbose=verbose)
    finally:
        lib.lib.imd_test_set_hw_narrow(-1)
    seen = NARROW_SEEN[first:]
    split = [x for x in seen if x[2] > 0]
    if len(split) != len(seen):
        raise Fail(f"{len(seen) - len(split)} plans did not split: {[x for x in seen if x[2] == 0][:3]}")
    # the last column of tiles on 32x64 (hook 4): on every tile, tables, beta, odd sizes, slabs and k below and above 64x64's limit
    if cc_major == 9:
        first = len(NARROW_SEEN)
        lib.lib.imd_test_set_hw_narrow(4)
        try:
            for (i_, j_, k_, b_) in ((130, 300, 77, 1), (97, 257, 333, 2), (160, 256, 1024, 1), (33, 385, 1040, 1)):
                for la, lb in (("r", "c"), ("c", "r"), ("r", "r"), ("c", "c")):
                    A, B, Cd = gemm_case(i_, j_, k_, b_, la, lb, "r", batch=b_ > 1)
                    n += run_case(lib, cuda, f"last column {i_}x{j_}x{k_} b{b_} A{la} B{lb}", A, B, Cd, abn[:1], rng, tiles=(0, 1, 2, 3),
                                  c_fill_nan=True, specials=True, verbose=verbose)
                    n += run_case(lib, cuda, f"last column {i_}x{j_}x{k_} b{b_} A{la} B{lb} beta", A, B, Cd, abn[1:], rng,
                                  tiles=(0, 1, 2, 3), verbose=verbose)
                    n += run_case(lib, cuda, f"last column {i_}x{j_}x{k_} b{b_} A{la} B{lb} own", A, B, Cd, abn[:2], rng, tiles=(0, 1, 2),
                                  own=True, verbose=verbose)
            A, B = Desc([I1, K1], [136, 80], [2, 2 * 136 + 1]), Desc([K1, J1], [80, 390], [390, 1])
            for what, sc in (("C row", [390, 1]), ("C scattered", [2, 2 * 136 + 3])):
                Cd = Desc([I1, J1], [136, 390], sc)
                n += run_case(lib, cuda, f"last column, A packed, {what}", A, B, Cd, abn[:1], rng, affine=False, tiles=(0, 1, 2, 3),
                              c_fill_nan=True, verbose=verbose)
                n += run_case(lib, cuda, f"last column, A packed, {what}, beta", A, B, Cd, abn[1:], rng, affine=False,
                              tiles=(0, 1, 2, 3), verbose=verbose)
            A, B, Cd = Desc([I1, K1], [70, 100], [2, 141]), Desc([K1, J1], [100, 390], [1, 100]), Desc([I1, J1], [70, 390], [390, 1])
            n += run_slab_case(lib, cuda, "last column, slabs", A, B, Cd, (1, 0), 40, 48, ab, rng, tiles=(0, 1, 2, 3), verbose=verbose)
        finally:
            lib.lib.imd_test_set_hw_narrow(-1)
        if any(x[2] == 0 for x in NARROW_SEEN[first:]):
            raise Fail(f"last column: a plan did not split: {[x for x in NARROW_SEEN[first:] if x[2] == 0][:3]}")
        # the rule: 1536 x 1536 is one round of 128x128 and 128 columns of 32x64 on 132 SMs, from k = 1024 on;
        # another SM count may choose otherwise, with the same bits
        sms = cuda.device_attr(16)  # cudaDevAttrMultiProcessorCount
        A, B, Cd = gemm_case(1536, 1536, 1024, 1, "r", "c", "r")
        n += run_case(lib, cuda, "last round 1536x1536x1024", A, B, Cd, abn[:2], rng, verbose=verbose)
        if sms == 132 and NARROW_SEEN[-1][1:3] != (0, 128):
            raise Fail(f"last round: {NARROW_SEEN[-1]}")
        lib.lib.imd_test_set_hw_narrow(3)
        try:
            n += run_case(lib, cuda, "last round 1536x1536x1024, not split", A, B, Cd, abn[:1], rng, verbose=verbose)
        finally:
            lib.lib.imd_test_set_hw_narrow(-1)
        if sms == 132 and NARROW_SEEN[-1][1:3] != (1, 0):
            raise Fail(f"last round, hook 3: {NARROW_SEEN[-1]}")
        # a rest of 320 columns on 64x64: whole tiles of the k8 loop at a column offset, plain and with alpha and beta
        A, B, Cd = gemm_case(1600, 1600, 1024, 1, "r", "c", "r")
        n += run_case(lib, cuda, "last round 1600x1600x1024", A, B, Cd, abn[:2], rng, verbose=verbose)
        if sms == 132 and NARROW_SEEN[-1][1:] != (0, 320, 2):
            raise Fail(f"last round, rest on 64x64: {NARROW_SEEN[-1]}")
        # slabs of 512 are too short to split, whatever k is (the plan only, no run)
        A, B, Cd = gemm_case(1536, 1536, 2048, 1, "r", "c", "r")
        for slab, want in ((0, 128), (512, 0)):
            st, plan = lib.plan_create(A.t, B.t, Cd.t, 14, mode=HWGEMM, k_slab=slab)
            if st != "SUCCESS":
                raise Fail(f"last round, k_slab {slab}: plan {st}")
            got = plan_narrow(lib, plan)
            lib.plan_destroy(plan)
            if sms == 132 and got != want:
                raise Fail(f"last round, k_slab {slab}: {got} narrow columns, want {want}")
    # the rule (hook -1) never splits where the only tile is 64 wide
    A, B, Cd = gemm_case(128, 700, 64, 3, "r", "c", "r", batch=True)
    n += run_case(lib, cuda, "narrow rule 128x700x64 b3", A, B, Cd, abn[:1], rng, verbose=verbose)
    if cc_major != 9 and NARROW_SEEN[-1][2] != 0:
        raise Fail(f"the rule split on a 64x64-only device: {NARROW_SEEN[-1]}")
    return n


def suite_staged(lib, cuda, rng, ab, quick, verbose, cc_major):
    """§6i.2 staged C: C's fastest index a batch; the GEMM writes groups of G batches into PC,
    the copy stores them into C (hook: G = 4 or 3 whenever C's fastest index is a batch index, so
    small calls stage, with a partial last group). Against DIRECT, bit for bit, C filled with NaN
    for beta = 0; one and two batch modes (scattered batches: c_bat), packs, the narrow last
    columns, K slabs (the copy with the slab's beta). Then the rule (hook off): a small call stays
    direct."""
    I1, J1, K1, L1, L2 = 1, 2, 3, 6, 7
    tiles = (0, 2, 3) if cc_major == 9 else (2,)  # 128x64: the rule's tile for k = 16 to 64
    n, first = 0, len(STAGE_SEEN)
    abn = [(1.0, 0.0), (3.0, -2.0), (-1.5, 1.0)]

    def call(i_, j_, k_, b_, a_order, c_order=(2, 1, 0)):
        """A (i, k, l), B (k, j, l), C (i, j, l): order lists, first fastest."""
        A = Desc([I1, K1, L1], [i_, k_, b_], strides([i_, k_, b_], list(a_order)))
        B = Desc([K1, J1, L1], [k_, j_, b_], strides([k_, j_, b_], [0, 1, 2]))
        Cd = Desc([I1, J1, L1], [i_, j_, b_], strides([i_, j_, b_], list(c_order)))
        return A, B, Cd

    lib.lib.imd_test_set_hw_stage(4)
    try:
        for (i_, j_, k_, b_) in ((70, 90, 33, 10), (129, 65, 50, 9), (8, 200, 17, 4), (128, 128, 16, 9)):
            for ao in ((1, 0, 2), (0, 1, 2)):
                A, B, Cd = call(i_, j_, k_, b_, ao)
                n += run_case(lib, cuda, f"staged {i_}x{j_}x{k_} b{b_} A{ao}", A, B, Cd, abn, rng,
                              affine=False, tiles=tiles, c_fill_nan=True, specials=True,
                              verbose=verbose)
        # A packed (its batch between its rows: not one affine run)
        A = Desc([I1, K1, L1], [60, 40, 7], strides([60, 40, 7], [0, 2, 1]))
        _, B, Cd = call(60, 75, 40, 7, (1, 0, 2))
        n += run_case(lib, cuda, "staged A packed 60x75x40 b7", A, B, Cd, abn, rng, affine=False,
                      tiles=tiles, c_fill_nan=True, verbose=verbose)
        # two batch modes that do not fuse: C l1 fastest, then j, l2, i (c_bat scatters the batches)
        e = [50, 70, 30, 5, 3]  # i j k l1 l2
        A = Desc([I1, K1, L2, L1], [50, 30, 3, 5], strides([50, 30, 3, 5], [1, 0, 2, 3]))
        B = Desc([K1, J1, L1, L2], [30, 70, 5, 3], strides([30, 70, 5, 3], [0, 1, 2, 3]))
        Cd = Desc([I1, J1, L1, L2], [50, 70, 5, 3], strides([50, 70, 5, 3], [2, 1, 3, 0]))
        n += run_case(lib, cuda, "staged two batch modes 50x70x30 b5x3", A, B, Cd, abn, rng,
                      affine=False, tiles=tiles, c_fill_nan=True, verbose=verbose)
        # with the narrow last columns (both side remainders, so the split happens after a swap too)
        lib.lib.imd_test_set_hw_narrow(1 if cc_major == 9 else 2)
        lib.lib.imd_test_set_hw_stage(3)
        try:
            A, B, Cd = call(140, 136, 20, 7, (1, 0, 2))
            n += run_case(lib, cuda, "staged narrow 140x136x20 b7", A, B, Cd, abn, rng,
                          affine=False, tiles=tiles, c_fill_nan=True, verbose=verbose)
        finally:
            lib.lib.imd_test_set_hw_narrow(-1)
        # copy v2: groups of batches x row blocks (rows not a multiple of the tile height, a
        # partial last block), 16-batch lanes partly filled, odd n (the copy's scalar loads)
        for (i_, j_, k_, b_, g_, r_) in ((200, 90, 33, 20, 16, 64), (150, 77, 40, 21, 16, 100),
                                         (130, 64, 20, 5, 5, 128), (90, 33, 17, 40, 32, 37)):
            lib.lib.imd_test_set_hw_stage(g_)
            lib.lib.imd_test_set_hw_stage_rows(r_)
            A, B, Cd = call(i_, j_, k_, b_, (1, 0, 2))
            n += run_case(lib, cuda, f"staged rows {i_}x{j_}x{k_} b{b_} G{g_} R{r_}", A, B, Cd, abn,
                          rng, affine=False, tiles=tiles, c_fill_nan=True, verbose=verbose)
        lib.lib.imd_test_set_hw_stage_rows(-1)
        lib.lib.imd_test_set_hw_stage(4)
        # K slabs: per slab every group's GEMM and copy, the copy with the slab's beta
        A, B, Cd = call(40, 60, 100, 8, (1, 0, 2))
        n += run_slab_case(lib, cuda, "staged slabs 40x60x100 b8", A, B, Cd, (1, 0), 40, 48, ab,
                           rng, tiles=tiles, verbose=verbose)
        lib.lib.imd_test_set_hw_stage_rows(64)
        n += run_slab_case(lib, cuda, "staged slabs rows 40x60x100 b8 R64", A, B, Cd, (1, 0), 40, 48, ab,
                           rng, tiles=tiles, verbose=verbose)
    finally:
        lib.lib.imd_test_set_hw_stage(-1)
        lib.lib.imd_test_set_hw_stage_rows(-1)
    seen = STAGE_SEEN[first:]
    direct = [x for x in seen if x[1] <= 0]
    if direct:
        raise Fail(f"{len(direct)} of {len(seen)} plans did not stage: {direct[:3]}")
    if not any(x[1] == 3 for x in seen) or not any(x[1] == 32 for x in seen):
        raise Fail("no plan with 3 or with 32 batches per group")
    # the rule: 16 x 64^2 is far below the copy's fixed cost (DESIGN §6i.2)
    A, B, Cd = call(64, 64, 64, 16, (1, 0, 2))
    n += run_case(lib, cuda, "staged rule 64x64x64 b16", A, B, Cd, abn[:1], rng, affine=False,
                  verbose=verbose)
    if STAGE_SEEN[-1][1] != 0:
        raise Fail(f"the rule staged a small call: {STAGE_SEEN[-1]}")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lib", default=hz.default_lib())
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=75)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--shim", help="tests/alloc_shim.c library, already in LD_PRELOAD: every HWGEMM "
                    "call's kernel launches must equal the plan's count")
    args = ap.parse_args()
    lib = hz.Library(args.lib)
    if args.shim:
        lib.load_alloc_shim(args.shim)
    setup_hooks(lib)
    cuda = hz.Cuda()
    cc = device_cc(cuda)
    rng = random.Random(args.seed)
    ab = AB_QUICK if args.quick else AB_FULL
    total, failed = 0, []
    suites = [("layouts", suite_layouts), ("values", suite_values), ("tensor", suite_tensor),
              ("chunks", lambda *a: suite_chunks(*a, cc_major=cc)),
              ("order", lambda *a: suite_order(*a, cc_major=cc)),
              ("tiles", lambda *a: suite_tiles(*a, cc_major=cc)),
              ("narrow", lambda *a: suite_narrow(*a, cc_major=cc)),
              ("staged", lambda *a: suite_staged(*a, cc_major=cc)),
              ("own", lambda *a: suite_own(*a, cc_major=cc)),
              ("k8", lambda *a: suite_k8(*a, cc_major=cc)),
              ("route", lambda *a: suite_route(*a, cc_major=cc)),
              ("stage2", lambda *a: suite_stage2(*a, cc_major=cc)),
              ("orders", lambda *a: suite_orders(*a, cc_major=cc)),
              ("batches", lambda *a: suite_batches(*a, cc_major=cc)),
              ("resident", lambda *a: suite_resident(*a, cc_major=cc)),
              ("slabs", lambda *a: suite_slabs(*a, cc_major=cc))]
    for name, fn in suites:
        try:
            got = fn(lib, cuda, rng, ab, args.quick, args.verbose)
            total += got
            print(f"{name}: ok ({got} elements compared)")
        except Fail as e:
            failed.append(name)
            print(f"{name}: FAIL {e}")
    print(f"test_hwgemm: {'FAIL ' + ', '.join(failed) if failed else 'ok'} "
          f"(sm_{cc}x, {total} elements bit-identical to DIRECT up to the sign of zero; "
          f"{ZERO_SIGN['elements']} zero elements differ in sign)")
    if args.shim:
        print(f"launches: {LAUNCHES_SEEN[0]} HWGEMM calls launched the plan's kernel count")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
