#!/usr/bin/env python3
"""IMD_HWGEMM stage 2 workspace (DESIGN v1.21 §6i.2, issue #75): exact bytes, GPU-free.

    python3 tests/test_hw_workspace.py [--host-lib build/libimmerdink_host.so]

What this checks. When the hardware FP64 GEMM runs (mode HWGEMM, non-empty output, k >= 2),
the workspace holds only what that GEMM path needs (spec/IndexMap.tla HwCells):
  vec  the scatter vectors, 8 (2m + 2n + 2k + 3b) bytes, iff some operand is packed, C is
       stored through its vectors or the batch has several modes, and the vectors are not
       plan-resident (IMD_VEC_RESIDENT);
  PA   the FP64 pack of the GEMM's A, 8 b_A m k_hat bytes, iff A is not affine;
  PB   the FP64 pack of the GEMM's B, 8 b_B n k_hat bytes, iff B is not affine;
(b_A, b_B: the batches in which the operand differs; b unless it is shared by several)
with k_hat = k rounded up to 16 (HWGEMM's own K tile, not EMULATE's k_align), regions placed
in that order at 256-byte aligned offsets, and every EMULATE region absent. "Affine" is the
§6i.2 rule: each of the operand's two index groups is one fused mode (or empty), the strides
are >= 0 and one is exactly 1.

The expectations are written out by hand per case (the operand that is not affine is built
that way on purpose), not recomputed with the library's own logic. Only libimmerdink_host is
loaded (no CUDA).
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "python"))
from immerdink import host  # noqa: E402

ALIGN = 256
HWQ = 16


def up(x, q):
    return (x + q - 1) // q * q


def expect(m, n, k, b, vec, pa, pb, slab=None, ba=None, bb=None):
    """{region: (offset, bytes)} and total for the HWGEMM layout of a lowered m, n, k, b.
    slab: the K-slab length L (§6i.3): the packs hold one slab, ceil(L)_16 columns; the
    vectors still describe all of k."""
    kp = k if slab is None else min(slab, k)
    sizes = [("vec", 8 * (2 * m + 2 * n + 2 * k + 3 * b) if vec else 0),
             ("PA", 8 * (ba or b) * m * up(kp, HWQ) if pa else 0),
             ("PB", 8 * (bb or b) * n * up(kp, HWQ) if pb else 0)]
    regs, off = {}, 0
    for name, nb in sizes:
        if nb:
            regs[name] = (off, nb)
            off += up(nb, ALIGN)
    return regs, off


# (name, spec, extents, strides (sA, sB, sC) or None, packs of the CALLER's (A, B), C scattered
# or multi-mode batch (vectors needed), vec_mode)
CASES = [
    ("affine", "ik,jk->ij", dict(i=5, j=6, k=7), None, (False, False), False, "GENERATE"),
    ("affine_k16", "ik,jk->ij", dict(i=5, j=6, k=16), None, (False, False), False, "GENERATE"),
    # A (5 x 7) at i*2 + k*10: no unit stride -> packed
    ("pack_a", "ik,jk->ij", dict(i=5, j=6, k=7), ([2, 10], None, None), (True, False), True,
     "GENERATE"),
    ("pack_a_k16", "ik,jk->ij", dict(i=5, j=6, k=16), ([2, 10], None, None), (True, False), True,
     "GENERATE"),
    ("pack_a_k17", "ik,jk->ij", dict(i=5, j=6, k=17), ([2, 10], None, None), (True, False), True,
     "GENERATE"),
    ("pack_b", "ik,jk->ij", dict(i=9, j=4, k=33), (None, [3, 12], None), (False, True), True,
     "GENERATE"),
    ("pack_both", "ik,jk->ij", dict(i=5, j=6, k=7), ([2, 10], [2, 12], None), (True, True), True,
     "GENERATE"),
    # K split over two modes the lowering cannot fuse for A (k stride 1, l stride 9 != 4)
    ("pack_a_two_k", "ikl,jkl->ij", dict(i=3, j=4, k=4, l=2), ([20, 1, 9], None, None),
     (True, False), True, "GENERATE"),
    # C (5 x 6) at i*14 + j*2: scattered store, operands affine
    ("c_scatter", "ik,jk->ij", dict(i=5, j=6, k=7), (None, None, [14, 2]), (False, False), True,
     "GENERATE"),
    # batch modes b, c that do not fuse in A (b stride 67 != 3 * 20): per-lambda offsets
    ("multi_batch", "bcik,bcjk->bcij", dict(b=2, c=3, i=4, j=5, k=5), ([67, 20, 5, 1], None, None),
     (False, False), True, "GENERATE"),
    ("one_batch", "bik,bjk->bij", dict(b=6, i=4, j=5, k=5), None, (False, False), False,
     "GENERATE"),
    # C "ji" (i fastest): the lowering swaps roles, so the caller's packed A is the GEMM's B
    ("pack_a_swapped", "ik,jk->ji", dict(i=5, j=6, k=7), ([2, 10], None, None), (True, False),
     True, "GENERATE"),
    ("pack_b_swapped", "ik,jk->ji", dict(i=9, j=4, k=33), (None, [3, 12], None), (False, True),
     True, "GENERATE"),
    # Row orders (DESIGN §6i.2). Default strides: the last index is the fastest. A holds its rows as
    # (b, i, a), C as (i, b, a): A is contiguous in its own order, so it is read in place.
    ("order_rows", "kaib,jk->abij", dict(k=7, a=2, i=3, b=5, j=4), None, (False, False), True,
     "GENERATE"),
    # ... while n <= 8 k = 56; beyond, the rows of C move apart for too small a pack
    ("order_rows_56", "kaib,jk->abij", dict(k=7, a=2, i=3, b=5, j=56), None, (False, False), True,
     "GENERATE"),
    ("order_rows_57", "kaib,jk->abij", dict(k=7, a=2, i=3, b=5, j=57), None, (True, False), True,
     "GENERATE"),
    # both operands' free indices permuted in C: rows and columns reordered, nothing packed
    ("order_both", "kaib,kcjd->abicdj", dict(k=70, a=2, i=3, b=5, c=2, j=3, d=2), None,
     (False, False), True, "GENERATE"),
    # Columns. C's fastest index is a, so the GEMM's B is the caller's A (rows b fastest, then a): in
    # that order C's neighbours are p = 2 columns apart. Read in place while 5 m p <= 16 k, that is
    # 10 c <= 112; packed beyond.
    ("order_cols_11", "abk,ck->cba", dict(a=3, b=2, k=7, c=11), None, (False, False), True,
     "GENERATE"),
    ("order_cols_12", "abk,ck->cba", dict(a=3, b=2, k=7, c=12), None, (True, False), True,
     "GENERATE"),
    # p counts up to 8: b = 100, k = 7 gives 40 c <= 112, so c <= 2
    ("order_cols_p100", "abk,ck->cba", dict(a=3, b=100, k=7, c=2), None, (False, False), True,
     "GENERATE"),
    ("order_cols_p100_3", "abk,ck->cba", dict(a=3, b=100, k=7, c=3), None, (True, False), True,
     "GENERATE"),
    # d is the fastest index of both A and C (p = 1): in place for any m
    ("order_cols_p1", "abdk,ck->cbad", dict(a=3, b=2, d=4, k=7, c=500), None, (False, False), True,
     "GENERATE"),
    # no unit stride among C's columns (the batch index l is C's fastest): nothing to lose
    ("order_cols_batch", "lck,labk->cbal", dict(l=2, a=3, b=2, k=7, c=500), None, (False, False),
     True, "GENERATE"),
    # ring: K is split around free indices in both operands; no order of the rows helps
    ("order_ring", "kjbc,kiac->abij", dict(k=3, c=4, a=5, b=6, i=2, j=3), None, (True, True), True,
     "GENERATE"),
    ("pack_a_resident", "ik,jk->ij", dict(i=5, j=6, k=7), ([2, 10], None, None), (True, False),
     True, "RESIDENT"),
    ("scatter_resident", "ik,jk->ij", dict(i=5, j=6, k=7), (None, None, [14, 2]), (False, False),
     True, "RESIDENT"),
]

# Free indices as batches (host API 32, DESIGN §6i.2): (name, spec, extents, (b, m, n, k) of the
# GEMMs that run, vectors needed, b_A if the GEMM's A is packed, b_B if its B is). Default strides:
# the last index is the fastest.
BATCH_CASES = [
    # the operand ijk is a plain j x k matrix for each i: i becomes a batch, nothing is copied
    ("free_batch", "ijk,jr->irk", dict(i=3, j=45, k=64, r=64), (3, 64, 64, 45), False, 0, 0),
    # 5 columns of a 64-wide tile: the copy is cheaper
    ("free_small", "ijk,jr->irk", dict(i=3, j=45, k=5, r=7), (1, 7, 15, 45), True, 0, 1),
    # the batch would be C's fastest index: every store would write a single element
    ("free_c_fastest", "rj,ijk->kri", dict(r=64, i=3, j=45, k=64), (1, 64, 192, 45), True, 0, 1),
    # xay stays packed (K on both sides of a); one copy serves the three batches of j
    ("free_shared_pack", "xay,jxyi->aji", dict(x=8, y=8, a=64, i=64, j=3), (3, 64, 64, 64), True,
     1, 0),
    # ... and with an old batch index w one copy per w, not per (w, j)
    ("free_old_batch", "wxay,wjxyi->waji", dict(w=2, x=8, y=8, a=64, i=64, j=3), (6, 64, 64, 64),
     True, 2, 0),
    # both operands give up an index; two batch modes that do not fuse: vectors
    ("free_both", "aki,bkj->abij", dict(a=3, b=2, i=64, j=64, k=33), (6, 64, 64, 33), True, 0, 0),
    # bak would be in place in its own order, with C's neighbours 256 columns apart; as a batch, a
    # leaves both in order
    ("free_columns", "ik,bak->iab", dict(i=256, a=64, b=256, k=1536), (64, 256, 256, 1536), False, 0,
     0),
    # a call of (T): the pack of A is 0.5 % of one product of 37800 x 17640, so nothing becomes a batch
    ("one_product", "jbad,kicd->ijkabc", dict(i=42, j=42, k=14, a=30, b=30, c=30, d=1470), (1, 37800, 17640, 1470), True, 1, 0),
    # ... from k = 256 on
    ("one_product_k255", "jbad,kicd->ijkabc", dict(i=42, j=42, k=14, a=30, b=30, c=30, d=255), (420, 1260, 1260, 255), True, 0, 0),
    ("one_product_k256", "jbad,kicd->ijkabc", dict(i=42, j=42, k=14, a=30, b=30, c=30, d=256), (1, 37800, 17640, 256), True, 1, 0),
    # ... if each packed element takes part in at least 9600 multiply-adds (9600 and 9599 columns)
    ("one_product_9600", "jbad,kicd->ijkabc", dict(i=40, j=42, k=8, a=30, b=30, c=30, d=700), (1, 37800, 9600, 700), True, 1, 0),
    ("one_product_9599", "jbad,kicd->ijkabc", dict(i=331, j=42, k=1, a=30, b=30, c=29, d=700), (30, 1260, 9599, 700), True, 0, 0),
    # ... and the pack has at most 1/8 of C's elements: here A's pack has 1/50 and B's 1/6
    ("one_product_eighth", "kcad,jibd->ijkabc", dict(a=100, b=16, c=128, d=2048, i=100, j=8, k=8), (100, 12800, 1024, 2048), True, 0, 0),
    # ... and A is not read in its own row order, which moves C's rows apart: from n <= 8 k on (17640 columns, k = 2205)
    ("one_product_2204", "jbad,kicd->ijkabc", dict(i=42, j=42, k=14, a=30, b=30, c=30, d=2204), (1, 37800, 17640, 2204), True, 1, 0),
    ("one_product_2205", "jbad,kicd->ijkabc", dict(i=42, j=42, k=14, a=30, b=30, c=30, d=2205), (420, 1260, 1260, 2205), True, 0, 0),
    ("one_product_long_n", "jbad,kicd->ijkabc", dict(i=108, j=108, k=108, a=14, b=14, c=14, d=591), (1, 21168, 163296, 591), True, 1, 0),
    # the mirror form packs both operands
    ("one_product_both", "kcad,jibd->ijkabc", dict(i=42, j=42, k=42, a=30, b=30, c=30, d=1470), (1, 52920, 37800, 1470), True, 1, 1),
    # one operand's pack is cheap and the other's is not: no single product, so both give up an index as without the rule (deciding
    # per operand left one operand unpacked and in batches, with C's neighbours apart)
    ("one_product_mixed", "bka,xyk->bayx", dict(a=128, b=80, k=300, x=128, y=2), (160, 128, 128, 300), True, 0, 0),
    # nothing to pack (B is in place in its own order): no single product by this rule, hw_cost decides
    ("one_product_no_pack", "ap,xyzp->yaxz", dict(a=300, x=10, y=14, z=80, p=1024), (10, 300, 1120, 1024), True, 0, 0),
    # an operand would be read in an order that moves C's columns, or C's rows, apart: hw_cost decides
    ("one_product_columns_apart", "bak,xyk->yaxb", dict(a=200, b=128, k=2048, x=16, y=32), (200, 512, 128, 2048), True, 0, 0),
    ("one_product_rows_apart", "abk,cdk->bdac", dict(a=64, b=256, c=200, d=16, k=512), (64, 256, 3200, 512), True, 0, 1),
    # below 2^34 multiply-adds the launches of the pack and of K0 cost more than 1 % of the call: x = 32 has 1.0e10 and x = 64 2.0e10
    ("one_product_small", "xki,jk->xij", dict(x=2, k=256, i=128, j=9600), (2, 128, 9600, 256), False, 0, 0),
    ("one_product_below", "xki,jk->xij", dict(x=32, k=256, i=128, j=9600), (32, 128, 9600, 256), False, 0, 0),
    ("one_product_above", "xki,jk->xij", dict(x=64, k=256, i=128, j=9600), (1, 8192, 9600, 256), True, 1, 0),
    ("one_product_mixed_rows", "bak,xyk->yaxb", dict(a=40, b=256, x=64, y=128, k=256), (2560, 128, 256, 256), True, 0, 0),
    # n = 2^32 is over the limit of one GEMM: a moves although 16-wide GEMMs are slow
    ("free_limit", "aqb,pq->apb", dict(a=1 << 28, b=16, q=2, p=16), (1 << 28, 16, 16, 2), False, 0,
     0),
    # ... also from an operand that is in place
    ("free_limit_affine", "abq,pq->pab", dict(a=1 << 20, b=1 << 12, q=2, p=3),
     (1 << 20, 3, 1 << 12, 2), False, 0, 0),
]

# K slabs (host API 16, DESIGN §6i.3): (name, spec, extents, strides, packs, vec, k_slab, L) with
# L the slab length the library must use: k_slab rounded up to 16, capped at k.
SLAB_CASES = [
    ("slab_both_16", "ik,jk->ij", dict(i=5, j=6, k=100), ([2, 10], [2, 12], None), (True, True),
     True, 16, 16),
    ("slab_both_round", "ik,jk->ij", dict(i=5, j=6, k=100), ([2, 10], [2, 12], None), (True, True),
     True, 17, 32),
    ("slab_a_1", "ik,jk->ij", dict(i=5, j=6, k=100), ([2, 10], None, None), (True, False), True, 1,
     16),
    ("slab_ge_k", "ik,jk->ij", dict(i=5, j=6, k=100), ([2, 10], None, None), (True, False), True,
     100, 100),
    ("slab_huge", "ik,jk->ij", dict(i=5, j=6, k=100), ([2, 10], None, None), (True, False), True,
     1 << 62, 100),
    ("slab_affine", "ik,jk->ij", dict(i=5, j=6, k=100), None, (False, False), False, 32, 32),
]

# (what, extents, k_slab, accepted). CUTLASS counts K steps and row tiles in 32-bit ints that
# round up first (k + 15, m + 127): at 2^31 - 15 and 2^31 - 127 they overflow. m and n share a
# limit because a column-major C runs as C^T, with the two swapped.
G = 1 << 31
LIMITS = [
    ("k = 2^31 - 16", dict(i=2, j=3, k=G - 16), 0, True),
    ("k = 2^31 - 15", dict(i=2, j=3, k=G - 15), 0, False),
    ("k = 2^31 + 40", dict(i=2, j=3, k=G + 40), 0, False),
    ("k = 2^31 + 40, k_slab 2^30", dict(i=2, j=3, k=G + 40), 1 << 30, True),
    ("k = 2^31 + 40, k_slab 2^31 - 16", dict(i=2, j=3, k=G + 40), G - 16, True),
    ("k = 2^31 + 40, k_slab 2^31 - 15", dict(i=2, j=3, k=G + 40), G - 15, False),
    ("m = 2^31 - 128", dict(i=G - 128, j=3, k=2), 0, True),
    ("m = 2^31 - 127", dict(i=G - 127, j=3, k=2), 0, False),
    ("n = 2^31 - 128", dict(i=3, j=G - 128, k=2), 0, True),
    ("n = 2^31 - 127", dict(i=3, j=G - 127, k=2), 0, False),
    ("m = 2^31", dict(i=G, j=3, k=2), 0, False),
    ("n = 2^31", dict(i=3, j=G, k=2), 0, False),
    ("5e9 elements in A, B and C", dict(i=70720, j=70720, k=70720), 0, True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host-lib", default=os.path.join(
        os.environ.get("IMMERDINK_BUILD_DIR", os.path.join(os.path.dirname(HERE), "build")),
        "libimmerdink_host.so"))
    args = ap.parse_args()
    lib = host.load(args.host_lib)

    fails = 0
    seen_swap = []
    for name, spec, ext, strides, packs, vec, vec_mode in CASES:
        kw = dict(strides=strides, N=8, mode="HWGEMM", vec_mode=vec_mode, lib=lib)
        try:
            lw = host.lowering(spec, ext, **kw)
            if lw.status != "SUCCESS" or lw.dispatch != "HWGEMM":
                raise AssertionError(f"lowering {lw.status} / {lw.dispatch}")
            seen_swap.append(lw.swapped)
            pa, pb = (packs[1], packs[0]) if lw.swapped else packs
            regs, total = expect(lw.m, lw.n, lw.k, lw.b, vec and vec_mode == "GENERATE", pa, pb)
            L = host.workspace_layout(spec, ext, **kw)
            ws = host.workspace_size(spec, ext, **kw)
            if L.regions != regs or L.total != total or ws != total or lw.workspace_bytes != total:
                raise AssertionError(f"layout {L.regions} total {L.total} size {ws} "
                                     f"lowering {lw.workspace_bytes}; want {regs} total {total}")
            want_vec = 2 * lw.m + 2 * lw.n + 2 * lw.k + 3 * lw.b if vec else 0
            if lw.vec_entries != want_vec:
                raise AssertionError(f"vec_entries {lw.vec_entries}, want {want_vec}")
            print(f"ok    {name:<18} m={lw.m} n={lw.n} k={lw.k} b={lw.b} swapped={int(lw.swapped)} "
                  f"workspace {total} B {sorted(regs)}")
        except (AssertionError, host.ImmerdinkError) as e:
            fails += 1
            print(f"FAIL  {name:<18} {e}")
    if not any(seen_swap):
        fails += 1
        print("FAIL  no case exercised the role swap")
    for name, spec, ext, strides, packs, vec, k_slab, L in SLAB_CASES:
        kw = dict(strides=strides, N=8, mode="HWGEMM", lib=lib)
        try:
            lw = host.lowering(spec, ext, k_slab=k_slab, **kw)
            if lw.status != "SUCCESS" or lw.dispatch != "HWGEMM" or lw.swapped:
                raise AssertionError(f"lowering {lw.status} / {lw.dispatch} / swap {lw.swapped}")
            regs, total = expect(lw.m, lw.n, lw.k, lw.b, vec, *packs, slab=L)
            lay = host.workspace_layout(spec, ext, k_slab=k_slab, **kw)
            ws = host.workspace_size(spec, ext, k_slab=k_slab, **kw)
            if lay.regions != regs or lay.total != total or ws != total or \
                    lw.workspace_bytes != total:
                raise AssertionError(f"layout {lay.regions} total {lay.total} size {ws}; want "
                                     f"{regs} total {total}")
            # launches: K0 (vectors needed) + S (packs + one GEMM chunk)
            S = -(-lw.k // L)
            want_l = (1 if vec else 0) + S * (sum(packs) + 1)
            if lw.kernel_launches != want_l:
                raise AssertionError(f"kernel_launches {lw.kernel_launches}, want {want_l}")
            print(f"ok    {name:<18} k={lw.k} k_slab={k_slab} L={L} S={S} workspace {total} B")
        except (AssertionError, host.ImmerdinkError) as e:
            fails += 1
            print(f"FAIL  {name:<18} {e}")
    for name, spec, ext, dims, vec, ba, bb in BATCH_CASES:
        try:
            for k_slab in (0, 16, 32):  # the choice must not depend on the slab length
                kw = dict(N=8, mode="HWGEMM", k_slab=k_slab, lib=lib)
                lw = host.lowering(spec, ext, **kw)
                if lw.status != "SUCCESS" or (lw.b, lw.m, lw.n, lw.k) != dims:
                    raise AssertionError(f"{lw.status} b m n k {(lw.b, lw.m, lw.n, lw.k)}, want {dims}")
                b, m, n, k = dims
                regs, total = expect(m, n, k, b, vec, ba > 0, bb > 0, slab=k_slab or None, ba=ba, bb=bb)
                lay, ws = host.workspace_layout(spec, ext, **kw), host.workspace_size(spec, ext, **kw)
                if lay.regions != regs or lay.total != total or ws != total:
                    raise AssertionError(f"k_slab {k_slab}: {lay.regions} total {lay.total} size {ws}; "
                                         f"want {regs} total {total}")
            # the other modes are not affected
            em = host.lowering(spec, ext, N=8, mode="DIRECT", lib=lib)
            if em.b * em.m * em.n != dims[0] * dims[1] * dims[2] or em.b != ext.get("w", 1):
                raise AssertionError(f"DIRECT b m n {(em.b, em.m, em.n)}")
            print(f"ok    {name:<18} b m n k {dims}")
        except (AssertionError, host.ImmerdinkError) as e:
            fails += 1
            print(f"FAIL  {name:<18} {e}")
    # k_slab outside HWGEMM, or negative: INVALID_VALUE
    for mode, k_slab in (("EMULATE", 16), ("DIRECT", 16), ("HWGEMM", -16)):
        try:
            host.workspace_size("ik,jk->ij", dict(i=5, j=6, k=100), N=8, mode=mode, k_slab=k_slab,
                                lib=lib)
            fails += 1
            print(f"FAIL  k_slab {k_slab} in {mode}: accepted")
        except host.ImmerdinkError as e:
            if "INVALID_VALUE" not in str(e):
                fails += 1
                print(f"FAIL  k_slab {k_slab} in {mode}: {e}")
    # The size limits (DESIGN §6i.6), each at its last accepted and first refused value
    for what, ext, k_slab, ok in LIMITS:
        try:
            lw = host.lowering("ik,jk->ij", ext, N=8, mode="HWGEMM", k_slab=k_slab, lib=lib)
            got = lw.status
            host.workspace_size("ik,jk->ij", ext, N=8, mode="HWGEMM", k_slab=k_slab, lib=lib)
            acc = got == "SUCCESS"
        except host.ImmerdinkError as e:
            acc, got = False, str(e)
        if acc != ok or (not ok and "INVALID_VALUE" not in got):
            fails += 1
            print(f"FAIL  limit {what}: {got}, want {'accepted' if ok else 'INVALID_VALUE'}")
        else:
            print(f"ok    limit {what}: {'accepted' if ok else 'refused'}")
    n = len(CASES) + len(SLAB_CASES) + len(BATCH_CASES) + 3 + len(LIMITS)
    print(f"{n - fails}/{n} cases ok")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
