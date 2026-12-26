"""Tests of spec/to_pack.py, the model of imd_contract_to_pack's kernels (DESIGN §6j), against spec/oracle.py. CPU only.

The model writes a reader's pack from a product's residues W: K6 (the fast path: a 64-bit fixed point, the exact X, an
interval test for the row's shift, one fma per element) and K6X (the exact path) must both give the bytes of imd_contract
followed by imd_pack. The sections:

  1. rows: random sizes, shifts and cancellation; the largest and smallest integers; shifts at and beyond the edges of
     binary64 (underflow, overflow, the range [-960, 1022]); the overflow threshold of RN53; zero rows; long sums in one
     lane; flags; the row norm on a step of the shift rule; ties of both roundings. Each row runs through K6 (with K6X for
     the rows K6 marks) and through K6X alone; every sigma, flag and a' is compared with oracle.scale_vector and
     oracle.quantize of D = RN53(X 2^-E), and every row K6 decides is checked against PROOFS L8a, R7 and L8c in exact
     arithmetic (|z - 2^64 X / P| <= B, the decoded X, lo <= (1 - u)^2 Q and (1 + u)^2 Q (1 + k 2^-60) <= hi, each x is
     fl(z) 2^(-64-d) with d <= 400 and x^2 normal, s > 2^-700, and [lo, hi] holds every Q* that L8c allows for the
     computed s); elements clamped at d = 400 (some past 958) and sums at and below 2^-700; the interval test alone on
     sums just above the edge lo > 0, where a weaker slack eta or absolute term shows;
  2. chains: a true product V(abcd) = X(ac,h) Y(bd,h) (oracle.contract with its trace), then reader rows that cross the
     writer's rows and columns, with zero rows and columns and Inf / NaN; the reader's own product equals the in-line one;
  3. tensors: contract_to_pack (index vectors, K6P, K6, K6X) on V(a c b d) = X(a c Q) Y(b d Q) shapes and with packed
     writer operands (flags 1 and 2, data present or not), every byte against oracle.contract_to_pack, into a buffer
     poisoned with 0xA5, with and without the hook that marks every row; K6's load and index layout (to_pack_load,
     host API 27) against the index vectors, every load seen;
  4. long rows: 1,500-element rows of true products (norm spreads 2^20 and 2^60, zero rows and columns, 20 and 25 bits
     cancelled), and how many random rows K6 cannot decide;
  5. mutants: each planted bug in a copy of to_pack.py (loaded in memory) must make sections 1 to 3 fail.

    python3 spec/test_to_pack.py [scale]          (scale 4, the default: about 30 s)
"""
import math
import os
import random
import sys
import time
import types
from fractions import Fraction as Q

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracle as o  # noqa: E402
import params  # noqa: E402
import to_pack  # noqa: E402

SRC = open(to_pack.__file__).read()
U = Q(1, 2**53)


class Run:
    """One run of sections 1 to 3 on a model module m: counts, failures, and the paths taken."""

    def __init__(self, m):
        self.m, self.tests, self.fail, self.stat = m, {}, [], {}

    def expect(self, ok, name, what=""):
        self.tests[name] = self.tests.get(name, 0) + 1
        if not ok:
            self.fail.append((name, what))

    def probe_for(self, X, c):
        """L8a, R7 and L8c on a row K6 decides, in exact arithmetic: each x is fl(z) 2^(-64-d) with d clamped at 400
        and x^2 normal; s > 2^-700; [lo, hi] holds the row's true Q* with margins, and the worst Q* that L8c allows
        for this s (need())."""
        def probe(z, E, Er, xs, s, lo, hi):
            q, dm = Q(0), None
            for x, zz, e, xx in zip(X, z, E, xs):
                self.expect(abs(zz - Q(x << 64, c.P)) <= c.B, "L8a: |z - 2^64 X / P| <= B", (c.N, x))
                self.expect(self.m.exact_x(zz, x % 256, x % 255, c) == x, "R7: X decoded", (c.N, x))
                d = min(e - Er, params.TO_PACK_DCAP)
                self.expect(xx == math.ldexp(float(zz), -64 - d) and (xx == 0 or Q(xx)**2 >= Q(1, 2**1022)),
                            "L8c: x = fl(z) 2^(-64-d), d <= 400, x^2 normal", (c.N, e - Er, xx))
                if zz:
                    dm = d if dm is None else min(dm, d)
                D, t = self.m.rn53(x, 0)
                q += (Q(D) * Q(2)**(t - e + Er) / c.P)**2
            ck = 1 + Q(len(X), 2**60)
            self.expect(Q(lo) <= (1 - U)**2 * q and (1 + U)**2 * q * ck <= Q(hi), "L8c: Q in [lo, hi] with margins",
                        (c.N, float(q), lo, hi))
            self.expect(s > 2.0**params.TO_PACK_S_MIN_EXP, "L8c: s > 2^-700", (c.N, s))
            L, H = need(s, len(X), dm, c)
            self.expect(L is not None and Q(lo) <= L and Q(hi) >= H, "L8c: [lo, hi] holds every Q* s allows",
                        (c.N, s, lo, hi))
        return probe


def sqrt_bounds(q):
    """rationals a <= sqrt(q) <= b, b - a <= 2^-120 sqrt(q), for a rational q > 0."""
    sh = max(0, (250 - q.numerator.bit_length() + q.denominator.bit_length()) // 2)
    r = math.isqrt(q.numerator * 4**sh // q.denominator)
    return Q(r, 2**sh), Q(r + 1, 2**sh)


def need(s, k, dm, c):
    """PROOFS L8c steps 3 to 6 for a binary64 sum s: every Q* consistent with s lies in
    [(1 - u)^-2 L, (1 + u)^-2 H], with ||xi|| in [sqrt(s)((1 + u)^-n - 2^-37) - A, sqrt(s)((1 - u)^-n + 2^-37) + A],
    A = B sqrt(k) 2^(-64-dm), n = depth + 3 (depth 2^16 + 64, the certified bound). Returns (L, H): K6 needs lo <= L and
    hi >= H. L is None if the lower bound of ||xi|| is not positive. (1 + u)^-n >= 1 - nu and (1 - u)^-n <= 1 / (1 - nu),
    as cert_to_pack_interval uses them."""
    n = params.TO_PACK_DEPTH_MAX + 3
    sl, sh = sqrt_bounds(Q(s))
    A = Q(c.B) * sqrt_bounds(Q(k))[1] / 2**(64 + dm)
    inner_lo = sl * (1 - n * U - Q(1, 2**37)) - A
    inner_hi = sh * (1 / (1 - n * U) + Q(1, 2**37)) + A
    H = (1 + U)**4 * (1 + Q(k, 2**60)) * inner_hi**2
    return ((1 - U)**4 * inner_lo**2 if inner_lo > 0 else None), H


def interval_cases(R, N, rng):
    """The interval test alone (L8c): for sums s near the edge lo > 0 (sqrt(s) just above A, where a weaker slack shows)
    and at random, lo and hi must hold every Q* that s allows (need()). Only s > 2^-700 with lo normal: L8c's setting."""
    m, c = R.m, R.m.Const(N)
    for k in sorted({1, 2, 17, 4096, min(2**24, (c.T - 1)**2)}):
        for dm in (0, 9, 200):
            a = float(c.B) * math.sqrt(k) * 2.0**(-64 - dm)
            ss = [(a * (1 + 2.0**-j * rng.uniform(1, 2)))**2 for j in range(1, 48)]
            ss += [2.0**rng.uniform(-699, math.log2(k / 4)) for _ in range(10)]
            for s in ss:
                iv = m.interval(s, k, dm, c) if s > 2.0**params.TO_PACK_S_MIN_EXP else None
                if iv is None or not iv[0] >= 2.0**-1022:
                    continue
                L, H = need(s, k, dm, c)
                R.expect(L is not None and Q(iv[0]) <= L and Q(iv[1]) >= H, "L8c: interval holds every Q* s allows",
                         (N, k, dm, s, iv))
                R.tests["interval cases"] = R.tests.get("interval cases", 0) + 1


def reference(X, E, F, N):
    """K5's decode (RN53, NaN where flagged), then imd_pack's row: oracle.scale_vector and quantize."""
    pl = o.Plan(N, len(X), "RN")
    row = [math.nan if f else o.round_dyadic(x, -e) for x, e, f in zip(X, E, F)]
    s, f, *_ = o.scale_vector(row, pl)
    return s, int(f), [mu << ep for mu, ep in (o.quantize(x, s, "RN") for x in row)]


def row(R, name, X, E, N, F=None, lanes=256, below=0, group=1):
    m, c = R.m, R.m.Const(N)
    F = F or [0] * len(X)
    assert all(abs(x) <= c.T**2 for x in X)
    W = [[x % p for p in c.p] for x in X]
    want = reference(X, E, F, N)
    Er, Emax, bad = m.k6p_state([min(E) - below, max(E)], [0], F, [0])
    for fast in (True, False):
        got = m.convert_row(W, E, F, N, Er, bad, lanes, R.stat if fast else None,
                            R.probe_for(X, c) if fast else None, fast, group)
        R.expect(got == want, name + (" [K6]" if fast else " [K6X]"), (N, len(X), got[:2], want[:2]))
    R.expect(sum(a * a for a in want[2]) <= c.T**2, "norm <= T")
    R.tests["elements"] = R.tests.get("elements", 0) + len(X)
    return want[0]


def rnd(rng, b):
    return rng.choice((-1, 1)) * rng.getrandbits(max(b, 1))


def cases(R, N, rng, scale=1):
    c = R.m.Const(N)
    T2, Lb = c.T**2, (c.T**2).bit_length()
    kmax = min(400, (c.T - 1)**2)
    clip = lambda x: max(-T2, min(T2, x))   # noqa: E731
    for t in range(20 * scale):                                           # random sizes, shifts and cancellation
        k = rng.choice((1, 2, 3, 17, 64, 255, kmax))
        lost = rng.choice((0, 0, 5, 12, Lb // 2, Lb - 3))
        sp = rng.choice((0, 8, 40, 90))
        X = [clip(rnd(rng, Lb - lost)) for _ in range(k)]
        row(R, "random", X, [30 + rng.randint(0, sp) for _ in range(k)], N, lanes=rng.choice((1, 4, 32, 256)),
            below=rng.choice((0, 3, 60, 300)), group=rng.choice((1, 4)))
    for t in range(5 * scale):                                            # +-T^2, 0, +-1
        k = rng.choice((1, 4, 100))
        X = [rng.choice((T2, -T2, T2 - 1, 1 - T2, 0, 1, -1)) for _ in range(k)]
        row(R, "largest and smallest integers", X, [rng.choice((0, 0, 3)) for _ in X], N)
    for t in range(10 * scale):                                           # any shift, under and overflow
        k = rng.choice((1, 5, 60))
        lo, hi = rng.choice(((-2074, -900), (900, 2302), (-2074, 2302), (1000, 1140), (-1024, -940)))
        row(R, "extreme shifts", [clip(rnd(rng, rng.randint(1, Lb))) for _ in range(k)],
            [rng.randint(lo, hi) for _ in range(k)], N)
    for t in range(3 * scale):                                            # the overflow threshold of binary64
        b = min(Lb - 1, 1 + rng.randint(1, Lb - 1))
        top = (1 << b) - 1
        X = [top, -top, max(1, top - (1 << max(b - 54, 0))), max(1, top - (1 << max(b - 53, 0)))]
        row(R, "overflow threshold", X, [b - 1024] * 4, N)
    row(R, "zero rows", [0] * 50, [rng.randint(-99, 99) for _ in range(50)], N)
    row(R, "zero rows", [0] * 50 + [1], [-60] * 50 + [60], N)
    row(R, "zero rows", [0] * 50 + [T2 // 3], [0] * 50 + [71], N)
    k = min(1500, (c.T - 1)**2)
    row(R, "long sums", [T2 // rng.choice((3, 5, 7, 11))] * k, [9] * k, N, lanes=1)
    worst = max(range(1, min(T2, 3000)), key=lambda x: float(R.m.fixed([x % p for p in c.p], c) - Q(x << 64, c.P)) / x**.5)
    row(R, "long sums", [worst] * k, [9] * k, N)
    for t in range(2 * scale):                                            # edges of the range of E
        k = rng.choice((1, 5, 60))
        for e in (-960, -961, 1022, 1023):
            row(R, "edges of E", [clip(rnd(rng, rng.randint(1, Lb))) for _ in range(k)], [e] * k, N)
    for t in range(5 * scale):                                            # flags
        F = [int(rng.random() < rng.choice((.02, 1))) * rng.choice((1, 2)) for _ in range(40)]
        row(R, "flags", [clip(rnd(rng, Lb - 1)) for _ in range(40)], [rng.randint(0, 9) for _ in range(40)], N, F)
    for t in range(6 * scale):                                            # the row norm on a step of the shift rule
        k = rng.choice((1, 3, 4, 5, 9))
        Rr = (2 * c.T - R.m.ceil_sqrt(k)) / Q(2)
        j = rng.randint(0, max(0, Lb - c.T.bit_length() - 2))
        for dl in (-1, 0, 1, rng.randint(-600, 600)):
            row(R, "norm on a step", [clip(max(1, int(Rr * 2**j) + dl))] + [0] * (k - 1), [7] * k, N)
    for t in range(4 * scale):                                            # elements clamped at d = 400, some past 958
        k = rng.choice((2, 5, 40))
        Er = rng.randint(-960, -300)
        E = [Er + rng.randint(0, 3)] + [min(1022, Er + rng.choice((0, 2, 399, 401, 700, 958, 959, 1300, 1982)))
                                        for _ in range(k - 1)]
        X = [clip(rnd(rng, rng.randint(Lb // 2, Lb))) for _ in range(k)]
        row(R, "clamped elements", X, E, N, below=min(E) - Er)
    for t in range(4 * scale):                                            # sums at and below 2^-700
        k = rng.choice((1, 3, 30))
        Er = rng.randint(-960, -700)
        top = rng.choice((410, 460, 1200))
        E = [Er + rng.randint(270, top) for _ in range(k)]
        X = [clip(rnd(rng, rng.choice((1, 10, Lb // 2, Lb)))) or 1 for _ in range(k)]
        row(R, "sums near 2^-700", X, E, N, below=min(E) - Er)
    for t in range(6 * scale):                                            # ties, and values RN53 moves onto a tie
        k = 60
        X = [T2 // 2 - rng.getrandbits(10 if Lb > 20 else 3)] + [0] * (k - 1)
        E = [5] + [5 + rng.randint(0, 12) for _ in range(k - 1)]
        s = row(R, "ties", X, E, N)
        for h in range(1, k):
            sh = E[h] - s
            if sh < 2 or sh > Lb:
                X[h] = rng.randint(-3, 3)
                continue
            mm = rng.getrandbits(max(1, min(c.T.bit_length() - 5, Lb - sh - 1)))
            near = rng.choice((0, 0, 1, -1, 2, rng.randint(-600, 600), rng.randint(-2**max(0, Lb - 64), 2**max(0, Lb - 64)) * 900))
            X[h] = rng.choice((-1, 1)) * clip(((2 * mm + 1) << (sh - 1)) + near)
        row(R, "ties", X, E, N)


def chain(R, N, rng):
    """V(abcd) = X(ac,h) Y(bd,h) through oracle.contract, then reader rows (a, b) over (c, d) from its W."""
    m, c = R.m, R.m.Const(N)
    na, nb, nc, nd, k = 2, 2, 3, 4, 23
    val = lambda: rng.choice((0.0, rng.gauss(0, 1), rng.gauss(0, 1) * 2.0**rng.randint(-30, 30)))   # noqa: E731
    A = [[val() for _ in range(k)] for _ in range(na * nc)]
    B = [[val() for _ in range(nb * nd)] for _ in range(k)]
    if rng.random() < .3:
        A[rng.randrange(na * nc)][rng.randrange(k)] = rng.choice((math.nan, math.inf))
    if rng.random() < .5:
        A[1] = [0.0] * k
    if rng.random() < .5:
        for r in B:
            r[2] = 0.0
    tr = {}
    C = o.contract(A, B, None, 1.0, 0.0, N, trace=tr)
    pl = o.Plan(N, nc * nd)
    G = [[rng.gauss(0, 1)] for _ in range(nc * nd)]
    Er, _, bad = m.k6p_state(tr["sigma"], tr["tau"], tr["fA"], tr["fB"])
    for a in range(na):
        for b in range(nb):
            ij = [(a * nc + x, b * nd + y) for x in range(nc) for y in range(nd)]
            Rw = [C[i][j] for i, j in ij]
            s, f, *_ = o.scale_vector(Rw, pl)
            want = [mu << ep for mu, ep in (o.quantize(x, s, "RN") for x in Rw)]
            W = [[tr["W"][l][i][j] for l in range(N)] for i, j in ij]
            E = [tr["sigma"][i] + tr["tau"][j] for i, j in ij]
            F = [int(tr["fA"][i] or tr["fB"][j]) for i, j in ij]
            got = m.convert_row(W, E, F, N, Er - rng.choice((0, 70)), bad, 4, R.stat)
            R.expect(got == (s, int(f), want), "chain: pack of the product", (N, got[:2], (s, f)))
            planes = [[[m.smod(x, p) for x in got[2]]] for p in c.p]
            r1 = o.contract(None, G, None, 1.0, 0.0, N, m=1, k=nc * nd, ext_a=([got[0]], [got[1]], planes))
            r2 = o.contract([Rw], G, None, 1.0, 0.0, N)
            R.expect(o.bits(r1[0][0]) == o.bits(r2[0][0]) if not f else math.isnan(r1[0][0]), "chain: the reader's output")


def tensor_case(R, rng, N, ext, packed=None, nodata=False, flags=0.0, hook=False, flag2=False, perm=True):
    """V(a c b d) = X(a c Q) Y(b d Q) with C's modes in a random order (strides dense), read as the pack of rows (a, b)
    over (c, d) (or a random split); every byte of the model's pack against oracle.contract_to_pack."""
    a, c_, b, d, q = ext
    la, lc, lb, ld, lq = 0, 1, 2, 3, 4
    XA = o.Desc([a, c_, q], [c_ * q, q, 1], [la, lc, lq])
    YB = o.Desc([b, d, q], [d * q, q, 1], [lb, ld, lq])
    cl = [la, lc, lb, ld]
    ce = {la: a, lc: c_, lb: b, ld: d}
    order = cl[:]
    if perm:
        rng.shuffle(order)
    st, acc = {}, 1
    for lab in reversed(order):                       # the last of `order` is C's fastest mode
        st[lab] = acc
        acc *= ce[lab]
    Cd = o.Desc([ce[x] for x in cl], [st[x] for x in cl], cl)
    xl = [10 + x for x in cl]                         # the reader's own labels, matched by position
    kept = rng.choice(([10, 12], [12], [10, 11], [10, 11, 12])) if perm else [10, 12]
    K = [x for x in xl if x not in kept]
    rows = kept[:]
    rng.shuffle(rows)
    rng.shuffle(K)
    batch = [rows.pop()] if len(rows) > 1 and rng.random() < .3 else []
    auto = rng.random() < .5
    pd = o.PackDesc(o.Desc(Cd.extent, Cd.stride, xl), N, "RN", o.ORDER_AUTO if auto else o.ORDER_GIVEN, K, batch,
                    None if auto else rows)
    TA, TB = _tensor(XA, rng, flags), _tensor(YB, rng, flags)
    packs = None
    if packed is not None:
        pk = [None, None]
        for x in packed:
            pdx = o.pack_desc_for(XA, YB, Cd, o.EMULATE, x, N)
            data = bytearray(o.pack((TA, TB)[x], pdx))
            if flag2:                                 # a row never packed (§6b.12): flag 2, stale bytes
                pv = o.pack_lower(pdx)
                data[pv.regs["flag"][0] + rng.randrange(pv.b * pv.r)] = 2
            pk[x] = o.PackedOperand(pdx, data)
        packs = tuple(pk)
        if nodata:
            TA = o.Tensor(None, 0, XA) if pk[0] is not None else TA
            TB = o.Tensor(None, 0, YB) if pk[1] is not None else TB
    try:
        tr = {}
        want = o.contract_to_pack(TA, TB, Cd, pd, N, packs=packs, trace=tr)
    except o.NotSupported:
        return False
    pv = o.pack_lower(pd)
    junk = iter(lambda: rng.randrange(256), None)
    ws = R.m.ws_from_trace(tr, N, junk)
    check_load(R, tr["view"], Cd.label, pv, xl)
    got = R.m.contract_to_pack(tr["view"], Cd.label, pv, xl, ws, lanes=rng.choice((4, 32, 256)), mark_all=hook,
                               stat=R.stat, group=rng.choice((1, R.m.K6_GROUP)))
    R.expect(bytes(got) == bytes(want), "tensor: every byte" + (" [hook]" if hook else ""),
             (N, ext, packed, nodata, flag2, [i for i, (x, y) in enumerate(zip(got, want)) if x != y][:5]))
    return True


def check_load(R, view, c_labels, pv, x_labels):
    """to_pack_load (the library's rule on the reader's modes) against what the index vectors show element by element:
    a load other than BYTE iff k-bar 1 is k-bar 0 plus (1, 0, 1); on WORD every group of 4 is 4 consecutive, aligned W
    bytes of one sigma and 4 consecutive tau, and every row's W offset is a multiple of 4 (the rule may take SHIFT where
    the elements would also allow WORD: it looks at one mode); records iff k6_group_records on those loads."""
    load, records = to_pack.to_pack_load(view, c_labels, pv, x_labels)
    rv, kv = to_pack.index_vectors(view, c_labels, pv, x_labels)
    k = pv.k
    step = k >= 2 and tuple(b - a for a, b in zip(kv[0], kv[1])) == (1, 0, 1)
    word = k % 4 == 0 and all(r[0] % 4 == 0 for r in rv) and all(
        kv[h][0] == kv[h - h % 4][0] + h % 4 and kv[h][0] % 4 == h % 4 and kv[h][1] == kv[h - h % 4][1]
        and kv[h][2] == kv[h - h % 4][2] + h % 4 for h in range(k))
    R.expect((load != to_pack.LOAD_BYTE) == step and (load != to_pack.LOAD_WORD or word),
             "tensor: load rule", (to_pack.LOADS[load], step, word))
    R.expect(records == (load != to_pack.LOAD_BYTE and to_pack.k6_group_records(kv)), "tensor: records rule",
             (to_pack.LOADS[load], records))
    R.stat["load " + to_pack.LOADS[load]] = R.stat.get("load " + to_pack.LOADS[load], 0) + 1


def _tensor(desc, rng, bad):
    size = 1 + sum(s * (e - 1) for e, s in zip(desc.extent, desc.stride))
    buf = []
    for _ in range(size):
        x = rng.gauss(0, 1) * 2.0**rng.choice((0, 0, rng.randint(-40, 40)))
        if rng.random() < bad:
            x = rng.choice((math.inf, -math.inf, math.nan))
        buf.append(x)
    return o.Tensor(buf, 0, desc)


def tensors(R, rng, scale=1):
    n = 0
    shapes = [(2, 3, 2, 5, 7), (1, 4, 3, 33, 5), (3, 2, 1, 17, 40), (2, 7, 2, 16, 3), (1, 13, 1, 9, 11)]
    for t in range(3 * scale):
        for ext in shapes:
            N = rng.choice((2, 3, 5, 8))
            n += tensor_case(R, rng, N, ext, hook=rng.random() < .2, flags=rng.choice((0, 0, .02)))
    for packed in ((0,), (1,), (0, 1)):
        for nodata in (False, True):
            n += tensor_case(R, rng, rng.choice((3, 8)), rng.choice(shapes), packed, nodata, flags=.03,
                             flag2=rng.random() < .7)
    R.tests["tensor cases"] = n


def run(m, Ns, scale, seed=15):
    R = Run(m)
    for N in Ns:
        rng = random.Random(seed + N)
        cases(R, N, rng, scale)
        interval_cases(R, N, rng)
        for _ in range(8 * scale):
            chain(R, N, rng)
    tensors(R, random.Random(seed), scale)
    return R


def long_rows(rng):
    """Section 4: rows of 1,500 elements of true products (N = 8, writer K 150), and the rate at which K6 cannot decide
    random rows of 64 elements."""
    c, out, bad = to_pack.Const(8), [], 0
    K = 150
    for name, spread, zero, cancel in (("equal norms", 0, 0, 0), ("norms over 2^20", 20, 0, 0),
                                       ("norms over 2^60, zero rows and columns", 60, 1, 0),
                                       ("20 bits cancelled", 0, 0, 20), ("25 bits cancelled", 0, 0, 25)):
        A = [[rng.gauss(0, 1) * 2.0**(-spread * rng.random()) for _ in range(K)] for _ in range(2)]
        Bm = [[rng.gauss(0, 1) * 2.0**(-spread * rng.random()) for _ in range(K)] for _ in range(500)]
        if cancel:                                    # B's rows almost orthogonal to A's
            for r in Bm:
                for a in A:
                    pr = sum(x * y for x, y in zip(r, a)) / sum(x * x for x in a)
                    for h in range(K):
                        r[h] -= (1 - 2.0**-cancel) * pr * a[h]
        if zero:
            A[1] = [0.0] * K
            for r in Bm[::50]:
                r[:] = [0.0] * K
        tr = {}
        Cm = o.contract(A, [list(x) for x in zip(*Bm)], None, 1.0, 0.0, 8, trace=tr)
        Er, _, bd = to_pack.k6p_state(tr["sigma"], tr["tau"], tr["fA"], tr["fB"])
        for i in range(2):
            W = [[tr["W"][l][i][j] for l in range(8)] for j in range(500)] * 3
            E = [tr["sigma"][i] + tr["tau"][j] for j in range(500)] * 3
            st = {}
            got = to_pack.convert_row(W, E, [0] * 1500, 8, Er - 60, bd, 256, st)
            Rw = [Cm[i][j] for j in range(500)] * 3
            s, f, *_ = o.scale_vector(Rw, o.Plan(8, 1500))
            ok = got == (s, int(f), [mu << ep for mu, ep in (o.quantize(x, s, "RN") for x in Rw)])
            bad += not ok
            out.append(f"{name}, row {i}: equal {ok}, {st}")
    und, n = 0, 20000
    for _ in range(n):
        z = [round(rng.gauss(0, 1) * 2.0**rng.uniform(50, 60)) for _ in range(64)]
        und += to_pack.pass1(z, [60] * 64, 60, 64, c, 16) is None
    out.append(f"undecided rows on random data: {und} of {n}")
    return bad, out


MUTANTS = {
    "K6S: one end of the interval": ("if hi != lo or hi > params", "if hi > params"),
    "K6S: kappa dropped in rho4": ("return float((2 * c.T - ceil_sqrt(k))**2) * 0.25", "return float((2 * c.T)**2) * 0.25"),
    "K6S: E_r not added": ("return hi + Er, out", "return hi, out"),
    "K6S: d from the row's first E": ("d = min(e - Er, DCAP)\n        assert d >= 0, \"E_r must be <= every E\"\n        v = x", "d = min(abs(E[0] - Er), DCAP)\n        v = x"),
    "W read as signed bytes": ("w * r for w, r in zip(c.w, W)", "w * (r - 256 * (r > 127)) for w, r in zip(c.w, W)"),
    "X not corrected by the residues": ("return s64(h + u + 256 * (j - 2))", "return s64(h)"),
    "X corrected modulo 256 only": ("256 * (j - 2)", "0"),
    "sign left out of the byte sum": (" - (h >> 63)  ", "  "),
    "one shift per reader row": ("t = max(min(sigma - E, T_CLAMP)", "t = max(min(sigma - 30, T_CLAMP)"),
    "no lower clamp of t": ("T_CLAMP), -T_CLAMP)", "T_CLAMP), -10)"),
    "33rd bit dropped": ("return lo - (neg << 32)", "return lo - ((lo >> 31) << 32)"),
    "ties away from zero": ("math.ldexp(1.0, t), MAGIC)", "math.ldexp(1.0 + 2.0**-40, t), MAGIC)"),
    "row filter never refuses": ("return f_hi + Er if f_hi == f_lo else None", "return f_hi + Er"),
    "ETA = 0": ("ETA = float(params.TO_PACK_ETA)", "ETA = 0.0"),
    "ETA = 2^-52": ("ETA = float(params.TO_PACK_ETA)", "ETA = 2.0**-52"),
    "ETA = 2^-36": ("ETA = float(params.TO_PACK_ETA)", "ETA = 2.0**-36"),
    "ETA = 2^-40": ("ETA = float(params.TO_PACK_ETA)", "ETA = 2.0**-40"),
    "lo times (1 + ETA)": ("lo * lo * (1.0 - ETA)", "lo * lo * (1.0 + ETA)"),
    "lo with ETA / 4 inside": ("lo = r * (1.0 - ETA) - A", "lo = r * (1.0 - ETA / 4) - A"),
    "hi with ETA / 4 inside": ("hi = r * (1.0 + ETA) + A", "hi = r * (1.0 + ETA / 4) + A"),
    "no clamp of d": ("DCAP = params.TO_PACK_DCAP", "DCAP = 10**6"),
    "clamp at d = 1000": ("DCAP = params.TO_PACK_DCAP", "DCAP = 1000"),
    "clamp at d = 500": ("DCAP = params.TO_PACK_DCAP", "DCAP = 500"),
    "no s > 2^-700 gate": ("if not s > S_MIN:", "if False:"),
    "no absolute term": ("hi = r * (1.0 + ETA) + A", "hi = r * (1.0 + ETA)"),
    "absolute term without sqrt(k)": ("s = math.isqrt(k << 120) + 1", "s = 1 << 60"),
    "absolute term at the row's largest shift": ("dm = d if dm is None else min(dm, d)", "dm = d if dm is None else max(dm, d)"),
    "floor of sqrt(k)": ("return r + (r * r < k)", "return r"),
    "kappa dropped in rho": ("Q((2 * c.T - ceil_sqrt(k))**2, 4 * c.P**2)", "Q((2 * c.T)**2, 4 * c.P**2)"),
    "no overflow test": ("or Er < E_LO or Emax > E_HI", "or Er < E_LO"),
    "no underflow test": ("or Er < E_LO or Emax > E_HI", "or Emax > E_HI"),
    "writer flags do not send rows to K6X": ("return Er, Emax, any(fa) or any(fb) or", "return Er, Emax,"),
    "K6X ignores writer flags": ("D = [None if F[h] else rn53(", "D = [rn53("),
    "K6X skips RN53": ("    sh = e + E\n", "    sh = 0\n"),
    "K6X rounds ties away from zero": ("(two == (1 << sh) and r & 1)", "(two == (1 << sh))"),
    "tau index ignores J": ('"J": (r, 0, r)', '"J": (r, 0, 0)'),
    "W rows at n, not n_hat": ("    nh = -(-n // 16) * 16\n    unit", "    nh = n\n    unit"),
    "K padding not written": ("out[base + k:base + kh] = bytes(kh - k)", "pass"),
    "tail not written": ("(ro + N * rows * kh, pv.pack_bytes)", "(pv.pack_bytes, pv.pack_bytes)"),
    "flag 2 read as finite": ('F.append(ws["fA"][i] or ws["fB"][j])', 'F.append(int(ws["fA"][i] == 1 or ws["fB"][j] == 1))'),
}


def load(src):
    mod = types.ModuleType("to_pack_mutant")
    mod.__file__ = to_pack.__file__
    exec(compile(src, "to_pack_mutant", "exec"), mod.__dict__)
    return mod


def mutants():
    bad, lines = 0, []
    for name, (a, b) in MUTANTS.items():
        assert SRC.count(a) == 1, f"mutant {name!r}: {a!r} occurs {SRC.count(a)} times"
        try:
            R = run(load(SRC.replace(a, b)), (3, 8), 1, seed=27)
            caught = f"{len(R.fail)} failures, first: {R.fail[0][0]}" if R.fail else ""
        except Exception as e:                          # noqa: BLE001  (a crash is caught too)
            caught = f"raised {type(e).__name__}"
        bad += not caught
        lines.append(("ok     " if caught else "MISSED ") + f"{name}: {caught or 'not caught'}")
    return bad, lines


def main():
    scale = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    t0 = time.time()
    R = run(to_pack, range(2, 9), scale)
    print(f"sections 1-3: {time.time() - t0:.0f} s; {len(R.fail)} failures {R.fail[:3]}")
    print("  tests", dict(sorted(R.tests.items())))
    print("  paths", dict(sorted(R.stat.items())))
    ok = not R.fail and R.stat.get("rows K6", 0) > 500 and R.stat.get("rows undecided", 0) > 0 and R.tests["tensor cases"] >= 15
    ok &= all(R.stat.get("load " + x, 0) > 0 for x in to_pack.LOADS)   # every load of to_pack_load seen
    t1 = time.time()
    bad, lines = long_rows(random.Random(7))
    print(f"section 4: {time.time() - t1:.0f} s")
    for x in lines:
        print("  " + x)
    ok &= not bad
    t1 = time.time()
    missed, lines = mutants()
    print(f"section 5 (mutants): {time.time() - t1:.0f} s")
    for x in lines:
        print("  " + x)
    ok &= not missed
    print("ALL PASS" if ok else "FAILED", f"in {time.time() - t0:.0f} s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
