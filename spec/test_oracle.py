"""Tests for spec/oracle.py (DESIGN.md §3, matrix case).  Plain asserts, stdlib only.

Run ONLY via the quiet-machine wrapper:
    tools/run_quiet.sh python3 spec/test_oracle.py

What is checked (numbers refer to the oracle task list, sections to DESIGN.md):
  (0) primitives: correct rounding (incl. subnormal / overflow / double-rounding trap),
      exact fma vs math.fma, multiply vs hardware, quantization, residues (§3.4), shift
      search, constants (§2), CRT (§3.6) and the necessity of three design rules
      (K_c saturation, L_w word width, kappa slack of the RN shift rule).
  (1) z == exact A'B' for every emulated element of every run (§3.6 "z = (A'B') exactly"),
      plus the §3.2 guarantee ||a'||_2 <= T, sum|a'||b'| <= H.
  (2) §3.8 error bound, exact rational comparison, l1 form and 2 sqrt(k)/(T - kappa/2)
      normwise form (RN; TRUNC analogue derived here), phi x k x N x rounding sweep.
  (3) bitwise identical results across K-chunk lengths and residue-group sizes g (§1).
  (4) non-finite rows/cols: native path with IEEE semantics, other entries unaffected.
  (5) zero rows/cols, k = 0, alpha = 0, beta = 0 (C poisoned), huge and subnormal inputs.
  (6) RN vs TRUNC error statistics across phi and N (validates the §3.3 deviation).
  (7) smallest N reaching native-FP64-dot-like error at phi = 0, 1, 2, 4, k = 1000.
  (A) adversarial boundary cases that random data never reaches (added after mutation
      testing; each item names the mutant it kills):
        A1 §3.7 single rounding through contract(): subnormal first-rounding-tie traps
           (G8-style double rounding of D gives the even neighbour).
        A2 §3.2 ceil in S: k=2 rows at N=14..20 (TRUNC and RN) ON the shift boundary,
           where floor(S) would accept u+1 (TRUNC: ||a'|| > T and a wrapped CRT).
        A3 §3.2 kappa slack: N=2 RN rows whose entries all round up; with slack (2T-kappa+1)
           or kappa = floor(sqrt k) the guarantee ||a'|| <= T breaks (shown as negatives).
        A4 §3.2 an independent recomputation of sigma from the DESIGN text (Fraction
           arithmetic) for every row/column of every run (check_run), plus the corrected
           second-order bound 2^-sigma < 2 sqrt(||a||^2 + k 4^gamma 2^-F) / (T - kappa/2).
        A5 §3.6 word bound at its true boundary: N=16 with L_w=126 (P < 2^126 < 2P)
           overflows; L_w=127 (2P <= 2^127) never does.
        A6 §3.7 beta epilogue is ONE fma (constructed 2^-104 case + random triples).
        A7 §3.7 native path canonical k order ([MAX, MAX, -Inf].[2, 2, 1] = NaN).
        A8 §3.5 default chunk 131008 actually splits (k = 131009, and 131056 in the v1.13
           window) and add-mod is exact.
  (12) K-weights (NOTES-C1 §4.5, stage 2): oracle.kweights against an independent brute
      force of the rule and the FP64-exact clamp (edge exponents, subnormals), the Q9 order,
      the multi-partner union extrema and G = min_p G_p (and the rejection of partners over
      other labels), the guard against materialized weighted rows, exactness of every scaled
      entry, joint-K-permutation invariance, determinism, L5c in exact rationals, the CRT
      precondition and z on the weighted operands, DIRECT results bitwise unchanged.
  (13) K-segmentation (NOTES-C1 §4.4, stage 3): oracle.contract_segments against the
      recipe's calls through contract_tensor on moved sub-views and against an independent
      composition of per-band library calls and exact RN(C + E_s) steps, S = 1 bitwise
      equal to contract(), K-empty bands (k_s = 1) DIRECT, per-band sigma / z / CRT
      precondition, PROOFS L7's proof skeleton in exact rationals, alpha / beta (alpha = 0
      without A, B), band-local flags, per-band RN acceptance, the decay_opp gain, validation.
  (14) packing in pieces (§6b.12, issue 82): the rule for a legal piece and the proposed box
      against brute force over every box of small packs; begin + pieces (random covers, orders,
      repeats, piece-buffer layouts, a buffer of junk) == pack() byte for byte, each piece
      writing only its own rows; contraction without the FP64 data == the in-line bits except
      NaN where a side is flagged; missing pieces NaN with and without the data; refusals.
  (15) imd_contract_to_pack (§6j, v1.26): the oracle is pack(contract_tensor(A, B, C, 1, 0, N), pd); spec/to_pack.py's
      kernels (index vectors, K6P, K6, K6X) give its every byte over random contractions, readers, packed writer
      operands (flags 1 and 2, with and without the FP64 data) and the hook that marks every row; the refusals of
      imd_output_pack_layout in their order, and the plan's and the reader's statuses passing through.
  NB residue-group size g cannot influence the oracle's result by construction (each plane
  is computed independently from the same quantized operands); g-independence of the real
  buffer schedule is the Pipeline spec's job. The g loop in (3) only checks plumbing.
"""

import itertools
import math
import os
import random
import statistics
import struct
import sys
import time
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fma_compat  # noqa: E402,F401  (math.fma before Python 3.13)
import oracle as o  # noqa: E402

U = Fraction(1, 2**53)          # unit roundoff of binary64
SIGMA_SEEN = [10**9, -10**9]    # observed sigma/tau range across all runs
RESULTS = {}


class Poison:
    """A matrix that must not be read: any element access raises."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return self.rows

    def __getitem__(self, i):
        raise AssertionError("operand was read but must not be (§3.7 / BLAS read rules)")


def rnd_matrix(rng, r, c, phi):
    """Task's generator: (rand - 0.5) * exp(phi * randn)."""
    return [[(rng.random() - 0.5) * math.exp(phi * rng.gauss(0.0, 1.0)) for _ in range(c)]
            for _ in range(r)]


def fr(x):
    return Fraction(x)


def dy(md):
    return o.dyadic_to_fraction(*md)


def same_bits(x, y):
    if math.isnan(x) and math.isnan(y):
        return True
    return o.bits(x) == o.bits(y)


def note_sigma(vals):
    for s in vals:
        SIGMA_SEEN[0] = min(SIGMA_SEEN[0], s)
        SIGMA_SEEN[1] = max(SIGMA_SEEN[1], s)


# ---------------------------------------------------------------------------------------
# (0) primitives
# ---------------------------------------------------------------------------------------

def rand_double(rng, emin=-1080, emax=1030):
    """Random finite double with a wide exponent spread, incl. subnormals and extremes."""
    e = rng.randint(emin, emax)
    m = rng.getrandbits(53) | (1 << 52) if rng.random() < 0.9 else rng.getrandbits(rng.randint(1, 53))
    v = o.round_dyadic(m if rng.random() < 0.5 else -m, e - 52)
    if math.isinf(v):
        v = math.copysign(1.7976931348623157e308, v)
    return v


def test_primitives():
    rng = random.Random(1)
    # §2 constants
    assert o.MODULI == o.DESIGN_MODULI
    assert o.K_C == 131071 and o.K_C_ALIGNED == 131008 == 2047 * 64
    assert 128**2 * o.K_C <= 2**31 - 1 < 128**2 * (o.K_C + 1)
    for N in range(2, 21):
        pl = o.Plan(N, 1)
        assert 2 * pl.P <= 2**pl.L_w
        assert pl.T**2 <= pl.H and math.gcd(pl.P, 1) == 1
        for l in range(N):
            assert (pl.M[l] * pl.q[l]) % pl.p[l] == 1
    assert o.Plan(16, 1).L_w == 128 and o.Plan(17, 1).L_w == 160
    assert 2 * o.Plan(17, 1).P > 2**128            # so 160-bit words are needed at N = 17

    # correct rounding of rationals: compare with CPython's correctly rounded int/int
    for _ in range(4000):
        e = rng.randint(-1200, 1100)
        m = rng.getrandbits(rng.randint(1, 120)) * rng.choice((1, -1))
        mine = o.round_dyadic(m, e)
        f = o.dyadic_to_fraction(m, e)
        try:
            ref = m / 2**-e if e < 0 else float(m * 2**e)
            ref2 = float(f)
        except OverflowError:
            ref = ref2 = None
        if ref is None:
            # Python refuses; check IEEE overflow threshold exactly: |f| >= 2^1024 - 2^970
            assert math.isinf(mine) and abs(f) >= 2**1024 - 2**970, (m, e)
        else:
            assert same_bits(mine, ref) and same_bits(mine, ref2), (m, e, mine, ref)
        assert same_bits(o.round_fraction(f), mine)
    # rationals with non-dyadic denominators
    for _ in range(2000):
        f = Fraction(rng.getrandbits(80) - 2**79, rng.getrandbits(70) + 1) * Fraction(2) ** rng.randint(-1150, 1000)
        try:
            ref = float(f)
        except OverflowError:
            ref = math.copysign(math.inf, f)
        assert same_bits(o.round_fraction(f), ref), f
    MAXD = 1.7976931348623157e308
    assert o.round_dyadic(2**53 - 1, 971) == MAXD
    assert o.round_dyadic(2**54 - 2, 970) == MAXD                  # exactly max
    assert o.round_dyadic(2**54 - 1, 970) == math.inf              # max + half ulp: tie->even = 2^1024
    assert o.round_dyadic(2**55 - 3, 969) == MAXD                  # max + quarter ulp
    assert o.round_dyadic(-(2**54 - 1), 970) == -math.inf
    assert o.round_dyadic(1, -1074) == 5e-324
    assert o.round_dyadic(1, -1075) == 0.0                         # half of min subnormal: tie->0
    assert o.round_dyadic(3, -1076) == 5e-324                      # 0.75 -> 1
    assert o.round_dyadic(3, -1075) == 1e-323                      # 1.5 -> 2 (even)
    assert o.signbit(o.round_dyadic(-1, -1080))                    # underflow keeps sign
    # double-rounding trap: 2^-1075 + 2^-1134 must round UP to 2^-1074 (single rounding);
    # rounding to 53 bits first gives 2^-1075, a tie, then even -> 0.
    assert o.round_dyadic(2**59 + 1, -1134) == 5e-324
    # largest subnormal / smallest normal boundary
    assert o.round_dyadic(2**53 - 1, -1075) == 2.2250738585072014e-308

    # exact fma vs math.fma (finite random, incl. subnormal products and cancellation)
    specials = [0.0, -0.0, math.inf, -math.inf, math.nan, 1.0, -1.0, 5e-324, -5e-324, MAXD, -MAXD]
    nf = 0
    for _ in range(20000):
        a = rand_double(rng) if rng.random() < 0.9 else rng.choice(specials)
        b = rand_double(rng) if rng.random() < 0.9 else rng.choice(specials)
        if rng.random() < 0.3 and math.isfinite(a) and math.isfinite(b):
            c = -(a * b) if math.isfinite(a * b) else rand_double(rng)   # cancellation
            if rng.random() < 0.5 and math.isfinite(c):
                c = math.nextafter(c, rng.choice((math.inf, -math.inf)))
        else:
            c = rand_double(rng) if rng.random() < 0.9 else rng.choice(specials)
        mine = o.fma(a, b, c)
        try:
            ref = math.fma(a, b, c)
        except ValueError:      # CPython raises on invalid (Inf*0 etc.) instead of NaN
            ref = math.nan
        except OverflowError:
            ref = math.inf if fr(a) * fr(b) + fr(c) > 0 else -math.inf
        assert same_bits(mine, ref), (a, b, c, mine, ref)
        assert same_bits(o.mul(a, b), a * b), (a, b)
        nf += 1
    RESULTS["fma_checked"] = nf

    # quantization (§3.3) vs exact rational rounding; residues (§3.4) vs exact SMod
    for _ in range(5000):
        v = rand_double(rng, -300, 300)
        s = rng.randint(-200, 200)
        x = fr(v) * Fraction(2) ** s
        for mode in ("RN", "TRUNC"):
            mu, eps = o.quantize(v, s, mode)
            a = mu << eps
            if mode == "TRUNC":
                assert a == math.trunc(x)
            else:
                fl = math.floor(x)
                d = x - fl
                exp = fl + (1 if d > Fraction(1, 2) or (d == Fraction(1, 2) and fl % 2) else 0)
                assert a == exp, (v, s, a, exp)
            for p in o.MODULI:
                r = o.residue(mu, eps, p)
                assert r == o.smod(a, p) and (r - a) % p == 0
                assert -(p // 2) <= r <= (p + 1) // 2 - 1

    # largest_u brute force
    for _ in range(3000):
        L = rng.getrandbits(rng.randint(1, 140)) + 1
        R = rng.getrandbits(rng.randint(1, 140)) + 1
        u = o.largest_u(L, R)
        ok = lambda t: Fraction(L) * Fraction(4) ** t <= R  # noqa: E731
        assert ok(u) and not ok(u + 1)

    # CRT (§3.6): random residues reconstruct the unique centered integer
    for N in (2, 5, 9, 15, 16, 17, 20):
        pl = o.Plan(N, 1)
        for _ in range(300):
            z = rng.randint(-pl.H, pl.H) if rng.random() < 0.8 else rng.choice((-pl.H, pl.H, 0, -1, 1))
            W = [z % p for p in pl.p]
            assert o.crt(W, pl) == z

    # Negative 1 (§2 L_w): 128-bit words at N = 17 overflow for some inputs
    pl = o.Plan(17, 1, L_w=128)
    hit = 0
    for _ in range(200):
        try:
            o.crt([rng.randrange(p) for p in pl.p], pl)
        except o.WordOverflow:
            hit += 1
    assert hit > 0, "expected the 128-bit CRT word to overflow at N=17"
    # ... and never at N = 16 (2P < 2^128): peak bound
    pl16 = o.Plan(16, 1)
    assert 2 * pl16.P <= 2**128
    RESULTS["crt_L128_N17_overflows"] = f"{hit}/200 random W"

    # Negative 2 (§2 K_c, §3.5): all residues -128 (p = 256) over 131072 terms saturates int32
    ra = [-128] * 131072
    try:
        o._chunk_dot(ra, ra)
        raise AssertionError("expected saturation")
    except o.Saturation:
        pass
    assert o._chunk_dot(ra[:o.K_C], ra[:o.K_C]) == 128**2 * o.K_C      # K_c itself is fine
    try:
        o.Plan(8, 10, chunk=o.K_C + 1)
        raise AssertionError("chunk > K_c must be rejected")
    except o.InvalidValue:
        pass

    # Negative 3 (§3.2 kappa slack): RN rounding with the TRUNC shift rule breaks uniqueness.
    # N = 2 (T = 180, H = 32639), k = 49, every entry 1.59375 = 25.5/16: the TRUNC rule picks
    # u = 4 (49 * 25.5^2 = 31862 <= T^2), RN rounds 25.5 -> 26 and a'.b' = 49*676 = 33124 > H.
    A = [[1.59375] * 49]
    B = [[1.59375] for _ in range(49)]
    t = {}
    o.contract(A, B, None, 1.0, 0.0, 2, "RN", trace=t, _rule="TRUNC")
    exact = sum(qa * qb for qa, qb in zip(map(o.qvalue, t["QA"][0]), map(o.qvalue, t["QB"][0])))
    assert exact == 33124 > t["plan"].H and t["z"][0][0] == exact - t["plan"].P != exact
    t = {}
    o.contract(A, B, None, 1.0, 0.0, 2, "RN", trace=t)
    exact = sum(qa * qb for qa, qb in zip(map(o.qvalue, t["QA"][0]), map(o.qvalue, t["QB"][0])))
    assert t["z"][0][0] == exact
    RESULTS["neg_rn_without_kappa"] = "z = -32156 (wrapped) vs exact 33124 > H = 32639"

    # §3.2 plan-time rejection boundary at N = 2 (T = 180): k = 179^2 ok, 180^2 rejected
    assert o.Plan(2, 179**2, "RN").kappa == 179
    try:
        o.Plan(2, 179**2 + 1, "RN")
        raise AssertionError("kappa = T must be rejected")
    except o.NotSupported:
        pass
    o.Plan(2, 180**2, "TRUNC")              # TRUNC has no kappa slack, never rejected
    # run the boundary case for real: k = 32041, kappa = 179 = T - 1.  Row 0 / column 0 hold
    # 0.5 + 2^-10 everywhere: the RN rule gives 2^u <= 181 / (2 * 179 * 1.00195) -> u = -1,
    # so every scaled entry is 0.50098 and ROUNDS UP to 1: ||a'|| = 179 (T = 180) and
    # a'.b' = 32041 (H = 32639), i.e. the quantized norm really approaches T (not all-zero).
    k = 179**2
    v = 0.5 + 2.0**-10
    A = [[v] * k, [rng.random() - 0.5 for _ in range(k)]]
    B = [[v, rng.random() - 0.5] for _ in range(k)]
    t = {}
    C = o.contract(A, B, None, 1.0, 0.0, 2, "RN", trace=t)
    check_run(A, B, C, t, k)
    nq = sum(o.qvalue(q) ** 2 for q in t["QA"][0])
    assert nq == 179**2 and t["z"][0][0] == 179**2 and nq <= t["plan"].T ** 2
    RESULTS["rn_boundary_N2_k32041"] = (f"sigma={t['sigma']}, tau={t['tau']}, ||a'_0||^2 = {nq} "
                                        f"(T^2 = {t['plan'].T ** 2}), z[0][0] = {t['z'][0][0]} (H = {t['plan'].H})")


def test_params_crosscheck():
    """Cross-check against the independent implementation in spec/params.py.  Skipped ONLY
    when spec/params.py does not exist; if it exists but fails to import (or lacks the
    expected API) the test FAILS, so the suite cannot silently pass at reduced strength."""
    here = os.path.dirname(os.path.abspath(__file__))
    if not os.path.exists(os.path.join(here, "params.py")):
        RESULTS["params_crosscheck"] = "skipped (spec/params.py absent)"
        return
    import params as pm                                 # must import when present
    consts, scale_row, pquant = pm.constants, pm.scale_row, pm.quantize
    for N in range(2, 21):
        c = consts(N)
        pl = o.Plan(N, 1)
        assert (c["P"], c["H"], c["T"], list(c["M"]), list(c["q"])) == (pl.P, pl.H, pl.T, pl.M, pl.q), N
        assert c["Lw"] <= pl.L_w
    # §4 k_hat = ceil(k)_A: the oracle's rounding and params.k_hat_of (libimmerdink_host's
    # mirror) agree, and so do the chunk lengths (§3.5 K_c')
    for A in (16, 32, 64):
        for k in list(range(0, 300)) + [131007, 131008, 131009, 131056, 131057, 131072, 2**40 + 3]:
            assert o.k_hat_of(k, A) == pm.k_hat_of(k, A), (k, A)
    assert o.k_hat_of(5) == pm.k_hat_of(5) == 16 and pm.K_C_PRIME == o.K_C_ALIGNED
    rng = random.Random(11)
    n = 0
    for _ in range(400):
        k = rng.choice((1, 2, 3, 17, 100))
        phi = rng.choice((0, 1, 4, 8))
        row = [x * 2.0 ** rng.randint(-1000, 1000) if rng.random() < 0.05 else x
               for x in rnd_matrix(rng, 1, k, phi)[0]]
        if rng.random() < 0.2:
            row[0] = 5e-324 * rng.randint(1, 1000)
        for N in (2, 8, 14, 20):
            for mode in ("RN", "TRUNC"):
                try:
                    pl = o.Plan(N, k, mode)
                except o.NotSupported:
                    continue
                sig = o.scale_vector(row, pl)[0]
                psig = scale_row(row, N, mode)[0]
                assert sig == psig, (row, N, mode, sig, psig)
                for v in row:
                    mu, eps = o.quantize(v, sig, mode)
                    assert pquant(v, sig, mode)[0] == mu << eps
                n += 1
    RESULTS["params_crosscheck"] = f"constants N=2..20 and {n} shift/quantize cases agree"


# ---------------------------------------------------------------------------------------
# (1)+(2) exactness and error bound
# ---------------------------------------------------------------------------------------

BOUND_STATS = {"l1_max_ratio": 0.0, "norm_max_ratio": 0.0, "twopow_max_ratio": 0.0,
               "checked": 0, "twopow_rows": 0, "twopow_uncorrected_fail": 0}


def frac_sqrt(f):
    """sqrt of a nonnegative Fraction to ~60 significant bits (for reporting only)."""
    if f == 0:
        return Fraction(0)
    h = (f.numerator.bit_length() - f.denominator.bit_length()) // 2 - 60
    return Fraction(math.isqrt(math.floor(f / Fraction(4) ** h))) * Fraction(2) ** h


def ref_sigma(vec, N, k, mode):
    """A4: sigma recomputed straight from the DESIGN §3.2 text, independently of the oracle:
    constants from the §2 table, gamma via frexp, S via Fraction ceilings, u by a linear walk
    over the defining inequality.  Returns (sigma, gamma); gamma None for an all-zero row."""
    vals = [v for v in vec if math.isfinite(v) and v != 0.0]       # §3.1: non-finite -> 0
    if not vals:
        return 0, None                                              # step 1: sigma := 0
    P = math.prod(o.DESIGN_MODULI[:N])
    T = math.isqrt((P - 1) // 2)
    kap = math.isqrt(k - 1) + 1                                     # ceil(sqrt k), k >= 1
    g = max(math.frexp(v)[1] - 1 for v in vals)                     # ilogb(max |a_h|)
    S = sum(math.ceil(Fraction(v) ** 2 * Fraction(2) ** (60 - 2 * g)) for v in vals)
    lhs, rhs = (4 * S, (2 * T - kap) ** 2 * 2**60) if mode == "RN" else (S, T * T * 2**60)

    def ok(u):
        return lhs * Fraction(4) ** u <= rhs
    u = 0
    while not ok(u):
        u -= 1
    while ok(u + 1):
        u += 1
    return u - g, g


def check_shift(vec, s, plan, k):
    """A4 for one row/column: sigma equals the independent recomputation, and the corrected
    second-order claim (DESIGN §3.8 with the (1 + k 2^-61)-type term, see design issues):
        2^-sigma < 2 sqrt(||a||^2 + k 4^gamma 2^-F) / den,  den = T - kappa/2 (RN), T (TRUNC).
    Returns 2^-sigma / (2 ||a|| / den) for reporting (DESIGN's uncorrected form)."""
    rs, g = ref_sigma(vec, plan.N, k, plan.rounding)
    assert s == rs, ("sigma differs from independent §3.2 recomputation", s, rs, plan.N, plan.rounding)
    if g is None:
        return None
    n2 = sum(fr(x) ** 2 for x in vec if math.isfinite(x))
    den = Fraction(2 * plan.T - plan.kappa, 2) if plan.rounding == "RN" else Fraction(plan.T)
    lhs = Fraction(4) ** (-s) * den * den
    assert lhs < 4 * (n2 + k * Fraction(4) ** g / 2**o.F), "maximality of u (second-order bound)"
    BOUND_STATS["twopow_rows"] += 1
    if lhs > 4 * n2:                      # DESIGN's uncorrected form 2^-sigma <= 2||a||/den fails
        BOUND_STATS["twopow_uncorrected_fail"] += 1
    return math.sqrt(lhs / (4 * n2))


def check_run(A, B, C, t, k):
    """(1) and (2) for one run: exactness of z, §3.2 guarantee, §3.8 bound (exact)."""
    plan = t["plan"]
    m, n = len(A), len(B[0])
    Bt = [[B[h][j] for h in range(k)] for j in range(n)]
    note_sigma(t["sigma"] + t["tau"])
    for vec, s in list(zip(A, t["sigma"])) + list(zip(Bt, t["tau"])):
        r = check_shift(vec, s, plan, k)
        if r is not None:
            BOUND_STATS["twopow_max_ratio"] = max(BOUND_STATS["twopow_max_ratio"], r)
    QAv = [[o.qvalue(q) for q in row] for row in t["QA"]]
    QBv = [[o.qvalue(q) for q in col] for col in t["QB"]]
    # §3.2 guarantee
    for vec in QAv + QBv:
        assert sum(x * x for x in vec) <= plan.T**2, "||a'||_2 <= T violated"
    delta = Fraction(1, 2) if plan.rounding == "RN" else Fraction(1)
    kap = plan.kappa
    nA2 = [sum(fr(x) ** 2 for x in row) for row in A]
    nB2 = [sum(fr(x) ** 2 for x in col) for col in Bt]
    nA1 = [sum(abs(fr(x)) for x in row) for row in A]
    nB1 = [sum(abs(fr(x)) for x in col) for col in Bt]
    for i in range(m):
        for j in range(n):
            if t["fA"][i] or t["fB"][j]:
                continue
            z = t["z"][i][j]
            # (1) z == exact A'B'
            ex_q = sum(x * y for x, y in zip(QAv[i], QBv[j]))
            assert z == ex_q, (i, j, z, ex_q)
            assert sum(abs(x * y) for x, y in zip(QAv[i], QBv[j])) <= plan.H
            D = t["D"][i][j]
            assert D == C[i][j] or (D != D and C[i][j] != C[i][j])
            s, tt = t["sigma"][i], t["tau"][j]
            ex = dy(o.exact_dot(A[i], Bt[j]))
            emul = Fraction(z) * Fraction(2) ** (-(s + tt))
            # the single rounding of §3.7 (also in the subnormal / overflow range)
            assert same_bits(D, o.round_fraction(emul))
            p2s, p2t = Fraction(2) ** (-s), Fraction(2) ** (-tt)
            # (2a) l1 form: |emul - ex| <= delta (2^-t ||a||_1 + 2^-s ||b||_1) + delta^2 k 2^-s-t
            l1 = delta * (p2t * nA1[i] + p2s * nB1[j]) + delta**2 * k * p2s * p2t
            assert abs(emul - ex) <= l1, ("l1", i, j)
            if l1:
                BOUND_STATS["l1_max_ratio"] = max(BOUND_STATS["l1_max_ratio"], float(abs(emul - ex) / l1))
            if math.isinf(D) or (z != 0 and abs(D) < 2.2250738585072014e-308):
                continue                                  # §3.8 excludes over/underflow of D
            err = abs(fr(D) - ex)
            uD = U * abs(fr(D))
            assert err <= l1 + uD
            # (2b) normwise form, exactly as DESIGN §3.8 (RN) / TRUNC analogue:
            #   RN:    err <= 2 sqrt(k) ||a|| ||b|| / (T - kappa/2) + k 2^(-s-t-2) + u|D|
            #   TRUNC: err <= 4 sqrt(k) ||a|| ||b|| / T            + k 2^(-s-t)   + u|D|
            if plan.rounding == "RN":
                c2 = Fraction(16 * k, (2 * plan.T - kap) ** 2)
                rest = k * p2s * p2t / 4 + uD
            else:
                c2 = Fraction(16 * k, plan.T**2)
                rest = k * p2s * p2t + uD
            X = err - rest
            prod2 = c2 * nA2[i] * nB2[j]
            assert X <= 0 or X * X <= prod2, ("normwise", i, j, plan.N, plan.rounding)
            bnd = frac_sqrt(prod2) + rest           # ~60-bit sqrt, exact otherwise
            if bnd:
                BOUND_STATS["norm_max_ratio"] = max(BOUND_STATS["norm_max_ratio"], float(err / bnd))
            BOUND_STATS["checked"] += 1


def test_sweep():
    rng = random.Random(2)
    PHIS = (0, 0.5, 1, 2, 4, 8)
    KS = (1, 2, 3, 17, 100, 1000)
    runs = skipped = 0
    for phi in PHIS:
        for k in KS:
            m, n = (3, 3) if k <= 100 else (2, 2)
            A = rnd_matrix(rng, m, k, phi)
            B = rnd_matrix(rng, k, n, phi)
            for N in range(2, 21):
                for mode in ("RN", "TRUNC"):
                    try:
                        o.Plan(N, k, mode)
                    except o.NotSupported:
                        skipped += 1
                        continue
                    t = {}
                    C = o.contract(A, B, None, 1.0, 0.0, N, mode, trace=t)
                    check_run(A, B, C, t, k)
                    runs += 1
    RESULTS["sweep_runs"] = f"{runs} runs ({skipped} RN plans rejected), {BOUND_STATS['checked']} elements bound-checked"


# ---------------------------------------------------------------------------------------
# (3) determinism across chunk lengths and residue groups
# ---------------------------------------------------------------------------------------

def test_determinism():
    rng = random.Random(3)
    cnt = 0
    for (N, k, phi) in ((3, 100, 2), (9, 100, 4), (17, 70, 1), (20, 33, 8)):
        A = rnd_matrix(rng, 3, k, phi)
        B = rnd_matrix(rng, k, 3, phi)
        C0 = rnd_matrix(rng, 3, 3, 1)
        for mode in ("RN", "TRUNC"):
            ref = None
            for chunk in (1, 7, 16, k, o.K_C_ALIGNED):
                for g in sorted({1, 2, 3, (N + 1) // 2, N}):
                    t = {}
                    out = o.contract(A, B, C0, -1.25, 0.5, N, mode, g=g, chunk=chunk, trace=t)
                    sig = [o.bits(x) for row in out for x in row]
                    planes = t["W"]
                    if ref is None:
                        ref, refW = sig, planes
                    assert sig == ref and planes == refW, (N, mode, chunk, g)
                    cnt += 1
    RESULTS["determinism_runs"] = cnt


# ---------------------------------------------------------------------------------------
# (4) non-finite rows / columns
# ---------------------------------------------------------------------------------------

def ref_native(a, b):
    acc = 0.0
    for x, y in zip(a, b):
        try:
            acc = math.fma(x, y, acc)
        except ValueError:
            acc = math.nan
        except OverflowError:
            acc = math.inf if fr(x) * fr(y) + fr(acc) > 0 else -math.inf
    return acc


def test_nonfinite():
    rng = random.Random(4)
    k, m, n = 6, 5, 4
    inf, nan = math.inf, math.nan
    A = rnd_matrix(rng, m, k, 1)
    B = rnd_matrix(rng, k, n, 1)
    A[1][0] = inf                    # row 1: +Inf at h=0
    A[3][2] = nan                    # row 3: NaN
    A[4][1], A[4][3] = inf, -inf     # row 4: Inf - Inf
    B[0][2] = 0.0                    # col 2 has 0 at h=0 -> Inf*0 = NaN in (1,2)
    B[5][3] = -inf                   # col 3 flagged
    for j in range(3):               # row 4 meets +Inf*|b| and -Inf*|b|: Inf - Inf = NaN
        B[1][j] = abs(B[1][j]) + 0.5
        B[3][j] = abs(B[3][j]) + 0.5
    t = {}
    C = o.contract(A, B, None, 1.0, 0.0, 9, "RN", trace=t)
    assert t["fA"] == [False, True, False, True, True] and t["fB"] == [False, False, False, True]
    Bt = [[B[h][j] for h in range(k)] for j in range(n)]
    for i in range(m):
        for j in range(n):
            if t["fA"][i] or t["fB"][j]:
                assert same_bits(C[i][j], ref_native(A[i], Bt[j])), (i, j)
    assert math.isnan(C[1][2])                       # Inf * 0
    assert C[1][0] == math.copysign(inf, B[0][0])    # Inf * finite
    assert all(math.isnan(C[3][j]) for j in range(n))
    assert all(math.isnan(C[4][j]) for j in range(3))   # Inf + (-Inf)
    assert math.isinf(C[0][3]) or math.isnan(C[0][3])
    # flagged rows: sigma computed from the finite entries only (non-finite treated as 0)
    A1f = [0.0 if not math.isfinite(v) else v for v in A[1]]
    assert t["sigma"][1] == o.scale_vector(A1f, t["plan"])[0]
    # other entries unaffected: replace flagged rows/cols by finite junk, compare bits
    A2 = [row[:] for row in A]
    B2 = [row[:] for row in B]
    for i in (1, 3, 4):
        A2[i] = [rng.random() * 1e30 for _ in range(k)]
    for h in range(k):
        B2[h][3] = rng.random() * 1e-30
    C2 = o.contract(A2, B2, None, 1.0, 0.0, 9, "RN")
    for i in (0, 2):
        for j in (0, 1, 2):
            assert same_bits(C[i][j], C2[i][j])
    # flagged + alpha/beta
    Cin = rnd_matrix(rng, m, n, 0)
    C3 = o.contract(A, B, Cin, 2.0, -1.0, 9, "RN")
    assert math.isnan(C3[1][2]) and math.isnan(C3[3][0])
    RESULTS["nonfinite"] = "ok"


# ---------------------------------------------------------------------------------------
# (5) edge cases
# ---------------------------------------------------------------------------------------

def test_edges():
    rng = random.Random(5)
    nan = math.nan
    # zero rows/cols
    A = rnd_matrix(rng, 3, 5, 1)
    B = rnd_matrix(rng, 5, 3, 1)
    A[1] = [0.0] * 5
    A[2][0] = -0.0
    for h in range(5):
        B[h][2] = 0.0
    Cin = rnd_matrix(rng, 3, 3, 1)
    t = {}
    C = o.contract(A, B, Cin, 3.0, 0.25, 8, "RN", trace=t)
    assert t["sigma"][1] == 0 and t["tau"][2] == 0
    for i in range(3):
        for j in range(3):
            if i == 1 or j == 2:
                assert t["z"][i][j] == 0 and same_bits(t["D"][i][j], 0.0)
                assert same_bits(C[i][j], math.fma(0.25, Cin[i][j], 0.0))
    # k = 0: C <- beta C, A and B not read
    Cin = rnd_matrix(rng, 2, 3, 1)
    C = o.contract(Poison(2), Poison(0), Cin, 1.0, -0.5, 8, m=2, n=3, k=0)
    assert all(same_bits(C[i][j], -0.5 * Cin[i][j]) for i in range(2) for j in range(3))
    # k = 0 and beta = 0: C not read either -> +0
    C = o.contract(Poison(2), Poison(0), Poison(2), 1.0, 0.0, 8, m=2, n=3, k=0)
    assert all(same_bits(x, 0.0) for row in C for x in row)
    # alpha = 0: A, B not read (NaN-free result even though they would contain NaN)
    C = o.contract(Poison(2), Poison(4), Cin, 0.0, 2.0, 8, m=2, n=3, k=4)
    assert all(same_bits(C[i][j], 2.0 * Cin[i][j]) for i in range(2) for j in range(3))
    # beta = 0: C not read (poisoned) and NaN in C would not propagate
    A = rnd_matrix(rng, 2, 4, 1)
    B = rnd_matrix(rng, 4, 3, 1)
    C1 = o.contract(A, B, Poison(2), 1.0, 0.0, 10, m=2, n=3, k=4)
    C2 = o.contract(A, B, [[nan] * 3] * 2, 1.0, 0.0, 10)
    assert all(not math.isnan(x) for row in C2 for x in row) and C1 == C2
    # alpha/beta rules: E = alpha==1 ? D : RN(alpha D); C = fma(beta, C, E)
    t = {}
    Cin = rnd_matrix(rng, 2, 3, 1)
    C = o.contract(A, B, Cin, -2.7, 0.3, 10, trace=t)
    for i in range(2):
        for j in range(3):
            E = -2.7 * t["D"][i][j]
            assert same_bits(C[i][j], math.fma(0.3, Cin[i][j], E))
    # m = 0 / n = 0: no-op
    assert o.contract([], [[1.0]], [], 1.0, 1.0, 8, m=0, n=1, k=1) == []
    # empty plan errors
    for bad in ((1, "RN", None), (21, "RN", None), (8, "RZ", None), (8, "RN", 9)):
        try:
            o.Plan(bad[0], 4, bad[1], bad[2])
            raise AssertionError(bad)
        except o.InvalidValue:
            pass

    # huge and subnormal inputs: no overflow in scaling, correct results
    k = 8
    cases = {
        "huge*tiny (2^1000 x 2^-1000)": (1000, -1000),
        "huge*huge -> Inf (2^600 x 2^600)": (600, 600),
        "tiny*huge (2^-1000 x 2^1000)": (-1000, 1000),
        "subnormal*huge (2^-1060 x 2^1020)": (-1060, 1020),
        "subnormal result (2^-540 x 2^-520)": (-540, -520),
        "deep underflow (2^-1000 x 2^-1000)": (-1000, -1000),
        "near-max (2^1015 x 2^3)": (1015, 3),
    }
    for name, (ea, eb) in cases.items():
        A = [[math.ldexp(rng.random() + 0.5, ea) * rng.choice((1, -1)) for _ in range(k)] for _ in range(3)]
        B = [[math.ldexp(rng.random() + 0.5, eb) * rng.choice((1, -1)) for _ in range(3)] for _ in range(k)]
        A[0][0] = math.ldexp(1.0, ea - 400) if ea - 400 > -1074 else 5e-324   # mixed range row
        if ea <= -1060:
            A[1] = [5e-324 * rng.randint(1, 2**20) for _ in range(k)]           # subnormals
        for mode in ("RN", "TRUNC"):
            t = {}
            C = o.contract(A, B, None, 1.0, 0.0, 16, mode, trace=t)
            check_run(A, B, C, t, k)
            note_sigma(t["sigma"] + t["tau"])
            for i in range(3):
                for j in range(3):
                    s, tt = t["sigma"][i], t["tau"][j]
                    exact_e = Fraction(t["z"][i][j]) * Fraction(2) ** (-(s + tt))
                    assert same_bits(C[i][j], o.round_fraction(exact_e))
                    ex = dy(o.exact_dot(A[i], [B[h][j] for h in range(k)]))
                    if "Inf" in name:
                        assert math.isinf(C[i][j]) and (C[i][j] > 0) == (ex > 0)
                    elif "deep underflow" in name:
                        assert C[i][j] == 0.0
                    elif "subnormal result" in name:
                        D = C[i][j]
                        assert 0 < abs(D) < 2.2250738585072014e-308
                        # emulation error is tiny relative; D within half a subnormal ulp + emul err
                        assert abs(fr(D) - ex) <= Fraction(1, 2**1075) + abs(exact_e - ex)
                        assert abs(exact_e - ex) <= abs(ex) * Fraction(1, 2**40)
                    else:
                        assert abs(fr(C[i][j]) - ex) <= abs(ex) * Fraction(1, 2**40), name
    RESULTS["edges"] = "ok"


# ---------------------------------------------------------------------------------------
# (A) adversarial boundary cases
# ---------------------------------------------------------------------------------------

def run_checked(A, B, N, mode, C=None, alpha=1.0, beta=0.0, **kw):
    t = {}
    out = o.contract(A, B, C, alpha, beta, N, mode, trace=t, **kw)
    if beta == 0.0 and alpha == 1.0:
        check_run(A, B, out, t, len(B))
    return out, t


def test_adversarial():
    rng = random.Random(8)
    res = {}

    # A1 §3.7 one rounding, through contract().  a = b = 2^-512 (1 + 2^-(52-j)) * 2^(-j|0):
    # a b = 2^E (1 + 2^-(51-j) + 2^-(104-2j)), E = -1024-j, subnormal with lsb 2^-1074, i.e.
    # 50-j fraction bits.  2^-(51-j) is exactly half an ulp and 2^-(104-2j) a sticky bit, so
    # the single rounding gives 2^E (1 + 2^-(50-j)); rounding z first to 53 bits drops the
    # sticky bit and the tie then goes to the even neighbour 2^E (GEMMul8-style, §3.7).
    # k = 1, N >= 14: both a', b' are exact (T >= 2^55), so z = a'b' exactly.
    n1 = 0
    for j in range(0, 26):
        a = math.ldexp(1 + 2.0 ** -(52 - j), -512)
        b = math.ldexp(1 + 2.0 ** -(52 - j), -512 - j)
        want = math.ldexp(1 + 2.0 ** -(50 - j), -1024 - j)
        wrong = math.ldexp(1.0, -1024 - j)
        assert want != wrong and 0 < want < 2.2250738585072014e-308
        for sa in (1.0, -1.0):
            for N in (14, 16, 20):
                for mode in ("RN", "TRUNC"):
                    D = run_checked([[sa * a]], [[b]], N, mode)[0][0][0]
                    assert o.bits(D) == o.bits(sa * want), (j, sa, N, mode, D, want)
                    n1 += 1
    res["A1 subnormal tie traps via contract (single rounding)"] = n1

    # A2 §3.2 ceil(x^2 2^F): k = 2 rows ON the shift boundary at real width.
    # Budget B = T (TRUNC) or T - 1 = (2T - kappa)/2 (RN, kappa = 2).  U = ilogb(B) >= 53,
    # w1 = top 53 bits of B, w2 = isqrt(B^2 - w1^2) + 1, so ||w||^2 = B^2 + tiny > B^2, and
    # a = w 2^-U (a1 in [1, 2), gamma = 0).  The ceiling rule must reject u = U and pick
    # U - 1; floor(S) accepts u = U (asserted below), which in TRUNC quantizes to ||a'|| =
    # ||w|| > T and wraps the CRT.  B column = A row, so z = ||a'||^2 is the extreme product.
    n2 = 0
    for N in range(14, 21):
        for mode in ("TRUNC", "RN"):
            pl = o.Plan(N, 2, mode)
            Bud = pl.T if mode == "TRUNC" else (2 * pl.T - pl.kappa) // 2
            assert mode == "TRUNC" or 2 * Bud == 2 * pl.T - pl.kappa
            U = Bud.bit_length() - 1
            assert U >= 53
            w1 = (Bud >> (U - 52)) << (U - 52)
            w2 = math.isqrt(Bud * Bud - w1 * w1) + 1
            assert 0 < w2 < 2**53 and w1 * w1 + w2 * w2 > Bud * Bud
            a1, a2 = math.ldexp(w1 >> (U - 52), -52), math.ldexp(w2, -U)
            assert fr(a1) * 2**U == w1 and fr(a2) * 2**U == w2
            # boundary witness: floor(S) would accept u = U, ceil(S) does not
            mul4 = 4 if mode == "RN" else 1
            rhs = (2 * pl.T - pl.kappa) ** 2 if mode == "RN" else pl.T ** 2
            Sfloor = sum(math.floor(fr(x) ** 2 * 2**o.F) for x in (a1, a2))
            Sceil = sum(math.ceil(fr(x) ** 2 * 2**o.F) for x in (a1, a2))
            assert mul4 * Sfloor * 4**U <= rhs * 2**o.F < mul4 * Sceil * 4**U
            out, t = run_checked([[a1, a2]], [[a1], [a2]], N, mode)
            assert t["sigma"][0] == U - 1, (N, mode, t["sigma"][0], U)
            n2 += 1
    res["A2 ceil(S) boundary rows N=14..20 x {TRUNC,RN}"] = n2

    # A3 §3.2 kappa slack, N = 2 (T = 180): rows of k < 60 entries c_h + 1/2 + 2^-30 whose
    # entries ALL round up; chosen so that sum (c_h + 1)^2 > T^2 while the scaled-up norm
    # would be accepted by a slack that is one too generous ((2T - kappa + 1)^2) or by
    # kappa = floor(sqrt k).  Positive: the correct rule keeps ||a'|| <= T and z exact.
    # Negatives: the same rows under the mutated right-hand sides break ||a'|| <= T.
    cands = []
    T2 = 180
    for k in range(2, 60):
        kap = o.ceil_sqrt(k)
        for c in range(1, 200):
            for j in range(k + 1):
                nn = [c + 1] * j + [c] * (k - j)
                s4 = sum((2 * x + 1) ** 2 for x in nn)
                if sum((x + 1) ** 2 for x in nn) > T2 * T2 and \
                        (s4 <= (2 * T2 - math.isqrt(k)) ** 2 or s4 <= (2 * T2 - kap + 1) ** 2):
                    cands.append(nn)
    assert len(cands) >= 40
    neg = {"slack+1": 0, "floor-kappa": 0}
    for nn in cands:
        row = [x + 0.5 + 2.0**-30 for x in nn]
        k = len(row)
        run_checked([row], [[v] for v in row], 2, "RN")
        for name in neg:
            pl = o.Plan(2, k, "RN")
            kp = pl.kappa if name == "slack+1" else math.isqrt(k)
            pl.shift_rhs = ((2 * pl.T - kp + (1 if name == "slack+1" else 0)) ** 2) << o.F
            s = o.scale_vector(row, pl)[0]
            q = [o.qvalue(o.quantize(v, s, "RN")) for v in row]
            if sum(x * x for x in q) > pl.T ** 2:
                neg[name] += 1
    assert neg["slack+1"] > 0 and neg["floor-kappa"] > 0, neg
    res["A3 RN all-round-up rows (N=2)"] = (f"{len(cands)} positives; guarantee broken by "
                                            f"slack (2T-kappa+1)^2 on {neg['slack+1']}, "
                                            f"by kappa=floor(sqrt k) on {neg['floor-kappa']}")

    # A5 §3.6 the word must hold the PEAK x + M_l y < 2P, not merely x < P.
    pl = o.Plan(16, 1, L_w=126)
    assert pl.P < 2**126 < 2 * pl.P
    hit = 0
    for _ in range(300):
        try:
            o.crt([rng.randrange(p) for p in pl.p], pl)
        except o.WordOverflow:
            hit += 1
    assert hit > 0, "L_w = 126 at N = 16 (P < 2^126 < 2P) must overflow for some W"
    pl = o.Plan(16, 1, L_w=127)
    assert 2 * pl.P <= 2**127
    for _ in range(300):
        z = rng.randint(-pl.H, pl.H)
        assert o.crt([z % p for p in pl.p], pl) == z
    # worst residues for the running sum: y_l = p_l - 1 for every l
    Wworst = [((p - 1) * pow(pl.q[l], -1, p)) % p for l, p in enumerate(pl.p)]
    o.crt(Wworst, pl)
    res["A5 CRT word at boundary"] = f"N=16 L_w=126 overflows on {hit}/300 random W; L_w=127 never"

    # A6 §3.7 beta epilogue is ONE fma.  k = 1, D = E = -(1 + 2^-51) exactly; beta = 1 + 2^-52,
    # C = 1 + 2^-52: beta C = 1 + 2^-51 + 2^-104, so fma gives 2^-104; RN(beta C) + E gives 0.
    e = -(1 + 2.0**-51)
    out = o.contract([[e]], [[1.0]], [[1 + 2.0**-52]], 1.0, 1 + 2.0**-52, 16)
    assert out[0][0] == 2.0**-104, out
    # random triples (beta, C, D) with frequent cancellation, compared with math.fma
    nt = 0
    for _ in range(12):
        beta = rand_double(rng, -40, 40)
        ds = [rand_double(rng, -300, 300) for _ in range(30)]
        Cs = []
        for d in ds:
            c = -d / beta if rng.random() < 0.6 else rand_double(rng, -300, 300)
            if not math.isfinite(c):
                c = 1.0
            Cs.append([math.nextafter(c, rng.choice((math.inf, -math.inf))) if rng.random() < 0.5 else c])
        t = {}
        out = o.contract([[d] for d in ds], [[1.0]], Cs, 1.0, beta, 16, trace=t)
        for i, d in enumerate(ds):
            assert t["D"][i][0] == d                  # k = 1, N = 16: D = d exactly
            try:
                ref = math.fma(beta, Cs[i][0], d)
            except OverflowError:
                ref = math.copysign(math.inf, fr(beta) * fr(Cs[i][0]) + fr(d))
            assert same_bits(out[i][0], ref), (beta, Cs[i][0], d, out[i][0], ref)
            nt += 1
    res["A6 beta epilogue single fma"] = f"2^-104 case + {nt} random triples vs math.fma"

    # A7 §3.7 native path in canonical k order: MAX*2 + MAX*2 overflows to +Inf, then
    # + (-Inf * 1) = NaN.  Reversed order: -Inf, then -Inf + finite = -Inf.
    MAXD = 1.7976931348623157e308
    out = o.contract([[MAXD, MAXD, -math.inf], [-math.inf, MAXD, MAXD]],
                     [[2.0], [2.0], [1.0]], None, 1.0, 0.0, 9)
    assert math.isnan(out[0][0]) and out[1][0] == -math.inf, out
    res["A7 native canonical order"] = "[MAX,MAX,-Inf].[2,2,1] = NaN (reversed order would give -Inf); [-Inf,MAX,MAX].[2,2,1] = -Inf"

    # A8 §3.5 default chunk K_c' = 131008 (v1.13) really splits at k = 131009 and at
    # k = 131056 (one chunk under the old 131056, two now): add-mod is exact and matches an
    # unsplit run (chunk = K_c = 131071).  Last entry nonzero so chunk 2 matters.
    for k in (o.K_C_ALIGNED + 1, 131056):
        a = [rng.choice((-1.0, 1.0)) * (1 + rng.random()) for _ in range(k)]
        b = [rng.choice((-1.0, 1.0)) * (1 + rng.random()) for _ in range(k)]
        A, B = [a], [[x] for x in b]
        for N in (3, 5):
            t1, t2 = {}, {}
            c1 = o.contract(A, B, None, 1.0, 0.0, N, "TRUNC", trace=t1)
            c2 = o.contract(A, B, None, 1.0, 0.0, N, "TRUNC", trace=t2, chunk=o.K_C)
            exq = sum(o.qvalue(x) * o.qvalue(y) for x, y in zip(t1["QA"][0], t1["QB"][0]))
            last = o.qvalue(t1["QA"][0][-1]) * o.qvalue(t1["QB"][0][-1])
            assert last != 0 and any(last % p for p in t1["plan"].p)
            assert t1["z"][0][0] == exq == t2["z"][0][0] and t1["W"] == t2["W"]
            assert o.bits(c1[0][0]) == o.bits(c2[0][0])
    res["A8 k=131009, 131056 split vs unsplit"] = "identical W planes, z exact (N=3, 5)"

    RESULTS["adversarial"] = "\n".join(f"  {key}: {val}" for key, val in res.items())


# ---------------------------------------------------------------------------------------
# (6) RN vs TRUNC statistics, (7) N for DGEMM-like accuracy
# ---------------------------------------------------------------------------------------

def errs(A, B, C, k):
    """Elementwise relative errors and normwise errors |D-ex|/(||a|| ||b||), vs exact."""
    rel, nrm = [], []
    for i in range(len(A)):
        na = math.sqrt(float(sum(fr(x) ** 2 for x in A[i])))
        for j in range(len(C[0])):
            col = [B[h][j] for h in range(k)]
            nb = math.sqrt(float(sum(fr(x) ** 2 for x in col)))
            ex = dy(o.exact_dot(A[i], col))
            e = abs(fr(C[i][j]) - ex)
            if ex != 0:
                rel.append(float(e / abs(ex)))
            nrm.append(float(e) / (na * nb))
    return rel, nrm


def test_stats():
    rng = random.Random(6)
    k, m, n = 100, 6, 6
    lines = ["(6) k=100, 6x6: median / max elementwise rel. error vs exact  [RN | TRUNC]  ratio=TRUNC/RN medians"]
    data = {}
    for phi in (0, 0.5, 1, 2, 4, 8):
        A = rnd_matrix(rng, m, k, phi)
        B = rnd_matrix(rng, k, n, phi)
        for N in (4, 6, 8, 10, 12, 14, 16):
            row = {}
            for mode in ("RN", "TRUNC"):
                C = o.contract(A, B, None, 1.0, 0.0, N, mode)
                rel, nrm = errs(A, B, C, k)
                row[mode] = (statistics.median(rel), max(rel), statistics.median(nrm), max(nrm))
            data[(phi, N)] = row
            r, tr = row["RN"], row["TRUNC"]
            lines.append(f"  phi={phi:<3} N={N:2d}  RN {r[0]:9.2e} / {r[1]:9.2e} | TRUNC {tr[0]:9.2e} / {tr[1]:9.2e}"
                         f"  ratio {tr[0] / r[0] if r[0] else float('inf'):6.1f}"
                         f"   normwise max RN {r[3]:8.1e} TRUNC {tr[3]:8.1e}")
    ratios = [data[key]["TRUNC"][0] / data[key]["RN"][0] for key in data
              if data[key]["RN"][0] > 1e-14 and data[key]["TRUNC"][0] > 1e-14]
    lines.append(f"  TRUNC/RN median-error ratio over cells above FP64 noise: "
                 f"median {statistics.median(ratios):.1f}, min {min(ratios):.1f}, max {max(ratios):.1f}"
                 f"  (~{math.log2(statistics.median(ratios)) / 8:.2f} moduli at ~8 bits/modulus)")
    # same-sign data (DESIGN §3.3: trunc bias adds up in long sums of same-sign products)
    lines.append("  same-sign inputs (|rand-0.5| * exp(phi randn)), k=1000, 4x4: median rel. error RN | TRUNC  ratio")
    k2 = 1000
    for phi in (0, 2):
        A = [[abs(x) for x in row] for row in rnd_matrix(rng, 4, k2, phi)]
        B = [[abs(x) for x in row] for row in rnd_matrix(rng, k2, 4, phi)]
        for N in (6, 8, 10, 12):
            med = {}
            for mode in ("RN", "TRUNC"):
                C = o.contract(A, B, None, 1.0, 0.0, N, mode)
                med[mode] = statistics.median(errs(A, B, C, k2)[0])
            lines.append(f"    phi={phi} N={N:2d}  {med['RN']:9.2e} | {med['TRUNC']:9.2e}  {med['TRUNC'] / med['RN']:7.1f}")
    RESULTS["stats"] = "\n".join(lines)


def plain_dot(a, b):
    """Recursive summation acc = acc + RN(a*b) (no fma).  NB: Python's sum() of floats is
    Neumaier-compensated since 3.12, so it must not be used as a 'native' reference."""
    acc = 0.0
    for x, y in zip(a, b):
        acc = acc + x * y
    return acc


def test_dgemm_like():
    rng = random.Random(7)
    k, m, n = 1000, 6, 6
    lines = ["(7) k=1000, 6x6: smallest N whose emulated error <= native FP64 fma-dot error"]
    for phi in (0, 1, 2, 4):
        A = rnd_matrix(rng, m, k, phi)
        B = rnd_matrix(rng, k, n, phi)
        Bt = [[B[h][j] for h in range(k)] for j in range(n)]
        Cn = [[o.native_dot(A[i], Bt[j]) for j in range(n)] for i in range(m)]
        Cp = [[plain_dot(A[i], Bt[j]) for j in range(n)] for i in range(m)]
        nrel, nnrm = errs(A, B, Cn, k)
        prel, _ = errs(A, B, Cp, k)
        tgt_med, tgt_max = statistics.median(nrel), max(nrel)
        found = {}
        detail = []
        for mode in ("RN", "TRUNC"):
            for N in range(2, 21):
                C = o.contract(A, B, None, 1.0, 0.0, N, mode)
                rel, nrm = errs(A, B, C, k)
                med, mx = statistics.median(rel), max(rel)
                if mode == "RN" and N in (8, 10, 12, 13, 14, 15, 16):
                    detail.append(f"N={N}:{med:.1e}/{mx:.1e}")
                if (mode, "med") not in found and med <= tgt_med:
                    found[(mode, "med")] = N
                if (mode, "max") not in found and mx <= tgt_max:
                    found[(mode, "max")] = N
                if (mode, "med") in found and (mode, "max") in found:
                    break
        lines.append(f"  phi={phi}: native fma-dot rel err median {tgt_med:.2e} max {tgt_max:.2e}"
                     f" (plain acc+a*b, no fma: median {statistics.median(prel):.2e}); normwise max {max(nnrm):.1e}")
        lines.append(f"     RN    reaches native median at N={found.get(('RN', 'med'))}, native max at N={found.get(('RN', 'max'))}")
        lines.append(f"     TRUNC reaches native median at N={found.get(('TRUNC', 'med'))}, native max at N={found.get(('TRUNC', 'max'))}")
        lines.append("     RN median/max: " + "  ".join(detail))
    RESULTS["dgemm_like"] = "\n".join(lines)


# ---------------------------------------------------------------------------------------
# (8) tensor front end: §5 lowering, scatter vectors, swap, K-empty -> DIRECT
# ---------------------------------------------------------------------------------------

def rand_desc_triple(rng):
    """Random small legal-looking contraction: labels 0..5, extents 0..3, random dense
    layouts (permuted, some negative strides), optional diagonal / single-operand labels.
    The small rank (at most 6 labels) is a coverage choice for this brute-force address
    check, not a limit of the lowering or the library (any rank is legal); operand ranks
    6-12 run on the GPU in tests/test_frontend.py suite highrank (ctest contract_highrank)."""
    nl = rng.randint(1, 5)
    ext = {l: rng.choice((1, 2, 2, 3, 3)) for l in range(nl)}
    if rng.random() < 0.05:
        ext[rng.randrange(nl)] = 0
    labs = list(range(nl))
    la = [l for l in labs if rng.random() < 0.7]
    lb = [l for l in labs if rng.random() < 0.7]
    lc = [l for l in labs if (l in la or l in lb) and rng.random() < 0.5]
    if la and rng.random() < 0.15:
        la.append(rng.choice(la))                       # diagonal in A
    rng.shuffle(la), rng.shuffle(lb), rng.shuffle(lc)

    def mk(lab):
        order = list(range(len(lab)))
        rng.shuffle(order)
        st, acc = [0] * len(lab), 1
        for d in order:
            st[d] = acc * rng.choice((1, 1, 1, -1))
            acc *= max(ext[lab[d]], 1)
        return o.Desc([ext[l] for l in lab], st, lab)
    return mk(la), mk(lb), mk(lc)


def test_tensor():
    rng = random.Random(81)
    # Scatter o GEMM o Gather generates exactly the einsum's (C, A, B) address triples.
    checked = swapped = diag = fused = 0
    for _ in range(400):
        A, B, C = rand_desc_triple(rng)
        try:
            v = o.lower(A, B, C)
        except (o.InvalidValue, o.NotSupported):
            continue
        if v.empty_output():
            continue
        assert len(v.vec_region()) == 2 * v.m + 2 * v.n + 2 * v.k + 3 * v.b
        assert o.view_addresses(v) == o.einsum_addresses(A, B, C), (A.label, B.label, C.label)
        # canonical orders sorted as specified (post-swap frame)
        big, oth = ("A", "B") if v.m >= v.n else ("B", "A")
        s = {X: {lab: abs(x) for lab, x in v.stride[X].items()} for X in "ABC"}
        key = {"I": lambda q: (s["C"][q], s["A"][q], v.first[q]),
               "J": lambda q: (s["C"][q], s["B"][q], v.first[q]),
               "L": lambda q: (s["C"][q], s["A"][q], s["B"][q], v.first[q]),
               "K": lambda q: (s[big][q], s[oth][q], v.first[q])}
        for g in "IJKL":
            ks = [key[g](q) for q in v.order[g]]
            assert ks == sorted(ks) and all(v.ext[q] != 1 for q in v.order[g])
            check_fusion(v, g)
        checked += 1
        fused += sum(len(v.order[g]) - len(v.fused[g]) for g in "IJKL")
        swapped += v.swapped
        diag += len(set(A.label)) != len(A.label)
    assert checked > 100 and swapped > 10 and diag > 3 and fused > 10, \
        (checked, swapped, diag, fused)

    # Fusion (§5 step 9) on hand-made cases. 'ij k1 k2, k1 k2 j' dense: k1 k2 fuse in K.
    i, j, k1, k2, x = 1, 2, 3, 4, 5
    v = o.lower(o.Desc([3, 4, 5], [20, 5, 1], [i, k1, k2]), o.Desc([4, 5, 6], [30, 6, 1], [k1, k2, j]),
                o.Desc([3, 6], [6, 1], [i, j]))
    assert [ls for ls, _, _ in v.fused["K"]] == [[k2, k1]], v.fused
    check_fusion(v, "K")
    # The unsound v1 rule (spec IndexMap neg_fusion): an A-only label x adjacent to a K
    # label in A must NOT fuse with it, because B carries K with stride 0 for x.
    v = o.lower(o.Desc([3, 4, 5], [20, 5, 1], [i, k1, x]), o.Desc([4, 6], [6, 1], [k1, j]),
                o.Desc([3, 6], [6, 1], [i, j]))
    assert len(v.fused["K"]) == 2, v.fused
    check_fusion(v, "K")
    # I fuses only if adjacent in A AND in C: 'abk,k->ab' with C transposed does not fuse.
    a, bb = 6, 7
    # (C's fastest label is in I, so the view is swapped and a, bb end up in J.)
    for cst, want in (([4, 1, 1], 1), ([1, 3, 1], 2)):
        v = o.lower(o.Desc([3, 4, 5], [20, 5, 1], [a, bb, k1]), o.Desc([5, 1], [1, 1], [k1, j]),
                    o.Desc([3, 4, 1], cst, [a, bb, j]))
        grp = "J" if v.swapped else "I"
        assert sorted(v.order[grp]) == [a, bb] and len(v.fused[grp]) == want, v.fused
        check_fusion(v, grp)

    # 'ikl,kjl->ijl' (b = 3, permuted A, C with l slowest): equals the per-batch matrix
    # contraction in the natural order (the emulated path does not depend on K order).
    m, n, k, b = 4, 5, 7, 3
    i, j, kk, l = 1, 2, 3, 4
    A = o.Desc([m, k, b], [k * b, b, 1], [i, kk, l])
    B = o.Desc([k, n, b], [1, k * b, k], [kk, j, l])          # k fastest
    C = o.Desc([m, n, b], [n, 1, m * n], [i, j, l])
    Ab = [rng.uniform(-1, 1) for _ in range(m * k * b)]
    Bb = [rng.uniform(-1, 1) for _ in range(k * n * b)]
    Cb = [rng.uniform(-1, 1) for _ in range(m * n * b)]
    Ab[(1 * k + 2) * b + 1] = math.inf                        # one flagged row in batch 1
    for N, rnd, alpha, beta in ((9, "RN", 1.0, 0.0), (14, "TRUNC", -1.5, 0.75)):
        t = {}
        out = o.contract_tensor(o.Tensor(Ab, 0, A), o.Tensor(Bb, 0, B), o.Tensor(Cb, 0, C),
                                alpha, beta, N, rnd, trace=t)
        assert t["kind"] == "GEMM" and not t["view"].swapped
        for lam in range(b):
            Am = [[Ab[(ii * k + h) * b + lam] for h in range(k)] for ii in range(m)]
            Bm = [[Bb[h + jj * k * b + lam * k] for jj in range(n)] for h in range(k)]
            Cm = [[Cb[ii * n + jj + lam * m * n] for jj in range(n)] for ii in range(m)]
            ref = o.contract(Am, Bm, Cm, alpha, beta, N, rnd)
            for ii in range(m):
                for jj in range(n):
                    assert same_bits(out[ii * n + jj + lam * m * n], ref[ii][jj])

    # Role swap: C stored transposed (i fastest) -> swapped view, same values bit for bit.
    Ct = o.Desc([m, n, b], [1, m, m * n], [i, j, l])
    t = {}
    out = o.contract_tensor(o.Tensor(Ab, 0, A), o.Tensor(Bb, 0, B), o.Tensor(Cb, 0, Ct),
                            1.0, 0.0, 9, trace=t)
    assert t["view"].swapped and (t["view"].m, t["view"].n) == (n, m)
    ref = o.contract_tensor(o.Tensor(Ab, 0, A), o.Tensor(Bb, 0, B), o.Tensor(Cb, 0, C),
                            1.0, 0.0, 9)
    for lam in range(b):
        for ii in range(m):
            for jj in range(n):
                assert same_bits(out[ii + jj * m + lam * m * n], ref[ii * n + jj + lam * m * n])

    # K-empty (outer product) -> DIRECT: D = fma(a, b, +0), so (-1) * (+0) gives +0.
    A1, B1, C1 = o.Desc([2], [1], [i]), o.Desc([3], [1], [j]), o.Desc([2, 3], [3, 1], [i, j])
    a1, b1 = [-1.0, 3.0], [0.0, 2.5, -math.inf]
    t = {}
    out = o.contract_tensor(o.Tensor(a1, 0, A1), o.Tensor(b1, 0, B1),
                            o.Tensor([7.0] * 6, 0, C1), 1.0, 0.0, 2, trace=t)
    assert t["kind"] == "DIRECT"
    assert same_bits(out[0], 0.0) and same_bits(out[1], -2.5) and out[2] == math.inf
    assert same_bits(out[3], 0.0) and same_bits(out[4], 7.5) and out[5] == -math.inf
    # extent-1 K label is dropped -> also K-empty; mode DIRECT on a real K.
    A2 = o.Desc([2, 1], [1, 2], [i, kk])
    B2 = o.Desc([1, 3], [3, 1], [kk, j])
    out2 = o.contract_tensor(o.Tensor(a1, 0, A2), o.Tensor(b1, 0, B2),
                             o.Tensor([7.0] * 6, 0, C1), 1.0, 0.0, 2)
    assert all(same_bits(x, y) for x, y in zip(out, out2))
    t = {}
    o.contract_tensor(o.Tensor(Ab, 0, A), o.Tensor(Bb, 0, B), o.Tensor(Cb, 0, C), 1.0, 0.0,
                      9, mode=o.DIRECT, trace=t)
    assert t["kind"] == "DIRECT"
    # alpha = 0 / k = 0: A and B are not read; beta = 0: C not read (NaN does not leak).
    Ak0 = o.Desc([2, 0], [1, 2], [i, kk])
    Bk0 = o.Desc([0, 3], [3, 1], [kk, j])
    out = o.contract_tensor(o.Tensor(None, 0, Ak0), o.Tensor(None, 0, Bk0),
                            o.Tensor([math.nan] * 6, 0, C1), 1.0, 0.0, 2)
    assert all(same_bits(x, 0.0) for x in out)
    out = o.contract_tensor(o.Tensor(None, 0, A), o.Tensor(None, 0, B), o.Tensor(Cb, 0, C),
                            0.0, -2.0, 9)
    assert all(same_bits(x, -2.0 * y) for x, y in zip(out, Cb))
    # RN acceptance only when the emulated GEMM runs: kappa >= T at N = 2 (T = 180).
    Abig, Bbig = o.Desc([1, 180 * 180], [0, 1], [i, kk]), o.Desc([180 * 180, 1], [1, 0], [kk, j])
    Cs = o.Desc([1, 1], [1, 1], [i, j])
    try:
        o.contract_tensor(o.Tensor(None, 0, Abig), o.Tensor(None, 0, Bbig),
                          o.Tensor([1.0], 0, Cs), 0.0, 1.0, 2)
        raise AssertionError("RN kappa >= T accepted")
    except o.NotSupported:
        pass
    o.contract_tensor(o.Tensor(None, 0, Abig), o.Tensor(None, 0, Bbig), o.Tensor([1.0], 0, Cs),
                      0.0, 1.0, 2, mode=o.DIRECT)
    RESULTS["tensor"] = f"{checked} random lowerings ({swapped} swapped, {diag} diagonal, {fused} fusions)"


# ---------------------------------------------------------------------------------------
# (10) packed operands (DESIGN v1.7 §6b, D1)
# ---------------------------------------------------------------------------------------

def tensor_for(desc, rng, bad=0.0):
    """o.Tensor holding random values for every element of desc (negative strides: base),
    with Inf / NaN / zeros sprinkled at rate `bad`."""
    lo = sum(min(0, s * (e - 1)) for e, s in zip(desc.extent, desc.stride)) if not desc.empty() else 0
    hi = sum(max(0, s * (e - 1)) for e, s in zip(desc.extent, desc.stride)) if not desc.empty() else 0
    buf = []
    for _ in range(hi - lo + 1):
        x = rng.uniform(-1, 1) * 2.0 ** rng.randint(-20, 20)
        if rng.random() < bad:
            x = rng.choice((math.inf, -math.inf, math.nan, 0.0))
        buf.append(x)
    return o.Tensor(buf, -lo, desc)


def check_pack_bytes(data, pv, view, trace, role):
    """Every byte of a pack against the in-line run (same orders): sigma, flags and every
    plane's residues equal the trace; K padding, the tail and the alignment gaps are 0."""
    assert len(data) == pv.pack_bytes
    rows = view.m if role == "A" else view.n
    assert (pv.b, pv.r, pv.k) == (view.b, rows, view.k)
    so, fo, ro = pv.regs["sig"][0], pv.regs["flag"][0], pv.regs["res"][0]
    defined = set()
    plane = pv.b * pv.r * pv.k_hat
    for lam, t in enumerate(trace["batches"]):
        sig, flg = (t["sigma"], t["fA"]) if role == "A" else (t["tau"], t["fB"])
        R = t["RA"] if role == "A" else t["RB"]
        for rho in range(rows):
            idx = lam * pv.r + rho
            assert int.from_bytes(data[so + 2 * idx:so + 2 * idx + 2], "little", signed=True) == sig[rho]
            assert data[fo + idx] == (1 if flg[rho] else 0)
            defined |= {so + 2 * idx, so + 2 * idx + 1, fo + idx}
            for l in range(pv.N):
                base = ro + l * plane + idx * pv.k_hat
                got = [x - 256 if x > 127 else x for x in data[base:base + pv.k]]
                assert got == R[l][rho], (l, lam, rho)
                defined |= set(range(base, base + pv.k))
    assert all(data[p] == 0 for p in range(len(data)) if p not in defined), "padding / tail / gaps"


def test_packed():
    import params as pp
    rng = random.Random(1061)
    # §6b.4 layout: the oracle's transcription == params.py (cert_pack_layout)
    for N in (2, 9, 20):
        for b in (0, 1, 3):
            for r in (0, 1, 17, 32):
                for k in (0, 1, 5, 16, 131057):
                    regs, total = o.pack_layout(b, r, k, N)
                    pregs, ptotal = pp.pack_layout(b, r, k, N)
                    assert total == ptotal and {nm: (off, nb) for nm, off, nb in pregs} == regs
                    assert o.pack_ws_bytes(b, r, k) == pp.pack_ws_bytes(b, r, k)
    stats = {"cases": 0, "packs": 0, "both": 0, "auto": 0, "swapped_role_b": 0, "flagged": 0,
             "orders_differ": 0, "mismatch_classes": 0, "skipped_k_empty": 0}
    # Random contractions: for each caller operand X, the imd_pack_desc_for pack (v1.5's
    # orders) and an AUTO pack (X's stride order); bytes vs the in-line run; packed
    # contractions bit-exact vs the unpacked run in the adopted order (and vs the plain run).
    for it in range(260):
        A, B, C = rand_desc_triple(rng)
        try:
            v = o.lower(A, B, C)
        except (o.InvalidValue, o.NotSupported):
            continue
        if v.empty_output() or v.k < 2:
            continue
        N = rng.choice((2, 3, 5, 9, 14))
        rnd = rng.choice(("RN", "TRUNC"))
        g = rng.randint(1, N)
        bad = 0.15 if rng.random() < 0.3 else 0.0
        TA, TB, TC = tensor_for(A, rng, bad), tensor_for(B, rng, bad), tensor_for(C, rng)
        alpha, beta = rng.choice(((1.0, 0.0), (-0.75, 1.25)))
        plain = o.contract_tensor(TA, TB, TC, alpha, beta, N, rnd, g)
        packs = [None, None]
        for x, (Xd, Tx) in enumerate(((A, TA), (B, TB))):
            role = ("A", "B")[x] if not v.swapped else ("B", "A")[x]
            partner_only = any(lab not in Xd.label for lab in v.order["K"])
            pd = o.pack_desc_for(A, B, C, o.EMULATE, x, N, rnd)
            try:
                pv = o.pack_lower(pd)
            except o.NotSupported:          # X has no K label left (all partner-only)
                stats["skipped_k_empty"] += 1
                continue
            data = o.pack(Tx, pd)
            pk = o.PackedOperand(pd, data)
            if partner_only:                # §6b.10 #10: PACK_MISMATCH (CLASSES)
                try:
                    o.contract_tensor(TA, TB, TC, alpha, beta, N, rnd, g,
                                      packs=(pk, None) if x == 0 else (None, pk))
                    raise AssertionError("partner-only K label accepted")
                except o.PackMismatch as e:
                    assert e.reason == o.MISMATCH_CLASSES
                stats["mismatch_classes"] += 1
                continue
            t = {}
            got = o.contract_tensor(TA, TB, TC, alpha, beta, N, rnd, g, trace=t,
                                    packs=(pk, None) if x == 0 else (None, pk))
            assert all(same_bits(p, q) for p, q in zip(got, plain)), "desc_for pack != plain"
            ti = {}
            o.contract_tensor(TA, TB, TC, alpha, beta, N, rnd, g, trace=ti)
            check_pack_bytes(data, pv, ti["view"], ti, role)
            packs[x] = pk
            stats["packs"] += 1
            stats["swapped_role_b"] += role == "B"
            stats["flagged"] += any(any(bt["fA"]) or any(bt["fB"]) for bt in ti["batches"])
            # AUTO pack: X's own stride order; == the unpacked run in the adopted order
            K = [lab for lab in dict.fromkeys(Xd.label) if lab not in C.label]
            Lb = [lab for lab in dict.fromkeys(Xd.label)
                  if lab in C.label and lab in (B if x == 0 else A).label]
            pa = o.PackDesc(Xd, N, rnd, o.ORDER_AUTO, K, Lb)
            da = o.pack(Tx, pa)
            ta = {}
            ga = o.contract_tensor(TA, TB, TC, alpha, beta, N, rnd, g, trace=ta,
                                   packs=(o.PackedOperand(pa, da), None) if x == 0
                                   else (None, o.PackedOperand(pa, da)))
            orders = ta["packed"]["orders"]
            tr = {}
            ref = o.contract_tensor(TA, TB, TC, alpha, beta, N, rnd, g, orders=orders, trace=tr)
            assert all(same_bits(p, q) for p, q in zip(ga, ref)), "AUTO pack != adopted-order run"
            check_pack_bytes(da, o.pack_lower(pa), tr["view"], tr, role)
            if bad == 0.0:     # unflagged: the order does not matter (EmulatedOrderFree)
                assert all(same_bits(p, q) for p, q in zip(ga, plain))
            stats["orders_differ"] += any(orders[c] != v.order[c] for c in orders)
            stats["auto"] += 1
        if packs[0] is not None and packs[1] is not None:
            got = o.contract_tensor(TA, TB, TC, alpha, beta, N, rnd, g, packs=tuple(packs))
            assert all(same_bits(p, q) for p, q in zip(got, plain)), "both packed != plain"
            stats["both"] += 1
        stats["cases"] += 1
    assert stats["cases"] > 60 and stats["both"] > 20 and stats["swapped_role_b"] > 10 and \
        stats["flagged"] > 5 and stats["orders_differ"] > 5 and stats["mismatch_classes"] > 3, stats

    # One pack reused across contractions: different partners, C layouts (swap: role B),
    # batch L and N row widths; each equals the unpacked run in the adopted order.
    i, j, kk, l, jj = 1, 2, 3, 4, 5
    X = o.Desc([5, 7, 3], [21, 3, 1], [i, kk, l])                    # X[i, k, l], l fastest
    TX = tensor_for(X, rng, 0.1)
    pdX = o.PackDesc(X, 9, "RN", o.ORDER_AUTO, [kk], [l])
    dX = o.pack(TX, pdX)
    pkX = o.PackedOperand(pdX, dX)
    partners = [(o.Desc([7, 4, 3], [12, 3, 1], [kk, j, l]), o.Desc([5, 4, 3], [12, 3, 1], [i, j, l])),
                (o.Desc([7, 4, 3], [1, 21, 7], [kk, j, l]), o.Desc([5, 4, 3], [1, 15, 5], [i, j, l])),
                (o.Desc([3, 7, 9], [63, 9, 1], [l, kk, jj]), o.Desc([3, 9, 5], [45, 5, 1], [l, jj, i])),
                (o.Desc([2, 7, 3], [21, 3, 1], [j, kk, l]), o.Desc([3, 5, 2], [1, 3, 15], [l, i, j]))]
    roles = set()
    for Bd, Cd in partners:
        TB, TC = tensor_for(Bd, rng), tensor_for(Cd, rng)
        t = {}
        got = o.contract_tensor(TX, TB, TC, 1.0, 0.0, 9, "RN", 3, trace=t, packs=(pkX, None))
        ref = o.contract_tensor(TX, TB, TC, 1.0, 0.0, 9, "RN", 3, orders=t["packed"]["orders"])
        assert all(same_bits(p, q) for p, q in zip(got, ref))
        roles.add(t["packed"]["roles"][0])
        # X as the caller's B of the same contraction (operands exchanged)
        got = o.contract_tensor(TB, TX, TC, 1.0, 0.0, 9, "RN", 3, trace=t, packs=(None, pkX))
        ref = o.contract_tensor(TB, TX, TC, 1.0, 0.0, 9, "RN", 3, orders=t["packed"]["orders"])
        assert all(same_bits(p, q) for p, q in zip(got, ref))
        roles.add(t["packed"]["roles"][1])
    assert roles == {"A", "B"}, roles
    # the same tensor under renamed labels has the same key (label-free) and is accepted
    Xr = o.Desc([5, 7, 3], [21, 3, 1], [11, 13, 14])
    assert o.pack_lower(o.PackDesc(Xr, 9, "RN", o.ORDER_AUTO, [13], [14])).key == o.pack_lower(pdX).key

    # A7 through a pack: the native path of a flagged output follows the ADOPTED K order.
    # Products p(k1, k2) = X Y: p(1,0) = p(1,1) = 2 MAX, p(0,1) = -Inf, p(0,0) = 0. k1
    # fastest (X's AUTO order): 0, Inf, -Inf -> NaN; k2 fastest (the plan's own order: B is
    # big, k2 is fastest in Y): 0, -Inf, ... -> -Inf.
    k1, k2 = 6, 7
    MAX = 1.7976931348623157e308
    Xa = o.Desc([2, 2], [1, 2], [k1, k2])            # X[k1, k2]: k1 fastest
    Ya = o.Desc([2, 2, 4], [8, 1, 24], [k1, k2, j])  # Y[k1, k2, j]: k2 fastest in Y
    Ca = o.Desc([4], [1], [j])
    xa = [0.0, MAX, -math.inf, MAX]
    ya = [0.0] * 96
    for jx in range(4):
        for a1 in range(2):
            for a2 in range(2):
                ya[a1 * 8 + a2 + jx * 24] = ((1.0, 1.0), (2.0, 2.0))[a1][a2]
    TXa, TYa, TCa = o.Tensor(xa, 0, Xa), o.Tensor(ya, 0, Ya), o.Tensor([0.0] * 4, 0, Ca)
    pa = o.PackDesc(Xa, 2, "RN", o.ORDER_AUTO, [k1, k2], [])
    pka = o.PackedOperand(pa, o.pack(TXa, pa))
    t = {}
    got = o.contract_tensor(TXa, TYa, TCa, 1.0, 0.0, 2, packs=(pka, None), trace=t)
    plain = o.contract_tensor(TXa, TYa, TCa, 1.0, 0.0, 2)
    ref = o.contract_tensor(TXa, TYa, TCa, 1.0, 0.0, 2, orders=t["packed"]["orders"])
    assert t["packed"]["orders"]["K"] == [k1, k2] and o.lower(Xa, Ya, Ca).order["K"] == [k2, k1]
    assert all(same_bits(p, q) for p, q in zip(got, ref))
    assert math.isnan(got[0]) and plain[0] == -math.inf, (got, plain)   # oracle A7 via the pack
    # with imd_pack_desc_for (GIVEN, v1.5's orders) it is the plain contraction, bit for bit
    pg = o.pack_desc_for(Xa, Ya, Ca, o.EMULATE, 0, 2)
    got = o.contract_tensor(TXa, TYa, TCa, 1.0, 0.0, 2,
                            packs=(o.PackedOperand(pg, o.pack(TXa, pg)), None))
    assert all(same_bits(p, q) for p, q in zip(got, plain))

    # PACK_MISMATCH reasons (§6b.5), in the plan-time order
    Bd, Cd = partners[0]
    TB, TC = tensor_for(Bd, rng), tensor_for(Cd, rng)

    def reason(packs, N=9, rnd="RN", Ad=X, Bdd=Bd, Cdd=Cd):
        try:
            o.lower_packed(Ad, Bdd, Cdd, o.EMULATE, packs, N, rnd)
            return 0
        except o.PackMismatch as e:
            return e.reason
    assert reason((pdX, None)) == 0
    assert reason((pdX, None), N=8) == o.MISMATCH_MODULI
    assert reason((pdX, None), rnd="TRUNC") == o.MISMATCH_ROUNDING
    # a label batch in the plan but a row in the pack; a partner-only K label; another rank
    assert reason((o.PackDesc(X, 9, "RN", o.ORDER_AUTO, [kk], []), None)) == o.MISMATCH_CLASSES
    Bpo = o.Desc([7, 4, 3, 2], [24, 6, 2, 1], [kk, j, l, 9])        # label 9 only in B: K
    assert reason((pdX, None), Bdd=Bpo) == o.MISMATCH_CLASSES
    X1 = o.Desc([5, 7, 3, 1], [21, 3, 1, 1], [i, kk, l, 8])
    assert reason((pdX, None), Ad=X1) == o.MISMATCH_CLASSES
    # extents / strides of the plan's X differ from the pack's tensor
    X6 = o.Desc([5, 7, 3], [21, 3, 1], [i, kk, l])
    Xs = o.Desc([5, 7, 3], [1, 5, 35], [i, kk, l])
    assert reason((o.PackDesc(Xs, 9, "RN", o.ORDER_GIVEN, [kk], [l], [i]), None), Ad=X6) == \
        o.MISMATCH_STRIDES
    Xe = o.Desc([6, 7, 3], [21, 3, 1], [i, kk, l])
    Ce = o.Desc([6, 4, 3], [12, 3, 1], [i, j, l])
    assert reason((pdX, None), Ad=Xe, Cdd=Ce) == o.MISMATCH_EXTENTS
    # both packed, K orders differ (two K labels)
    Xk = o.Desc([5, 7, 2], [14, 2, 1], [i, kk, jj])
    Yk = o.Desc([7, 2, 4], [8, 4, 1], [kk, jj, j])
    Ck = o.Desc([5, 4], [4, 1], [i, j])
    p1 = o.PackDesc(Xk, 9, "RN", o.ORDER_GIVEN, [kk, jj], [], [i])
    p2 = o.PackDesc(Yk, 9, "RN", o.ORDER_GIVEN, [jj, kk], [], [j])
    p3 = o.PackDesc(Yk, 9, "RN", o.ORDER_GIVEN, [kk, jj], [], [j])
    assert reason((p1, p2), Ad=Xk, Bdd=Yk, Cdd=Ck) == o.MISMATCH_ORDER
    assert reason((p1, p3), Ad=Xk, Bdd=Yk, Cdd=Ck) == 0
    # key digest: FNV-1a, equal keys -> equal digests
    assert o.pack_lower(p1).digest == o.fnv1a64(o.pack_lower(p1).key)

    # pack_lower statuses (§6b.3, §6b.5)
    def st(pd):
        try:
            o.pack_lower(pd)
            return "SUCCESS"
        except o.InvalidValue:
            return "INVALID_VALUE"
        except o.NotSupported:
            return "NOT_SUPPORTED"
    assert st(o.PackDesc(X, 9, "RN", o.ORDER_AUTO, [kk, 99], [l])) == "INVALID_VALUE"
    assert st(o.PackDesc(X, 9, "RN", o.ORDER_AUTO, [kk, kk], [l])) == "INVALID_VALUE"
    assert st(o.PackDesc(X, 9, "RN", o.ORDER_AUTO, [kk], [kk])) == "INVALID_VALUE"
    assert st(o.PackDesc(X, 9, "RN", o.ORDER_GIVEN, [kk], [l], [])) == "INVALID_VALUE"
    assert st(o.PackDesc(X, 9, "RN", o.ORDER_AUTO, [kk], [l], [i])) == "INVALID_VALUE"
    assert st(o.PackDesc(X, 21, "RN", o.ORDER_AUTO, [kk], [l])) == "INVALID_VALUE"
    assert st(o.PackDesc(o.Desc([2, 3], [1, 2], [i, i]), 9, "RN", o.ORDER_AUTO, [i])) == "INVALID_VALUE"
    assert st(o.PackDesc(X, 9, "RN", o.ORDER_AUTO, [], [l])) == "NOT_SUPPORTED"      # K empty
    Xone = o.Desc([5, 1], [1, 5], [i, kk])
    assert st(o.PackDesc(Xone, 9, "RN", o.ORDER_AUTO, [kk])) == "NOT_SUPPORTED"     # k = 1
    big = o.Desc([32042], [1], [kk])                 # N = 2: T = 180, kappa(32042) = 180
    assert st(o.PackDesc(big, 2, "RN", o.ORDER_AUTO, [kk])) == "NOT_SUPPORTED"
    assert st(o.PackDesc(big, 2, "TRUNC", o.ORDER_AUTO, [kk])) == "SUCCESS"
    assert st(o.PackDesc(o.Desc([32041], [1], [kk]), 2, "RN", o.ORDER_AUTO, [kk])) == "SUCCESS"
    assert o.pack_lower(o.PackDesc(o.Desc([0, 4], [4, 1], [i, kk]), 9, "RN", o.ORDER_AUTO,
                                   [kk])).pack_bytes == 0                          # b r = 0
    # DIRECT mode, alpha = 0 and k = 0 calls with a matching pack ignore it (same C bits)
    for mode, alpha in ((o.DIRECT, 1.0), (o.EMULATE, 0.0)):
        got = o.contract_tensor(TX, TB, TC, alpha, 0.5, 9, mode=mode, packs=(pkX, None))
        t = {}
        o.contract_tensor(TX, TB, TC, alpha, 0.5, 9, mode=mode, packs=(pkX, None), trace=t)
        ref = o.contract_tensor(TX, TB, TC, alpha, 0.5, 9, mode=mode, orders=t["packed"]["orders"])
        assert all(same_bits(p, q) for p, q in zip(got, ref))
    # g invariance of the packed path
    outs = [o.contract_tensor(TX, TB, TC, 1.0, 0.0, 9, "RN", g, packs=(pkX, None)) for g in (1, 4, 9)]
    assert all(all(same_bits(p, q) for p, q in zip(outs[0], x)) for x in outs[1:])
    RESULTS["packed"] = ", ".join(f"{k} {v}" for k, v in stats.items())


def test_k_align():
    """DESIGN v1.13 §4b stage 2 (implemented; K_ALIGN_POLICY = "AUTO"): the oracle's
    k-alignment rule equals params.py's; format-2 layouts equal params.pack_layout; a
    format-2 pack holds format 1's sigma, flags and residues at row stride ceil(k)_64 with
    zero K padding and a zero tail; contractions through format-1 or format-2 packs (A, B,
    both; across the AUTO threshold and forced) are bit-identical to the in-line run (A
    changes no value); the key's FORMAT word is the format; a pack whose A differs from the
    plan's is MISMATCH_FORMAT, which under AUTO cannot happen (pack and plan resolve A from
    the same k) and is reached only by forcing A (the library's test hook). Reason order: an
    unknown format word first, the 1-vs-2 difference last (k = 96 pack, k = 97 plan: EXTENTS;
    FORMAT with N also differing: MODULI; both packed: the other words of both packs before
    the FORMAT of either). Every default follows the policy."""
    import params as pp
    for k in range(0, 1500):
        for pol in ("A16", "AUTO", 16, 64):
            assert o.k_align_of(k, pol) == pp.k_align_of(k, pol), (k, pol)
    assert [o.k_align_of(k, "AUTO") for k in (0, 1, 96, 97, 10**9)] == [16, 16, 16, 64, 64]
    for fmt in (o.PACK_FORMAT_A16, o.PACK_FORMAT_A64):
        for N in (2, 9, 20):
            for b in (0, 1, 3):
                for r in (0, 1, 17, 32):
                    for k in (0, 1, 5, 16, 96, 97, 144, 131057):
                        regs, total = o.pack_layout(b, r, k, N, fmt)
                        pregs, ptotal = pp.pack_layout(b, r, k, N, fmt)
                        assert total == ptotal and {nm: (off, nb) for nm, off, nb in pregs} == regs
    rng = random.Random(1131)
    i, j, kk, l = 1, 2, 3, 4
    n_runs = n_mis = 0
    for k in (2, 5, 33, 96, 97, 112, 113, 144, 145, 200):
        N = rng.choice((2, 3, 9))
        rnd = rng.choice(("RN", "TRUNC"))
        X = o.Desc([3, k, 2], [2 * k, 1, k], [i, kk, l])     # X[i, k, l]
        Y = o.Desc([k, 5, 2], [1, k, 5 * k], [kk, j, l])     # Y[k, j, l]
        Cd = o.Desc([3, 5, 2], [5, 1, 15], [i, j, l])
        TX, TY, TC = tensor_for(X, rng, 0.05), tensor_for(Y, rng), tensor_for(Cd, rng)
        try:
            plain = o.contract_tensor(TX, TY, TC, -0.5, 1.25, N, rnd, 2)
        except o.NotSupported:                               # RN kappa >= T at N = 2
            continue
        pdX = o.PackDesc(X, N, rnd, o.ORDER_AUTO, [kk], [l])
        pdY = o.PackDesc(Y, N, rnd, o.ORDER_AUTO, [kk], [l])
        v1 = o.pack_lower(pdX, o.PACK_FORMAT_A16)
        d1 = o.pack(TX, pdX, fmt=o.PACK_FORMAT_A16)
        for pol in ("A16", "AUTO", 16, 64):
            fmt = o.pack_format_for(k, pol)
            A = o.PACK_FORMAT_ALIGN[fmt]
            vX, dX = o.pack_lower(pdX, fmt), o.pack(TX, pdX, fmt=fmt)
            dY = o.pack(TY, pdY, fmt=fmt)
            assert vX.format == fmt and vX.key[0] == fmt and vX.k_hat == -(-k // A) * A
            assert vX.key[1:] == v1.key[1:]            # only the FORMAT word depends on A
            # same sigma / flags / residues as format 1; zero K padding, tail and gaps
            for lam in range(vX.b):
                assert o.pack_rows(vX, dX, lam, vX.r) == o.pack_rows(v1, d1, lam, v1.r)
            ro, plane = vX.regs["res"][0], vX.b * vX.r * vX.k_hat
            for lidx in range(N):
                for row in range(vX.b * vX.r):
                    base = ro + lidx * plane + row * vX.k_hat
                    assert all(x == 0 for x in dX[base + k:base + vX.k_hat]), "K padding"
            tail0 = ro + N * plane
            assert all(x == 0 for x in dX[tail0:]), "tail and gap"
            for packs in (((pdX, dX), None), (None, (pdY, dY)), ((pdX, dX), (pdY, dY))):
                pk = tuple(o.PackedOperand(p[0], p[1], fmt) if p else None for p in packs)
                got = o.contract_tensor(TX, TY, TC, -0.5, 1.25, N, rnd, 2, packs=pk, k_align=pol)
                assert all(same_bits(a, c) for a, c in zip(got, plain)), (k, pol, packs is None)
                n_runs += 1
        # pack and plan alignments differ: only by forcing one of them (the test hook)
        for pack_pol, plan_pol in (("AUTO", 16), ("AUTO", 64), (16, "AUTO"), (64, "AUTO"), (16, 64)):
            pf = o.pack_format_for(k, pack_pol)
            want = o.MISMATCH_FORMAT if pf != o.pack_format_for(k, plan_pol) else 0
            try:
                o.lower_packed(X, Y, Cd, o.EMULATE, (pdX, None), N, rnd, fmts=(pf, None),
                               k_align=plan_pol)
                got = 0
            except o.PackMismatch as e:
                got = e.reason
            assert got == want, (k, pack_pol, plan_pol, got)
            n_mis += want != 0
        # under AUTO the pack and the plan always agree (both resolve A from the same k)
        o.lower_packed(X, Y, Cd, o.EMULATE, (pdX, pdY), N, rnd,
                       fmts=(o.pack_format_for(k, "AUTO"),) * 2, k_align="AUTO")
    assert n_runs > 90 and n_mis > 10, (n_runs, n_mis)
    # reason order (DESIGN §6b.5, review 2026-10-05 must-fix 4): the 1-vs-2 FORMAT difference
    # is compared after every other check and key word; an unknown format word comes first
    n_order = 0
    for N, rnd in ((3, "RN"), (9, "TRUNC")):
        for kp, kq in ((96, 97), (97, 96), (64, 200), (200, 64)):   # pack k, plan k (AUTO)
            Xp = o.Desc([3, kp, 2], [2 * kp, 1, kp], [i, kk, l])
            Xq = o.Desc([3, kq, 2], [2 * kq, 1, kq], [i, kk, l])
            Yq = o.Desc([kq, 5, 2], [1, kq, 5 * kq], [kk, j, l])
            Cd = o.Desc([3, 5, 2], [5, 1, 15], [i, j, l])
            assert o.pack_format_for(kp, "AUTO") != o.pack_format_for(kq, "AUTO")
            cases = (  # (pack N, pack rounding, pack format policy, plan policy) -> reason
                ((N, rnd, "AUTO", "AUTO"), o.MISMATCH_EXTENTS),     # k straddles: not FORMAT
                ((N + 1, rnd, "AUTO", "AUTO"), o.MISMATCH_MODULI),
                ((N, "RN" if rnd == "TRUNC" else "TRUNC", "AUTO", "AUTO"), o.MISMATCH_ROUNDING))
            for (pN, prnd, ppol, qpol), want in cases:
                pd = o.PackDesc(Xp, pN, prnd, o.ORDER_AUTO, [kk], [l])
                try:
                    o.lower_packed(Xq, Yq, Cd, o.EMULATE, (pd, None), N, rnd,
                                   fmts=(o.pack_format_for(kp, ppol), None), k_align=qpol)
                    got = 0
                except o.PackMismatch as e:
                    got = e.reason
                assert got == want, (kp, kq, pN, prnd, got, want)
                n_order += 1
            # same tensor, other alignment (the hook): FORMAT; with N also differing: MODULI
            pd = o.PackDesc(Xq, N, rnd, o.ORDER_AUTO, [kk], [l])
            for pN, want in ((N, o.MISMATCH_FORMAT), (N + 1, o.MISMATCH_MODULI)):
                pd.N = pN
                try:
                    o.lower_packed(Xq, Yq, Cd, o.EMULATE, (pd, None), N, rnd,
                                   fmts=(3 - o.pack_format_for(kq, "AUTO"), None), k_align="AUTO")
                    got = 0
                except o.PackMismatch as e:
                    got = e.reason
                assert got == want, (kq, pN, got, want)
                n_order += 1
            # both packed (v1.13 stage 2, one rule with analysis.cpp and PackedOperand Reason):
            # the other key words of BOTH packs before the FORMAT of either. Pack A differs
            # only in its format, pack B in a stride: STRIDES; B in nothing: FORMAT.
            pd.N = N
            Y2 = o.Desc([kq, 5, 2], [5, 1, 5 * kq], [kk, j, l])          # other strides
            for Ypk, want in ((Y2, o.MISMATCH_STRIDES), (Yq, o.MISMATCH_FORMAT)):
                pdq = o.PackDesc(Ypk, N, rnd, o.ORDER_AUTO, [kk], [l])
                for swap in (False, True):
                    packs = (pdq, pd) if swap else (pd, pdq)
                    fm = [3 - o.pack_format_for(kq, "AUTO"), o.pack_format_for(kq, "AUTO")]
                    fm = tuple(reversed(fm)) if swap else tuple(fm)
                    Aq, Bq = (Ypk if swap else Xq), (Xq if swap else Ypk)
                    # the plan's own operand for the B-side pack: Yq (the plan's strides)
                    Bplan = Xq if swap else Yq
                    Aplan = Yq if swap else Xq
                    Cq = o.Desc([5, 3, 2], [1, 5, 15], [j, i, l]) if swap else Cd
                    try:
                        o.lower_packed(Aplan, Bplan, Cq, o.EMULATE, packs, N, rnd, fmts=fm,
                                       k_align="AUTO")
                        got = 0
                    except o.PackMismatch as e:
                        got = e.reason
                    assert got == want, (kq, swap, got, want)
                    n_order += 1
            # an unknown format word (a foreign key layout) is FORMAT before MODULI
            real = o.pack_lower

            def foreign(pd_, f=None):
                v = real(pd_, f)
                v.key = (3,) + tuple(v.key[1:])
                return v
            o.pack_lower = foreign
            try:
                pd.N = N + 1
                o.lower_packed(Xq, Yq, Cd, o.EMULATE, (pd, None), N, rnd, k_align="AUTO")
                raise AssertionError("foreign format accepted")
            except o.PackMismatch as e:
                assert e.reason == o.MISMATCH_FORMAT, e.reason
            finally:
                o.pack_lower = real
            n_order += 1
            # ... per pack, not before every pack's MODULI (immerdink_host.h, review
            # 2026-10-06 must-fix 2): A's wrong N with B's unknown format is MODULI, A's
            # unknown format with B's wrong N is FORMAT (the same in analysis.cpp)
            pdy = o.PackDesc(Yq, N, rnd, o.ORDER_AUTO, [kk], [l])
            for foreign_of, want in ((pdy, o.MISMATCH_MODULI), (pd, o.MISMATCH_FORMAT)):
                pd.N, pdy.N = (N + 1, N) if foreign_of is pdy else (N, N + 1)

                def foreign_one(pd_, f=None, _x=foreign_of):
                    v = real(pd_, f)
                    if pd_ is _x:
                        v.key = (3,) + tuple(v.key[1:])
                    return v
                o.pack_lower = foreign_one
                try:
                    o.lower_packed(Xq, Yq, Cd, o.EMULATE, (pd, pdy), N, rnd, k_align="AUTO")
                    got = 0
                except o.PackMismatch as e:
                    got = e.reason
                finally:
                    o.pack_lower = real
                assert got == want, (kq, got, want)
                n_order += 1
            pd.N = N
    # every default follows the policy (must-fix 5): no silent A = 16
    for k in (1, 96, 97, 200, 4080):
        assert o.k_hat_of(k) == o.k_hat_of(k, o.k_align_of(k)) == pp.k_hat_of(k)
        assert o.pack_layout(1, 3, k, 9) == o.pack_layout(1, 3, k, 9, o.pack_format_for(k))
    assert o.PACK_FORMAT == pp.PACK_FORMAT == o.pack_format_for(o.K_PAD64_MIN + 1)
    saved = (o.K_ALIGN_POLICY, pp.K_ALIGN_POLICY)
    try:
        o.K_ALIGN_POLICY = pp.K_ALIGN_POLICY = "AUTO"            # the stage-2 switch
        assert o.k_hat_of(200) == pp.k_hat_of(200) == 256 and o.k_hat_of(96) == 96
        assert pp.workspace_size(17, 33, 200, 3, 9, 2) == pp.workspace_size(17, 33, 200, 3, 9, 2,
                                                                              k_align=64)
        assert o.pack_layout(1, 1, 1000, 14)[1] == pp.pack_layout(1, 1, 1000, 14)[1] == 30208
    finally:
        o.K_ALIGN_POLICY, pp.K_ALIGN_POLICY = saved
    # the logical k feeds kappa and the error estimates; nothing there sees A (DESIGN §4b)
    for k in (97, 1000):
        assert o.ceil_sqrt(k) == pp.kappa(k)
    RESULTS["k_align"] = (f"{n_runs} packed contractions over formats 1/2 bit-exact, {n_mis} FORMAT "
                          f"mismatches, {n_order} reason-order cases")


def check_fusion(v, g):
    """§5 step 9 on group g of view v: the fused modes split the canonical order into
    consecutive runs; each run is a chain (s_X(q) = s_X(p) e(p) for every tensor X), runs
    are maximal, and the fused enumeration equals the label-by-label one."""
    assert [q for ls, _, _ in v.fused[g] for q in ls] == v.order[g]

    def chain(p, q):
        return all(v.stride[X][q] == v.stride[X][p] * v.ext[p] for X in "ABC")
    for t, (ls, e, st) in enumerate(v.fused[g]):
        assert e == math.prod(v.ext[q] for q in ls)
        assert st == {X: v.stride[X][ls[0]] for X in "ABC"}
        assert all(chain(p, q) for p, q in zip(ls, ls[1:]))
        if t + 1 < len(v.fused[g]):
            nxt = v.fused[g][t + 1][0][0]
            assert not all(v.stride[X][nxt] == st[X] * e for X in "ABC"), "fusion not maximal"
    single = [(q, v.ext[q], {X: v.stride[X][q] for X in "ABC"}) for q in v.order[g]]
    fused = [(tuple(ls), e, st) for ls, e, st in v.fused[g]]
    for X in "ABC":
        assert o._radix_vec(single, X) == o._radix_vec(fused, X)



def kw_ilogb(x):
    """floor(log2 |x|) through math.frexp (independent of oracle.dyadic / ilogb)."""
    return math.frexp(x)[1] - 1


def kw_brute(xs_at, ys_at, deadband, max_abs):
    """Independent restatement of NOTES-C1 §4.5 steps 1-4 from the finite nonzero values at
    each shared index (xs_at[q]: X's, ys_at[q]: every partner's): frexp exponents,
    statistics.median_low, math.floor, and a scan of every candidate weight for the feasible
    one nearest to w0 (feasibility as the clamp's text states it)."""
    cX = [max(map(kw_ilogb, v)) if v else None for v in xs_at]
    mX = [min(map(kw_ilogb, v)) if v else None for v in xs_at]
    cY = [max(map(kw_ilogb, v)) if v else None for v in ys_at]
    mY = [min(map(kw_ilogb, v)) if v else None for v in ys_at]
    delta = [None if a is None or b is None else b - a for a, b in zip(cX, cY)]
    dd = [d for d in delta if d is not None]
    med = statistics.median_low(dd) if dd else None
    w0 = [0 if d is None or abs(d - med) <= deadband else math.floor((d - med) / 2)
          for d in delta]

    def feasible(q, w):
        if w > 0:
            return (cX[q] is None or cX[q] + w <= 1023) and (mY[q] is None or mY[q] - w >= -1022)
        if w < 0:
            return (mX[q] is None or mX[q] + w >= -1022) and (cY[q] is None or cY[q] - w <= 1023)
        return True
    w = [min((c for c in range(-max_abs, max_abs + 1) if feasible(q, c)),
             key=lambda c: abs(c - w0[q])) for q in range(len(xs_at))]
    return w, w0, med


def kw_rand_entry(rng, center):
    """A random entry around 2^center: zeros, non-finite values, subnormals and entries at
    the top of the range appear with small probabilities (the clamp's edges)."""
    r = rng.random()
    if r < 0.08:
        return 0.0
    if r < 0.10:
        return rng.choice([math.inf, -math.inf, math.nan])
    if r < 0.14:
        return rng.choice([-1, 1]) * math.ldexp(rng.randrange(1, 2**20), -1074)   # subnormal
    if r < 0.18:
        return rng.choice([-1, 1]) * math.ldexp(1 + rng.random(), rng.randrange(1000, 1024))
    e = max(-1070, min(1022, center + rng.randrange(-6, 7)))
    return rng.choice([-1, 1]) * math.ldexp(1 + rng.random(), e)


def kw_frac_norm2(v):
    return sum(Fraction(x) ** 2 for x in v)


def kw_gain_brute(Xt, Yt, C, N, rnd, x_role, labels, qstride, w):
    """G_p of one pair from MATERIALIZED weighted tensors (kweights_apply) and
    oracle.scale_vector on gathered rows: the independent path of the guard."""
    Xw = o.kweights_apply(Xt, labels, qstride, w, +1)
    Yw = o.kweights_apply(Yt, labels, qstride, w, -1)
    plain, weighted = ((Xt, Yt), (Xw, Yw)) if x_role == "A" else ((Yt, Xt), (Yw, Xw))
    v = o.lower(plain[0].desc, plain[1].desc, C)
    plan = o.Plan(N, v.k, rnd)
    if v.swapped:                       # post-swap A is the caller's B (contract_tensor)
        plain, weighted = plain[::-1], weighted[::-1]
    vec, gains = v.vec, []
    for role, (T0, T1) in (("A", (plain[0], weighted[0])), ("B", (plain[1], weighted[1]))):
        if role == "A":
            fib = [(vec["A_bat"][l] + vec["A_row"][i], vec["A_k"]) for l in range(v.b)
                   for i in range(v.m)]
        else:
            fib = [(vec["B_bat"][l] + vec["B_col"][j], vec["B_k"]) for l in range(v.b)
                   for j in range(v.n)]
        g = None
        for o0, kv in fib:
            r0 = [T0.buf[T0.base + o0 + kv[h]] for h in range(v.k)]
            r1 = [T1.buf[T1.base + o0 + kv[h]] for h in range(v.k)]
            s0, f0, *_ = o.scale_vector(r0, plan)
            s1, f1, *_ = o.scale_vector(r1, plan)
            assert f0 == f1                                    # flags unchanged by weighting
            if f0 or all(x == 0.0 for x in r0):
                continue
            g = s1 - s0 if g is None else min(g, s1 - s0)
        gains.append(g)
    x_post_a = (x_role == "A") != v.swapped
    return (gains[0], gains[1]) if x_post_a else (gains[1], gains[0])


def kw_fixture(fam, m, n, k, rng):
    """Small stdlib versions of the M5 / C2 families (bench/accuracy/contractions.gen,
    NOTES-C1 §2.1), GEMM view: A m x k, B k x n."""
    def u(a, b):
        return a + (b - a) * rng.random()
    sg = lambda: rng.choice([-1.0, 1.0])  # noqa: E731
    h1 = [h / max(k - 1, 1) for h in range(k)]
    if fam == "uniform":
        return ([[u(-1, 1) for _ in range(k)] for _ in range(m)],
                [[u(-1, 1) for _ in range(n)] for _ in range(k)])
    if fam in ("decay_same", "decay_opp"):
        da = [10.0 ** (-1 - 9 * t) for t in h1]
        db = da if fam == "decay_same" else da[::-1]
        return ([[sg() * u(0.5, 1) * da[h] * 10.0 ** (-3 * i / max(m - 1, 1)) for h in range(k)]
                 for i in range(m)],
                [[sg() * u(0.5, 1) * db[h] * 10.0 ** (-3 * j / max(n - 1, 1)) for j in range(n)]
                 for h in range(k)])
    if fam == "opp_nonsep":
        pa = [u(0.5, 2) for _ in range(m)]
        pb = [u(0.5, 2) for _ in range(n)]
        return ([[sg() * u(0.5, 1) * 10.0 ** (-1 - 9 * h1[h] ** pa[i]) for h in range(k)]
                 for i in range(m)],
                [[sg() * u(0.5, 1) * 10.0 ** (-1 - 9 * (1 - h1[h]) ** pb[j]) for j in range(n)]
                 for h in range(k)])
    if fam == "outliers":
        A = [[rng.gauss(0, 1) for _ in range(k)] for _ in range(m)]
        B = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(k)]
        for _ in range(2):
            for i in range(m):
                A[i][rng.randrange(k)] *= 10.0 ** u(3, 8)
            for j in range(n):
                B[rng.randrange(k)][j] *= 10.0 ** u(3, 8)
        return A, B
    if fam == "phi4":
        return ([[(rng.random() - 0.5) * math.exp(4 * rng.gauss(0, 1)) for _ in range(k)]
                 for _ in range(m)],
                [[(rng.random() - 0.5) * math.exp(4 * rng.gauss(0, 1)) for _ in range(n)]
                 for _ in range(k)])
    raise ValueError(fam)


def test_kweights():
    """(12) NOTES-C1 §4.5 K-weights (stage 2): oracle.kweights against independent brute
    forces (rule, clamp, Q9 order, multi-partner union extrema and min-G guard, swapped and
    X = B views), FP64
    exactness of every scaled entry (incl. subnormals and the top of the range), invariance
    under a joint K permutation, determinism, L5c in exact rationals, the CRT precondition
    and z = sum a'b' on the weighted operands, bitwise-equal DIRECT results, validation."""
    rng = random.Random(4519)
    cnt = {"rule": 0, "clamped_fp64": 0, "clamped_max_abs": 0, "guard_pairs": 0,
           "l5c_pairs": 0, "crt_outputs": 0, "multi": 0, "views": 0}

    # --- rule + clamp vs brute force, single partner (GEMM) and guard vs the float path
    for trial in range(220):
        m, n, k = rng.randrange(1, 4), rng.randrange(1, 4), rng.randrange(2, 13)
        cen = [rng.randrange(-1060, 1015) if rng.random() < 0.3 else rng.randrange(-40, 40)
               for _ in range(k)]
        cenb = [rng.randrange(-1060, 1015) if rng.random() < 0.3 else c + rng.randrange(-60, 61)
                for c in cen]
        A = [[kw_rand_entry(rng, cen[h]) for h in range(k)] for _ in range(m)]
        B = [[kw_rand_entry(rng, cenb[h]) for _ in range(n)] for h in range(k)]
        db, ma = rng.choice([0, 1, 2, 3, 5, 40]), rng.choice([1, 3, 20, 127])
        N, rnd = rng.choice([3, 6, 8, 14, 20]), rng.choice(["RN", "TRUNC"])
        try:
            w, rep = o.kweights_gemm(A, B, N, rnd, deadband=db, max_abs=ma)
        except o.NotSupported:
            assert rnd == "RN" and o.ceil_sqrt(k) >= o.Plan(N, 1).T
            continue
        fin = lambda x: math.isfinite(x) and x != 0.0  # noqa: E731
        xs = [[A[i][h] for i in range(m) if fin(A[i][h])] for h in range(k)]
        ys = [[B[h][j] for j in range(n) if fin(B[h][j])] for h in range(k)]
        wb, w0b, med = kw_brute(xs, ys, db, ma)
        assert w == wb and rep["w0"] == w0b, (trial, w, wb)
        assert rep["median"] == (o.INT32_MIN if med is None else med)
        assert rep["num_weighted"] == sum(x != 0 for x in w)
        assert rep["max_abs_w"] == max(map(abs, w)) and rep["k_s"] == k
        assert rep["clamped"] == sum(a != b for a, b in zip(w, w0b))
        cnt["rule"] += 1
        cnt["clamped_fp64"] += rep["clamped_fp64"]
        cnt["clamped_max_abs"] += rep["clamped_max_abs"]
        TA, TB, C = o.gemm_tensors(A, B)
        Aw = o.kweights_apply(TA, rep["labels"], rep["qstride"], w, +1)   # asserts exactness
        Bw = o.kweights_apply(TB, rep["labels"], rep["qstride"], w, -1)
        for x, y in zip(TA.buf + TB.buf, Aw.buf + Bw.buf):              # independent check
            if math.isfinite(x):
                assert (Fraction(y) == 0) == (x == 0.0)
            else:
                assert not math.isfinite(y)
        for h in range(k):
            for i in range(m):
                if math.isfinite(A[i][h]):
                    assert Fraction(Aw.buf[i * k + h]) == Fraction(A[i][h]) * Fraction(2) ** w[h]
            for j in range(n):
                if math.isfinite(B[h][j]):
                    assert Fraction(Bw.buf[h * n + j]) == Fraction(B[h][j]) / Fraction(2) ** w[h]
        gx, gy = kw_gain_brute(TA, TB, C, N, rnd, "A", rep["labels"], rep["qstride"], w)
        gp = None if gx is None or gy is None else gx + gy
        assert rep["gain"] == (o.INT32_MIN if gp is None else gp)
        assert rep["guard"] == (1 if gp is None or gp >= 3 else 0)
        if gp is not None:
            assert (rep["gain_row_min"], rep["gain_col_min"]) == (gx, gy)
            cnt["guard_pairs"] += 1
    assert cnt["clamped_fp64"] > 20 and cnt["clamped_max_abs"] > 20, cnt

    # --- targeted clamp edges: overflow of X (c_X = 1020), a subnormal partner entry, the
    # least subnormal and the largest double; every scaled entry exact (kweights_apply)
    k = 7
    A = [[1.5 * 2.0**1020] + [1.0] * (k - 1)]
    B = [[1.75 * 2.0**1023]] + [[2.0**-100] for _ in range(k - 1)]
    w, rep = o.kweights_gemm(A, B, 8, deadband=0)
    assert rep["median"] == -100 and rep["w0"][0] == 51 and w[0] == 3 and rep["clamped_fp64"] == 1
    B[0] = [1.75 * 2.0**1023, 5e-324]                                   # partner subnormal
    A = [A[0], [0.0] * k]
    w, rep = o.kweights_gemm(A, [B[0]] + [[2.0**-100, 0.0] for _ in range(k - 1)], 8, deadband=0)
    assert w[0] == 0 and rep["w0"][0] > 0
    A = [[5e-324] + [2.0**-30] * (k - 1)]                               # X subnormal: w < 0 barred
    B = [[2.0**-1060]] + [[2.0**20] for _ in range(k - 1)]
    w, rep = o.kweights_gemm(A, B, 8, deadband=0)
    assert rep["w0"][0] < 0 and w[0] == 0
    A = [[1.0] * k]                                                     # X up to the top
    B = [[2.0**900]] + [[1.0] for _ in range(k - 1)]
    w, rep = o.kweights_gemm(A, B, 8, deadband=0)
    assert w[0] == 127 and rep["clamped_max_abs"] == 1
    w, rep = o.kweights_gemm(A, B, 8, deadband=0, max_abs=5)
    assert w[0] == 5

    # --- Q9 order: repeated (diagonal) label, one-sided K label, extent-1 shared label
    X = o.Tensor([rng.uniform(-1, 1) * 10.0 ** rng.uniform(-6, 0) for _ in range(3 * 2 * 3 * 4)],
                 0, o.Desc([3, 2, 3, 4, 1], [1, 3, 6, 18, 72], ["h", "i", "h", "g", "e"]))
    Y = o.Tensor([rng.uniform(-1, 1) for _ in range(3 * 5)], 0,
                 o.Desc([1, 3, 5], [15, 5, 1], ["e", "h", "j"]))
    C = o.Desc([2, 5], [5, 1], ["i", "j"])
    labels, qstride, ks = o.kw_layout(X.desc, Y.desc, C)
    assert labels == ["h", "e"] and qstride == {"h": 1, "e": 3} and ks == 3
    w, rep = o.kweights(X, [o.KwPartner(Y, C, 8)], deadband=0)
    assert rep["labels"] == labels and rep["k_s"] == 3
    Xw = o.kweights_apply(X, labels, qstride, w)
    for h in range(3):                            # w constant along the one-sided label g
        for i in range(2):
            for g in range(4):
                off = h + 3 * i + 6 * h + 18 * g
                assert Fraction(Xw.buf[off]) == Fraction(X.buf[off]) * Fraction(2) ** w[h]
    gx, gy = kw_gain_brute(X, Y, C, 8, "RN", "A", labels, qstride, w)
    assert rep["gain"] == gx + gy

    # --- several partners (IR6): X = Bov kcQ is the plan's B of ldQ,kcQ->ldkc and of
    # aiQ,kcQ->aikc; union extrema and G = min_p G_p; a partner over other labels is rejected
    for trial in range(30):
        o_, v_, q_ = 2, 3, rng.randrange(3, 9)
        cen = [rng.randrange(-30, 30) for _ in range(q_)]

        def bt(ext, lab, off):
            n_ = math.prod(ext)
            st = [math.prod(ext[:t]) for t in range(len(ext))]
            vals = [kw_rand_entry(rng, cen[(x // st[-1]) % q_] + off) for x in range(n_)]
            return o.Tensor(vals, 0, o.Desc(ext, st, lab))
        Xt = bt([o_, v_, q_], ["k", "c", "Q"], 0)
        Y1 = bt([o_, v_, q_], ["l", "d", "Q"], rng.randrange(-20, 21))
        Y2 = bt([v_, o_, q_], ["a", "i", "Q"], rng.randrange(-20, 21))
        C1 = o.Desc([o_, v_, o_, v_], [1, o_, o_ * v_, o_ * o_ * v_], ["l", "d", "k", "c"])
        C2 = o.Desc([v_, o_, o_, v_], [1, v_, v_ * o_, v_ * o_ * o_], ["a", "i", "k", "c"])
        N1, N2 = rng.choice([6, 8, 14]), rng.choice([8, 12, 20])
        ps = [o.KwPartner(Y1, C1, N1, "RN", "B"), o.KwPartner(Y2, C2, N2, "TRUNC", "B")]
        db = rng.choice([0, 2, 3])
        w, rep = o.kweights(Xt, ps, deadband=db)
        fin = lambda x: math.isfinite(x) and x != 0.0  # noqa: E731
        xs = [[x for t, x in enumerate(Xt.buf) if t // (o_ * v_) == q and fin(x)]
              for q in range(q_)]
        ys = [[x for T in (Y1, Y2) for t, x in enumerate(T.buf) if t // (o_ * v_) == q and fin(x)]
              for q in range(q_)]
        wb, _, _ = kw_brute(xs, ys, db, 127)
        assert w == wb and rep["labels"] == ["Q"]
        Gs = []
        for p in ps:
            gx, gy = kw_gain_brute(Xt, p.Y, p.C, p.N, p.rounding, "B", ["Q"], {"Q": 1}, w)
            Gs.append(None if gx is None or gy is None else gx + gy)
        assert [d["G"] for d in rep["pairs"]] == Gs
        dG = [g for g in Gs if g is not None]
        assert rep["gain"] == (min(dG) if dG else o.INT32_MIN)
        assert rep["guard"] == (1 if not dG or min(dG) >= 3 else 0)
        cnt["multi"] += 1
    # --- the remaining views: a swapped single-partner GEMM (column-major C, X = A, so the
    # post-swap X is the plan's B) and an unswapped partner with X = B (row-major C). The
    # report names the caller's A rows / B columns and does not depend on C's layout.
    rep_fields = ("guard", "gain", "gain_row_min", "gain_col_min", "median", "num_weighted",
                  "max_abs_w", "clamped")
    for trial in range(40):
        m, n, k = rng.randrange(2, 4), rng.randrange(2, 4), rng.randrange(2, 10)
        cen = [rng.randrange(-40, 40) for _ in range(k)]
        A = [[kw_rand_entry(rng, cen[h]) for h in range(k)] for _ in range(m)]
        B = [[kw_rand_entry(rng, cen[h] + rng.randrange(-30, 31)) for _ in range(n)]
             for h in range(k)]
        db, N, rnd = rng.choice([0, 2, 3]), rng.choice([6, 8, 14]), rng.choice(["RN", "TRUNC"])
        TA, TB, Crow = o.gemm_tensors(A, B)
        Ccol = o.Desc([m, n], [1, m], ["i", "j"])
        assert o.lower(TA.desc, TB.desc, Ccol).swapped
        assert not o.lower(TA.desc, TB.desc, Crow).swapped
        fin = lambda x: math.isfinite(x) and x != 0.0  # noqa: E731
        a_at = [[A[i][h] for i in range(m) if fin(A[i][h])] for h in range(k)]
        b_at = [[B[h][j] for j in range(n) if fin(B[h][j])] for h in range(k)]
        # (a) X = A, swapped
        wa, ra = o.kweights(TA, [o.KwPartner(TB, Ccol, N, rnd, "A")], deadband=db)
        wr, rr = o.kweights(TA, [o.KwPartner(TB, Crow, N, rnd, "A")], deadband=db)
        assert wa == wr and all(ra[f] == rr[f] for f in rep_fields), trial
        assert wa == kw_brute(a_at, b_at, db, 127)[0]
        gx, gy = kw_gain_brute(TA, TB, Ccol, N, rnd, "A", ra["labels"], ra["qstride"], wa)
        gp = None if gx is None or gy is None else gx + gy
        assert ra["gain"] == (o.INT32_MIN if gp is None else gp)
        if gp is not None:
            assert (ra["gain_row_min"], ra["gain_col_min"]) == (gx, gy)    # X = caller's A
        # (b) X = B, unswapped
        wb, rb = o.kweights(TB, [o.KwPartner(TA, Crow, N, rnd, "B")], deadband=db)
        assert rb["labels"] == ["h"] and wb == kw_brute(b_at, a_at, db, 127)[0]
        gx, gy = kw_gain_brute(TB, TA, Crow, N, rnd, "B", rb["labels"], rb["qstride"], wb)
        gp = None if gx is None or gy is None else gx + gy
        assert rb["gain"] == (o.INT32_MIN if gp is None else gp)
        assert rb["guard"] == (1 if gp is None or gp >= 3 else 0)
        if gp is not None:
            assert (rb["gain_row_min"], rb["gain_col_min"]) == (gy, gx)    # X = caller's B
        cnt["views"] += 1

    Y3 = o.Tensor([1.0] * (v_ * v_ * q_), 0, o.Desc([v_, v_, q_], [1, v_, v_ * v_], ["a", "c", "Q"]))
    C3 = o.Desc([v_, o_], [1, v_], ["a", "k"])
    try:
        o.kweights(Xt, ps + [o.KwPartner(Y3, C3, 8, "RN", "B")])
        raise AssertionError("partners over different shared-K labels accepted")
    except o.InvalidValue:
        pass

    # --- fixtures: invariance, determinism, L5c in exact rationals, CRT precondition and
    # z = sum a'b' on the weighted operands, x unchanged, DIRECT bitwise unchanged
    s_found = {"guard0": False}
    for fam in ("decay_opp", "decay_same", "opp_nonsep", "outliers", "phi4", "uniform"):
        for db in (0, 3):
            m, n, k = 4, 3, 30
            A, B = kw_fixture(fam, m, n, k, rng)
            N, rnd = rng.choice([(6, "RN"), (8, "TRUNC"), (14, "RN")])
            w, rep = o.kweights_gemm(A, B, N, rnd, deadband=db)
            assert o.kweights_gemm(A, B, N, rnd, deadband=db) == (w, rep)   # determinism
            perm = list(range(k))
            rng.shuffle(perm)
            wp, rp = o.kweights_gemm([[r[p] for p in perm] for r in A], [B[p] for p in perm],
                                     N, rnd, deadband=db)
            assert wp == [w[p] for p in perm]
            for f in ("guard", "gain", "median", "num_weighted", "max_abs_w", "clamped"):
                assert rp[f] == rep[f], f
            Aw = [[math.ldexp(x, w[h]) for h, x in enumerate(r)] for r in A]
            Bw = [[math.ldexp(x, -w[h]) for x in B[h]] for h in range(k)]
            G = rep["gain"]
            s2 = 1 + Fraction(k, 2**60)
            for i in range(m):
                for j in range(n):
                    bj, bwj = [B[h][j] for h in range(k)], [Bw[h][j] for h in range(k)]
                    assert o.exact_dot(A[i], bj) == o.exact_dot(Aw[i], bwj)       # L5a
                    lhs = kw_frac_norm2(Aw[i]) * kw_frac_norm2(bwj)
                    rhs = kw_frac_norm2(A[i]) * kw_frac_norm2(bj)
                    assert lhs < 16 * s2**2 * Fraction(4) ** (-G) * rhs            # L5c, any G
                    if G >= 3:
                        assert lhs < rhs
                    cnt["l5c_pairs"] += 1
            if rep["guard"] == 0:
                s_found["guard0"] = True
            t = {}
            D = o.contract(Aw, Bw, [[0.0] * n for _ in range(m)], 1.0, 0.0, N, rnd, trace=t)
            for i in range(m):
                for j in range(n):
                    qa, qb = t["QA"][i], [t["QB"][j][h] for h in range(k)]
                    assert sum(abs(o.qvalue(a) * o.qvalue(b)) for a, b in zip(qa, qb)) <= t["plan"].H
                    assert t["z"][i][j] == sum(o.qvalue(a) * o.qvalue(b) for a, b in zip(qa, qb))
                    cnt["crt_outputs"] += 1
            TA, TB, C = o.gemm_tensors(A, B)
            TAw, TBw, _ = o.gemm_tensors(Aw, Bw)
            d0 = o.contract_tensor(TA, TB, o.Tensor([0.0] * (m * n), 0, C), 1.0, 0.0, N, rnd,
                                   mode=o.DIRECT)
            d1 = o.contract_tensor(TAw, TBw, o.Tensor([0.0] * (m * n), 0, C), 1.0, 0.0, N, rnd,
                                   mode=o.DIRECT)
            assert all(same_bits(x, y) for x, y in zip(d0, d1))    # every product unchanged
            del D

    # --- ZERO_ON_FAIL, guard off, undefined G, validation, NOT_SUPPORTED
    for seed in range(200):
        r2 = random.Random(seed)
        A, B = kw_fixture("phi4", 5, 5, 24, r2)
        w, rep = o.kweights_gemm(A, B, 8, deadband=0)
        if rep["guard"] == 0:
            wz, rz = o.kweights_gemm(A, B, 8, deadband=0, flags=o.KW_GUARD | o.KW_ZERO_ON_FAIL)
            assert wz == [0] * 24 and rz["guard"] == 0 and rz["gain"] == rep["gain"]
            assert rz["num_weighted"] == 0 and rz["max_abs_w"] == 0
            assert rz["clamped"] == sum(x != 0 for x in rep["w0"])
            break
    else:
        raise AssertionError("no failing guard found for ZERO_ON_FAIL")
    w2, r2_ = o.kweights_gemm(A, B, 8, deadband=0, flags=0)
    assert w2 == w and r2_["guard"] == -1 and r2_["gain"] == o.INT32_MIN
    w3, r3 = o.kweights_gemm([[0.0] * 6] * 2, [[1.0] * 2 for _ in range(6)], 8)
    assert r3["guard"] == 1 and r3["gain"] == o.INT32_MIN and r3["median"] == o.INT32_MIN
    assert w3 == [0] * 6
    for bad in (dict(deadband=-1), dict(max_abs=0), dict(max_abs=128), dict(flags=4),
                dict(flags=o.KW_ZERO_ON_FAIL)):
        try:
            o.kweights_gemm(A, B, 8, **bad)
            raise AssertionError(f"accepted {bad}")
        except o.InvalidValue:
            pass
    Xg = o.Tensor([1.0, 2.0], 0, o.Desc([1, 2], [2, 1], ["i", "g"]))  # one-sided K only
    Yg = o.Tensor([1.0, 3.0], 0, o.Desc([2], [1], ["j"]))
    for call in (lambda: o.kweights_gemm([[1.0]], [[1.0]], 8),                  # k = 1
                 lambda: o.kweights(Xg, [o.KwPartner(Yg, o.Desc([1, 2], [2, 1], ["i", "j"]),
                                                     8)])):                      # k_s = 1
        try:
            call()
            raise AssertionError("k <= 1 / k_s <= 1 accepted")
        except o.NotSupported:
            pass
    RESULTS["kweights"] = (f"rule cases {cnt['rule']} (FP64 clamp binding {cnt['clamped_fp64']}"
                           f"x, max_abs {cnt['clamped_max_abs']}x), guard pairs "
                           f"{cnt['guard_pairs']}, multi-partner {cnt['multi']}, swapped / "
                           f"X = B views {cnt['views']}, L5c pairs "
                           f"{cnt['l5c_pairs']}, CRT outputs {cnt['crt_outputs']}, failing "
                           f"guard seen on fixtures: {s_found['guard0']}")


def seg_band_tensor(A, B, Cflat, alpha, beta, N, rnd, b0, b1, trace=None):
    """One band of the recipe as the library runs it (DESIGN §3.8 step 1): contract_tensor on
    the sub-view of row-major A (m x k) and B (k x n), K's extent cut to b1 - b0 and both base
    pointers advanced by b0 x K's stride; C row-major m x n. Returns C's new flat buffer."""
    m, n, k = len(A), len(B[0]), len(B)
    i, j, kk = 1, 2, 3
    Ad = o.Desc([m, b1 - b0], [k, 1], [i, kk])
    Bd = o.Desc([b1 - b0, n], [n, 1], [kk, j])
    Cd = o.Desc([m, n], [n, 1], [i, j])
    return o.contract_tensor(o.Tensor([v for r in A for v in r], b0, Ad),
                             o.Tensor([v for r in B for v in r], b0 * n, Bd),
                             o.Tensor(Cflat, 0, Cd), alpha, beta, N, rnd, trace=trace)


def seg_library(A, B, C, N, rnd, bounds, alpha=1.0, beta=0.0):
    """The recipe's calls through the library's front end: seg_band_tensor per band, band 1
    with (alpha, beta), later bands with (alpha, 1), C's buffer chained. Returns (C_S as an
    m x n list, the per-band dispatch kinds)."""
    m, n = len(A), len(B[0])
    Cf, kinds = [v for r in C for v in r], []
    for s, (b0, b1) in enumerate(zip(bounds, bounds[1:])):
        t = {}
        Cf = seg_band_tensor(A, B, Cf, alpha, beta if s == 0 else 1.0, N, rnd, b0, b1, t)
        kinds.append(t["kind"])
    return [Cf[i * n:(i + 1) * n] for i in range(m)], kinds


def seg_compose(A, B, C, N, rnd, bounds, alpha=1.0, beta=0.0):
    """Independent composition of the K-segmentation recipe: each band's product D_s from a
    plain library call on the band's sub-view (seg_band_tensor, alpha = 1, beta = 0: GEMM, or
    DIRECT for a K-empty band of k_s = 1), E_s = RN(alpha D_s), and the accumulation by exact
    rationals and one correct rounding (round_fraction): C_1 = RN(beta C + E_1) (or E_1 for
    beta = 0), C_s = RN(C_{s-1} + E_s). Returns (C_S, the per-band D lists)."""
    m, n = len(A), len(B[0])
    Ds, out = [], None
    for b0, b1 in zip(bounds, bounds[1:]):
        Df = seg_band_tensor(A, B, [0.0] * (m * n), 1.0, 0.0, N, rnd, b0, b1)
        D = [Df[i * n:(i + 1) * n] for i in range(m)]
        Ds.append(D)
        E = [[x if alpha == 1.0 else o.round_fraction(fr(alpha) * fr(x)) for x in r] for r in D]
        if out is None:
            out = E if beta == 0.0 else \
                [[o.round_fraction(fr(beta) * fr(C[i][j]) + fr(E[i][j])) for j in range(n)]
                 for i in range(m)]
        else:
            out = [[o.round_fraction(fr(out[i][j]) + fr(E[i][j])) for j in range(n)]
                   for i in range(m)]
    return out, Ds


def test_segments():
    """(13) K-segmentation (NOTES-C1 §4.4, stage 3; DESIGN §3.8 "Segmented accumulation"):
    oracle.contract_segments against the recipe's calls through contract_tensor on moved
    sub-views (seg_library) and against an independent composition (seg_compose), S = 1
    bitwise equal to contract(), segment_bounds against the array_split rule, each band's
    dispatch (a K-empty band of k_s = 1 runs DIRECT, as the library's), each GEMM band's sigma
    from the band alone and its z = sum a'b' with the CRT precondition, PROOFS L7's proof
    skeleton in exact rationals (every band's L3a l1 bound, 0 for a DIRECT band, plus u|D_s|,
    plus gamma_{S-1} sum |D_s|), determinism across chunk lengths and g, alpha / beta and an
    unread C (also a K-empty first band with beta not a power of two: one fma), alpha = 0 with
    unread A and B, band-local flags, the per-band RN acceptance, the decay_opp gain,
    validation."""
    rng = random.Random(7303)
    cnt = {"cases": 0, "outputs": 0, "bands": 0, "direct": 0, "l7_tight": Fraction(0)}
    # --- segment_bounds: the array_split rule (the first k mod S bands one longer)
    for k in range(1, 41):
        for S in range(1, k + 1):
            bd = o.segment_bounds(k, S)
            lens = [b1 - b0 for b0, b1 in zip(bd, bd[1:])]
            assert bd[0] == 0 and bd[-1] == k and len(lens) == S
            assert lens == [k // S + (1 if s < k % S else 0) for s in range(S)]
    for bad in ((5, 0), (5, 6), (0, 1)):
        try:
            o.segment_bounds(*bad)
            raise AssertionError(f"segment_bounds{bad} accepted")
        except o.InvalidValue:
            pass

    # --- random fixtures: composition, per-band sigma / z / CRT, L7 skeleton, determinism
    fams = ("uniform", "decay_same", "decay_opp", "opp_nonsep", "outliers", "phi4")
    for trial in range(48):
        fam = fams[trial % len(fams)]
        m, n, k = rng.randrange(1, 4), rng.randrange(1, 4), rng.randrange(4, 41)
        A, B = kw_fixture(fam, m, n, k, rng)
        N, rnd = rng.choice([3, 4, 6, 8, 14, 20]), rng.choice(["RN", "TRUNC"])
        S = rng.randrange(1, 5)
        bounds = o.segment_bounds(k, S) if trial % 2 == 0 else \
            [0] + sorted(rng.sample(range(1, k), S - 1)) + [k]
        t = {}
        R = o.contract_segments(A, B, [[0.0] * n for _ in range(m)], N, rnd, bounds, trace=t)
        Rc, Ds = seg_compose(A, B, None, N, rnd, bounds)
        Rl, kinds = seg_library(A, B, [[0.0] * n for _ in range(m)], N, rnd, bounds)
        assert all(same_bits(x, y) for r1, r2 in zip(R, Rc) for x, y in zip(r1, r2)), trial
        assert all(same_bits(x, y) for r1, r2 in zip(R, Rl) for x, y in zip(r1, r2)), trial
        assert t["bounds"] == bounds and len(t["segments"]) == S and t["partial"][-1] == R
        assert [ts["kind"] for ts in t["segments"]] == kinds == \
            ["DIRECT" if b1 - b0 == 1 else "GEMM" for b0, b1 in zip(bounds, bounds[1:])]
        if S == 1:
            R1 = o.contract(A, B, [[0.0] * n for _ in range(m)], 1.0, 0.0, N, rnd)
            assert all(same_bits(x, y) for r1, r2 in zip(R, R1) for x, y in zip(r1, r2))
        for chunk, g in ((1, 1), (3, None), (7, 2)):
            Rd = o.contract_segments(A, B, [[0.0] * n for _ in range(m)], N, rnd, bounds,
                                     chunk=chunk, g=min(g or N, N))
            assert all(same_bits(x, y) for r1, r2 in zip(R, Rd) for x, y in zip(r1, r2))
        Bt = [[B[h][j] for h in range(k)] for j in range(n)]
        u = U
        gam = Fraction(S - 1) * u / (1 - (S - 1) * u)
        delta = Fraction(1, 2) if rnd == "RN" else Fraction(1)
        for s, (b0, b1) in enumerate(zip(bounds, bounds[1:])):
            ts, ks = t["segments"][s], b1 - b0
            cnt["bands"] += 1
            if ks == 1:                   # K-empty: D_s = fma(a, b, +0) = RN(a b), no plan
                assert all(same_bits(Ds[s][i][j], o.fma(A[i][b0], B[b0][j], 0.0))
                           for i in range(m) for j in range(n))
                cnt["direct"] += 1
                continue
            plan = ts["plan"]
            assert plan.k == ks
            for i in range(m):
                assert ts["sigma"][i] == o.scale_vector(A[i][b0:b1], o.Plan(N, ks, rnd))[0]
            for j in range(n):
                assert ts["tau"][j] == o.scale_vector(Bt[j][b0:b1], o.Plan(N, ks, rnd))[0]
            for i in range(m):
                for j in range(n):
                    qa, qb = ts["QA"][i], ts["QB"][j]
                    assert sum(abs(o.qvalue(a) * o.qvalue(b)) for a, b in zip(qa, qb)) <= plan.H
                    assert ts["z"][i][j] == sum(o.qvalue(a) * o.qvalue(b) for a, b in zip(qa, qb))
        # L7's proof skeleton, exact: |C_S - x| <= sum_s (L3a_s + u|D_s|) + gamma sum_s |D_s|
        for i in range(m):
            for j in range(n):
                x = sum(fr(a) * fr(b) for a, b in zip(A[i], Bt[j]))
                rhs, sumD = Fraction(0), Fraction(0)
                for s, (b0, b1) in enumerate(zip(bounds, bounds[1:])):
                    ts = t["segments"][s]
                    if b1 - b0 == 1:      # DIRECT: y_s = x_s, only the rounding u|D_s|
                        l3a = Fraction(0)
                    else:
                        sg, ta = ts["sigma"][i], ts["tau"][j]
                        l1a = sum(abs(fr(v)) for v in A[i][b0:b1])
                        l1b = sum(abs(fr(v)) for v in Bt[j][b0:b1])
                        l3a = delta * (Fraction(2) ** -ta * l1a + Fraction(2) ** -sg * l1b) + \
                            (b1 - b0) * delta ** 2 * Fraction(2) ** -(sg + ta)
                    Dij = abs(fr(Ds[s][i][j]))
                    rhs += l3a + u * Dij
                    sumD += Dij
                rhs += gam * sumD
                err = abs(fr(R[i][j]) - x)
                assert err <= rhs, (trial, i, j)
                if rhs:
                    cnt["l7_tight"] = max(cnt["l7_tight"], err / rhs)
                cnt["outputs"] += 1
        cnt["cases"] += 1

    # --- alpha / beta: band 1 carries the caller's beta, later bands beta = 1; C unread at
    # beta = 0; K-empty bands (k_s = 1) first, last and adjacent
    for trial in range(16):
        m, n, k = 2, 3, rng.randrange(6, 30)
        A, B = kw_fixture(rng.choice(fams), m, n, k, rng)
        C0 = [[rng.uniform(-1, 1) for _ in range(n)] for _ in range(m)]
        bounds = rng.choice([o.segment_bounds(k, rng.randrange(2, 5)), [0, 1, k],
                             [0, k - 1, k], [0, 1, 2, k], [0, 3, 4, k]])
        alpha, beta = rng.choice([(1.0, 1.0), (0.375, 0.0), (3.0, -0.5), (1.0, 2.0 ** -40)])
        N, rnd = rng.choice([4, 8, 14]), rng.choice(["RN", "TRUNC"])
        Cin = Poison(m) if beta == 0.0 else C0
        R = o.contract_segments(A, B, Cin, N, rnd, bounds, alpha=alpha, beta=beta)
        Rc, _ = seg_compose(A, B, C0, N, rnd, bounds, alpha, beta)
        Rl, _ = seg_library(A, B, C0, N, rnd, bounds, alpha, beta)
        assert all(same_bits(x, y) for r1, r2 in zip(R, Rc) for x, y in zip(r1, r2)), trial
        assert all(same_bits(x, y) for r1, r2 in zip(R, Rl) for x, y in zip(r1, r2)), trial
    # a K-empty first band with a beta that is not a power of two: C_1 = fma(beta, C, E_1),
    # one rounding; RN(RN(beta C) + E_1) differs on some outputs here, so the check can fail
    # (final review of C1/C2: every beta above is 0, 1 or a power of two)
    rb, twice = random.Random(7311), 0
    for beta in (0.3, 3.0, -0.7):
        for alpha in (1.0, 0.375):
            for first in ([0, 1], [0, 1, 2]):
                m, n, k = 3, 4, rb.randrange(6, 20)
                A, B = kw_fixture(rb.choice(fams), m, n, k, rb)
                C0 = [[rb.uniform(-1, 1) for _ in range(n)] for _ in range(m)]
                bounds = first + [k]
                N, rnd = rb.choice([4, 8, 14]), rb.choice(["RN", "TRUNC"])
                R = o.contract_segments(A, B, C0, N, rnd, bounds, alpha=alpha, beta=beta)
                Rc, _ = seg_compose(A, B, C0, N, rnd, bounds, alpha, beta)
                Rl, _ = seg_library(A, B, C0, N, rnd, bounds, alpha, beta)
                assert all(same_bits(x, y) for r1, r2 in zip(R, Rc) for x, y in zip(r1, r2))
                assert all(same_bits(x, y) for r1, r2 in zip(R, Rl) for x, y in zip(r1, r2))
                for i in range(m):
                    for j in range(n):
                        D = o.fma(A[i][0], B[0][j], 0.0)
                        E = D if alpha == 1.0 else o.mul(alpha, D)
                        twice += not same_bits(o.fma(beta, C0[i][j], E),
                                               o.fma(1.0, o.mul(beta, C0[i][j]), E))
    assert twice > 0, "a two-rounding beta step would pass"

    # --- a K-empty band runs DIRECT as in the library (independent review of stage 3, MF1):
    # k = 1 at N = 3 is fma(0.1, 0.3, +0), not the emulated 0.029997557401657104
    t = {}
    R = o.contract_segments([[0.1]], [[0.3]], Poison(1), 3, "RN", [0, 1], trace=t)
    Rl, kinds = seg_library([[0.1]], [[0.3]], [[0.0]], 3, "RN", [0, 1])
    assert same_bits(R[0][0], o.fma(0.1, 0.3, 0.0)) and same_bits(R[0][0], Rl[0][0])
    assert t["segments"][0]["kind"] == kinds[0] == "DIRECT"
    assert not same_bits(R[0][0], o.contract([[0.1]], [[0.3]], None, 1.0, 0.0, 3)[0][0])
    A, B = [[0.1, 0.7, -0.2, 0.5]], [[0.9], [-0.3], [0.6], [0.25]]
    for bounds in ([0, 1, 4], [0, 3, 4], [0, 1, 2, 3, 4]):
        R = o.contract_segments(A, B, [[0.0]], 3, "RN", bounds)
        Rl, kinds = seg_library(A, B, [[0.0]], 3, "RN", bounds)
        assert same_bits(R[0][0], Rl[0][0]), (bounds, R, Rl)
    # alpha = 0: A and B are not read (None, shapes given), C <- RN(beta C) or +0
    C0 = [[0.75, -3.0], [2.0 ** -1074, 5.0]]
    for beta in (0.0, -2.0, 1.0):
        for bounds in ([0, 2, 5], [0, 1, 5], [0, 4, 5]):
            Cin = Poison(2) if beta == 0.0 else C0
            R = o.contract_segments(None, None, Cin, 8, "RN", bounds, alpha=0.0, beta=beta,
                                    m=2, n=2, k=5)
            want = [[(0.0 if beta == 0.0 else o.mul(beta, c)) for c in r] for r in C0]
            assert all(same_bits(x, y) for r1, r2 in zip(R, want) for x, y in zip(r1, r2))

    # --- band-local flags: an Inf in band 2 makes that band native, band 1 stays emulated
    A = [[0.5, -0.25, 0.125, 1.0, math.inf, 2.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]
    B = [[1.0, -1.0], [0.5, 0.25], [2.0, 1.0], [1.0, 1.0], [0.0, 1.0], [1.0, -2.0]]
    t = {}
    R = o.contract_segments(A, B, [[0.0] * 2 for _ in range(2)], 8, "RN", [0, 3, 6], trace=t)
    assert t["segments"][0]["fA"] == [False, False] and t["segments"][1]["fA"] == [True, False]
    D1 = o.contract([r[:3] for r in A], B[:3], [[0.0] * 2] * 2, 1.0, 0.0, 8)[0]
    for j in range(2):
        nat = o.native_dot(A[0][3:], [B[h][j] for h in range(3, 6)])
        want = o.fma(1.0, D1[j], nat)
        assert same_bits(R[0][j], want), (R[0][j], want)
    assert math.isnan(R[0][0]) and R[0][1] == math.inf     # Inf * 0 in column 0, as natively

    # --- RN acceptance is per band: k = 32042 > rn_feasible_kmax(2) = 32041 is rejected
    # whole at N = 2 and accepted as two bands of 16021
    k = 32042
    a = [[(1.0 + h % 7) * 2.0 ** -(h % 5) for h in range(k)]]
    b = [[(-1.0) ** h * (1.0 + h % 3)] for h in range(k)]
    try:
        o.contract(a, b, [[0.0]], 1.0, 0.0, 2, "RN")
        raise AssertionError("N = 2 RN accepted k = 32042")
    except o.NotSupported:
        pass
    R = o.contract_segments(a, b, [[0.0]], 2, "RN", [0, 16021, k])
    Rc, _ = seg_compose(a, b, None, 2, "RN", [0, 16021, k])
    assert same_bits(R[0][0], Rc[0][0])

    # --- the gain on banded anti-correlated data (NOTES-C1 §2.7): max normwise error relative
    # to the plain norms, decay_opp, k = 240, N = 10: S = 4 bands below the unsegmented call
    rng2 = random.Random(11)
    m, n, k = 3, 3, 240
    A, B = kw_fixture("decay_opp", m, n, k, rng2)
    Bt = [[B[h][j] for h in range(k)] for j in range(n)]

    def max_nw(R):
        worst = Fraction(0)
        for i in range(m):
            for j in range(n):
                x = sum(fr(p) * fr(q) for p, q in zip(A[i], Bt[j]))
                na2 = sum(fr(v) ** 2 for v in A[i])
                nb2 = sum(fr(v) ** 2 for v in Bt[j])
                worst = max(worst, (fr(R[i][j]) - x) ** 2 / (na2 * nb2))
        return float(worst) ** 0.5
    e1 = max_nw(o.contract(A, B, [[0.0] * n for _ in range(m)], 1.0, 0.0, 10, "RN"))
    e4 = max_nw(o.contract_segments(A, B, [[0.0] * n for _ in range(m)], 10, "RN",
                                    o.segment_bounds(k, 4)))
    assert e4 * 100 < e1, (e1, e4)

    # --- validation
    A, B = [[1.0] * 4], [[1.0] for _ in range(4)]
    for bad in ([0, 0, 4], [1, 4], [0, 3], [0, 3, 2, 4], [0], [0, 2, 5], [0, 2.0, 4],
                [0, "2", 4], 4):
        try:
            o.contract_segments(A, B, [[0.0]], 8, "RN", bad)
            raise AssertionError(f"bounds {bad} accepted")
        except o.InvalidValue:
            pass
    try:
        o.contract_segments([[]], [], [[0.0]], 8, "RN", k=0)
        raise AssertionError("k = 0 accepted")
    except o.InvalidValue:
        pass
    for kw in ({"N": 1}, {"N": 21}, {"rounding": "RZ"}, {"g": 9}):   # as each band's call,
        args = {"N": 8, "rounding": "RN", **kw}                      # also with k_s = 1 only
        for bounds in ([0, 2, 4], [0, 1, 2, 3, 4]):
            try:
                o.contract_segments(A, B, [[0.0]], args["N"], args["rounding"], bounds,
                                    g=kw.get("g"))
                raise AssertionError(f"{kw} accepted")
            except o.InvalidValue:
                pass
    assert cnt["direct"] > 0, "no K-empty band among the random fixtures"
    RESULTS["segments"] = (f"{cnt['cases']} cases ({cnt['bands']} bands, {cnt['direct']} "
                           f"K-empty / DIRECT, {cnt['outputs']} outputs; "
                           f"max err / L7 skeleton bound {float(cnt['l7_tight']):.3f}), "
                           f"decay_opp N = 10 max normwise {e1:.2e} unsegmented vs {e4:.2e} at "
                           f"S = 4")


def sigma_extremes():
    """Theoretical sigma range (§3.2 step 5): k=1 row holding the least subnormal at N=20
    (largest sigma); k = 2^40 rows of values just below 2^1024 at N=2, TRUNC (smallest)."""
    hi = o.scale_vector([5e-324], o.Plan(20, 1, "TRUNC"))[0]
    hi_rn = o.scale_vector([5e-324], o.Plan(20, 1, "RN"))[0]
    # emulate a huge-k row via S directly: S = k * ceil(x^2 2^60), x just below 2
    x = 1.7976931348623157e308
    pl = o.Plan(2, 1, "TRUNC")
    lo = {}
    for lk in (17, 30, 40, 62):
        kk = 2**lk
        m_, e_ = o.dyadic(x)
        gamma = o.ilogb(x)
        term = -((-(m_ * m_)) >> -(2 * (e_ - gamma) + o.F))
        u = o.largest_u(kk * term, (pl.T**2) << o.F)
        lo[lk] = u - gamma
    return hi, hi_rn, lo


def test_lazy_lower():
    """lower(..., build_vec=False): same results as the eager lowering, vectors built only
    on access and identical; a legal 2^31-row descriptor lowers in O(rank) time and memory
    (NOTES-M2M3 issue 8: the eager lists needed tens of GB)."""
    import tracemalloc
    rng = random.Random(83)
    fields = ("m", "n", "k", "b", "swapped", "order", "fused", "stride", "first", "ext")
    compared = 0
    for _ in range(300):
        A, B, C = rand_desc_triple(rng)
        for mode in (o.EMULATE, o.DIRECT):
            try:
                ve = o.lower(A, B, C, mode)
            except (o.InvalidValue, o.NotSupported) as ex:
                try:
                    o.lower(A, B, C, mode, build_vec=False)
                except type(ex) as ex2:
                    assert str(ex2) == str(ex)
                else:
                    raise AssertionError("lazy lowering accepted a rejected descriptor")
                continue
            vl = o.lower(A, B, C, mode, build_vec=False)
            for f in fields:
                assert getattr(vl, f) == getattr(ve, f), f
            if not ve.empty_output():
                assert isinstance(vl.vec, o.LazyVecs) and not vl.vec.built()
                assert list(vl.vec) == list(ve.vec) == list(o.GemmView.VEC_ORDER)
                assert vl.vec["C_col"] == ve.vec["C_col"] and vl.vec.built() == {"C_col"}
                assert vl.vec_region() == ve.vec_region() and dict(vl.vec) == ve.vec
                compared += 1
            else:
                assert vl.vec == ve.vec == {}
    assert compared > 100, compared

    # Legal huge descriptors: 'ik,kj->ij' with m = 2^31 - 128 (EMULATE, ON the GemmCoord
    # limit) and m = 2^31 (DIRECT; EMULATE rejects it at row 5), n = 3, k = 4.
    i, j, kk = 1, 2, 3
    budget_bytes, budget_s = 4 * 2**20, 2.0
    for m, mode in ((2**31 - 128, o.EMULATE), (2**31, o.DIRECT), (2**31 - 127, o.EMULATE)):
        A = o.Desc([m, 4], [4, 1], [i, kk])
        B = o.Desc([4, 3], [1, 4], [kk, j])
        C = o.Desc([m, 3], [3, 1], [i, j])
        tracemalloc.start()
        t1 = time.perf_counter()
        try:
            v = o.lower(A, B, C, mode, build_vec=False)
            st = "SUCCESS"
        except o.InvalidValue:
            v, st = None, "INVALID_VALUE"
        dt = time.perf_counter() - t1
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        want = "INVALID_VALUE" if (mode == o.EMULATE and m > o.GEMM_M_MAX) else "SUCCESS"
        assert st == want, (m, mode, st)
        assert peak <= budget_bytes and dt <= budget_s, (m, mode, peak, dt)
        if v is not None:
            assert (v.m, v.n, v.k, v.b, v.swapped) == (m, 3, 4, 1, False)
            assert not v.vec.built() and len(v.vec) == 9
            # small vectors are still available, built on access only
            assert v.vec["C_col"] == [0, 1, 2] and v.vec["A_k"] == [0, 1, 2, 3]
            assert v.vec.built() == {"C_col", "A_k"}
        RESULTS.setdefault("lazy_lower", []).append(
            f"m={m} {mode}: {st}, peak {peak / 1024:.1f} KiB, {dt * 1e3:.2f} ms")


def test_pieces():
    """(14) §6b.12 packing in pieces and contracting without the FP64 data (issue 82)."""
    rng = random.Random(82)
    st = {"fills": 0, "pieces": 0, "boxes": 0, "refused": 0, "missing_rows": 0, "nodata": 0,
          "nan": 0, "kept": 0, "partner_nan": 0, "both": 0, "batch": 0, "fmt2": 0}

    def flat(T, idx):                                # element address from mode indices
        return T.base + sum(s * i for s, i in zip(T.desc.stride, idx))

    def cut(T, start, extent):
        """The box as its own tensor: a random layout (mode order, signs, gaps), NaN in the gaps."""
        nm = len(extent)
        stride, acc = [0] * nm, 1
        for d in rng.sample(range(nm), nm):
            stride[d] = acc * rng.choice((1, -1))
            acc = acc * extent[d] + rng.choice((0, 0, 1))
        base = sum(-s * (e - 1) for s, e in zip(stride, extent) if s < 0)
        P = o.Tensor([math.nan] * (acc + 1), base, o.Desc(extent, stride, T.desc.label))
        for idx in itertools.product(*(range(e) for e in extent)):
            P.buf[flat(P, idx)] = T.buf[flat(T, [a + i for a, i in zip(start, idx)])]
        return P

    def row_numbers(pd, start, extent):
        """Independent of piece_layout: the row of every element of the box, by the pack's order."""
        v, X = o.pack_lower(pd), pd.tensor
        kept = v.order["R"] + v.order["L"]
        seen = {}
        for idx in itertools.product(*(range(a, a + e) for a, e in zip(start, extent))):
            at = dict(zip(X.label, idx))
            if any(at[l] != i for l, i in zip(X.label, idx)):
                continue                              # off the diagonal of a repeated label
            rho = 0
            for l in reversed(kept):
                rho = rho * v.ext[l] + at[l]
            seen.setdefault(rho, set()).add(tuple(at[l] for l in v.order["K"]))
        return seen, v

    def legal(pd, start, extent):
        seen, v = row_numbers(pd, start, extent)
        return (all(len(ks) == v.k for ks in seen.values())
                and max(seen) - min(seen) + 1 == len(seen))

    # The rule against brute force: every box of small packs; on a refusal the proposed box is
    # legal, contains the request and lies inside every legal box that does.
    for Xd, K, L, order in ((o.Desc([2, 3, 2, 2], [1, 2, 6, 12], [1, 2, 3, 4]), [2], [4], o.ORDER_AUTO),
                            (o.Desc([2, 3, 1, 3], [9, 1, 1, 3], [1, 2, 3, 4]), [4], [], o.ORDER_AUTO),
                            (o.Desc([3, 2, 2, 2], [1, 3, 6, 12], [1, 2, 3, 4]), [1, 3], [], o.ORDER_AUTO),
                            (o.Desc([2, 2, 3], [1, 2, 4], [1, 2, 3]), [1], [2], o.ORDER_GIVEN)):
        pd = o.PackDesc(Xd, 3, "RN", order, K, L,
                        rows=[l for l in Xd.label if l not in K + L] if order == o.ORDER_GIVEN else None)
        rngs = [[(a, e) for a in range(full) for e in range(1, full - a + 1)] for full in Xd.extent]
        boxes = [([a for a, _ in bx], [e for _, e in bx]) for bx in itertools.product(*rngs)]
        good = [bx for bx in boxes if legal(pd, *bx)]
        for s, e in boxes:
            st["boxes"] += 1
            inside = [g for g in good if all(gs <= a and a + x <= gs + gx
                                             for a, x, gs, gx in zip(s, e, *g))]
            try:
                first, rows, ws = o.piece_layout(pd, s, e)
                seen, v = row_numbers(pd, s, e)
                assert (s, e) in good and first == min(seen) and rows == len(seen)
                assert 0 < ws <= v.pack_ws
            except o.PieceRefused as x:
                st["refused"] += 1
                assert (s, e) not in good and (x.start, x.extent) in inside, (s, e, x.start, x.extent)
                assert all(gs <= a and a + n <= gs + gx for g in inside
                           for a, n, gs, gx in zip(x.start, x.extent, *g)), "not the smallest"
                assert e[x.mode] < Xd.extent[x.mode] and x.extent[x.mode] == Xd.extent[x.mode]
                assert (x.reason == o.PIECE_CUTS_K) == (Xd.label[x.mode] in K)

    def split(pd):
        """A random cover of X by legal boxes: ranges of one label, single indices of the slower."""
        v, X = o.pack_lower(pd), pd.tensor
        kept = v.order["R"] + v.order["L"]
        if not kept:
            return [([0] * len(X.extent), list(X.extent))]
        at = rng.randrange(len(kept))
        cuts = sorted(rng.sample(range(1, v.ext[kept[at]]), rng.randrange(v.ext[kept[at]])))
        spans = list(zip([0] + cuts, cuts + [v.ext[kept[at]]]))
        out = []
        for lo, hi in spans:
            for slow in itertools.product(*(range(v.ext[l]) for l in kept[at + 1:])):
                bx = {l: (0, v.ext[l]) for l in v.ext}
                bx[kept[at]] = (lo, hi - lo)
                bx.update({l: (i, 1) for l, i in zip(kept[at + 1:], slow)})
                out.append(([bx[l][0] for l in X.label], [bx[l][1] for l in X.label]))
        return out

    nan = math.isnan
    for it in range(400):
        A, B, C = rand_desc_triple(rng)
        try:
            v = o.lower(A, B, C)
        except (o.InvalidValue, o.NotSupported):
            continue
        if v.empty_output() or v.k < 2:
            continue
        N, rnd, g = rng.choice((2, 5, 9)), rng.choice(("RN", "TRUNC")), 1
        fmt = rng.choice((None, o.PACK_FORMAT_A64))
        pol = None if fmt is None else 64
        bad = 0.08 if rng.random() < 0.5 else 0.0
        TA, TB, TC = tensor_for(A, rng, bad), tensor_for(B, rng, bad), tensor_for(C, rng)
        alpha, beta = rng.choice(((1.0, 0.0), (-0.75, 1.25)))
        plain = o.contract_tensor(TA, TB, TC, alpha, beta, N, rnd, g)
        tp = {}
        o.contract_tensor(TA, TB, TC, alpha, beta, N, rnd, g, trace=tp)
        view = tp["view"]

        def flagged(miss=((), ())):
            """C addresses with a flagged side; miss: rows (lambda r + rho) of the caller's A, B."""
            w = {}
            rows = (miss[1], miss[0]) if view.swapped else miss
            for lam, t in enumerate(tp["batches"]):
                for i in range(view.m):
                    for j in range(view.n):
                        w[TC.base + view.vec["C_bat"][lam] + view.vec["C_row"][i]
                          + view.vec["C_col"][j]] = (
                            bool(t["fA"][i]), bool(t["fB"][j]),
                            lam * view.m + i in rows[0] or lam * view.n + j in rows[1])
            return w

        packs = [None, None]
        for x, (Xd, Tx) in enumerate(((A, TA), (B, TB))):
            if any(lab not in Xd.label for lab in v.order["K"]):
                continue                              # partner-only K: no pack (§6b.10 #10)
            pd = o.pack_desc_for(A, B, C, o.EMULATE, x, N, rnd)
            whole = o.pack(Tx, pd, fmt=fmt)
            # a reused buffer (junk), pieces in random order, some sent twice: imd_pack's bytes
            buf = bytearray(rng.randbytes(len(whole)))
            o.pack_begin(pd, buf, fmt)
            boxes = split(pd)
            send = boxes + rng.sample(boxes, rng.randrange(len(boxes) + 1))
            rng.shuffle(send)
            for s, e in send:
                before = bytes(buf)
                o.pack_piece(cut(Tx, s, e), pd, s, buf, fmt)
                st["pieces"] += 1
                # only the bytes of the piece's own rows change
                pv = o.pack_lower(pd, fmt)
                first, rows, _ = o.piece_layout(pd, s, e, fmt)
                own = set(range(first, first + rows))
                (so, _), (fo, _), (ro, _) = pv.regs["sig"], pv.regs["flag"], pv.regs["res"]
                for p in (p for p in range(len(buf)) if buf[p] != before[p]):
                    assert p < ro + pv.N * pv.b * pv.r * pv.k_hat, "a tail byte"
                    row = (p - so) // 2 if p < fo else p - fo if p < ro else \
                        ((p - ro) // pv.k_hat) % (pv.b * pv.r)
                    assert row in own, (p, row, own)
            assert buf == whole, "begin + pieces != imd_pack"
            st["fills"] += 1
            st["batch"] += pv.b > 1
            st["fmt2"] += fmt is not None
            packs[x] = o.PackedOperand(pd, buf, fmt)
            arg = (packs[0], None) if x == 0 else (None, packs[1])

            # without X's FP64 data: NaN where a side is flagged, else the in-line bits
            none = o.Tensor(None, 0, Xd)
            ops = (none, TB) if x == 0 else (TA, none)
            got = o.contract_tensor(*ops, TC, alpha, beta, N, rnd, g, packs=arg, k_align=pol)
            w = flagged()
            for p, (q, ref) in enumerate(zip(got, plain)):
                fa, fb, _ = w.get(p, (False, False, False))
                assert nan(q) if fa or fb else same_bits(q, ref), (p, q, ref)
                mine = fa if (x == 0) != view.swapped else fb
                st["nan"] += fa or fb
                st["kept"] += p in w and not (fa or fb)
                st["partner_nan"] += (fa or fb) and not mine
            st["nodata"] += 1

            # missing pieces: NaN in every output that uses one of their rows, with and without
            # the data; the others as if complete
            hole = bytearray(rng.randbytes(len(whole)))
            o.pack_begin(pd, hole, fmt)
            lost = set(rng.sample(range(len(boxes)), rng.randint(1, len(boxes))))
            miss = set()
            for q, (s, e) in enumerate(boxes):
                if q in lost:
                    first, rows, _ = o.piece_layout(pd, s, e, fmt)
                    miss |= set(range(first, first + rows))
                else:
                    o.pack_piece(cut(Tx, s, e), pd, s, hole, fmt)
            st["missing_rows"] += len(miss)
            w = flagged((miss, ()) if x == 0 else ((), miss))
            hp = o.PackedOperand(pd, hole, fmt)
            for data in (True, False):
                got = o.contract_tensor(*((TA, TB) if data else ops), TC, alpha, beta, N, rnd, g,
                                        packs=(hp, None) if x == 0 else (None, hp), k_align=pol)
                for p, (q, ref) in enumerate(zip(got, plain)):
                    fa, fb, gone = w.get(p, (False, False, False))
                    assert nan(q) if gone or (not data and (fa or fb)) else same_bits(q, ref)

            # refused: the in-line operand without data; the packed one in mode DIRECT
            other = (TA, o.Tensor(None, 0, B)) if x == 0 else (o.Tensor(None, 0, A), TB)
            for args, mode in ((other, o.EMULATE), (ops, o.DIRECT)):
                try:
                    o.contract_tensor(*args, TC, alpha, beta, N, rnd, g, mode=mode, packs=arg,
                                      k_align=pol)
                    raise AssertionError("null data accepted")
                except o.InvalidValue:
                    pass
            # alpha = 0 reads neither, whatever is packed
            o.contract_tensor(o.Tensor(None, 0, A), o.Tensor(None, 0, B), TC, 0.0, beta, N, rnd, g)
        if None not in packs:
            got = o.contract_tensor(o.Tensor(None, 0, A), o.Tensor(None, 0, B), TC, alpha, beta, N,
                                    rnd, g, packs=tuple(packs), k_align=pol)
            w = flagged()
            assert all(nan(q) if any(w.get(p, (False,))) else same_bits(q, ref)
                       for p, (q, ref) in enumerate(zip(got, plain)))
            st["both"] += 1

    # Labels are matched by mode position. One pack of B, made in pieces, serves both operands of
    # V(a c b d) = B(a c Q) B(b d Q); then V, with equal extents of a and b, is packed in pieces
    # along b or a (ORDER_GIVEN) and read under other label numbers: R(i a b) = t(i c d) V(a c b d).
    def dense(ext, lab):                              # last mode fastest
        return o.Desc(ext, [math.prod(ext[p + 1:]) for p in range(len(ext))], lab)

    def filled(T, pd, boxes):
        out = bytearray(rng.randbytes(o.pack_lower(pd).pack_bytes))
        o.pack_begin(pd, out)
        for s, e in boxes:
            o.pack_piece(cut(T, s, e), pd, s, out)
        return o.PackedOperand(pd, out)

    a, b, c, d, q, i = range(6)
    n, nc, nq = 3, 2, 5
    TB = tensor_for(dense([n, nc, nq], [a, c, q]), rng)
    pdB = o.PackDesc(dense([n, nc, nq], [71, 72, 73]), 9, "RN", o.ORDER_AUTO, [73], [])
    pB = filled(TB, pdB, [([x, 0, 0], [1, nc, nq]) for x in range(n)])
    Vd = dense([n, nc, n, nc], [a, c, b, d])
    sides = [dense([n, nc, nq], lab) for lab in ([a, c, q], [b, d, q])]
    V0 = o.Tensor([0.0] * (n * nc) ** 2, 0, Vd)
    want = o.contract_tensor(*(o.Tensor(TB.buf, TB.base, x) for x in sides), V0, 1.0, 0.0, 9)
    got = o.contract_tensor(*(o.Tensor(None, 0, x) for x in sides), V0, 1.0, 0.0, 9, packs=(pB, pB))
    assert all(same_bits(x, y) for x, y in zip(got, want)), "one pack for both operands"
    TV = tensor_for(Vd, rng)                          # not symmetric: an exchange of a, b shows
    Tt = tensor_for(dense([4, nc, nc], [i, c, d]), rng)
    R0 = o.Tensor([0.0] * (4 * n * n), 0, dense([4, n, n], [i, a, b]))
    want = o.contract_tensor(Tt, TV, R0, 1.0, 0.0, 9)
    for rows, cutmode in (([81, 83], 2), ([83, 81], 0)):          # the slowest row label is cut
        pdV = o.PackDesc(dense([n, nc, n, nc], [81, 82, 83, 84]), 9, "RN", o.ORDER_GIVEN,
                         [84, 82], [], rows=rows)
        pV = filled(TV, pdV, [([x if p == cutmode else 0 for p in range(4)],
                               [1 if p == cutmode else e for p, e in enumerate(Vd.extent)])
                              for x in range(n)])
        got = o.contract_tensor(Tt, o.Tensor(None, 0, Vd), R0, 1.0, 0.0, 9, packs=(None, pV))
        assert all(same_bits(x, y) for x, y in zip(got, want)), "V in pieces"
        # the documented limit: modes a and b exchanged in the plan's descriptor are not detected
        ex = o.contract_tensor(Tt, o.Tensor(None, 0, o.Desc(Vd.extent, Vd.stride, [b, c, a, d])), R0,
                               1.0, 0.0, 9, packs=(None, pV))
        assert all(same_bits(ex[(r * n + x) * n + y], want[(r * n + y) * n + x])
                   for r in range(4) for x in range(n) for y in range(n)) and ex != want

    # an empty piece is legal whatever its other ranges are; the overflow rule on its own strides
    pd = o.PackDesc(o.Desc([3, 4, 5], [1, 3, 12], [1, 2, 3]), 3, "RN", o.ORDER_AUTO, [3], [])
    assert o.piece_layout(pd, [0, 0, 1], [3, 0, 2]) == (0, 0, 0)
    buf = bytearray(o.pack_lower(pd).pack_bytes)
    try:
        o.pack_piece(o.Tensor([], 0, o.Desc([3, 4, 5], [1, 2**62, 3], [1, 2, 3])), pd, [0] * 3, buf)
        raise AssertionError("overflowing piece strides accepted")
    except o.InvalidValue:
        pass

    # X whose elements share addresses: imd_pack accepts it, the piece calls refuse it
    Xs = o.Desc([2, 2, 3], [3, 3, 1], [1, 2, 3])
    pd = o.PackDesc(Xs, 3, "RN", o.ORDER_AUTO, [3], [])
    n = len(o.pack(tensor_for(Xs, rng), pd))
    for f in (lambda: o.pack_begin(pd, bytearray(n)), lambda: o.piece_layout(pd, [0] * 3, [2, 2, 3])):
        try:
            f()
            raise AssertionError("shared addresses accepted")
        except o.InvalidValue:
            pass
    assert st["fills"] > 80 and st["both"] > 20 and st["refused"] > 100 and st["batch"] > 10 and \
        min(st["nan"], st["kept"], st["partner_nan"], st["missing_rows"], st["fmt2"]) > 20, st
    RESULTS["pieces"] = st


# ---------------------------------------------------------------------------------------
# (15) imd_contract_to_pack (DESIGN §6j, v1.26)
# ---------------------------------------------------------------------------------------

def reader_desc(rng, C, N, labels=None):
    """A reader's pack descriptor of C: C's extents and strides, its own labels (matched by position), a random split of
    the modes into contracted, batch and row classes (at least one contracted mode of extent > 1), AUTO or GIVEN."""
    xl = labels or [100 + p for p in range(len(C.label))]
    big = [x for x, e in zip(xl, C.extent) if e > 1]
    if not big:
        return None
    K = [x for x in xl if rng.random() < .5 and x in big] or [rng.choice(big)]
    rest = [x for x in xl if x not in K]
    L = [x for x in rest if rng.random() < .25]
    R = [x for x in rest if x not in L]
    rng.shuffle(K), rng.shuffle(L), rng.shuffle(R)
    auto = rng.random() < .5
    return o.PackDesc(o.Desc(C.extent, C.stride, xl), N, "RN", o.ORDER_AUTO if auto else o.ORDER_GIVEN, K, L,
                      None if auto else R)


def test_to_pack():
    """(15) §6j imd_contract_to_pack: the oracle is pack(contract_tensor(A, B, C, 1, 0, N), pd). spec/to_pack.py's
    kernels (index vectors, K6P, K6, K6X) give its bytes for random contractions (swapped roles, batches, diagonals,
    extent-1 modes), readers (any class split and order, AUTO and GIVEN, formats 1 and 2), packed writer operands (flags
    1 and 2, with and without the FP64 data, which is never needed), Inf and NaN, and the hook that marks every row; the
    output buffer starts poisoned. Then the refusals of imd_output_pack_layout, in their order, and the statuses that
    pass through."""
    import to_pack as tp
    rng = random.Random(15)
    st = {"cases": 0, "swapped": 0, "batch": 0, "packed": 0, "nodata_same": 0, "flag2": 0, "fmt2": 0, "hook": 0,
          "flagged": 0}
    paths = {}

    def check(TA, TB, Cd, pd, N, packs=None, hook=False):
        tr = {}
        want = o.contract_to_pack(TA, TB, Cd, pd, N, packs=packs, trace=tr)
        pv = o.pack_lower(pd)
        if pv.pack_bytes:
            ws = tp.ws_from_trace(tr, N, iter(lambda: rng.randrange(256), None))
            got = tp.contract_to_pack(tr["view"], Cd.label, pv, pd.tensor.label, ws, rng.choice((1, 8, 64, 256)),
                                      hook, paths)
            assert bytes(got) == bytes(want), ("to_pack bytes", N, [i for i, (x, y) in enumerate(zip(got, want)) if x != y][:5])
            st["swapped"] += tr["view"].swapped
            st["batch"] += tr["view"].b > 1
            st["fmt2"] += pv.format == o.PACK_FORMAT_A64
            st["flagged"] += any(any(bt["fA"]) or any(bt["fB"]) for bt in tr["batches"])
        return want

    for it in range(400):
        A, B, C = rand_desc_triple(rng)
        try:
            v = o.lower(A, B, C)
        except (o.InvalidValue, o.NotSupported):
            continue
        if v.k < 2:
            continue
        N = rng.choice((2, 3, 4, 5, 6, 7, 8))
        pd = reader_desc(rng, C, N)
        if pd is None:
            continue
        bad = 0.1 if rng.random() < .3 else 0.0
        TA, TB = tensor_for(A, rng, bad), tensor_for(B, rng, bad)
        hook = rng.random() < .15
        try:
            want = check(TA, TB, C, pd, N, hook=hook)
        except o.NotSupported:            # kappa >= T at N = 2, or the reader's K empty after lowering
            continue
        st["cases"] += 1
        st["hook"] += hook
        # packed writer operands: the same bytes, with the data and without; a flag 2 row gives flag 1 rows
        packs, nodata, two = [None, None], [TA, TB], False
        for x, (Xd, Tx) in enumerate(((A, TA), (B, TB))):
            if rng.random() < .5:
                continue
            pdx = o.pack_desc_for(A, B, C, o.EMULATE, x, N)
            try:
                pvx = o.pack_lower(pdx)
            except o.NotSupported:
                continue
            if any(lab not in Xd.label for lab in v.order["K"]):
                continue                  # a partner-only K label: PACK_MISMATCH (test (10))
            data = bytearray(o.pack(Tx, pdx))
            if pvx.pack_bytes and rng.random() < .5:
                data[pvx.regs["flag"][0] + rng.randrange(pvx.b * pvx.r)] = o.FLAG_NEVER_PACKED
                st["flag2"] += 1
                two = True
            packs[x] = o.PackedOperand(pdx, data)
            nodata[x] = o.Tensor(None, 0, Xd)
        if packs != [None, None]:
            p1 = check(TA, TB, C, pd, N, tuple(packs))
            p2 = check(nodata[0], nodata[1], C, pd, N, tuple(packs))
            assert p1 == p2, "the FP64 data of a packed writer operand changes the bytes"
            st["packed"] += 1
            st["nodata_same"] += 1
            if not two:
                assert p1 == want, "packed writer operands change the bytes"

    # a large reader row: K = (c, d) of 130 elements (format 2), rows (a, b)
    Xd = o.Desc([2, 13, 9], [117, 9, 1], [0, 1, 4])
    Yd = o.Desc([3, 10, 9], [90, 9, 1], [2, 3, 4])
    Cd = o.Desc([2, 13, 3, 10], [390, 30, 10, 1], [0, 1, 2, 3])
    for N in (2, 5, 8):
        pd = o.PackDesc(o.Desc(Cd.extent, Cd.stride, [7, 8, 9, 6]), N, "RN", o.ORDER_GIVEN, [8, 6], [], [9, 7])
        check(tensor_for(Xd, rng), tensor_for(Yd, rng), Cd, pd, N)
    # refusals (imd_output_pack_layout), in their order, and statuses that pass through
    pd8 = o.PackDesc(o.Desc(Cd.extent, Cd.stride, [7, 8, 9, 6]), 8, "RN", o.ORDER_GIVEN, [8, 6], [], [9, 7])

    def reason(A=Xd, B=Yd, C=Cd, mode=o.EMULATE, pd=pd8, N=8, rnd="RN"):
        return o.output_pack_layout(A, B, C, mode, pd, N, rnd)[0]

    def with_desc(pd, **kw):
        d = dict(tensor=pd.tensor, N=pd.N, rounding=pd.rounding, order=pd.order, contracted=pd.contracted,
                 batch=pd.batch, rows=pd.rows)
        d.update(kw)
        return o.PackDesc(d["tensor"], d["N"], d["rounding"], d["order"], d["contracted"], d["batch"], d["rows"])
    assert reason() == o.OUT_PACK_OK
    assert reason(N=9, pd=with_desc(pd8, N=9)) == o.OUT_PACK_MODULI
    assert reason(pd=with_desc(pd8, N=7)) == o.OUT_PACK_MODULI
    assert reason(rnd="TRUNC", pd=with_desc(pd8, rounding="TRUNC")) == o.OUT_PACK_ROUNDING
    assert reason(pd=with_desc(pd8, rounding="TRUNC")) == o.OUT_PACK_ROUNDING
    assert reason(rnd="TRUNC", N=9, pd=with_desc(pd8, N=9)) == o.OUT_PACK_MODULI         # MODULI before ROUNDING
    assert reason(mode=o.DIRECT) == o.OUT_PACK_NO_W
    assert reason(mode=o.DIRECT, rnd="TRUNC", pd=with_desc(pd8, rounding="TRUNC")) == o.OUT_PACK_ROUNDING
    k1 = (o.Desc([2, 13, 1], [13, 1, 1], [0, 1, 4]), o.Desc([3, 10, 1], [10, 1, 1], [2, 3, 4]))   # K empty
    k0 = (o.Desc([2, 13, 0], [13, 1, 1], [0, 1, 4]), o.Desc([3, 10, 0], [10, 1, 1], [2, 3, 4]))   # k = 0
    assert reason(*k1) == o.OUT_PACK_NO_W and reason(*k0) == o.OUT_PACK_NO_W
    moved = o.Desc(Cd.extent, [390, 30, 1, 3], [7, 8, 9, 6])
    assert reason(pd=with_desc(pd8, tensor=moved)) == o.OUT_PACK_MODES                    # another stride
    swapped = o.Desc([13, 2, 3, 10], [30, 390, 10, 1], [8, 7, 9, 6])
    assert reason(pd=with_desc(pd8, tensor=swapped)) == o.OUT_PACK_MODES                  # modes not in C's order
    Y2, C2 = o.Desc([2, 10, 9], [90, 9, 1], [2, 3, 4]), o.Desc([2, 13, 2, 10], [260, 20, 10, 1], [0, 1, 2, 3])
    diag = o.Desc(C2.extent, C2.stride, [7, 8, 7, 6])                                     # a label used twice
    assert reason(Xd, Y2, C2, pd=o.PackDesc(diag, 8, "RN", o.ORDER_GIVEN, [8, 6], [], [7])) == o.OUT_PACK_MODES
    big = o.Desc([1, 4097, 1, 4097], [4097 * 4097, 4097, 4097, 1], [0, 1, 2, 3])
    pdb = o.PackDesc(o.Desc(big.extent, big.stride, [7, 8, 9, 6]), 8, "RN", o.ORDER_GIVEN, [8, 6], [], [9, 7])
    Xb, Yb = o.Desc([1, 4097, 9], [9 * 4097, 9, 1], [0, 1, 4]), o.Desc([1, 4097, 9], [9 * 4097, 9, 1], [2, 3, 4])
    assert reason(Xb, Yb, big, pd=pdb) == o.OUT_PACK_ROW_LENGTH
    try:                                                                                   # the refusal is raised
        o.contract_to_pack(tensor_for(Xb, rng), tensor_for(Yb, rng), big, pdb, 8)
        raise AssertionError("ROW_LENGTH accepted")
    except o.ToPackRefused as e:
        assert e.reason == o.OUT_PACK_ROW_LENGTH
    for f in (lambda: reason(o.Desc([2, 13, 40000], [520000, 40000, 1], [0, 1, 4]),        # kappa >= T (N = 2): the plan's
                             o.Desc([3, 10, 40000], [400000, 40000, 1], [2, 3, 4]), N=2, pd=with_desc(pd8, N=2)),
              lambda: reason(pd=o.PackDesc(pd8.tensor, 8, "RN", o.ORDER_GIVEN, [], [], [9, 7, 8, 6]))):  # K empty: the reader's
        try:
            f()
            raise AssertionError("accepted")
        except o.NotSupported as e:
            assert not isinstance(e, o.ToPackRefused)
    pk7 = o.PackedOperand(o.pack_desc_for(Xd, Yd, Cd, o.EMULATE, 0, 7), b"")             # the plan's PACK_MISMATCH
    try:
        o.output_pack_layout(Xd, Yd, Cd, o.EMULATE, pd8, 8, "RN", (pk7.desc, None))
        raise AssertionError("mismatched pack accepted")
    except o.PackMismatch:
        pass
    e0 = o.Desc([2, 0, 3, 10], [0, 30, 10, 1], [0, 1, 2, 3])                               # an empty output: nothing
    pde = o.PackDesc(o.Desc(e0.extent, e0.stride, [7, 8, 9, 6]), 8, "RN", o.ORDER_GIVEN, [8, 6], [], [9, 7])
    Xe = o.Desc([2, 0, 9], [0, 9, 1], [0, 1, 4])
    assert reason(Xe, Yd, e0, pd=pde) == o.OUT_PACK_OK
    assert o.contract_to_pack(tensor_for(Xe, rng), tensor_for(Yd, rng), e0, pde, 8) == bytearray()
    assert st["cases"] > 100 and min(st["swapped"], st["batch"], st["packed"], st["flag2"], st["hook"], st["flagged"]) > 5 \
        and st["fmt2"] >= 3 and paths.get("rows K6", 0) > 100 and paths.get("rows K6X", 0) > 100, (st, paths)
    st.update(paths)
    RESULTS["to_pack"] = st


def main():
    t0 = time.time()
    for name, fn in (("primitives+negatives", test_primitives),
                     ("params.py cross-check", test_params_crosscheck), ("sweep (1)+(2)", test_sweep),
                     ("determinism (3)", test_determinism), ("non-finite (4)", test_nonfinite),
                     ("edges (5)", test_edges), ("adversarial (A)", test_adversarial),
                     ("stats (6)", test_stats),
                     ("dgemm-like (7)", test_dgemm_like), ("tensor front end (8)", test_tensor),
                     ("lazy lowering (9)", test_lazy_lower),
                     ("packed operands (10)", test_packed),
                     ("k alignment (11, v1.13 §4b)", test_k_align),
                     ("K-weights (12, NOTES-C1)", test_kweights),
                     ("K-segments (13, NOTES-C1)", test_segments),
                     ("pieces (14, issue 82)", test_pieces),
                     ("to pack (15, §6j)", test_to_pack)):
        t1 = time.time()
        fn()
        print(f"PASS  {name:24s} {time.time() - t1:7.1f}s", flush=True)
    hi, hi_rn, lo = sigma_extremes()
    print()
    print("moduli source:", o.MODULI_SOURCE)
    for key in ("tensor", "packed", "pieces", "to_pack", "k_align", "kweights", "segments", "params_crosscheck", "fma_checked", "crt_L128_N17_overflows", "neg_rn_without_kappa",
                "rn_boundary_N2_k32041", "sweep_runs", "determinism_runs"):
        print(f"{key}: {RESULTS[key]}")
    print(f"bound tightness: max |emul-exact|/l1-bound = {BOUND_STATS['l1_max_ratio']:.3f}; "
          f"max err/normwise-bound = {BOUND_STATS['norm_max_ratio']:.3f}; "
          f"max 2^-sigma / (2||a||/den) = {BOUND_STATS['twopow_max_ratio']:.4f} "
          f"(DESIGN's uncorrected second-order claim; the asserted form adds k 4^gamma 2^-F)")
    print(f"uncorrected 2^-sigma <= 2||a||/den fails exactly on {BOUND_STATS['twopow_uncorrected_fail']}"
          f" of {BOUND_STATS['twopow_rows']} checked rows/columns; corrected form holds on all")
    print(f"sigma/tau observed range in tests: [{SIGMA_SEEN[0]}, {SIGMA_SEEN[1]}]")
    print(f"sigma theoretical: max {hi} (TRUNC) / {hi_rn} (RN) at N=20 k=1 least subnormal; "
          f"min at N=2 TRUNC, max-double row: " + ", ".join(f"k=2^{a}: {b}" for a, b in lo.items()))
    print("adversarial boundary cases (A):")
    print(RESULTS["adversarial"])
    print(RESULTS["stats"])
    print(RESULTS["dgemm_like"])
    print("lazy lowering (build_vec=False):")
    for line in RESULTS["lazy_lower"]:
        print("  " + line)
    print(f"\nALL PASS in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
