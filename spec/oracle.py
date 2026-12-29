"""Exact, bit-level executable reference of DESIGN.md §3 (matrix case, one batch).

    C[i,j] <- alpha * sum_h A[i,h] * B[h,j] + beta * C[i,j]

A is m x k, B is k x n, C is m x n; all entries are Python floats (IEEE binary64).
contract() is one batch of the GEMM view with canonical k-order h = 0, 1, ..., k-1
(DESIGN §1.1). contract_tensor() (end of file) adds the tensor front end: the §5 lowering
(canonical orders, int64 scatter vectors, role swap), batching (b > 1) and the §4 DIRECT
dispatch for K-empty contractions, i.e. exactly what the library computes.

Every step of DESIGN §3 is implemented literally and in exact integer arithmetic:

  §2    constants        Plan: greedy moduli, P, H, M_l, q_l, T = isqrt(H), K_c, L_w
  §3.1  non-finite scan  scale_vector(): flag = row/col has Inf/NaN; those entries -> 0
  §3.2  exact shift      scale_vector(): gamma = ilogb(max), S = sum ceil(x^2 2^60),
                         largest u with 4 S 2^(2u) <= (2T-kappa)^2 2^F (RN) or
                         S 2^(2u) <= T^2 2^F (TRUNC); sigma = u - gamma (int16)
                         plan-time NOT_SUPPORTED when kappa >= T in RN mode
  §3.3  quantization     quantize(): a' = RN_even / trunc (a 2^sigma) held as mu * 2^eps
  §3.4  residues         residue(): SMod((mu mod p) * (2^eps mod p), p)
  §3.5  INT8 GEMM        modular_gemm(): K-chunks of length `chunk` (default 131008),
                         int32 accumulation with an asserted no-saturation bound,
                         store-mod (first chunk) / add-mod (later chunks) into u8 planes
  §3.6  CRT              crt(): division-free running reduction, asserted word bound
                         x < 2^L_w (L_w = 32 * L32), then centering
  §3.7  output           round_dyadic(): ONE correctly rounded conversion of z 2^-(s+t)
                         (subnormals and overflow to +-Inf handled exactly);
                         native path for flagged elements: fma dot in canonical order
                         (fma emulated exactly + correct rounding); alpha / beta rules.

No floating-point arithmetic is used anywhere in the numerics: floats are decomposed into
(integer significand, exponent) pairs, and the only float ever produced is built with
math.ldexp from an already-rounded <= 54-bit integer, which is exact.

Design choices that DESIGN.md leaves open are marked ORACLE-CHOICE below (and reported):
  * native-path accumulator starts at +0.0 (NATIVE_ACC_INIT);
  * the emulated path returns +0.0 for z = 0 (an exact integer zero has no sign);
  * any K-chunk length 1..K_c is accepted (the 64-alignment of 131008 is a device concern),
    so determinism across chunkings can be tested with small chunks.

The residue-group size g only changes the ORDER in which planes are produced here (each
plane is computed independently from the same quantized operands), so g-independence holds
by construction in this oracle; that the real buffer schedule is g-independent is the
Pipeline spec's claim, not something this file can test.

Pure stdlib. Constants come from spec/params.py when present and are always re-derived
locally by the identical greedy rule and cross-checked against the DESIGN §2 table.
"""

from __future__ import annotations

import itertools
import math
import os
import struct
import sys
from collections.abc import Mapping
from fractions import Fraction

# ---------------------------------------------------------------------------------------
# §2 Constants
# ---------------------------------------------------------------------------------------

F = 60                                   # §3.2 fixed-point fraction bits of S
INT32_MAX = 2**31 - 1
RESIDUE_ABS_MAX = 128                    # |r| <= 128 for every modulus (p = 256: -128)
K_C = INT32_MAX // RESIDUE_ABS_MAX**2    # §2: 131071, max K-chunk with no saturation
K_C_ALIGNED = (K_C // 64) * 64           # §3.5 (v1.13): 131008, default chunk length
INT16_MIN, INT16_MAX = -2**15, 2**15 - 1
N_MIN, N_MAX = 2, 20
K_ALIGN = 16                             # §4: the plan's K alignment A: 16 ...
K_ALIGN_PAD = 64                         # §4b (v1.13 stage 2): ... or 64 for k > K_PAD64_MIN
K_PAD64_MIN = 96                         # §4b: AUTO(k) = 64 iff k > 96
# The library's K-alignment policy (§4b): "A16" = every plan and pack at A = 16 (v1.7 ..
# v1.13 stage 1); "AUTO" = stage 2 (implemented). One switch (with params.K_ALIGN_POLICY):
# every default follows it (k_hat_of, pack_layout, pack_key, pack, PACK_FORMAT); every
# function also takes an explicit A / format.
K_ALIGN_POLICY = "AUTO"


def k_hat_of(k, A=None):
    """§4: k_hat = ceil(k)_A, the residue row stride and K extent (typed from DESIGN;
    test_oracle cross-checks it with params.k_hat_of). A = None: k_align_of(k), the policy's
    A (§4b; never a silent 16)."""
    if A is None:
        A = k_align_of(k)
    return -(-k // A) * A


def k_align_of(k, policy=None):
    """§4b: the resolved K alignment of a plan or pack of (logical, lowered) contraction length
    k: AUTO = 64 iff k > 96 else 16; "A16" = 16; 16 / 64 = forced (the library's test hook)."""
    policy = K_ALIGN_POLICY if policy is None else policy
    if policy == "A16":
        return K_ALIGN
    if policy == "AUTO":
        return K_ALIGN_PAD if k > K_PAD64_MIN else K_ALIGN
    if policy in (K_ALIGN, K_ALIGN_PAD):
        return policy
    raise ValueError(f"k-alignment policy {policy!r}")


DESIGN_MODULI = (256, 255, 253, 251, 247, 241, 239, 233, 229, 227,
                 223, 217, 211, 199, 197, 193, 191, 181, 179, 173)

NATIVE_ACC_INIT = 0.0                    # ORACLE-CHOICE: initial native fma accumulator


def greedy_moduli(count: int = N_MAX, start: int = 256) -> tuple:
    """§2: greedy pairwise-coprime moduli from `start` downwards."""
    out = []
    p = start
    while len(out) < count:
        if all(math.gcd(p, q) == 1 for q in out):
            out.append(p)
        p -= 1
    return tuple(out)


def _load_moduli():
    local = greedy_moduli()
    assert local == DESIGN_MODULI, "greedy rule disagrees with DESIGN §2 table"
    source = "local greedy rule (spec/params.py absent)"
    here = os.path.dirname(os.path.abspath(__file__))
    if os.path.exists(os.path.join(here, "params.py")):
        sys.path.insert(0, here)
        try:
            import params  # noqa: F401  (owned by the params agent)
            for name in ("REAL_MODULI", "MODULI", "moduli"):
                cand = getattr(params, name, None)
                if callable(cand):
                    try:
                        cand = cand()
                    except TypeError:
                        cand = None
                if cand is not None:
                    cand = tuple(int(x) for x in cand)
                    assert cand[:len(local)] == local[:len(cand)], \
                        "spec/params.py moduli disagree with the greedy rule"
                    source = f"spec/params.py:{name} (cross-checked with greedy rule)"
                    break
            else:
                source = "local greedy rule (spec/params.py has no moduli table)"
        except Exception as exc:  # params.py is being written concurrently
            source = f"local greedy rule (spec/params.py import failed: {exc!r})"
        finally:
            sys.path.pop(0)
    return local, source


MODULI, MODULI_SOURCE = _load_moduli()


def word_bits(N: int) -> int:
    """§2 L_w: 128 bits (4 x 32) for N <= 16, 160 bits (5 x 32) for N <= 20."""
    return 128 if N <= 16 else 160


class NotSupported(Exception):
    """Plan-time NOT_SUPPORTED (e.g. §3.2: kappa >= T in RN mode)."""


class InvalidValue(Exception):
    """Plan-time INVALID_VALUE (option out of range)."""


def ceil_sqrt(k: int) -> int:
    r = math.isqrt(k)
    return r if r * r == k else r + 1


class Plan:
    """Plan-time constants for (N, k, rounding, g, chunk).  §2, §3.2 step 4, §3.5."""

    def __init__(self, N, k, rounding="RN", g=None, chunk=K_C_ALIGNED, L_w=None):
        if not (N_MIN <= N <= N_MAX):
            raise InvalidValue(f"N={N} outside {N_MIN}..{N_MAX}")
        if rounding not in ("RN", "TRUNC"):
            raise InvalidValue(f"rounding={rounding!r}")
        g = N if g in (None, 0) else g
        if not (1 <= g <= N):
            raise InvalidValue(f"g={g} outside 1..N")
        if not (1 <= chunk <= K_C):
            raise InvalidValue(f"K-chunk {chunk} outside 1..K_c={K_C}")
        self.N, self.k, self.rounding, self.g, self.chunk = N, k, rounding, g, chunk
        self.p = MODULI[:N]
        self.P = math.prod(self.p)
        assert self.P % 2 == 0                         # 256 is always in the prefix
        self.H = (self.P - 1) // 2
        self.M = [self.P // pl for pl in self.p]
        self.q = [pow(Ml % pl, -1, pl) for Ml, pl in zip(self.M, self.p)]
        assert all(1 <= ql < pl for ql, pl in zip(self.q, self.p))
        # §3.6: the multiplier of a stored byte of W (§3.5: W = v 2^-32 mod p_l)
        self.qs = [ql * store_scale(pl) % pl for ql, pl in zip(self.q, self.p)]
        self.T = math.isqrt(self.H)
        assert self.T * self.T <= self.H < (self.T + 1) ** 2
        self.kappa = ceil_sqrt(k) if k > 0 else 0
        self.L_w = word_bits(N) if L_w is None else L_w   # L_w override: tests only
        self.L32 = self.L_w // 32
        if L_w is None:
            assert 2 * self.P <= 2 ** self.L_w, "§2: 2P <= 2^L_w violated"
        # §3.2 step 4: plan-time rejection
        if rounding == "RN" and k > 0 and self.kappa >= self.T:
            raise NotSupported(f"N too small for this k (kappa={self.kappa} >= T={self.T})")
        # §3.2 step 4 right-hand sides, exact integers
        if rounding == "RN":
            self.shift_lhs_mul = 4
            self.shift_rhs = ((2 * self.T - self.kappa) ** 2) << F
        else:
            self.shift_lhs_mul = 1
            self.shift_rhs = (self.T ** 2) << F

    def groups(self):
        """§4: residue groups of g consecutive moduli (the last may be shorter)."""
        return [list(range(s, min(s + self.g, self.N))) for s in range(0, self.N, self.g)]


# ---------------------------------------------------------------------------------------
# Exact binary64 helpers
# ---------------------------------------------------------------------------------------

def is_finite(x: float) -> bool:
    return math.isfinite(x)


def signbit(x: float) -> bool:
    return struct.unpack("<Q", struct.pack("<d", x))[0] >> 63 == 1


def bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def dyadic(x: float):
    """Finite float -> (m, e) with x == m * 2^e exactly; m odd or m == 0."""
    assert math.isfinite(x)
    if x == 0.0:
        return 0, 0
    num, den = x.as_integer_ratio()          # den is a power of two
    e = -(den.bit_length() - 1)
    tz = (num & -num).bit_length() - 1       # strip trailing zeros of num
    return num >> tz, e + tz


def ilogb(x: float) -> int:
    """floor(log2 |x|) for finite nonzero x (true exponent, also for subnormals)."""
    m, e = dyadic(x)
    return abs(m).bit_length() - 1 + e


def dyadic_to_fraction(m: int, e: int) -> Fraction:
    return Fraction(m * 2**e) if e >= 0 else Fraction(m, 2**-e)


EMIN_SUB = -1074      # exponent of the least subnormal
PREC = 53


def round_dyadic(m: int, e: int, negzero: bool = False) -> float:
    """Correctly rounded (RN-even) binary64 value of m * 2^e, exact for every input:
    gradual underflow (the rounding position never goes below 2^-1074) and overflow
    (the unbounded-exponent rounded value is >= 2^1024 -> +-Inf, IEEE 754 §7.4).
    A zero result carries the sign of m (or `negzero` when m == 0)."""
    if m == 0:
        return -0.0 if negzero else 0.0
    neg = m < 0
    M = -m if neg else m
    top = M.bit_length() - 1 + e                     # exponent of the leading bit
    q = max(top - (PREC - 1), EMIN_SUB)              # exponent of the result's lsb
    if q <= e:
        r = M << (e - q)                             # exact, no rounding needed
    else:
        sh = q - e
        r = M >> sh
        rem = M & ((1 << sh) - 1)
        half = 1 << (sh - 1)
        if rem > half or (rem == half and (r & 1)):
            r += 1
    assert r <= 2**PREC
    if r == 0:
        return -0.0 if neg else 0.0
    if r.bit_length() - 1 + q >= 1024:               # overflow after rounding
        return -math.inf if neg else math.inf
    v = math.ldexp(float(r), q)                      # exact: r <= 2^53, q >= -1074
    return -v if neg else v


def round_fraction(x: Fraction) -> float:
    """Correctly rounded binary64 value of an arbitrary rational (RN-even)."""
    if x == 0:
        return 0.0
    neg = x < 0
    a = -x if neg else x
    n, d = a.numerator, a.denominator
    # choose e so that the integer quotient has >= PREC + 2 bits and keep a sticky bit
    e = n.bit_length() - d.bit_length() - (PREC + 3)
    e = max(e, EMIN_SUB - 3)
    if e >= 0:
        qt, rm = divmod(n, d << e)
    else:
        qt, rm = divmod(n << -e, d)
    qt = (qt << 1) | (1 if rm else 0)               # sticky bit, exponent e - 1
    r = round_dyadic(qt, e - 1)
    return -r if neg else r


def fma(a: float, b: float, c: float) -> float:
    """IEEE 754 fusedMultiplyAdd(a, b, c), round-to-nearest-even, emulated exactly."""
    if math.isnan(a) or math.isnan(b) or math.isnan(c):
        return math.nan
    pneg = signbit(a) != signbit(b)
    if math.isinf(a) or math.isinf(b):
        if a == 0.0 or b == 0.0:                     # Inf * 0: invalid
            return math.nan
        if math.isinf(c) and signbit(c) != pneg:     # Inf - Inf: invalid
            return math.nan
        return -math.inf if pneg else math.inf
    if math.isinf(c):
        return c
    ma, ea = dyadic(a)
    mb, eb = dyadic(b)
    mc, ec = dyadic(c)
    mp, ep = ma * mb, ea + eb
    if mp == 0:
        if mc == 0:
            # exact zero sum of two zeros: -0 only if both are -0 (RN)
            return -0.0 if (pneg and signbit(c)) else 0.0
        return c
    if mc == 0:
        s, es = mp, ep
    else:
        e0 = min(ep, ec)
        s, es = (mp << (ep - e0)) + (mc << (ec - e0)), e0
    if s == 0:
        return 0.0                                   # exact cancellation: +0 in RN
    return round_dyadic(s, es)


def mul(a: float, b: float) -> float:
    """IEEE multiply RN(a*b), via fma(a, b, -0): -0 is the exact additive identity."""
    return fma(a, b, -0.0)


# ---------------------------------------------------------------------------------------
# §3.1 + §3.2 Non-finite scan and exact-integer shift
# ---------------------------------------------------------------------------------------

def largest_u(L: int, R: int) -> int:
    """Largest integer u (any sign) with L * 2^(2u) <= R, for L > 0, R > 0."""
    assert L > 0 and R > 0

    def ok(u):
        return (L << (2 * u)) <= R if u >= 0 else L <= (R << (-2 * u))

    u = (R.bit_length() - L.bit_length()) // 2
    while not ok(u):
        u -= 1
    while ok(u + 1):
        u += 1
    return u


def scale_vector(vec, plan: Plan, rule: str | None = None):
    """§3.1 + §3.2 for one row of A (or column of B).

    Returns (sigma, flag, S, gamma, u).  Non-finite entries set the flag and are treated
    as 0.  `rule` overrides the shift rule ("RN"/"TRUNC"); used ONLY by negative tests."""
    flag = False
    finite = []
    for v in vec:
        if math.isfinite(v):
            finite.append(v)
        else:
            flag = True
            finite.append(0.0)
    nz = [dyadic(v) for v in finite if v != 0.0]
    sigma, S, gamma, u = _shift_of_dyadics(nz, plan, rule)
    return sigma, flag, S, gamma, u


def _shift_of_dyadics(nz, plan: Plan, rule: str | None = None):
    """§3.2 steps 2-5 on the nonzero finite entries of one row, given as exact (m, e) pairs
    (value m 2^e). Returns (sigma, S, gamma, u); (0, 0, None, None) for no entries (zero row:
    sigma := 0). scale_vector applies it to a row of floats; kweights (§3.9) to the integers
    (m, e + w) of a weighted row, which is never materialized."""
    if not nz:
        return 0, 0, None, None                       # zero row: sigma := 0
    gamma = max(abs(m).bit_length() - 1 + e for m, e in nz)   # ilogb(max |a_h|)
    S = 0
    for m, e in nz:
        # x_h = m 2^(e-gamma), |x_h| < 2;  x_h^2 2^F = m^2 2^(2(e-gamma)+F), ceiling
        t = 2 * (e - gamma) + F
        sq = m * m
        assert sq < 2**106                            # 53 x 53-bit product
        S += (sq << t) if t >= 0 else -((-sq) >> (-t))
    assert 2**F <= S < 2**128 or plan.k >= 2**66, "§3.2: S fits uint128 for k < 2^66"
    # DESIGN §3.2 step 4 "If S = 0, sigma := 0" is unreachable here: the max entry has
    # |x| >= 1, so S >= 2^F for every nonzero row; the all-zero row returned above.
    assert S > 0
    rule = rule or plan.rounding
    if rule == plan.rounding:
        L, R = plan.shift_lhs_mul * S, plan.shift_rhs
    elif rule == "TRUNC":
        L, R = S, (plan.T ** 2) << F
    else:
        L, R = 4 * S, ((2 * plan.T - plan.kappa) ** 2) << F
    u = largest_u(L, R)
    sigma = u - gamma
    assert INT16_MIN <= sigma <= INT16_MAX, "§3.2 step 5: sigma must fit int16"
    return sigma, S, gamma, u


# ---------------------------------------------------------------------------------------
# §3.3 Quantization, §3.4 residues
# ---------------------------------------------------------------------------------------

def quantize(v: float, sigma: int, rounding: str):
    """§3.3: a' = RN_even(v 2^sigma) or trunc(v 2^sigma), held as (mu, eps), a' = mu 2^eps."""
    if not math.isfinite(v) or v == 0.0:
        return 0, 0
    m, e = dyadic(v)
    s = e + sigma
    if s >= 0:
        mu, eps = m, s                                # already an integer
    else:
        sh = -s
        neg = m < 0
        M = -m if neg else m
        r = M >> sh
        if rounding == "RN":
            rem = M & ((1 << sh) - 1)
            half = 1 << (sh - 1)
            if rem > half or (rem == half and (r & 1)):
                r += 1
        mu, eps = (-r if neg else r), 0
    assert abs(mu) <= 2**53 and eps >= 0, "§3.3: |mu| <= 2^53, eps >= 0"
    return mu, eps


def smod(x: int, p: int) -> int:
    """SMod(x, p) in [-floor(p/2), ceil(p/2) - 1]."""
    h = p // 2
    return (x + h) % p - h


def residue(mu: int, eps: int, p: int) -> int:
    """§3.4: SMod((mu mod p) * (2^eps mod p), p)."""
    r = smod((mu % p) * pow(2, eps, p), p)
    assert -RESIDUE_ABS_MAX <= r <= 127
    return r


# ---------------------------------------------------------------------------------------
# §3.5 Per-modulus INT8 GEMM with K-chunked int32 accumulation and modular epilogue
# ---------------------------------------------------------------------------------------

class Saturation(AssertionError):
    """An int32 .satfinite accumulation could saturate (§2 K_c, §3.5)."""


def _chunk_dot(ra, rb):
    """Exact int32 dot of one K-chunk; asserts that no accumulation order can leave int32.
    Every partial sum, in any order, is bounded by sum |ra_h rb_h|."""
    if len(ra) * max(map(abs, ra), default=0) * max(map(abs, rb), default=0) > INT32_MAX:
        worst = sum(abs(x * y) for x, y in zip(ra, rb))
        if worst > INT32_MAX:
            raise Saturation(f"chunk of {len(ra)}: sum|r_a r_b| = {worst} > 2^31-1")
    return sum(map(int.__mul__, ra, rb))


def store_scale(p: int) -> int:
    """§3.5: J = 2^32 mod p (1 for p = 256): a stored byte W of the value v is v J^-1 mod p."""
    return 1 if p == 256 else (1 << 32) % p


def stored(v: int, moduli) -> list:
    """§3.5: the bytes of W for the integer v, one per modulus."""
    return [v * pow(store_scale(p), -1, p) % p for p in moduli]


def modular_gemm(RA, RBt, p: int, chunk: int):
    """§3.5: W[i][j] = J^-1 (sum_h RA[i][h] RBt[j][h]) mod p, J = store_scale(p), as u8 planes, chunk by chunk.
    RA: m rows of k residues; RBt: n columns of B (each k residues)."""
    m, n = len(RA), len(RBt)
    k = len(RA[0]) if m else 0
    W = [[0] * n for _ in range(m)]
    J = store_scale(p)
    Jinv = pow(J, -1, p)
    first = True
    for c0 in range(0, k, chunk):
        c1 = min(c0 + chunk, k)
        for i in range(m):
            ra = RA[i][c0:c1]
            Wi = W[i]
            for j in range(n):
                acc = _chunk_dot(ra, RBt[j][c0:c1])
                assert -2**31 <= acc <= INT32_MAX
                v = acc if first else acc + J * Wi[j]             # store-mod / add-mod
                assert -2**31 <= v <= INT32_MAX
                Wi[j] = v * Jinv % p
                assert 0 <= Wi[j] < p <= 256                      # fits u8
        first = False
    return W


# ---------------------------------------------------------------------------------------
# §3.6 CRT reconstruction
# ---------------------------------------------------------------------------------------

class WordOverflow(AssertionError):
    """The running CRT sum exceeded the L_w-bit word (§2, §3.6)."""


def crt(Wl, plan: Plan) -> int:
    """§3.6: division-free running CRT of the N stored bytes W_l in [0, p_l) (§3.5); returns centered z."""
    x = 0
    limit = 1 << plan.L_w
    for l in range(plan.N):
        pl = plan.p[l]
        assert 0 <= Wl[l] < pl
        y = (plan.qs[l] * Wl[l]) % pl                # 8-bit x 8-bit
        x = x + plan.M[l] * y                        # L_w-bit; M_l y < P
        if x >= limit:
            raise WordOverflow(f"CRT peak {x.bit_length()} bits > L_w = {plan.L_w}")
        if x >= plan.P:
            x -= plan.P
        assert 0 <= x < plan.P                       # invariant x < P
    return x if x <= plan.H else x - plan.P          # centering


# ---------------------------------------------------------------------------------------
# §3.7 Native path and the full contraction
# ---------------------------------------------------------------------------------------

def native_dot(a_row, b_col, init: float = NATIVE_ACC_INIT) -> float:
    """§3.7 native path: fma dot product in canonical k order (round to nearest)."""
    acc = init
    for x, y in zip(a_row, b_col):
        acc = fma(x, y, acc)
    return acc


def contract(A, B, C, alpha: float, beta: float, N: int, rounding: str = "RN",
             g: int | None = None, chunk: int = K_C_ALIGNED, m=None, n=None, k=None,
             trace: dict | None = None, _rule: str | None = None, _L_w: int | None = None,
             ext_a=None, ext_b=None):
    """C_out = alpha A B + beta C per DESIGN §3 (returns a new m x n list of lists).

    A: m x k, B: k x n, C: m x n (lists of lists of floats).  A and B are not touched
    when alpha == 0 or k == 0; C is not touched when beta == 0 (pass a poisoned object to
    check).  Shapes may be given explicitly (m, n, k) so that unread operands can be None.
    `trace`, if a dict, receives sigma, tau, flags, quantized operands, residue planes
    RA[l][i][h] / RB[l][j][h] (every modulus l), W planes, z and D.
    `_rule` / `_L_w` override the shift rule / CRT word width: negative tests only.
    `ext_a` / `ext_b` (DESIGN v1.7 §6b, packed operands): (sigma, flags, planes) of A's rows
    (B's columns) read from a packed buffer instead of being computed here: planes[l][i][h],
    h < k, the int8 residues of every modulus l. A / B are then read only by the native path
    of flagged elements.
    §6b.12 (issue 82): with ext_a (ext_b), A (B) may be None: the FP64 data does not exist.
    An element whose row or column is flagged is then NaN. A flag of 2 (FLAG_NEVER_PACKED)
    gives NaN in any case: that row's sigma and residues are stale bytes."""
    assert alpha == 0.0 or k == 0 or ((A is not None or ext_a is not None) and
                                      (B is not None or ext_b is not None))
    if m is None:
        m = len(A)
    if k is None:
        k = len(A[0]) if m else len(B)
    if n is None:
        n = len(B[0]) if k else len(C[0])
    if m == 0 or n == 0:
        return [[] for _ in range(m)]                # empty I/J: no-op
    plan = Plan(N, k, rounding, g, chunk, L_w=_L_w)  # plan time (may raise NotSupported)

    def finish(i, j, E):
        if beta == 0.0:
            return E                                  # C not read
        return fma(beta, C[i][j], E)

    if alpha == 0.0 or k == 0:                        # BLAS: C <- beta C, A/B not read
        return [[(0.0 if beta == 0.0 else mul(beta, C[i][j])) for j in range(n)]
                for i in range(m)]

    Bt = None if B is None else [[B[h][j] for h in range(k)] for j in range(n)]   # columns of B

    # K1: §3.1 + §3.2 (a packed operand brings its sigma and flags, §6b)
    srow = [scale_vector(A[i], plan, _rule) for i in range(m)] if ext_a is None else None
    scol = [scale_vector(Bt[j], plan, _rule) for j in range(n)] if ext_b is None else None
    sigma = [s[0] for s in srow] if ext_a is None else list(ext_a[0])
    fA = [s[1] for s in srow] if ext_a is None else list(ext_a[1])
    tau = [s[0] for s in scol] if ext_b is None else list(ext_b[0])
    fB = [s[1] for s in scol] if ext_b is None else list(ext_b[1])

    # §3.3 quantization, once per element (K2/K3 recompute this per group on device)
    QA = [[quantize(v, sigma[i], rounding) for v in A[i]] for i in range(m)] if ext_a is None else None
    QB = [[quantize(v, tau[j], rounding) for v in Bt[j]] for j in range(n)] if ext_b is None else None

    # K2-K4 per residue group: residues (§3.4) then per-modulus chunked GEMM (§3.5)
    Wplanes = [None] * N
    RAall, RBall = [None] * N, [None] * N             # trace only: residue planes
    for G in plan.groups():
        RA = {l: ([[residue(mu, ep, plan.p[l]) for mu, ep in QA[i]] for i in range(m)]
                  if ext_a is None else ext_a[2][l]) for l in G}
        RB = {l: ([[residue(mu, ep, plan.p[l]) for mu, ep in QB[j]] for j in range(n)]
                  if ext_b is None else ext_b[2][l]) for l in G}
        for l in G:
            Wplanes[l] = modular_gemm(RA[l], RB[l], plan.p[l], plan.chunk)
            if trace is not None:
                RAall[l], RBall[l] = RA[l], RB[l]
        del RA, RB                                    # buffers reused by the next group

    # K5: CRT, unscale, native path, alpha/beta
    out = [[0.0] * n for _ in range(m)]
    Z = [[None] * n for _ in range(m)]
    Dm = [[None] * n for _ in range(m)]
    for i in range(m):
        for j in range(n):
            if FLAG_NEVER_PACKED in (fA[i], fB[j]) or ((fA[i] or fB[j]) and
                                                       (A is None or B is None)):
                D = math.nan                          # §6b.12
            elif fA[i] or fB[j]:
                D = native_dot(A[i], Bt[j])
            else:
                z = crt([Wplanes[l][i][j] for l in range(N)], plan)
                Z[i][j] = z
                D = round_dyadic(z, -(sigma[i] + tau[j]))   # one rounding (§3.7)
            Dm[i][j] = D
            E = D if alpha == 1.0 else mul(alpha, D)
            out[i][j] = finish(i, j, E)
    if trace is not None:
        trace.update(plan=plan, sigma=sigma, tau=tau, fA=fA, fB=fB, QA=QA, QB=QB,
                     RA=RAall, RB=RBall, W=Wplanes, z=Z, D=Dm, srow=srow, scol=scol)
    return out


# ---------------------------------------------------------------------------------------
# Exact references (used by tests)
# ---------------------------------------------------------------------------------------

def exact_dot(a_row, b_col):
    """Exact sum_h a_h b_h of finite floats as a dyadic (m, e)."""
    terms = []
    for x, y in zip(a_row, b_col):
        if x != 0.0 and y != 0.0:
            mx, ex = dyadic(x)
            my, ey = dyadic(y)
            terms.append((mx * my, ex + ey))
    if not terms:
        return 0, 0
    e0 = min(e for _, e in terms)
    return sum(t << (e - e0) for t, e in terms), e0


def qvalue(q) -> int:
    mu, eps = q
    return mu << eps


# ---------------------------------------------------------------------------------------
# §5 IndexMap lowering and the tensor front end (§1.1, §3.7, §4 DIRECT)
# ---------------------------------------------------------------------------------------
#
# What the library computes for a tensor contraction is a function of the GEMM view: b
# independent m x n x k matrix contractions over the canonical index spaces of §1.1, read
# and written through int64 additive scatter vectors (§5 step 10). Numerically only the
# canonical K order matters (it is the native path's fma order, §3.7); everything else in
# the emulated path is exact or per element. The lowering below is a literal transcription
# of DESIGN §5 steps 1-10. Step 9 (fusion) merges consecutive labels of a group without
# changing the enumeration, so the scatter vectors built from the fused modes equal the
# ones built label by label (spec/test_oracle.py checks this); the fused modes are part of
# the view so the library's lowering can be compared with them.
#
# DESIGN v1.1 §5 step 8 (shared with the library):
#   * the coalescing swap of step 8 is applied FIRST, and the canonical orders are then
#     computed in the post-swap frame (A, B, m, n and I, J are the post-swap ones, so
#     "big" in the K key is the post-swap A when m >= n);
#   * "position" is the first occurrence in the caller's A.labels ++ B.labels ++ C.labels;
#   * K-empty (k = 1 after lowering) and mode DIRECT dispatch to the native path for every
#     element: acc = +0, fma in canonical k order (a single fma for K-empty), then alpha/beta
#     exactly as §3.7.

INT64_MAX = 2**63 - 1
GEMM_DIM_MAX = 2**31 - 1        # §5 row 5: CUTLASS GemmCoord is int (EMULATE only)
EMULATE, DIRECT = "EMULATE", "DIRECT"


class Desc:
    """A strided tensor descriptor (§6 imd_tensor_t): extents, strides (elements), labels."""

    def __init__(self, extent, stride, label):
        assert len(extent) == len(stride) == len(label)
        self.extent, self.stride, self.label = list(extent), list(stride), list(label)

    def empty(self):
        return 0 in self.extent


def stride_rule(d: Desc) -> bool:
    """§5 row 4 on a non-empty tensor: over modes with extent > 1 sorted by |stride|,
    each |s_(t)| > sum_{u<t} |s_(u)| (e_(u) - 1)."""
    below = 0
    for a, _, e in sorted((abs(s), p, e) for p, (e, s) in enumerate(zip(d.extent, d.stride))
                          if e > 1):
        if a <= below:
            return False
        below += a * (e - 1)
    return True


def _radix_vec(modes, X):
    """§5 step 10: v[q] = sum_j s_X(mode_j) * digit_j(q), mixed radix, first mode fastest."""
    size = math.prod(e for _, e, _ in modes)
    v = [0] * size
    digits = [0] * len(modes)
    cur = 0
    for q in range(size):
        v[q] = cur
        for j, (_, e, st) in enumerate(modes):        # odometer increment
            digits[j] += 1
            cur += st[X]
            if digits[j] < e:
                break
            cur -= st[X] * e
            digits[j] = 0
    return v


class LazyVecs(Mapping):
    """The nine scatter vectors of a GemmView, each built by _radix_vec on first access
    and cached (lower(..., build_vec=False)). Holds only the fused modes, O(rank), so a
    status / lowering-only use of a legal 2^31-row descriptor costs no vector memory.
    The vectors, once built, are the same lists the eager lowering builds."""

    def __init__(self, modes, where):
        self._modes, self._where, self._cache = modes, where, {}

    def __getitem__(self, name):
        if name not in self._cache:
            X, g = self._where[name]                   # KeyError for an unknown name
            self._cache[name] = _radix_vec(self._modes[g], X)
        return self._cache[name]

    def __iter__(self):
        return iter(self._where)

    def __len__(self):
        return len(self._where)

    def built(self):
        """Names of the vectors materialized so far."""
        return set(self._cache)


class GemmView:
    """Result of lower(): the b x (m x n x k) GEMM view and its scatter vectors.

    order[g] is the canonical label order of group g in {I, J, K, L} (first fastest);
    stride[X][label] the merged strides in the POST-SWAP frame (X in A, B, C; 0 where the
    label is absent: the stride-0 lowering of step 6); vec[name] the int64 scatter vectors
    A_row, A_k, A_bat, B_k, B_col, B_bat, C_row, C_col, C_bat (post-swap A and B)."""

    VEC_ORDER = ("A_row", "A_k", "A_bat", "B_k", "B_col", "B_bat", "C_row", "C_col", "C_bat")

    def vec_region(self):
        """The §4a vec region contents in order (A: row, k, batch; B: k, col, batch; C: row,
        col, batch)."""
        out = []
        for name in self.VEC_ORDER:
            out += self.vec[name]
        return out

    def empty_output(self):
        return self.b == 0 or self.m == 0 or self.n == 0

    def pivot(self, x):
        """host/index_map.cpp pack_pivot of post-swap operand x (0: A, 1: B) on this view's fused modes (params.pack_pivot):
        (along_rows, radix)."""
        import params  # spec/params.py, beside this file (on sys.path: _load_moduli)
        X = "AB"[x]
        groups = [(e, st[X]) for _, e, st in self.fused["IJ"[x]] + self.fused["L"]]
        return params.pack_pivot(groups, self.fused["K"][0][2][X] if self.fused["K"] else 0)


def lower(A: Desc, B: Desc, C: Desc, mode=EMULATE, build_vec=True, orders=None) -> GemmView:
    """DESIGN §5 lowering with the legality rows 1-5 in precedence order (rows 6-7 are
    execute-time). Raises InvalidValue / NotSupported.

    build_vec=True (default) builds the nine scatter vectors eagerly as lists (2m + 2n +
    2k + 3b entries; tens of GB for a legal 2^31-row descriptor). build_vec=False
    makes v.vec a LazyVecs: every status, dimension, order and fusion result is the same,
    lowering costs O(rank) time and memory, and a vector is built (identically) only when
    it is read.

    orders (DESIGN v1.7 §6b.2, packed operands): {class: [labels]} replaces the canonical
    order of the given POST-SWAP classes (a permutation of the class's kept labels): the
    orders a plan adopts from its packs. Fusion (step 9) is then applied in that order."""
    T = {"A": A, "B": B, "C": C}
    for d in T.values():
        if any(e < 0 for e in d.extent):
            raise InvalidValue("negative extent")
    ext, members, ms, first = {}, {}, {}, {}
    pos = 0
    for X in ("A", "B", "C"):                          # steps 1-2
        d = T[X]
        for e, s, l in zip(d.extent, d.stride, d.label):
            if ext.setdefault(l, e) != e:
                raise InvalidValue(f"row 1: extent mismatch for label {l}")
            members.setdefault(l, []).append(X)
            ms[(X, l)] = ms.get((X, l), 0) + s
            first.setdefault(l, pos)
            pos += 1
    if len(set(C.label)) != len(C.label):
        raise NotSupported("row 2: repeated label in C")
    for l, mem in members.items():
        if set(mem) == {"C"} and ext[l] > 1:
            raise NotSupported("row 3: label only in C with extent > 1")
    if not C.empty() and not stride_rule(C):
        raise InvalidValue("row 4: C fails the sorted-|stride| rule")
    if any(abs(v) > INT64_MAX for v in ms.values()):
        raise InvalidValue("row 5: merged diagonal stride")
    for d in T.values():
        if not d.empty() and sum(abs(s) * (e - 1) for e, s in zip(d.extent, d.stride)) > INT64_MAX:
            raise InvalidValue("row 5: span")
    cls = {}
    for l, mem in members.items():                     # steps 4-7
        s = set(mem)
        cls[l] = ("L" if s == {"A", "B", "C"} else "I" if s == {"A", "C"} else
                  "J" if s == {"B", "C"} else "I" if s == {"C"} else "K")
    size = {g: math.prod(ext[l] for l in cls if cls[l] == g and ext[l] != 1) for g in "IJKL"}
    if any(v > INT64_MAX for v in size.values()):
        raise InvalidValue("row 5: extent product")
    stride = {X: {l: ms.get((X, l), 0) for l in ext} for X in "ABC"}
    # step 8, coalescing: C's smallest-|stride| mode with extent > 1 in I -> swap roles
    swapped = False
    if not C.empty():
        kept = [(abs(s), p) for p, (e, s) in enumerate(zip(C.extent, C.stride)) if e > 1]
        if kept:
            swapped = cls[C.label[min(kept)[1]]] == "I"
    if swapped:
        stride["A"], stride["B"] = stride["B"], stride["A"]
        cls = {l: {"I": "J", "J": "I"}.get(c, c) for l, c in cls.items()}
        size["I"], size["J"] = size["J"], size["I"]
    v = GemmView()
    v.m, v.n, v.k, v.b = size["I"], size["J"], size["K"], size["L"]
    v.swapped = swapped
    for x, y in ((v.m, v.k), (v.k, v.n), (v.m, v.n)):
        if v.b * x * y > INT64_MAX:
            raise InvalidValue("row 5: operand size")
    if mode == EMULATE and not v.empty_output() and v.k >= 2 and \
            (v.m > GEMM_DIM_MAX or -(-v.n // 16) * 16 > GEMM_DIM_MAX):
        raise InvalidValue("row 5: m or n_hat > 2^31-1 (EMULATE, k >= 2)")
    # step 8: canonical orders (post-swap frame, see ORACLE-CHOICE above)
    big, oth = ("A", "B") if v.m >= v.n else ("B", "A")

    def a(X, l):
        return abs(stride[X][l])

    keys = {"I": lambda l: (a("C", l), a("A", l), first[l]),
            "J": lambda l: (a("C", l), a("B", l), first[l]),
            "L": lambda l: (a("C", l), a("A", l), a("B", l), first[l]),
            "K": lambda l: (a(big, l), a(oth, l), first[l])}
    v.order = {g: sorted((l for l in cls if cls[l] == g and ext[l] != 1), key=keys[g])
               for g in "IJKL"}
    for g, lst in (orders or {}).items():              # §6b.2: adopted orders
        assert sorted(lst) == sorted(v.order[g]), f"adopted {g} order {lst} vs {v.order[g]}"
        v.order[g] = list(lst)
    v.ext, v.stride, v.first = ext, stride, first
    # step 9: within each group, in canonical order, merge consecutive modes g, g' iff
    # s_X(g') = s_X(g) e(g) for EVERY tensor X carrying the group (stride-0 carriers too).
    # A tensor that does not carry the group has stride 0 on both, where the test holds
    # trivially, so testing all three tensors is the rule.
    v.fused = {}
    for g in "IJKL":
        fused = []                                     # [labels, extent, {X: stride}]
        for l in v.order[g]:
            if fused and all(stride[X][l] == fused[-1][2][X] * fused[-1][1] for X in "ABC"):
                fused[-1][0].append(l)
                fused[-1][1] *= ext[l]
            else:
                fused.append([[l], ext[l], {X: stride[X][l] for X in "ABC"}])
        v.fused[g] = fused
    v.vec = {}
    if not v.empty_output():
        modes = {g: [(tuple(ls), e, st) for ls, e, st in v.fused[g]] for g in "IJKL"}
        where = {"A_row": ("A", "I"), "A_k": ("A", "K"), "A_bat": ("A", "L"),
                 "B_k": ("B", "K"), "B_col": ("B", "J"), "B_bat": ("B", "L"),
                 "C_row": ("C", "I"), "C_col": ("C", "J"), "C_bat": ("C", "L")}
        if build_vec:
            for name, (X, g) in where.items():
                v.vec[name] = _radix_vec(modes[g], X)
        else:
            v.vec = LazyVecs(modes, where)
    return v


class Tensor:
    """Tensor data for contract_tensor: a flat list of floats `buf`, the index `base` of
    the element with all mode indices 0 (strides may be negative), and a Desc."""

    def __init__(self, buf, base, desc: Desc):
        self.buf, self.base, self.desc = buf, base, desc


def contract_tensor(A: Tensor, B: Tensor, C: Tensor, alpha: float, beta: float, N: int,
                    rounding: str = "RN", g: int | None = None, mode=EMULATE,
                    chunk: int = K_C_ALIGNED, trace: dict | None = None, orders=None,
                    packs=None, k_align=None):
    """C[I,J,L] <- alpha sum_K A[I,K,L] B[K,J,L] + beta C[I,J,L] (DESIGN §1) through the
    §5 lowering. Returns a new flat list for C's buffer (elements C does not address are
    copied unchanged). Dispatch (§3.7, §4):
      SCALE  alpha = 0 or k = 0: C <- beta == 0 ? +0 : RN(beta C); A, B not read;
      DIRECT K-empty (k = 1 after lowering) or mode DIRECT: native fma dot, acc = +0;
      GEMM   otherwise: contract() per batch lambda on the gathered canonical matrices.
    `trace` receives view, kind and, per batch of the GEMM path, contract()'s trace.
    DESIGN v1.7 §6b: `orders` = adopted canonical orders (lower(orders=...)); `packs` =
    (packed A or None, packed B or None), each a PackedOperand of the CALLER's operand:
    the plan's lowering adopts the packs' orders (lower_packed: PackMismatch on a key
    mismatch) and the emulated path reads sigma, the flags and the residues from the packed
    bytes (A / B themselves only on the native path of flagged elements).
    §6b.12 (issue 82): buf = None is data = NULL. Where A / B are read (alpha != 0, k != 0) it
    is InvalidValue unless that operand is packed and mode is EMULATE; flagged elements are
    then NaN (contract()).
    §4b: k_align = the plan's K-alignment policy or forced A (None: K_ALIGN_POLICY); it changes
    no value (the in-line path is values-only), only which packs are compatible."""
    if not (N_MIN <= N <= N_MAX):
        raise InvalidValue(f"N={N}")
    if rounding not in ("RN", "TRUNC") or mode not in (EMULATE, DIRECT):
        raise InvalidValue("option")
    if not (g in (None, 0) or 1 <= g <= N):
        raise InvalidValue(f"g={g}")
    info = None
    if packs is not None and any(pk is not None for pk in packs):
        assert orders is None, "a packed plan adopts the packs' orders"
        view, info = lower_packed(A.desc, B.desc, C.desc, mode,
                                  tuple(pk.desc if pk is not None else None for pk in packs),
                                  N, rounding,
                                  fmts=tuple(pk.fmt if pk is not None else None for pk in packs),
                                  k_align=k_align)
    else:
        view = lower(A.desc, B.desc, C.desc, mode, orders=orders)
    for x, T in enumerate((A, B)):            # §6 null rule with §6b.12; before the empty output
        if T.buf is None and alpha != 0.0 and view.k != 0 and (info is None or packs[x] is None
                                                               or mode != EMULATE):
            raise InvalidValue("null data of an operand that is read")
    out = list(C.buf)
    if trace is not None:
        trace.update(view=view, batches=[], kind="NOOP", packed=info)
    if view.empty_output():
        return out
    m, n, k, b, vec = view.m, view.n, view.k, view.b, view.vec
    # plan time: §3.2 RN acceptance applies only when the emulated GEMM would run
    if mode == EMULATE and k > 1:
        Plan(N, k, rounding, g, chunk)
    opA, opB = (B, A) if view.swapped else (A, B)     # post-swap A' is the caller's B
    reads_ab = alpha != 0.0 and k != 0
    kind = "SCALE" if not reads_ab else "DIRECT" if (mode == DIRECT or k == 1) else "GEMM"
    if trace is not None:
        trace["kind"] = kind

    def gather_a(lam):
        return None if opA.buf is None else [[opA.buf[opA.base + vec["A_bat"][lam] + vec["A_row"][i] + vec["A_k"][h]]
                 for h in range(k)] for i in range(m)]

    def gather_b(lam):
        return None if opB.buf is None else [[opB.buf[opB.base + vec["B_bat"][lam] + vec["B_k"][h] + vec["B_col"][j]]
                 for j in range(n)] for h in range(k)]

    def c_off(lam, i, j):
        return C.base + vec["C_bat"][lam] + vec["C_row"][i] + vec["C_col"][j]

    for lam in range(b):
        Cl = ([[C.buf[c_off(lam, i, j)] for j in range(n)] for i in range(m)]
              if beta != 0.0 else None)                 # C is not read when beta = 0
        if kind == "SCALE":
            res = [[(0.0 if beta == 0.0 else mul(beta, Cl[i][j])) for j in range(n)]
                   for i in range(m)]
        elif kind == "DIRECT":
            Al, Bl = gather_a(lam), gather_b(lam)
            res = [[None] * n for _ in range(m)]
            for i in range(m):
                for j in range(n):
                    D = native_dot(Al[i], [Bl[h][j] for h in range(k)])
                    E = D if alpha == 1.0 else mul(alpha, D)
                    res[i][j] = E if beta == 0.0 else fma(beta, Cl[i][j], E)
        else:
            t = {} if trace is not None else None
            ext = {"A": None, "B": None}
            if info is not None:      # §6b: the packed post-swap operands' sigma, flags, planes
                for x, role in enumerate(info["roles"]):
                    if packs[x] is not None:
                        ext[role] = pack_rows(info["views"][x], packs[x].data, lam,
                                              m if role == "A" else n)
            res = contract(gather_a(lam), gather_b(lam), Cl, alpha, beta, N, rounding, g,
                           chunk, m=m, n=n, k=k, trace=t, ext_a=ext["A"], ext_b=ext["B"])
            if trace is not None:
                trace["batches"].append(t)
        for i in range(m):
            for j in range(n):
                out[c_off(lam, i, j)] = res[i][j]
    return out


# ---------------------------------------------------------------------------------------
# §6b Packed operands (DESIGN v1.7, ROADMAP D1)
# ---------------------------------------------------------------------------------------
#
# A packed operand X: per row (lambda, rho) its sigma (§3.2) and flag (§3.1) and the residues
# of ALL N moduli over the whole canonical K (§3.3, §3.4), in the §6b.4 byte layout (format
# 1). pack() produces exactly those bytes; a plan built against a pack adopts the pack's
# canonical orders of K, L and X's row class (lower_packed); the packed contraction reads
# the packed sigma, flags and residues (contract_tensor(packs=...)). Literal transcription
# of DESIGN §6b.1-§6b.5; the choices §6b leaves to the implementation are marked
# ORACLE-CHOICE and are the library's (src/host/pack.cpp).

PACK_FORMAT_A16, PACK_FORMAT_A64 = 1, 2   # §6b.4 FORMAT word: k_hat = ceil(k)_16 / ceil(k)_64
PACK_FORMAT_ALIGN = {PACK_FORMAT_A16: 16, PACK_FORMAT_A64: 64}
ORDER_AUTO, ORDER_GIVEN = "AUTO", "GIVEN"
# §6b.4 flag bytes: a finite row, a row with Inf / NaN, and (§6b.12) a row begun but not packed
FLAG_GOOD, FLAG_NONFINITE, FLAG_NEVER_PACKED = 0, 1, 2


def pack_format_for(k, policy=None):
    """§4b / §6b.4: the format of a pack (or of a plan's slot key) of contraction length k:
    1 for A = 16, 2 for A = 64, A = k_align_of(k, policy)."""
    return PACK_FORMAT_A64 if k_align_of(k, policy) == 64 else PACK_FORMAT_A16


# the newest format written: a large k's format under the policy (A16: 1, AUTO: 2)
PACK_FORMAT = pack_format_for(K_PAD64_MIN + 1)
# PACK_MISMATCH reasons (imd_lowering_t v5 pack_mismatch, immerdink_host.h IMD_PACK_MISMATCH_*)
(MISMATCH_FORMAT, MISMATCH_MODULI, MISMATCH_ROUNDING, MISMATCH_CLASSES, MISMATCH_EXTENTS,
 MISMATCH_STRIDES, MISMATCH_ORDER) = range(1, 8)
UINT64_MAX = 2**64 - 1


class PackMismatch(Exception):
    """Plan-time PACK_MISMATCH (§6b.5) with its reason code (MISMATCH_*)."""

    def __init__(self, reason, msg):
        super().__init__(msg)
        self.reason = reason


class PackDesc:
    """imd_pack_desc_t (§6b.5): the operand X (a Desc), N, rounding, the order mode and the
    label lists K (contracted), L (batch) and, for GIVEN, R (rows; AUTO: None)."""

    def __init__(self, tensor: Desc, N, rounding="RN", order=ORDER_AUTO, contracted=(),
                 batch=(), rows=None):
        self.tensor, self.N, self.rounding, self.order = tensor, N, rounding, order
        self.contracted, self.batch = list(contracted), list(batch)
        self.rows = None if rows is None else list(rows)


class PackedOperand:
    """A pack (desc + the bytes imd_pack wrote + its format, §4b) for contract_tensor(packs=...).
    fmt None: the format the policy gives the pack's k (what imd_pack_create resolves)."""

    def __init__(self, desc: PackDesc, data, fmt=None):
        self.desc, self.data, self.fmt = desc, bytes(data), fmt


def _fuse_x(modes):
    """§6b.2 key part 4: fuse consecutive (extent, stride) modes over X's strides alone
    (merge iff s' = s e)."""
    out = []
    for e, st in modes:
        if out and st == out[-1][1] * out[-1][0]:
            out[-1] = (out[-1][0] * e, out[-1][1])
        else:
            out.append((e, st))
    return out


def pack_key(N, rounding, b, r, k, fused, fmt=None):
    """§6b.2 compatibility key: FORMAT (§4b: 1 = A16, 2 = A64; None: the policy's for k), N,
    rounding (RN 0, TRUNC 1), b, r, k, then per class L, R, K the number of fused modes and
    their (extent, stride in X)."""
    fmt = pack_format_for(k) if fmt is None else fmt
    words = [fmt, N, 0 if rounding == "RN" else 1, b, r, k]
    for c in ("L", "R", "K"):
        words.append(len(fused[c]))
        for e, st in fused[c]:
            words += [e, st]
    return tuple(words)


def _key_kinds(key):
    """The reason code of every word of a key (EXTENTS for b, r, k, counts and extents)."""
    kinds = [MISMATCH_FORMAT, MISMATCH_MODULI, MISMATCH_ROUNDING] + [MISMATCH_EXTENTS] * 3
    p = 6
    for _ in range(3):
        cnt = key[p]
        kinds.append(MISMATCH_EXTENTS)
        kinds += [MISMATCH_EXTENTS, MISMATCH_STRIDES] * cnt
        p += 1 + 2 * cnt
    return kinds


def key_mismatch(slot_key, pack_key_):
    """0 if equal, else the reason code of the first differing word (by the slot key's
    structure; if one key is a prefix of the other, a count differed first: EXTENTS), the
    FORMAT word 0 compared LAST (§6b.5, v1.13 §4b review 2026-10-05): FORMAT then means "the
    same tensor in another K alignment" (in-process only through the test hook), and a pack
    of another k across K_PAD64_MIN (k = 96 against a plan of k = 97) is EXTENTS. An unknown
    format word is rejected earlier (lower_packed)."""
    if slot_key == pack_key_:
        return 0
    kinds = _key_kinds(slot_key)
    for i, (x, y) in enumerate(zip(slot_key[1:], pack_key_[1:]), 1):
        if x != y:
            return kinds[i]
    if len(slot_key) != len(pack_key_):
        return MISMATCH_EXTENTS
    return MISMATCH_FORMAT


def fnv1a64(words):
    """§6b.5 key_digest: FNV-1a (64-bit) over the key words as little-endian int64 bytes."""
    h = 0xcbf29ce484222325
    for w in words:
        for byte in (w & UINT64_MAX).to_bytes(8, "little"):
            h = ((h ^ byte) * 0x100000001b3) & UINT64_MAX
    return h


def pack_layout(b, r, k, N, fmt=None):
    """§6b.4 format fmt (1: k_hat = ceil(k)_16; 2, §4b: ceil(k)_64), typed from DESIGN
    (independently of params.pack_layout, which test_oracle cross-checks): {region: (offset,
    bytes)} for sig, flag, res and pack_bytes; ({}, 0) for b r k = 0. InvalidValue past
    uint64. fmt None: the policy's format for k."""
    if b * r * k == 0:
        return {}, 0
    fmt = pack_format_for(k) if fmt is None else fmt
    kh = k_hat_of(k, PACK_FORMAT_ALIGN[fmt])
    sizes = (("sig", 2 * b * r), ("flag", b * r),
             ("res", N * b * r * kh + (-(-r // 16) * 16 - r) * kh))
    regs, off = {}, 0
    for name, nbytes in sizes:
        regs[name] = (off, nbytes)
        off += -(-nbytes // 256) * 256
        if nbytes > UINT64_MAX or off > UINT64_MAX:
            raise InvalidValue("§6b.4: pack size exceeds uint64")
    return regs, off


def pack_ws_bytes(b, r, k):
    """ORACLE-CHOICE (the library's choice, §6b.5 pack_ws_bytes "may be 0"): imd_pack keeps
    X's scatter vectors (rows, k-bar, batches; int64) in its workspace: 8 (r + k + b)
    aligned to 256, 0 for an empty pack."""
    return 0 if b * r * k == 0 else -(-8 * (r + k + b) // 256) * 256


class PackView:
    """pack_lower(): the pack's classes, sizes, canonical orders, X-only fused modes, key and
    layout (what imd_pack_layout reports, plus the orders)."""


def _T_of(N):
    P = math.prod(MODULI[:N])
    return math.isqrt((P - 1) // 2)


def pack_lower(pd: PackDesc, fmt=None) -> PackView:
    """imd_pack_layout / imd_pack_create (§6b.3, §6b.5): validate the pack descriptor and
    lower X alone. InvalidValue: N, rounding, order out of range; a listed label not in X,
    listed twice or in two lists; GIVEN with a missing row label; AUTO with rows; §5 rows 1
    and 5 on X alone (extent mismatch of a repeated label; negative extent; merged stride,
    span, class extent product or pack size overflow). NotSupported: K empty after lowering
    (k = 1), or RN with k >= 2 and kappa >= T. AUTO orders each class by (|s_X| after the
    diagonal merge, first position in X's labels). §4b: fmt = the pack's format (None: the
    policy's format for the pack's k, as imd_pack_create resolves it; 1 or 2 forced: the
    library's test hook)."""
    if not (N_MIN <= pd.N <= N_MAX):
        raise InvalidValue(f"N={pd.N}")
    if pd.rounding not in ("RN", "TRUNC") or pd.order not in (ORDER_AUTO, ORDER_GIVEN):
        raise InvalidValue("rounding / order")
    X = pd.tensor
    if any(e < 0 for e in X.extent):
        raise InvalidValue("negative extent")
    ext, ms, first = {}, {}, {}
    for p, (e, st, l) in enumerate(zip(X.extent, X.stride, X.label)):
        if ext.setdefault(l, e) != e:
            raise InvalidValue(f"row 1: extent mismatch for label {l}")
        ms[l] = ms.get(l, 0) + st
        first.setdefault(l, p)
    K, L = pd.contracted, pd.batch
    if pd.order == ORDER_AUTO:
        if pd.rows:
            raise InvalidValue("AUTO with rows")
        R = None
    else:
        R = list(pd.rows or [])
    listed = K + L + (R or [])
    if any(l not in ext for l in listed) or len(set(listed)) != len(listed):
        raise InvalidValue("a listed label not in X, listed twice or in two lists")
    if R is None:
        R = [l for l in ext if l not in K and l not in L]
    elif set(listed) != set(ext):
        raise InvalidValue("GIVEN without every row label")
    if any(abs(v) > INT64_MAX for v in ms.values()):
        raise InvalidValue("row 5: merged stride")
    if not X.empty() and sum(abs(st) * (e - 1) for e, st in zip(X.extent, X.stride)) > INT64_MAX:
        raise InvalidValue("row 5: span")
    lists = {"K": K, "L": L, "R": R}
    size = {c: math.prod(ext[l] for l in lists[c] if ext[l] != 1) for c in "KLR"}
    if any(v > INT64_MAX for v in size.values()):
        raise InvalidValue("row 5: extent product")
    v = PackView()
    v.N, v.rounding = pd.N, pd.rounding
    v.b, v.r, v.k = size["L"], size["R"], size["K"]
    v.format = pack_format_for(v.k) if fmt is None else fmt
    v.k_hat = k_hat_of(v.k, PACK_FORMAT_ALIGN[v.format])
    v.kappa = ceil_sqrt(v.k) if v.k > 0 else 0
    v.regs, v.pack_bytes = pack_layout(v.b, v.r, v.k, pd.N, v.format)   # InvalidValue on overflow
    v.pack_ws = pack_ws_bytes(v.b, v.r, v.k)
    if not any(ext[l] != 1 for l in K):
        raise NotSupported("§6b.3: K empty after lowering (every contraction is DIRECT)")
    if pd.rounding == "RN" and v.k >= 2 and v.kappa >= _T_of(pd.N):
        raise NotSupported("§6b.3: kappa >= T (RN)")
    key = (lambda l: (abs(ms[l]), first[l])) if pd.order == ORDER_AUTO else None
    v.order = {c: [l for l in (sorted(lists[c], key=key) if key else lists[c]) if ext[l] != 1]
               for c in "KLR"}
    v.ext, v.stride = ext, ms
    v.fused = {c: _fuse_x([(ext[l], ms[l]) for l in v.order[c]]) for c in "LRK"}
    v.key = pack_key(pd.N, pd.rounding, v.b, v.r, v.k, v.fused, v.format)
    v.digest = fnv1a64(v.key)
    return v


def _x_vec(fused):
    return _radix_vec([(None, e, {"X": st}) for e, st in fused], "X")


def _pack_row(out, v: PackView, plan: Plan, idx, row):
    """Every byte of row idx = lambda r + rho of a pack (§6b.4): sigma, flag, and in each plane
    k_hat bytes: the residues of `row` and the zero K padding."""
    so, fo, ro = v.regs["sig"][0], v.regs["flag"][0], v.regs["res"][0]
    sigma, flag, *_ = scale_vector(row, plan)
    out[so + 2 * idx:so + 2 * idx + 2] = (sigma & 0xFFFF).to_bytes(2, "little")
    out[fo + idx] = FLAG_NONFINITE if flag else FLAG_GOOD
    q = [quantize(x, sigma, v.rounding) for x in row]
    for l in range(v.N):
        base = ro + (l * v.b * v.r + idx) * v.k_hat
        out[base:base + v.k_hat] = bytes([residue(mu, ep, plan.p[l]) & 0xFF for mu, ep in q]
                                         + [0] * (v.k_hat - v.k))
    return sigma, flag


def pack(X: Tensor, pd: PackDesc, trace: dict | None = None, fmt=None) -> bytearray:
    """imd_pack (§6b.1, §6b.4): the packed bytes of X (X.desc is the operand; pd.tensor must
    describe the same element map) in format fmt (§4b: 1 = A16, 2 = A64; None = the policy's
    format for the pack's k). Every byte of [0, pack_bytes) is defined: sigma, flags,
    residues of plane l at l b r k_hat + (lambda r + rho) k_hat + k-bar, zero K padding
    k-bar in [k, k_hat), a zero tail and zero alignment gaps."""
    v = pack_lower(pd, fmt)
    out = bytearray(v.pack_bytes)
    if v.pack_bytes == 0:
        return out
    plan = Plan(pd.N, v.k, pd.rounding)
    vL, vR, vK = _x_vec(v.fused["L"]), _x_vec(v.fused["R"]), _x_vec(v.fused["K"])
    sig, flg = [], []
    for lam in range(v.b):
        for rho in range(v.r):
            row = [X.buf[X.base + vL[lam] + vR[rho] + vK[h]] for h in range(v.k)]
            sigma, flag = _pack_row(out, v, plan, lam * v.r + rho, row)
            sig.append(sigma)
            flg.append(flag)
    if trace is not None:
        trace.update(view=v, sigma=sig, flags=flg)
    return out


# §6b.12 Packing in pieces (issue 82; docs/NOTES-82.md, spec/PackPieces.tla): begin once per
# fill, then one call per piece, a box of X held in its own buffer. X as a whole need not exist.

PIECE_CUTS_K, PIECE_NOT_A_RUN = "CUTS_K", "NOT_A_RUN"     # why a box is not a legal piece


class PieceRefused(Exception):
    """A box that is not a legal piece: the reason (PIECE_*), the mode of X that has to be
    complete and is not, and the smallest legal box around the requested one."""

    def __init__(self, reason, mode, start, extent):
        super().__init__(f"{reason}: mode {mode} must be complete")
        self.reason, self.mode, self.start, self.extent = reason, mode, start, extent


def _piece_parent(pd: PackDesc, fmt):
    """The pack's view; InvalidValue if two elements of X share an address (C's rule, §5 row 4,
    after the diagonal merge): the key would not fix the row order (PackPieces KeyFixesRows)."""
    v = pack_lower(pd, fmt)
    labs = list(v.ext)
    if v.pack_bytes and not stride_rule(Desc([v.ext[l] for l in labs],
                                             [v.stride[l] for l in labs], labs)):
        raise InvalidValue("§6b.12: the strides of X do not give every element its own address")
    return v


def piece_layout(pd: PackDesc, start, extent, fmt=None):
    """imd_pack_piece_layout: (first row, rows, workspace bytes) of the box [start, start +
    extent) (per mode of X). An empty box or pack is legal and has no rows. InvalidValue: out
    of range, or a repeated label with different ranges. PieceRefused: the rule (PackPieces
    RunRule): every K label complete; over the kept labels R then L in the pack's order, first
    fastest, every label faster than one with more than one index is complete."""
    v = _piece_parent(pd, fmt)
    X = pd.tensor
    if not len(start) == len(extent) == len(X.extent):
        raise InvalidValue("piece rank")
    box = {}
    for s, e, full, l in zip(start, extent, X.extent, X.label):
        if s < 0 or e < 0 or s + e > full or box.setdefault(l, (s, e)) != (s, e):
            raise InvalidValue("piece range")
    if v.pack_bytes == 0 or 0 in extent:
        return 0, 0, 0
    kept = v.order["R"] + v.order["L"]
    slow = max((d for d, l in enumerate(kept) if box[l][1] > 1), default=0)
    need = v.order["K"] + kept[:slow]                     # the labels that must be complete
    bad = next((l for l in need if box[l][1] != v.ext[l]), None)
    if bad is not None:
        full = [(0, v.ext[l]) if l in need else box[l] for l in X.label]
        raise PieceRefused(PIECE_CUTS_K if bad in v.order["K"] else PIECE_NOT_A_RUN,
                           X.label.index(bad), [s for s, _ in full], [e for _, e in full])
    first, radix = 0, 1
    for l in kept:
        first += box[l][0] * radix
        radix *= v.ext[l]
    b, r = (math.prod(box[l][1] for l in v.order[c]) for c in "LR")
    return first, b * r, pack_ws_bytes(b, r, v.k)


def pack_begin(pd: PackDesc, out: bytearray, fmt=None):
    """imd_pack_begin: every row's flag becomes 2 (never packed); the bytes that belong to no
    row (alignment gaps, the tail after the last plane) become 0. The sigma and the residues
    keep their old bytes: the pieces write them."""
    v = _piece_parent(pd, fmt)
    assert len(out) >= v.pack_bytes
    if v.pack_bytes == 0:
        return
    rows = v.b * v.r
    (so, _), (fo, _), (ro, _) = v.regs["sig"], v.regs["flag"], v.regs["res"]
    for lo, hi in ((so + 2 * rows, fo), (fo + rows, ro), (ro + v.N * rows * v.k_hat, v.pack_bytes)):
        out[lo:hi] = bytes(hi - lo)
    out[fo:fo + rows] = bytes([FLAG_NEVER_PACKED]) * rows


def pack_piece(P: Tensor, pd: PackDesc, start, out: bytearray, fmt=None):
    """imd_pack_piece: encode the box of X at `start` held in P (P.desc: the box's extents and
    the strides of P's own buffer, mode p being mode p of X; its labels are not used) into the rows it owns; no other byte is written.
    The row order, the K order, k_hat and the distance between planes are the pack's."""
    v = _piece_parent(pd, fmt)
    if len(P.desc.extent) != len(pd.tensor.extent):
        raise InvalidValue("piece rank")
    ext, st = {}, {}
    for e, s, l in zip(P.desc.extent, P.desc.stride, pd.tensor.label):   # modes by position
        ext[l], st[l] = e, st.get(l, 0) + s
    if not P.desc.empty() and (any(abs(s) > INT64_MAX for s in st.values()) or sum(
            abs(s) * (e - 1) for e, s in zip(P.desc.extent, P.desc.stride)) > INT64_MAX):
        raise InvalidValue("row 5: the piece's stride or span")
    first, rows, _ = piece_layout(pd, start, P.desc.extent, fmt)
    if rows == 0:
        return
    vrow, vk = (_x_vec([(ext[l], st[l]) for l in labs])
                for labs in (v.order["R"] + v.order["L"], v.order["K"]))
    plan = Plan(pd.N, v.k, pd.rounding)
    for i in range(rows):
        _pack_row(out, v, plan, first + i, [P.buf[P.base + vrow[i] + h] for h in vk])


def pack_rows(v: PackView, data, lam, rows):
    """(sigma, flags, planes[l][rho][h]) of batch lambda's rows rho < rows of a pack, as
    contract(ext_a / ext_b) takes them (h < k; the K padding is not read). The flags are the
    flag bytes (FLAG_*)."""
    so, fo, ro = v.regs["sig"][0], v.regs["flag"][0], v.regs["res"][0]
    plane = v.b * v.r * v.k_hat
    sig, flg, planes = [], [], []
    for rho in range(rows):
        idx = lam * v.r + rho
        sig.append(int.from_bytes(data[so + 2 * idx:so + 2 * idx + 2], "little", signed=True))
        flg.append(data[fo + idx])
    for l in range(v.N):
        pl = []
        for rho in range(rows):
            base = ro + l * plane + (lam * v.r + rho) * v.k_hat
            pl.append([x - 256 if x > 127 else x for x in data[base:base + v.k]])
        planes.append(pl)
    return sig, flg, planes


def _roles(view, x):
    """Post-swap role ("A" / "B") of the caller's operand x (0 = A, 1 = B), and its row class."""
    role = ("A", "B")[x] if not view.swapped else ("B", "A")[x]
    return role, ("I" if role == "A" else "J")


def pack_desc_for(A: Desc, B: Desc, C: Desc, mode, operand, N, rounding="RN") -> PackDesc:
    """imd_pack_desc_for (§6b.5): GIVEN with the classes and orders v1.5's unpacked plan of
    (A, B, C) uses for the caller's operand (0 = A, 1 = B). ORACLE-CHOICE (the library's):
    X's extent-1 labels (absent from the plan's orders) are appended to their class's list by
    membership (not in C: K; in C and the partner: L; else rows); a partner-only K label of
    the plan is not in X and is not listed (such a plan never matches: CLASSES)."""
    v = lower(A, B, C, mode, build_vec=False)
    X, P = (A, B) if operand == 0 else (B, A)
    role, rowcls = _roles(v, operand)
    xl = list(dict.fromkeys(X.label))
    K = [l for l in v.order["K"] if l in xl]
    L = [l for l in v.order["L"] if l in xl]
    R = [l for l in v.order[rowcls] if l in xl]    # (an extent-0 C-only label is in I, §5 7)
    for l in xl:
        if l in K or l in L or l in R:
            continue
        (K if l not in C.label else L if l in P.label else R).append(l)
    return PackDesc(X, N, rounding, ORDER_GIVEN, K, L, R)


def lower_packed(A: Desc, B: Desc, C: Desc, mode, packs, N, rounding="RN", build_vec=True,
                 fmts=(None, None), k_align=None):
    """imd_plan_create_packed's plan-time checks after §5 rows 1-5 (lower) and before the
    §3.2 RN acceptance (§6b.5): per packed caller operand (A, then B) the pack descriptor's
    own status (pack_lower), then PACK_MISMATCH reasons MODULI, ROUNDING, CLASSES (the
    pack's labels map onto X's by mode position, a consistent bijection; the plan's K, L and
    X's row class equal the pack's classes; a partner-only K label is CLASSES); both packed:
    ORDER if their K or L orders differ; then the plan ADOPTS the packs' orders (K, L, X's
    row class) and each slot key, computed from the adopted lowering restricted to X, must
    equal the pack's key (EXTENTS / STRIDES: the first differing word). Returns (view, info).
    §4b: fmts = each pack's format (None: the policy's for its k); the slot key's FORMAT word
    is the PLAN's format, of its own resolved A (k_align: a policy or a forced 16 / 64, None =
    K_ALIGN_POLICY), never "the newest format". Reason order (DESIGN §6b.5, the same in
    analysis.cpp, review 2026-10-05 must-fix 4): an UNKNOWN format word (not 1 or 2) is FORMAT
    first, before MODULI; a known format of the other alignment is compared LAST, after every
    other key word (key_mismatch), so FORMAT means "the same tensor in the other alignment"
    (impossible under AUTO: both resolve A from the same k; reachable through the test hook)
    and a pack of k = 96 offered to a plan of k = 97 is EXTENTS."""
    v0 = lower(A, B, C, mode, build_vec=False)
    pvs = [pack_lower(pd, f) if pd is not None else None for pd, f in zip(packs, fmts)]
    adopted = [None, None]
    roles = [_roles(v0, x)[0] for x in (0, 1)]
    for x, (Xd, pd, pv) in enumerate(zip((A, B), packs, pvs)):
        if pd is None:
            continue
        if pv.key[0] not in PACK_FORMAT_ALIGN:      # a future / foreign key layout
            raise PackMismatch(MISMATCH_FORMAT, f"operand {x}: unknown pack format {pv.key[0]}")
        if pv.N != N:
            raise PackMismatch(MISMATCH_MODULI, f"operand {x}: pack N {pv.N} != {N}")
        if pv.rounding != rounding:
            raise PackMismatch(MISMATCH_ROUNDING, f"operand {x}: pack rounding")
        if len(pd.tensor.label) != len(Xd.label):
            raise PackMismatch(MISMATCH_CLASSES, f"operand {x}: rank differs")
        mp = {}
        for lp, lx in zip(pd.tensor.label, Xd.label):
            if mp.setdefault(lp, lx) != lx:
                raise PackMismatch(MISMATCH_CLASSES, f"operand {x}: labels do not map")
        if len(set(mp.values())) != len(mp):
            raise PackMismatch(MISMATCH_CLASSES, f"operand {x}: labels do not map")
        role, rowcls = _roles(v0, x)
        if any(l not in Xd.label for l in v0.order["K"]):
            raise PackMismatch(MISMATCH_CLASSES, f"operand {x}: partner-only K label")
        o = {"K": [mp[l] for l in pv.order["K"]], "L": [mp[l] for l in pv.order["L"]],
             rowcls: [mp[l] for l in pv.order["R"]]}
        for c in ("K", "L", rowcls):
            if set(o[c]) != set(v0.order[c]):
                raise PackMismatch(MISMATCH_CLASSES, f"operand {x}: class {c} differs")
        adopted[x] = o
    if adopted[0] is not None and adopted[1] is not None and \
            (adopted[0]["K"] != adopted[1]["K"] or adopted[0]["L"] != adopted[1]["L"]):
        raise PackMismatch(MISMATCH_ORDER, "the two packs' K or L orders differ")
    orders = {}
    for o in adopted:
        if o is not None:
            for c, lst in o.items():
                orders.setdefault(c, lst)
    v = lower(A, B, C, mode, build_vec=build_vec, orders=orders)
    keys, reasons = [None, None], [0, 0]
    for x in (0, 1):
        if pvs[x] is None:
            continue
        role, rowcls = _roles(v, x)
        st = v.stride[role]
        fused = {c: _fuse_x([(v.ext[l], st[l]) for l in v.order[g]])
                 for c, g in (("L", "L"), ("R", rowcls), ("K", "K"))}
        keys[x] = pack_key(N, rounding, v.b, v.m if role == "A" else v.n, v.k, fused,
                           pack_format_for(v.k, k_align))
        reasons[x] = key_mismatch(keys[x], pvs[x].key)
    # Both packs' other key words first, then the 1-vs-2 FORMAT of either (v1.13 stage 2: the
    # one rule of DESIGN §4b.5 / §6b.5, PackedOperand Reason, analysis.cpp analyze_packed).
    for x in (0, 1):
        if reasons[x] and reasons[x] != MISMATCH_FORMAT:
            raise PackMismatch(reasons[x], f"operand {x}: slot key differs (reason {reasons[x]})")
    for x in (0, 1):
        if reasons[x]:
            raise PackMismatch(reasons[x], f"operand {x}: pack format {pvs[x].key[0]} != the "
                               f"plan's {keys[x][0]}")
    packed_roles = {roles[x] for x in (0, 1) if pvs[x] is not None}
    return v, {"views": pvs, "keys": keys, "roles": roles, "packed_roles": packed_roles,
               "orders": orders}


# ---------------------------------------------------------------------------------------
# §6j imd_contract_to_pack (DESIGN v1.26): a product's output written as a reader's pack
# ---------------------------------------------------------------------------------------
#
# The library writes, from the product's residues W, the bytes of imd_contract (alpha = 1,
# beta = 0) followed by imd_pack under the reader's descriptor. The oracle is exactly that
# composition; it adds only the legality rules of imd_output_pack_layout. spec/to_pack.py
# models the kernels (K6P, K6, K6X) and is checked against contract_to_pack (test (15)).

OUT_PACK_OK, OUT_PACK_NO_W, OUT_PACK_MODULI, OUT_PACK_ROUNDING, OUT_PACK_MODES, OUT_PACK_ROW_LENGTH = range(6)
TO_PACK_N_MAX = 8                        # §6j: P < 2^64, so X fits a signed 64-bit word
TO_PACK_K_MAX = 2**24                    # §6j: the longest reader row


class ToPackRefused(NotSupported):
    """imd_contract_to_pack's NOT_SUPPORTED with the query's reason (OUT_PACK_*)."""

    def __init__(self, reason, msg):
        super().__init__(msg)
        self.reason = reason


def output_pack_layout(A: Desc, B: Desc, C: Desc, mode, pd: PackDesc, N, rounding="RN",
                       packs=(None, None), fmts=(None, None), k_align=None, fmt=None):
    """imd_output_pack_layout (§6j): (reason, view, pv). First the writer plan's own checks
    (lower / lower_packed and §3.2 RN acceptance: their exceptions), then the reader's
    (pack_lower: its exceptions), then the reasons in this order:
      MODULI     N > 8, or the reader's N is not the plan's;
      ROUNDING   the plan or the reader is not RN;
      NO_W       the plan has no residues: mode DIRECT, or k <= 1 (k = 0, or K empty);
      MODES      the reader's tensor is not C: another rank, or at some position another
                 extent or stride, or a label used twice (labels are matched by position);
      ROW_LENGTH the reader's k > 2^24.
    `packs`: the PackDesc of the caller's A and B, or None (in-line)."""
    if any(pk is not None for pk in packs):
        view, _ = lower_packed(A, B, C, mode, packs, N, rounding, build_vec=False, fmts=fmts,
                               k_align=k_align)
    else:
        view = lower(A, B, C, mode, build_vec=False)
    if mode == EMULATE and not view.empty_output() and view.k > 1:
        Plan(N, view.k, rounding)                    # §3.2 RN acceptance (NotSupported)
    pv = pack_lower(pd, fmt)
    X = pd.tensor
    if N > TO_PACK_N_MAX or pd.N != N:
        reason = OUT_PACK_MODULI
    elif rounding != "RN" or pd.rounding != "RN":
        reason = OUT_PACK_ROUNDING
    elif mode != EMULATE or view.k <= 1:
        reason = OUT_PACK_NO_W
    elif (len(X.extent) != len(C.extent) or X.extent != C.extent or X.stride != C.stride
          or len(set(X.label)) != len(X.label)):
        reason = OUT_PACK_MODES
    elif pv.k > TO_PACK_K_MAX:
        reason = OUT_PACK_ROW_LENGTH
    else:
        reason = OUT_PACK_OK
    return reason, view, pv


def contract_to_pack(A: Tensor, B: Tensor, C: Desc, pd: PackDesc, N, g=None,
                     chunk=K_C_ALIGNED, packs=None, k_align=None, trace=None, fmt=None) -> bytearray:
    """imd_contract_to_pack (§6j): the bytes of pack(contract_tensor(A, B, C, 1, 0, N), pd).
    C is only a descriptor (C's FP64 buffer never exists; beta = 0 never reads it). Refused
    calls raise ToPackRefused (the query's reason) or the plan's / the reader's exception.
    `packs`: (PackedOperand or None, PackedOperand or None) of the caller's A and B; a packed
    operand's buf may be None (§6b.12): its data is never needed, since a flagged output is
    non-finite in every case and imd_pack counts it as 0 with flag 1."""
    descs = tuple(pk.desc if pk is not None else None for pk in (packs or (None, None)))
    fmts = tuple(pk.fmt if pk is not None else None for pk in (packs or (None, None)))
    reason, view, pv = output_pack_layout(A.desc, B.desc, C, EMULATE, pd, N, "RN", descs,
                                          fmts, k_align, fmt)
    if reason != OUT_PACK_OK:
        raise ToPackRefused(reason, f"imd_contract_to_pack: reason {reason}")
    if pv.pack_bytes == 0:
        return bytearray()
    lo = sum(min(0, s * (e - 1)) for e, s in zip(C.extent, C.stride))
    hi = sum(max(0, s * (e - 1)) for e, s in zip(C.extent, C.stride))
    Cbuf = Tensor([math.nan] * (hi - lo + 1), -lo, C)
    out = contract_tensor(A, B, Cbuf, 1.0, 0.0, N, "RN", g, EMULATE, chunk, trace,
                          packs=packs, k_align=k_align)
    return pack(Tensor(out, -lo, pd.tensor), pd, fmt=fmt)


def einsum_addresses(A: Desc, B: Desc, C: Desc):
    """Brute-force sorted list of the einsum's (C, A, B) element-offset triples: one per
    assignment of every label (a repeated label takes one index: diagonal). Tests only."""
    labels = []
    for d in (A, B, C):
        for l, e in zip(d.label, d.extent):
            if l not in [x for x, _ in labels]:
                labels.append((l, e))
    out = []
    for idx in itertools.product(*[range(e) for _, e in labels]):
        asg = {l: i for (l, _), i in zip(labels, idx)}
        out.append(tuple(sum(s * asg[l] for s, l in zip(d.stride, d.label)) for d in (C, A, B)))
    return sorted(out)


def view_addresses(view: GemmView):
    """Sorted (C, A, B) offset triples generated by the GEMM view (caller's A/B frame)."""
    vec = view.vec
    out = []
    for lam in range(view.b):
        for i in range(view.m):
            for j in range(view.n):
                for h in range(view.k):
                    a = vec["A_bat"][lam] + vec["A_row"][i] + vec["A_k"][h]
                    bb = vec["B_bat"][lam] + vec["B_k"][h] + vec["B_col"][j]
                    c = vec["C_bat"][lam] + vec["C_row"][i] + vec["C_col"][j]
                    out.append((c, bb, a) if view.swapped else (c, a, bb))
    return sorted(out)


# ---------------------------------------------------------------------------------------
# K-weights (NOTES-C1 §4.5; DESIGN v1.19 §3.9 if stage 4 is gated in)
# ---------------------------------------------------------------------------------------
#
# Power-of-two weights on the contracted index (C2, K-equilibration). The caller scales X,
# the operand pre-scaled by 2^w, along the shared K labels, and each partner Y_p by 2^-w:
# every product x y, hence x = sum a b, is unchanged (L5a), and the fast rule then runs on
# the weighted operands (L5b). kweights() is the integer rule of NOTES-C1 §4.5 steps 1-5
# (exponent extrema, deadband-median balance, the mandatory FP64-exact clamp, the L5c guard
# and its gain G) for one X and its partners; P = 1 is the single plan's (A, B), the shape
# of imd_kweights. Stage 2 adds it as the one exact reference of the rule for the C2 study
# (bench/accuracy/c2_gate.py); its certificates, PROOFS L5 and GuardSound are stage 4's.
# Exact integers only: a weighted row's shift comes from its integers (m, e + w), so no
# weighted float is ever built (kweights_apply builds one, for callers and tests, and
# asserts that every scaled entry is exact).

KW_GUARD, KW_ZERO_ON_FAIL = 1, 2       # imd_kweights_params_t.flags (NOTES-C1 §4.5)
KW_GUARD_MARGIN = 3                    # L5c: G >= 3 => ||a~_i|| ||b~_j|| < ||a_i|| ||b_j||
KW_MAX_ABS = 127                       # max_abs in 1..127 (int8 weights)
KW_DEADBAND = 3                        # the API default (Q11; M-a re-tunes d*)
INT32_MIN = -2**31                     # report sentinel: not computed / undefined


class KwPartner:
    """One partner Y of X: the plan's caller operands are (A, B) = (X, Y) when x_role is "A",
    (Y, X) when "B"; C is the plan's output descriptor, N and rounding its options (mode
    EMULATE). Several partners: one per plan that reads the pre-scaled X (NOTES-C1 IR6)."""

    def __init__(self, Y: Tensor, C: Desc, N: int, rounding: str = "RN", x_role: str = "A"):
        assert x_role in ("A", "B")
        self.Y, self.C, self.N, self.rounding, self.x_role = Y, C, N, rounding, x_role


def _kw_index(T: Tensor, labels, qstride):
    """(offset, q) for every coordinate tuple of T's distinct labels (a repeated label takes
    one index: the diagonal), q = sum_l coord_l qstride_l over the shared labels (Q9 index)."""
    d = T.desc
    names = list(dict.fromkeys(d.label))
    ext = {l: e for e, l in zip(d.extent, d.label)}
    mst = {l: 0 for l in names}
    for s, l in zip(d.stride, d.label):
        mst[l] += s
    for idx in itertools.product(*[range(ext[l]) for l in names]):
        yield (T.base + sum(i * mst[l] for i, l in zip(idx, names)),
               sum(i * qstride[l] for i, l in zip(idx, names) if l in qstride))


def kw_layout(X: Desc, Y: Desc, C: Desc):
    """The Q9 index of a weight vector (NOTES-C1 §4.5 "Index order"): the shared K labels,
    i.e. the contracted labels both X and Y carry (in neither C), in order of first occurrence
    in X's descriptor (a repeated label once), first label fastest. Returns (labels, qstride,
    k_s): w[q] scales X's entries whose shared-label coordinates give q. A K label carried by
    one operand only is not indexed (w is constant along it); an extent-1 label changes
    nothing."""
    shared = set(X.label) & set(Y.label) - set(C.label)
    ext = {l: e for e, l in zip(X.extent, X.label)}
    labels = [l for l in dict.fromkeys(X.label) if l in shared]
    qstride, ks = {}, 1
    for l in labels:
        qstride[l] = ks
        ks *= ext[l]
    return labels, qstride, ks


def _kw_pair_view(X: Tensor, p: KwPartner):
    """The pair's GEMM view, plan constants and the post-swap role of X ("A" rows / "B"
    columns), with imd_kweights' plan-time statuses: lower()'s, NOT_SUPPORTED for K-empty or
    k <= 1 (the §3.2 RN acceptance through Plan)."""
    A, B = (X, p.Y) if p.x_role == "A" else (p.Y, X)
    v = lower(A.desc, B.desc, p.C, EMULATE)
    if v.k <= 1:
        raise NotSupported("kweights: K-empty or k <= 1")
    plan = Plan(p.N, v.k, p.rounding)
    x_post = ("A" if p.x_role == "A" else "B") if not v.swapped else \
        ("B" if p.x_role == "A" else "A")
    return v, plan, x_post, A, B


def _kw_gain_min(T: Tensor, view: GemmView, role, plan: Plan, wk):
    """min over the nonzero finite rows (role "A") or columns ("B") of T in the view, every
    batch, of sigma(weighted) - sigma(plain) at the plan's (N, k, rounding); wk[h] is the
    exponent added at canonical K position h. None: no nonzero finite row (flagged rows take
    the native path, zero rows have sigma := 0)."""
    vec, g = view.vec, None
    if view.empty_output():
        return None                                   # no output: nothing to guard
    if role == "A":
        offs = [(vec["A_bat"][lam] + vec["A_row"][i], vec["A_k"])
                for lam in range(view.b) for i in range(view.m)]
    else:
        offs = [(vec["B_bat"][lam] + vec["B_col"][j], vec["B_k"])
                for lam in range(view.b) for j in range(view.n)]
    for o0, kv in offs:
        row = [T.buf[T.base + o0 + kv[h]] for h in range(view.k)]
        if not all(math.isfinite(x) for x in row):
            continue                                  # flagged: native path, never scaled
        nz = [(dyadic(x), s) for x, s in zip(row, wk) if x != 0.0]
        if not nz:
            continue                                  # zero row
        s0 = _shift_of_dyadics([md for md, _ in nz], plan)[0]
        s1 = _shift_of_dyadics([(m, e + s) for (m, e), s in nz], plan)[0]
        g = s1 - s0 if g is None else min(g, s1 - s0)
    return g


def kweights(X: Tensor, partners, deadband: int = KW_DEADBAND, max_abs: int = KW_MAX_ABS,
             flags: int = KW_GUARD):
    """NOTES-C1 §4.5 rule for the operand X pre-scaled by 2^w and its partners (KwPartner
    list; P = 1 is imd_kweights' single plan). Returns (w, report): w the int weights in the
    Q9 order (kw_layout of X and the first partner), report the imd_kweights_report_t fields
    plus the oracle's detail. InvalidValue: deadband < 0, max_abs outside 1..127, unknown
    flags, ZERO_ON_FAIL without GUARD, no partner, or partners whose shared-K label sets
    differ (IR6); NotSupported: K-empty, k <= 1 or k_s <= 1, and the plans' own statuses.

      1. extrema   c_X(h), m_X(h): max / min ilogb over X's finite nonzero entries at shared
                   index h (every batch, free index and one-sided K label); c_Y, m_Y the same
                   over every partner's entries (the union extrema); undefined if none.
      2. median    Delta_h = c_Y(h) - c_X(h) where both are defined; med = the lower median
                   of the defined Delta.
      3. raw       w0_h = 0 if Delta_h is undefined or |Delta_h - med| <= deadband, else
                   floor((Delta_h - med) / 2).
      4. clamp     w_h = w0_h clamped to [-max_abs, max_abs] and, always, to the interval
                   where both scalings are exact in FP64: w > 0 needs w <= 1023 - c_X(h) and
                   w <= m_Y(h) + 1022; w < 0 needs w >= -1022 - m_X(h) and w >= c_Y(h) - 1023
                   (an undefined side imposes no bound). 0 is always feasible, so w_h is the
                   feasible value nearest to w0_h.
      5. guard     per pair p, at its plan's (N, k, rounding): G_p = min over X's nonzero
                   finite rows of (sigma~ - sigma) + the same over Y_p's; G = min_p G_p,
                   guard = 1 iff G >= 3 (L5c); no nonzero finite row on a side of every pair:
                   G undefined, guard = 1 vacuously, gain = INT32_MIN. Without KW_GUARD:
                   guard = -1, gain = INT32_MIN. ZERO_ON_FAIL with guard = 0: w := 0.

    Report: guard, gain, gain_row_min / gain_col_min (for the pair that sets G: the rows of
    the caller's A and the columns of the caller's B, as passed to that pair's plan; KwPartner
    x_role says which of them X is. Independent of lowering's operand swap, so the same for
    row- and column-major C), median (INT32_MIN if no Delta is defined), num_weighted (w != 0),
    max_abs_w, clamped (w != w0); oracle detail: k_s, labels, qstride, w0, clamped_max_abs,
    clamped_fp64 (the FP64 clamp binding after the max_abs one), pairs (gain_x, gain_y, G per
    partner), extrema (c_X, m_X, c_Y, m_Y lists, None where undefined).
    Report choices (confirmed by the independent reviewer, NOTES-C1 §5.6; binding for the C
    API):
    - G undefined (no pair has a nonzero finite row on both sides): gain_row_min and
      gain_col_min are INT32_MIN too, even where one side of some pair is defined (the pair
      that sets G names them, and there is none); the per-side values are in `pairs`.
    - ZERO_ON_FAIL with guard = 0: the C fields describe the WRITTEN w = 0, i.e. clamped =
      #{w != w0} on it (the count of w0 != 0), num_weighted = 0, max_abs_w = 0; guard, gain,
      gain_row_min, gain_col_min and median keep their computed values (guard = 0, the
      failing G). The detail fields clamped_max_abs and clamped_fp64 (not in the C struct)
      describe the clamps of the pre-zeroing w.
    - w = 0 everywhere (num_weighted = 0, e.g. aligned profiles): G = 0, so guard = 0 (L5c
      needs G >= 3); no special case. The weighted call IS then the plain call: the caller
      skips the pre-scaling and uses the plain request with its own l1 ratios, not
      imd_err_request_kweighted with gain 0 (which would tighten cond 4x for nothing)."""
    if not isinstance(deadband, int) or deadband < 0:
        raise InvalidValue(f"kweights: deadband {deadband!r}")
    if not isinstance(max_abs, int) or not (1 <= max_abs <= KW_MAX_ABS):
        raise InvalidValue(f"kweights: max_abs {max_abs!r}")
    if flags & ~(KW_GUARD | KW_ZERO_ON_FAIL) or (flags & KW_ZERO_ON_FAIL and not flags & KW_GUARD):
        raise InvalidValue(f"kweights: flags {flags!r}")
    if not partners:
        raise InvalidValue("kweights: no partner")
    pairs = [_kw_pair_view(X, p) for p in partners]
    lay = [kw_layout(X.desc, p.Y.desc, p.C) for p in partners]
    if any(set(l[0]) != set(lay[0][0]) for l in lay):
        raise InvalidValue("kweights: the partners' shared-K label sets differ (IR6)")
    labels, qstride, ks = lay[0]
    if ks <= 1:
        raise NotSupported("kweights: k_s <= 1")

    def extrema(tensors):
        c, mn = [None] * ks, [None] * ks
        for T in tensors:
            for off, q in _kw_index(T, labels, qstride):
                x = T.buf[off]
                if math.isfinite(x) and x != 0.0:
                    t = ilogb(x)
                    c[q] = t if c[q] is None else max(c[q], t)
                    mn[q] = t if mn[q] is None else min(mn[q], t)
        return c, mn

    cX, mX = extrema([X])
    cY, mY = extrema([p.Y for p in partners])
    delta = [None if a is None or b is None else b - a for a, b in zip(cX, cY)]
    defined = sorted(d for d in delta if d is not None)
    med = defined[(len(defined) - 1) // 2] if defined else None
    w0 = [0 if d is None or abs(d - med) <= deadband else (d - med) // 2 for d in delta]
    w, n_abs, n_fp = [], 0, 0
    for q in range(ks):
        wa = max(-max_abs, min(max_abs, w0[q]))
        his = ([1023 - cX[q]] if cX[q] is not None else []) + \
              ([mY[q] + 1022] if mY[q] is not None else [])     # w > 0: X up, partners down
        los = ([-1022 - mX[q]] if mX[q] is not None else []) + \
              ([cY[q] - 1023] if cY[q] is not None else [])     # w < 0: X down, partners up
        hi, lo = max(min(his, default=max_abs), 0), min(max(los, default=-max_abs), 0)
        wq = max(lo, min(hi, wa))
        n_abs += wa != w0[q]
        n_fp += wq != wa
        w.append(wq)

    gains, G, at = [], None, None
    if flags & KW_GUARD:
        for t, ((v, plan, x_post, A, B), p) in enumerate(zip(pairs, partners)):
            qv = _radix_vec([((l,), v.ext[l], {"Q": qstride.get(l, 0)}) for l in v.order["K"]],
                            "Q") if v.k else []
            wk = [w[q] for q in qv]
            y_post = "B" if x_post == "A" else "A"
            gx = _kw_gain_min(X, v, x_post, plan, wk)
            gy = _kw_gain_min(p.Y, v, y_post, plan, [-s for s in wk])
            gp = None if gx is None or gy is None else gx + gy
            ga, gb = (gx, gy) if p.x_role == "A" else (gy, gx)   # caller's A rows, B cols
            gains.append(dict(gain_x=gx, gain_y=gy, G=gp, gain_a=ga, gain_b=gb))
            if gp is not None and (G is None or gp < G):
                G, at = gp, t
    guard = -1 if not flags & KW_GUARD else (1 if G is None or G >= KW_GUARD_MARGIN else 0)
    clamped = sum(a != b for a, b in zip(w, w0))
    if flags & KW_ZERO_ON_FAIL and guard == 0:
        w = [0] * ks
        clamped = sum(x != 0 for x in w0)
    report = dict(guard=guard, gain=INT32_MIN if G is None else G,
                  gain_row_min=INT32_MIN if at is None else gains[at]["gain_a"],
                  gain_col_min=INT32_MIN if at is None else gains[at]["gain_b"],
                  median=INT32_MIN if med is None else med,
                  num_weighted=sum(x != 0 for x in w), max_abs_w=max(map(abs, w), default=0),
                  clamped=clamped, k_s=ks, labels=labels, qstride=qstride, w0=w0,
                  clamped_max_abs=n_abs, clamped_fp64=n_fp, pairs=gains,
                  extrema=dict(c_X=cX, m_X=mX, c_Y=cY, m_Y=mY))
    return w, report


def gemm_tensors(A, B):
    """Dense row-major Tensors of a matrix product's A (m x k, labels i h), B (k x n, labels
    h j) and C's Desc (m x n, labels i j): the GEMM case of kweights (K = h, k_s = k)."""
    m, k = len(A), len(B)
    n = len(B[0]) if k else 0
    return (Tensor([x for r in A for x in r], 0, Desc([m, k], [k, 1], ["i", "h"])),
            Tensor([x for r in B for x in r], 0, Desc([k, n], [n, 1], ["h", "j"])),
            Desc([m, n], [n, 1], ["i", "j"]))


def kweights_gemm(A, B, N, rounding="RN", **params):
    """kweights for the matrix product A (m x k) B (k x n): X = A, one partner B."""
    TA, TB, C = gemm_tensors(A, B)
    return kweights(TA, [KwPartner(TB, C, N, rounding)], **params)


def kweights_apply(T: Tensor, labels, qstride, w, sign: int = 1) -> Tensor:
    """The caller's pre-scaling (NOTES-C1 §4.5 recipe step 2): a copy of T with every entry
    it addresses multiplied by 2^(sign w[q]) (sign +1: X, -1: a partner), q the entry's Q9
    index (kw_layout). Asserts that every scaled finite entry is exact (the clamp's promise:
    no rounding, no overflow; non-finite entries stay non-finite) and raises InvalidValue if
    two coordinates with different scales address one element (a stride-0 or aliasing view
    along a shared label cannot be pre-scaled)."""
    buf, seen = list(T.buf), {}
    for off, q in _kw_index(T, labels, qstride):
        s = sign * w[q]
        if seen.setdefault(off, s) != s:
            raise InvalidValue("kweights_apply: one element at two scales")
    for off, s in seen.items():
        x = T.buf[off]
        y = math.ldexp(x, s)
        if math.isfinite(x) and x != 0.0:
            m, e = dyadic(x)
            assert math.isfinite(y) and dyadic(y) == (m, e + s), \
                f"kweights_apply: {x!r} * 2^{s} is not exact in FP64 (clamp violated)"
        buf[off] = y
    return Tensor(buf, T.base, T.desc)


# ---------------------------------------------------------------------------------------
# K-segmentation (NOTES-C1 §2.7, §4.4 stage 3; DESIGN v1.19 §3.8 "Segmented accumulation")
# ---------------------------------------------------------------------------------------
#
# A caller recipe, not a library mode (NOTES-C1 Q15 (a)): the caller splits K into S
# contiguous bands and issues one ordinary call per band, the first with its own alpha and
# beta and every later one with beta = 1, so band s is accumulated into C by §3.7's single
# fma: C <- fma(1, C, E_s) = RN(C + E_s). Each band is its own call, with its own plan k_s,
# sigma / tau and RN acceptance, dispatched as contract_tensor dispatches it (§4): a band of
# k_s = 1 is K-empty and runs DIRECT. contract_segments() is that sequence of calls,
# literally; with alpha = 1 and beta = 0 its result is PROOFS L7's C_S.

def segment_bounds(k: int, S: int) -> list:
    """The boundaries [0, k_1, ..., k_S = k] of S near-equal contiguous K bands: the first
    k mod S bands are one longer (numpy.array_split's split, as bench/accuracy/c2_gate.py's
    `segmented` uses). InvalidValue unless 1 <= S <= k."""
    if not (isinstance(S, int) and isinstance(k, int) and 1 <= S <= k):
        raise InvalidValue(f"segment_bounds: S={S!r} outside 1..k={k!r}")
    q, r = divmod(k, S)
    out = [0]
    for s in range(S):
        out.append(out[-1] + q + (1 if s < r else 0))
    return out


def contract_segments(A, B, C, N: int, rounding: str = "RN", bounds=None,
                      alpha: float = 1.0, beta: float = 0.0, g: int | None = None,
                      chunk: int = K_C_ALIGNED, m=None, n=None, k=None,
                      trace: dict | None = None):
    """The K-segmentation recipe as a literal composition of its calls (NOTES-C1 §4.4), an
    EMULATE recipe (no mode parameter: mode DIRECT has no moduli to save).

    bounds = [b_0 = 0 < b_1 < ... < b_S = k] (default segment_bounds(k, 2)): band s holds the
    canonical K positions b_{s-1} <= h < b_s. Band 1 is the call (A[:, band], B[band, :], C,
    alpha, beta); band s > 1 is (..., C_{s-1}, alpha, 1.0), i.e. C_s = fma(1, C_{s-1}, E_s)
    with E_s = D_s (alpha = 1) or RN(alpha D_s) (§3.7). Each band is a separate call,
    dispatched as contract_tensor dispatches the band's GEMM view (§4):
      k_s >= 2: contract(), its own plan at k_s = b_s - b_{s-1} (RN acceptance kappa_s < T per
        band, so NotSupported only if a band is too long), its own sigma / tau, its own
        non-finite scan (a flagged row of one band takes the native path in that band only);
      k_s = 1: K-empty, so DIRECT (§6f.2): D = native_dot (acc = +0, one fma), no plan;
      alpha = 0: SCALE in either case (C <- beta == 0 ? +0 : RN(beta C)).
    A and B are not read when alpha == 0 (they may be None; then pass m, n, k, as for
    contract()); C is read only if beta != 0 (band 1). InvalidValue for bounds that are not
    integers strictly increasing from 0 to k (an empty band; k = 0 has no band), and for N,
    rounding or g out of range (as each band's call). `trace`, if a dict, receives bounds, the
    per-band traces ("segments": contract()'s for a GEMM band, else {}, each with its "kind")
    and the partial results C_1..C_S ("partial")."""
    if m is None:
        m = len(A)
    if k is None:
        k = len(A[0]) if m else len(B)
    if n is None:
        n = len(B[0]) if k else len(C[0])
    if bounds is None:
        bounds = segment_bounds(k, 2) if k >= 2 else [0, k]
    try:
        bounds = [b.__index__() for b in bounds]      # integers (numpy's too), else invalid
    except (AttributeError, TypeError):
        raise InvalidValue(f"contract_segments: bounds {bounds!r} are not integers") from None
    if len(bounds) < 2 or bounds[0] != 0 or bounds[-1] != k or \
            any(b1 <= b0 for b0, b1 in zip(bounds, bounds[1:])):
        raise InvalidValue(f"contract_segments: bounds {bounds!r} do not partition [0, {k})")
    if not (N_MIN <= N <= N_MAX) or rounding not in ("RN", "TRUNC") or \
            not (g in (None, 0) or 1 <= g <= N):
        raise InvalidValue(f"contract_segments: N={N}, rounding={rounding!r}, g={g}")
    reads_ab = alpha != 0.0
    traces, partial, Cs = [], [], C
    for s, (b0, b1) in enumerate(zip(bounds, bounds[1:])):
        ks, bs = b1 - b0, (beta if s == 0 else 1.0)
        kind = "SCALE" if not reads_ab else "DIRECT" if ks == 1 else "GEMM"
        As = [A[i][b0:b1] for i in range(m)] if reads_ab else None
        Bs = [B[h] for h in range(b0, b1)] if reads_ab else None
        t = {} if trace is not None else None
        if ks > 1:                       # contract(): GEMM, or SCALE after its plan time
            Cs = contract(As, Bs, Cs, alpha, bs, N, rounding, g=g, chunk=chunk, m=m, n=n,
                          k=ks, trace=t)
        else:                            # K-empty, as contract_tensor: no plan
            Cn = [[None] * n for _ in range(m)]
            for i in range(m):
                for j in range(n):
                    if kind == "SCALE":
                        Cn[i][j] = 0.0 if bs == 0.0 else mul(bs, Cs[i][j])
                        continue
                    D = native_dot(As[i], [Bs[0][j]])          # fma(a, b, +0)
                    E = D if alpha == 1.0 else mul(alpha, D)
                    Cn[i][j] = E if bs == 0.0 else fma(bs, Cs[i][j], E)
            Cs = Cn
        if trace is not None:
            t["kind"] = kind
            traces.append(t)
            partial.append([row[:] for row in Cs])
    if trace is not None:
        trace.update(bounds=bounds, segments=traces, partial=partial)
    return Cs


if __name__ == "__main__":
    print("moduli:", MODULI_SOURCE)
    print("K_c =", K_C, " K_c' =", K_C_ALIGNED)
    for N in (2, 8, 14, 16, 17, 20):
        pl = Plan(N, 1)
        print(f"N={N:2d} log2P={math.log2(pl.P):7.2f} T~2^{math.log2(pl.T):6.2f} L_w={pl.L_w}")
