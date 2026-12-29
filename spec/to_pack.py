"""DESIGN §6j (v1.26): imd_contract_to_pack, a bit-exact model of its three kernels.

What it computes. A contraction C = A B (alpha = 1, beta = 0, mode EMULATE, N = 2..8, RN) ends with its residues W: for
every output element h, the N bytes W_l(h) = X(h) J_l^-1 mod p_l of the exact integer X(h) (J_l = 2^32 mod p_l, 1 for p_l = 256; DESIGN §3.5), and the shift
E(h) = sigma_i + tau_j of its row and column (§3.2). imd_contract_to_pack writes, from W alone, the bytes that
imd_contract followed by imd_pack of C under a reader's pack descriptor would write (§6b.4): per reader row the shift
sigma', the flag and N planes of residues of a' = RN(D 2^sigma'), D = RN53(X 2^-E). No FP64 C is formed.

The kernels (run in K5's place, after the writer's last K4):
  K6P  the pack's bytes that belong to no row (gaps, tail) and every row's K padding; the per-call state E_r (an integer
       <= every E), E_max and "any writer flag"; it sends every row to K6X when a flag is set or E leaves [-960, 1022].
  K6   one block per reader row. Pass 1: z = sum_l w_l W_l mod 2^64 (the 64-bit fixed point of X / P, PROOFS L8a) and
       the binary64 sum s of (z 2^(-64-d))^2, d = min(E - E_r, 400); the interval [lo, hi] around the row's scaled
       sum of squares gives the shift if both ends give the same one (L8c), else the row is marked. Pass 2: the exact X
       from z and the residues mod 256 and 255 (R7), a' = fma(binary64(X), 2^t, 1.5 2^52) (L8d), the residues of a'.
  K6X  the marked rows, exactly: K5's decode (CRT, RN53, the native path's non-finite value for flagged outputs), K1's
       integer row rule (§3.2), the pack emitter (§3.3, §3.4).
Which rows K6 marks cannot be seen in the bytes (PROOFS L8, corollary): K6 may mark any row.

The constants and every bound come from params.py (cert_to_pack_fixed, cert_to_pack_interval); the reference is
oracle.py's pack(contract_tensor(...)), with which this file shares no arithmetic. Tests: spec/test_to_pack.py (rows,
mutants) and spec/test_oracle.py test (15) (tensors). Ported from the design study's conversion model (numerics/conv.py
of the ehrenfest2 plan of 2026-12-17)."""
import functools
import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fma_compat  # noqa: E402,F401  (math.fma before Python 3.13)
import params  # noqa: E402

N_MAX = params.TO_PACK_N_MAX
K_MAX = params.TO_PACK_K_MAX
ETA = float(params.TO_PACK_ETA)              # 2^-35, exact as a double
DEPTH_MAX = params.TO_PACK_DEPTH_MAX
DCAP = params.TO_PACK_DCAP
E_LO, E_HI = params.TO_PACK_E_LO, params.TO_PACK_E_HI
S_MIN = 2.0 ** params.TO_PACK_S_MIN_EXP
T_CLAMP = params.TO_PACK_T_CLAMP
SMALL_N_MAX = params.TO_PACK_SMALL_N_MAX     # K6S serves N <= this (the tests' hook changes it)
K6_LANES, K6_GROUP = 256, 4                  # the library's K6: 256 threads, 4 consecutive elements each per step
MAGIC = 6755399441055744.0                   # 1.5 2^52: x + MAGIC rounds x to an integer, ties to even
M64 = (1 << 64) - 1
POISON = 0xA5                                # the model's output buffer starts as this byte: every byte must be written


class Const:
    """Per N: the moduli, P, H, T, the CRT weights M_l, qs_l (of a stored byte, §3.5) and the fixed-point weights w_l (params.to_pack_constants)."""
    _cache = {}

    def __new__(cls, N):
        if N in cls._cache:
            return cls._cache[N]
        c = super().__new__(cls)
        tc = params.to_pack_constants(N)
        c.N, c.p, c.P, c.T, c.M, c.qs, c.w, c.B = N, tc["moduli"], tc["P"], tc["T"], tc["M"], tc["qs"], tc["w"], tc["B"]
        c.H = (c.P - 1) // 2
        cls._cache[N] = c
        return c


def ceil_sqrt(k):
    r = math.isqrt(k)
    return r + (r * r < k)


@functools.lru_cache(maxsize=None)
def plan_doubles(c, k):
    """The two per-plan doubles of K6 for row length k: rho_d = RN(rho), rho = (2T - kappa)^2 / (4 P^2), and
    Ahat >= B sqrt(k) 2^-64, the smallest such double (the host computes both, in exact integers)."""
    from fractions import Fraction as Q
    rho_d = float(Q((2 * c.T - ceil_sqrt(k))**2, 4 * c.P**2))           # int / int: correctly rounded
    s = math.isqrt(k << 120) + 1                                          # sqrt(k) < s 2^-60
    a = c.B * Q(s, 1 << 124)                                              # >= B sqrt(k) 2^-64
    ah = float(a)
    if Q(ah) < a:
        ah = math.nextafter(ah, math.inf)
    return rho_d, ah


def s64(x):
    x &= M64
    return x - (1 << 64) if x >> 63 else x


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def smod(x, p):
    r = x % p
    return r - p if r >= (p + 1) // 2 else r


# ---- K6: the fast path ----------------------------------------------------------------------------------------------
def fixed(W, c):
    """L8a: z = sum_l w_l W_l mod 2^64, signed; W_l are the stored bytes in [0, p_l)."""
    return s64(sum(w * r for w, r in zip(c.w, W)))


def exact_x(z, r0, r1, c):
    """R7: X = X0 + u + 256 j from X0 = floor(z P / 2^64) (a 64 x 64 high multiply), u = (W_0 - X0) mod 256 and
    j = (W_1 - X0 - u) mod 255 in the window [-2, 252], all in 64- and 32-bit words."""
    h = (((z & M64) * c.P) >> 64) - (c.P if z < 0 else 0)
    h &= M64
    u = (r0 - h) & 255
    s = sum((h >> (8 * i)) & 255 for i in range(8)) - (h >> 63)           # h mod 255 (256 = 1 mod 255; 2^64 = 1 mod 255)
    v = r1 + 255 * 10 + 2 - s - u                                         # in [257, 2806]
    j = v - 255 * ((v * 257 + 257) >> 16)                                 # v mod 255
    return s64(h + u + 256 * (j - 2))


def log4_floor(x):
    """floor(log4 x) of a positive double (or +Inf) from its exponent field, as the kernel reads it."""
    return (((bits(x) >> 52) & 2047) - 1023) >> 1


def pow2(e):
    """2^e built from its 11-bit exponent field, as the kernel builds 2^(-64-d): exact for -1022 <= e <= 1023 only
    (d <= 958); the clamp d <= 400 keeps it there, and keeps x^2 >= 2^-928 normal (PROOFS L8c step 4)."""
    return struct.unpack("<d", struct.pack("<Q", ((e + 1023) & 2047) << 52))[0]


def interval(s, k, dm, c):
    """L8c: [lo, hi] around the row's scaled sum of squares Q*, from the binary64 sum s > 0 and the least shift dm of a
    nonzero element; None when the lower end is not positive."""
    rho, ahat = plan_doubles(c, k)
    r, A = math.sqrt(s), math.ldexp(ahat, -dm)
    lo = r * (1.0 - ETA) - A
    if not lo > 0.0:
        return None
    hi = r * (1.0 + ETA) + A
    return lo * lo * (1.0 - ETA), hi * hi * (1.0 + ETA)


def pass1(z, E, Er, k, c, lanes, probe=None, group=1):
    """K6 pass 1 of one row: 'zero' (every z = 0), the shift sigma', or None (undecided: the row is marked).
    lanes: the block's threads, a power of two; group: consecutive elements per thread and step. Lane t sums its
    elements, the groups t, t + lanes, ... (element h is in group h // group), in order, then a halving tree
    (s[t] += s[t + half]) adds the lanes, as a shared-memory reduction does. The library's K6 runs lanes = 256 and
    group = 4 (K6_LANES, K6_GROUP): its decision is this function's at those values."""
    assert lanes & (lanes - 1) == 0 and group >= 1
    depth = -(-k // (lanes * group)) * group + lanes.bit_length() - 1
    assert depth <= DEPTH_MAX, f"summation depth {depth} > {DEPTH_MAX}: more threads per block"
    acc, dm, xs = [0.0] * lanes, None, []
    for h in range(k):
        d = min(E[h] - Er, DCAP)
        assert d >= 0, "E_r must be <= every E"
        x = float(z[h]) * pow2(-64 - d)                                   # binary64(z) rounds once; the power of 2 is exact
        xs.append(x)
        t = (h // group) % lanes
        acc[t] = math.fma(x, x, acc[t])
        if z[h] != 0:
            dm = d if dm is None else min(dm, d)
    half = lanes >> 1
    while half:
        for t in range(half):
            acc[t] = acc[t] + acc[t + half]
        half >>= 1
    s = acc[0]
    if dm is None:
        return "zero"
    if not s > S_MIN:
        return None
    iv = interval(s, k, dm, c)
    if iv is None:
        return None
    lo, hi = iv
    if probe is not None:
        probe(z, E, Er, xs, s, lo, hi)
    rho = plan_doubles(c, k)[0]
    f_hi = log4_floor(rho / hi)
    f_lo = log4_floor(rho / lo if lo > 0.0 else math.inf)                # the device's division by +0 gives +Inf
    return f_hi + Er if f_hi == f_lo else None


def elem(z, r0, r1, E, sigma, c):
    """K6 pass 2, one element (L8d): a' = RN(RN53(X) 2^(sigma' - E)) by one fma; the low 32 bits of y hold a'."""
    t = max(min(sigma - E, T_CLAMP), -T_CLAMP)
    y = math.fma(float(exact_x(z, r0, r1, c)), math.ldexp(1.0, t), MAGIC)
    b = bits(y)
    lo, neg = b & 0xFFFFFFFF, 1 - ((b >> 51) & 1)
    return lo - (neg << 32)


def k6_row(W, E, Er, c, lanes=256, probe=None, stat=None, group=1):
    """K6 on one reader row: (sigma', [a']) or None (marked for K6X). K6S for N <= SMALL_N_MAX."""
    if c.N <= SMALL_N_MAX:
        return small_row(W, E, Er, c, lanes, stat, group)
    z = [fixed(w, c) for w in W]
    sig = pass1(z, E, Er, len(W), c, lanes, probe, group)
    if sig is None:
        _add(stat, "rows undecided")
        return None
    if sig == "zero":
        _add(stat, "rows zero")
        return 0, [0] * len(W)
    _add(stat, "rows K6")
    _add(stat, "elements K6", len(W))
    return sig, [elem(zz, w[0], w[1], e, sig, c) for zz, w, e in zip(z, W, E)]


# ---- K6S, for small N -------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def rho4(c, k):
    """RN((2T - kappa)^2 / 4): the shift rule in the scale of a' (L8f)."""
    return float((2 * c.T - ceil_sqrt(k))**2) * 0.25


def small_x(W, c):
    """R9: X of one element as K6S forms it, exact (N <= 6)."""
    if not hasattr(c, "small"):
        c.small = params.to_pack_small_constants(c.N)
    return float(params.to_pack_small_decode(W, c.small))


def small_row(W, E, Er, c, lanes, stat=None, group=1):
    """K6S on one reader row (L8f): v = X 2^-d, d = min(E - E_r, 400), s = sum v^2, and sigma' - E_r =
    f = floor(log4(rho4 / s)) when both ends s (1 +- 2^-34) agree and f <= 250; else None. The kernel first tries an
    interval around a 32-bit sum (L8g) and takes this one only if that is undecided; a row the first decides, this one
    decides too, with the same shift, so neither the bytes nor the marks show which one ran."""
    k, xs = len(W), [small_x(w, c) for w in W]
    acc = [0.0] * lanes
    for h, (x, e) in enumerate(zip(xs, E)):
        d = min(e - Er, DCAP)
        assert d >= 0, "E_r must be <= every E"
        v = x * pow2(-d)
        t = (h // group) % lanes
        acc[t] = math.fma(v, v, acc[t])
    half = lanes >> 1
    while half:
        for t in range(half):
            acc[t] = acc[t] + acc[t + half]
        half >>= 1
    s = acc[0]
    if s == 0.0:
        _add(stat, "rows zero")
        return 0, [0] * k
    eta, r4 = float(params.TO_PACK_SMALL_ETA), rho4(c, k)
    hi, lo = log4_floor(r4 / (s * (1.0 + eta))), log4_floor(r4 / (s * (1.0 - eta)))
    if hi != lo or hi > params.TO_PACK_SMALL_F_MAX:
        _add(stat, "rows undecided")
        return None
    _add(stat, "rows K6")
    _add(stat, "elements K6", k)
    out = []
    for x, e in zip(xs, E):
        b = bits(x * pow2(hi - min(e - Er, DCAP)) + MAGIC)
        out.append((b & 0xFFFFFFFF) - ((1 - ((b >> 51) & 1)) << 32))
    return hi + Er, out


# ---- K6X: the exact path --------------------------------------------------------------------------------------------
def crt_exact(W, c):
    """The integer X in [-P/2, P/2) whose stored bytes are W_l (§3.5, §3.6)."""
    x = sum(m * ((q * r) % p) for m, q, r, p in zip(c.M, c.qs, W, c.p)) % c.P
    return x - c.P if x > c.H else x


def rn53(X, E):
    """K5's D = RN53(X 2^-E) (§3.7) as (m, e), D = m 2^e, subnormals included; None for an overflow to +-Inf."""
    if X == 0:
        return 0, 0
    a = abs(X)
    e = max(a.bit_length() - 53 - E, -1074)          # exponent of the result's last bit
    sh = e + E
    if sh <= 0:
        m, e = a, -E
    else:
        m = a >> sh
        two = 2 * (a - (m << sh))
        m += two > (1 << sh) or (two == (1 << sh) and m & 1)
    if m and m.bit_length() + e > 1024:
        return None
    return (-m if X < 0 else m), e


def ceil_shift(x, t):
    return x << t if t >= 0 else -((-x) >> -t)


def shift_exact(D, k, c):
    """K1's row rule (§3.2, RN): sigma' = u - gamma, u the largest integer with 4 S 4^u <= (2T - kappa)^2 2^60."""
    nz = [(abs(m), e) for m, e in D if m]
    if not nz:
        return 0
    g = max(m.bit_length() - 1 + e for m, e in nz)
    S = sum(ceil_shift(m * m, 2 * (e - g) + 60) for m, e in nz)
    L, R = 4 * S, (2 * c.T - ceil_sqrt(k))**2 << 60
    u = (R.bit_length() - L.bit_length() + 1) >> 1
    ok = (L << 2 * u) <= R if u >= 0 else L <= (R << -2 * u)
    return (u if ok else u - 1) - g


def quant(m, s):
    """RN(m 2^s), ties to even (§3.3)."""
    if s >= 0:
        return m << s
    a, sh = abs(m), -s
    if sh > a.bit_length() + 1:
        return 0
    r = a >> sh
    two = 2 * (a - (r << sh))
    r += two > (1 << sh) or (two == (1 << sh) and r & 1)
    return -r if m < 0 else r


def k6x_row(W, E, F, c, stat=None):
    """K6X on one reader row: (sigma', flag, [a']). F[h]: the writer's row or column flag of element h (0, 1 or 2). A
    flagged output is non-finite in K5 (the native path with Inf or NaN, or NaN, §3.7, §6b.12), and imd_pack counts a
    non-finite value as 0 and sets the flag (§3.1); so is an output that RN53 overflows."""
    _add(stat, "rows K6X")
    D = [None if F[h] else rn53(crt_exact(W[h], c), E[h]) for h in range(len(W))]
    flag = int(any(d is None for d in D))
    D = [(0, 0) if d is None else d for d in D]
    sigma = shift_exact(D, len(W), c)
    return sigma, flag, [quant(m, e + sigma) for m, e in D]


def convert_row(W, E, F, N, Er, bad, lanes=256, stat=None, probe=None, fast=True, group=1):
    """One reader row through K6, and K6X if K6 marks it or K6P sent every row there (bad)."""
    c = Const(N)
    if fast and not bad:
        got = k6_row(W, E, Er, c, lanes, probe, stat, group)
        if got is not None:
            return got[0], 0, got[1]
    return k6x_row(W, E, F, c, stat)


def _add(stat, name, v=1):
    if stat is not None:
        stat[name] = stat.get(name, 0) + v


# ---- the tensor: index vectors, K6P, and the whole pack ---------------------------------------------------------------
def _radix(order, ext):
    out, r = {}, 1
    for lab in order:
        out[lab] = r
        r *= ext[lab]
    return out


LOAD_BYTE, LOAD_WORD, LOAD_SHIFT = 0, 1, 2   # IMD_OUTPUT_PACK_LOAD_* (host API 27)
LOADS = ("byte", "word", "shift")


def _units(view):
    """Per writer label: its (W offset, sigma index, tau index) unit (the table of index_vectors)."""
    m, n = view.m, view.n
    nh = -(-n // 16) * 16
    unit = {}
    for g in "IJL":
        rad = _radix(view.order[g], view.ext)
        for lab, r in rad.items():
            unit[lab] = {"I": (r * nh, r, 0), "J": (r, 0, r), "L": (r * m * nh, r * m, r * n)}[g]
    return unit


def to_pack_load(view, c_labels, pv, x_labels):
    """K6's load and index layout (§6j, host API 27: imd_output_pack_t load and records), by the library's rule on the
    reader's modes (each with the units of index_vectors): SHIFT when the reader's fastest K mode has units (1, 0, 1)
    (it is the writer's fastest output mode, so a group inside one of its runs is 4 consecutive bytes of each plane);
    WORD when moreover its extent and the W unit of every other reader mode (rows and K) are multiples of 4 (every group
    is in a run and 4-byte aligned); BYTE otherwise. records: K6 reads the group records tg, on the WORD and SHIFT
    loads when k6_group_records holds. Returns (load, records); (LOAD_BYTE, False) for an empty output. The bytes
    written are the same whatever the load."""
    if pv.b * pv.r * pv.k == 0:
        return LOAD_BYTE, False
    unit = _units(view)
    to_c = dict(zip(x_labels, c_labels))
    u = {lab: unit.get(to_c[lab], (0, 0, 0)) for c in "RLK" for lab in pv.order[c]}
    K = pv.order["K"]
    load = LOAD_BYTE
    if K and u[K[0]] == (1, 0, 1):
        aligned = pv.ext[K[0]] % 4 == 0 and all(u[lab][0] % 4 == 0 for lab in u if lab != K[0])
        load = LOAD_WORD if aligned else LOAD_SHIFT
    if load == LOAD_BYTE:
        return load, False
    # k6_group_records on the K vectors, from the units: each entry is a sum of digit x unit with every unit >= 0, so
    # the largest one is the sum of (extent - 1) x unit (tests compare it with k6_group_records itself)
    top = [sum((pv.ext[lab] - 1) * u[lab][t] for lab in K) for t in range(3)]
    return load, all(u[lab][t] >= 0 for lab in K for t in range(3)) and max(top) <= 2**31 - 1


def index_vectors(view, c_labels, pv, x_labels):
    """The tv region (§6j): for every reader row q = lambda' r + rho' and every reader k-bar, the (W offset, sigma
    index, tau index) part of that index set. Mode p of the reader's tensor is mode p of C (same extent and stride);
    each C mode is in one post-swap writer class (I, J or L; none if of extent 1) and one reader class (R, L or K), so
    each of the three numbers is a sum over modes of digit x unit:
        I: (radix n_hat, radix, 0)    J: (radix, 0, radix)    L: (radix m n_hat, radix m, radix n)
    (W plane offset lambda m n_hat + i n_hat + j, sigma index lambda m + i, tau index lambda n + j)."""
    unit = _units(view)
    to_c = dict(zip(x_labels, c_labels))

    def vectors(order):
        size = math.prod(pv.ext[lab] for lab in order)
        out = [(0, 0, 0)] * size
        rad = _radix(order, pv.ext)
        for q in range(size):
            acc = [0, 0, 0]
            for lab in order:
                dgt = (q // rad[lab]) % pv.ext[lab]
                uw = unit.get(to_c[lab], (0, 0, 0))
                for t in range(3):
                    acc[t] += dgt * uw[t]
            out[q] = tuple(acc)
        return out
    return vectors(pv.order["R"] + pv.order["L"]), vectors(pv.order["K"])


def k6_group_records(kv):
    """K6's index layout (§6j) for the reader's k-bar part kv of index_vectors: True when every entry fits int32, so
    K6P writes one record (W offset, sigma index, tau index, 0) per group of 4 k-bar (workspace region tg) and K6's
    word and shifted loads read it; else they read the int64 vectors tv. The library proves it from the units: every
    unit is >= 0, so the largest entry is the sum of (extent - 1) unit. Either way the bytes are the same."""
    return all(0 <= x <= 2**31 - 1 for e in kv for x in e)


def k6p_state(sig, tau, fa, fb):
    """K6P's per-call state: E_r = min sigma + min tau (<= every E), E_max = max sigma + max tau, and bad = a writer flag
    is set or [E_r, E_max] leaves [-960, 1022] (then every row goes to K6X)."""
    Er, Emax = min(sig) + min(tau), max(sig) + max(tau)
    return Er, Emax, any(fa) or any(fb) or Er < E_LO or Emax > E_HI


def ws_from_trace(trace, N, junk=None):
    """The writer's workspace image (§4a: sigma, tau, fA, fB, W) from oracle.contract_tensor's trace of an emulated
    call: W planes of b m n_hat bytes with the padding columns n..n_hat - 1 set to `junk` bytes (an iterator), which no
    kernel may read; flags as stored (0, 1, or 2 from a pack)."""
    view, bt = trace["view"], trace["batches"]
    b, m, n = view.b, view.m, view.n
    nh = -(-n // 16) * 16
    ws = {"W": [bytearray(b * m * nh) for _ in range(N)], "sigma": [], "tau": [], "fA": [], "fB": []}
    for lam, t in enumerate(bt):
        ws["sigma"] += t["sigma"]
        ws["tau"] += t["tau"]
        ws["fA"] += list(t["fA"])
        ws["fB"] += list(t["fB"])
        for l in range(N):
            for i in range(m):
                base = (lam * m + i) * nh
                ws["W"][l][base:base + n] = bytes(t["W"][l][i])
                if junk is not None:
                    ws["W"][l][base + n:base + nh] = bytes(next(junk) for _ in range(nh - n))
    return ws


def contract_to_pack(view, c_labels, pv, x_labels, ws, lanes=256, mark_all=False, stat=None, probe=None, group=1,
                     marks=None):
    """Every byte of the reader's pack from the writer's workspace image ws = {"W": N planes of b m n_hat bytes,
    "sigma": b m int16, "tau": b n, "fA": b m flags, "fB": b n}: K6P, then K6 on every row, then K6X on the marked
    rows. mark_all: the test hook that marks every row. The output starts as POISON bytes. marks: a list that receives
    the rows K6X takes (as K6 leaves them in tm)."""
    N, kh, k, rows = pv.N, pv.k_hat, pv.k, pv.b * pv.r
    out = bytearray([POISON]) * pv.pack_bytes
    if pv.pack_bytes == 0:
        return out
    c = Const(N)
    so, fo, ro = pv.regs["sig"][0], pv.regs["flag"][0], pv.regs["res"][0]
    # K6P: bytes of no row (gaps after sig and flag, the tail and the end gap after the last plane), K padding
    for lo, hi in ((so + 2 * rows, fo), (fo + rows, ro), (ro + N * rows * kh, pv.pack_bytes)):
        out[lo:hi] = bytes(hi - lo)
    for l in range(N):
        for q in range(rows):
            base = ro + (l * rows + q) * kh
            out[base + k:base + kh] = bytes(kh - k)
    Er, _, bad = k6p_state(ws["sigma"], ws["tau"], ws["fA"], ws["fB"])
    rv, kv = index_vectors(view, c_labels, pv, x_labels)
    todo = []
    for q in range(rows):
        W, E, F = [], [], []
        for h in range(k):
            w, i, j = (a + b for a, b in zip(rv[q], kv[h]))
            W.append([ws["W"][l][w] for l in range(N)])
            E.append(ws["sigma"][i] + ws["tau"][j])
            F.append(ws["fA"][i] or ws["fB"][j])
        got = None if (bad or mark_all) else k6_row(W, E, Er, c, lanes, probe, stat, group)
        if got is None:
            todo.append((q, W, E, F))
            continue
        _emit(out, pv, q, got[0], 0, got[1], c)
    if marks is not None:
        marks.extend(q for q, *_ in todo)
    for q, W, E, F in todo:                                                   # K6X
        sigma, flag, a = k6x_row(W, E, F, c, stat)
        _emit(out, pv, q, sigma, flag, a, c)
    return out


def _emit(out, pv, q, sigma, flag, a, c):
    """One row's sigma (int16, little-endian), flag byte and the residues SMod(a', p_l) of every plane (§3.4)."""
    so, fo, ro = pv.regs["sig"][0], pv.regs["flag"][0], pv.regs["res"][0]
    out[so + 2 * q:so + 2 * q + 2] = (sigma & 0xFFFF).to_bytes(2, "little")
    out[fo + q] = flag
    rows = pv.b * pv.r
    for l, p in enumerate(c.p):
        base = ro + (l * rows + q) * pv.k_hat
        out[base:base + pv.k] = bytes(smod(x, p) & 255 for x in a)
