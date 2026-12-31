#!/usr/bin/env python3
"""immerdink parameter certificate: real-width constants, exact integer arithmetic.

This file is the single source of truth for every real-width constant that the
device code and the TLA+ specs use. It is Python 3 stdlib only and uses no
floating point in any certificate. Floats appear only in human-facing guidance
(log2 values, error guidance) and in the end-to-end test, where Python's
correctly rounded int/int division stands in for the final FP64 rounding.

Usage
  python3 spec/params.py --check          run all certificates (exit 1 on failure)
  python3 spec/params.py --table          human table per N
  python3 spec/params.py --json           write spec/params_out.json
  python3 spec/params.py --emit-header P  write the C++ device constant header to P
                                          (include/immerdink/detail/constants.hpp)
  python3 spec/params.py --scaled R A N   scaled constants for a TLA+ model
                                          (residue bits R, accumulator bits A, N moduli)
Run tests only through tools/run_quiet.sh (quiet-machine rule), e.g.
  tools/run_quiet.sh python3 spec/params.py --check

Map to docs/DESIGN.md (v1). Each certificate in CHECKS names its section.
  §2    moduli table, P, H, M_l, q_l, T, K_c, L_w ................ constants(), greedy_moduli()
  §3.2  fast-mode integer shift rule, int16 range ................. shift_u(), shift_bounds()
        plan-time RN rejection kappa >= T ......................... rn_feasible_kmax()
  §3.3  quantization a' = mu * 2^eps, |mu| <= 2^53 ................ quantize()
  §3.4  symmetric residues fit int8, 2^e mod p table .............. smod(), pow2_table()
  §3.5  K-chunk length K_c', int32 exactness, store/add-mod ........ epilogue_range()
        epilogue reduction to the stored byte v 2^-32 mod p ...... pair_const(), pair_stored()
  §3.6  division-free running-sum CRT in L_w = 32*L32 bits ........ crt_reconstruct()
  §3.7  one rounding at the final exponent ......................... emulate_element()
  §3.8  error contract and worst-case guidance ..................... error_guidance()
  §4a   workspace layout ........................................... workspace_size(),
                                                                     region_offsets()
  §4b   K alignment A (v1.13; stage 2 AUTO designed) .............. k_align_of(), k_hat_of(),
                                                                     k4_load_addresses()
  §6b.4 packed-operand byte layout (formats 1, 2) .................. pack_layout(),
                                                                     pack_ws_bytes()
  §6f   accuracy-aware planning: the bounds of imd_err_estimate ..... error_estimate()
  §6g.11 rigorous rho from a previous output (stage 1 of C1) ....... rho_recipe()
  §3.8  segmented accumulation, the K-segmentation recipe (L7) ...... kseg_gamma(), kseg_unit(),
                                                                     kseg_request(),
                                                                     kseg_wbar_up(), kseg_eta()
  §6j   residues to a reader's pack (L8, R7): fixed point, exact X,
        interval test, workspace .................................. to_pack_constants(),
                                                                     to_pack_decode(),
                                                                     to_pack_interval_slack(),
                                                                     to_pack_workspace()
TLA+ models are scaled-down copies of the same rules; scaled_moduli() and
scaled_constants() produce their parameters with the same greedy rule.
"""

import argparse
import functools
import inspect
import json
import math
import os
import random
import sys
from fractions import Fraction

# ---------------------------------------------------------------------------
# Fixed parameters (DESIGN §1, §2, §3.2, §3.5, §4, §4a)

N_MIN, N_MAX = 2, 20                 # §1 options: N in 2..20
REAL_LIMIT = 256                     # §2 greedy start (INT8 residues)
# §2 table, copied from DESIGN text; greedy_moduli(256, 20) must reproduce it.
DESIGN_MODULI = [256, 255, 253, 251, 247, 241, 239, 233, 229, 227,
                 223, 217, 211, 199, 197, 193, 191, 181, 179, 173]
RES_BITS = 8                         # int8 residues
ACC_BITS = 32                        # int32 MMA accumulator (.satfinite: no wrap)
INT32_MAX = 2**31 - 1
INT32_MIN = -2**31
K_C = 131071                         # §2  floor((2^31-1)/128^2)
K_CHUNK_ALIGN = 64                   # v1.13 §4b: K4's threadblock K tile (64 int8 = 64 B)
K_C_PRIME = (K_C // K_CHUNK_ALIGN) * K_CHUNK_ALIGN   # §3.5 131008 = 2047*64 (v1.13; was 131056)
F_BITS = 60                          # §3.2 fixed-point fraction bits of S
MANT = 53                            # FP64 significand bits
GAMMA_MIN, GAMMA_MAX = -1074, 1023   # ilogb range of nonzero finite FP64
TERM_MAX = 2**62 - 1023              # max ceil(x^2 * 2^F) for |x| <= 2 - 2^-52
INT16_MIN, INT16_MAX = -2**15, 2**15 - 1
LIMB = 32                            # CRT word = L32 limbs of 32 bits
REGION_ALIGN = 256                   # §4a align(x) = ceil(x)_256
K_ALIGN = 16                         # §4  k_hat = ceil(k)_A: A = 16 (CUTLASS 16-B rule) ...
K_ALIGN_PAD = 64                     # v1.13 §4b stage 2: ... or 64 (= K_CHUNK_ALIGN, K4's K tile)
K_PAD64_MIN = 96                     # v1.13 §4b stage 2: AUTO(k) = 64 iff k > 96 (threshold sweep
                                     # 2026-10-05, immerdink-eval findings/k4align-threshold.md)
PACK_FORMAT_A16 = 1                  # §6b.4 format 1: k_hat = ceil(k)_16 (v1.7 .. v1.13 stage 1)
PACK_FORMAT_A64 = 2                  # v1.13 §4b stage 2, format 2: k_hat = ceil(k)_64
PACK_FORMATS = {PACK_FORMAT_A16: K_ALIGN, PACK_FORMAT_A64: K_ALIGN_PAD}   # format -> A
# The K-alignment policy of the library this file describes. "A16": every plan and pack uses
# A = 16 (v1.7 .. v1.13 stage 1); "AUTO": A = k_align_auto(k) (v1.13 §4b stage 2, implemented).
# This one switch (with oracle.K_ALIGN_POLICY) moves every default (k_hat_of, workspace_size,
# region_offsets, pack_layout and PACK_FORMAT, the newest format written); every sizing
# function also takes an explicit A (the library's test hook imd_test_set_k_align). Callers
# that model a plan whose A was forced must pass it.
K_ALIGN_POLICY = "AUTO"
N_ALIGN = 16                         # §4  n_hat = ceil(n)_16
UNIT_ROUNDOFF = Fraction(1, 2**53)   # u in §3.8
KMAX_CERT = 2**40                    # k range for the int16 shift certificate
SIZE_T_MAX = 2**64 - 1
RN, TRUNC = "RN", "TRUNC"
EMULATE, DIRECT = "EMULATE", "DIRECT"
VEC_GENERATE, VEC_RESIDENT = "GENERATE", "RESIDENT"   # DESIGN v1.2 vec_mode
PACK_W2_MAX_N = 16                   # v1.14 §3.4.1: the pack emitter holds |a'| in W = 2 u32
#                                      words for N <= 16 (T < 2^63), else W = 3 (T < 2^78)

# ---------------------------------------------------------------------------
# Integer helpers


def ceil_div(a, b):
    return -(-a // b)


def align_up(x, a):
    return ceil_div(x, a) * a


def k_hat_of(k, A=None):
    """DESIGN §4: k_hat = ceil(k)_A, the residue row stride and K4's GEMM K extent; A a power
    of two >= 16 (16 or 64 in a plan, §4b). A = None: k_align_of(k), the policy's A (never a
    silent 16: review 2026-10-05, must-fix 5). Mirrors libimmerdink_host's k_hat_of
    (src/host/k_hat.hpp), the one rounding site there."""
    if A is None:
        A = k_align_of(k)
    if A < 16 or A & (A - 1):
        raise ValueError(f"A={A}: a power of two >= 16")
    return align_up(k, A)


def k_align_auto(k):
    """DESIGN v1.13 §4b stage 2, AUTO: the plan's (and the pack's) K alignment is a pure
    function of the logical contraction length k (after lowering): 64 iff k > K_PAD64_MIN,
    else 16. No data, no device, no calibration, no option."""
    return K_ALIGN_PAD if k > K_PAD64_MIN else K_ALIGN


def k_align_of(k, policy=None):
    """The resolved K alignment A of a plan or pack of contraction length k under `policy`:
    "A16" (16 for every k), "AUTO" (k_align_auto), or 16 / 64 (the library's test hook,
    imd_test_set_k_align, forcing A). None = K_ALIGN_POLICY. libimmerdink_host's k_align_of
    (stage 2) is the one resolver there; it is called once per API call (analyze for a plan
    or a sizing query, pack_lower for a pack) and its A is passed explicitly from then on
    (WorkspaceShape, pack_layout, ExecPlan.k_align), as this file's functions take it."""
    policy = K_ALIGN_POLICY if policy is None else policy
    if policy == "A16":
        return K_ALIGN
    if policy == "AUTO":
        return k_align_auto(k)
    if policy in (K_ALIGN, K_ALIGN_PAD):
        return policy
    raise ValueError(f"k-alignment policy {policy!r}")


def pack_format_of(A):
    """§6b.4: the pack FORMAT word of a pack laid out with K alignment A (1 = A16, 2 = A64)."""
    for fmt, a in PACK_FORMATS.items():
        if a == A:
            return fmt
    raise ValueError(f"A={A}: no pack format")


def smod(x, p):
    """Symmetric residue in [-floor(p/2), ceil(p/2)-1] (DESIGN §3.4; OzakiCRT SMod)."""
    r = x % p
    return r - p if r >= (p + 1) // 2 else r


def kappa(k):
    """kappa = ceil(sqrt(k)) exactly (DESIGN §3.2); kappa(0) = 0."""
    return 0 if k <= 0 else math.isqrt(k - 1) + 1


def prod(xs):
    r = 1
    for x in xs:
        r *= x
    return r


# ---------------------------------------------------------------------------
# §2 constants


def greedy_moduli(limit, count):
    """Greedy pairwise-coprime moduli descending from `limit` (DESIGN §2)."""
    out, c = [], limit
    while len(out) < count:
        if c < 2:
            raise ValueError(f"only {len(out)} greedy moduli <= {limit}, wanted {count}")
        if all(math.gcd(c, p) == 1 for p in out):
            out.append(c)
        c -= 1
    return out


REAL_MODULI = greedy_moduli(REAL_LIMIT, N_MAX)


def limbs_for(P, limb_bits=LIMB):
    """Minimal L with 2P <= 2^(limb_bits*L): the running CRT sum peaks below 2P."""
    L = 1
    while 2 * P > 2**(limb_bits * L):
        L += 1
    return L


def design_lw(N):
    """L_w as stated in DESIGN §2: 128 for N <= 16, 160 for N <= 20."""
    return 128 if N <= 16 else 160


def store_scale(p):
    """J = 2^32 mod p, 1 for p = 256: a byte of W is v J^-1 mod p (§3.5), so v = J W (mod p)."""
    return 1 if p == 256 else 2**32 % p


def stored_bytes(v, ps):
    """§3.5: the bytes of W for the integer v."""
    return [v * pow(store_scale(p), -1, p) % p for p in ps]


def constants(N, moduli=None):
    """All exact constants for N moduli (DESIGN §2)."""
    ps = list(moduli) if moduli is not None else REAL_MODULI[:N]
    if moduli is None and not (N_MIN <= N <= N_MAX):
        raise ValueError(f"N={N} outside {N_MIN}..{N_MAX}")
    P = prod(ps)
    H = (P - 1) // 2
    T = math.isqrt(H)
    M = [P // p for p in ps]
    q = [pow(Ml % p, -1, p) for Ml, p in zip(M, ps)]
    # §3.6: what multiplies a STORED byte of W: q_l 2^32 mod p_l (q_l for p = 256), because W holds v 2^-32 mod p_l (§3.5)
    qs = [ql * store_scale(p) % p for ql, p in zip(q, ps)]
    L32 = limbs_for(P)
    return {
        "N": N, "moduli": ps, "P": P, "H": H, "T": T, "M": M, "q": q, "qs": qs,
        "L32": L32, "Lw": LIMB * L32,
        # exponent range of a' = mu*2^eps: 2^eps <= |a'| <= T (§3.3, §3.4)
        "eps_max": T.bit_length() - 1,
        "crt_peak": crt_peak_exact(ps),
    }


def crt_peak_exact(ps):
    """Exact max of x + M_l*y over every reachable state of the §3.6 loop.

    Before step l, x = (sum_{j<l} M_j y_j) mod P. Every M_j (j<l) is divisible
    by Q_l = prod_{j>=l} p_j, and by the CRT x ranges over all multiples of Q_l
    in [0, P). So max x = P - Q_l, and y_l ranges over [0, p_l).
    """
    P = prod(ps)
    best = 0
    for l, p in enumerate(ps):
        Q = prod(ps[l:])
        best = max(best, (P - Q) + (P // p) * (p - 1))
    return best


def pow2_table(p, emax):
    """2^e mod p for e in 0..emax (DESIGN §3.4)."""
    return [pow(2, e, p) for e in range(emax + 1)]


def pack_words(N):
    """v1.14 §3.4.1: u32 words W(N) of the pack emitter's X = |a'| (2 for N <= 16, else 3)."""
    return 2 if N <= PACK_W2_MAX_N else 3


@functools.lru_cache(maxsize=None)
def pack_x_bits(W):
    """The largest bit length of T(N) over the N with pack_words(N) = W (63 / 78)."""
    return max(constants(N)["T"].bit_length() for N in range(N_MIN, N_MAX + 1)
               if pack_words(N) == W)


@functools.lru_cache(maxsize=None)
def pack_weight_bytes():
    """Bytes of X that can be nonzero: ceil(pack_x_bits(3) / 8) = 10 (weights 2^0 .. 2^72)."""
    return ceil_div(pack_x_bits(3), 8)


def magic32(p):
    """ceil(2^32 / p) (2^24 for p = 256): the 32-bit magic of mod_p_bytes32 / mod_p_words32."""
    return ceil_div(2**32, p)


@functools.lru_cache(maxsize=None)
def pack_weights(p):
    """The 12 u8 weight lanes (3 words) of modulus p: 2^(8i) mod p for i < 10, then 0."""
    return tuple(pow(2, 8 * i, p) if i < pack_weight_bytes() else 0 for i in range(12))


def pack_residue_words(X, W, p):
    """v1.14 §3.4.1 as the device computes it: s = sum_j dp4a(X_j, w_j), r = s - p umulhi(s,
    m32). X < 2^(32 W) is |a'|; returns the non-negative r (which must equal X mod p)."""
    w = pack_weights(p)
    s = sum(((X >> (8 * i)) & 255) * w[i] for i in range(4 * W))
    q = (s * magic32(p)) >> 32
    return s - p * q, s


def scaled_moduli(res_bits, N):
    """Greedy moduli from 2^res_bits, for TLA+ models (same rule as the real table)."""
    return greedy_moduli(2**res_bits, N)


def scaled_constants(res_bits, acc_bits, N, limb_bits=None, k_align=1):
    """Scaled analogues of the §2 constants for a TLA+ model.

    res_bits: signed residue width (8 real); acc_bits: signed accumulator width
    (32 real); limb_bits: CRT limb width (32 real; default res_bits*4).
    """
    ps = scaled_moduli(res_bits, N)
    c = constants(N, ps)
    half = 2**(res_bits - 1)
    kc = (2**(acc_bits - 1) - 1) // (half * half)
    if kc < 1:
        raise ValueError(f"acc_bits={acc_bits} cannot hold one {res_bits}-bit product: K_c = 0")
    kcp = (kc // k_align) * k_align
    if kcp < 1:
        raise ValueError(f"K_c={kc} < k_align={k_align}: K_c' = 0")
    lb = limb_bits if limb_bits is not None else 4 * res_bits
    return {
        "moduli": ps, "P": c["P"], "H": c["H"], "T": c["T"], "M": c["M"], "q": c["q"],
        "K_c": kc, "K_c_prime": kcp,
        "limb_bits": lb, "limbs": limbs_for(c["P"], lb), "crt_peak": c["crt_peak"],
        "word_bits": limbs_for(c["P"], 1),      # least L_w with 2P <= 2^L_w
    }


# ---------------------------------------------------------------------------
# §3.2 shift rule (exact integers)


def _le_scaled(a, ea, b, eb):
    """a*2^ea <= b*2^eb for integers a, b >= 0 and any integer exponents."""
    e = min(ea, eb)
    return (a << (ea - e)) <= (b << (eb - e))


def shift_u(S, T, k, rounding):
    """Largest integer u with the §3.2 rule (S > 0):
         RN:    4*S*2^(2u) <= (2T - kappa)^2 * 2^F
         TRUNC:   S*2^(2u) <=        T^2    * 2^F
    """
    if S <= 0:
        raise ValueError("S must be positive")
    if rounding == RN:
        lhs, R = 4 * S, (2 * T - kappa(k))**2
        if 2 * T - kappa(k) <= 0:
            raise ValueError("RN budget 2T - kappa is not positive")
    elif rounding == TRUNC:
        lhs, R = S, T * T
    else:
        raise ValueError(rounding)
    return largest_u(lhs, R)


def largest_u(lhs, R):
    """Largest integer u with lhs * 2^(2u) <= R * 2^F (lhs, R > 0)."""
    u = (R.bit_length() + F_BITS - lhs.bit_length()) // 2
    while not _le_scaled(lhs, 2 * u, R, F_BITS):
        u -= 1
    while _le_scaled(lhs, 2 * (u + 1), R, F_BITS):
        u += 1
    return u


def rn_feasible_kmax(N):
    """Largest k with kappa = ceil(sqrt(k)) < T (§3.2 plan-time rule): (T-1)^2."""
    T = constants(N)["T"]
    return (T - 1)**2


def shift_bounds(N, kmax, rounding, kmin=1):
    """Exact min/max of sigma = u - gamma over gamma in [GAMMA_MIN, GAMMA_MAX],
    k in [kmin, kmax] and every finite nonzero row (S > 0); a zero row gives 0.

    S = sum ceil(x_h^2 2^F) with |x_h| in [1, 2) for the max entry, so
    S_min = 2^F (one entry 2^gamma, rest 0; any k) and S_max(k) = k*TERM_MAX
    (every |x_h| = 2 - 2^-52), both attainable. u decreases in S and (RN) in
    kappa, so sigma_max = u(S_min, kmin) - GAMMA_MIN and
    sigma_min = u(S_max(k_hi), k_hi) - GAMMA_MAX with k_hi = kmax, clamped to
    rn_feasible_kmax(N) in RN mode (larger k is rejected at plan time).
    """
    c = constants(N)
    T = c["T"]
    k_hi = kmax if rounding == TRUNC else min(kmax, rn_feasible_kmax(N))
    if k_hi < kmin:
        raise ValueError("empty k range")
    u_max = shift_u(2**F_BITS, T, kmin, rounding)
    u_min = shift_u(k_hi * TERM_MAX, T, k_hi, rounding)
    return {
        "N": N, "rounding": rounding, "kmin": kmin, "kmax": kmax, "k_hi": k_hi,
        "u_max": u_max, "u_min": u_min,
        "sigma_max": max(0, u_max - GAMMA_MIN),
        "sigma_min": min(0, u_min - GAMMA_MAX),
    }


# ---------------------------------------------------------------------------
# §3.8 error guidance


def error_guidance(N, k, rounding=RN):
    """Worst-case relative error guidance and the §3.8 bound pieces.

    All coefficients are relative to ||a_i||_2 ||b_j||_2.
      RN    term1 = 2 sqrt(k) s / (T - kappa/2)
            term2 = k 2^(-sigma-tau-2) <= k s^2 / (T - kappa/2)^2
      TRUNC term1 = 4 sqrt(k) s / T
            term2 = k 2^(-sigma-tau)   <= 4 k s^2 / T^2
    with s = sqrt(1 + k 2^-F), the ceiling slack of S (2^-sigma < 2||a|| s /
    (T - kappa/2) exactly; DESIGN §3.8 states it without s). Plus u|D|.
    'guidance' is DESIGN's table quantity 2 sqrt(k)/T (RN).
    """
    c = constants(N)
    T, kap = c["T"], kappa(k)
    s2 = 1 + k / 2**F_BITS
    s = math.sqrt(s2)
    rk = math.sqrt(k)
    out = {"N": N, "k": k, "rounding": rounding, "kappa": kap, "T": T,
           "guidance": 2 * rk / T, "unit_roundoff": 2.0**-53}
    if rounding == RN:
        d = T - kap / 2
        out.update(term1=2 * rk * s / d, term2=k * s2 / d**2,
                   kappa_slack=kap / (2 * T), rn_feasible=kap < T)
    else:
        out.update(term1=4 * rk * s / T, term2=4 * k * s2 / T**2,
                   kappa_slack=0.0, rn_feasible=True)
    return out


# ---------------------------------------------------------------------------
# §6f accuracy-aware planning: the reference of imd_err_estimate (libimmerdink_host)

ERR_NORMWISE, ERR_ELEMENTWISE, ERR_ABSOLUTE = 0, 1, 2
ERR_DEFAULT_FAIL_PROB = 2.0**-40   # review 2026-10-05 (was 2^-20)
ERR_UNDERFLOW = Fraction(1, 2**1075)  # RN to a subnormal: |fl(y) - y| <= u|y| + 2^-1075
DISPATCHES = ("NOOP", "EMULATE", "DIRECT", "SCALE")   # IMD_DISPATCH_* order


def sqrt_enclosure(x, bits=100):
    """(lo, hi) rationals with lo <= sqrt(x) <= hi and hi - lo <= 2^-bits (x >= 0 rational)."""
    x = Fraction(x)
    if x < 0:
        raise ValueError("sqrt of a negative number")
    num, den = x.numerator, x.denominator
    r = math.isqrt(num * den * 4**bits)          # sqrt(x) = sqrt(num den 4^bits) / (den 2^bits)
    scale = den * 2**bits
    return Fraction(r, scale), Fraction(r + 1, scale)


def error_estimate(N, k, rounding, dispatch="EMULATE", outputs=1, metric=ERR_NORMWISE, *,
                   cond=0.0, norm_product=0.0, l1_ratio_a=0.0, l1_ratio_b=0.0,
                   fail_prob=0.0, target=0.0):
    """DESIGN §6f.2: the rigorous bound and the typical estimate of one configuration.

    Rigorous (exact rationals; square roots by enclosures): returns 'bound' and 'unit_bound'
    as (lo, hi) with lo <= the exact real value <= hi (hi - lo tiny), or None for +inf.
      EMULATE: E = 2 delta (nu_a + nu_b) s/d + 4 delta^2 k s^2/d^2   (PROOFS L3a + L1d)
               delta = 1/2, d = T - kappa/2 (RN; kappa >= T: None) | delta = 1, d = T (TRUNC)
               s = sqrt(1 + k 2^-F), nu = min(l1_ratio, sqrt k) (0: sqrt k)
        NORMWISE E (1+u) + u;  ELEMENTWISE E rho (1+u) + u;
        ABSOLUTE (E (1+u) + u) norm_product + 2^-1075 (a gradual underflow of D)
      DIRECT:  gamma_k = k u / (1 - k u) (None if k u >= 1/2): NORMWISE gamma_k,
               ELEMENTWISE gamma_k rho, ABSOLUTE gamma_k norm_product + 2k 2^-1075 (fma underflows)
      NOOP, SCALE, k = 0: 0.
    Typical (a float; NOT a guarantee): RN EMULATE only,
      E_typ = min(E, s/d sqrt(8 ln(2M/p)) + k s^2/d^2), M = max(outputs, 1), p = fail_prob
      (0: 2^-40), composed per metric as E; otherwise the bound (its float hi)."""
    if not N_MIN <= N <= N_MAX or rounding not in (RN, TRUNC) or dispatch not in DISPATCHES:
        raise ValueError("N, rounding or dispatch")
    if k < 0 or outputs < 0 or metric not in (ERR_NORMWISE, ERR_ELEMENTWISE, ERR_ABSOLUTE):
        raise ValueError("k, outputs or metric")
    for v in (l1_ratio_a, l1_ratio_b):
        if not (v == 0 or (math.isfinite(v) and v >= 1)):
            raise ValueError("l1_ratio must be 0 or >= 1")
    if metric == ERR_ELEMENTWISE and not (math.isfinite(cond) and cond >= 1):
        raise ValueError("ELEMENTWISE needs cond >= 1")
    if metric == ERR_ABSOLUTE and not (math.isfinite(norm_product) and norm_product > 0):
        raise ValueError("ABSOLUTE needs norm_product > 0")
    if not (math.isfinite(target) and target >= 0):
        raise ValueError("target must be finite and >= 0 (0: none)")
    if not (fail_prob == 0 or 0 < fail_prob < 1):
        raise ValueError("fail_prob must be 0 or in (0, 1)")
    u = UNIT_ROUNDOFF
    out = {"N": N, "k": k, "rounding": rounding, "dispatch": dispatch, "outputs": outputs,
           "metric": metric}
    zero = (Fraction(0), Fraction(0))
    if dispatch in ("NOOP", "SCALE") or k == 0:
        out.update(unit_bound=zero, bound=zero, unit_typical=0.0, typical=0.0)
        return out
    rho, npd = Fraction(cond), Fraction(norm_product)
    if dispatch == "DIRECT":
        if 2 * k * u >= 1:          # gamma_k >= 1 there: no bound (as the C)
            out.update(unit_bound=None, bound=None, unit_typical=math.inf, typical=math.inf)
            return out
        g = k * u / (1 - k * u)
        b = g * (rho if metric == ERR_ELEMENTWISE else npd if metric == ERR_ABSOLUTE else 1)
        if metric == ERR_ABSOLUTE:
            b += 2 * k * ERR_UNDERFLOW   # PROOFS L3c: k steps, each <= 2^-1075 (1 + gamma_k)
        out.update(unit_bound=(g, g), bound=(b, b), unit_typical=float(g), typical=float(b))
        return out
    T, kap = constants(N)["T"], kappa(k)
    if rounding == RN and kap >= T:
        out.update(unit_bound=None, bound=None, unit_typical=math.inf, typical=math.inf)
        return out
    delta = Fraction(1, 2) if rounding == RN else Fraction(1)
    d = Fraction(2 * T - kap, 2) if rounding == RN else Fraction(T)
    s2 = 1 + Fraction(k, 2**F_BITS)
    s_lo, s_hi = sqrt_enclosure(s2)
    rk_lo, rk_hi = sqrt_enclosure(k)

    def nu(v, rk):
        return rk if v == 0 else min(Fraction(v), rk)

    def unit(s, rk):
        return 2 * delta * (nu(l1_ratio_a, rk) + nu(l1_ratio_b, rk)) * s / d + \
            4 * delta**2 * k * s2 / d**2

    def compose(E):
        if metric == ERR_NORMWISE:
            return E * (1 + u) + u
        if metric == ERR_ELEMENTWISE:
            return E * rho * (1 + u) + u
        return (E * (1 + u) + u) * npd + ERR_UNDERFLOW

    E = (unit(s_lo, rk_lo), unit(s_hi, rk_hi))
    out.update(unit_bound=E, bound=(compose(E[0]), compose(E[1])))
    if rounding == RN:
        M = max(outputs, 1)
        p = fail_prob if fail_prob > 0 else ERR_DEFAULT_FAIL_PROB
        s, df = math.sqrt(float(s2)), float(d)
        e_typ = min(float(E[1]), s / df * math.sqrt(8 * math.log(2 * M / p)) +
                    k * float(s2) / (df * df))
        out.update(unit_typical=e_typ, typical=float(compose(Fraction(e_typ))))
    else:
        out.update(unit_typical=float(E[1]), typical=float(out["bound"][1]))
    return out


# ---------------------------------------------------------------------------
# §6g.11 the rigorous rho from a previous output (NOTES-C1 §4.2, IR7): the reference of
# immerdink.precision.rho_from_output (test host_precision: bit-identical)

DBL_MIN = 2.0**-1022                 # the smallest normal double


def rho_recipe(C, row_ub, col_ub, U, e=0, eta=0.0):
    """rho_hat >= rho_ij = ||a_i|| ||b_j|| / |x_ij| for one output, evaluated in FP64 exactly as
    precision.rho_from_output does; None if the output is uncertified.

    The call ran at (N, rounding, k) with alpha = 2^e and beta = 0, so it wrote C = RN(2^e D)
    (§3.7), D its product; row_ub >= ||a_i||_2 and col_ub >= ||b_j||_2 are the caller's
    doubles; U >= the NORMWISE bound coefficient (imd_err_estimate's 'bound'), so that
    |D - x| <= U ||a_i|| ||b_j|| + eta for D finite and normal (PROOFS L3c; eta = 0 there).
      D = ldexp(C, -e): exact for C finite and normal; for e < 0 also |C| > 2^-1022 (a C of
        exactly 2^-1022 can be a subnormal 2^e D rounded up). Uncertified unless D is normal.
      n = nextafter(row_ub col_ub, +inf) >= ||a|| ||b||;
      t = nextafter(U n, +inf) >= U n, then, for eta > 0 only, t = nextafter(t + eta, +inf);
      den = nextafter(|D| - t, 0) <= |D| - U n - eta;
      certified iff den > 0 and rho_hat = nextafter(n / den, +inf) is finite.
    Then |x| >= |D| - |D - x| >= |D| - U n - eta >= den > 0 and rho <= n / den <= rho_hat:
    each RN result is within half an ulp (also in the subnormal range), so one ulp outward
    bounds it. eta: an absolute error term the bound carries, a double >= 0; the segmented
    recipe's rho_S passes kseg_eta(S), which covers band products that underflow (DESIGN §3.8
    "Choosing N", PROOFS L7c (3), (7)); rho_from_output has none (eta = 0, bit-identical to
    it)."""
    if not (math.isfinite(eta) and eta >= 0):
        raise ValueError("eta must be finite and >= 0")
    if not math.isfinite(C) or (e < 0 and abs(C) <= DBL_MIN):
        return None
    try:
        D = math.ldexp(C, -e)
    except OverflowError:
        return None
    if not (math.isfinite(D) and abs(D) >= DBL_MIN):
        return None
    n = math.nextafter(row_ub * col_ub, math.inf)
    t = math.nextafter(U * n, math.inf)
    if eta > 0:
        t = math.nextafter(t + eta, math.inf)
    den = math.nextafter(abs(D) - t, 0.0)
    if not den > 0:
        return None
    rho = math.nextafter(n / den, math.inf)
    return rho if math.isfinite(rho) else None


# ---------------------------------------------------------------------------
# §3.8 segmented accumulation: the K-segmentation recipe's error terms (PROOFS L7;
# NOTES-C1 §4.4, stage 3). S bands, each one call (alpha = 1, beta = 0 for band 1, beta = 1
# after it): C_1 = D_1, C_s = RN(C_{s-1} + D_s).

KSEG_S_MAX = 2**26                   # gamma_{S-1} (1 + u) <= S u needs (S-1)(S+1) u <= 1
KSEG_REQ_SCALE = 1 - 2.0**-50        # kseg_request's relative margin (exact as a double)


def kseg_gamma(S):
    """gamma_{S-1} = (S-1) u / (1 - (S-1) u), exact: the recursive-summation factor of S
    terms (PROOFS L7 step 2). S >= 1; gamma_0 = 0."""
    if not 1 <= S <= KSEG_S_MAX:
        raise ValueError("S outside 1..2^26")
    j = S - 1
    return j * UNIT_ROUNDOFF / (1 - j * UNIT_ROUNDOFF)


def kseg_unit(E, S):
    """PROOFS L7's per-band coefficient W = u + (1+u) E + gamma_{S-1} (1+u)(1+E), exact, for a
    band whose L3c unit bound is E (error_estimate's 'unit_bound' at that band's k_s and nu):
    |C_S - x| <= sum_s n_s W_s with n_s = ||a_i^s|| ||b_j^s||."""
    u, g = UNIT_ROUNDOFF, kseg_gamma(S)
    E = Fraction(E)
    return u + (1 + u) * E + g * (1 + u) * (1 + E)


def kseg_request(t_eff, S):
    """The NORMWISE target t' to request (imd_err_min_moduli / rank, nu = sqrt k, basis BOUND)
    for a segmented call whose L7 coefficient must stay <= t_bar, the exact quotient that t_eff
    rounds (DESIGN §3.8 "Choosing N", step 2; alpha = 1 or 2^e, beta = 0):
        t' = RN(RN(min(t_eff, 1) (1 - 2^-50)) - 4 S 2^-53)    in FP64, as a caller evaluates it;
    None if t' <= 0: the transform certifies no N with S bands (W >= S u, so no N is certified
    for t_bar < S u; between S u and about 4 S u the transform is merely conservative). Never
    0.0: a target of 0 means "no target, report only" to rank (§6f.1), which would choose the
    cheapest configuration with no accuracy filter.
    Soundness (PROOFS L7d, cert_kseg_composition): E (1+u) + u <= t' implies
    kseg_unit(E, S) <= t_bar exactly, for t_eff = RN(t_bar), t_bar = t / r, t / rho_S or
    t / M_bar."""
    if not (math.isfinite(t_eff) and t_eff > 0) or not 1 <= S <= KSEG_S_MAX:
        raise ValueError("t_eff must be finite and > 0, S in 1..2^26")
    t = min(t_eff, 1.0) * KSEG_REQ_SCALE - 4 * S * 2.0**-53
    return t if t > 0 else None


def kseg_wbar_up(U, S):
    """A double >= W_bar = max_s W_s, from a double U >= every band's NORMWISE coefficient
    E_s (1+u) + u (imd_err_estimate's 'bound'; DIRECT's gamma_1 for a K-empty band, whose E_s
    is 0): W_s = U_s + gamma_{S-1} (1+u)(1+E_s) <= U + S u (1 + U), since gamma_{S-1} (1+u)
    <= S u (PROOFS L7c (7), L7d step 1). Each operation is rounded upward (RN, then one ulp
    up). DESIGN §3.8 "Choosing N": the U of the rigorous rho_S from a previous output."""
    if not (math.isfinite(U) and U >= 0) or not 1 <= S <= KSEG_S_MAX:
        raise ValueError("U must be finite and >= 0, S in 1..2^26")
    one_u = math.nextafter(1.0 + U, math.inf)
    return math.nextafter(U + math.nextafter(S * 2.0**-53 * one_u, math.inf), math.inf)


def kseg_eta(S):
    """The double S 2^-1074 >= (1 + gamma_{S-1}) S 2^-1075, exact: L7's absolute term for band
    products that underflow (PROOFS L7c (3); gamma_{S-1} <= 1 for S <= 2^26). The segmented
    recipe's rho_S passes it to rho_recipe (eta), so rho_hat_S needs no hypothesis on the band
    products D_s, which a caller never sees for s >= 2 (DESIGN §3.8 "Choosing N")."""
    if not 1 <= S <= KSEG_S_MAX:
        raise ValueError("S outside 1..2^26")
    return math.ldexp(float(S), -1074)


# ---------------------------------------------------------------------------
# §3.5 epilogue input range and a proven division-free reduction


def residue_range(p):
    return -(p // 2), (p + 1) // 2 - 1


def epilogue_range(p, chunk=K_C_PRIME):
    """Reachable int32 input of the §3.5 epilogue for modulus p: v = acc + J W, W in [0, p) the stored byte,
    J = store_scale(p), acc = sum of `chunk` products of symmetric residues."""
    lo_r, hi_r = residue_range(p)
    pmax = max(lo_r * lo_r, hi_r * hi_r)
    pmin = lo_r * hi_r
    return pmin * chunk, pmax * chunk + (p - 1) * store_scale(p)


def pair_const(p):
    """The §3.5 epilogue for odd p, "pair Montgomery": the stored byte is k = v 2^-32 mod p, two values per multiply.
      f = v G + beta (u32),  G = -p^-1 mod 2^32,  beta = B / p,  B a multiple of p, so p f = k 2^32 + n, n = B - v
      t = (f >> 16) - c (f >> 24),  c = 256 - p,  k = t >> 8
    Proof (cert_pair_epilogue checks its conditions). n in [0, 2^32) gives 0 <= k < p and k = -n 2^-32 = v 2^-32 (mod p).
    With b3, b2 the top bytes of f, t = p b3 + b2 >= 0. Upper side: 2^24 t <= p f + c b2 2^16 <= k 2^32 + n + 255 c 2^16,
    below (k + 1) 2^32 if n + 255 c 2^16 < 2^32. Lower side: f >= k 2^32 / p; if b3 > floor(256 k / p) then p b3 > 256 k,
    else with rho = 256 k - p b3 in [0, p), b2 >= floor(256 rho / p) >= rho, so t >= 256 k.
    B is the middle of the admissible interval. p = 256 uses the mask v & 255 (two's complement, factor 1): the entry is
    {g: 0, beta: 0, negc: 0, j: 1}."""
    if p == 256:
        return {"g": 0, "beta": 0, "negc": 0, "j": 1}
    lo, hi = epilogue_range(p)
    c = 256 - p
    bmin, bmax = hi, 2**32 - 1 - 255 * c * 2**16 + lo
    return {"g": -pow(p, -1, 2**32) % 2**32, "beta": (bmin + bmax) // 2 // p, "negc": 2**32 - c, "j": store_scale(p)}


def pair_stored(v, p, k):
    """Bit-exact model of the device reduction (device/modp.hpp epi_byte): 32-bit words, everything mod 2^32."""
    if p == 256:
        return v & 255
    f = (v * k["g"] + k["beta"]) % 2**32
    return ((f >> 16) + (f >> 24) * k["negc"]) % 2**32 >> 8 & 255


MULHI_BITS = 64                      # q = umulhi64(m, n): 64x64 -> high 64 bits


def mulhi_magic(p):
    """ceil(2^64/p), 0 for p = 256 (a mask): n div p = umulhi64(m, n) for n < 2^16 (§3.4 the residue map, cert_crt_y_reduction)."""
    return 0 if p == 256 else ceil_div(2**MULHI_BITS, p)


# ---------------------------------------------------------------------------
# §3.6 CRT reconstruction exactly as specified


def crt_reconstruct(W, c, track=None):
    """§3.6: x <- 0; for l: y=(q_l W_l) mod p_l; x += M_l y; if x >= P: x -= P;
    z = x if x <= H else x - P. `track` (list) receives every peak x + M_l y."""
    P, H = c["P"], c["H"]
    x = 0
    for Wl, p, Ml, ql in zip(W, c["moduli"], c["M"], c["q"]):
        assert 0 <= Wl < p
        y = (ql * Wl) % p
        x = x + Ml * y
        if track is not None:
            track.append(x)
        if x >= P:
            x -= P
        assert 0 <= x < P
    return x if x <= H else x - P


# ---------------------------------------------------------------------------
# §4a workspace


def _check_shape(m, n, k, b, N, g, mode, vec=VEC_GENERATE):
    if vec not in (VEC_GENERATE, VEC_RESIDENT):
        raise ValueError(vec)
    for name, v in (("m", m), ("n", n), ("k", k), ("b", b)):
        if not isinstance(v, int) or v < 0:
            raise ValueError(f"{name}={v} must be a nonnegative int")
    if not (N_MIN <= N <= N_MAX):
        raise ValueError(f"N={N}")
    if g == 0:
        g = N                         # §6 API: residue_group 0 = N
    if not (1 <= g <= N):
        raise ValueError(f"g={g} outside [1, N]")
    if mode not in (EMULATE, DIRECT):
        raise ValueError(mode)
    return g


def plan_device_bytes(m, n, k, b, vec=VEC_GENERATE):
    """DESIGN v1.2 §4a "plan device bytes" (imd_plan_device_bytes): the resident scatter
    vectors, 8 (2m + 2n + 2k + 3b), for a non-empty output with vec_mode RESIDENT; else 0."""
    if vec not in (VEC_GENERATE, VEC_RESIDENT):
        raise ValueError(vec)
    if vec == VEC_GENERATE or b * m * n == 0:
        return 0
    return 8 * (2 * m + 2 * n + 2 * k + 3 * b)


def _check_packed(packed):
    packed = frozenset(packed)
    if not packed <= {"A", "B"}:
        raise ValueError(f"packed={sorted(packed)}: post-swap roles A, B only")
    return packed


def workspace_size(m, n, k, b, N, g, mode=EMULATE, vec=VEC_GENERATE, packed=(), k_align=None):
    """DESIGN §4a, transcribed literally as a closed form:
    sum of align(bytes) over sA sB fA fB vec RA RB W; 0 if b*m*n = 0;
    only align(vec) in DIRECT mode, when k = 0, or when K is empty (k = 1 after lowering:
    extent-1 labels are dropped, so k = 1 <=> K-empty, dispatched to DIRECT; DESIGN v1.1 §4/§4a).
    v1.2: with vec = RESIDENT the vec term is 0 everywhere (the vectors are plan memory).
    v1.7 (§6b.6): `packed` = the POST-SWAP roles ("A", "B") read from packed operands; their
    sX, fX and RX terms are 0 (the caller's packed buffer holds them).
    v1.13 §4b: k_hat = ceil(k)_A with A = k_align (16 or 64; None: k_align_of(k), the policy)."""
    g = _check_shape(m, n, k, b, N, g, mode, vec)
    packed = _check_packed(packed)
    if b * m * n == 0:
        return 0
    A = lambda x: align_up(x, REGION_ALIGN)  # noqa: E731
    if 8 * (2 * m + 2 * n + 2 * k + 3 * b) > SIZE_T_MAX:   # either mode needs the vectors
        raise OverflowError("scatter vectors do not fit size_t")
    vec = 0 if vec == VEC_RESIDENT else A(8 * (2 * m + 2 * n + 2 * k + 3 * b))
    if mode == DIRECT or k <= 1:
        total = vec
    else:
        kh, nh = k_hat_of(k, k_align_of(k) if k_align is None else k_align), align_up(n, N_ALIGN)
        pa, pb = "A" not in packed, "B" not in packed      # 1: packed in-line (in the workspace)
        total = (pa * A(2 * b * m) + pb * A(2 * b * n) + pa * A(b * m) + pb * A(b * n) + vec
                 + pa * A(g * b * m * kh) + pb * A(g * b * nh * kh) + A(N * b * m * nh))
    if total > SIZE_T_MAX:
        raise OverflowError("workspace does not fit size_t")
    return total


# Region table (§4a order). Each entry: (name, element bytes, extent function).
_REGIONS = [
    ("sA", lambda m, n, k, b, N, g, kh, nh: 2 * b * m),
    ("sB", lambda m, n, k, b, N, g, kh, nh: 2 * b * n),
    ("fA", lambda m, n, k, b, N, g, kh, nh: 1 * b * m),
    ("fB", lambda m, n, k, b, N, g, kh, nh: 1 * b * n),
    ("vec", lambda m, n, k, b, N, g, kh, nh: 8 * (2 * m + 2 * n + 2 * k + 3 * b)),
    ("RA", lambda m, n, k, b, N, g, kh, nh: g * b * m * kh),
    ("RB", lambda m, n, k, b, N, g, kh, nh: g * b * nh * kh),
    ("W", lambda m, n, k, b, N, g, kh, nh: N * b * m * nh),
]


def region_offsets(m, n, k, b, N, g, mode=EMULATE, vec=VEC_GENERATE, packed=(), k_align=None):
    """[(name, start, end)] laid out in §4a order at 256-B-aligned offsets (no vec region
    with vec = RESIDENT; v1.7: no sX, fX, RX for a packed post-swap role X in `packed`;
    v1.13 §4b: k_hat = ceil(k)_A, A = k_align or k_align_of(k))."""
    g = _check_shape(m, n, k, b, N, g, mode, vec)
    packed = _check_packed(packed)
    if b * m * n == 0:
        return []
    kh, nh = k_hat_of(k, k_align_of(k) if k_align is None else k_align), align_up(n, N_ALIGN)
    names = ["vec"] if (mode == DIRECT or k <= 1) else [r[0] for r in _REGIONS]
    if vec == VEC_RESIDENT:
        names = [x for x in names if x != "vec"]
    for X in packed:
        names = [x for x in names if x not in ("s" + X, "f" + X, "R" + X)]
    out, off = [], 0
    for name, f in _REGIONS:
        if name not in names:
            continue
        nbytes = f(m, n, k, b, N, g, kh, nh)
        out.append((name, off, off + nbytes))
        off = align_up(off + nbytes, REGION_ALIGN)
    return out


# ---------------------------------------------------------------------------
# §6b.4 packed operand, byte layout format 1 (DESIGN v1.7, D1)

# The newest format the library writes: the format of a large k under the policy ("A16": 1,
# "AUTO": 2). Derived, so the policy switch moves it (review 2026-10-05, must-fix 5).
PACK_FORMAT = pack_format_of(k_align_of(K_PAD64_MIN + 1))
_PACK_REGIONS = ("sig", "flag", "res")


def pack_layout(b, r, k, N, fmt=None):
    """DESIGN §6b.4, format fmt (1: k_hat = ceil(k)_16; 2, v1.13 §4b: ceil(k)_64; None: the
    format of k_align_of(k), the policy): [(name, offset, bytes)] of the regions sig (int16
    sigma of row (lambda, rho) at lambda r + rho), flag (u8, same index) and res (int8 residues
    of plane l, row (lambda, rho), k-bar at l b r k_hat + (lambda r + rho) k_hat + k-bar, then a
    zeroed tail of (ceil(r)_16 - r) k_hat bytes), in that order at 256-aligned offsets, and
    pack_bytes = the sum of the aligned region sizes. ([], 0) if b r k = 0. OverflowError when
    a size or the total exceeds uint64 (the library: INVALID_VALUE)."""
    for name, v in (("b", b), ("r", r), ("k", k)):
        if not isinstance(v, int) or v < 0:
            raise ValueError(f"{name}={v} must be a nonnegative int")
    if not (N_MIN <= N <= N_MAX):
        raise ValueError(f"N={N}")
    if b * r * k == 0:
        return [], 0
    fmt = pack_format_of(k_align_of(k)) if fmt is None else fmt
    if fmt not in PACK_FORMATS:
        raise ValueError(f"pack format {fmt}")
    kh = k_hat_of(k, PACK_FORMATS[fmt])
    sizes = {"sig": 2 * b * r, "flag": b * r,
             "res": N * b * r * kh + (align_up(r, N_ALIGN) - r) * kh}
    out, off = [], 0
    for name in _PACK_REGIONS:
        nbytes = sizes[name]
        if nbytes > SIZE_T_MAX:
            raise OverflowError(f"pack region {name} exceeds uint64")
        out.append((name, off, nbytes))
        off = align_up(off + nbytes, REGION_ALIGN)
        if off > SIZE_T_MAX:
            raise OverflowError("pack_bytes exceeds uint64")
    return out, off


def pack_ws_bytes(b, r, k):
    """The workspace imd_pack needs (an implementation choice of D1, DESIGN §6b.5
    pack_ws_bytes): the operand's scatter vectors, rows r, k-bar k and batches b as int64,
    8 (r + k + b) aligned to 256; 0 for an empty pack (b r k = 0)."""
    if b * r * k == 0:
        return 0
    v = 8 * (r + k + b)
    if v > SIZE_T_MAX or align_up(v, REGION_ALIGN) > SIZE_T_MAX:
        raise OverflowError("pack workspace exceeds uint64")
    return align_up(v, REGION_ALIGN)


# ---------------------------------------------------------------------------
# End-to-end real-width emulation of one output element (§3.2-§3.8)


def ilogb(x):
    return math.frexp(x)[1] - 1


def scale_row(vals, N, rounding):
    """§3.2 for one row (or column): returns (sigma, S, gamma)."""
    T = constants(N)["T"]
    k = len(vals)
    nz = [v for v in vals if v != 0.0]
    if not nz:
        return 0, 0, None
    gamma = ilogb(max(abs(v) for v in nz))
    S = 0
    for v in nz:
        t = Fraction(v)**2 * Fraction(2)**(F_BITS - 2 * gamma)  # x_h^2 2^F, exact
        S += ceil_div(t.numerator, t.denominator)
    u = shift_u(S, T, k, rounding)
    return u - gamma, S, gamma


def quantize(v, sigma, rounding):
    """§3.3: a' = RN_even(v 2^sigma) or trunc(v 2^sigma), returned as (a', mu, eps)."""
    fr = Fraction(v)
    if fr == 0:
        return 0, 0, 0
    n, d = fr.numerator, fr.denominator      # v = n 2^-t, d = 2^t
    t = d.bit_length() - 1
    while n % 2 == 0:                        # n odd, so |n| < 2^53 for any double
        n //= 2
        t -= 1
    e = sigma - t
    if e >= 0:
        mu, eps = n, e
    else:
        q = Fraction(n, 2**(-e))
        mu = round(q) if rounding == RN else math.trunc(q)   # round(): ties-to-even
        eps = 0
    return mu * 2**eps, mu, eps


def emulate_element(a, b, N, rounding, chunk):
    """Exact model of §3.2-§3.7 for one (i, j), alpha = 1, beta = 0.
    Uses an artificially small K-chunk to exercise the §3.5 recurrence."""
    c = constants(N)
    k = len(a)
    if rounding == RN and kappa(k) >= c["T"]:
        raise ValueError("RN rejected at plan time: kappa >= T")
    sig, Sa, ga = scale_row(a, N, rounding)
    tau, Sb, gb = scale_row(b, N, rounding)
    qa = [quantize(v, sig, rounding) for v in a]
    qb = [quantize(v, tau, rounding) for v in b]
    emax = c["eps_max"]
    W = []
    for p in c["moduli"]:
        tab = pow2_table(p, emax)
        ra, rb = [], []
        for (x, mu, eps) in qa + qb:
            assert abs(mu) <= 2**MANT and 0 <= eps <= emax, (mu, eps)
            r = smod((mu % p) * tab[eps], p)
            assert r == smod(x, p) and -128 <= r <= 127
            (ra if len(ra) < k else rb).append(r)
        Wl = None
        for c0 in range(0, k, chunk):
            acc = sum(x * y for x, y in zip(ra[c0:c0 + chunk], rb[c0:c0 + chunk]))
            assert abs(acc) <= 128 * 128 * chunk
            Wl = acc % p if Wl is None else (Wl + acc) % p
        W.append(Wl)
    z = crt_reconstruct(W, c)
    return {"sigma": sig, "tau": tau, "Sa": Sa, "Sb": Sb, "ga": ga, "gb": gb,
            "a_q": [x for x, _, _ in qa], "b_q": [x for x, _, _ in qb], "z": z,
            "D": float(Fraction(z) / Fraction(2)**(sig + tau)), "c": c}


# ---------------------------------------------------------------------------
# Certificates

CHECKS = []


def check(section):
    def deco(fn):
        CHECKS.append((section, fn))
        return fn
    return deco


class CertFail(Exception):
    pass


def need(cond, msg):
    if not cond:
        raise CertFail(msg)


@check("§2 moduli")
def cert_moduli():
    """greedy_moduli(256,20) equals the DESIGN table; pairwise coprime; all <= 256."""
    need(REAL_MODULI == DESIGN_MODULI, f"greedy {REAL_MODULI} != DESIGN {DESIGN_MODULI}")
    for i, p in enumerate(REAL_MODULI):
        need(2 <= p <= 256, f"p={p}")
        for q in REAL_MODULI[:i]:
            need(math.gcd(p, q) == 1, f"gcd({p},{q}) != 1")
    need(241 in REAL_MODULI, "241 must be present ([OZ2] erratum)")
    # greedy property: every skipped candidate shares a factor with an earlier pick
    for c in range(REAL_MODULI[-1], 257):
        if c not in REAL_MODULI:
            need(any(math.gcd(c, p) > 1 for p in REAL_MODULI if p > c), f"{c} skipped wrongly")
    return f"{len(REAL_MODULI)} moduli, pairwise coprime, greedy"


@check("§2 CRT identity")
def cert_crt_identity():
    """M_l*q_l = delta_lj (mod p_j) for all l, j; q_l in [1, p_l); M_l p_l = P."""
    for N in range(N_MIN, N_MAX + 1):
        c = constants(N)
        for l, (Ml, ql, pl) in enumerate(zip(c["M"], c["q"], c["moduli"])):
            need(1 <= ql < pl, f"N={N} q_{l}={ql}")
            need(Ml * pl == c["P"], "M_l p_l = P")
            need(Ml * (pl - 1) < c["P"], "M_l*y < P")   # DESIGN §3.6 annotation (follows from M_l p_l = P)
            for j, pj in enumerate(c["moduli"]):
                need((Ml * ql) % pj == (1 if j == l else 0), f"N={N} l={l} j={j}")
    return "N=2..20, all (l, j)"


@check("§2 P, H, T")
def cert_pht():
    """P even; H = floor((P-1)/2) = P/2 - 1; T = isqrt(H): T^2 <= H < (T+1)^2."""
    for N in range(N_MIN, N_MAX + 1):
        c = constants(N)
        P, H, T = c["P"], c["H"], c["T"]
        need(P % 2 == 0 and H == P // 2 - 1, f"N={N} parity")
        need(T * T <= H < (T + 1)**2, f"N={N} T")
    return "N=2..20"


@check("§2 L_w / limbs")
def cert_limbs():
    """2P <= 2^(32*L32) minimal; DESIGN's L_w (128 for N<=16, 160 for N<=20) holds and is tight at N=17."""
    rows = []
    for N in range(N_MIN, N_MAX + 1):
        c = constants(N)
        P, L = c["P"], c["L32"]
        need(2 * P <= 2**(32 * L), f"N={N} 2P fits")
        need(L == 1 or 2 * P > 2**(32 * (L - 1)), f"N={N} L32 minimal")
        need(2 * P <= 2**design_lw(N), f"N={N} DESIGN L_w={design_lw(N)} too small")
        rows.append(L)
    need(2 * constants(17)["P"] > 2**128, "128 bits must fail at N=17 (tightness)")
    need(2 * constants(16)["P"] <= 2**127, "N=16 also fits signed int128")
    return "L32 by N=2..20: " + "".join(str(x) for x in rows)


@check("§3.6 running-sum peak")
def cert_crt_peak():
    """Exact reachable peak of x + M_l*y (crt_peak_exact) is < 2P <= 2^Lw and needs all L32 limbs."""
    for N in range(N_MIN, N_MAX + 1):
        c = constants(N)
        P, pk = c["P"], c["crt_peak"]
        need(pk < 2 * P, f"N={N} peak >= 2P")
        need(pk <= 2**c["Lw"] - 1, f"N={N} peak exceeds Lw")
        need(pk >= 2**(c["Lw"] - LIMB), f"N={N} one limb fewer would do for the exact peak")
    # brute-force the reachable-peak formula on the scaled tables
    for res in (3, 4):
        for N in (2, 3, 4):
            ps = scaled_moduli(res, N)
            c = constants(N, ps)
            best = 0
            for z in range(c["P"]):
                tr = []
                crt_reconstruct([z % p for p in ps], c, tr)
                best = max(best, max(tr))
            need(best == c["crt_peak"], f"scaled peak {ps}: {best} != {c['crt_peak']}")
    return ("exact reachable peak < 2P <= 2^Lw for N=2..20, 2P - peak = "
            f"{min(2 * constants(N)['P'] - constants(N)['crt_peak'] for N in range(N_MIN, N_MAX + 1))}"
            " at the closest N; formula brute-forced on scaled tables")


@check("§3.6 CRT reconstruction")
def cert_crt_roundtrip():
    """crt_reconstruct(residues(z)) = z: exhaustive for N=2, boundaries+random for N<=20."""
    c = constants(2)
    for z in range(-c["H"] - 1, c["H"] + 1):
        need(crt_reconstruct([z % p for p in c["moduli"]], c) == z, f"N=2 z={z}")
    rng = random.Random(20261002)
    for N in range(N_MIN, N_MAX + 1):
        c = constants(N)
        H = c["H"]
        zs = [0, 1, -1, H, -H, H - 1, -H + 1, -H - 1] + [rng.randint(-H, H) for _ in range(300)]
        for z in zs:
            need(crt_reconstruct([z % p for p in c["moduli"]], c) == z, f"N={N} z={z}")
    return "N=2 exhaustive over [-P/2, P/2-1]; N=3..20 boundaries + 300 random"


@check("§2/§3.5 K_c, K_c'")
def cert_kc():
    """128^2 K_c <= 2^31-1 < 128^2 (K_c+1); K_c' = floor(K_c/64)*64 (v1.13 §4b: a multiple of
    K4's 64-wide K tile, so every full chunk starts and ends on a 64-byte phase; a multiple of
    16 too, the CUTLASS pointer rule) and maximal under that rule; the epilogue's acc + J W fits int32."""
    need(128 * 128 * K_C <= INT32_MAX < 128 * 128 * (K_C + 1), "K_c")
    need(K_C == INT32_MAX // (128 * 128), "K_c formula")
    need(K_C_PRIME % 16 == 0 and K_C_PRIME % K_CHUNK_ALIGN == 0 and K_C_PRIME <= K_C and
         K_C_PRIME == (K_C // K_CHUNK_ALIGN) * K_CHUNK_ALIGN, "K_c'")
    need(K_C - K_C_PRIME < K_CHUNK_ALIGN, "K_c' maximal")
    need(K_C_PRIME == 131008 == 2047 * 64, "K_c' value (DESIGN §2 table)")
    # the pinned extremes of the 256 GEMM's epilogue input (DESIGN §3.5, PROOFS L-epilogue)
    need(epilogue_range(256) == (-2129666048, 2146435327), "v range p=256 literal")
    for p in REAL_MODULI:
        lo, hi = epilogue_range(p)
        need(INT32_MIN <= lo and hi <= INT32_MAX, f"p={p} epilogue range [{lo},{hi}] not int32")
        # at full K_c the add-mod (acc + J W) would still fit
        lo2, hi2 = epilogue_range(p, K_C)
        need(INT32_MIN <= lo2 and hi2 <= INT32_MAX, f"p={p} at K_c")
    # the 256 GEMM is the binding one: one more step of K_c overflows int32
    need(128 * 128 * (K_C + 1) > INT32_MAX, "tight")
    # pin epilogue_range: closed forms, and extreme residue products by brute force
    need(epilogue_range(256) == (-128 * 127 * K_C_PRIME, 128 * 128 * K_C_PRIME + 255), "v range p=256")
    for p in REAL_MODULI:
        lo_r, hi_r = residue_range(p)
        prods = [x * y for x in range(lo_r, hi_r + 1) for y in (lo_r, hi_r, 0, 1, -1)]
        need(epilogue_range(p) == (min(prods) * K_C_PRIME, max(prods) * K_C_PRIME + (p - 1) * store_scale(p)),
             f"epilogue_range p={p} vs brute-force residue products")
        if p % 2:
            h = (p - 1) // 2
            need(epilogue_range(p) == (-h * h * K_C_PRIME, h * h * K_C_PRIME + (p - 1) * store_scale(p)), f"closed form p={p}")
    return f"K_c={K_C}, K_c'={K_C_PRIME}, max acc+JW = {max(epilogue_range(p)[1] for p in REAL_MODULI)}"


# v1.13 §4b boundary k list: around one, two and four K_c' (old and new), the measured long-k
# shapes (196608, 196624) and the one-chunk windows k_hat in (j K_c', j 131056].
K_BOUNDARY = [1, 16, 17, 64, 65, 131007, 131008, 131009, 131040, 131041, 131056, 131057,
              131071, 131072, 131073, 196608, 196624, 262016, 262017, 262112, 262113, 262144,
              262160, 262200, 392961, 393008, 393009, 393024, 393025, 393168, 524032, 524033]


def k_chunk_list(k_hat, chunk=K_C_PRIME):
    """§3.5 the K-chunks of a row: [(k0, kc)], k0 = c chunk, the last one ending at k_hat."""
    return [(k0, min(chunk, k_hat - k0)) for k0 in range(0, k_hat, chunk)]


def k4_row_phase(row_base, k_hat, k0, kc, tile=K_CHUNK_ALIGN):
    """v1.13 §4b: the byte phase (mod 64) of row r's main-loop K4 loads in the chunk
    [k0, k0 + kc). CUTLASS 2.x loads the chunk's residue tile (kc mod 64 elements) first, so
    every later 64-element load starts at row_base + k0 + (kc mod 64) + 64 t, i.e. at phase
    (row_base + chunk end) mod 64 with row_base = r k_hat (mod 64) for 256-aligned regions."""
    return (row_base + k0 + kc % tile) % tile


@check("v1.13 §4b K4 row phase")
def cert_row_phase():
    """With K_c' = 131008 every full K-chunk starts and ends on a multiple of 64, so the
    main-loop load phase of row r in chunk c, (r k_hat + e_c) mod 64 with e_c the chunk end,
    is r k_hat mod 64 in a full chunk and (r + 1) k_hat mod 64 in the last one (e_c = k_hat):
    the set of phases over the rows, hence the phase class, depends on k_hat alone. The old
    K_c' = 131056 shifted chunk c by 48 (c + 1) (the measured slow chunk 0 of k_hat = 196608).
    k_chunks gains one exactly in the windows k_hat in (j K_c', j 131056]; this holds while
    the windows are disjoint, j 48 < K_c' (j <= 2729, k_hat < ~3.58e8), which covers the
    checked list (j < 5); beyond that the counts can differ by more than one."""
    n = 0
    for k in K_BOUNDARY + list(range(1, 2000, 7)):
        kh = k_hat_of(k, K_ALIGN)                    # stage 1: the A = 16 rows (the windows)
        chunks = k_chunk_list(kh)
        need(len(chunks) == ceil_div(kh, K_C_PRIME) and sum(c[1] for c in chunks) == kh, f"k={k}")
        for ci, (k0, kc) in enumerate(chunks):
            need(k0 % 16 == 0 and kc % 16 == 0, f"k={k} chunk {ci}: CUTLASS 16-B rule")
            if ci < len(chunks) - 1:
                need(kc == K_C_PRIME and k0 % 64 == 0 and (k0 + kc) % 64 == 0, f"k={k} full chunk {ci}")
            end = kh if ci == len(chunks) - 1 else 0     # e_c mod 64: 0 for a full chunk
            for r in range(8):
                need(k4_row_phase(r * kh, kh, k0, kc) == (r * kh + end) % 64, f"k={k} chunk {ci} row {r}")
                n += 1
        old = k_chunk_list(kh, 131056)
        if len(old) > 1:   # the old chunk length shifts chunk 0's phase by 48 (not by k_hat)
            need(k4_row_phase(0, kh, *old[0]) == 48, f"k={k}: old chunk 0 phase")
        win = any(j * K_C_PRIME < kh <= j * 131056 for j in range(1, 5))
        need((len(chunks) == len(old) + 1) == win and len(chunks) - len(old) in (0, 1), f"k={k} window")
    # the measured long-k case (k4align measurements): 196608 = 3 * 2^16, two chunks
    need(k4_row_phase(0, 196608, *k_chunk_list(196608, 131056)[0]) == 48 and
         k4_row_phase(0, 196608, *k_chunk_list(196608, 131056)[1]) == 0, "196608 old phases")
    need([k4_row_phase(0, 196608, *c) for c in k_chunk_list(196608)] == [0, 0], "196608 new phases")
    return f"{len(K_BOUNDARY)} boundary k + 286 small k, {n} (row, chunk) phases = (r k_hat + e_c) mod 64, e_c = 0 or k_hat"


def k4_load_addresses(row_start, k0, kc, tile=K_CHUNK_ALIGN):
    """v1.13 §4b: the absolute start addresses of K4's K-tile loads of one row (row_start = its
    absolute address: a 256-aligned region / pack base plus the row index times the row
    stride) in the K-chunk [k0, k0 + kc), in CUTLASS 2.x's order
    (predicated_tile_access_iterator.h:204-213, 514-523): the residue tile of
    R = ((kc - 1) mod T) + 1 elements first, at row_start + k0, then the full tiles at
    row_start + k0 + R + T i, i = 0 .. (kc - R)/T - 1. ceil(kc / T) loads in all."""
    R = (kc - 1) % tile + 1
    return [row_start + k0] + [row_start + k0 + R + tile * i for i in range((kc - R) // tile)]


def _k4_row_starts(base, kh, rows):
    """Absolute row starts of a K4 operand: base (256-aligned) + R k_hat for the row indices R
    the launches form (z0 plane offsets, j0 y-part offsets, rows in a block: all R k_hat)."""
    return [base + R * kh for R in rows]


def _k4_all_aligned(kh, extent, chunk, bases, rows, T):
    """Every K4 load address of every row and chunk (CUTLASS order) is a multiple of T; the
    K extent `extent` is chunked by `chunk` (§3.5), the rows are kh apart."""
    for k0, kc in k_chunk_list(extent, chunk):
        for s in _k4_row_starts(0, kh, rows):
            for base in bases:
                if any(a % T for a in k4_load_addresses(base + s, k0, kc, T)):
                    return False
    return True


def k4_add_chunk_keys(k_hat, chunk=K_C_PRIME):
    """The number of distinct add-mod chunk lengths of a K4 plan (src/host/k4_launches.hpp
    k4_counts): chunks 1.. are add-mod launches; the full length counts if there are >= 3
    chunks, the last one if there are >= 2 chunks and it is not itself a full chunk of a
    >= 3-chunk plan (then the two keys merge). add_shapes = this times the z and n-part
    size counts (independent of A)."""
    nch = ceil_div(k_hat, chunk)
    last = k_hat - (nch - 1) * chunk
    return (nch >= 3) + (nch >= 2 and not (nch >= 3 and last == chunk))


K4_TUNE_MAX_BYTES = 256 << 20        # src/host/k4_config.hpp kK4TuneMaxBytes


def k4_tune_bytes(m, n, k_hat, b, g):
    """src/host/k4_config.cpp k4_tune_bytes for an emulating plan: align(g b m k_hat) +
    align(g b n_hat k_hat) + align(g b m n_hat), 0 (tuning off) when a region or the sum
    exceeds K4_TUNE_MAX_BYTES."""
    nh, total = align_up(n, N_ALIGN), 0
    for x in (m * k_hat, nh * k_hat, m * nh):
        r = g * b * x
        if r > K4_TUNE_MAX_BYTES:
            return 0
        total += align_up(r, REGION_ALIGN)
    return total if total <= K4_TUNE_MAX_BYTES else 0


@check("v1.13 §4b stage 2 K alignment")
def cert_k_align():
    """Stage 2 (designed): k_hat = ceil(k)_A, A = AUTO(k) = 64 iff k > K_PAD64_MIN = 96, is the
    row stride and the GEMM K extent of every residue row (RA, RB, packs). With K_c' = 131008
    and 256-aligned region / pack bases, EVERY K4 load address in CUTLASS's residue-first
    order is 64-aligned for A = 64 (and 16-aligned for A = 16: the correctness rule). Each
    alternative fails: the stride padded but the extent not (stride-only), K_c' = 131040,
    A = 32, a 16-aligned base. A changes no launch count: k_chunks, the K4 main-loop
    iterations per chunk, the KF / KL decisions and KL's tile and chunk count are the same for
    A = 16 and 64. Footprint deltas are exact (delta = ceil(k)_64 - ceil(k)_16 per row).
    Two plan-level differences are NOT launch counts (review 2026-10-05, must-fix 8): the
    add-mod shape keys merge for A = 64 exactly when ceil(k)_64 = n K_c' (n >= 3) and
    ceil(k)_16 < ceil(k)_64 (one fewer add key: plan host bytes and add_shapes differ;
    e.g. k = 393008), and k4_tune_bytes can cross its 256 MiB cap (tuning off for A = 64)."""
    need(K_ALIGN_PAD == K_CHUNK_ALIGN == 64 and K_PAD64_MIN == 96, "stage-2 constants")
    need(PACK_FORMATS == {1: 16, 2: 64}, "pack formats")
    need(all(k_align_auto(k) == 16 for k in range(0, 97)) and
         all(k_align_auto(k) == 64 for k in range(97, 5000)), "AUTO threshold")
    need(k_align_of(10**6, "A16") == 16 and k_align_of(5, 64) == 64 and k_align_of(5, "AUTO") == 16,
         "policies")
    bases = [0, 256, 768, 4096 + 256]                   # 256-aligned region / pack bases
    rows = list(range(9)) + [17, 33, 65535 * 256, 65535 * 256 + 3]   # incl. z0 m, j0 = q YLen
    ks = sorted(set(K_BOUNDARY + list(range(1, 1100, 3)) +
                    [96, 97, 112, 113, 128, 129, 144, 145, 4080, 4096, 4097]))
    n = 0
    for k in ks:
        for A in (16, 64):
            kh = k_hat_of(k, A)
            need(_k4_all_aligned(kh, kh, K_C_PRIME, bases, rows, 16), f"k={k} A={A}: 16-B rule")
            if A == 64:
                need(_k4_all_aligned(kh, kh, K_C_PRIME, bases, rows, 64), f"k={k}: 64-B rule")
            n += 1
        k16, k64 = k_hat_of(k, 16), k_hat_of(k, 64)
        # launch structure independent of A (K_c' and every KL tile tk >= 64 are multiples of 64)
        c16, c64 = k_chunk_list(k16), k_chunk_list(k64)
        need(len(c16) == len(c64) == ceil_div(k, K_C_PRIME), f"k={k}: k_chunks")
        need([ceil_div(kc, 64) for _, kc in c16] == [ceil_div(kc, 64) for _, kc in c64],
             f"k={k}: K4 main-loop iterations per chunk")
        need((k16 <= 1024) == (k64 <= 1024) == (k <= 1024), f"k={k}: KF / KL choice")
        for kh in (k16, k64):
            tk = 64
            while tk < 4096 and tk < kh:
                tk *= 2
            if kh == k16:
                tk16, nc16 = tk, ceil_div(kh, tk)
            else:
                need(tk == tk16 and ceil_div(kh, tk) == nc16, f"k={k}: KL tile")
        if k > 64:                                       # KF tile tk = pow2 >= k_hat (>= 16)
            need(1 << (k16 - 1).bit_length() == 1 << (k64 - 1).bit_length(), f"k={k}: KF tile")
    # each alternative misaligns some main-loop load (k > 96, so these are AUTO = 64 plans)
    def any_bad(f):
        return any(not f(k) for k in range(97, 1200))
    need(any_bad(lambda k: _k4_all_aligned(k_hat_of(k, 64), k_hat_of(k, 16), K_C_PRIME, bases,
                                           rows, 64)), "stride-only must fail")
    need(not _k4_all_aligned(k_hat_of(196608, 64), k_hat_of(196608, 64), 131040, bases, rows, 64),
         "K_c' = 131040 must fail")
    need(not _k4_all_aligned(k_hat_of(196608, 64), k_hat_of(196608, 64), 131056, bases, rows, 64),
         "K_c' = 131056 must fail")
    need(any_bad(lambda k: _k4_all_aligned(k_hat_of(k, 32), k_hat_of(k, 32), K_C_PRIME, bases,
                                           rows, 64)), "A = 32 must fail")
    need(not _k4_all_aligned(k_hat_of(1000, 64), k_hat_of(1000, 64), K_C_PRIME, [16], rows, 64),
         "16-aligned base must fail")
    need(any_bad(lambda k: _k4_all_aligned(k_hat_of(k, 16), k_hat_of(k, 16), K_C_PRIME, bases,
                                           rows, 64)), "A = 16 is misaligned (witness)")
    # footprints: per residue row the bytes grow by delta = ceil(k)_64 - ceil(k)_16 in {0..48}
    worst = (Fraction(0), None)
    for k in range(97, 20000):
        d = k_hat_of(k, 64) - k_hat_of(k, 16)
        need(d in (0, 16, 32, 48) and d == (-k_hat_of(k, 16)) % 64, f"k={k}: delta")
        worst = max(worst, (Fraction(d, k_hat_of(k, 16)), k))
    need(worst[0] == Fraction(1, 3) and k_hat_of(worst[1], 16) == 144, "max relative overhead")
    need(max(Fraction(k_hat_of(k, 64) - k_hat_of(k, 16), k_hat_of(k, 16))
             for k in range(1025, 20000)) == Fraction(48, 1040), "overhead k > 1024")
    for (m, nn, k, b, N, g) in ((17, 33, 200, 3, 9, 2), (1000, 3, 1000, 2, 20, 7), (5, 1, 97, 1, 2, 1)):
        d, nh = k_hat_of(k, 64) - k_hat_of(k, 16), align_up(nn, 16)
        r16 = {x[0]: x[2] - x[1] for x in region_offsets(m, nn, k, b, N, g, k_align=16)}
        r64 = {x[0]: x[2] - x[1] for x in region_offsets(m, nn, k, b, N, g, k_align=64)}
        need(r64["RA"] - r16["RA"] == g * b * m * d and r64["RB"] - r16["RB"] == g * b * nh * d and
             all(r64[x] == r16[x] for x in r16 if x not in ("RA", "RB")), f"ws delta {m, nn, k}")
        for r in (1, 15, 16, 17):
            p16 = {x[0]: x[2] for x in pack_layout(b, r, k, N, PACK_FORMAT_A16)[0]}
            p64 = {x[0]: x[2] for x in pack_layout(b, r, k, N, PACK_FORMAT_A64)[0]}
            need(p64["res"] - p16["res"] == (N * b * r + align_up(r, 16) - r) * d and
                 p64["sig"] == p16["sig"] and p64["flag"] == p16["flag"], f"pack delta {r, k}")
    # add-mod shape keys: they differ exactly when ceil(k)_64 is n >= 3 full chunks and
    # ceil(k)_16 is below it (the last A = 64 chunk is full: its key merges with the full one)
    n_key = 0
    kk = sorted(set(ks + [j * K_C_PRIME - d for j in range(1, 6) for d in range(0, 80)]))
    for k in kk:
        a16, a64 = k4_add_chunk_keys(k_hat_of(k, 16)), k4_add_chunk_keys(k_hat_of(k, 64))
        k64 = k_hat_of(k, 64)
        merge = k64 % K_C_PRIME == 0 and k64 // K_C_PRIME >= 3 and k_hat_of(k, 16) < k64
        need(a16 - a64 == (1 if merge else 0), f"k={k}: add keys {a16} / {a64}")
        n_key += merge
    need(k4_add_chunk_keys(k_hat_of(393008, 16)) == 2 and k4_add_chunk_keys(k_hat_of(393008, 64)) == 1
         and k4_add_chunk_keys(k_hat_of(393009, 16)) == k4_add_chunk_keys(k_hat_of(393009, 64)) == 1
         and k4_add_chunk_keys(k_hat_of(262016, 16)) == k4_add_chunk_keys(k_hat_of(262016, 64)) == 1,
         "add-key examples 393008 (merge), 393009 / 262016 (none)")
    # k4_tune's 256 MiB cap: (m, n, k, b, g) = (2000000, 1, 97, 1, 1) tunes at A = 16 only
    t16, t64 = (k4_tune_bytes(2000000, 1, k_hat_of(97, A), 1, 1) for A in (16, 64))
    need(t16 == 224000000 + 1792 + 32000000 and t64 == 0, f"tune cap {t16} / {t64}")
    return (f"{len(ks)} k x A in {{16, 64}}: {n} layouts, every CUTLASS load 16-B (A16) / 64-B "
            f"(A64) aligned; stride-only, K_c' 131040 / 131056, A = 32, base 16 each misaligned; "
            f"launches independent of A; max overhead 1/3 at k_hat16 = 144; {n_key} k with one "
            f"fewer add key at A = 64 (e.g. 393008); tune cap crossed at (2e6, 1, 97)")


@check("§3.5 epilogue: the stored byte v 2^-32 mod p in 32-bit words")
def cert_pair_epilogue():
    """The conditions of pair_const's proof for every odd modulus over the whole reachable range (add-mod included), the
    bit-exact model at every extreme, around 0 and at random, and add-mod: from a stored byte w the next one,
    pair_stored(acc + J w), is (acc 2^-32 + w) mod p. p = 256 is the mask, and 2^32 = 1 (mod 255), so the bytes of the
    moduli 256 and 255 are v mod p themselves (§6j's decode reads them). A constant off by one breaks the model."""
    rng = random.Random(7)
    need(store_scale(256) == 1 and store_scale(255) == 1, "the stored bytes of 256 and 255 are plain residues")
    caught = 0
    for p in REAL_MODULI:
        k, (lo, hi) = pair_const(p), epilogue_range(p)
        J = store_scale(p)
        inv = pow(J, -1, p)
        need(0 < J < 256 and J * inv % p == 1, f"J p={p}")
        samples = {lo, lo + 1, hi, hi - 1, 0, -1, 1, p - 1, p, -p} | {rng.randint(lo, hi) for _ in range(2000)}
        for base in (lo, hi, 0):                 # around multiples of p near the extremes
            samples |= {(base // p + d) * p + r for d in (-1, 0, 1) for r in (-1, 0, p - 1)}
        samples = sorted(v for v in samples if lo <= v <= hi)
        if p != 256:
            c, B = 256 - p, k["beta"] * p
            need(p % 2 == 1 and 128 < p < 256, f"p={p}")
            need(k["g"] * p % 2**32 == 2**32 - 1 and k["negc"] == 2**32 - c and k["j"] == J, f"constants p={p}")
            need(0 <= B - hi and B - lo + 255 * c * 2**16 < 2**32, f"n = B - v leaves its window, p={p}")
            for key in ("g", "beta", "negc"):
                for d in (-1, 1):
                    if key == "beta":            # beta may move inside its window: leave the window instead
                        d *= 2**24
                    m = dict(k, **{key: (k[key] + d) % 2**32})
                    caught += any(pair_stored(v, p, m) != v * inv % p for v in samples)
        for v in samples:
            need(pair_stored(v, p, k) == v * inv % p, f"p={p} v={v}")
        acc_hi = hi - (p - 1) * J
        for w in range(p):
            for acc in (lo, acc_hi, 0, rng.randint(lo, acc_hi)):
                need(pair_stored(acc + J * w, p, k) == (acc * inv + w) % p, f"add-mod p={p} acc={acc} w={w}")
    need(caught == 6 * 19, f"only {caught} of {6 * 19} wrong constants noticed")
    return f"19 odd moduli, windows hold; samples and add-mod exact; {caught} wrong constants caught"


@check("§3.6 y=(qs W) mod p from the stored byte, by ceil(2^64/p)")
def cert_crt_y_reduction():
    """The §3.6 step y = (qs_l W_l) mod p_l on the stored byte W_l = v 2^-32 mod p_l is (q_l v) mod p_l for every v (all p_l
    residues), with n = qs_l W_l < 2^16; and umulhi64(m, n) = n div p, m = ceil(2^64/p), for EVERY n in [0, 2^16) and every
    p != 256 (exhaustive; p = 256 uses n & 255). Also implied by the condition n * (m p - 2^64) < 2^64, re-checked here."""
    for N in range(N_MIN, N_MAX + 1):
        c = constants(N)
        for p, q, qs in zip(c["moduli"], c["q"], c["qs"]):
            need(1 <= qs < p and (p - 1) * qs < 2**16, f"qs W >= 2^16 for N={N} p={p}")
            inv = pow(store_scale(p), -1, p)
            need(all(qs * (v * inv % p) % p == q * v % p for v in range(p)), f"stored byte, N={N} p={p}")
    for p in REAL_MODULI:
        if p == 256:
            need(all((n & 255) == n % p for n in range(2**16)), "mask 256")
            continue
        m = mulhi_magic(p)
        need((2**16 - 1) * (m * p - 2**MULHI_BITS) < 2**MULHI_BITS, f"condition p={p}")
        for n in range(2**16):
            q = (m * n) >> MULHI_BITS
            if q != n // p or n - p * q != n % p:
                raise CertFail(f"p={p} n={n}")
    return "exhaustive over n in [0, 2^16) for all 20 moduli (19 umulhi64 + mask for 256)"


F64_LIMB_BITS = 40                   # issue 21: the CRT sums in binary64 limbs (spec/crt_f64.py)
F64_MAX_J = 4                        # limbs of K_l and P at N = kNMax (156 bits <= 4 * 40)
F64_W_MAX = 255                      # W_l < p_l <= 256


def f64_crt_constants(N):
    """Per N: J limbs of 40 bits for K_l = qs_l M_l (< P) and for P, and Pinv = fl(1 / P) as the exact double, for the CRT of spec/crt_f64.py."""
    c = constants(N)
    P = c["P"]
    J = -(-P.bit_length() // F64_LIMB_BITS)
    mask = (1 << F64_LIMB_BITS) - 1

    def limbs(x):
        out = [(x >> (F64_LIMB_BITS * j)) & mask for j in range(J)]
        need(x >> (F64_LIMB_BITS * J) == 0, "limbs cover the value")
        return out
    K = [ql * Ml for ql, Ml in zip(c["qs"], c["M"])]
    return {"J": J, "k": [limbs(x) for x in K], "Pj": limbs(P), "Pinv": 1.0 / P, "P": P, "K": K, "thr": f64_ro_threshold(N, J, P)}


def f64_ro_quotient_error(N, J, P):
    """delta_N (exact rational) of spec/crt_f64_ro.py lemma 3: |fl(S) Pinv - S / P| <= tmax ((1 + 2^-53)^(J - 1) (1 + |Pinv P - 1|) - 1)."""
    from fractions import Fraction
    u = Fraction(1, 1 << 53)
    eta = abs(Fraction(1.0 / P) * P - 1)
    return N * F64_W_MAX * ((1 + u) ** (J - 1) * (1 + eta) - 1)


def f64_ro_top_merge_exact(N, J, P):
    """spec/crt_f64_ro.py lemma 6 (J = 4): r'_3 + r'_2 is a multiple of 2^(2w) of magnitude below 2^(53 + 2w), so a double and the add is exact."""
    from fractions import Fraction
    w = F64_LIMB_BITS
    bound = Fraction(P, 2) + f64_ro_quotient_error(N, J, P) * P + ((1 << 53) - 1) * ((1 << w) + 1)
    return bound < (1 << (53 + 2 * w))


def f64_ro_threshold(N, J, P):
    """Issue 21 K5 exact FP64 finish (spec/crt_f64_ro.py): the fallback threshold RD(P/2 - 2^-38 P) on |z~|, or 0.0 for the N the finish does not cover
    (J = 4 without an exact top merge: N >= 18; those keep the integer finish). Any double <= RN(P/2) is sound (lemma 5)."""
    from fractions import Fraction
    if J > 4 or (J == 4 and not f64_ro_top_merge_exact(N, J, P)):
        return 0.0
    x = Fraction(P, 2) - Fraction(P, 1 << 38)
    f = float(x)
    return f if Fraction(f) <= x else math.nextafter(f, 0.0)


@check("§3.6 CRT sums in binary64 limbs are exact (issue 21)")
def cert_crt_f64():
    """The limb sums s_j = sum_l W_l k_lj are integers below 2^53 whatever the order of the fma chain (all terms nonnegative), t P_j < 2^53 for every quotient
    t <= N * 255, the quotient estimate error N * 255 * (J + 1) 2^-52 is below the 2^-37 the downward bias 2^-30 absorbs, and the limbs reproduce K_l and P
    (K_l W_l and M_l ((qs_l W_l) mod p_l) differ by a multiple of P). The algorithm itself is tested against oracle.crt (spec/test_crt_f64.py)."""
    for N in range(N_MIN, N_MAX + 1):
        f = f64_crt_constants(N)
        c = constants(N)
        J, tmax = f["J"], N * F64_W_MAX
        need(J <= F64_MAX_J, f"N={N} J={J}")
        for j in range(J):
            smax = sum(F64_W_MAX * f["k"][l][j] for l in range(N))
            need(smax < 2**53, f"N={N} limb {j} sum")
            need((tmax + 1) * f["Pj"][j] < 2**53, f"N={N} t P_{j}")
            need(smax + f["Pj"][j] < 2**53, f"N={N} limb {j}: t = -1 (s_j + P_j) stays exact")
        need(tmax * (J + 1) * 2.0**-52 < 2.0**-37, f"N={N} quotient estimate")
        need(c["P"] + (c["P"] >> 29) + 1 < 2**(F64_LIMB_BITS * J), f"N={N} R < P (1 + 2^-29) fits the {J} limbs (no carry out of the top one)")
        need(c["P"] + (c["P"] >> 29) + 1 < 2**(LIMB * c["L32"]), f"N={N} R < P (1 + 2^-29) fits the {c['L32']} words of the CRT accumulator")
        for l, (Kl, Ml, ql, pl) in enumerate(zip(f["K"], c["M"], c["qs"], c["moduli"])):
            need(0 < Kl < c["P"] and sum(f["k"][l][j] << (F64_LIMB_BITS * j) for j in range(J)) == Kl, f"N={N} l={l} K")
            for W in (1, pl - 1):
                need((Kl * W - Ml * ((ql * W) % pl)) % c["P"] == 0, f"N={N} l={l} W={W} congruence")
        need(sum(f["Pj"][j] << (F64_LIMB_BITS * j) for j in range(J)) == c["P"], f"N={N} P limbs")
    return f"N={N_MIN}..{N_MAX}: {F64_LIMB_BITS}-bit limbs, J <= {F64_MAX_J}, sums < 2^53, quotient error < 2^-37"


@check("§3.6 K5 exact FP64 finish: coverage, quotient error and threshold (issue 21, spec/crt_f64_ro.py)")
def cert_crt_f64_ro():
    """The preconditions spec/crt_f64_ro.py's lemmas take from the plan-time constants (the algorithm is tested bit for bit by spec/test_crt_f64_ro.py):
    the centred quotient error delta_N < 2^-39 (lemma 3: t is within one of t*, and r'_j stays exact by cert_crt_f64's bounds, 0 <= t <= tmax);
    for J = 4 the top merge is exact (lemma 6); the threshold is a positive double <= RN(P/2) (lemma 5); covered exactly for N <= 17."""
    from fractions import Fraction
    covered = []
    for N in range(N_MIN, N_MAX + 1):
        f = f64_crt_constants(N)
        J, P, thr = f["J"], f["P"], f["thr"]
        if thr == 0.0:
            need(J == 4 and not f64_ro_top_merge_exact(N, J, P), f"N={N}: uncovered only for a four-term sum")
            continue
        covered.append(N)
        need(f64_ro_quotient_error(N, J, P) < Fraction(1, 1 << 39), f"N={N} delta_N < 2^-39")
        need(0.0 < thr <= float(P // 2) and Fraction(thr) <= Fraction(P, 2) - Fraction(P, 1 << 38), f"N={N} threshold")
        need(Fraction(thr) >= Fraction(P, 2) * (1 - Fraction(1, 1 << 36)), f"N={N} threshold not far below P/2 (fallback rate)")
    need(covered == list(range(N_MIN, 18)), f"covered N {covered}")
    return f"N={N_MIN}..17 covered (N=18..20 keep the integer finish), delta_N < 2^-39, thr = RD(P/2 - 2^-38 P)"


# ---------------------------------------------------------------------------
# §6j (v1.26): imd_contract_to_pack, a product's residues W written as a reader's pack.
# K6 recovers each element's integer X from z = sum_l w_l W_l mod 2^64 and decides the row's
# shift by an interval test (PROOFS L8, R7). spec/to_pack.py is the bit-exact model.

TO_PACK_N_MAX = 8                    # §6j: P < 2^64 up to N = 8, so X fits a signed 64-bit word
TO_PACK_K_MAX = 2**24                # §6j: the longest reader row (ROW_LENGTH above it)
TO_PACK_ETA = Fraction(1, 2**35)     # §6j: the interval test's relative slack eta
TO_PACK_DEPTH_MAX = 2**16 + 64       # §6j: depth of K6's binary64 sum of squares (k / threads + log2 threads)
TO_PACK_DCAP = 400                   # §6j: d = min(E - E_r, 400) in pass 1
TO_PACK_E_LO, TO_PACK_E_HI = -960, 1022   # §6j: K6 only if every E = sigma + tau lies here
TO_PACK_S_MIN_EXP = -700             # §6j: pass 1 decides only if its sum s > 2^-700
TO_PACK_T_CLAMP = 100                # §6j: t = sigma' - E clamped to [-100, 100] in pass 2
TO_PACK_J_LO = -2                    # §6j: the decode's window of j is [-2, 252] (j' = j + 2 in [0, 255))


def to_pack_constants(N):
    """§6j per N (2..8), on the stored bytes W_l: w_l = round(2^64 qs_l / p_l), e_l = w_l - 2^64 qs_l / p_l (exact), B = the largest
    |sum_l e_l W_l| over 0 <= W_l < p_l (PROOFS L8a), the no-wrap margin 2^63 - 2^64 T^2 / P, and D = ceil(B P / 2^64),
    the largest |X - X0| (R7)."""
    if not (N_MIN <= N <= TO_PACK_N_MAX):
        raise ValueError(f"N={N}: imd_contract_to_pack serves N = {N_MIN}..{TO_PACK_N_MAX}")
    c = constants(N)
    P, T, ps = c["P"], c["T"], c["moduli"]
    w = [(2 * (q << 64) + p) // (2 * p) for q, p in zip(c["qs"], ps)]       # round half up; no tie occurs (p odd or 256)
    e = [Fraction(wl) - Fraction(q << 64, p) for wl, q, p in zip(w, c["qs"], ps)]
    up = sum((el * (p - 1) for el, p in zip(e, ps) if el > 0), Fraction(0))
    dn = sum((-el * (p - 1) for el, p in zip(e, ps) if el < 0), Fraction(0))
    B = max(up, dn)
    BP = B * P / 2**64
    return {"N": N, "P": P, "T": T, "moduli": ps, "qs": c["qs"], "M": c["M"], "w": w, "e": e, "B": B,
            "margin": Fraction(2**63) - Fraction(T * T << 64, P), "D": -((-BP.numerator) // BP.denominator)}


TO_PACK_SMALL_N_MAX = 6              # §6j "Small N": K6S (X exact in one double) for N <= 6
TO_PACK_SMALL_ETA = Fraction(1, 2**34)     # its relative slack around s
TO_PACK_SMALL_F_MAX = 250            # f = sigma' - E_r it decides
TO_PACK_SMALL_DCAP32 = 40            # its 32-bit scale pass: d = min(E - E_r, 40)


def to_pack_small_b32(N):
    """§6j "Small N", the 32-bit scale pass (L8g): B32 = max over the sign of sum_l |w32_l p_l - 2^32 qs_l|, w32_l =
    round(2^32 qs_l / p_l), qs_l of the stored byte (§3.5): at least the error of z32 against 2^32 X / P."""
    c = constants(N)
    e = [(2 * (q << 32) + p) // (2 * p) * p - (q << 32) for q, p in zip(c["qs"], c["moduli"])]
    return max(sum(x for x in e if x > 0), sum(-x for x in e if x < 0))


def to_pack_small_constants(N):
    """§6j "Small N" (N = 2..6): the fraction bits F of z (32 for N <= 4, 52 for N = 5, 64 for N = 6),
    w_l = round(2^F qs_l / p_l), and lo <= z P / 2^F - X <= hi, the exact range of its error in X's units over all residues."""
    if not (N_MIN <= N <= TO_PACK_SMALL_N_MAX):
        raise ValueError(f"N={N}: K6S's X is exact in one double for N = {N_MIN}..{TO_PACK_SMALL_N_MAX}")
    c = constants(N)
    F = 32 if N <= 4 else 52 if N == 5 else 64
    w = [(2 * (q << F) + p) // (2 * p) for q, p in zip(c["qs"], c["moduli"])]
    e = [(Fraction(wl) - Fraction(q << F, p)) * (p - 1) for wl, q, p in zip(w, c["qs"], c["moduli"])]
    s = Fraction(c["P"], 2**F)
    return {"N": N, "P": c["P"], "T": c["T"], "moduli": c["moduli"], "F": F, "w": w,
            "lo": s * sum(x for x in e if x < 0), "hi": s * sum(x for x in e if x > 0)}


def to_pack_small_decode(W, tc):
    """R9: X from the stored bytes, as K6S computes it (N <= 4 in 32-bit words; N = 5, 6 through one fma, here exactly)."""
    N, P, F = tc["N"], tc["P"], tc["F"]
    z = sum(wl * x for wl, x in zip(tc["w"], W))
    if N <= 4:
        z &= 2**32 - 1
        x0 = ((z * P) >> 32) - (P if z >> 31 else 0)
        d = (W[0] - x0) & 255
        return x0 + (d - 256 if d > 127 else d)
    f = 1 + Fraction(((z + 2**(F - 1)) & (2**F - 1)) >> (F - 52), 2**52)   # a binary64 number in [1, 2)
    y = f * P + (Fraction(3 * 2**51) - Fraction(3 * P, 2))                  # rounded once, in [2^52, 2^53): to an integer
    r = y.numerator // y.denominator
    t = y - r
    return r + (t > Fraction(1, 2) or (t == Fraction(1, 2) and r & 1)) - 3 * 2**51


@check("§6j small N: exact X, two-instruction residues, the one-sum interval (PROOFS R9, L8f; spec/to_pack.py)")
def cert_to_pack_small():
    """For N = 2..6. X (R9): the sum z does not wrap (2^F T^2 / P plus its error < 2^(F-1)). N <= 4: X - floor(z P / 2^F)
    lies in [-127, 127], so W_0 = X mod 256 gives it. N = 5, 6: the error of f P, truncation to 52 bits included, is below
    1/2, the fma's addend 1.5 2^52 - 1.5 P is an integer (exact), and its result lies in [2^52, 2^53), so it rounds to
    1.5 2^52 + X. The decode is checked on 3000 random X, the extremes, and 0. Residues: T |m p - 2^32| < 2^31 for
    m = round(2^32 / p), l >= 1, so floor((a' m + 2^31) / 2^32) = RN(a' / p) (p odd: a' / p is at least 1 / (2p) from a tie).
    Interval (L8f): eta = 2^-34 covers the sum's roundings at depth 2^16 + 64, the rounding of S (k 2^-60), the clamped
    elements (2^-38 of the norm) and the divisions; 2^-37 does not. f <= 250 keeps a clamped element's a' at 0.
    The 32-bit pass (L8g): ||z32| - 2^32 |X| / P| <= B32 on the extremes (where z32 wraps at N = 6) and random X, and its
    eta covers its roundings for every k <= 2^24. N = 7: T |m p - 2^32| >= 2^31, refused."""
    rng, out = random.Random(8), []
    for N in range(N_MIN, TO_PACK_SMALL_N_MAX + 1):
        tc = to_pack_small_constants(N)
        P, T, F, ps = tc["P"], tc["T"], tc["F"], tc["moduli"]
        err = max(-tc["lo"], tc["hi"])
        need(T * T + err < Fraction(P, 2) - 1, f"N={N}: z wraps")
        need(P < 2**48 and T < 2**24 and 2 * T > 180, f"N={N}: sizes")
        if N <= 4:
            need(P < 2**32 and T * T + err + 1 < 2**31, f"N={N}: 32-bit words")
            # X - floor(X + eps), eps in [lo, hi]
            need(-math.floor(tc["lo"]) <= 127 and math.floor(tc["hi"]) <= 127, f"N={N}: |X - X0| <= 127")
            out.append(f"N={N} |X - X0| <= {max(-math.floor(tc['lo']), math.floor(tc['hi']))}")
        else:
            trunc = Fraction(P, 2**52) if F > 52 else 0
            need(max(trunc - tc["lo"], tc["hi"]) < Fraction(1, 2), f"N={N}: X rounds wrongly")
            need(3 * P % 2 == 0 and 2 * (T * T + 1) < 2**51 and 3 * 2**51 - 3 * P // 2 > 0, f"N={N}: fma exact range")
            need(float(3 * 2**51 - 3 * P // 2) == 3 * 2**51 - 3 * P // 2 and float(P) == P, f"N={N}: constants exact")
            out.append(f"N={N} error {float(max(trunc - tc['lo'], tc['hi'])):.3f} < 1/2")
        for X in [0, 1, -1, T * T, -T * T, T * T - 1, 1 - T * T] + [rng.randint(-T * T, T * T) for _ in range(3000)]:
            need(to_pack_small_decode(stored_bytes(X, ps), tc) == X, f"N={N}: decode at {X}")
    T6, T7 = constants(6)["T"], constants(7)["T"]
    ms = [((2**33 // p) + 1) >> 1 for p in REAL_MODULI[:7]]
    for p, m in list(zip(REAL_MODULI, ms))[1:6]:
        need(p % 2 == 1 and T6 * abs(m * p - 2**32) < 2**31, f"p={p}: the residue multiply")
        for a in [0, 1, -1, T6, -T6] + [p * rng.randint(-(T6 // p), T6 // p) + s * (p // 2) + t for s in (1, -1) for t in (0, 1, -1)
                                        for _ in range(200)]:
            if abs(a) <= T6:
                u = a - p * ((a * m + 2**31) >> 32)
                need(-(p // 2) <= u <= p // 2, f"p={p}: SMod at {a}")
    need(any(T7 * abs(m * p - 2**32) >= 2**31 for p, m in list(zip(REAL_MODULI, ms))[1:7]), "N = 7 fits the residue multiply")

    def slack(eta):
        n, ck, cl = TO_PACK_DEPTH_MAX + 1, Fraction(TO_PACK_K_MAX, 2**60), Fraction(1, 2**38)
        a = 1 / _gamma_dn(n)
        up = (1 + eta) * _gamma_dn(1) - _gamma_up(2) * (1 + ck) * (a + 2 * cl * a + cl * cl)
        dn = _gamma_dn(2) * (_gamma_dn(n) - 2 * cl) - (1 - eta) * _gamma_up(1)
        return up, dn
    need(min(slack(TO_PACK_SMALL_ETA)) > 0 and min(slack(Fraction(1, 2**37))) <= 0, "eta = 2^-34, and 2^-37 fails")
    fm = TO_PACK_SMALL_F_MAX
    need(48 + fm - TO_PACK_DCAP < -1 and 48 + 12 - TO_PACK_DCAP <= -38 - (fm + 1) + (6 - 1), "clamped elements")
    need(-2 * TO_PACK_DCAP >= -1000 and 2 * 48 + 24 < 1023, "v^2 normal, s finite")
    u32 = Fraction(1, 2**24)
    for k in (1, 1024, 1025, 94080, 2**20, TO_PACK_K_MAX):    # L8g: sqrt of the binary32 error, squared to stay rational
        n = 4 * -(-k // 1024) + 3
        eta = (n + 13) * u32
        rest = 1 + Fraction(1, 2**30)                          # binary64 roundings, k 2^-60, 2^-85: far below 2^-30
        need((1 - eta)**2 * rest <= (1 - n * u32) / rest and (1 + eta)**2 / rest >= rest / (1 - n * u32), f"L8g: eta at k={k}")
    need(TO_PACK_SMALL_DCAP32 == 40 and 2 * (-32 - 40) >= -149 + 5 and Fraction(TO_PACK_K_MAX, 2**149) <= Fraction(1, 2**(85 + 40)), "x^2 in binary32")
    for N in range(N_MIN, TO_PACK_SMALL_N_MAX + 1):
        c, b = constants(N), to_pack_small_b32(N)
        P, T = c["P"], c["T"]
        w32 = [(2 * (q << 32) + p) // (2 * p) for q, p in zip(c["qs"], c["moduli"])]
        for X in [s * (T * T - i) for s in (1, -1) for i in range(400)] + [rng.randint(-T * T, T * T) for _ in range(3000)]:
            z = sum(w * x for w, x in zip(w32, stored_bytes(X, c["moduli"]))) & (2**32 - 1)
            z = 2**32 - z if z >> 31 else z
            need(abs(Fraction(z) - Fraction(abs(X) << 32, P)) <= b, f"N={N}: |z32| at X={X}")
        out.append(f"N={N} B32={b}")
    return "; ".join(out) + f"; eta slack 2^{math.log2(min(slack(TO_PACK_SMALL_ETA))):.1f}"


def to_pack_z(W, tc):
    """z = sum_l w_l W_l mod 2^64, read as a signed 64-bit word."""
    z = sum(wl * x for wl, x in zip(tc["w"], W)) & (2**64 - 1)
    return z - 2**64 if z >> 63 else z


def to_pack_decode(z, r0, r1, P):
    """R7: X from z and the residues mod 256 and 255 in 64-bit words, as the kernel computes it:
    h = floor(z P / 2^64) mod 2^64 (umulhi, minus P for z < 0), u = (r0 - h) mod 256, s = h mod 255 (byte sum minus the
    sign bit), j' = (r1 + 2552 - s - u) mod 255 by the multiply (v 257 + 257) >> 16, X = h + u + 256 (j' - 2) mod 2^64.
    Returns (X as a signed word, v)."""
    M = 2**64 - 1
    zu = z & M
    h = ((zu * P) >> 64) - (P if z < 0 else 0)
    h &= M
    u = (r0 - h) & 255
    s = sum((h >> (8 * i)) & 255 for i in range(8)) - (h >> 63)
    v = r1 + 255 * 10 + 2 - s - u
    j = v - 255 * ((v * 257 + 257) >> 16)
    x = (h + u + 256 * (j - 2)) & M
    return (x - 2**64 if x >> 63 else x), v


@check("§6j fixed point and exact X (PROOFS L8a, R7; spec/to_pack.py)")
def cert_to_pack_fixed():
    """For N = 2..8: 0 <= w_l < 2^64; B is attained by residues 0 or p_l - 1; the no-wrap margin 2^63 - 2^64 T^2 / P exceeds
    B + 1 (L8a), so z equals 2^64 X / P + e, |e| <= B, as a signed word; D = ceil(B P / 2^64) <= 257, the decode's window
    (R7); z = 0 iff X = 0, exhaustively for |X| <= floor(B P / 2^64); the decode equals X on every |X| <= 1100, both
    extremes +-T^2, values next to multiples of 2^56 and 3000 random X per N; its v stays in [257, 2806] and the mod-255
    multiply is exact on [0, 65535). N = 9 has P > 2^64 and is refused."""
    rng = random.Random(6)
    for v in range(65535):
        need((v * 257 + 257) >> 16 == v // 255, f"mod 255 multiply at v={v}")
    out, vlo, vhi = [], 10**9, -10**9
    for N in range(N_MIN, TO_PACK_N_MAX + 1):
        tc = to_pack_constants(N)
        P, T, ps = tc["P"], tc["T"], tc["moduli"]
        need(P < 2**64 and T < 2**32, f"N={N}: P < 2^64, |a'| <= T < 2^32")
        need(all(0 <= wl < 2**64 for wl in tc["w"]) and tc["e"][0] == 0, f"N={N}: w_l")
        need(all(abs(el) < Fraction(1, 2) for el in tc["e"]), f"N={N}: |e_l| < 1/2 (no tie)")
        for sg in (1, -1):                                   # B attained
            W = [p - 1 if sg * el > 0 else 0 for el, p in zip(tc["e"], ps)]
            need(abs(sum(el * x for el, x in zip(tc["e"], W))) <= tc["B"], f"N={N}: B")
        need(max(abs(sum(el * (p - 1) for el, p in zip(tc["e"], ps) if sg * el > 0)) for sg in (1, -1)) == tc["B"],
             f"N={N}: B attained")
        need(tc["margin"] > tc["B"] + 1, f"N={N}: no wrap, margin {float(tc['margin'])} <= B + 1")
        need(tc["D"] <= -TO_PACK_J_LO * 256 - 255, f"N={N}: D = {tc['D']} outside the decode window")
        floor_bp = (tc["B"] * P // 2**64)
        for X in range(-floor_bp, floor_bp + 1):             # beyond B P / 2^64, |z| >= 2^64 |X| / P - B > 0
            need((to_pack_z(stored_bytes(X, ps), tc) == 0) == (X == 0), f"N={N}: z = 0 iff X = 0 at X={X}")
        xs = list(range(-1100, 1101)) + [T * T, -T * T, T * T - 1, 1 - T * T]
        xs += [s * ((t << 56) + d) for s in (1, -1) for t in range(1, 1 + (T * T >> 56)) for d in (-1, 0, 1)
               if (t << 56) + 1 <= T * T]
        xs += [rng.randint(-T * T, T * T) for _ in range(3000)]
        for X in xs:
            W = stored_bytes(X, ps)
            z = to_pack_z(W, tc)
            need(abs(Fraction(z) - Fraction(X << 64, P)) <= tc["B"], f"N={N}: |z - 2^64 X / P| <= B at X={X}")
            got, v = to_pack_decode(z, W[0], W[1], P)
            need(got == X, f"N={N}: decode {got} != {X}")
            vlo, vhi = min(vlo, v), max(vhi, v)
        out.append(f"N={N} B={float(tc['B']):.1f} D={tc['D']}")
    need(257 <= vlo and vhi <= 2806, f"v range [{vlo}, {vhi}]")
    need(REAL_MODULI[0] * prod(REAL_MODULI[1:9]) > 2**64 and constants(9)["T"] >= 2**32, "N = 9: P > 2^64, refused")
    return "; ".join(out) + f"; v in [{vlo}, {vhi}]; N=9 refused"


def _gamma_up(n):
    """an upper bound of (1 + u)^n: 1 / (1 - n u), for n u < 1"""
    return 1 / (1 - n * UNIT_ROUNDOFF)


def _gamma_dn(n):
    """a lower bound of (1 - u)^n: 1 - n u (Bernoulli)"""
    return 1 - n * UNIT_ROUNDOFF


def _floor_log2(x):
    """floor(log2 x) of a positive rational, exactly"""
    x = Fraction(x)
    e = x.numerator.bit_length() - x.denominator.bit_length()
    return e if x >= Fraction(2)**e else e - 1


def to_pack_interval_slack(eta=TO_PACK_ETA, depth=TO_PACK_DEPTH_MAX, kmax=TO_PACK_K_MAX):
    """PROOFS L8c's four sufficient inequalities, in exact rationals: (inner hi, outer hi, inner lo, outer lo), each > 0
    iff it holds. With n = depth + 3 roundings in s (the tree, the conversion of z squared, an unfused square):
      inner hi  (1 + eta)(1 - u)^2 >= (1 - u)^-n + 2^-37        outer hi  (1 + eta)(1 - u)^4 >= (1 + u)^4 (1 + k 2^-60)
      inner lo  (1 - eta)(1 + u)^2 <= (1 + u)^-n - 2^-37        outer lo  (1 - eta)(1 + u)^4 <= (1 - u)^4
    (1 - u)^-n bounds (1 - u)^-(n/2); 2^-37 is the clamped elements' share of sqrt(s); the outer terms hold the rounding of
    rho and of rho / t, (1 +- u)^2, besides those of computing hi and lo."""
    n = depth + 3
    ck = Fraction(kmax, 2**60)
    inner_hi = (1 + eta) * _gamma_dn(2) - (1 / _gamma_dn(n) + Fraction(1, 2**37))
    outer_hi = (1 + eta) * _gamma_dn(4) - _gamma_up(4) * (1 + ck)
    inner_lo = (_gamma_dn(n) - Fraction(1, 2**37)) - (1 - eta) * _gamma_up(2)
    outer_lo = _gamma_dn(4) - (1 - eta) * _gamma_up(4)
    return inner_hi, outer_hi, inner_lo, outer_lo


def to_pack_rho(N, k):
    """rho = (2T - kappa)^2 / (4 P^2): §3.2's RN shift rule in the scale of z 2^-64 (PROOFS L8c)."""
    c = constants(N)
    return Fraction((2 * c["T"] - kappa(k))**2, 4 * c["P"]**2)


@check("§6j interval test (PROOFS L8c, L8d; spec/to_pack.py)")
def cert_to_pack_interval():
    """eta = 2^-35 satisfies L8c's four inequalities for k <= 2^24 and a summation depth <= 2^16 + 64; 2^-37 does not, and
    neither does depth 2^18. Pass 1's arithmetic is normal (x in [2^-464, 1/2), x^2 >= 2^-928, A >= 2^-464, s <= k / 4).
    A clamped element is off by less than 2^-400, k of them by 2^-388 <= 2^-38 sqrt(s) when s > 2^-700. f(lo) = f(hi)
    implies lo >= 2^-1000: f(hi) <= floor(log4(rho_max 2^702)) < floor(log4(rho_min 2^999)) <= f(lo) when lo < 2^-1000, for
    N = 2..8 and k = 2..min(2^24, (T - 1)^2), and an infinite rho / lo gives f = 512. L8d: for 1 <= |X| <= T^2 and E in
    [-960, 1022], |X| 2^-E is a normal binary64 number; 1.5 2^52 + a' lies in [2^52, 2^53) since T + 1/2 < 2^51; a t
    clamped at -100 still gives |X 2^t| < 1/2, and t > 100 needs X = 0, since |a'| <= T < 2^32."""
    sl = to_pack_interval_slack()
    need(all(x > 0 for x in sl), f"eta = 2^-35: slacks {[float(x) for x in sl]}")
    need(any(x <= 0 for x in to_pack_interval_slack(eta=Fraction(1, 2**37))), "eta = 2^-37 passes: the bound is loose")
    need(any(x <= 0 for x in to_pack_interval_slack(depth=2**18)), "depth 2^18 passes: the bound is loose")
    need(math.isqrt(TO_PACK_K_MAX) == 2**12, "sqrt(k) <= 2^12")
    need(2 * (64 + TO_PACK_DCAP) < 1022 and 12 - 400 <= -38 + TO_PACK_S_MIN_EXP // 2, "pass 1 normal; clamp term")
    lines = []
    for N in range(N_MIN, TO_PACK_N_MAX + 1):
        c = constants(N)
        T = c["T"]
        kmax = min(TO_PACK_K_MAX, (T - 1)**2)
        rmax, rmin = to_pack_rho(N, 2), to_pack_rho(N, kmax)
        fhi = _floor_log2(rmax * 2**702) >> 1
        flo = _floor_log2(rmin * 2**999) >> 1
        need(fhi < flo <= 512, f"N={N}: f(hi) <= {fhi} and f(lo) >= {flo}")
        need(_floor_log2(rmin) > -1022 and rmax < 1, f"N={N}: rho normal")
        for E in (TO_PACK_E_LO, TO_PACK_E_HI):
            need(Fraction(2)**-E >= Fraction(1, 2**1022) and T * T * Fraction(2)**-E < 2**1023, f"N={N} E={E}")
        need(2 * T + 1 < 2**52 and Fraction(T * T, 2**TO_PACK_T_CLAMP) < Fraction(1, 2) and 2 * T + 1 < 2**33,
             f"N={N}: element step")
        lines.append(f"N={N} {fhi}<{flo}")
    return (f"eta = 2^-35: smallest slack 2^{math.log2(min(sl)):.1f}; 2^-37 and depth 2^18 fail; "
            f"f(hi) < f(lo) bounds " + ", ".join(lines))


def to_pack_workspace(m, n, k, b, N, g, rows, k_r, vec=VEC_GENERATE, packed=(), k_align=None):
    """§6j workspace of imd_contract_to_pack: the writer plan's §4a / §6b.6 regions (W last), then
       wg  4                 the guard: the 4 bytes right after W's last byte (in W's alignment gap unless W ends on a
                             multiple of 256). K6's Shift load reads the aligned word after a group's first word, so
                             up to these 4 bytes past W; K6P zeroes them
       tv  24 (rows + k_r)   int64 (W offset, sigma index, tau index) per reader row and per reader k-bar
       tg  16 ceil(k_r / 4)  int32 (W offset, sigma index, tau index, 0) of the first k-bar of each group of 4: K6's
                             index where every entry fits int32 (to_pack.py k6_group_records), else unused
       tm  rows              u8 marks: rows left to K6X
       ts  16                int32 E_r, E_max, any flag, 0
    tv, tg, tm and ts at 256-aligned offsets after wg. ([], 0) for an empty output (b m n = rows k_r = 0). The writer is
    an emulated GEMM (mode EMULATE, k >= 2): §6j refuses every other plan (NO_W)."""
    need(rows * k_r == b * m * n, "the reader's elements are C's")
    if b * m * n == 0:
        return [], 0
    need(k >= 2 and N <= TO_PACK_N_MAX, "NO_W / MODULI")
    regs = region_offsets(m, n, k, b, N, g, EMULATE, vec, packed, k_align)
    wend = regs[-1][2]
    need(regs[-1][0] == "W" and wend % 16 == 0, "W last, ending on a multiple of 16")
    regs.append(("wg", wend, wend + 4))
    off = align_up(wend + 4, REGION_ALIGN)
    for name, nbytes in (("tv", 24 * (rows + k_r)), ("tg", 16 * ceil_div(k_r, 4)), ("tm", rows), ("ts", 16)):
        regs.append((name, off, off + nbytes))
        off = align_up(off + nbytes, REGION_ALIGN)
    if off > SIZE_T_MAX:
        raise OverflowError("workspace does not fit size_t")
    return regs, off


@check("§3.4 residues fit int8")
def cert_residues():
    """smod(x, p) in [-floor(p/2), ceil(p/2)-1] subset of int8, congruent, for every class."""
    for p in REAL_MODULI:
        lo, hi = residue_range(p)
        need(-128 <= lo and hi <= 127, f"p={p}")
        seen = set()
        for x in range(-2 * p, 2 * p):
            r = smod(x, p)
            need(lo <= r <= hi and (r - x) % p == 0, f"p={p} x={x}")
            seen.add(r)
        need(len(seen) == p, f"p={p} not a full residue system")
    return "p=256 -> [-128,127], odd p -> [-(p-1)/2,(p-1)/2]"


@check("§3.3/§3.4 2^e mod p table")
def cert_pow2():
    """a' = mu 2^eps with |mu| <= 2^53, 0 <= eps <= floor(log2 T); table path equals direct residue."""
    rng = random.Random(11)
    for N in range(N_MIN, N_MAX + 1):
        c = constants(N)
        emax = c["eps_max"]
        need(2**emax <= c["T"] < 2**(emax + 1), f"N={N} eps_max")
        for p in c["moduli"]:
            tab = pow2_table(p, emax)
            for e in range(emax):
                need(tab[e + 1] == (2 * tab[e]) % p, f"recurrence p={p}")
            need(p != 256 or all(t == 0 for t in tab[8:]), "2^e = 0 mod 256 for e >= 8")
            need(all(0 <= t < p for t in tab), "range")
            for _ in range(40):
                eps = rng.randint(0, emax)
                mu = rng.randint(-2**MANT, 2**MANT)
                need(smod((mu % p) * tab[eps], p) == smod(mu * 2**eps, p), f"p={p}")
    return f"eps_max from {constants(2)['eps_max']} (N=2) to {constants(20)['eps_max']} (N=20)"


def _dev_eps(v, sigma):
    """The device quantize's eps (src/kernels/numerics.cuh): the significand as decoded
    (53 bits for normals, the raw fraction for subnormals), eps = max(0, e + sigma)."""
    if v == 0.0:
        return 0
    f, ex = math.frexp(abs(v))
    e = max(ex - MANT, GAMMA_MIN)                  # m 2^e: e = -1074 for subnormals
    return max(0, e + sigma)


def _s_max_below(w, xb):
    """max over X < 2^xb of sum_i byte_i(X) w_i (the weights are >= 0: every byte at its top)."""
    return sum(min(255, 2**max(0, xb - 8 * i) - 1) * w[i] for i in range(len(w)))


def _s_max_le(T, w):
    """max over 0 <= X <= T of sum_i byte_i(X) w_i: X = T, or T's bytes above i, byte i one
    less, every byte below at 255 (digit bound; the weights are >= 0)."""
    b = [(T >> (8 * i)) & 255 for i in range(len(w))]
    best = sum(x * y for x, y in zip(b, w))
    for i in range(len(w)):
        if b[i]:
            best = max(best, sum(b[j] * w[j] for j in range(i + 1, len(w))) + (b[i] - 1) * w[i]
                       + 255 * sum(w[:i]))
    return best


@check("§3.4.1 pack emitter words (v1.14)")
def cert_pack_words():
    """v1.14 §3.4.1: W(N) = 2 for N <= 16, else 3, and T(N) < 2^(32 W); on the rows that
    maximize eps (one nonzero entry, subnormals down to 2^-1074, dominant entries, random
    rows), RN and TRUNC with the §3.2 rule: |a'| <= T and bitlen|a'| <= kPackXBits[W];
    weight bytes 2^(8i) mod p (i <= 9) within pow2_mod; s <= 12*255^2 < 2^20; the umulhi
    quotient exact for every s < 2^24; sum b_i w_i = X (mod p) on random X and on every
    quantized entry of the rows. v1.16: the exact maxima of s per W (over X < 2^kPackXBits[W]
    and the moduli of the N with that W), and over X <= T(N); N = 8 is the largest N with
    T < 2^32 (W = 1, evaluated and not adopted: one u32 word would hold X up to N = 8)."""
    for N in range(N_MIN, N_MAX + 1):
        W, T = pack_words(N), constants(N)["T"]
        need((W == 2) == (N <= 16), f"W rule at N={N}")
        need(T < 2**(32 * W), f"T(N={N}) >= 2^(32 W)")
        need(T.bit_length() <= pack_x_bits(W), f"bitlen T(N={N})")
    need(max(N for N in range(N_MIN, N_MAX + 1) if constants(N)["T"] < 2**32) == 8,
         "N = 8 is the largest N with T < 2^32 (W = 1, NOTES-BFEPS §4)")
    need(pack_x_bits(2) == 63 and pack_x_bits(3) == 78, "kPackXBits = 63 / 78")
    need(pack_x_bits(2) < 64, "W = 2: X = mu << eps fits a u64 without bit 63")
    nb = pack_weight_bytes()
    need(nb == 10 and 8 * (nb - 1) <= constants(N_MAX)["eps_max"], "weights within pow2_mod (kEpsMax >= 72)")
    need(8 * nb <= 32 * 3, "W = 3 holds the weighted bytes")
    s_cap = 12 * 255 * 255
    need(s_cap < 2**20 <= 2**24, "s < 12 255^2 < 2^20")
    # v1.16: the exact maxima of s (DESIGN §3.4.1 note; 10 255^2 is loose)
    s_w = {W: max(_s_max_below(pack_weights(p), pack_x_bits(W))
                  for N in range(N_MIN, N_MAX + 1) if pack_words(N) == W
                  for p in constants(N)["moduli"]) for W in (2, 3)}
    need(s_w == {2: 210472, 3: 264156}, f"s maxima per W {s_w}")
    s_all = max(sum(255 * x for x in pack_weights(p)) for p in REAL_MODULI)
    s_t = max(_s_max_le(constants(N)["T"], pack_weights(p))
              for N in range(N_MIN, N_MAX + 1) for p in constants(N)["moduli"])
    need(s_all == 302940 and s_t == 258500 and max(s_w.values()) < 2**19 <= 10 * 255 * 255,
         f"s maxima {s_all} / {s_t}")
    rng = random.Random(1414)
    for p in REAL_MODULI:
        w = pack_weights(p)
        tab = pow2_table(p, constants(N_MAX)["eps_max"])
        need(all(w[i] == tab[8 * i] for i in range(nb)) and w[10] == w[11] == 0, f"weights p={p}")
        need(all(0 <= x <= 255 for x in w), f"u8 lanes p={p}")
        m = magic32(p)
        e = m * p - 2**32
        need(0 <= e < p and 2**24 * e < 2**32, f"umulhi exact for s < 2^24, p={p}")
        smax = sum(255 * x for x in w)
        need(smax <= s_cap, f"s_max p={p}")
        for j in range(smax // p + 2):                 # every quotient boundary up to s_max
            for s in (j * p - 1, j * p):
                if 0 <= s < 2**24:
                    need((s * m) >> 32 == s // p, f"quotient p={p} s={s}")
        for W in (2, 3):
            xb = pack_x_bits(W)
            for X in [x for x in (0, 1, 2**xb - 1, 2**53 - 1, 2**53, 2**53 + 1, 2**32 - 1, 2**32,
                                  2**31, 2**31 - 1) if x < 2**xb] + \
                     [rng.getrandbits(rng.randint(1, xb)) for _ in range(300)]:
                r, s = pack_residue_words(X, W, p)
                need(s < 2**20 and r == X % p, f"residue p={p} W={W} X={X}")
    # |a'| <= T and the bit length on eps-maximizing rows, product sigma rule
    tiny = 5e-324
    eps_hi = {}
    rows_n = 0
    for N in range(N_MIN, N_MAX + 1):
        T, W = constants(N)["T"], pack_words(N)
        ps = constants(N)["moduli"]
        xb = pack_x_bits(W)
        rows = [[tiny], [-tiny], [3 * tiny], [tiny, 0.0], [tiny] * 3, [tiny * 2**20, tiny, -tiny],
                [tiny * (2**52 - 1)], [tiny * 2**51, -tiny], [1.0], [-(2 - 2**-52)],
                [1.0, 2**-60, -2**-80], [tiny * 5, tiny * 7, tiny * 2**30, 0.0]]
        for _ in range(12):
            rows.append(_rand_row(rng, rng.choice((1, 2, 3, 5, 16)), emin=-1074, emax=-1000))
            rows.append(_rand_row(rng, rng.choice((1, 2, 3, 16)), emin=-60, emax=60))
        for rnd in (RN, TRUNC):
            for row in rows:
                if rnd == RN and kappa(len(row)) >= T:
                    continue
                sig, _, _ = scale_row(row, N, rnd)
                rows_n += 1
                for v in row:
                    a = abs(quantize(v, sig, rnd)[0])
                    need(a <= T, f"N={N} {rnd} |a'| > T")
                    need(a.bit_length() <= xb, f"N={N} {rnd} bitlen |a'| > {xb}")
                    if a:
                        eps_hi[N] = max(eps_hi.get(N, 0), _dev_eps(v, sig))
                    for p in ps:
                        need(pack_residue_words(a, W, p)[0] == a % p, f"N={N} p={p} row residue")
    for N in range(N_MIN, N_MAX + 1):
        need(eps_hi[N] == constants(N)["eps_max"], f"N={N}: eps {eps_hi[N]} != eps_max reached")
    return (f"W = 2 for N <= 16 (T < 2^63), 3 above (T < 2^78); {rows_n} rows, eps up to "
            f"eps_max at every N ({eps_hi[16]} at N=16, {eps_hi[20]} at N=20); s max "
            f"{s_w[2]} / {s_w[3]} per W, {s_t} over X <= T")


@check("§3.2 S width")
def cert_s_width():
    """Each term ceil(x^2 2^60) <= 2^62-1023 < 2^63; S fits uint128 for every k < 2^66."""
    x = 2**MANT - 1                      # x = (2^53-1) 2^-52 = 2 - 2^-52
    t = Fraction(x * x, 2**(2 * (MANT - 1))) * 2**F_BITS
    need(ceil_div(t.numerator, t.denominator) == TERM_MAX, "TERM_MAX")
    need(TERM_MAX < 2**63, "term fits int64")
    kS = (2**128 - 1) // TERM_MAX
    need(kS >= 2**66 - 1, f"uint128 S only for k <= {kS}")
    need(math.frexp(5e-324)[1] - 1 == GAMMA_MIN and math.frexp(1.7976931348623157e308)[1] - 1 == GAMMA_MAX,
         "ilogb range")
    return f"S <= k*(2^62-1023) < 2^128 for k <= {kS} (2^66 + {kS - 2**66})"


@check("§3.2 kappa and RN feasibility")
def cert_kappa():
    """kappa(k) = ceil(sqrt k); rn_feasible_kmax(N) = (T-1)^2 is the exact boundary."""
    for k in list(range(1, 5000)) + [2**40, 2**40 + 1, 2**62, (2**31 - 1)**2, (2**31 - 1)**2 + 1]:
        kp = kappa(k)
        need((kp - 1)**2 < k <= kp * kp, f"kappa({k})")
    for N in range(N_MIN, N_MAX + 1):
        T = constants(N)["T"]
        kx = rn_feasible_kmax(N)
        need(kappa(kx) < T <= kappa(kx + 1), f"N={N}")
    return f"N=2: k <= {rn_feasible_kmax(2)}; N=3: k <= {rn_feasible_kmax(3)}; N=4: k <= {rn_feasible_kmax(4)}"


@check("§3.2 int16 shift range")
def cert_shift_range():
    """sigma fits int16 for k <= 2^40 (and for every k < 2^66) in both roundings; sigma+tau fits int16."""
    lo, hi = 0, 0
    for N in range(N_MIN, N_MAX + 1):
        for rnd in (RN, TRUNC):
            for kmax in (KMAX_CERT, (2**128 - 1) // TERM_MAX):
                sb = shift_bounds(N, kmax, rnd)
                need(INT16_MIN <= sb["sigma_min"] and sb["sigma_max"] <= INT16_MAX, f"N={N} {rnd}")
                if kmax == KMAX_CERT:
                    lo, hi = min(lo, sb["sigma_min"]), max(hi, sb["sigma_max"])
    need(INT16_MIN <= 2 * lo and 2 * hi <= INT16_MAX, "sigma+tau int16")
    need(-1100 <= lo and hi <= 1160, f"DESIGN 'about [-1100, 1160]' vs [{lo}, {hi}]")
    return f"sigma in [{lo}, {hi}] over N=2..20, k<=2^40, RN+TRUNC"


@check("§3.2 shift-bound attainment")
def cert_shift_attain():
    """shift_bounds equals brute force over extremal rows for small kmax (both roundings)."""
    tiny, big = 5e-324, 1.7976931348623157e308
    vals = [0.0, tiny, 2 * tiny, 3 * tiny, 1.0, 1.5, big, -big, big / 2, 2.0**-1022]
    rng = random.Random(3)
    for N in (2, 3, 8, 20):
        for rnd in (RN, TRUNC):
            kmax = 4
            sb = shift_bounds(N, kmax, rnd)
            lo, hi = 0, 0
            for k in range(1, kmax + 1):
                rows = [[rng.choice(vals) for _ in range(k)] for _ in range(60)]
                rows += [[big] * k, [-big] * k, [tiny] + [0.0] * (k - 1)]
                for row in rows:
                    s, _, _ = scale_row(row, N, rnd)
                    lo, hi = min(lo, s), max(hi, s)
            need((lo, hi) == (sb["sigma_min"], sb["sigma_max"]),
                 f"N={N} {rnd}: brute [{lo},{hi}] vs {sb['sigma_min'], sb['sigma_max']}")
    # monotonicity of u in S and in k (the endpoints argument)
    for N in (2, 9, 20):
        T = constants(N)["T"]
        for rnd in (RN, TRUNC):
            kx = KMAX_CERT if rnd == TRUNC else min(KMAX_CERT, rn_feasible_kmax(N))
            ks = sorted({1, 2, 3, kx} | {2**i for i in range(0, 41) if 2**i <= kx})
            prev = None
            for k in ks:
                u = shift_u(k * TERM_MAX, T, k, rnd)
                need(prev is None or u <= prev, "u not monotone in k")
                need(shift_u(2**F_BITS, T, k, rnd) >= u, "u not monotone in S")
                prev = u
    # Attainment at real k ranges, where RN's u depends on kappa:
    #  sigma_max is the sigma of the single-entry row [2^-1074] (any k, so k=1);
    #  sigma_min is the sigma of k_hi copies of DBL_MAX: S = k_hi * term(DBL_MAX)
    #  (all terms equal), term computed from the double, not from TERM_MAX.
    tf = Fraction(big)**2 * Fraction(2)**(F_BITS - 2 * ilogb(big))
    term_big = ceil_div(tf.numerator, tf.denominator)
    need(term_big == TERM_MAX, "TERM_MAX is the DBL_MAX term")
    for N in range(N_MIN, N_MAX + 1):
        T = constants(N)["T"]
        for rnd in (RN, TRUNC):
            sb = shift_bounds(N, KMAX_CERT, rnd)
            need(sb["sigma_max"] == scale_row([tiny], N, rnd)[0], f"N={N} {rnd} sigma_max not attained")
            khi = sb["k_hi"]
            need(khi == (KMAX_CERT if rnd == TRUNC else min(KMAX_CERT, rn_feasible_kmax(N))), "k_hi")
            need(sb["sigma_min"] == shift_u(khi * term_big, T, khi, rnd) - ilogb(big),
                 f"N={N} {rnd} sigma_min not attained")
    # brute force over real rows at N=2 where kappa reaches T-1 (RN rejects beyond)
    kx2 = rn_feasible_kmax(2)
    for rnd, kmaxes in ((RN, (1, 2, 3, 100, kx2)), (TRUNC, (1, 2, 100, kx2, kx2 + 7))):
        for kmax in kmaxes:
            sb = shift_bounds(2, kmax, rnd)
            lo, hi = 0, 0
            for k in sorted(x for x in {1, 2, kmax // 2, kmax - 1, kmax} if 1 <= x <= kmax):
                for row in ([tiny] + [0.0] * (k - 1), [big] * k, [-big] * k, [1.0] * k):
                    sgm = scale_row(row, 2, rnd)[0]
                    lo, hi = min(lo, sgm), max(hi, sgm)
            need((lo, hi) == (sb["sigma_min"], sb["sigma_max"]),
                 f"N=2 {rnd} kmax={kmax}: brute [{lo},{hi}] vs {sb['sigma_min'], sb['sigma_max']}")
    return ("brute force matches at kmax=4 (N=2,3,8,20) and kmax up to (T-1)^2 (N=2); "
            "per-N sigma range attained for k<=2^40; u monotone in S and k")


def _budget(T, k, rounding):
    """(c, R) of the §3.2 rule c*S*2^(2u) <= R*2^F."""
    return (4, (2 * T - kappa(k))**2) if rounding == RN else (1, T * T)


def _row_guarantee(row, N, rounding):
    """Every §3.2/§3.3/§3.8 per-row claim for one row, in exact rationals:
      premise    ||x||^2 2^F <= S < ||x||^2 2^F + k'  (S is the ceiling sum, k' nonzeros)
      rule       u = sigma + gamma is the LARGEST integer with c S 2^(2u) <= R 2^F
      consequence c ||a||^2 2^(2 sigma) <= R   (what the norm proof uses)
      guarantee  ||a'||_2 <= T
      §3.8       2^-sigma < 2 ||a|| s / d,  s^2 = 1 + k 2^-F, d = T - kappa/2 (RN) or T (TRUNC)
    Returns whether DESIGN's uncorrected 2^-sigma <= 2||a||/d holds (None for a zero row)."""
    T = constants(N)["T"]
    k = len(row)
    sig, S, gam = scale_row(row, N, rounding)
    if S == 0:
        need(sig == 0 and all(v == 0.0 for v in row), "zero row")
        return None
    na2 = sum(Fraction(v)**2 for v in row)
    nx2F = na2 * Fraction(2)**(F_BITS - 2 * gam)            # ||x||^2 2^F
    nz = sum(1 for v in row if v != 0.0)
    need(nx2F <= S < nx2F + nz, f"N={N} premise ||x||^2 2^F <= S (ceiling) violated")
    c, R = _budget(T, k, rounding)
    u = sig + gam
    need(_le_scaled(c * S, 2 * u, R, F_BITS) and not _le_scaled(c * S, 2 * u + 2, R, F_BITS),
         f"N={N} {rounding} u not maximal")
    need(c * na2 * Fraction(2)**(2 * sig) <= R, f"N={N} {rounding} consequence c||a||^2 2^2sigma <= R")
    aq = [quantize(v, sig, rounding)[0] for v in row]
    need(sum(x * x for x in aq) <= T * T, f"N={N} {rounding} ||a'|| > T")
    d2 = Fraction(2 * T - kappa(k), 2)**2 if rounding == RN else Fraction(T)**2
    inv = Fraction(1) / Fraction(2)**(2 * sig)              # (2^-sigma)^2
    need(inv < 4 * na2 * (1 + Fraction(k, 2**F_BITS)) / d2, "corrected 2^-sigma bound")
    return inv <= 4 * na2 / d2


@check("§3.2/§3.3 norm guarantee")
def cert_shift_rule_guarantee():
    """On structured random rows (_row_guarantee): S premise; u maximal; consequence;
    ||a'||_2 <= T; 2^-sigma < 2||a|| s/d."""
    rng = random.Random(5)
    n = 0
    for N in (2, 3, 4, 8, 14, 20):
        T = constants(N)["T"]
        for rnd in (RN, TRUNC):
            for k in (1, 2, 3, 5, 16, 40):
                if rnd == RN and kappa(k) >= T:
                    continue
                for _ in range(25):
                    _row_guarantee(_rand_row(rng, k), N, rnd)
                    n += 1
    return f"{n} rows"


# Rows on which DESIGN §3.8's uncorrected 2^-sigma <= 2||a||/(T - kappa/2) is false
# (k = 2, RN; found by the reviewer, reproduced by _boundary_rows below).
DESIGN_38_COUNTEREXAMPLES = [
    (14, [1.4954333905227286, 2.881201632831676e-08], 53),
    (20, [1.1373509086410998, 2.4919464713946127e-08], 76),
]


def _boundary_rows(N, rounding, side, k=2, tries=4000):
    """Two-entry rows X1^2 + X2^2 (X = x 2^52 integers) whose y = ||x||^2 2^F sits
    within 2^-16 of the rule boundary V = R 2^F / (c 2^(2u)) for the one u with
    V in [2^F, 2^(F+2)):
      side 'below': y < V < S  (the ceiling pushes S over V; u drops by one)
      side 'above': floor-sum <= V < y  (a FLOOR-sum S would keep u: unsound)
    Yields rows (as doubles; exact since X < 2^53)."""
    T = constants(N)["T"]
    c, R = _budget(T, k, rounding)
    for u in range(-80, 80):
        V = Fraction(R * 2**F_BITS, c * 2**(2 * u)) if u >= 0 else Fraction(R * 2**F_BITS * 2**(-2 * u), c)
        if not (2**F_BITS <= V < 2**(F_BITS + 2)) or V.denominator == 1:
            continue
        t = V * 2**44                                  # target for X1^2 + X2^2
        found = 0
        for j in range(tries):
            if side == "below":
                X1 = math.isqrt(math.floor(t) - 2**52 - j * 2**40)
                rem = t - X1 * X1
                X2 = math.isqrt(math.floor(rem))
                if X2 * X2 == rem:
                    X2 -= 1
            else:
                X1 = math.isqrt(math.floor(t)) - j
                X2 = math.isqrt(math.floor(t - X1 * X1)) + 1
            if not (2**52 <= X1 < 2**53 and 0 < X2 < X1):
                continue
            y = Fraction(X1 * X1 + X2 * X2, 2**44)
            Sc = sum(ceil_div(X * X, 2**44) for X in (X1, X2))
            Sf = sum((X * X) // 2**44 for X in (X1, X2))
            ok = (y < V < Sc) if side == "below" else (Sf <= V < y)
            if ok:
                found += 1
                yield [X1 / 2**52, X2 / 2**52] + [0.0] * (k - 2)
                if found >= 8:
                    break


@check("§3.2 ceiling in S on boundary rows (adversarial)")
def cert_s_ceiling_boundary():
    """Adversarial rows on the rounding boundary of S (_boundary_rows), both roundings:
    every §3.2/§3.3 claim holds (_row_guarantee). 'above' rows show the ceiling is
    necessary (a floor-sum S gives a u with c||x||^2 2^(2u) > R 2^F); 'below' rows
    and DESIGN_38_COUNTEREXAMPLES show DESIGN §3.8's uncorrected
    2^-sigma <= 2||a||/(T - kappa/2) is false (the sqrt(1 + k 2^-F) factor is needed)."""
    n_rows, floor_bad, design_false = 0, 0, []
    for N in (2, 3, 8, 14, 20):
        T = constants(N)["T"]
        for rnd in (RN, TRUNC):
            c, R = _budget(T, 2, rnd)
            for side in ("below", "above"):
                for row in _boundary_rows(N, rnd, side):
                    ok = _row_guarantee(row, N, rnd)
                    n_rows += 1
                    if side == "below" and not ok:
                        design_false.append((N, rnd))
                    if side == "above":
                        Sf = sum(math.floor(Fraction(v)**2 * 2**F_BITS) for v in row)   # gamma = 0
                        uf = largest_u(c * Sf, R)
                        nx2 = sum(Fraction(v)**2 for v in row)
                        if c * nx2 * Fraction(2)**(2 * uf) > R:
                            floor_bad += 1
    for N, row, sig in DESIGN_38_COUNTEREXAMPLES:
        need(scale_row(row, N, RN)[0] == sig, f"regression sigma N={N}")
        need(_row_guarantee(row, N, RN) is False, f"regression N={N}: uncorrected bound holds?")
    need(n_rows >= 40, f"only {n_rows} boundary rows generated")
    need(floor_bad > 0, "floor-sum S never unsound: ceiling necessity not demonstrated")
    need(len(design_false) > 0, "uncorrected §3.8 inequality never fails on 'below' rows")
    return (f"{n_rows} boundary rows OK; floor-S unsound on {floor_bad}; uncorrected §3.8 "
            f"2^-sigma bound false on {len(design_false)} (+2 regression rows)")


def _rand_double(rng, emin, emax):
    mant = rng.getrandbits(MANT - 1) | (1 << (MANT - 1))
    return math.ldexp(mant, rng.randint(emin, emax) - (MANT - 1)) * rng.choice((1, -1))


def _rand_row(rng, k, emin=-200, emax=200):
    fam = rng.randrange(6)
    if fam == 0:   # general spread
        return [_rand_double(rng, emin, emax) for _ in range(k)]
    if fam == 1:   # narrow exponent band, some zeros
        e = rng.randint(emin, emax)
        return [0.0 if rng.random() < 0.2 else _rand_double(rng, e - 3, e) for _ in range(k)]
    if fam == 2:   # all at max mantissa (S_max-like)
        e = rng.randint(emin, emax)
        return [rng.choice((1, -1)) * math.ldexp(2**MANT - 1, e - MANT + 1) for _ in range(k)]
    if fam == 3:   # small odd integers times a common power: ties in RN likely
        e = rng.randint(emin, emax)
        return [math.ldexp(rng.choice((1, -1)) * (2 * rng.randint(0, 40) + 1), e) for _ in range(k)]
    if fam == 4:   # one dominant entry
        e = rng.randint(emin, emax)
        return [math.ldexp(1.0, e)] + [_rand_double(rng, e - 60, e - 1) for _ in range(k - 1)]
    return [0.0] * k if rng.random() < 0.3 else \
        [_rand_double(rng, emin, emax) if rng.random() < 0.5 else 0.0 for _ in range(k)]


@check("§3.2-§3.8 end-to-end exactness and error contract")
def cert_end_to_end():
    """Exact real-width model: z = sum a'b' exactly; sum|a'||b'| <= T^2 <= H;
    |D - sum ab| <= term1*s + k 2^(-sigma-tau-2) + u|D| (RN; TRUNC analogue)."""
    rng = random.Random(42)
    count = 0
    for N in (2, 3, 4, 6, 8, 14, 16, 20):
        c = constants(N)
        T, H = c["T"], c["H"]
        for rnd in (RN, TRUNC):
            for k in (2, 3, 7, 16, 33):
                for it in range(40):
                    if it == 39:   # subnormal row against a huge column
                        a = [math.ldexp(rng.randint(1, 2**20), -1074) for _ in range(k)]
                        b = [_rand_double(rng, 900, 1000) for _ in range(k)]
                    else:
                        a, b = _rand_row(rng, k), _rand_row(rng, k)
                    r = emulate_element(a, b, N, rnd, chunk=3)
                    exact_q = sum(x * y for x, y in zip(r["a_q"], r["b_q"]))
                    need(r["z"] == exact_q, f"N={N} CRT result != A'B'")
                    need(sum(abs(x * y) for x, y in zip(r["a_q"], r["b_q"])) <= T * T <= H,
                         f"N={N} uniqueness bound")
                    sb = shift_bounds(N, k, rnd)
                    for s in (r["sigma"], r["tau"]):
                        need(sb["sigma_min"] <= s <= sb["sigma_max"], "sigma outside shift_bounds")
                    _row_guarantee(a, N, rnd)
                    _row_guarantee(b, N, rnd)
                    # §3.8 contract with the PUBLISHED error_guidance pieces (floats,
                    # widened by 2^-40 relative to cover their own rounding):
                    #   |D - sum ab| <= term1 ||a|| ||b|| + second + u|D|
                    #   second = k 2^(-sigma-tau-2) (RN) | k 2^(-sigma-tau) (TRUNC)
                    #   second <= term2 ||a|| ||b||
                    eg = error_guidance(N, k, rnd)
                    widen = 1 + Fraction(1, 2**40)
                    t1, t2 = Fraction(eg["term1"]) * widen, Fraction(eg["term2"]) * widen
                    exact = sum(Fraction(x) * Fraction(y) for x, y in zip(a, b))
                    D = Fraction(r["D"])
                    err = abs(D - exact)
                    sh = Fraction(2)**(-(r["sigma"] + r["tau"]))
                    second = k * sh / 4 if rnd == RN else k * sh
                    na2 = sum(Fraction(v)**2 for v in a)
                    nb2 = sum(Fraction(v)**2 for v in b)
                    if na2 and nb2:
                        need(second * second <= t2 * t2 * na2 * nb2, f"N={N} {rnd} k={k}: second > term2")
                    rest = err - second - UNIT_ROUNDOFF * abs(D)
                    need(rest <= 0 or rest * rest <= t1 * t1 * na2 * nb2,
                         f"N={N} {rnd} k={k}: error contract violated")
                    count += 1
    return f"{count} elements, N in 2..20, chunk=3"


@check("§3.2 kappa slack is necessary (mutation)")
def cert_kappa_slack_needed():
    """Adversarial equal-entry rows v*[1]*k, v = 1 + j/2^10: the real RN rule keeps
    ||a'||_2 <= T on all of them, while RN with TRUNC's budget (kappa slack removed,
    4S2^2u <= (2T)^2 2^F) breaks it. Shows the slack is necessary at real width."""
    found, checked = None, 0
    for N in (2, 3):
        T = constants(N)["T"]
        for k in range(2, 65):
            for j in range(1024):
                v = Fraction(2**10 + j, 2**10)          # gamma = 0, x = v
                t = v * v * 2**F_BITS
                S = k * ceil_div(t.numerator, t.denominator)
                for mutated in (False, True):
                    R = (2 * T)**2 if mutated else (2 * T - kappa(k))**2
                    u = largest_u(4 * S, R)
                    a = round(v * Fraction(2)**u)      # ties-to-even
                    bad = k * a * a > T * T
                    if not mutated:
                        need(not bad, f"real RN rule violated: N={N} k={k} v={v}")
                        checked += 1
                    elif bad and found is None:
                        found = (N, k, v, k * a * a, T * T)
    need(found is not None, "mutation not detected: slack necessity not demonstrated")
    N, k, v, lhs, rhs = found
    return f"{checked} rows OK; mutant fails at N={N} k={k} v={v}: ||a'||^2={lhs} > T^2={rhs}"


@check("§3.3 quantization rounding (unit)")
def cert_quantize_unit():
    """RN is round-half-to-EVEN and TRUNC rounds toward zero (DESIGN §3.3; bitwise
    determinism §1 depends on the exact tie rule); a' = mu 2^eps with mu odd or 0
    on the exact path; subnormal and huge-exponent edge cases."""
    xs = [0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -0.75, 0.75, 3.5, -3.5, 1.25, -1.25]
    want = {RN: [0, 2, 2, 0, -2, -2, -1, 1, 4, -4, 1, -1],
            TRUNC: [0, 1, 2, 0, -1, -2, 0, 0, 3, -3, 1, -1]}
    n = 0
    for rnd in (RN, TRUNC):
        for sigma in (5, 0, -7, 1072):
            for x, w in zip(xs, want[rnd]):
                v = math.ldexp(x, -sigma)                  # v 2^sigma = x exactly
                need(Fraction(v) * Fraction(2)**sigma == Fraction(x), "test value not exact")
                got = quantize(v, sigma, rnd)
                need(got[0] == w, f"{rnd} quantize({x} at sigma={sigma}) = {got[0]}, want {w}")
                n += 1
    tiny = 5e-324
    for rnd in (RN, TRUNC):
        need(quantize(tiny, 1074, rnd) == (1, 1, 0), "2^-1074 * 2^1074")
        need(quantize(tiny, 1073, rnd)[0] == 0, "half of the smallest subnormal")
        need(quantize(-3 * tiny, 1073, rnd)[0] == (-2 if rnd == RN else -1), "-1.5 from subnormal")
        need(quantize(3.0, 100, rnd) == (3 * 2**100, 3, 100), "exact path mu 2^eps")
        need(quantize(-12.0, 3, rnd) == (-96, -3, 5), "exact path strips factors of 2")
        need(quantize(0.0, 50, rnd) == (0, 0, 0), "zero")
        n += 6
    return f"{n} cases"


@check("§3.3 TRUNC toward zero is necessary (mutation)")
def cert_trunc_toward_zero_needed():
    """Equal-entry NEGATIVE rows -v*[1]*k, v = 1 + j/2^10, under TRUNC: the real rule
    (trunc toward zero) keeps ||a'||_2 <= T on all, while floor (toward -inf) breaks it."""
    found, checked = None, 0
    for N in (2, 3):
        T = constants(N)["T"]
        for k in range(1, 65):
            for j in range(1024):
                v = Fraction(2**10 + j, 2**10)
                t = v * v * 2**F_BITS                       # gamma = 0, so sigma = u
                sig = shift_u(k * ceil_div(t.numerator, t.denominator), T, k, TRUNC)
                if j % 97 == 0:                             # spot-check against scale_row
                    need(scale_row([-float(v)] * k, N, TRUNC)[0] == sig, "closed-form sigma")
                a = quantize(-float(v), sig, TRUNC)[0]
                need(k * a * a <= T * T, f"TRUNC rule violated: N={N} k={k} v=-{v}")
                checked += 1
                af = math.floor(-v * Fraction(2)**sig)
                if found is None and k * af * af > T * T:
                    found = (N, k, -v, k * af * af, T * T)
    need(found is not None, "floor never breaks ||a'|| <= T: necessity not demonstrated")
    N, k, v, lhs, rhs = found
    return f"{checked} rows OK; floor fails at N={N} k={k} v={v}: ||a'||^2={lhs} > T^2={rhs}"


@check("§3.8 DESIGN guidance table")
def cert_guidance_table():
    """2 sqrt(k)/T matches the DESIGN table (2 s.f.); N=16 rows: < u at 1e4, < 2u (not u) at 2^17."""
    table = {6: (1.8e-5, 6.5e-5), 8: (7.6e-8, 2.8e-7), 9: (5.0e-9, 1.8e-8),
             10: (3.3e-10, 1.2e-9), 12: (1.5e-12, 5.5e-12), 14: (7.4e-15, 2.7e-14)}
    for N, vals in table.items():
        for k, t in zip((10**4, 2**17), vals):
            g = error_guidance(N, k)["guidance"]
            half_digit = 0.05 * 10**math.floor(math.log10(t))
            need(abs(g - t) <= half_digit * 1.0001, f"N={N} k={k}: {g:.3e} vs {t}")
    u = 2.0**-53
    need(error_guidance(16, 10**4)["guidance"] < u, "N=16 k=1e4 below u")
    need(error_guidance(16, 2**17)["guidance"] < 2 * u, "N=16 k=2^17 below 2u")
    # term1/term2 against exact rationals (relative 2^-45): RN d = T - kappa/2, TRUNC d = T
    for N in (2, 8, 14, 20):
        T = constants(N)["T"]
        for k in (1, 2, 33, 10**4, 2**17, rn_feasible_kmax(2)):
            for rnd in (RN, TRUNC):
                if rnd == RN and kappa(k) >= T:
                    continue
                eg = error_guidance(N, k, rnd)
                s2 = 1 + Fraction(k, 2**F_BITS)
                if rnd == RN:
                    d2 = Fraction(2 * T - kappa(k), 2)**2
                    want1, want2 = 4 * k * s2 / d2, k * s2 / d2          # term1^2, term2
                else:
                    want1, want2 = 16 * k * s2 / T**2, 4 * k * s2 / T**2
                for got, want in ((Fraction(eg["term1"])**2, want1), (Fraction(eg["term2"]), want2)):
                    need(abs(got - want) <= want / 2**45, f"error_guidance N={N} k={k} {rnd}")
    # informational: at k=2^17, N=16 guidance exceeds u (DESIGN wording)
    g = error_guidance(16, 2**17)["guidance"]
    return f"table OK; N=16 k=2^17 guidance {g:.2e} = {g / u:.2f}u"


def _native_fma_dot(a, b):
    """§3.7 native path in exact arithmetic: acc = +0; acc = RN(a_h b_h + acc) in order
    (float(Fraction) is correctly rounded)."""
    acc = 0.0
    for x, y in zip(a, b):
        acc = float(Fraction(x) * Fraction(y) + Fraction(acc))
    return acc


@check("§6f composed error bound (rigorous estimate of imd_err_estimate)")
def cert_error_estimate():
    """error_estimate's rigorous bound holds on emulated elements (emulate_element, both
    roundings) and on the native FMA chain (DIRECT), for every metric, with the TRUE
    statistics as the caller's: nu = ||a||_1/||a||_2 (an upper rational), rho =
    ||a|| ||b|| / |x| and norm_product = ||a|| ||b|| (upper rationals). The check uses the
    bound's LOWER enclosure, in exact rationals. Also: with nu = 0 (sqrt k) the unit bound is
    error_guidance's term1 + term2; the enclosures are ordered and tight (<= 2^-80 relative)."""
    rng = random.Random(61)
    n = 0
    for N in (3, 6, 8, 14, 20):
        T = constants(N)["T"]
        for rnd in (RN, TRUNC):
            for k in (2, 5, 16, 33):
                if rnd == RN and kappa(k) >= T:
                    continue
                eg = error_guidance(N, k, rnd)
                e0 = error_estimate(N, k, rnd)["unit_bound"]
                ref = Fraction(eg["term1"]) + Fraction(eg["term2"])
                need(abs(e0[0] - ref) <= ref / 2**40 and e0[0] <= e0[1] <= e0[0] * (1 + Fraction(1, 2**80)),
                     f"N={N} {rnd} k={k}: unit bound vs error_guidance / enclosure")
                for _ in range(12):
                    a = _rand_row(rng, k, -60, 60)
                    b = _rand_row(rng, k, -60, 60)
                    r = emulate_element(a, b, N, rnd, chunk=4)
                    _check_composed(N, k, rnd, "EMULATE", a, b, r["D"])
                    n += 1
    # review 2026-10-05: larger k at small N, where the bound is closest to the error, and
    # constant non-representable rows (their quantization errors add coherently)
    for N in (3, 4, 5):
        for rnd in (RN, TRUNC):
            for k in (600, 1200):
                for fam in ("const", "const_neg", "rand"):
                    if fam == "rand":
                        a, b = _rand_row(rng, k, -20, 20), _rand_row(rng, k, -20, 20)
                    else:
                        va, vb = 0.1 * (1 + rng.random()), 0.3 * (1 + rng.random())
                        a = [va] * k
                        b = [vb if fam == "const" else -vb] * k
                    r = emulate_element(a, b, N, rnd, chunk=257)
                    _check_composed(N, k, rnd, "EMULATE", a, b, r["D"])
                    n += 1
    for k in (1, 2, 7, 64):            # DIRECT: the native chain
        for _ in range(40):
            a, b = _rand_row(rng, k, -60, 60), _rand_row(rng, k, -60, 60)
            _check_composed(8, k, RN, "DIRECT", a, b, _native_fma_dot(a, b))
            n += 1
    return (f"{n} elements (EMULATE N in 3..20 both roundings, k up to 1200 at N = 3..5 with "
            "constant rows; DIRECT), 3 metrics each")


def _check_composed(N, k, rnd, dispatch, a, b, D):
    exact = sum(Fraction(x) * Fraction(y) for x, y in zip(a, b))
    err = abs(Fraction(D) - exact)
    na2 = sum(Fraction(v)**2 for v in a)
    nb2 = sum(Fraction(v)**2 for v in b)
    if na2 == 0 or nb2 == 0:
        need(err == 0, "zero row: exact zero")
        return
    na_lo = sqrt_enclosure(na2)[0]
    nb_lo = sqrt_enclosure(nb2)[0]
    nu_a = float(sum(abs(Fraction(v)) for v in a) / na_lo)   # >= the true ratio (rounded up below)
    nu_b = float(sum(abs(Fraction(v)) for v in b) / nb_lo)
    nu_a, nu_b = math.nextafter(nu_a, math.inf), math.nextafter(nu_b, math.inf)
    nab_hi = sqrt_enclosure(na2 * nb2)[1]
    npd = math.nextafter(float(nab_hi), math.inf)
    for nus in ((0.0, 0.0), (max(nu_a, 1.0), max(nu_b, 1.0))):
        kw = dict(l1_ratio_a=nus[0], l1_ratio_b=nus[1])
        bn = error_estimate(N, k, rnd, dispatch, 1, ERR_NORMWISE, **kw)["bound"][0]
        need(err * err <= bn * bn * na2 * nb2, f"N={N} {rnd} {dispatch} k={k}: NORMWISE")
        ba = error_estimate(N, k, rnd, dispatch, 1, ERR_ABSOLUTE, norm_product=npd, **kw)["bound"][0]
        need(err <= ba, f"N={N} {rnd} {dispatch} k={k}: ABSOLUTE")
        if exact != 0:
            rho = math.nextafter(float(nab_hi / abs(exact)), math.inf)
            if math.isfinite(rho):
                be = error_estimate(N, k, rnd, dispatch, 1, ERR_ELEMENTWISE, cond=max(rho, 1.0),
                                    **kw)["bound"][0]
                need(err <= be * abs(exact), f"N={N} {rnd} {dispatch} k={k}: ELEMENTWISE")


def _up(q):
    """The smallest double >= the rational q (q > 0, below the overflow threshold)."""
    f = float(q)
    return f if Fraction(f) >= q else math.nextafter(f, math.inf)


@check("§6g.11 rigorous rho from a previous output")
def cert_rho_recipe():
    """DESIGN v1.19 §6g.11 (NOTES-C1 §4.2, IR7): rho_recipe's rho_hat >= rho in exact
    rationals wherever it certifies.
    (1) Emulated elements (emulate_element, RN and TRUNC, every N = 2..20, k = 7 and 40),
    random rows and cancelling rows whose |x| is 0.3..30 times U ||a|| ||b|| (where |D| lies
    just above or below U n), alpha = 2^e with e in {0, 5, -7}, U the smallest double >= the
    exact NORMWISE bound (with nu = sqrt k and with the rows' l1 ratios), row_ub / col_ub the
    2-norms rounded up: certified implies x != 0 and rho_hat >= ||a|| ||b|| / |x|.
    (1') Native elements (mode DIRECT or k = 1: rho_from_output's U is then gamma_k): the
    §3.7 FMA chain in exact arithmetic (_native_fma_dot, RN at each step), k = 1, 2, 7, 40,
    random and cancelling rows as in (1), U the smallest double >= gamma_k: the same claim.
    (2) The boundary, on random (U, row_ub, col_ub) over wide exponent ranges: |D| from
    3 ulps below to 6 ulps above RN(U n), alpha = 2^e with e in {0, 9, -9}: certified implies
    |D| > U row_ub col_ub exactly and rho_hat >= f(row_ub col_ub), f(y) = y / (|D| - U y)
    (f increases, so this covers every ||a|| ||b|| <= row_ub col_ub); and the evaluation is
    tight: certified exactly when |D| is at least 2 ulps above RN(U n).
    (3) Uncertified: D zero, subnormal or non-finite; C = 2^-1022 with e < 0 (it may be a
    rounded subnormal) while e < 0 with |C| one ulp above it certifies; n, D or rho_hat
    overflowing."""
    rng = random.Random(1123)
    counts = {"elements": 0, "certified": 0, "near": 0, "native_elements": 0,
              "native_certified": 0, "native_near": 0, "boundary": 0}

    def rows(trial, k, U0):
        if trial < 6 or k < 2:
            return _rand_row(rng, k, -40, 40), _rand_row(rng, k, -40, 40)
        # cancelling: |x| ~ c U ||a|| ||b||, c in 0.3..30
        a = [_rand_double(rng, -3, 3) for _ in range(k)]
        b = [_rand_double(rng, -3, 3) for _ in range(k)]
        na = math.sqrt(sum(v * v for v in a))
        nb = math.sqrt(sum(v * v for v in b))
        part = sum(Fraction(x) * Fraction(y) for x, y in zip(a[:-1], b[:-1]))
        goal = Fraction(rng.choice((0.3, 0.9, 1.05, 1.3, 3, 30))) * \
            Fraction(U0) * Fraction(na * nb) * rng.choice((1, -1))
        b[-1] = float((goal - part) / Fraction(a[-1]))
        return a, b

    def check(a, b, D, Us, what, pre=""):
        """rho_hat >= rho on one element at each U and alpha = 2^e (a zero row: skipped)."""
        x = sum(Fraction(p) * Fraction(q) for p, q in zip(a, b))
        na2 = sum(Fraction(v)**2 for v in a)
        nb2 = sum(Fraction(v)**2 for v in b)
        if na2 == 0 or nb2 == 0:
            return
        counts[pre + "elements"] += 1
        row_ub = _up(sqrt_enclosure(na2)[1])
        col_ub = _up(sqrt_enclosure(nb2)[1])
        for U in Us(a, b, na2, nb2):
            for e in (0, 5, -7):
                C = float(Fraction(D) * Fraction(2)**e)
                rho = rho_recipe(C, row_ub, col_ub, U, e)
                if rho is None:
                    continue
                counts[pre + "certified"] += 1
                need(x != 0, f"{what}: certified a zero x")
                need(Fraction(rho)**2 * x * x >= na2 * nb2, f"{what} e={e}: rho_hat {rho} < rho")
                if abs(Fraction(D)) < Fraction(11, 10) * Fraction(U) * Fraction(row_ub) * \
                        Fraction(col_ub):
                    counts[pre + "near"] += 1

    for N in range(N_MIN, N_MAX + 1):
        for rnd in (RN, TRUNC):
            for k in (7, 40):
                U0 = _up(error_estimate(N, k, rnd)["bound"][1])

                def Us(a, b, na2, nb2):
                    nu_a = max(_up(sum(abs(Fraction(v)) for v in a) / sqrt_enclosure(na2)[0]),
                               1.0)
                    nu_b = max(_up(sum(abs(Fraction(v)) for v in b) / sqrt_enclosure(nb2)[0]),
                               1.0)
                    return (U0, _up(error_estimate(N, k, rnd, l1_ratio_a=nu_a,
                                                   l1_ratio_b=nu_b)["bound"][1]))
                for trial in range(14):
                    a, b = rows(trial, k, U0)
                    check(a, b, emulate_element(a, b, N, rnd, chunk=5)["D"], Us,
                          f"N={N} {rnd} k={k}")
    need(counts["certified"] > counts["elements"] and counts["near"] > 0,
         f"vacuous: {counts}")
    # (1') native elements: U = gamma_k (no N, rounding or nu in the DIRECT bound)
    for k in (1, 2, 7, 40):
        Ug = _up(error_estimate(8, k, RN, "DIRECT")["bound"][1])
        for trial in range(40):
            a, b = rows(trial % 14, k, Ug)
            check(a, b, _native_fma_dot(a, b), lambda *_: (Ug,), f"DIRECT k={k}", "native_")
    need(counts["native_certified"] > counts["native_elements"] and counts["native_near"] > 0,
         f"vacuous (native): {counts}")
    # (2) the boundary, exact
    for _ in range(400):
        U = math.ldexp(1 + rng.random(), rng.randint(-60, -3))
        row_ub = math.ldexp(1 + rng.random(), rng.randint(-480, 480))
        col_ub = math.ldexp(1 + rng.random(), rng.randint(-480, 480))
        n_d = math.nextafter(row_ub * col_ub, math.inf)
        L = Fraction(U) * Fraction(n_d)
        base = float(L)
        if not DBL_MIN * 2**12 < base < 2.0**1000:
            continue
        y = Fraction(row_ub) * Fraction(col_ub)
        sgn = rng.choice((1.0, -1.0))
        D = base
        for _ in range(3):
            D = math.nextafter(D, 0.0)
        for j in range(-3, 7):
            for e in (0, 9, -9):
                C = float(Fraction(sgn * D) * Fraction(2)**e)
                rho = rho_recipe(C, row_ub, col_ub, U, e)
                counts["boundary"] += 1
                margin = Fraction(D) - Fraction(U) * y
                if rho is not None:
                    need(margin > 0, f"certified |D| <= U n: U={U!r} row={row_ub!r} D={D!r}")
                    need(Fraction(rho) * margin >= y, f"rho_hat below the claim at j={j}")
                need((rho is not None) == (j >= 2),
                     f"|D| {j} ulps from RN(U n): certified {rho is not None} (U={U!r}, D={D!r})")
            D = math.nextafter(D, math.inf)
    # (3) the uncertified classes and the alpha edge: (C, row_ub, col_ub, U, e, certified)
    tiny = 2.0**-600
    edges = [(D, 1.0, 1.0, 2.0**-40, 0, False)
             for D in (0.0, -0.0, 5e-324, -2.0**-1030, DBL_MIN / 2, math.inf, -math.inf,
                       math.nan)]
    edges += [(DBL_MIN, tiny, tiny, 2.0**-60, 0, True),        # D = 2^-1022 is normal
              (DBL_MIN, tiny, tiny, 2.0**-40, -1, False),      # may be a rounded subnormal
              (math.nextafter(DBL_MIN, 1.0), tiny, tiny, 2.0**-40, -1, True),
              (2.0**-1000, tiny, tiny, 2.0**-40, 30, False),   # D = 2^-1030 subnormal
              (1.0, 2.0**600, 2.0**600, 2.0**-40, 0, False),   # n overflows
              (2.0**-30, 2.0**1000, 1.0, 2.0**-1070, 0, False),  # rho_hat overflows
              (2.0**1000, 1.0, 1.0, 2.0**-40, -100, False)]    # D overflows
    for C, ru, cu, U, e, want in edges:
        need((rho_recipe(C, ru, cu, U, e) is not None) == want,
             f"C={C!r} row={ru!r} col={cu!r} U={U!r} e={e}: certified should be {want}")
    return (f"{counts['elements']} emulated elements ({counts['certified']} certified rho_hat "
            f">= rho, {counts['near']} with |D| < 1.1 U n), {counts['native_elements']} native "
            f"({counts['native_certified']} certified, {counts['native_near']} near), "
            f"{counts['boundary']} boundary "
            f"evaluations exact (certified iff |D| >= 2 ulps above RN(U n)), {len(edges)} "
            f"edge cases")


def _m5_pair(rng, fam, k):
    """One row a and one column b of length k from an M5 family (bench/accuracy/contractions.py
    gen: uniform, decay_same, decay_opp, outliers, cancel; magnitudes along K as there, with
    a random row / column factor for the 3 decades along rows and columns) or constant rows
    (non-representable entries, whose quantization errors add coherently)."""
    def u(a, b):
        return a + (b - a) * rng.random()
    sg = lambda: rng.choice((-1.0, 1.0))  # noqa: E731
    if fam == "uniform":
        return [u(-1, 1) for _ in range(k)], [u(-1, 1) for _ in range(k)]
    if fam in ("decay_same", "decay_opp"):
        t = [h / max(k - 1, 1) for h in range(k)]
        da = [10.0 ** (-1 - 9 * x) for x in t]
        db = da if fam == "decay_same" else da[::-1]
        ra, rb = 10.0 ** (-3 * rng.random()), 10.0 ** (-3 * rng.random())
        return ([sg() * u(0.5, 1) * x * ra for x in da], [sg() * u(0.5, 1) * x * rb for x in db])
    if fam == "outliers":
        a = [rng.gauss(0, 1) for _ in range(k)]
        b = [rng.gauss(0, 1) for _ in range(k)]
        for _ in range(2):
            a[rng.randrange(k)] *= 10.0 ** u(3, 8)
            b[rng.randrange(k)] *= 10.0 ** u(3, 8)
        return a, b
    if fam == "cancel":                       # pairs h, h + k/2 cancel to relative 1e-6
        h2 = k // 2
        a = [u(-1, 1) for _ in range(h2)]
        b = [u(-1, 1) for _ in range(h2)]
        return (a + [x * (1 + 1e-6 * u(-1, 1)) for x in a] + [u(-1, 1)] * (k - 2 * h2),
                b + [-x for x in b] + [u(-1, 1)] * (k - 2 * h2))
    if fam == "const":
        va, vb = 0.1 * (1 + rng.random()), 0.3 * (1 + rng.random())
        return [va] * k, [vb * sg()] * k
    raise ValueError(fam)


def _kseg_element(a, b, N, rnd, bounds):
    """One segmented output in exact arithmetic: the bands' D_s (emulate_element, alpha = 1,
    beta = 0; a band of k_s = 1 is K-empty and runs DIRECT, D_s = RN(a b)) and C_S with
    C_s = RN(C_{s-1} + D_s) (float(Fraction) rounds correctly, also to a subnormal: an
    addition never has an underflow error)."""
    Ds, C = [], None
    for b0, b1 in zip(bounds, bounds[1:]):
        if b1 - b0 == 1:
            D = float(Fraction(a[b0]) * Fraction(b[b0]))
        else:
            D = emulate_element(a[b0:b1], b[b0:b1], N, rnd, chunk=7)["D"]
        Ds.append(D)
        C = D if C is None else float(Fraction(C) + Fraction(D))
    return C, Ds


@check("§3.8 segmented accumulation (PROOFS L7, the K-segmentation recipe)")
def cert_kseg_composition():
    """DESIGN v1.19 §3.8 "Segmented accumulation" (NOTES-C1 §4.4, stage 3): L7 against exact
    rationals. Rows from every M5 family plus constant rows; S in {1, 2, 3, 4} near-equal
    contiguous bands (k = 5 adds K-empty bands of k_s = 1); N in {3, 4, 5, 8, 14, 20}; RN
    and TRUNC; every band's own D_s (emulate_element; RN(a b) for a K-empty band, which runs
    DIRECT) and C_s = RN(C_{s-1} + D_s). With E_s the LOWER enclosure of error_estimate's
    unit bound at (N, k_s, rounding) (0 for a K-empty band) and n_s from lower square-root
    enclosures (so each check is at least as strict as the claim):
    (1) the claim |C_S - x| <= sum_s n_s W_s (W_s = kseg_unit(E_s, S)), with per-band nu
        (each band's own l1 ratios, rounded up) and with nu = sqrt k_s;
    (2) the metric forms with W_bar = max_s W_s: NORMWISE <= W_bar ||a|| ||b|| and
        <= kseg_unit(E(k, nu = sqrt k)) ||a|| ||b|| (every E_s <= E(k), so the segmented
        bound exceeds the unsegmented one by the u-level gamma (1+u)(1+E) only),
        N_S = sum n_s <= ||a|| ||b||; ELEMENTWISE <= W_bar rho |x| (rho >= ||a|| ||b|| / |x|);
        ABSOLUTE <= W_bar M + (1 + gamma) S 2^-1075, also on rows whose products underflow;
        at S = 1, W_1 is error_estimate's own NORMWISE bound (gamma_0 = 0);
    (3) the recipe's request: E (1+u) + u <= kseg_request(t_eff, S) implies W(E) <= t_eff,
        on random t_eff = RN(t / r) and S, at the largest admissible E; out of reach it is
        None, never 0.0 (rank's "no target"), e.g. at normwise 5e-16 with S = 2;
    (4) the nu counterexample a = (1, eps, ..., eps): a band's nu exceeds the whole row's,
        and the band bound with the whole row's nu is violated;
    (5) the lost single rounding: at N = 20 some S = 2 output's error exceeds the
        unsegmented ELEMENTWISE bound (u + E rho (1+u)) |x| that the plain call meets;
    (6) gamma is necessary: sum_s n_s (u + (1+u) E_s) fails on rows aligned band by band;
        and its size: a two-band K-empty witness errs by 3.98 u against L7's 4.00 u, above the
        bound with gamma halved (3.00 u);
    (7) the rigorous rho_S of a previous segmented output (DESIGN §3.8 "Choosing N"):
        kseg_wbar_up(U, S) >= W_bar for U >= every band's NORMWISE 'bound' (the upper
        enclosure, rounded up), and rho_recipe(C_S, n, 1, kseg_wbar_up(U, S), eta=kseg_eta(S))
        with n >= N_S, where certified, is >= N_S / |x| (upper enclosures), also on rows whose
        last band's products underflow while x is normal (no hypothesis on the D_s);
        kseg_wbar_up(U, S) >= W(E) at the largest E with E (1+u) + u <= U, exactly, on a grid
        of U and S up to 2^26; kseg_eta(S) >= (1 + gamma) S 2^-1075 exactly."""
    rng = random.Random(7307)
    u = UNIT_ROUNDOFF
    cnt = {"elements": 0, "bands": 0, "direct": 0, "underflow": 0, "requests": 0,
           "out_of_reach": 0, "rho_s": 0, "rho_s_gain": 0, "rho_s_underflow": 0,
           "wbar": 0, "max_ratio": Fraction(0)}

    def ub(r):                                    # the smallest double >= a rational >= 1
        return max(_up(r), 1.0)

    def unit_lo(N, ks, rnd, nu_a=0.0, nu_b=0.0):
        return error_estimate(N, ks, rnd, l1_ratio_a=nu_a, l1_ratio_b=nu_b)["unit_bound"][0]

    def check(a, b, N, rnd, S, underflow=False, mixed=False):
        k = len(a)
        bounds = [0]
        for s in range(S):
            bounds.append(bounds[-1] + k // S + (1 if s < k % S else 0))
        C, Ds = _kseg_element(a, b, N, rnd, bounds)
        x = sum(Fraction(p) * Fraction(q) for p, q in zip(a, b))
        err = abs(Fraction(C) - x)
        na2 = sum(Fraction(v)**2 for v in a)
        nb2 = sum(Fraction(v)**2 for v in b)
        g = kseg_gamma(S)
        Wn, Wr, NS = [], [], Fraction(0)          # W_s (measured nu), W_s (nu = sqrt k_s)
        bound_nu, bound_rk = Fraction(0), Fraction(0)
        NS_hi, W_hi, U_hi = Fraction(0), Fraction(0), Fraction(0)   # (7), upper ends
        EK = unit_lo(N, k, rnd)                   # the unsegmented E(k), nu = sqrt k (lower)
        for s, (b0, b1) in enumerate(zip(bounds, bounds[1:])):
            sa, sb = a[b0:b1], b[b0:b1]
            a2 = sum(Fraction(v)**2 for v in sa)
            b2 = sum(Fraction(v)**2 for v in sb)
            n_lo, n_hi = sqrt_enclosure(a2 * b2)
            NS += n_lo
            NS_hi += n_hi
            if b1 - b0 == 1:                      # K-empty, DIRECT: |D_s - x_s| <= u |x_s|
                Es_nu = Es_rk = Es_hi = Fraction(0)
                U_s = error_estimate(N, 1, rnd, dispatch="DIRECT")["bound"][1]
                cnt["direct"] += 1
            else:
                if a2 and b2:
                    nu_a = ub(sum(abs(Fraction(v)) for v in sa) / sqrt_enclosure(a2)[0])
                    nu_b = ub(sum(abs(Fraction(v)) for v in sb) / sqrt_enclosure(b2)[0])
                else:
                    nu_a = nu_b = 0.0
                Es_nu = unit_lo(N, b1 - b0, rnd, nu_a, nu_b)
                Es_rk = unit_lo(N, b1 - b0, rnd)
                est = error_estimate(N, b1 - b0, rnd)
                Es_hi, U_s = est["unit_bound"][1], est["bound"][1]
                need(S == 1 or Es_hi <= EK, f"N={N} {rnd} k_s={b1 - b0}: E_s > E(k)")
            Wn.append(kseg_unit(Es_nu, S))
            Wr.append(kseg_unit(Es_rk, S))
            W_hi = max(W_hi, kseg_unit(Es_hi, S))
            U_hi = max(U_hi, U_s)
            bound_nu += n_lo * Wn[-1]
            bound_rk += n_lo * Wr[-1]
            cnt["bands"] += 1
        what = f"N={N} {rnd} S={S} k={k}"
        need(NS * NS <= na2 * nb2, f"{what}: N_S > ||a|| ||b||")
        Wbar = max(Wr)
        nab_hi = sqrt_enclosure(na2 * nb2)[1]
        # ABSOLUTE: always (the underflow term covers gradual underflow of a band's D_s)
        need(err <= Wbar * nab_hi + (1 + g) * S * ERR_UNDERFLOW, f"{what}: ABSOLUTE")
        cnt["elements"] += 1
        # (7) the rigorous rho_S from this output (alpha = 1, beta = 0): with eta =
        # kseg_eta(S), no hypothesis on the D_s (some may underflow)
        Wup = kseg_wbar_up(_up(U_hi), S)
        need(W_hi <= Wup, f"{what}: kseg_wbar_up below W_bar")
        rho_s = rho_recipe(C, _up(NS_hi), 1.0, Wup, eta=kseg_eta(S))
        if rho_s is not None:
            need(NS_hi <= Fraction(rho_s) * abs(x), f"{what}: rho_S from the output")
            cnt["rho_s"] += 1
            if underflow:
                cnt["rho_s_underflow"] += 1
            elif Fraction(rho_s) * abs(x) < sqrt_enclosure(na2 * nb2)[0]:
                cnt["rho_s_gain"] += 1            # rho_hat_S below the plain rho
        if underflow:
            cnt["underflow"] += 1
            need(not mixed or any(0 < abs(D) < DBL_MIN for D in Ds),
                 f"{what}: no band product underflows")
            return
        need(err <= bound_nu, f"{what}: L7 with per-band nu")
        need(err <= bound_rk, f"{what}: L7 with nu = sqrt k_s")
        need(err * err <= Wbar * Wbar * na2 * nb2, f"{what}: NORMWISE W_bar")
        need(err * err <= kseg_unit(EK, S)**2 * na2 * nb2, f"{what}: NORMWISE vs E(k)")
        if S == 1:
            need(kseg_gamma(1) == 0 and Wr[0] == error_estimate(N, k, rnd)["bound"][0],
                 f"{what}: W_1 is not error_estimate's NORMWISE bound")
        if x != 0:
            rho = Fraction(_up(nab_hi / abs(x))) if nab_hi / abs(x) < 2**1000 else None
            if rho is not None:
                need(err <= Wbar * rho * abs(x), f"{what}: ELEMENTWISE")
        if bound_rk:
            cnt["max_ratio"] = max(cnt["max_ratio"], err / bound_rk)

    # (1) + (2): every M5 family plus constant rows
    fams = ("uniform", "decay_same", "decay_opp", "outliers", "cancel", "const")
    for N in (3, 4, 5, 8, 14, 20):
        for rnd in (RN, TRUNC):
            for S in (1, 2, 3, 4):
                for k in (12, 61):
                    for fam in fams:
                        a, b = _m5_pair(rng, fam, k)
                        check(a, b, N, rnd, S)
    # long constant rows at small N, where the bound is closest to the error
    for N in (3, 4, 5):
        for rnd in (RN, TRUNC):
            for S in (2, 4):
                a, b = _m5_pair(rng, "const", 600)
                check(a, b, N, rnd, S)
    # K-empty bands, which run DIRECT: k = 5 in S = 3 (k_s = 2, 2, 1) and S = 4 (2, 1, 1, 1)
    rng1 = random.Random(7309)
    for N in (3, 4, 5, 8, 14, 20):
        for rnd in (RN, TRUNC):
            for S in (3, 4):
                for fam in fams:
                    a, b = _m5_pair(rng1, fam, 5)
                    check(a, b, N, rnd, S)
    # products that underflow (x and some D_s subnormal): the ABSOLUTE form only
    for N in (4, 8, 20):
        for rnd in (RN, TRUNC):
            for S in (2, 3):
                a = [math.ldexp(1 + rng.random(), -540 - rng.randrange(8)) * rng.choice((1, -1))
                     for _ in range(10)]
                b = [math.ldexp(1 + rng.random(), -540 - rng.randrange(8)) * rng.choice((1, -1))
                     for _ in range(10)]
                check(a, b, N, rnd, S, underflow=True)
    # x normal, the last band's products subnormal (D_S underflows, the caller never sees it):
    # ABSOLUTE and (7)'s rho_S with kseg_eta (their own generator: the draws below unchanged)
    rng2 = random.Random(7313)
    for N in (4, 8, 20):
        for rnd in (RN, TRUNC):
            for S in (2, 3):
                for lead in (-500, -505, 0):
                    a = [math.ldexp(1 + rng2.random(), lead) * rng2.choice((1, -1))
                         for _ in range(5)] + \
                        [math.ldexp(1 + rng2.random(), -530 - rng2.randrange(8)) *
                         rng2.choice((1, -1)) for _ in range(5)]
                    b = [math.ldexp(1 + rng2.random(), lead) for _ in range(5)] + \
                        [math.ldexp(1 + rng2.random(), -530 - rng2.randrange(8)) *
                         rng2.choice((1, -1)) for _ in range(5)]
                    check(a, b, N, rnd, S, underflow=True, mixed=True)
    need(cnt["max_ratio"] > 0, "vacuous: no error")
    need(cnt["direct"] > 0 and cnt["rho_s"] > 100 and cnt["rho_s_gain"] > 0 and
         cnt["rho_s_underflow"] > 10,
         f"vacuous: {cnt['direct']} K-empty bands, {cnt['rho_s']} rho_S certified "
         f"({cnt['rho_s_gain']} below rho, {cnt['rho_s_underflow']} with a band underflowing)")
    # (7) kseg_wbar_up on its own, exactly: W(E) <= kseg_wbar_up(U, S) at the largest E with
    # E (1+u) + u <= U (S - 1 for S would fail here at large S), and kseg_eta's term
    for S in (1, 2, 3, 4, 64, 4096, 2**20, KSEG_S_MAX):
        need(Fraction(kseg_eta(S)) >= (1 + kseg_gamma(S)) * S * ERR_UNDERFLOW,
             f"kseg_eta({S}) below (1 + gamma) S 2^-1075")
        for _ in range(300):
            U = math.ldexp(1 + rng2.random(), rng2.randint(-53, 2))
            E = (Fraction(U) - u) / (1 + u)
            if E < 0:
                continue
            need(kseg_unit(E, S) <= Fraction(kseg_wbar_up(U, S)),
                 f"kseg_wbar_up({U!r}, {S}) below W")
            cnt["wbar"] += 1
    need(cnt["wbar"] > 2000, "kseg_wbar_up check vacuous")

    # (3) the request transform, exact, at the largest admissible E = (t' - u) / (1 + u)
    for _ in range(3000):
        t = math.ldexp(1 + rng.random(), rng.randint(-52, 2))
        r = rng.choice((1.0, math.ldexp(1 + rng.random(), rng.randint(-40, 0)),
                        math.ldexp(1 + rng.random(), rng.randint(0, 60))))
        S = rng.choice((1, 2, 3, 4, 7, 64, 4096, KSEG_S_MAX))
        t_eff = t / r
        if not (math.isfinite(t_eff) and t_eff > 0):
            continue
        tp = kseg_request(t_eff, S)
        if tp is None:                            # out of reach of S bands: nothing to check
            cnt["out_of_reach"] += 1
            continue
        need(tp > 0, f"kseg_request({t_eff!r}, {S}) = {tp!r}: not a positive target")
        Emax = (Fraction(tp) - u) / (1 + u)
        if Emax < 0:
            continue
        need(kseg_unit(Emax, S) <= Fraction(t) / Fraction(r),
             f"kseg_request({t_eff!r}, {S}) = {tp!r} unsound")
        cnt["requests"] += 1
    need(cnt["requests"] > 1000 and cnt["out_of_reach"] > 0, "request check vacuous")
    for t_eff, S in ((5e-16, 2), (8e-16, 2), (1e-15, 4)):   # normwise ~1e-15: out of reach
        need(kseg_request(t_eff, S) is None, f"kseg_request({t_eff}, {S}) is not None")

    # (4) the nu counterexample: a = (1, eps, ..., eps), b likewise, S = 2 bands of 300
    viol = None
    for trial in range(8):
        ea, eb = 1e-6 * (1 + rng.random()), 1e-6 * (1 + rng.random())
        k, N, rnd = 600, rng.choice((3, 4, 5)), rng.choice((RN, TRUNC))
        a = [1.0] + [ea] * (k - 1)
        b = [1.0] + [eb] * (k - 1)
        na2 = sum(Fraction(v)**2 for v in a)
        nu_whole = ub(sum(abs(Fraction(v)) for v in a) / sqrt_enclosure(na2)[0])
        sa, sb = a[300:], b[300:]
        a2 = sum(Fraction(v)**2 for v in sa)
        nu_band = sum(abs(Fraction(v)) for v in sa) / sqrt_enclosure(a2)[1]
        need(nu_whole < 1.01 and nu_band > 17, f"nu counterexample: {nu_whole} vs {float(nu_band)}")
        D2 = emulate_element(sa, sb, N, rnd, chunk=7)["D"]
        x2 = sum(Fraction(p) * Fraction(q) for p, q in zip(sa, sb))
        n2_hi = sqrt_enclosure(a2 * sum(Fraction(v)**2 for v in sb))[1]
        E_whole_hi = error_estimate(N, 300, rnd, l1_ratio_a=nu_whole,
                                    l1_ratio_b=nu_whole)["unit_bound"][1]
        if abs(Fraction(D2) - x2) > (u + (1 + u) * E_whole_hi) * n2_hi:
            viol = (N, rnd, float(abs(Fraction(D2) - x2) / ((u + (1 + u) * E_whole_hi) * n2_hi)))
            break
    need(viol is not None, "the whole-row nu never failed as a band bound")

    # (5) the lost single rounding: segmented error above the plain call's ELEMENTWISE bound
    lost = None
    E20 = error_estimate(20, 40, RN)["unit_bound"][1]
    for trial in range(400):
        a, b = _m5_pair(rng, "uniform", 40)
        C, _ = _kseg_element(a, b, 20, RN, [0, 20, 40])
        x = sum(Fraction(p) * Fraction(q) for p, q in zip(a, b))
        if x == 0:
            continue
        nab = sqrt_enclosure(sum(Fraction(v)**2 for v in a) * sum(Fraction(v)**2 for v in b))[1]
        rho = nab / abs(x)
        plain = emulate_element(a, b, 20, RN, chunk=7)["D"]
        lim = (u + E20 * rho * (1 + u)) * abs(x)
        need(abs(Fraction(plain) - x) <= lim, "plain call above L3c's ELEMENTWISE bound")
        if abs(Fraction(C) - x) > lim:
            lost = (trial, float(abs(Fraction(C) - x) / (u * abs(x))))
            break
    need(lost is not None, "no output lost the single rounding")

    # (6) gamma is necessary: without it (sum_s n_s (u + (1+u) E_s)) the bound fails on rows
    # aligned band by band (b_s a multiple of a_s, so n_s = |x_s|), at N = 20
    no_gamma = None
    E2 = error_estimate(20, 2, RN)["unit_bound"][1]
    for trial in range(400):
        a = [1 + rng.random() for _ in range(4)]
        b = [a[0] * 0.75, a[1] * 0.75, a[2] * 1.5, a[3] * 1.5]
        C, _ = _kseg_element(a, b, 20, RN, [0, 2, 4])
        x = sum(Fraction(p) * Fraction(q) for p, q in zip(a, b))
        lim = sum(sqrt_enclosure(sum(Fraction(v)**2 for v in a[i:i + 2]) *
                                 sum(Fraction(v)**2 for v in b[i:i + 2]))[1]
                  for i in (0, 2)) * (u + (1 + u) * E2)
        if abs(Fraction(C) - x) > lim:
            no_gamma = trial
            break
    need(no_gamma is not None, "the bound without gamma never failed")
    # (6) and its size: two K-empty bands (DIRECT, E_s = 0, n_s = |x_s|), a_1 b_1 just below
    # 1 + u and a_2 b_2 just below 1 + 3u, so D = (1, 1 + 2u) and C = RN(2 + 2u) = 2 (the tie
    # goes to even): err just below 4u, L7's sum_s n_s (u + gamma_1 (1+u)) just above it, the
    # bound with gamma halved 3u
    rng3 = random.Random(7319)

    def below(target):                            # doubles a, b: target - u/64 < a b < target
        for _ in range(20000):
            a = 1 + rng3.random() * 2**-20
            b = float(target / Fraction(a))
            for _ in range(4):
                p = Fraction(a) * Fraction(b)
                if target - u / 64 < p < target:
                    return a, b
                b = math.nextafter(b, 0.0) if p >= target else math.nextafter(b, 2.0)
        need(False, f"no doubles with a product just below {float(target)!r}")
    (a1, b1), (a2, b2) = below(1 + u), below(1 + 3 * u)
    C, Ds = _kseg_element([a1, a2], [b1, b2], 20, RN, [0, 1, 2])
    need(Ds == [1.0, 1 + 2 * float(u)] and C == 2.0, f"gamma witness: D {Ds}, C {C!r}")
    xs = [Fraction(a1) * Fraction(b1), Fraction(a2) * Fraction(b2)]
    err, g2 = abs(Fraction(C) - sum(xs)), kseg_gamma(2)
    full = sum(kseg_unit(0, 2) * x for x in xs)
    half = sum((u + g2 * (1 + u) / 2) * x for x in xs)
    need(half < err <= full and err > Fraction(99, 100) * full,
         f"gamma witness: err {float(err / u):.4f} u, L7 {float(full / u):.4f} u, "
         f"halved {float(half / u):.4f} u")
    tight = float(err / full)
    return (f"{cnt['elements']} segmented elements ({cnt['bands']} bands, {cnt['direct']} "
            f"K-empty; {cnt['underflow']} with underflowing products: ABSOLUTE and rho_S "
            f"only), max err / L7 bound {float(cnt['max_ratio']):.3f}; rho_S from the output "
            f"certified on {cnt['rho_s']} ({cnt['rho_s_gain']} below rho); "
            f"{cnt['requests']} request transforms sound; whole-row nu fails a band at "
            f"N={viol[0]} {viol[1]} ({viol[2]:.1f}x); S = 2 at N = 20 loses the single rounding "
            f"(err {lost[1]:.2f} u|x|); without gamma L7 fails (aligned bands, N = 20), and "
            f"a K-empty witness meets it to {tight:.4f} (above gamma / 2); rho_S with kseg_eta "
            f"certified on {cnt['rho_s_underflow']} outputs with a band underflowing; "
            f"kseg_wbar_up >= W exactly at {cnt['wbar']} (U, S)")


@check("§2-§3.6 scaled TLA+ parameters")
def cert_scaled_tla():
    """scaled_constants reproduces the real constants at (8, 32) and the parameters the
    TLA+ model headers state (MC_OzakiCRT, MC_CRTRealization, MC_OzakiScaling);
    it refuses accumulators too narrow for one product (K_c = 0)."""
    real = scaled_constants(RES_BITS, ACC_BITS, N_MAX, limb_bits=LIMB, k_align=K_CHUNK_ALIGN)
    need(real["moduli"] == REAL_MODULI and real["K_c"] == K_C and real["K_c_prime"] == K_C_PRIME,
         "real-width scaled_constants")
    for N in range(N_MIN, N_MAX + 1):
        sc = scaled_constants(RES_BITS, ACC_BITS, N, limb_bits=LIMB)
        need(sc["limbs"] == constants(N)["L32"], f"N={N} limbs")
    # (res_bits, acc_bits, N) -> (moduli, P, H, K_c) as in MC_OzakiCRT.tla's header
    crt = {(2, 5, 2): ([4, 3], 12, 5, 3), (3, 6, 4): ([8, 7, 5, 3], 840, 419, 1),
           (3, 6, 3): ([8, 7, 5], 280, 139, 1), (3, 7, 4): ([8, 7, 5, 3], 840, 419, 3),
           (4, 8, 5): ([16, 15, 13, 11, 7], 240240, 120119, 1)}
    for (r, acc, N), (ps, P, H, kc) in crt.items():
        sc = scaled_constants(r, acc, N)
        need((sc["moduli"], sc["P"], sc["H"], sc["K_c"]) == (ps, P, H, kc), f"OzakiCRT ({r},{acc},{N}): {sc}")
    # MC_CRTRealization: minimal word bits and exact peak
    for (r, N), (wb, pk) in {(3, 4): (11, 1497), (4, 4): (17, 65857)}.items():
        sc = scaled_constants(r, 2 * r + 1, N)
        need((sc["word_bits"], sc["crt_peak"]) == (wb, pk), f"CRTRealization ({r},{N}): {sc}")
        need(sc["crt_peak"] >= 2**(wb - 1), "one bit fewer really overflows")
    # MC_OzakiScaling toy moduli: <<8,7>> T 5, <<8,7,5>> T 11
    for N, (P, H, T) in {2: (56, 27, 5), 3: (280, 139, 11)}.items():
        sc = scaled_constants(3, 7, N)
        need((sc["P"], sc["H"], sc["T"]) == (P, H, T), f"OzakiScaling N={N}")
    for bad in ((3, 5, 2), (8, 15, 2), (8, 32, 2, None, 2**18)):
        try:
            scaled_constants(*bad)
        except ValueError:
            continue
        raise CertFail(f"scaled_constants{bad} accepted K_c' = 0")
    return f"{len(crt) + 4} TLA+ parameter sets; real (8,32) reproduces K_c, K_c', moduli"


@check("§2/§3.3 DESIGN text numbers")
def cert_design_text():
    """log2 P values; |a'| <= T reaches 2^77 at N=20; kappa/2 slack < 2^-20 for N>=8 (k bound)."""
    for N, v in ((8, 63.58), (9, 71.41), (10, 79.24), (14, 110.16), (15, 117.78), (16, 125.38)):
        need(round(math.log2(constants(N)["P"]), 2) == v, f"log2 P at N={N}")
    T20 = constants(20)["T"]
    need(2**77 <= T20 < 2**78, "T(20)")
    need(constants(16)["T"] < 2**63 <= constants(17)["T"], "int64 a' up to N=16 only")
    # kappa/(2T) < 2^-20  <=>  kappa < T 2^-19 ; largest k at N=8:
    T8 = constants(8)["T"]
    kap_ok = (2 * T8 - 1) // 2**20          # largest kappa with kappa * 2^20 < 2T
    need(kap_ok * 2**20 < 2 * T8 <= (kap_ok + 1) * 2**20, "kap_ok")
    k_ok = kap_ok * kap_ok                  # largest k with kappa(k) <= kap_ok
    need(kappa(2**17) * 2**20 < 2 * T8, "slack at k=2^17, N=8")
    return f"log2P OK; kappa/2 slack < 2^-20 at N=8 only for k <= {k_ok} (~2^{math.log2(k_ok):.1f})"


def hw_workspace_regions(m, n, k, b, vec, pa, pb, slab=0, ba=None, bb=None, stage=0, stage_rows=None):
    """DESIGN §6i.2 / §6i.3: the IMD_HWGEMM workspace of a lowered m, n, k, b: [(name, offset,
    end)] and the total. vec: the scatter vectors are in the workspace (needed and not
    plan-resident); pa / pb: the GEMM's A / B is packed. slab: k_slab (0: none); the packs hold
    one slab of L = min(ceil16(slab), k) columns rounded up to 16 (k-hat of one slab). ba / bb: the
    distinct batches of A / B, which a pack holds (default: all b). stage: the batches per group of
    the staged C (§6i.2, host API 32; PC = 8 stage stage_rows n, independent of the slab), 0: none;
    stage_rows: the rows per group (default m)."""
    L = k if slab <= 0 else min(align_up(slab, 16), k)
    sizes = [("vec", 8 * (2 * m + 2 * n + 2 * k + 3 * b) if vec else 0),
             ("PA", 8 * (ba or b) * m * align_up(L, 16) if pa else 0),
             ("PB", 8 * (bb or b) * n * align_up(L, 16) if pb else 0),
             ("PC", 8 * stage * (m if stage_rows is None else stage_rows) * n)]
    regs, off = [], 0
    for name, nb in sizes:
        if nb:
            regs.append((name, off, off + nb))
            off += align_up(nb, REGION_ALIGN)
    return regs, off


@check("§6i.2 HWGEMM workspace")
def cert_hw_workspace():
    """IMD_HWGEMM (v1.21 §6i.2-§6i.5): regions disjoint, 256-aligned, in order; a slab never
    grows the workspace (monotone in L); the footprint is affine in L up to the alignment
    padding (what imd_perf_rank's IMD_PERF_HW_FIT_SLAB relies on: <= 256 bytes per pack from
    the line through L = 16 and L = 32); k_slab >= k is no slab. Plus worked examples."""
    n_cases = 0
    for m in (1, 5, 17, 100):
        for n in (1, 6, 33):
            for k in (2, 15, 16, 17, 100, 1000):
                for b in (1, 3):
                    for vec in (False, True):
                        for pa in (False, True):
                            for pb in (False, True):
                                prev = None
                                packs = int(pa) + int(pb)
                                r16 = hw_workspace_regions(m, n, k, b, vec, pa, pb, 16)[1]
                                slope = 8 * b * (m * pa + n * pb)  # bytes per K column
                                for L in range(16, align_up(k, 16) + 16, 16):
                                    regs, tot = hw_workspace_regions(m, n, k, b, vec, pa, pb, L)
                                    end = 0
                                    for _, o, e in regs:
                                        need(o % REGION_ALIGN == 0 and o >= end, "hw region order")
                                        end = e
                                    need(tot == align_up(end, REGION_ALIGN) or not regs, "hw total")
                                    need(prev is None or tot >= prev, "hw workspace not monotone in L")
                                    prev = tot
                                    Lr = min(L, k)
                                    lin = r16 + slope * (align_up(Lr, 16) - 16) if k > 16 else r16
                                    need(abs(tot - lin) <= REGION_ALIGN * packs, "hw not affine in L")
                                    n_cases += 1
                                need(hw_workspace_regions(m, n, k, b, vec, pa, pb, k + 1)[1] ==
                                     hw_workspace_regions(m, n, k, b, vec, pa, pb, 0)[1], "slab >= k")
    # Worked examples (typed by hand from §6i.2): (5, 6, 100, b 1), vectors, A packed:
    #  vec 8 (10 + 12 + 200 + 3) = 1800 -> 2048; PA 8*5*112 = 4480 at 2048 -> 4608; total 6656
    #  k_slab 32: PA 8*5*32 = 1280 at 2048 (a multiple of 256); total 3328
    #  (40, 30, 500, b 2), no vectors, both packed, k_slab 64: PA 8*2*40*64 = 40960 at 0;
    #   PB 8*2*30*64 = 30720 at 40960; total 71680
    #  (64, 64, 64, b 6), vectors, A packed with 2 distinct batches:
    #   vec 8 (3 * 128 + 18) = 3216 -> 3328; PA 8*2*64*64 = 65536; total 68864
    worked = [((64, 64, 64, 6, True, True, False, 0, 2), 68864,
               [("vec", 0, 3216), ("PA", 3328, 68864)]),
              ((5, 6, 100, 1, True, True, False, 0), 6656, [("vec", 0, 1800), ("PA", 2048, 6528)]),
              ((5, 6, 100, 1, True, True, False, 32), 3328, [("vec", 0, 1800), ("PA", 2048, 3328)]),
              ((40, 30, 500, 2, False, True, True, 64), 71680,
               [("PA", 0, 40960), ("PB", 40960, 71680)]),
              # staged C (host API 32): (1024, 1024, 1024, b 16), vectors, 16 batches x all rows: vec 8 (6144
              #  + 48) = 49536 -> 49664; PC 8*16*1024*1024 = 134217728 at 49664; total 134267392
              ((1024, 1024, 1024, 16, True, False, False, 0, None, None, 16, 1024), 134267392,
               [("vec", 0, 49536), ("PC", 49664, 134267392)])]
    for args, want, regs_want in worked:
        regs, tot = hw_workspace_regions(*args)
        need(tot == want and regs == regs_want, f"hw worked example {args}: {regs} {tot}")
    # PC does not depend on the slab: the staged footprint is the unstaged one plus aligned PC
    for (m, n, k, b, G) in ((5, 6, 100, 8, 4), (64, 33, 1000, 12, 8), (17, 100, 17, 4, 4)):
        for L in (0, 16, 64):
            r0, t0 = hw_workspace_regions(m, n, k, b, True, True, True, L)
            r1, t1 = hw_workspace_regions(m, n, k, b, True, True, True, L, stage=G)
            need(r1[:-1] == r0 and r1[-1] == ("PC", t0, t0 + 8 * G * m * n) and
                 t1 == t0 + align_up(8 * G * m * n, REGION_ALIGN), f"hw PC {m, n, k, b, G, L}")
    return f"{n_cases} HWGEMM layouts (slab lengths), {len(worked)} worked examples"


@check("§4a workspace")
def cert_workspace():
    """Closed form = sum of aligned regions; regions disjoint, 256-aligned, in order;
    sub-buffer strides 16-B aligned; zero/DIRECT/k=0 rules; monotone in every argument."""
    ms = [0, 1, 15, 16, 17, 100, 257]
    ks = [0, 1, 2, 15, 16, 17, 96, 97, 144, 131008, 131009, 131056, 131057, 196624, 262200]
    bs = [0, 1, 3]
    n_cases = 0
    for A in (16, 64):                                   # v1.13 §4b: both K alignments
        for N in (2, 9, 14, 20):
            for g in sorted({1, 2, N // 2 or 1, N}):
                for mode in (EMULATE, DIRECT):
                    for vec in (VEC_GENERATE, VEC_RESIDENT):
                        for m in ms:
                            for n in ms:
                                for k in ks:
                                    for b in bs:
                                        ws = workspace_size(m, n, k, b, N, g, mode, vec, k_align=A)
                                        regs = region_offsets(m, n, k, b, N, g, mode, vec, k_align=A)
                                        _check_layout(m, n, k, b, N, g, mode, ws, regs, vec, A)
                                        n_cases += 1
    # monotonicity (EMULATE, k >= 1): a planner may price with it
    for N in (2, 14):
        for g in (1, N):
            base = (17, 33, 5, 2)
            ws0 = workspace_size(*base, N, g)
            for i in range(4):
                bigger = list(base)
                bigger[i] += 1
                need(workspace_size(*bigger, N, g) >= ws0, "not monotone")
            if g < N:
                need(workspace_size(*base, N, g + 1) >= ws0, "not monotone in g")
            if N < N_MAX:
                need(workspace_size(*base, N + 1, g) >= ws0, "not monotone in N")
    # Hand-computed worked examples (bytes typed from DESIGN §4a by hand, not
    # from the code): m, n, k all different, b > 1, g < N, k and n not % 16.
    #  (17,33,5,3,N=9,g=2): k^=16 n^=48; sA 102->256 sB 198->256 fA 51->256
    #   fB 99->256 vec 8*119=952->1024 RA 2*3*17*16=1632->1792
    #   RB 2*3*48*16=4608 W 9*3*17*48=22032->22272; total 30720
    #  (1000,3,40,2,N=20,g=7): k^=48 n^=16; sA 4000->4096 sB 12->256
    #   fA 2000->2048 fB 6->256 vec 8*2092=16736->16896 RA 7*2*1000*48=672000
    #   RB 7*2*16*48=10752 W 20*2*1000*16=640000; total 1346304
    #  DIRECT / k = 0 (17,33,0,3): vec 8*(34+66+0+9)=872 -> 1024
    worked = [
        ((17, 33, 5, 3, 9, 2, EMULATE), 30720,
         [("sA", 0, 102), ("sB", 256, 454), ("fA", 512, 563), ("fB", 768, 867),
          ("vec", 1024, 1976), ("RA", 2048, 3680), ("RB", 3840, 8448), ("W", 8448, 30480)]),
        ((1000, 3, 40, 2, 20, 7, EMULATE), 1346304,
         [("sA", 0, 4000), ("sB", 4096, 4108), ("fA", 4352, 6352), ("fB", 6400, 6406),
          ("vec", 6656, 23392), ("RA", 23552, 695552), ("RB", 695552, 706304),
          ("W", 706304, 1346304)]),
        ((17, 33, 5, 3, 9, 2, DIRECT), 1024, [("vec", 0, 952)]),
        ((17, 33, 0, 3, 9, 0, EMULATE), 1024, [("vec", 0, 872)]),
        #  K-empty (k = 1) dispatches to DIRECT: vec 8*(34+66+2+9)=888 -> 1024
        ((17, 33, 1, 3, 9, 0, EMULATE), 1024, [("vec", 0, 888)]),
        ((17, 0, 5, 3, 9, 2, EMULATE), 0, []),
        #  v1.2 RESIDENT (17,33,5,3,N=9,g=2): the GENERATE example without vec (1024):
        #   sA 0 sB 256 fA 512 fB 768 RA 1024..2656 RB 2816..7424 W 7424..29456; 29696
        ((17, 33, 5, 3, 9, 2, EMULATE, VEC_RESIDENT), 29696,
         [("sA", 0, 102), ("sB", 256, 454), ("fA", 512, 563), ("fB", 768, 867),
          ("RA", 1024, 2656), ("RB", 2816, 7424), ("W", 7424, 29456)]),
        ((17, 33, 5, 3, 9, 2, DIRECT, VEC_RESIDENT), 0, []),
        ((17, 33, 0, 3, 9, 0, EMULATE, VEC_RESIDENT), 0, []),
    ]
    for args, want, regs_want in worked:
        need(workspace_size(*args, k_align=16) == want,
             f"worked example {args}: {workspace_size(*args, k_align=16)} != {want}")
        need(region_offsets(*args, k_align=16) == regs_want, f"worked example {args} offsets")
    # v1.13 §4b stage 2, A = 64 (hand-computed from DESIGN §4a / §4b):
    #  (17,33,5,3,N=9,g=2) forced A = 64: k^=64 n^=48; sA 0 sB 256 fA 512 fB 768 vec 1024..1976;
    #   RA 2*3*17*64 = 6528 at 2048 (-> 6656); RB 2*3*48*64 = 18432 at 8704; W 22032 at 27136
    #   (-> 22272); total 49408
    #  (1000,3,200,2,N=20,g=7) AUTO (200 > 96): k^=256 n^=16; sA 4000 at 0; sB 12 at 4096;
    #   fA 2000 at 4352; fB 6 at 6400; vec 8*2412 = 19296 at 6656 (-> 19456); RA 7*2*1000*256 =
    #   3584000 at 26112; RB 7*2*16*256 = 57344 at 3610112; W 640000 at 3667456; total 4307456
    worked64 = [
        ((17, 33, 5, 3, 9, 2, EMULATE), 49408,
         [("sA", 0, 102), ("sB", 256, 454), ("fA", 512, 563), ("fB", 768, 867),
          ("vec", 1024, 1976), ("RA", 2048, 8576), ("RB", 8704, 27136), ("W", 27136, 49168)]),
        ((1000, 3, 200, 2, 20, 7, EMULATE), 4307456,
         [("sA", 0, 4000), ("sB", 4096, 4108), ("fA", 4352, 6352), ("fB", 6400, 6406),
          ("vec", 6656, 25952), ("RA", 26112, 3610112), ("RB", 3610112, 3667456),
          ("W", 3667456, 4307456)]),
    ]
    for args, want, regs_want in worked64:
        need(workspace_size(*args, k_align=64) == want,
             f"A64 example {args}: {workspace_size(*args, k_align=64)} != {want}")
        need(region_offsets(*args, k_align=64) == regs_want, f"A64 example {args} offsets")
    need(workspace_size(1000, 3, 200, 2, 20, 7, k_align=k_align_of(200, "AUTO")) == 4307456 and
         workspace_size(17, 33, 5, 3, 9, 2, k_align=k_align_of(5, "AUTO")) == 30720, "AUTO examples")
    # plan device bytes: (17,33,5,3) RESIDENT 8*(34+66+10+9) = 952; GENERATE / empty 0
    need(plan_device_bytes(17, 33, 5, 3, VEC_RESIDENT) == 952, "plan device bytes")
    need(plan_device_bytes(17, 33, 5, 3) == 0 and plan_device_bytes(0, 33, 5, 3, VEC_RESIDENT) == 0,
         "plan device bytes (GENERATE / empty)")
    # §6j (v1.26) imd_contract_to_pack: the writer's regions, then the guard wg right after W (K6's Shift loads read up
    # to 4 bytes past W's last byte), then tv, tg, tm, ts at 256-aligned offsets. Hand-computed (DESIGN §6j):
    #  (17,33,5,3,N=8,g=2), 51 reader rows of 33: writer as cert_workspace's first example with N = 8: W 8*3*17*48 =
    #   19584 at 8448 (-> 28032); wg 4 at 28032 (W's gap); tv 24*(51+33) = 2016 at 28160 (-> 30208); tg 16*9 = 144
    #   at 30208 (-> 30464); tm 51 at 30464 (-> 30720); ts 16 at 30720; total 30976
    #  the same, both operands packed (post-swap A and B), 99 rows of 17: vec 0..952, W 1024..20608; wg at 20608;
    #   tv 24*116 = 2784 at 20736 (-> 23552); tg 16*5 = 80 at 23552 (-> 23808); tm 99 at 23808 (-> 24064); ts at
    #   24064; total 24320
    #  (16,16,2,1,N=8,g=8), 16 rows of 16, both packed: vec 8*(32+32+4+3) = 568 at 0, W 8*16*16 = 2048 at 768, ending
    #   on a multiple of 256 (2816): wg at 2816 (-> 3072, the one case that adds 256 bytes); tv 24*32 = 768 at 3072
    #   (-> 3840); tg 16*4 = 64 at 3840 (-> 4096); tm 16 at 4096 (-> 4352); ts at 4352; total 4608
    tp_worked = [(((17, 33, 5, 3, 8, 2, 51, 33), {}), 30976,
                  [("wg", 28032, 28036), ("tv", 28160, 30176), ("tg", 30208, 30352), ("tm", 30464, 30515),
                   ("ts", 30720, 30736)]),
                 (((17, 33, 5, 3, 8, 2, 99, 17), {"packed": ("A", "B")}), 24320,
                  [("vec", 0, 952), ("W", 1024, 20608), ("wg", 20608, 20612), ("tv", 20736, 23520), ("tg", 23552, 23632),
                   ("tm", 23808, 23907), ("ts", 24064, 24080)]),
                 (((16, 16, 2, 1, 8, 8, 16, 16), {"packed": ("A", "B")}), 4608,
                  [("vec", 0, 568), ("W", 768, 2816), ("wg", 2816, 2820), ("tv", 3072, 3840), ("tg", 3840, 3904),
                   ("tm", 4096, 4112), ("ts", 4352, 4368)])]
    for (args, kw), want, regs_want in tp_worked:
        regs, total = to_pack_workspace(*args, k_align=16, **kw)
        need(total == want and all(r in regs for r in regs_want), f"to_pack example {args}: {regs} {total}")
    tp_cases = 0
    for N in (2, 8):
        for vec in (VEC_GENERATE, VEC_RESIDENT):
            for packed in ((), ("A",), ("B",), ("A", "B")):
                for m, n, k, b in ((1, 1, 2, 1), (17, 33, 5, 3), (100, 3, 97, 2), (16, 16, 131009, 1), (0, 5, 5, 1)):
                    bmn = b * m * n
                    for rows in sorted({d for d in (1, b, m, n, b * m, bmn) if d and bmn % d == 0} or {0}):
                        regs, total = to_pack_workspace(m, n, k, b, N, 1, rows, bmn // rows if rows else 0, vec, packed)
                        tp_cases += 1
                        if bmn == 0:
                            need(regs == [] and total == 0, "to_pack empty")
                            continue
                        wt = workspace_size(m, n, k, b, N, 1, EMULATE, vec, packed)
                        wend = dict((r[0], r[2]) for r in regs)["W"]
                        need([r[0] for r in regs[-5:]] == ["wg", "tv", "tg", "tm", "ts"] and regs[-5][1:] == (wend, wend + 4)
                             and regs[-4][1] == align_up(wend + 4, 256) and regs[-4][1] - wt in (0, 256), "to_pack order")
                        need(all((r[1] % 256 == 0 or r[0] == "wg") and r[1] >= q[2] for q, r in zip(regs, regs[1:])),
                             "to_pack aligned (wg: right after W), disjoint")
                        need(regs[-5][2] <= total, "K6's word loads past W (up to wg's end) stay inside the workspace")
                        need(total == align_up(regs[-1][2], 256), "to_pack total")
    ex = workspace_size(8192, 8192, 8192, 1, 14, 14)
    return (f"{n_cases} shapes, {len(worked)} hand-computed examples; 8192^3 N=14: {ex / 2**30:.3f} GiB; "
            f"§6j: {tp_cases} imd_contract_to_pack layouts, {len(tp_worked)} hand-computed")


@check("§6b.4 packed layout")
def cert_pack_layout():
    """DESIGN v1.7 §6b.4 (format 1) and §6b.6: pack_bytes = sum of the aligned regions sig,
    flag, res (256-aligned, in order, gaps < 256); res = N b r k_hat + (ceil(r)_16 - r) k_hat;
    every K4 operand pointer into a pack (plane l, batch lambda, row rho, K-chunk c, any
    residue group) 16-byte aligned; the post-swap B role (n_hat = ceil(r)_16 rows per block,
    batch stride r k_hat) reads only inside res; empty packs are 0 bytes; overflow past
    uint64 raises (INVALID_VALUE); the packed workspace (§6b.6) is §4a without sX, fX, RX of
    each packed role. Hand-computed examples."""
    n_cases = 0
    for fmt, A in sorted(PACK_FORMATS.items()):          # v1.13 §4b: formats 1 (A16), 2 (A64)
     for N in (2, 9, 14, 20):
        for b in (0, 1, 3, 7):
            for r in (0, 1, 15, 16, 17, 33):
                for k in (0, 1, 2, 15, 16, 17, 96, 97, 144, 131008, 131009, 131056, 131057, 131072):
                    regs, total = pack_layout(b, r, k, N, fmt)
                    n_cases += 1
                    if b * r * k == 0:
                        need(regs == [] and total == 0 and pack_ws_bytes(b, r, k) == 0,
                             "empty pack")
                        continue
                    kh, nh = ceil_div(k, A) * A, ceil_div(r, 16) * 16
                    lit = {"sig": 2 * b * r, "flag": b * r,
                           "res": N * b * r * kh + (nh - r) * kh}
                    need([x[0] for x in regs] == ["sig", "flag", "res"], "region order")
                    off = 0
                    for name, start, nbytes in regs:
                        need(nbytes == lit[name], f"{name} bytes")
                        need(start == off and start % 256 == 0, f"{name} offset")
                        off = ceil_div(start + nbytes, 256) * 256
                    need(total == off and total - (regs[-1][1] + regs[-1][2]) < 256, "total")
                    res0 = regs[2][1]
                    # every 16-byte K4 access: plane l (any group start g0 = l), batch lambda,
                    # row rho (role B: up to n_hat - 1), K-chunk c
                    for l in sorted({0, 1 % N, N - 1}):
                        for lam in sorted({0, b - 1}):
                            for rho in sorted({0, r - 1, nh - 1}):
                                for c in range(ceil_div(k, K_C_PRIME)):
                                    a = res0 + l * b * r * kh + (lam * r + rho) * kh + c * K_C_PRIME
                                    need(a % A == 0, "K4 pointer alignment (16, or 64 in format 2)")
                                    # v1.13 §4b: the chunk offset keeps the row's 64-B phase
                                    need((a - c * K_C_PRIME) % 64 == a % 64, "chunk phase")
                    # role B: the last byte K4 can read (plane N-1, batch b-1, row n_hat-1,
                    # k_hat-1) is inside res; the bound is tight (the tail is exactly needed)
                    last = res0 + (N - 1) * b * r * kh + ((b - 1) * r + nh - 1) * kh + kh - 1
                    need(last == res0 + lit["res"] - 1, "B-role reads end exactly at the tail")
                    need(pack_ws_bytes(b, r, k) == ceil_div(8 * (r + k + b), 256) * 256, "pack ws")
    # Hand-computed (DESIGN §6b.4 typed by hand):
    #  (b=3, r=17, k=5, N=9): k^=16; sig 102 -> 256; flag 51 -> 256;
    #   res 9*3*17*16 + (32-17)*16 = 7344 + 240 = 7584 -> 7680; total 8192
    #  (1, 1, 1000, 14): k^=1008; sig 2 -> 256; flag 1 -> 256; res 14*1008 + 15*1008 = 29232
    #   -> 29440; total 29952
    #  (2, 32, 16, 2): sig 128 -> 256; flag 64 -> 256; res 2*2*32*16 = 2048; total 2560
    #  format 2 (v1.13 §4b): (3, 17, 5, 9) forced: k^=64; res 9*3*17*64 + 15*64 = 29376 + 960 =
    #   30336 -> 30464; total 30976. (1, 1, 1000, 14) (AUTO: 1000 > 96): k^=1024; res 14*1024 +
    #   15*1024 = 29696; total 30208
    worked = [((3, 17, 5, 9, 1), 8192, [("sig", 0, 102), ("flag", 256, 51), ("res", 512, 7584)]),
              ((1, 1, 1000, 14, 1), 29952, [("sig", 0, 2), ("flag", 256, 1), ("res", 512, 29232)]),
              ((2, 32, 16, 2, 1), 2560, [("sig", 0, 128), ("flag", 256, 64), ("res", 512, 2048)]),
              ((3, 17, 5, 9, 2), 30976, [("sig", 0, 102), ("flag", 256, 51), ("res", 512, 30336)]),
              ((1, 1, 1000, 14, 2), 30208, [("sig", 0, 2), ("flag", 256, 1), ("res", 512, 29696)]),
              ((0, 5, 5, 8, 1), 0, []), ((2, 3, 0, 8, 2), 0, [])]
    for args, want, regs_want in worked:
        regs, total = pack_layout(*args)
        need(total == want and regs == regs_want, f"pack worked example {args}: {regs} {total}")
    need(pack_layout(1, 1, 1000, 14, pack_format_of(k_align_of(1000, "AUTO")))[1] == 30208 and
         pack_layout(3, 17, 5, 9, pack_format_of(k_align_of(5, "AUTO")))[1] == 8192, "AUTO packs")
    need(pack_ws_bytes(3, 17, 5) == 256 and pack_ws_bytes(1, 1, 1000) == 8192, "pack ws examples")
    # overflow: N b r k_hat beyond 2^64
    for args in ((1, 2**40, 2**30, 20, 1), (2**20, 2**20, 2**30, 2, 1), (1, 2**40, 2**30, 20, 2)):
        try:
            pack_layout(*args)
            need(False, f"no overflow for {args}")
        except OverflowError:
            pass
    # §6b.6 packed workspace: (17,33,5,3,N=9,g=2), cert_workspace's example (30720 bytes):
    #  packed A: no sA (256), fA (256), RA (1792): 28416; sB 0 fB 256 vec 512 RB 1536 W 6144
    #  packed B: no sB, fB, RB (4608): 25600; sA 0 fA 256 vec 512 RA 1536 W 3328
    #  both: vec 0, W 1024: 23296
    pw = [(("A",), 28416, [("sB", 0, 198), ("fB", 256, 355), ("vec", 512, 1464),
                           ("RB", 1536, 6144), ("W", 6144, 28176)]),
          (("B",), 25600, [("sA", 0, 102), ("fA", 256, 307), ("vec", 512, 1464),
                           ("RA", 1536, 3168), ("W", 3328, 25360)]),
          (("A", "B"), 23296, [("vec", 0, 952), ("W", 1024, 23056)])]
    for packed, want, regs_want in pw:
        need(workspace_size(17, 33, 5, 3, 9, 2, packed=packed) == want, f"packed ws {packed}")
        need(region_offsets(17, 33, 5, 3, 9, 2, packed=packed) == regs_want,
             f"packed offsets {packed}: {region_offsets(17, 33, 5, 3, 9, 2, packed=packed)}")
    for packed in ((), ("A",), ("B",), ("A", "B")):   # DIRECT / k = 0 / K-empty: unchanged
        for args in ((17, 33, 5, 3, 9, 2, DIRECT), (17, 33, 0, 3, 9, 0), (17, 33, 1, 3, 9, 0)):
            need(workspace_size(*args, packed=packed) == workspace_size(*args), "vec-only rule")
    # §6j (v1.26): imd_contract_to_pack writes every byte of [0, pack_bytes) exactly once: K6P the bytes of no row (the
    # gaps, the tail) and each row's K padding [k, k_hat) in every plane; K6 or K6X a row's sigma, flag and k residues per
    # plane. The two sets partition the pack.
    tp = 0
    for fmt in sorted(PACK_FORMATS):
        for N in (2, 8):
            for b, r, k in ((1, 1, 2), (3, 17, 5), (2, 16, 97), (1, 33, 130), (4, 3, 64)):
                regs, total = pack_layout(b, r, k, N, fmt)
                off = {nm: st for nm, st, _ in regs}
                kh = k_hat_of(k, PACK_FORMATS[fmt])
                cnt = bytearray(total)
                rows_b = set()
                for q in range(b * r):
                    rows_b |= {off["sig"] + 2 * q, off["sig"] + 2 * q + 1, off["flag"] + q}
                    for l in range(N):
                        base = off["res"] + (l * b * r + q) * kh
                        rows_b |= set(range(base, base + k))
                for x in rows_b:
                    cnt[x] += 1
                prep = [x for x in range(total) if x not in rows_b]
                for x in prep:
                    cnt[x] += 1
                need(all(c == 1 for c in cnt), f"to_pack partition {(b, r, k, N, fmt)}")
                need(len(prep) == total - b * r * (3 + N * k), "K6P's bytes")
                tp += 1
    ex = workspace_size(8192, 8192, 8192, 1, 14, 14, packed=("A", "B"))
    return (f"{n_cases} (b, r, k, N) layouts, {len(worked) + len(pw)} hand-computed examples; "
            f"8192^3 N=14 both packed: {ex / 2**30:.3f} GiB workspace; §6j: K6P and the rows partition {tp} packs")


@check("§6g footprint monotone")
def cert_footprint_monotone():
    """DESIGN v1.19 §6g / §6a (NOTES-C1 §4.1): precision phases size their buffers once.
    Published (§6a, from host API 13 on): F1 workspace_size, in-line or with packed roles, is
    nondecreasing in N at every fixed g >= 1, in g in [1, N], and in N with g = 0 (= N); F2
    pack_bytes is nondecreasing in N. Hence C-ws: ws(N, g) <= ws(N_max, g_max) whenever
    g <= g_max and N <= N_max (g = 0 counted as N), and C-pack: pack_bytes(N') <=
    pack_bytes(N_max). Internal facts, NOT ABI (a format change must revisit them): I1 the
    pack's sig and flag offsets and bytes, the res offset and pack_ws_bytes do not depend on
    N, and res(N') lies inside res(N_max) (a prefix of it); I2 the plan device bytes do not
    depend on N or g; I3 packing more roles never increases ws(N, g). And the proof's
    structure, region by region: RA and RB grow with g only, W with N only and is the last
    region, every other §4a region is independent of (N, g)."""
    rng = random.Random(1019)
    roles_sets = [(), ("A",), ("B",), ("A", "B")]
    Ns = range(N_MIN, N_MAX + 1)
    keys = [(N, g) for N in Ns for g in range(0, N + 1)]
    counts = {"ws": 0, "packs": 0}

    def check_ws(m, n, k, b, mode, vec, A):
        tabs = {}
        for packed in roles_sets:
            t = tabs[packed] = {(N, g): workspace_size(m, n, k, b, N, g, mode, vec, packed, A)
                                for N, g in keys}
            counts["ws"] += len(t)
            what = f"(m,n,k,b)=({m},{n},{k},{b}) mode {mode} vec {vec} A={A} packed {packed}"
            for N in Ns:
                need(t[(N, 0)] == t[(N, N)], f"g = 0 is not g = N: {what}")
                for g in range(1, N):
                    need(t[(N, g)] <= t[(N, g + 1)], f"F1 in g at N={N}, g={g}: {what}")
                if N < N_MAX:
                    for g in range(0, N + 1):
                        need(t[(N, g)] <= t[(N + 1, g)], f"F1 in N at N={N}, g={g}: {what}")
            # C-ws, directly (it follows from F1 and g <= N): sampled phase sets
            for _ in range(24):
                Nm = rng.randint(N_MIN, N_MAX)
                gm = rng.randint(1, Nm)
                N = rng.randint(N_MIN, Nm)
                g = rng.randint(0, min(N, gm))
                if g == 0 and N > gm:
                    continue                    # g = 0 counts as N
                need(t[(N, g)] <= t[(Nm, gm)], f"C-ws ({N},{g}) vs ({Nm},{gm}): {what}")
        # I3: a packed role drops sX, fX, RX and adds no region
        for sub in roles_sets:
            for sup in roles_sets:
                if set(sub) < set(sup):
                    need(all(tabs[sup][key] <= tabs[sub][key] for key in keys),
                         f"I3: packing {sup} > {sub} for ({m},{n},{k},{b}) A={A}")

    def check_regions(m, n, k, b, vec, A, packed):
        # the proof's structure: per region, which of (N, g) its bytes grow with
        base = {r[0]: r[2] - r[1] for r in region_offsets(m, n, k, b, 2, 1, EMULATE, vec,
                                                           packed, A)}
        for N in Ns:
            for g in range(1, N + 1):
                regs = region_offsets(m, n, k, b, N, g, EMULATE, vec, packed, A)
                if not regs:
                    continue
                if k > 1:
                    need(regs[-1][0] == "W", "W is not the last region")
                for name, lo, hi in regs:
                    by = hi - lo
                    if name in ("RA", "RB"):
                        need(by == g * base[name], f"{name} not g x its g = 1 bytes")
                    elif name == "W":
                        need(by * 2 == N * base[name], "W not N x its per-modulus bytes")
                    else:
                        need(by == base[name], f"{name} depends on (N, g)")

    ms, ks, bs = (1, 15, 16, 17, 257), (0, 1, 2, 96, 97, 1025, 131009), (0, 1, 3)
    shapes = [(m, n, k, b) for m in ms for n in ms for k in ks for b in bs]
    for m, n, k, b in shapes:
        for vec in (VEC_GENERATE, VEC_RESIDENT):
            for A in (K_ALIGN, K_ALIGN_PAD):
                check_ws(m, n, k, b, EMULATE, vec, A)
        check_ws(m, n, k, b, DIRECT, VEC_GENERATE, None)
    for _ in range(300):    # random shapes, random configurations
        m, n = rng.randint(1, 3000), rng.randint(1, 3000)
        k, b = rng.choice((rng.randint(2, 200), rng.randint(2, 300000))), rng.randint(1, 40)
        check_ws(m, n, k, b, EMULATE, rng.choice((VEC_GENERATE, VEC_RESIDENT)),
                 rng.choice((None, K_ALIGN, K_ALIGN_PAD)))
    for m, n, k, b in ((17, 33, 5, 3), (1000, 3, 200, 2), (257, 1, 131009, 1), (1, 16, 97, 3)):
        for vec in (VEC_GENERATE, VEC_RESIDENT):
            for packed in roles_sets:
                check_regions(m, n, k, b, vec, None, packed)
    # I2: the plan device bytes are a function of the shape and vec_mode alone (§4a)
    need(list(inspect.signature(plan_device_bytes).parameters) == ["m", "n", "k", "b", "vec"],
         "plan_device_bytes takes N or g: revisit I2")

    # F2, I1, C-pack: the pack layout across N (both formats)
    for fmt in sorted(PACK_FORMATS):
        for b in (1, 3, 7):
            for r in (1, 15, 16, 17, 33, 257):
                for k in (2, 15, 16, 17, 96, 97, 1000, 131008, 131009):
                    lays = {N: pack_layout(b, r, k, N, fmt) for N in Ns}
                    counts["packs"] += len(lays)
                    top_regs, top = lays[N_MAX]
                    for N in Ns:
                        regs, total = lays[N]
                        d = {name: (off, nb) for name, off, nb in regs}
                        td = {name: (off, nb) for name, off, nb in top_regs}
                        need(d["sig"] == td["sig"] and d["flag"] == td["flag"],
                             f"I1: sig / flag move with N (b={b} r={r} k={k} fmt {fmt})")
                        need(d["res"][0] == td["res"][0] and d["res"][1] <= td["res"][1],
                             f"I1: res(N={N}) not a prefix of res(N_max)")
                        need(total <= top, "C-pack")
                        if N < N_MAX:
                            need(total <= lays[N + 1][1], f"F2: pack_bytes falls at N={N}")
    # pack_ws_bytes has no N argument (I1)
    need(list(inspect.signature(pack_ws_bytes).parameters) == ["b", "r", "k"],
         "pack_ws_bytes takes N: revisit I1")
    return (f"{counts['ws']} workspace sizes ({len(shapes)} grid shapes + 300 random, every "
            f"(N, g), packed roles, vec modes, A = 16 / 64), {counts['packs']} pack layouts: "
            f"F1, F2, C-ws, C-pack, I1-I3")


# DESIGN §4a table typed literally (independent of _REGIONS / workspace_size).
def _design_region_bytes(m, n, k, b, N, g, A=16):
    kh, nh = ceil_div(k, A) * A, ceil_div(n, 16) * 16
    return {"sA": 2 * b * m, "sB": 2 * b * n, "fA": b * m, "fB": b * n,
            "vec": 8 * (2 * m + 2 * n + 2 * k + 3 * b),
            "RA": g * b * m * kh, "RB": g * b * nh * kh, "W": N * b * m * nh}


def _check_layout(m, n, k, b, N, g, mode, ws, regs, vec=VEC_GENERATE, A=16):
    gg = N if g == 0 else g
    if b * m * n == 0:
        need(ws == 0 and regs == [], "zero-size rule")
        return
    lit = _design_region_bytes(m, n, k, b, N, gg, A)
    res = vec == VEC_RESIDENT     # v1.2: no vec region
    if mode == DIRECT or k <= 1:
        need([r[0] for r in regs] == ([] if res else ["vec"]), "DIRECT/k=0/K-empty rule")
        need(ws == (0 if res else align_up(lit["vec"], 256)), "vec only")
    else:
        order = ["sA", "sB", "fA", "fB", "vec", "RA", "RB", "W"]
        need([r[0] for r in regs] == [x for x in order if not (res and x == "vec")], "region order")
    total, prev_end = 0, 0
    for name, start, end in regs:
        need(end - start == lit[name], f"{name} size {end - start} != DESIGN {lit[name]}")
        need(start % 256 == 0, f"{name} misaligned")
        need(start >= prev_end, f"{name} overlaps")
        need(start == total, "offset = sum of previous aligned sizes")
        total += ceil_div(end - start, 256) * 256
        prev_end = end
    need(total == ws, f"sum {total} != closed form {ws}")
    if mode == EMULATE and k > 1:
        # CUTLASS alignment 16: every operand/aux pointer the K4 launches form
        # (workspace base is 256-aligned, §5) is 16-B aligned: plane (l, lambda)
        # base + row i/j + chunk c*K_c' for A' (RA), B' (RB) and W planes; and (v1.13 §4b, a
        # performance contract) c*K_c' is a multiple of 64.
        off = {r[0]: r[1] for r in regs}
        kh, nh = ceil_div(k, A) * A, ceil_div(n, 16) * 16
        rows_a = sorted({0, 1, m - 1})
        rows_b = sorted({0, 1, nh - 1})
        chunks = range(ceil_div(k, K_C_PRIME))
        for lam in sorted({0, b - 1}):
            for l in sorted({0, gg - 1}):
                for c in chunks:
                    # v1.13 §4b: a chunk start leaves the row's 64-B load phase unchanged
                    need((c * K_C_PRIME) % K_CHUNK_ALIGN == 0, "chunk start 64-B phase")
                    for i in rows_a:
                        need((off["RA"] + ((l * b + lam) * m + i) * kh + c * K_C_PRIME) % A == 0, "A' ptr")
                    for j in rows_b:
                        need((off["RB"] + ((l * b + lam) * nh + j) * kh + c * K_C_PRIME) % A == 0, "B' ptr")
            for l in sorted({0, N - 1}):
                for i in rows_a:
                    need((off["W"] + ((l * b + lam) * m + i) * nh) % 16 == 0, "W ptr")


# ---------------------------------------------------------------------------
# Outputs


def run_checks():
    fails = 0
    for section, fn in CHECKS:
        name = fn.__name__
        try:
            detail = fn()
            print(f"PASS  {section:<45} {name}: {detail}")
        except CertFail as e:
            fails += 1
            print(f"FAIL  {section:<45} {name}: {e}")
        except Exception as e:  # noqa: BLE001
            fails += 1
            print(f"FAIL  {section:<45} {name}: {type(e).__name__}: {e}")
    print(f"{len(CHECKS) - fails}/{len(CHECKS)} certificates passed")
    return fails == 0


def print_table():
    print(f"{'N':>2} {'log2P':>8} {'log2T':>7} {'L32':>3} {'eps_max':>7} "
          f"{'rn_feasible_kmax':>24} {'2sqrt(k)/T k=1e4':>17} {'k=2^17':>9} "
          f"{'sigma RN k<=2^40':>17} {'sigma TRUNC':>13}")
    for N in range(N_MIN, N_MAX + 1):
        c = constants(N)
        kx = rn_feasible_kmax(N)
        kxs = str(kx) if kx < 10**12 else f"2^{math.log2(kx):.2f}"
        srn = shift_bounds(N, KMAX_CERT, RN)
        str_ = shift_bounds(N, KMAX_CERT, TRUNC)
        print(f"{N:>2} {math.log2(c['P']):>8.3f} {math.log2(c['T']):>7.3f} {c['L32']:>3} "
              f"{c['eps_max']:>7} {kxs:>24} {error_guidance(N, 10**4)['guidance']:>17.2e} "
              f"{error_guidance(N, 2**17)['guidance']:>9.2e} "
              f"{'[%d,%d]' % (srn['sigma_min'], srn['sigma_max']):>17} "
              f"{'[%d,%d]' % (str_['sigma_min'], str_['sigma_max']):>13}")


def build_json():
    S = str
    per_n = {}
    for N in range(N_MIN, N_MAX + 1):
        c = constants(N)
        per_n[S(N)] = {
            "moduli": [S(p) for p in c["moduli"]],
            "P": S(c["P"]), "H": S(c["H"]), "T": S(c["T"]),
            "M": [S(x) for x in c["M"]], "q": [S(x) for x in c["q"]], "qs": [S(x) for x in c["qs"]],
            "L32": S(c["L32"]), "Lw": S(c["Lw"]), "Lw_design": S(design_lw(N)),
            "crt_peak": S(c["crt_peak"]), "eps_max": S(c["eps_max"]),
            "rn_feasible_kmax": S(rn_feasible_kmax(N)),
            "rn_budget_sq_kappa1": S((2 * c["T"] - 1)**2),
            "shift_bounds_k_le_2^40": {
                r: {key: S(v) for key, v in shift_bounds(N, KMAX_CERT, r).items()
                    if key in ("sigma_min", "sigma_max", "k_hi")} for r in (RN, TRUNC)},
        }
    emax = constants(N_MAX)["eps_max"]
    return {
        "generator": "spec/params.py",
        "design": "docs/DESIGN.md v1 sections 2-4a",
        "note": "all integers are decimal strings; regenerate with: python3 spec/params.py --json",
        "N_range": [S(N_MIN), S(N_MAX)],
        "moduli": [S(p) for p in REAL_MODULI],
        "K_c": S(K_C), "K_c_prime": S(K_C_PRIME), "F": S(F_BITS),
        "term_max": S(TERM_MAX), "gamma_range": [S(GAMMA_MIN), S(GAMMA_MAX)],
        "region_align": S(REGION_ALIGN), "k_align": S(K_ALIGN), "n_align": S(N_ALIGN),
        "k_chunk_align": S(K_CHUNK_ALIGN),
        "k_align_pad": S(K_ALIGN_PAD), "k_pad64_min": S(K_PAD64_MIN),
        "workspace_regions": [r[0] for r in _REGIONS],
        "pow2_mod": {S(p): [S(t) for t in pow2_table(p, emax)] for p in REAL_MODULI},
        "epilogue_note": ("v = acc + j W in [v_min, v_max]; p = 256: v & 255; else the stored byte is v 2^-32 mod p: "
                          "f = v g + beta (u32), ((f >> 16) + (f >> 24) negc) >> 8 & 255 (cert_pair_epilogue)"),
        "epilogue": {S(p): dict({key: S(v) for key, v in pair_const(p).items()},
                                v_min=S(epilogue_range(p)[0]), v_max=S(epilogue_range(p)[1]))
                     for p in REAL_MODULI},
        "per_N": per_n,
    }


def _limbs(x, count, bits=LIMB):
    """x as `count` little-endian `bits`-bit limbs (asserts that x fits)."""
    if not 0 <= x < 2**(bits * count):
        raise ValueError(f"{x} does not fit {count} x {bits}-bit limbs")
    return [(x >> (bits * i)) & (2**bits - 1) for i in range(count)]


def build_header():
    """C++17 header with the device constant tables (DESIGN §2, §3.2-§3.6, §4, §4a).

    Every value is taken from the functions certified by --check; nothing is typed by
    hand. Per-N tables are indexed by N directly (rows 0..N_MIN-1 are zero), multi-word
    integers are little-endian u32 limbs padded to the N_MAX width, and the per-modulus
    tables are indexed by the modulus position l (0-based, so p_1 is index 0)."""
    max_limbs = constants(N_MAX)["L32"]
    emax = constants(N_MAX)["eps_max"]
    sig_lo = min(shift_bounds(N, KMAX_CERT, r)["sigma_min"]
                 for N in range(N_MIN, N_MAX + 1) for r in (RN, TRUNC))
    sig_hi = max(shift_bounds(N, KMAX_CERT, r)["sigma_max"]
                 for N in range(N_MIN, N_MAX + 1) for r in (RN, TRUNC))
    zero_limbs = [0] * max_limbs

    def u32(x):
        return f"{x}u"

    def u64(x):
        return f"{x}ull"

    def row(xs, fmt, per_line=None):
        items = [fmt(x) for x in xs]
        if per_line is None or len(items) <= per_line:
            return "{" + ", ".join(items) + "}"
        lines = [", ".join(items[i:i + per_line]) for i in range(0, len(items), per_line)]
        return "{\n      " + ",\n      ".join(lines) + "}"

    per_n = {N: constants(N) for N in range(N_MIN, N_MAX + 1)}

    def per_n_rows(fn, empty):
        return [fn(per_n[N]) if N in per_n else empty for N in range(N_MAX + 1)]

    ranges = [epilogue_range(p) for p in REAL_MODULI]
    out = []
    w = out.append
    w("// GENERATED by spec/params.py --emit-header. DO NOT EDIT.")
    w("// Regenerate: python3 spec/params.py --emit-header include/immerdink/detail/constants.hpp")
    w("// (the CMake build regenerates it and a test checks that this committed copy is current).")
    w("//")
    w("// Device constant tables of docs/DESIGN.md v1.1 (§2, §3.2-§3.6, §4, §4a), every value")
    w("// certified by `python3 spec/params.py --check`. Multi-word integers are little-endian")
    w("// u32 limbs padded to kMaxLimbs; per-N rows are indexed by N (rows below kNMin are 0);")
    w("// per-modulus entries are indexed by the 0-based modulus position l (p_1 is index 0).")
    w("// C++17, usable from host and device code (see src/device/constants.cuh).")
    w("#pragma once")
    w("")
    w("#include <cstdint>")
    w("")
    w("namespace imd::constants {")
    w("")
    w(f"inline constexpr int kNMin = {N_MIN};")
    w(f"inline constexpr int kNMax = {N_MAX};")
    w(f"inline constexpr int kLimbBits = {LIMB};")
    w(f"inline constexpr int kMaxLimbs = {max_limbs};          // L32 at N = kNMax")
    w(f"inline constexpr int kF = {F_BITS};                  // §3.2 fraction bits of S")
    w(f"inline constexpr int64_t kKc = {K_C};          // §2 max exact K-chunk (.satfinite)")
    w(f"inline constexpr int64_t kKcPrime = {K_C_PRIME};     // §3.5 chunk length used, floor(K_c/64)*64")
    w(f"inline constexpr int kKChunkAlign = {K_CHUNK_ALIGN};       // v1.13 §4b K_c' multiple (K4 K tile)")
    w(f"inline constexpr int kRegionAlign = {REGION_ALIGN};       // §4a align(x) = ceil(x)_256")
    w(f"inline constexpr int kKAlign = {K_ALIGN};            // §4 k_hat = ceil(k)_A: A = 16 ...")
    w(f"inline constexpr int kKAlignPad = {K_ALIGN_PAD};         // v1.13 §4b ... or 64 (AUTO: k > kKPad64Min)")
    w(f"inline constexpr int64_t kKPad64Min = {K_PAD64_MIN};     // v1.13 §4b AUTO(k) = 64 iff k > 96")
    w(f"inline constexpr int kPackFormatA16 = {PACK_FORMAT_A16};      // §6b.4 format 1: k_hat = ceil(k)_16")
    w(f"inline constexpr int kPackFormatA64 = {PACK_FORMAT_A64};      // v1.13 §4b format 2: k_hat = ceil(k)_64")
    w(f"inline constexpr int kNAlign = {N_ALIGN};            // §4 n_hat = ceil(n)_16")
    w(f"inline constexpr int kGammaMin = {GAMMA_MIN};       // §3.2 ilogb range, finite nonzero FP64")
    w(f"inline constexpr int kGammaMax = {GAMMA_MAX};")
    w(f"inline constexpr uint64_t kTermMax = {u64(TERM_MAX)};  // §3.2 max ceil(x^2 2^F)")
    w(f"inline constexpr int kSigmaMin = {sig_lo};       // §3.2 sigma range, N = 2..20, k <= 2^40, RN+TRUNC")
    w(f"inline constexpr int kSigmaMax = {sig_hi};")
    w(f"inline constexpr int kEpsMax = {emax};             // §3.3 eps_max at N = kNMax (pow2_mod width - 1)")
    w(f"inline constexpr int32_t kModMaskModulus = 256;  // §3.5 p = 256 reduces by v & 255")
    w(f"inline constexpr int kPackW2MaxN = {PACK_W2_MAX_N};         // v1.14 §3.4.1 W(N) = 2 for N <= this, else 3")
    w(f"inline constexpr int kPackXBits2 = {pack_x_bits(2)};         // v1.14 §3.4.1 bitlen |a'| <= this at W = 2")
    w(f"inline constexpr int kPackXBits3 = {pack_x_bits(3)};         // ... and at W = 3")
    w(f"inline constexpr int kPackWeightBytes = {pack_weight_bytes()};    // v1.14 §3.4.1 bytes 0..9 of |a'| (2^0 .. 2^72)")
    w("")
    w("// §3.5 the epilogue's constants of one modulus (pair_const, cert_pair_epilogue). A byte of W is v 2^-32 mod p for odd p:")
    w("//   f = v g + beta (u32),  W = ((f >> 16) + (f >> 24) negc) >> 8 & 255;   add-mod: v = acc + j W_old, j = 2^32 mod p.")
    w("// p = 256: W = v & 255, j = 1 (the other three are 0).")
    w("struct EpiConst {")
    w("  uint32_t g;     // -p^-1 mod 2^32")
    w("  uint32_t beta;  // B / p, B a multiple of p with B - v in [0, 2^32 - 255 (256 - p) 2^16)")
    w("  uint32_t negc;  // -(256 - p) mod 2^32")
    w("  uint32_t j;     // 2^32 mod p")
    w("};")
    w("")
    w("struct Tables {")
    w("  // §2 moduli p_l, l = 0..kNMax-1 (a prefix of length N is used).")
    w("  uint32_t moduli[kNMax];")
    w("  // §3.5 the stored byte of v for v in [epi_vmin, epi_vmax] (add-mod included).")
    w("  EpiConst epi[kNMax];")
    w("  int32_t epi_vmin[kNMax];")
    w("  int32_t epi_vmax[kNMax];")
    w("  // ceil(2^64/p), 0 for p = 256: n mod p = n - p umulhi64(magic64, n) for n < 2^16 (§3.4).")
    w("  uint64_t magic64[kNMax];")
    w("  // §3.4 2^e mod p_l, e = 0..kEpsMax.")
    w("  uint8_t pow2_mod[kNMax][kEpsMax + 1];")
    w("  // Per N (row N): limb count L32 (2P <= 2^(32 L32)), eps_max = floor(log2 T),")
    w("  // P = prod p_l, H = P/2 - 1, T = isqrt(H), M_l = P/p_l,")
    w("  // qs_l = M_l^-1 2^32 mod p_l (without the 2^32 for p = 256): what multiplies a stored byte of W (§3.6).")
    w("  int32_t L32[kNMax + 1];")
    w("  int32_t eps_max[kNMax + 1];")
    w("  uint32_t P[kNMax + 1][kMaxLimbs];")
    w("  uint32_t H[kNMax + 1][kMaxLimbs];")
    w("  uint32_t T[kNMax + 1][kMaxLimbs];")
    w("  uint32_t M[kNMax + 1][kNMax][kMaxLimbs];")
    w("  uint32_t qs[kNMax + 1][kNMax];")
    w("};")
    w("")
    w("// Issue 21 (docs/NOTES-21.md, spec/crt_f64.py): the CRT with the sums in binary64 limbs. K_l = qs_l M_l < P is cut into J limbs of kF64LimbBits bits,")
    w("// s_j = sum_l W_l k_lj (exact in a double), t = floor(fl(S) Pinv - 2^-30), r_j = s_j - t P_j; every entry below is an exact integer except Pinv = fl(1/P).")
    w(f"inline constexpr int kF64LimbBits = {F64_LIMB_BITS};")
    w(f"inline constexpr int kF64MaxJ = {F64_MAX_J};")
    w("struct F64Crt {")
    w("  int32_t J[kNMax + 1];")
    w("  double k[kNMax + 1][kNMax][kF64MaxJ];")
    w("  double Pj[kNMax + 1][kF64MaxJ];")
    w("  double Pinv[kNMax + 1];")
    w("  double thr[kNMax + 1];   // issue 21 K5 exact FP64 finish: fallback threshold on |z~|; 0.0 = not covered (N >= 18)")
    w("};")
    w("")
    w("inline constexpr Tables kTables = {")
    w(f"    /* moduli */ {row(REAL_MODULI, u32, 10)},")
    w("    /* epi */ {")
    for p in REAL_MODULI:
        w(f"      {row(list(pair_const(p).values()), u32)},  // p = {p}")
    w("    },")
    w(f"    /* epi_vmin */ {row([lo for lo, _ in ranges], str, 5)},")
    w(f"    /* epi_vmax */ {row([hi for _, hi in ranges], str, 5)},")
    w(f"    /* magic64 */ {row([mulhi_magic(p) for p in REAL_MODULI], u64, 4)},")
    w("    /* pow2_mod */ {")
    for p in REAL_MODULI:
        w(f"      {row(pow2_table(p, emax), str, 26)},")
    w("    },")
    w(f"    /* L32 */ {row(per_n_rows(lambda c: c['L32'], 0), str)},")
    w(f"    /* eps_max */ {row(per_n_rows(lambda c: c['eps_max'], 0), str)},")
    for name in ("P", "H", "T"):
        w(f"    /* {name} */ {{")
        for N in range(N_MAX + 1):
            v = _limbs(per_n[N][name], max_limbs) if N in per_n else zero_limbs
            w(f"      {row(v, u32)},  // N = {N}")
        w("    },")
    w("    /* M */ {")
    for N in range(N_MAX + 1):
        ms = per_n[N]["M"] if N in per_n else []
        rows_ = [_limbs(x, max_limbs) for x in ms] + [zero_limbs] * (N_MAX - len(ms))
        w(f"      {{  // N = {N}")
        for r in rows_:
            w(f"        {row(r, u32)},")
        w("      },")
    w("    },")
    w("    /* qs */ {")
    for N in range(N_MAX + 1):
        qs = per_n[N]["qs"] if N in per_n else []
        w(f"      {row(qs + [0] * (N_MAX - len(qs)), u32, 20)},  // N = {N}")
    w("    },")
    w("};")
    w("")
    f64 = {N: f64_crt_constants(N) for N in range(N_MIN, N_MAX + 1)}
    pad4 = lambda xs: [float(x) for x in xs] + [0.0] * (F64_MAX_J - len(xs))
    dbl = lambda x: x.hex() if x != 0 else "0.0"
    w("inline constexpr F64Crt kF64Crt = {")
    w(f"    /* J */ {row([f64[N]['J'] if N in f64 else 0 for N in range(N_MAX + 1)], str)},")
    w("    /* k */ {")
    for N in range(N_MAX + 1):
        w(f"      {{  // N = {N}")
        for l in range(N_MAX):
            ks = f64[N]["k"][l] if N in f64 and l < N else []
            w(f"        {row(pad4(ks), dbl)},")
        w("      },")
    w("    },")
    w("    /* Pj */ {")
    for N in range(N_MAX + 1):
        w(f"      {row(pad4(f64[N]['Pj']) if N in f64 else pad4([]), dbl)},  // N = {N}")
    w("    },")
    w(f"    /* Pinv */ {row([f64[N]['Pinv'] if N in f64 else 0.0 for N in range(N_MAX + 1)], dbl)},")
    w(f"    /* thr */ {row([f64[N]['thr'] if N in f64 else 0.0 for N in range(N_MAX + 1)], dbl)},")
    w("};")
    w("")
    tp = {N: to_pack_constants(N) for N in range(N_MIN, TO_PACK_N_MAX + 1)}
    w("// v1.26 §6j (to_pack_constants, cert_to_pack_fixed, cert_to_pack_interval): imd_contract_to_pack's K6. Per N")
    w("// (rows below kNMin are 0): the fixed-point weights w_l = round(2^64 qs_l / p_l) (z = sum_l w_l W_l mod 2^64,")
    w("// PROOFS L8a) and B = b_num / b_den, the bound |e| <= B of z's error (Ahat >= B sqrt(k) 2^-64, computed on the host).")
    w(f"inline constexpr int kToPackNMax = {TO_PACK_N_MAX};")
    w(f"inline constexpr int64_t kToPackKMax = {TO_PACK_K_MAX};")
    w(f"inline constexpr int kToPackEtaExp = {-(TO_PACK_ETA.denominator.bit_length() - 1)};   // eta = 2^-35")
    w(f"inline constexpr int kToPackDCap = {TO_PACK_DCAP};           // d = min(E - E_r, 400)")
    w(f"inline constexpr int kToPackELo = {TO_PACK_E_LO};          // K6 only if every E lies in [ELo, EHi]")
    w(f"inline constexpr int kToPackEHi = {TO_PACK_E_HI};")
    w(f"inline constexpr int kToPackSMinExp = {TO_PACK_S_MIN_EXP};       // pass 1 decides only if s > 2^-700")
    w(f"inline constexpr int kToPackTClamp = {TO_PACK_T_CLAMP};        // t = sigma' - E clamped to [-100, 100]")
    w(f"inline constexpr int kToPackDepthMax = {TO_PACK_DEPTH_MAX};   // depth of K6's sum of squares")
    w("struct ToPack {")
    w("  uint64_t w[kToPackNMax + 1][kToPackNMax];")
    w("  uint64_t b_num[kToPackNMax + 1];")
    w("  uint64_t b_den[kToPackNMax + 1];")
    w("};")
    w("inline constexpr ToPack kToPack = {")
    w("    /* w */ {")
    for N in range(TO_PACK_N_MAX + 1):
        ws_ = tp[N]["w"] if N in tp else []
        w(f"      {row(ws_ + [0] * (TO_PACK_N_MAX - len(ws_)), u64, 4)},  // N = {N}")
    w("    },")
    w(f"    /* b_num */ {row([tp[N]['B'].numerator if N in tp else 0 for N in range(TO_PACK_N_MAX + 1)], u64, 5)},")
    w(f"    /* b_den */ {row([tp[N]['B'].denominator if N in tp else 0 for N in range(TO_PACK_N_MAX + 1)], u64, 5)},")
    w("};")
    w("")
    w("}  // namespace imd::constants")
    return "\n".join(out) + "\n"


def write_if_changed(path, text):
    """Write `text` to `path` unless it already has exactly that content."""
    try:
        with open(path) as f:
            if f.read() == text:
                return False
    except FileNotFoundError:
        pass
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--emit-header", metavar="PATH",
                    help="write the C++ device constant header (DESIGN §2-§4a) to PATH")
    ap.add_argument("--scaled", nargs=3, type=int, metavar=("RES_BITS", "ACC_BITS", "N"))
    args = ap.parse_args(argv)
    if args.emit_header:
        changed = write_if_changed(args.emit_header, build_header())
        print(f"{'wrote' if changed else 'unchanged'} {args.emit_header}")
    if not (args.check or args.table or args.json or args.scaled):
        if args.emit_header:
            return 0
        ap.print_help()
        return 2
    ok = True
    if args.table:
        print_table()
    if args.scaled:
        r, a, n = args.scaled
        print(json.dumps(scaled_constants(r, a, n), indent=1))
    if args.json:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "params_out.json")
        with open(path, "w") as f:
            json.dump(build_json(), f, indent=1, sort_keys=True)
            f.write("\n")
        print(f"wrote {path}")
    if args.check:
        ok = run_checks()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())


# --- Issue 21: the KL operand rule (host/analysis.hpp fused_large, kl_launch), transcribed ---------------------------------
KF_K_HAT_MAX = 1024                   # §4 KF iff k_hat <= this (and not both operands packed)
K4_REFERENCE_SMS = 128                # host/k4_config.hpp kK4ReferenceSms
KL_STRIDED_TABLE = (False, True)      # kKlStridedTable per IMD_TABLE_* (SM89, SM90)
KL_STRIDED_NC_MIN = 64
KL_STARVED_TABLE = (True, True)       # kKlStarvedTable
KL_STARVED_NC_MIN = 4


def pack_pivot(groups, h_step):
    """host/index_map.cpp pack_pivot: groups = (extent, stride) of the row class's fused modes, then L's, first fastest;
    h_step = the first K mode's stride. (along_rows, radix): along rows iff the smallest nonzero |stride| of the groups is
    below |h_step| (or h_step = 0); radix = the extents before that mode."""
    best, radix, best_radix = None, 1, 1
    for e, s in groups:
        if s and (best is None or abs(s) < best):
            best, best_radix = abs(s), radix
        radix *= e
    if best is not None and (h_step == 0 or best < abs(h_step)):
        return True, best_radix
    return False, 1


def kl_launch_shape(along_rows, k_hat, b, rows, radix):
    """(nc, tiles) of kl_launch with the production tile (lg_rows -1): along rows 8 rows x 512 k, else tk = pow2 >= k_hat in
    [64, 4096]."""
    lg_tk = 9 if along_rows else min(12, max(6, (k_hat - 1).bit_length()))
    th = 4096 >> lg_tk
    nc = -(-k_hat // (1 << lg_tk))
    D = b * rows // radix
    return nc, radix * -(-D // th)


def fused_large(emulates, k_hat, packed, b, m, n, pivot, table=0, sms=0):
    """The KL operand mask (bit 0 A, bit 1 B, post-swap) of host/analysis.hpp fused_large(e, table, sms). pivot: the post-swap
    (along_rows, radix) of A and B; table out of range: the v1.6 rule (KL for every in-line operand without KF)."""
    if not emulates or (k_hat <= KF_K_HAT_MAX and packed != 3):
        return 0
    mask = 3 & ~packed
    ok = 0 <= table < len(KL_STRIDED_TABLE)
    strided, starved = ok and KL_STRIDED_TABLE[table], ok and KL_STARVED_TABLE[table]
    sms = sms if sms > 0 else K4_REFERENCE_SMS
    for x in (0, 1):
        along, radix = pivot[x]
        if not (mask >> x) & 1 or not along:
            continue
        nc, tiles = kl_launch_shape(True, k_hat, b, n if x else m, radix)
        if (strided and nc >= KL_STRIDED_NC_MIN) or (starved and nc >= KL_STARVED_NC_MIN and 2 * tiles <= sms):
            mask &= ~(1 << x)
    return mask
