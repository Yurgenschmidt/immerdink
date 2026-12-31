#!/usr/bin/env python3
"""IMD_HWGEMM performance model in the planning API (DESIGN v1.21 §6i.5, issue #75), GPU-free.

    python3 tests/test_hw_perf.py [--host-lib build/libimmerdink_host.so]

What this checks. ehrenfest plans memory and speed from libimmerdink_host alone, so a HWGEMM
call must have a prediction (imd_perf_predict) and ranked candidates (imd_perf_rank):
  1. the phases: one per kind (K0, "HWGEMM pack A" / "B", "HWGEMM gemm"), launches S (the
     GEMM: S x chunks), kernel_launches = the lowering's, flops_eq = 2bmnk with the true k;
  2. an uncalibrated class (every shipped file so far) is the roofline max(bytes / peak
     DRAM, flops / peak) + launches x direct.launch, flagged in uncalibrated_phases with a
     zero-width interval: recomputed here by hand from the §6i.5 feature definitions;
  3. a calibrated GEMM (hw_family + hw_gemm.* keys) is launch + call + max(flop + wave + own,
     byte), the tile from the family's rule; the file round-trips through format / parse and
     a file without HW keys formats exactly as before (no hw_ text);
  4. slabs: hw_slab / hw_slabs reported, the error bound grows with S;
  5. rank: the modes mask, k_slabs (one candidate per distinct slab length), FIT_SLAB (the
     largest multiple-of-16 slab that fits the budget, and L + 16 does not), mode / k_slab
     reported, DIRECT / HWGEMM candidates have no N.
The expected numbers are written from the definitions, not from the library's own code.
"""

import argparse
import math
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "python"))
from immerdink import host  # noqa: E402

FAILS = []


def check(cond, what):
    if not cond:
        FAILS.append(what)
        print(f"FAIL  {what}")


def close(a, b, rel=1e-9):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-300)


def up16(x):
    return (x + 15) // 16 * 16


def roofline_gemm(cal, m, n, k, b, tm, tn, packed_rows, slabs, beta=False, csec=1):
    """The §6i.5 GEMM roofline: (time_s, bytes, flops); slabs = [len_s]."""
    meta, p = cal.meta, cal.params
    hat = sum(up16(x) for x in slabs)
    tiles = b * math.ceil(m / tm) * math.ceil(n / tn)
    flops = tiles * 2 * tm * tn * hat
    ab = 0
    for rows, packed in ((m, packed_rows[0]), (n, packed_rows[1])):
        ab += 8 * b * rows * (hat if packed else k)
    S = len(slabs)
    cbytes = 8 * b * m * n * (S + S - 1 + (1 if beta else 0)) * csec
    nbytes = ab + cbytes
    peak = meta["peak_fp64_flops_per_s"]
    launches = S
    t = max(nbytes / meta["peak_dram_bytes_per_s"], flops / peak) + \
        p["direct.launch"] * 1e-9 * launches
    return t, nbytes, flops


def test_affine_roofline(lib, cal):
    m, n, k = 200, 300, 100
    pr = host.predict("ik,jk->ij", dict(i=m, j=n, k=k), N=8, mode="HWGEMM", regime="BURST",
                      lib=lib)
    check(pr.status == "SUCCESS" and pr.dispatch == "HWGEMM", f"affine status {pr.status}")
    check([q.name for q in pr.phases] == ["HWGEMM gemm"], f"affine phases {pr.phases}")
    check(pr.workspace_bytes == 0 and pr.kernel_launches == 1, "affine workspace / launches")
    check(pr.flops_eq == 2 * m * n * k, "affine flops_eq")
    check(pr.hw_tile == 2 and pr.hw_slab == k and pr.hw_slabs == 1,
          f"affine tile {pr.hw_tile} L {pr.hw_slab} S {pr.hw_slabs}")
    check(pr.uncalibrated_phases == 1 and pr.phases[0].uncalibrated, "affine uncalibrated bit")
    t, nb, fl = roofline_gemm(cal, m, n, k, 1, 64, 64, (False, False), [k])
    g = pr.phases[0]
    check(close(g.time_s, t) and close(g.bytes, nb) and close(g.ops, fl),
          f"affine roofline {g.time_s} / {g.bytes} / {g.ops}, want {t} / {nb} / {fl}")
    check(g.lo_s == g.time_s == g.hi_s, "affine roofline interval [t, t]")
    check(pr.power_w == 0, "no HWGEMM power model")
    # beta != 0: C read once more
    pb = host.predict("ik,jk->ij", dict(i=m, j=n, k=k), N=8, mode="HWGEMM", regime="BURST",
                      beta=True, lib=lib)
    check(close(pb.phases[0].bytes, nb + 8 * m * n), "beta reads C")
    print("ok    affine roofline")


def test_packed_slabs(lib, cal):
    # A = 5 x 100 at i*2 + k*10 (no unit stride): packed; B, C affine. k_slab 32: L 32, S 4.
    m, n, k = 5, 6, 100
    ext = dict(i=m, j=n, k=k)
    strides = ([2, 10], None, None)
    base = host.predict("ik,jk->ij", ext, strides=strides, N=8, mode="HWGEMM", regime="BURST",
                        lib=lib)
    pr = host.predict("ik,jk->ij", ext, strides=strides, N=8, mode="HWGEMM", regime="BURST",
                      k_slab=32, lib=lib)
    lw = host.lowering("ik,jk->ij", ext, strides=strides, N=8, mode="HWGEMM", k_slab=32, lib=lib)
    names = [q.name for q in pr.phases]
    check(names == ["K0 vec", "HWGEMM pack A", "HWGEMM gemm"], f"packed phases {names}")
    check(pr.hw_slab == 32 and pr.hw_slabs == 4, f"slab L {pr.hw_slab} S {pr.hw_slabs}")
    check(pr.kernel_launches == lw.kernel_launches == 1 + 4 * 2,
          f"launches {pr.kernel_launches} / {lw.kernel_launches}")
    check(pr.phase("HWGEMM pack A").launches == 4 and pr.phase("HWGEMM gemm").launches == 4,
          "per-slab launches")
    check(pr.workspace_bytes == lw.workspace_bytes, "workspace = lowering's")
    slabs = [32, 32, 32, 4]
    pa = pr.phase("HWGEMM pack A")
    # pack: sector bytes (source rows-fastest? A is i*2 + k*10: k is not the fast index along
    # rows... read either way: the written bytes are exact) + written 8 m sum ceil16
    written = 8 * m * sum(up16(x) for x in slabs)
    check(pa.x[2] == written, f"pack written {pa.x[2]}, want {written}")
    check(pa.x[1] in (8 * m * k, 4 * 8 * m * k), f"pack sector bytes {pa.x[1]}")
    check(pa.uncalibrated and pr.phase("HWGEMM gemm").uncalibrated, "packed uncalibrated bits")
    t, nb, fl = roofline_gemm(cal, m, n, k, 1, 64, 64, (True, False), slabs)
    g = pr.phase("HWGEMM gemm")
    check(close(g.bytes, nb) and close(g.ops, fl), f"slab gemm {g.bytes} / {g.ops}, want {nb} / {fl}")
    check(pr.err_bound > base.err_bound > 0, "slab error bound grows with S")
    print("ok    packed + slabs")


def test_shared(lib):
    """Free indices as batches (§6i.2): xay is packed once for the b = 3 batches of j and read from
    memory once; jxyi, in place, has its three batches."""
    ext = dict(x=8, y=8, a=64, i=64, j=3)
    b, m, n, k = 3, 64, 64, 64
    pr = host.predict("xay,jxyi->aji", ext, N=8, mode="HWGEMM", regime="BURST", lib=lib)
    names = [q.name for q in pr.phases]
    check(names == ["K0 vec", "HWGEMM pack A", "HWGEMM gemm"], f"shared phases {names}")
    check(pr.flops_eq == 2 * b * m * n * k, "shared flops_eq")
    check(pr.phase("HWGEMM pack A").x[2] == 8 * m * k, "one copy of the shared operand")
    want = 8 * m * k + 8 * b * n * k + 8 * b * m * n
    check(close(pr.phase("HWGEMM gemm").bytes, want), f"gemm {pr.phase('HWGEMM gemm').bytes}, want {want}")
    print("ok    shared operand")


def calibrated(lib):
    """The shipped calibration plus HW keys (hw_family 90)."""
    text = host.Calibration.default(lib).format()
    check("hw_" not in text, "a calibration without HW keys formats without hw_ text")
    add = ("hw_family = 90\npeak_fp64_tc_flops_per_s = 6.7e13\n"
           "hw_pack.launch = 2000\nhw_pack.sector = 0.0004\nhw_pack.write = 0.0003\n"
           "hw_pack.chain = 0.01\n"
           "hw_gemm.launch = 3000\nhw_gemm.flop = 2e-5\nhw_gemm.wave = 1e-5\n"
           "hw_gemm.byte = 0.0003\nhw_gemm.own = 1e-6\nhw_gemm.call = 500\n"
           "band.hw_gemm = 0.9 1.2\n")
    cal = host.Calibration.parse(text + add, lib)
    again = host.Calibration.parse(cal.format(), lib)
    check(again.format() == cal.format(), "HW keys round-trip")
    check("hw_family = 90" in cal.format() and "band.hw_gemm" in cal.format() and
          "band.hw_pack" not in cal.format(), "HW keys formatted (absent band not written)")
    return cal


def test_calibrated(lib):
    cal = calibrated(lib)
    p = cal.params
    m, n, k = 200, 300, 100
    pr = host.predict("ik,jk->ij", dict(i=m, j=n, k=k), N=8, mode="HWGEMM", regime="BURST",
                      calib=cal, lib=lib)
    check(pr.uncalibrated_phases == 0, f"calibrated bits {pr.uncalibrated_phases}")
    sms = cal.meta["sm_count"]
    # family 90: every tile needs one round, so the smallest wins
    tm = tn = 64
    check(pr.hw_tile == 2, f"tile {pr.hw_tile}, want 2")
    tiles = math.ceil(m / tm) * math.ceil(n / tn)
    hat = up16(k)
    flop = tiles * 2 * tm * tn * hat
    idle = (math.ceil(tiles / sms) * sms - tiles) * 2 * tm * tn * hat
    nbytes = 8 * (m * k + n * k) + 8 * m * n
    ns = p["hw_gemm.launch"] + p["hw_gemm.call"] + max(
        p["hw_gemm.flop"] * 1.172 * flop + p["hw_gemm.wave"] * idle, p["hw_gemm.byte"] * nbytes)
    g = pr.phases[0]
    check(close(g.time_s, ns * 1e-9), f"calibrated gemm {g.time_s}, want {ns * 1e-9}")
    check(close(g.lo_s, 0.9 * g.time_s) and close(g.hi_s, 1.2 * g.time_s), "hw_gemm band")
    check(close(g.bound_s, max(nbytes / cal.meta["peak_dram_bytes_per_s"], flop / 6.7e13)),
          "bound with the FP64 tensor-core peak")
    check(close(g.ops, flop), "the tile's time factor is not part of the work")
    print("ok    calibrated")


def test_route(lib):
    """§6i.7 routing on family 90: a fully affine call runs the own kernel, and so pays the own
    feature (hw_gemm.own x the tile flops), exactly when k >= 16 on the 128x128 tile and
    k >= 1024 on 64x128, and always on 128x64, which k = 16 to 64 takes instead of 128x128. Two calibrations that differ only in hw_gemm.own: the times differ by that much
    times the flops from that k on and not below. Without the price of memory: the model takes the larger of the
    tiles' time and the bytes' time, and at k = 16 the bytes of C would hide the term."""
    text = calibrated(lib).format()
    text, found = re.subn(r"(?m)^hw_gemm\.byte = .*$", "hw_gemm.byte = 1e-9", text)
    check(found == 1, "byte key formatted")
    cal = host.Calibration.parse(text, lib)
    check("hw_gemm.own = 1e-06" in text or "hw_gemm.own = 1e-6" in text, "own key formatted")
    key = "hw_gemm.own = 1e-06" if "hw_gemm.own = 1e-06" in text else "hw_gemm.own = 1e-6"
    cal2 = host.Calibration.parse(text.replace(key, "hw_gemm.own = 3e-06"), lib)
    sms = host.Calibration.parse(text, lib).meta["sm_count"]
    seen = set()
    for m, k in ((m, k) for m in (1024, 2048, 4096) for k in (8, 16, 64, 65, 128, 512, 1008, 1024, 2048)):
        n = m
        t = []
        for c in (cal, cal2):
            pr = host.predict("ik,jk->ij", dict(i=m, j=n, k=k), N=8, mode="HWGEMM", regime="BURST",
                              calib=c, lib=lib)
            t.append((pr.phases[0].time_s, pr.hw_tile))
        tile = t[0][1]
        check(tile in (0, 1, 3) and tile == rule_tile(m, n, 1, sms, k), f"tile {tile} of {m} x {n} on family 90")
        routed = tile == 3 or k >= (16 if tile == 0 else 1024)
        seen.add((tile, routed))
        tm, tn = TILE_SHAPES[tile][:2]
        flop = -(-m // tm) * -(-n // tn) * 2 * tm * tn * up16(k)
        want = 2e-6 * flop * 1e-9 if routed else 0.0
        check(close(t[1][0] - t[0][0], want, 1e-6) if routed else t[1][0] == t[0][0],
              f"k {k}: own term {t[1][0] - t[0][0]}, want {want}")
    check(len(seen) == 5, f"two tiles on both sides of their limit, and 128x64: {seen}")
    print("ok    route")


def test_32x64(lib):
    """The 32x64 tile on 132 SMs: the time with its factor 1.4 and the own kernel's term, also below
    64x64's k limit; with K slabs the rule sees the slab's length."""
    text = calibrated(lib).format()
    sms = host.Calibration.parse(text, lib).meta["sm_count"]
    cal = host.Calibration.parse(text.replace(f"sm_count = {sms}\n", "sm_count = 132\n"), lib)
    p = cal.params
    for m, n, k in ((512, 512, 256), (250, 200, 1000)):
        pr = host.predict("ik,jk->ij", dict(i=m, j=n, k=k), N=8, mode="HWGEMM", regime="BURST", calib=cal, lib=lib)
        check(pr.hw_tile == 4, f"tile of {m} x {n} x {k}: {pr.hw_tile}")
        tiles, one = math.ceil(m / 32) * math.ceil(n / 64), 2 * 32 * 64 * up16(k)
        flop = tiles * one
        ns = p["hw_gemm.launch"] + p["hw_gemm.call"] + (p["hw_gemm.flop"] * 1.4 + p["hw_gemm.own"]) * flop + \
            p["hw_gemm.wave"] * (132 - tiles) * one
        g = pr.phases[0]
        check(close(g.time_s, ns * 1e-9) and close(g.ops, flop), f"32x64 {m} x {n} x {k}: {g.time_s}, want {ns * 1e-9}")
    for slab, want in ((0, 4), (512, 4), (256, 4), (240, 2), (64, 2)):
        pr = host.predict("ik,jk->ij", dict(i=512, j=512, k=4096), N=8, mode="HWGEMM", regime="BURST", calib=cal,
                          k_slab=slab, lib=lib)
        check(pr.hw_tile == want, f"512 x 512 x 4096 in slabs of {slab}: tile {pr.hw_tile}, want {want}")
    print("ok    32x64")


def rule_tile(m, n, b, sms, k=0):
    """DESIGN §6i.7's tile rule, from its text (a call that can run on the own kernel)."""
    if k >= 256 and math.ceil(m / 32) * math.ceil(n / 64) * b <= sms:
        return 4  # 32x64: all of C in one round of it
    cost = {}
    for t, tm, tn, clock, power in ((0, 128, 128, 10, 16), (1, 64, 128, 10, 18), (3, 128, 64, 10, 20), (2, 64, 64, 11, 22)):
        tiles = -(-m // tm) * -(-n // tn) * b
        x = -(-tiles // sms) * sms * tm * tn * 1024 // (m * n * b)
        y = tiles * tm * tn * 1024 // (m * n * b)
        cost[t] = x * max(2 * clock * x, power * (y + 1024))
    best = min(cost, key=cost.get)  # a tie: the first of this order, the larger tile
    return 3 if best == 0 and 16 <= k <= 64 else best  # short k: two blocks per SM


def test_tiles(lib):
    """The tile of the family-90 rule on 132 SMs (H100, H200): the measured shapes, a C stored
    column by column (no other tile than the same C stored by rows: the lowering puts C's fastest
    index on n), and random shapes against the rule written out above."""
    text = calibrated(lib).format()
    sms = host.Calibration.parse(text, lib).meta["sm_count"]
    cal = host.Calibration.parse(text.replace(f"sm_count = {sms}\n", "sm_count = 132\n"), lib)
    check(cal.meta["sm_count"] == 132, "sm_count 132")

    def tile(m, n, b=1, k=2048, spec=None):
        spec = spec or ("lik,ljk->lij" if b > 1 else "ik,jk->ij")
        ext = dict(i=m, j=n, k=k, **(dict(l=b) if b > 1 else {}))
        return host.predict(spec, ext, N=8, mode="HWGEMM", regime="BURST", calib=cal, lib=lib).hw_tile

    check(tile(1536, 1536, k=1000) == 1, "1536 x 1536 below the limit of the split")
    for m, n, b, want in ((1536, 1536, 1, 0), (1024, 1024, 1, 1), (256, 256, 1, 4), (4096, 4096, 1, 0),
                          (3000, 3000, 1, 0), (64, 589824, 1, 1), (589824, 64, 1, 3), (8192, 64, 1, 2), (1024, 1024, 16, 0),
                          (89, 85, 463, 0), (512, 512, 1, 4), (1792, 256, 1, 2), (1764, 128, 1, 4), (64, 64, 66, 4)):
        check(tile(m, n, b) == want, f"tile of {m} x {n} ({b}): {tile(m, n, b)}, want {want}")
    check(tile(589824, 64, spec="ik,jk->ji") == 1, "C stored by columns: the GEMM is 64 x 589824")
    check([tile(512, 512, k=k) for k in (16, 255, 256)] == [2, 2, 4], "32x64 from k = 256")
    check(tile(512, 520) == 2 and tile(544, 512) == 2, "32x64 only up to one tile per SM")  # 144 and 136 tiles
    check([tile(4096, 4096, k=k) for k in (15, 16, 64, 65)] == [0, 3, 3, 0], "128x64 for k = 16 to 64")
    check([tile(1536, 1536, k=k) for k in (16, 64)] == [1, 1], "short k: only where 128x128 was")
    check(tile(3000, 2048, k=64, spec="ik,jk->ji") == 3, "short k, C stored by columns")  # the lowering swaps the operands
    rng = random.Random(75)
    for _ in range(300):
        m, n, b, k = (int(2 ** rng.uniform(1, top)) for top in (11, 11, 5, 11))
        check(tile(m, n, b, k) == rule_launches(m, n, b, k, 132)[0], f"tile of {m} x {n} x {k} ({b}): {tile(m, n, b, k)}")
    seen = set()
    for _ in range(300):
        m, n, b = (int(2 ** rng.uniform(1, top)) for top in (13, 13, 8))  # no extent 1: see below
        got = tile(m, n, b, k=80)
        seen.add(got)
        check(got == rule_tile(m, n, b, 132, 80), f"tile of {m} x {n} ({b}): {got}")
    # n = 1: j is dropped, C's fastest index is i, so the lowering swaps the operands
    check(tile(704, 1, 44, k=16) == rule_tile(1, 704, 44, 132) != rule_tile(704, 1, 44, 132), "n = 1")
    check(seen == {0, 1, 2, 3}, f"random shapes reach every tile: {seen}")
    print("ok    tile rule")


TILE_SHAPES = ((128, 128, 10, 16), (64, 128, 10, 18), (64, 64, 11, 22), (128, 64, 10, 20), (32, 64, 13, 31))


def rule_launches(m, n, b, k, sms):
    """DESIGN §6i.7's launches of one GEMM on the own kernel, from its text: (tile, columns of the second launch, its tile).
    From k = 1024 on the last round is split off if all but its columns, on any tile, and the rest in one round of 32x64 or
    64x64 are 1/16 faster than the call with its narrow last columns. A call of one round is split from k = 2048 on only."""
    t0 = rule_tile(m, n, b, sms, k)
    r0 = rule_narrow(m, n, b, t0, sms) if t0 != 4 else 0
    plan = (t0, r0, 2)
    if k < 1024 or t0 == 4 or b > sms:
        return plan
    if k < 2048 and -(-m // TILE_SHAPES[t0][0]) * -(-n // TILE_SHAPES[t0][1]) * b <= sms:
        return plan
    U = m * n * b

    def time(t, cols):
        if cols <= 0:
            return 0
        tm, tn, clock, power = TILE_SHAPES[t]
        tiles = -(-m // tm) * -(-cols // tn) * b
        x = -(-tiles // sms) * sms * tm * tn * 1024 // U
        y = tiles * tm * tn * 1024 // U
        return math.isqrt(x * max(2 * clock * x, power * (y + m * cols * b * 1024 // U)) * 4096)

    best, least = plan, (time(t0, n - r0) + time(2, r0)) * 15 // 16
    for t in (0, 1, 3, 2):
        tm, tn = TILE_SHAPES[t][:2]
        col = -(-m // tm) * b
        cols = (-(-col * -(-n // tn) // sms) - 1) * sms // col * tn
        if not 0 < cols < n:
            continue
        for u in (4, 2):
            um, un = TILE_SHAPES[u][:2]
            if -(-m // um) * -(-(n - cols) // un) * b <= sms and time(t, cols) + time(u, n - cols) < least:
                best, least = (t, n - cols, u), time(t, cols) + time(u, n - cols)
    return best


def test_last_round(lib):
    """§6i.7 the split of a mostly empty last round on 132 SMs (family 90): the tile, the launches and the tiles' work of the
    prediction, and the launches of the lowering for the H100 table, for the measured shape and random ones."""
    text = calibrated(lib).format()
    sms = host.Calibration.parse(text, lib).meta["sm_count"]
    cal = host.Calibration.parse(text.replace(f"sm_count = {sms}\n", "sm_count = 132\n"), lib)
    kw = dict(N=8, mode="HWGEMM", lib=lib)

    def launches(m, n, b, k):
        spec, ext = "lik,ljk->lij" if b > 1 else "ik,jk->ij", dict(i=m, j=n, k=k, **(dict(l=b) if b > 1 else {}))
        pr = host.predict(spec, ext, regime="BURST", calib=cal, **kw)
        lw = host.lowering(spec, ext, table_id=1, sm_count=132, **kw)
        want = rule_launches(lw.m, lw.n, lw.b, k, 132)
        work = sum(-(-lw.m // TILE_SHAPES[t][0]) * -(-cols // TILE_SHAPES[t][1]) * lw.b * 2 * TILE_SHAPES[t][0] * TILE_SHAPES[t][1]
                   for t, cols in ((want[0], lw.n - want[1]), (want[2], want[1]))) * up16(k)
        g = pr.phase("HWGEMM gemm")
        check(pr.hw_tile == want[0] and g.launches == lw.kernel_launches == 1 + (want[1] > 0) and close(g.ops, work),
              f"{m} x {n} x {k} ({b}): tile {pr.hw_tile}, launches {g.launches} / {lw.kernel_launches}, work {g.ops}; want {want}, {work}")
        return want

    check(launches(1536, 1536, 1, 1536) == (0, 128, 4), "1536 x 1536: 1408 columns of 128x128, 128 of 32x64")
    check(launches(1536, 1536, 1, 1008) == (1, 0, 2), "short k is not split")
    check(launches(1024, 1024, 1, 8192) == (1, 0, 2), "1024 x 1024 is not split")
    check(launches(70, 2517, 2, 1024)[2] == 2 and launches(1083, 1231, 1, 2048) == (1, 335, 2), "one round: from k = 2048 on")
    rng, split = random.Random(77), 0
    for _ in range(400):
        m, n = (int(rng.uniform(64, 4200)) for _ in range(2))
        split += launches(m, n, rng.choice((1, 1, 1, 2, 5)), rng.choice((512, 1024, 2048, 3000)))[2] == 4
    check(split >= 20, f"random shapes split {split} times")
    # not split: a staged C (K0, one GEMM, one copy), and slabs of 512, whatever k (8 GEMMs); the tile rule's 64x128 in both, where
    # the split would take 128x128 and a second launch
    check(rule_launches(256, 640, 16, 1024, 132)[:2] == rule_launches(1536, 1536, 1, 4096, 132)[:2] == (0, 128), "both would split")
    for spec, ext, slab, tile, want in (("lik,ljk->ijl", dict(l=16, i=256, j=640, k=1024), 0, rule_tile(256, 640, 16, 132, 1024), 3),
                                        ("ik,jk->ij", dict(i=1536, j=1536, k=4096), 512, rule_tile(1536, 1536, 1, 132, 512), 8)):
        lw = host.lowering(spec, ext, table_id=1, sm_count=132, k_slab=slab, **kw)
        pr = host.predict(spec, ext, regime="BURST", calib=cal, k_slab=slab, **kw)
        check(lw.kernel_launches == pr.kernel_launches == want and pr.hw_tile == tile,
              f"{spec} slab {slab}: launches {lw.kernel_launches} / {pr.kernel_launches}, want {want}; tile {pr.hw_tile}, want {tile}")
    print(f"ok    last round ({split} of 400 random shapes with a second launch on 32x64)")


def rule_narrow(m, n, b, tile, sms):
    """DESIGN §6i.7's narrow last columns, from its text: r = n mod 128 (128-wide tile,
    n >= 128, 0 < r <= 64, more than one round), split iff sqrt(a) + sqrt(b) < 63/64 sqrt(c)
    with the tile rule's T^2 per launch."""
    tm, tn = TILE_SHAPES[tile][:2]
    r = n % 128
    if tn != 128 or n < 128 or r == 0 or r > 64 or -(-m // tm) * -(-n // tn) * b <= sms:
        return 0
    U = m * n * b

    def cost(t, cols):
        sm, sn, clock, power = TILE_SHAPES[t]
        tiles = -(-m // sm) * -(-cols // sn) * b
        x = -(-tiles // sms) * sms * sm * sn * 1024 // U
        y = tiles * sm * sn * 1024 // U
        u = m * cols * b * 1024 // U
        return x * max(2 * clock * x, power * (y + u))

    a, bb = 4096 * cost(tile, n - r), 4096 * cost(2, r)
    d = 3969 * cost(tile, n) - a - bb
    return r if d > 0 and 4 * a * bb < d * d else 0


def test_narrow(lib):
    """§6i.7 the narrow last columns on 132 SMs (family 90): one more GEMM launch in the
    prediction and in the lowering for the H100 table; the GEMM phase's work is the two
    launches' tiles. Random shapes against the rule written out above."""
    text = calibrated(lib).format()
    sms = host.Calibration.parse(text, lib).meta["sm_count"]
    cal = host.Calibration.parse(text.replace(f"sm_count = {sms}\n", "sm_count = 132\n"), lib)
    b, m, n, k = 700, 128, 700, 80  # freebatch's GEMM: 5 columns of 128x128, then 60 of 64x64
    spec, ext = "lik,ljk->lij", dict(l=b, i=m, j=n, k=k)
    pr = host.predict(spec, ext, N=8, mode="HWGEMM", regime="BURST", calib=cal, lib=lib)
    g = pr.phase("HWGEMM gemm")
    check(pr.hw_tile == 0 and pr.kernel_launches == 2 and g.launches == 2,
          f"narrow: tile {pr.hw_tile}, launches {pr.kernel_launches} / {g.launches}")
    flop = (b * 5 * 2 * 128 * 128 + b * 2 * 2 * 64 * 64) * up16(k)
    check(close(g.ops, flop), f"narrow gemm work {g.ops}, want {flop}")
    lw = host.lowering(spec, ext, N=8, mode="HWGEMM", table_id=1, sm_count=132, lib=lib)
    l0 = host.lowering(spec, ext, N=8, mode="HWGEMM", lib=lib)
    check(lw.kernel_launches == 2 and l0.kernel_launches == 1,
          f"lowering launches {lw.kernel_launches} (H100 table) / {l0.kernel_launches} (RTX 4090)")
    rng = random.Random(76)
    split = 0
    for _ in range(300):
        m, n, b = (int(2 ** rng.uniform(1, top)) for top in (12, 12, 9))
        n = n // 128 * 128 + rng.choice((1, 17, 60, 64, 65, 100)) if n >= 128 else n
        spec = "lik,ljk->lij" if b > 1 else "ik,jk->ij"
        k = rng.choice((16, 80))  # short k takes 128x64 tiles, which have no narrow columns
        ext = dict(i=m, j=n, k=k, **(dict(l=b) if b > 1 else {}))
        lw = host.lowering(spec, ext, N=8, mode="HWGEMM", table_id=1, sm_count=132, lib=lib)
        want = rule_narrow(lw.m, lw.n, lw.b, rule_tile(lw.m, lw.n, lw.b, 132, k), 132)
        split += want > 0
        check(lw.kernel_launches == 1 + (want > 0),
              f"launches of {m} x {n} ({b}): {lw.kernel_launches}, narrow {want}")
    check(split >= 10, f"random shapes split {split} times")
    print(f"ok    narrow columns ({split} of 300 random shapes split)")


def rule_stage(m, n, k, b, sms=132):
    """DESIGN §6i.2 staged C, for C = i j l with l fastest, b >= 16 and m, n >= 8 (every element
    of one warp store on its own 128-byte line: lines = 32): (batches, rows) per group, (0, 0) = direct.
    Groups: multiples of 16 batches (C's 128-byte line) with G m n <= 2^22, else 16 batches with all rows
    while 16 m n <= 2^24, else 16 batches x R rows, R a multiple of 128 with 16 R n <= 2^22 (at least 128)."""
    t = rule_tile(m, n, b, sms)
    tm, tn = TILE_SHAPES[t][:2]
    d = 2 if 3 * (-(-m // tm)) * (-(-n // tn)) >= 132 else 1
    U = m * n * b
    if k * U > 80 * ((3 * 32 * d - 32) * U - 2 ** 26):
        return 0, 0
    if 16 * m * n <= 2 ** 22:
        return min(2 ** 22 // (m * n) // 16 * 16, 65520, b), m
    if 16 * m * n <= 2 ** 24:
        return min(16, b), m
    return min(16, b), min(max(128, 2 ** 22 // (16 * n) // 128 * 128), m)


def test_stage(lib):
    """§6i.2 staged C: C's fastest index a batch. The workspace's PC region (8 G R n), the
    launches (K0, then per group the GEMM and the copy) and the predicted copy phase, for
    random shapes against the rule written out above; then batchfast (16 x 1024^3: 16 batches, all rows, PC 128 MiB)."""
    rng = random.Random(77)
    staged = 0
    for _ in range(200):
        m, n = (int(2 ** rng.uniform(3, 11)) for _ in range(2))
        b, k = int(2 ** rng.uniform(4, 9)), int(2 ** rng.uniform(1, 13))
        spec, ext = "lik,ljk->ijl", dict(l=b, i=m, j=n, k=k)
        lw = host.lowering(spec, ext, N=8, mode="HWGEMM", lib=lib)
        G, R = rule_stage(lw.m, lw.n, k, lw.b)
        lay = host.workspace_layout(spec, ext, N=8, mode="HWGEMM", lib=lib)
        pc = lay.regions.get("PC", (0, 0))[1]
        check(pc == 8 * G * R * lw.n, f"PC of {m} x {n} x {k} ({b}): {pc}, want G {G} x R {R}")
        groups = -(-lw.b // G) * -(-lw.m // R) if G else 0
        want = 1 + (groups * 2 if G else 1)  # K0, then the GEMMs (and copies)
        check(lw.kernel_launches == want, f"launches of {m} x {n} x {k} ({b}): {lw.kernel_launches}, want {want}")
        staged += G > 0
    check(staged >= 20, f"random shapes staged {staged} times")
    spec, ext = "lik,ljk->ijl", dict(l=16, i=1024, j=1024, k=1024)
    lay = host.workspace_layout(spec, ext, N=8, mode="HWGEMM", lib=lib)
    check(lay.regions["PC"][1] == 128 << 20, f"batchfast PC {lay.regions['PC']}")  # one group: 16 batches, all rows
    pr = host.predict(spec, ext, N=8, mode="HWGEMM", regime="BURST", lib=lib)
    cp = pr.phase("HWGEMM copy C")
    check(cp.launches == 1 and pr.phase("HWGEMM gemm").launches == 1 and pr.kernel_launches == 3,
          f"batchfast launches: copy {cp.launches}, total {pr.kernel_launches}")
    # beta != 0 and two slabs: the copy runs per slab and group, the GEMM writes PC only
    pr = host.predict(spec, ext, N=8, mode="HWGEMM", regime="BURST", beta=True, k_slab=512, lib=lib)
    check(pr.phase("HWGEMM copy C").launches == 2, f"slabbed copy {pr.phase('HWGEMM copy C').launches}")
    # one product of 16 x 9600 x 1280 would be staged in blocks of 128 rows, each a small GEMM: a stays a batch (hw_one_product)
    lw = host.lowering("lik,lakj->iajl", dict(l=16, i=9600, a=10, j=128, k=320), N=8, mode="HWGEMM", lib=lib)
    check((lw.b, lw.m, lw.n, lw.k) == (160, 9600, 128, 320), f"staged C, one product: b m n k {(lw.b, lw.m, lw.n, lw.k)}")
    print(f"ok    staged C ({staged} of 200 random shapes staged)")


def test_rank(lib):
    ext = dict(i=40, j=30, k=500)
    strides = ([2, 80], None, None)  # A packed
    kw = dict(strides=strides, N=[8], g=[8], lib=lib)
    cands = host.rank("ik,jk->ij", ext, modes=("EMULATE", "DIRECT", "HWGEMM"),
                      k_slabs=(0, 64, 64, 600), **kw)
    modes = sorted({c.mode for c in cands})
    check(modes == ["DIRECT", "EMULATE", "HWGEMM"], f"rank modes {modes}")
    hw = [c for c in cands if c.mode == "HWGEMM"]
    # k_slab 0 and 600 both run L = k: one candidate; 64 twice: one
    check(sorted(c.hw_slab for c in hw) == [64, 500], f"distinct slabs {[c.hw_slab for c in hw]}")
    check(all(c.num_moduli == 0 and c.dispatch == "HWGEMM" and c.uncalibrated_phases
              for c in hw), "HWGEMM candidate fields")
    check(all(c.num_moduli == 0 for c in cands if c.mode == "DIRECT"), "DIRECT has no N")
    full = next(c for c in hw if c.hw_slab == 500)
    s64 = next(c for c in hw if c.hw_slab == 64)
    check(s64.total_bytes < full.total_bytes and s64.hw_slabs == 8, "a slab cuts the footprint")
    # FIT_SLAB: a budget between L = 64 and L = k
    budget = (s64.total_bytes + full.total_bytes) // 2
    fit = host.rank("ik,jk->ij", ext, modes=("HWGEMM",), budget=budget, fit_slab=True, **kw)
    fits = [c for c in fit if c.k_slab not in (0,)]
    check(len(fits) == 1, f"fit candidates {[(c.k_slab, c.total_bytes) for c in fit]}")
    if fits:
        L = fits[0].k_slab
        nxt = host.workspace_size("ik,jk->ij", ext, strides=strides, N=8, mode="HWGEMM",
                                  k_slab=L + 16, lib=lib)
        check(L % 16 == 0 and fits[0].total_bytes <= budget and fits[0].feasible and
              nxt + fits[0].plan_device_bytes > budget, f"fit slab {L}")
    # FIT_SLAB above the one-GEMM limit (k > 2^31 - 16: only slabs run), A packed and fully
    # affine: the planner still offers a slab, and one within the limit
    big = dict(i=2, j=3, k=(1 << 31) + 40)
    for what, st in (("packed", ([3, 7], None, None)), ("affine", None)):
        fit = host.rank("ik,jk->ij", big, strides=st, N=[8], g=[8], lib=lib, modes=("HWGEMM",),
                        budget=1 << 40, fit_slab=True)
        ok = [c for c in fit if c.status == "SUCCESS"]
        check(ok and all(c.hw_slab == (1 << 31) - 16 and c.hw_slabs == 2 and c.feasible for c in ok),
              f"fit slab, k > 2^31, {what}: {[(c.status, c.k_slab, c.hw_slab) for c in fit]}")
    # base mode HWGEMM, modes not given: HWGEMM alone
    only = host.rank("ik,jk->ij", ext, mode="HWGEMM", **kw)
    check({c.mode for c in only} == {"HWGEMM"}, "base mode HWGEMM")
    print("ok    rank")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host-lib", default=None)
    a = ap.parse_args()
    lib = host.load(a.host_lib)
    cal = host.Calibration.default(lib)
    for t in (lambda: test_affine_roofline(lib, cal), lambda: test_packed_slabs(lib, cal),
              lambda: test_shared(lib),
              lambda: test_calibrated(lib), lambda: test_route(lib), lambda: test_32x64(lib), lambda: test_tiles(lib), lambda: test_narrow(lib),
              lambda: test_last_round(lib),
              lambda: test_stage(lib),
              lambda: test_rank(lib)):
        try:
            t()
        except (AssertionError, host.ImmerdinkError, KeyError, StopIteration) as e:
            FAILS.append(repr(e))
            print(f"FAIL  {e!r}")
    print(f"{'FAILED ' + str(len(FAILS)) if FAILS else 'all ok'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
