#!/usr/bin/env python3
"""Issue 109 (Step 5): the B200 (tcgen05) K4 backend against the mma.sync K4, through the real library path; passes on every device.

    python3 tests/test_k4_tc05.py [--lib build/libimmerdink.so]

What runs where (immerdink-eval analysis/20261210-b200/v2/design-k4-v0.md §4):

  every device     the backend's status is what the build and the device say: available only on compute capability 10.0 with a build
                   that has IMMERDINK_K4_TCGEN05; a tcgen05 request gives plan backend 3 there and mma.sync (0) everywhere else; no
                   request ever gives 3 (forced-only); the launch counters stay 0 where it is unavailable (a forced tcgen05 that silently
                   ran mma.sync on a B200 would otherwise pass every bit comparison below without testing anything); and the shapes of
                   tests/test_k4_wgmma.py give the same C with the backend forced to mma.sync and requested as tcgen05. On a build
                   with the backend, the host half of a launch (pick, CUTLASS can_implement; the TMA descriptors and grid from sm_90 up)
                   is dry-run on edge shapes, on any device.
  B200 (cc 10.0)   the same comparison is the exactness test of the tcgen05 path, the first thing to run on the hardware: the
                   forced runs must serve launches with the tcgen05 kernel (counter > 0, plan backend 3) and produce the same C bit for
                   bit as the mma.sync run. Declined launches are allowed only where v0 declines them: add-mod launches (K split into
                   chunks; a packed operand, whose planes overlap, is declined too, but no case here has one). The host dry runs,
                   which encode the TMA descriptors there, run FIRST: a descriptor that fails to encode stops the test before any
                   tcgen05 launch (the launch would refuse it too, and mma.sync would serve it). A cc 10.0 device whose library was built WITHOUT the backend FAILS this test, unless
                   IMD_ALLOW_NO_TCGEN05=1 says it is meant.
"""
import argparse
import ctypes as C
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness as hz  # noqa: E402
import test_output_hashes as T  # noqa: E402
from test_k4_wgmma import BIG_FREE_BYTES, CASES, device_cc, plan_backend  # noqa: E402

TC05 = 3  # request and plan value (host/k4_wgmma.hpp kK4BackendTc05 / kK4BackendTc05Forced)

# Dry-run table (m, nc, kc, zc, k_hat, n_hat, add) -> served? The operands' batch strides are m * k_hat and n_hat * k_hat
# (dense planes) unless DRY_BATCH gives them.
SMS = 148
DRY = [
    ((4096, 4096, 4096, 14, 4096, 4096, 0), True, "4096^3 batch 14: 32 x 16 tiles per batch"),
    ((8192, 8192, 8192, 4, 8192, 8192, 0), True, "8192^3 batch 4"),
    ((1, 400, 16, 1, 16, 400, 0), True, "m = 1, one k step of 16"),
    ((129, 272, 1040, 3, 1040, 272, 0), True, "tails in m, n and k"),
    ((4097, 4112, 4112, 2, 4112, 4112, 0), True, "tails of the big shape"),
    ((256, 256, 131008, 1, 131008, 256, 0), True, "the longest K chunk (int32 bound: 131008 x 128 x 128 < 2^31)"),
    ((4096, 4096, 4096, 14, 4096, 4096, 1), False, "add-mod: declined in v0"),
    ((256, 100, 512, 1, 512, 112, 0), False, "n-part 100 is not a multiple of 16"),
    ((256, 256, 500, 1, 512, 256, 0), False, "K chunk 500 is not a multiple of 16"),
    ((256, 256, 512, 1, 496, 256, 0), False, "the chunk is longer than the row"),
    ((256, 256, 512, 70000, 512, 256, 0), False, "batch part beyond 65535"),
    ((256, 256, 512, 4, 512, 256, 0), False, "packed operand: A's batch stride 64 x 512 < m x k_hat, overlapping planes"),
]
DRY_BATCH = {(256, 256, 512, 4, 512, 256, 0): (64 * 512, 256 * 512)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lib", default=hz.default_lib())
    args = ap.parse_args()
    lib, cuda = hz.Library(args.lib), hz.Cuda()
    if not lib.has_test_hooks:
        print("FAIL  the library has no test hooks")
        return 1
    L = lib.lib
    L.imd_test_k4_tc05_built.argtypes = []
    L.imd_test_k4_tc05_built.restype = C.c_int
    L.imd_test_k4_tc05_available.argtypes = [C.c_void_p]
    L.imd_test_k4_tc05_available.restype = C.c_int
    L.imd_test_k4_tc05_dry_run.argtypes = [C.c_int64] * 8 + [C.c_int, C.c_int, C.POINTER(C.c_int32)]
    L.imd_test_k4_tc05_dry_run.restype = C.c_int
    major, minor = device_cc(cuda)
    built = L.imd_test_k4_tc05_built() == 1
    available = L.imd_test_k4_tc05_available(lib.handle())
    bad = []
    b200 = (major, minor) == (10, 0)
    if b200 and not built and os.environ.get("IMD_ALLOW_NO_TCGEN05") != "1":
        bad.append("cc 10.0 device, but this library was built without the tcgen05 K4 backend: configure with -DIMMERDINK_K4_TCGEN05=ON; "
                   "IMD_ALLOW_NO_TCGEN05=1 if this is meant")
    want_available = built and b200
    if available not in (0, 1):
        bad.append(f"imd_test_k4_tc05_available returned {available}")
    elif bool(available) != want_available:
        bad.append(f"sm_{major}{minor}, backend built: {built}: available {available}, expected {int(want_available)}")
    tc = bool(available)
    prev = L.imd_test_get_k4_backend()
    n_cmp = n_dry = 0
    try:
        # ---- first: the host half of a tcgen05 launch (TMA encoding from sm_90 up), on any device of a build with the backend --
        if built:
            for (m, nc, kc, zc, k_hat, n_hat, add), served, what in DRY:
                out = (C.c_int32 * 5)()
                ba, bb = DRY_BATCH.get((m, nc, kc, zc, k_hat, n_hat, add), (m * k_hat, n_hat * k_hat))
                rc = L.imd_test_k4_tc05_dry_run(m, nc, kc, zc, k_hat, n_hat, ba, bb, SMS, add, out)
                n_dry += 1
                key = (m, nc, kc, zc, k_hat, n_hat, "add" if add else "store")
                if not served:
                    if out[0] >= 0 or rc == 0:
                        bad.append(f"dry run {key} ({what}): served variant {out[0]}, rc {rc}")
                elif rc != 0 or out[0] != 0 or out[1] != 1:
                    bad.append(f"dry run {key} ({what}): rc {rc}, variant {out[0]}, can_implement {out[1]}")
                elif major >= 9:   # the tensor maps are only encoded from sm_90 up; CUTLASS's sm100 scheduler launches one CTA
                    tiles = -(-m // 128) * -(-nc // 256) * zc   # per tile (CLC hands pending tiles on; cluster 1, no swizzle)
                    if out[2] * out[3] * out[4] != tiles:
                        bad.append(f"dry run {key} ({what}): grid {list(out)[2:]} for {tiles} tiles")
            if tc and bad:   # a B200 whose descriptors or legality disagree: no tcgen05 launch until that is understood
                bad.append("stopped before any tcgen05 launch")
                raise StopIteration
        # ---- the plan reports the backend it tries first ----------------------------------------------------------------------------
        probe = CASES[1][0]
        for req, want, what in ((-1, None, "auto"), (0, 0, "mma"), (1, None, "wgmma"), (TC05, TC05 if tc else 0, "tcgen05")):
            lib.set_k4_backend(req)
            got = plan_backend(lib, probe)
            if want is not None and got != want:
                bad.append(f"request {what}: the plan reports backend {got}, expected {want}")
            if req != TC05 and got == TC05:
                bad.append(f"request {what} gave a tcgen05 plan: the backend is forced-only")
        lib.set_k4_backend(TC05)   # the plan keeps what it was created with after the request is reset
        ts = {X: hz.make_tensor(probe[X]["extent"], hz.dense(probe[X]["extent"]), probe[X]["label"]) for X in "ABC"}
        st, kept = lib.plan_create(ts["A"], ts["B"], ts["C"], probe["N"], 0, hz.RN)
        assert st == "SUCCESS", st
        lib.set_k4_backend(-1)
        try:
            if lib.plan_k4_backend(kept) != (TC05 if tc else 0):
                bad.append(f"a plan created under a tcgen05 request reports backend {lib.plan_k4_backend(kept)} after the reset")
        finally:
            lib.plan_destroy(kept)
        for v in (2, 4):
            if L.imd_test_set_k4_backend(v) == 0:
                bad.append(f"imd_test_set_k4_backend({v}) was accepted")
        # ---- bit identity of C, forced mma.sync vs tcgen05 request, with the launch counters --------------------------------------
        for c, what in CASES:
            if c.get("big"):
                free, total = C.c_size_t(), C.c_size_t()
                cuda.check(cuda.rt.cudaMemGetInfo(C.byref(free), C.byref(total)), "cudaMemGetInfo")
                if free.value < BIG_FREE_BYTES:
                    print(f"note: {c['name']} skipped, {free.value >> 20} MiB free < {BIG_FREE_BYTES >> 20} MiB")
                    continue
            k = c["limits"] or (0, 0, 0)
            ksplit = k[0] > 0
            hashes = {}
            for backend in (0, TC05):
                lib.set_k4_backend(backend)
                lib.set_limits(*k)
                lib.k4_wgmma_counts(reset=True)
                try:
                    hashes[backend] = T.hash_c(T.run_gpu(lib, cuda, c))
                finally:
                    lib.set_limits(0, 0, 0)
                served, declined = lib.k4_wgmma_counts(reset=True)
                if backend == 0 and (served, declined) != (0, 0):
                    bad.append(f"{c['name']}: the mma.sync run counted {served} served, {declined} declined")
                if backend == TC05 and not tc and (served, declined) != (0, 0):
                    bad.append(f"{c['name']}: no tcgen05 backend here, but {served} launches were served and {declined} declined")
                if backend == TC05 and tc and served < 1:
                    bad.append(f"{c['name']} ({what}): tcgen05 served {served} launches ({declined} declined): the B200 path did not run")
                if backend == TC05 and tc and declined and not ksplit:
                    bad.append(f"{c['name']} ({what}): tcgen05 declined {declined} launches without a K split (v0 declines add-mod only)")
            n_cmp += 1
            if hashes[0] != hashes[TC05]:
                bad.append(f"{c['name']} ({what}): C hash with mma.sync {hashes[0]}, with the tcgen05 request {hashes[TC05]}")
    except StopIteration:
        pass
    finally:
        L.imd_test_set_k4_backend(prev)
        lib.set_limits(0, 0, 0)
    if bad:
        print("FAIL")
        for b in bad:
            print("  " + b)
        return 1
    where = ("tcgen05 path served the forced runs (plan backend 3, launches counted, declined only for add-mod)" if tc else
             f"sm_{major}{minor}{'' if built else ', build without the backend'}: backend unavailable, a tcgen05 request runs mma.sync, no launch counted")
    print(f"PASS  {n_cmp} cases bit-identical between forced mma.sync and the tcgen05 request; {where}; {n_dry} host dry runs of the tcgen05 launch")
    return 0


if __name__ == "__main__":
    sys.exit(main())
