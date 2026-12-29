"""Self-test of the sm90 fit of bench/perf_fit.py and of the Hopper phase comparison of bench/perf_validate.py
(DESIGN §6c.11, §6c.12: time tables made by users on an H100 / H200). CPU only.

    python3 -I bench/test_perf_fit_sm90.py --host-lib build/host/libimmerdink_host.so

The phase times an H100 with the shipped H100 table's rates would give (the library's own predictions of the
cases of bench/sweep_calib_sm90.txt) must fit back to those rates: the fit takes the features from the library
and adds nothing of its own."""
import argparse
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "python")]

import numpy as np  # noqa: E402

from immerdink import host  # noqa: E402
import perf_fit as pf  # noqa: E402
import perf_validate as pv  # noqa: E402

LIB = None
H100 = "NVIDIA H100 80GB HBM3"


def sweep_cases(path):
    """(name, spec, ext, method, [N], options) of a sweep file."""
    out = []
    with open(path) as f:
        lines = f.readlines()
    for line in lines:
        if line.startswith("#") or not line.strip():
            continue
        f = [x.strip() for x in line.split("|")]
        out.append((f[0], f[1], pf.parse_ext(f[2]), f[3], [int(n) for n in f[4].split(",")], f[5]))
    return out


def model_samples(cal):
    """Samples whose measured phase times are the library's predictions under `cal`."""
    out = []
    for name, spec, ext, meth, Ns, opt in sweep_cases(os.path.join(HERE, "sweep_calib_sm90.txt")):
        for N in Ns:
            if meth == "packed":
                which = 0 if "--pack A" in opt else 1
                pk = host.pack_desc_for(spec, ext, operand=which, N=N, lib=LIB)
                again = (lambda c, st=None, pk=pk: host.predict_pack(pk, calib=c, cache=st or "COLD", lib=LIB))
            else:
                again = (lambda c, st=None, spec=spec, ext=ext, N=N: host.predict(spec, ext, N=N, calib=c,
                                                                                  lib=LIB))
            p = again(cal)
            assert p.status == "SUCCESS", (name, N, p.status)
            meas = {}
            for q in p.phases:
                meas[q.name] = meas.get(q.name, 0.0) + q.time_s
            out.append(pf.Sample(f"{name} N={N}", p, meas, p.time_s, again, 0.0, name))
    return out


class Sm90Fit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ship = host.Calibration.for_device((9, 0), 132, H100, LIB)[0]
        cls.samples = model_samples(cls.ship)

    def test_recovers_the_shipped_rates(self):
        rows = pf.phase_rows(self.samples)
        self.assertGreater(len(rows["sm90"]), 100)
        th, rep = pf.fit_sm90(rows["sm90"], verbose=False)
        for k, v in th.items():
            want = self.ship.params[k]
            self.assertAlmostEqual(v / want, 1.0, delta=1e-6, msg=k)
        for part, n, med, p90 in rep:
            self.assertLess(p90, 1e-9, part)

    def test_a_shared_phase_name_is_not_fitted(self):
        """Two "K4 gemm" phases (wgmma and mma.sync) have one measured time: phase_rows leaves both out."""
        s = self.samples[0]
        p = s.pred
        twin = [q for q in p.phases if q.cls == "sm90"][0]
        fake = type("P", (), {"phases": list(p.phases) + [twin]})()
        rows = pf.phase_rows([pf.Sample(s.label, fake, s.measured, s.timed_s, s.again, 0.0, s.case)])
        names = [r[2].split(" ", 2)[-1] for r in rows.get("sm90", [])]
        self.assertNotIn(twin.name, " ".join(names))

    def test_validate_adds_up_a_shared_name(self):
        s = self.samples[0]
        q = [x for x in s.pred.phases if x.name in s.measured][0]
        fake = type("P", (), {"phases": [q, q]})()
        (name, mt, pt, cls), = pv.merged_phases(fake, {q.name: 1.0})
        self.assertEqual((name, mt, cls), (q.name, 1.0, q.cls))
        self.assertAlmostEqual(pt, 2 * q.time_s)

    def test_no_gemm_rows_is_refused(self):
        rows = [r for r in pf.phase_rows(self.samples)["sm90"] if r[0][0] == 0 and r[0][1] == 0]
        with self.assertRaises(SystemExit):
            pf.fit_sm90(rows, verbose=False)

    def test_power_ops_match_call_power(self):
        """The power fit's (tc, alu) of a Hopper call are call_power's: each read back from the C
        model through a calibration whose only energy is 1 pJ per tensor-core op / ALU op."""
        base = {"power.clock_eff_mhz": 1500.0, "power.clock_min_mhz": 1500.0, "power.cap_w": 1e9,
                "power.idle_w": 0.0, "power.tc_pj": 0.0, "power.alu_pj": 0.0, "power.byte_pj": 0.0,
                "power.byte_f_pj": 0.0, "power.gamma": 1.0, "power.clock_boost_mhz": 0.0,
                "power.act_w": 0.0, "power.act_gap_us": 0.0, "power.dram_pj": 0.0}

        def probe(key):
            return host.Calibration.from_values(self.ship.meta, self.ship.params, LIB,
                                                dict(self.ship.extra, **dict(base, **{key: 1.0})))
        tcc, aluc = probe("power.tc_pj"), probe("power.alu_pj")
        seen = set()
        for ext in ({"i": 4096, "j": 4096, "k": 4096}, {"i": 512, "j": 512, "k": 8192}):
            for N in (8, 14):
                kw = dict(N=N, regime="BURST", cache="REPEAT", lib=LIB)
                p0 = host.predict("ik,jk->ij", ext, calib=self.ship, **kw)
                seen |= {q.cls for q in p0.phases}
                tc, alu = pf.power_ops(p0)
                for want, c in ((tc, tcc), (alu, aluc)):
                    p = host.predict("ik,jk->ij", ext, calib=c, **kw)
                    self.assertAlmostEqual(p.power_w * p.time_s * 1e12 / want, 1.0, places=9)
        self.assertTrue({"sm90", "k4_64x128"} <= seen)  # both GEMM kinds and the sm90 encodes

    def test_hopper_records(self):
        self.assertTrue(pf.hopper_records([{"device_cc": 90}, {"device_cc": 90}]))
        self.assertFalse(pf.hopper_records([{"device_cc": 90}, {"device_cc": 89}]))
        self.assertFalse(pf.hopper_records([{"device_cc": 89}]))

    def test_user_table_keeps_the_unfitted_keys(self):
        """Keys no sweep fits are copied from the shipped table of the same card, and of no other."""
        def keys(cc, gpu, sms):
            return pf.user_table_keys([{"device_cc": cc, "commit": "abc1234"}], gpu, sms, LIB)
        for cc, gpu, sms in ((89, "NVIDIA GeForce RTX 4090", 128), (90, "NVIDIA H200", 132)):
            ship, marks = host.Calibration.for_device(divmod(cc, 10), sms, gpu, LIB)
            self.assertNotIn("OTHER_CARD", marks)
            want = {k: v for k, v in ship.extra.items() if k.startswith(("to_pack.", "dram.", "hw_family", "peak_fp64_tc"))}
            got = keys(cc, gpu, sms)
            self.assertGreater(len(want), 13)
            self.assertEqual({k: got.get(k) for k in want}, want)
        other = keys(89, "NVIDIA L40S", 142)
        self.assertEqual(set(other), {"cc", "kernels", "library", "scope", "_peaks", "_to_pack_l2"})
        self.assertEqual((other["_peaks"], other["_to_pack_l2"]), ({}, 0.0))
        # the effective L2 the copied K6 rates belong to, and the warning when the fit chose another
        l2 = keys(89, "NVIDIA GeForce RTX 4090", 128)["_to_pack_l2"]
        self.assertEqual(l2, host.Calibration.for_device((8, 9), 128, "NVIDIA GeForce RTX 4090", LIB)[0].meta["l2_bytes"])
        self.assertEqual(pf.to_pack_l2_warning(l2, l2) + pf.to_pack_l2_warning(0.0, l2), "")
        self.assertIn("WARNING", pf.to_pack_l2_warning(l2, l2 * 4 / 3))
        self.assertEqual(keys(90, H100, 132)["hw_family"], 90)

    def test_k4_rate_grid(self):
        """v1.28: the K4 DRAM-rate grid ends at max(2 TB/s, the card's peak): unchanged at or below 2 TB/s."""
        old = [0.0] + [1.0 / bw for bw in np.geomspace(100e9, 2000e9, 61)]
        self.assertEqual(pf.k4_rate_grid(), old)
        self.assertEqual(pf.k4_rate_grid(1008e9), old)  # RTX 4090
        g = pf.k4_rate_grid(3.35e12)  # H100
        self.assertEqual((len(g), g[0]), (62, 0.0))
        self.assertAlmostEqual(1.0 / g[-1] / 3.35e12, 1.0, places=12)
        self.assertAlmostEqual(1.0 / g[1] / 100e9, 1.0, places=12)

    def test_k4_fit_reaches_past_2_tbs(self):
        """A DRAM-bound K4 class measured at 2.5 TB/s fits 2.5 TB/s with the H100 grid, the 2 TB/s cap without it."""
        rng = np.random.default_rng(1)
        n = 24  # half compute-bound (many rounds, few bytes), half DRAM-bound, as in a sweep
        X = np.zeros((n, 3))
        X[:, 0] = np.r_[rng.uniform(500, 2000, n // 2), rng.uniform(1, 50, n // 2)]       # rounds
        X[:, 1] = np.r_[rng.uniform(1e8, 1e9, n // 2), rng.uniform(1e9, 1.5e10, n // 2)]  # DRAM bytes (byte_col 1)
        X[:, 2] = rng.uniform(1e6, 1e8, n)                                                # a mac term
        t = np.maximum(X[:, 0] * 2e-6 + X[:, 2] * 1e-12, X[:, 1] / 2.5e12)
        th, _ = pf.fit_k4(X, t, 1, pf.k4_rate_grid(3.35e12))
        self.assertAlmostEqual(1.0 / th[1] / 2.5e12, 1.0, delta=0.03)
        th0, _ = pf.fit_k4(X, t, 1)
        self.assertAlmostEqual(1.0 / th0[1] / 2.0e12, 1.0, places=9)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host-lib", required=True)
    a, rest = ap.parse_known_args()
    LIB = host.load(a.host_lib)
    unittest.main(argv=[sys.argv[0]] + rest)
