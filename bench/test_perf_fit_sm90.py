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

    def test_hopper_records(self):
        self.assertTrue(pf.hopper_records([{"device_cc": 90}, {"device_cc": 90}]))
        self.assertFalse(pf.hopper_records([{"device_cc": 90}, {"device_cc": 89}]))
        self.assertFalse(pf.hopper_records([{"device_cc": 89}]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host-lib", required=True)
    a, rest = ap.parse_known_args()
    LIB = host.load(a.host_lib)
    unittest.main(argv=[sys.argv[0]] + rest)
