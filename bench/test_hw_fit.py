"""Self-test of bench/hw_fit.py and bench/sweep_hw_calib.txt (issue 75). GPU-free:
python3 bench/test_hw_fit.py [--host-lib build/libimmerdink_host.so]

Synthetic measurements of the sweep's own cases are made from known parameters through the C model;
the fit must recover the predictions, also with timing noise and on the hold-out cases."""
import argparse
import contextlib
import io
import json
import os
import random
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "python")]
import hw_fit  # noqa: E402
import perf_fit  # noqa: E402
from immerdink import host  # noqa: E402

LIB = None
GPU = "NVIDIA H100 80GB HBM3"
TRUE = {"hw_family": 90, "peak_fp64_tc_flops_per_s": 6.7e13, "hw_pack.launch": 2500.0,
        "hw_pack.sector": 3.4e-4, "hw_pack.write": 3.4e-4, "hw_pack.chain": 0.0,
        "hw_gemm.launch": 3000.0, "hw_gemm.flop": 1.85e-5, "hw_gemm.wave": 1.2e-5,
        "hw_gemm.byte": 3.6e-4, "hw_gemm.own": 4e-7, "hw_gemm.call": 2000.0}

# the shipped RTX 4090 table has a cache term sized for that card's memory: slower DRAM terms with it
TRUE_4090 = {**TRUE, "hw_pack.sector": 1.2e-3, "hw_pack.write": 1.2e-3, "hw_gemm.byte": 1.3e-3}


def sweep():
    """(case, spec, ext, vec, slab) of every HWGEMM variant of the sweep file."""
    with open(os.path.join(HERE, "sweep_hw_calib.txt")) as fh:
        lines = fh.readlines()
    for line in lines:
        f = [x.strip() for x in line.split("|")]
        if line.startswith("#") or len(f) != 6 or "imd" not in f[3].split(","):
            continue
        w = f[5].split()
        opt = dict(zip(w[::2], w[1::2]))
        assert opt["--mode"] == "hwgemm", line
        for v in opt.get("--vec", "generate").split(","):
            for s in opt.get("--k-slab", "0").split(","):
                yield f[0], f[1], f[2], v, int(s)


def truth(gpu=GPU, sms=132):
    text = host.Calibration.default(LIB).format()
    for k, v in {"gpu": gpu, "sm_count": sms, **(TRUE if gpu == GPU else TRUE_4090)}.items():
        text = hw_fit.set_key(text, k, v)
    if gpu == GPU:
        text = re.sub(r"(?m)^(warm\.\w+) = .*$", r"\1 = 0", text)
    return host.Calibration.parse(text, LIB)


def records(cal, noise, seed=1):
    rng = random.Random(seed)
    out = []
    for case, spec, ext, vec, slab in sweep():
        p = host.predict(spec, perf_fit.parse_ext(ext), N=8, mode="HWGEMM", vec_mode=vec.upper(),
                         k_slab=slab, regime="BURST", cache="REPEAT", calib=cal, lib=LIB)
        assert p.status == "SUCCESS" and p.uncalibrated_phases == 0, (case, p.status)
        call = TRUE["hw_gemm.call"] * 1e-9
        ph = {q.name: (q.time_s - (call if q.name == hw_fit.GEMM else 0)) * (1 + rng.gauss(0, noise))
              for q in p.phases}
        variant = "RN g=N" + (" vec=resident" if vec == "resident" else "") + " mode=hwgemm" + \
            (f" kslab={slab}" if slab else "")
        out.append(dict(status="ok", method="imd", gpu=cal.meta["gpu"], sm_count=cal.meta["sm_count"],
                        case=case, spec=spec, ext=ext, N=8, variant=variant,
                        median_s=sum(ph.values()) + call,
                        phases={k: {"ms": 1e3 * v} for k, v in ph.items()}))
    return out


def run(recs, *args):
    """hw_fit.main on the records: (fitted keys text, printed report, directory listing)."""
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, "r.jsonl"), os.path.join(d, "keys")
        with open(src, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            hw_fit.main([src, "-o", out, "--family", "90", "--peak-dram", "3.35e12",
                         "--peak-fp64-tc", "6.7e13"] + (["--lib", LIB] if LIB else []) +
                        [a.replace("DIR", d) for a in args])
        merged = os.path.join(d, "merged")
        texts = []
        for p in (out, merged):
            texts.append(None)
            if os.path.exists(p):
                with open(p) as f:
                    texts[-1] = f.read()
        return texts[0], buf.getvalue(), texts[1]


def worst(recs, cal):
    calls = [hw_fit.Call(r, cal, LIB) for r in recs]
    return max(abs(hw_fit.errors(calls, cal)))


class Fit(unittest.TestCase):
    def fitted(self, keys, cal):
        text = cal.format()
        for line in keys.splitlines():
            if not line.startswith("#"):
                text = hw_fit.set_key(text, *line.split(" = "))
        return host.Calibration.parse(text, LIB)

    def test_sweep_covers_the_model(self):
        cal = truth()
        calls = [hw_fit.Call(r, cal, LIB) for r in records(cal, 0)]
        self.assertTrue(any(c.case.startswith(hw_fit.HOLDOUT) for c in calls))
        fit = [c for c in calls if not c.case.startswith(hw_fit.HOLDOUT)]
        self.assertEqual({c.pred.hw_tile for c in fit}, {0, 1, 2, 3, 4})
        # 3: both packs and the staged copy of C (DESIGN §6i.2, class hw_pack like the packs)
        self.assertEqual({len([p for p in c.pred.phases if p.cls == "hw_pack"]) for c in fit}, {0, 1, 2, 3})
        self.assertGreater(max(c.pred.hw_slabs for c in fit), 4)
        ratio = [p.x[2] / p.x[1] for c in fit for p in c.pred.phases if p.cls == "hw_pack"]
        self.assertGreater(max(ratio) / min(ratio), 1.5)  # bytes written and read are separable

    def test_exact_data(self):
        cal = truth()
        recs = records(cal, 0)
        keys, rep, _ = run(recs)
        self.assertLess(worst(recs, self.fitted(keys, cal)), 1e-3, rep)

    def test_noise(self):
        cal = truth()
        keys, rep, _ = run(records(cal, 0.03))
        self.assertLess(worst(records(cal, 0), self.fitted(keys, cal)), 0.06, rep)

    def test_merge_keeps_the_base_and_hw_fields(self):
        base = host.Calibration.default(LIB)
        cal = truth(base.meta["gpu"], base.meta["sm_count"])
        recs = records(cal, 0)
        _, rep, merged = run(recs, "--merge", "DIR/merged")
        m = host.Calibration.parse(merged, LIB)
        self.assertEqual({k: v for k, v in m.params.items() if not k.startswith("hw_")},
                         {k: v for k, v in base.params.items() if not k.startswith("hw_")})
        self.assertLess(worst(recs, m), 0.01, rep)
        # a tool that rewrites the file (perf_validate --bands) keeps the native fields
        again = host.Calibration.from_values(m.meta, m.params, LIB, m.extra)
        self.assertEqual(again.extra["hw_family"], 90)
        self.assertEqual(again.extra["peak_fp64_tc_flops_per_s"], 6.7e13)

    def test_merge_refuses_another_gpu(self):
        with self.assertRaises(SystemExit):
            run(records(truth(), 0), "--merge", "DIR/merged")

    def test_a_renamed_mark_fails(self):
        recs = records(truth(), 0)
        recs[0]["phases"] = {"HWGEMM own gemm": recs[0]["phases"][hw_fit.GEMM]}
        with self.assertRaisesRegex(ValueError, "no measured time"):
            run(recs)

    def test_perf_fit_skips_hwgemm(self):
        self.assertEqual(perf_fit.samples_from_records(records(truth(), 0), LIB), [])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host-lib", default=None)
    a, rest = ap.parse_known_args()
    LIB = a.host_lib
    unittest.main(argv=sys.argv[:1] + rest)
