"""preflight.decide on recorded facts (no GPU needed)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preflight as pf

B200 = {"context": True, "cc": (10, 0), "sms": 148, "errors": [], "is_root": False, "spoof_cc": None,
        "driver_version": 12090, "toolkit_version": 12090, "profiling_admin_only": 0, "remap_pending": False,
        "compute_apps": [], "smi": {"mig.mode.current": "Disabled", "ecc.errors.uncorrected.volatile.total": "0",
                                    "retired_pages.pending": "No"},
        "glibc": (2, 35), "numpy": True, "baseline_libs": {l: True for l in pf.BASELINE_LIBS}}


def caps(**over):
    f = {**B200, **over}
    return pf.decide(f, own_pid=4242)


class Decide(unittest.TestCase):
    def test_clean_b200_gets_everything(self):
        r = caps()
        self.assertEqual(r["capabilities"], list(pf.CAPS))
        self.assertIsNone(r["stop"])

    def test_no_context_stops(self):
        r = caps(context=False, errors=["device touch failed: cudaError 100"])
        self.assertEqual(r["capabilities"], [])
        self.assertIn("cudaError 100", r["stop"])

    def test_hopper_has_no_sm100_or_tcgen05(self):
        self.assertNotIn("sm100", caps(cc=(9, 0))["capabilities"])
        self.assertNotIn("tcgen05", caps(cc=(9, 0))["capabilities"])

    def test_sm_101_and_12x_are_not_sm100(self):
        for cc in ((10, 1), (10, 3), (12, 0)):
            r = caps(cc=cc)["capabilities"]
            self.assertNotIn("sm100", r, cc)
            self.assertNotIn("tcgen05", r, cc)

    def test_spoof_grants_sm100_never_tcgen05(self):
        r = caps(cc=(8, 9), spoof_cc="10.0")
        self.assertIn("sm100", r["capabilities"])
        self.assertNotIn("tcgen05", r["capabilities"])
        self.assertTrue(any("spoofed" in n for n in r["notes"]))
        self.assertNotIn("tcgen05", caps(spoof_cc="10.0")["capabilities"])   # even on a real B200

    def test_mig_blocks_tcgen05_and_exclusive(self):
        r = caps(smi={**B200["smi"], "mig.mode.current": "Enabled"})["capabilities"]
        self.assertNotIn("tcgen05", r)
        self.assertNotIn("exclusive", r)
        self.assertIn("sm100", r)

    def test_other_process_blocks_exclusive_but_own_pid_does_not(self):
        self.assertNotIn("exclusive", caps(compute_apps=["999, python3, 400 MiB"])["capabilities"])
        self.assertIn("exclusive", caps(compute_apps=["4242, python3, 400 MiB"])["capabilities"])
        self.assertNotIn("exclusive", caps(compute_apps=None)["capabilities"])

    def test_memory_errors_block_clean(self):
        self.assertNotIn("clean", caps(smi={**B200["smi"], "ecc.errors.uncorrected.volatile.total": "3"})["capabilities"])
        self.assertNotIn("clean", caps(smi={**B200["smi"], "retired_pages.pending": "Yes"})["capabilities"])
        self.assertNotIn("clean", caps(remap_pending=True)["capabilities"])
        self.assertIn("clean", caps(smi={**B200["smi"], "ecc.errors.uncorrected.volatile.total": "[N/A]"})["capabilities"])

    def test_counters_need_admin_flag_or_root(self):
        self.assertNotIn("counters", caps(profiling_admin_only=1)["capabilities"])
        self.assertIn("counters", caps(profiling_admin_only=1, is_root=True)["capabilities"])
        self.assertNotIn("counters", caps(profiling_admin_only=None)["capabilities"])

    def test_old_driver_is_a_note_not_a_stop(self):
        r = caps(driver_version=12080, toolkit_version=12090)
        self.assertIsNone(r["stop"])
        self.assertTrue(any("minor-version" in n for n in r["notes"]))

    def test_kit_needs_glibc_and_driver_major(self):
        kit = {"name": "k", "driver_min": 13000, "driver_full": 13040, "glibc_min": (2, 28)}
        self.assertIsNone(caps(kit=kit, driver_version=13020)["stop"])
        self.assertIn("glibc 2.17", caps(kit=kit, glibc=(2, 17))["stop"])
        self.assertIn("major version", caps(kit=kit, driver_version=12090)["stop"])
        r = caps(kit=kit, driver_version=13020, toolkit_version=None)
        self.assertTrue(any("minor-version" in n for n in r["notes"]), r["notes"])
        self.assertIn("kit.json", caps(kit={"error": "kit.json: missing"})["stop"])

    def test_numpy_and_baselines_are_capabilities(self):
        r = caps(numpy=False, baseline_libs={"libcublas.so.13": True, "libcublasLt.so.13": True, "libcutensor.so.2": False})
        self.assertNotIn("numpy", r["capabilities"])
        self.assertNotIn("baselines", r["capabilities"])
        self.assertTrue(any("libcutensor.so.2" in n for n in r["notes"]))
        self.assertIsNone(r["stop"])

    def test_toolkit_version_from_cmake_cache(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "CMakeCache.txt"), "w") as fh:
                fh.write("FOO=1\nCMAKE_CUDA_COMPILER_VERSION:INTERNAL=12.9.86\n")
            self.assertEqual(pf._toolkit_version(d), 12090)
            os.makedirs(os.path.join(d, "CMakeFiles", "4.4.3"))
            with open(os.path.join(d, "CMakeFiles", "4.4.3", "CMakeCUDACompiler.cmake"), "w") as fh:
                fh.write('set(CMAKE_CUDA_COMPILER "/x/nvcc")\nset(CMAKE_CUDA_COMPILER_VERSION "13.4.92")\n')
            self.assertEqual(pf._toolkit_version(d), 13040)
            self.assertIsNone(pf._toolkit_version(os.path.join(d, "missing")))


if __name__ == "__main__":
    unittest.main()
