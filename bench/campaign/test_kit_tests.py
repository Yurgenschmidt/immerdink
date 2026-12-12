"""Tests of kit_tests.py: the kit's ctest replacement (issue 109). CPU only."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit_tests as kt  # noqa: E402

PY = "/build-host/env/bin/python3"
SRC = "/build-host/repo"
BUILDS = "/build-host/repo/build/kit/b-abc"


def make_kit(d, tests):
    os.makedirs(os.path.join(d, "src", "tools"))
    os.makedirs(os.path.join(d, "src", "tests"))
    os.makedirs(os.path.join(d, "builds", "t"))
    with open(os.path.join(d, "src", "tools", "test.sh"), "w") as f:
        f.write("x=1\ncpu_only='^(host_a|host_b)$'\n")
    with open(os.path.join(d, "src", "tests", "ok.py"), "w") as f:
        f.write("import os, sys\nsys.exit(0 if os.environ.get('KIT_X') == os.environ.get('WANT', 'kit') else 3)\n")
    with open(os.path.join(d, "kit.json"), "w") as f:
        json.dump({"paths": {"src": SRC, "builds": BUILDS, "python": PY, "cmake": "/build-host/env/bin/cmake"}}, f)
    with open(os.path.join(d, "builds", "t", "tests.json"), "w") as f:
        json.dump({"kind": "ctestInfo", "tests": tests}, f)


def T(name, cmd, **props):
    return {"name": name, "command": cmd, "properties": [{"name": k, "value": v} for k, v in props.items()]}


class KitTests(unittest.TestCase):
    def run_kit(self, tests, *args):
        d = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        make_kit(d, tests)
        out = os.path.join(d, "r.jsonl")
        rc = kt.main(["--kit", d, "--build", "t", "--out", out, *args])
        with open(out) as f:
            return rc, {r["name"]: r for r in map(json.loads, f)}

    def test_paths_rewritten_and_statuses(self):
        tests = [
            T("gpu_ok", [PY, SRC + "/tests/ok.py"], ENVIRONMENT=["KIT_X=kit"], WORKING_DIRECTORY=BUILDS + "/t"),
            T("gpu_bad", [PY, "-c", "import sys; sys.exit(4)"]),
            T("gpu_hang", [PY, "-c", "import time; time.sleep(30)"], TIMEOUT=0.5),
            T("needs_cmake", ["/build-host/env/bin/cmake", "-P", SRC + "/x.cmake"]),
            T("gone", [BUILDS + "/t/not_built"]),
            T("pytest_gone", [PY, "-m", "surely_not_a_module_xyz", "-q"]),
        ]
        rc, r = self.run_kit(tests)
        self.assertEqual(rc, 1)
        self.assertEqual(r["gpu_ok"]["status"], "passed", r["gpu_ok"])
        self.assertEqual((r["gpu_bad"]["status"], r["gpu_bad"]["rc"]), ("failed", 4))
        self.assertEqual(r["gpu_hang"]["status"], "timeout")
        self.assertLess(r["gpu_hang"]["seconds"], 10)
        self.assertEqual(r["needs_cmake"]["status"], "skipped")
        self.assertIn("not in the kit", r["gone"]["reason"])
        self.assertIn("surely_not_a_module_xyz", r["pytest_gone"]["reason"])

    def test_gpu_only_and_env(self):
        tests = [T("host_a", [PY, "-c", "pass"]), T("gpu_ok", [PY, SRC + "/tests/ok.py"])]
        rc, r = self.run_kit(tests, "--gpu-only", "--env", "KIT_X=1", "--env", "WANT=1")
        self.assertEqual(rc, 0)
        self.assertEqual(set(r), {"gpu_ok"})

    def test_usage_errors(self):
        self.assertEqual(kt.main(["--kit", "/nonexistent", "--build", "t", "--out", "/dev/null"]), 2)


if __name__ == "__main__":
    unittest.main()
