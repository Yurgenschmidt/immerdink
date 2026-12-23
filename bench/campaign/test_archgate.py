import copy
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import archgate as ag

K = {"regs": 100, "stack": 0, "spill_st": 0, "spill_ld": 0}


def table():
    return {"sm_89": {"src/k4/k4_cfg0.cu": {"kernels": {"_Zk": dict(K)}, "sass": {"IMMA": 8}}},
            "sm_90a": {"src/k4/k4_cfg0.cu": {"kernels": {"_Zk": dict(K)}, "sass": {"IMMA": 8}}}}


class Compare(unittest.TestCase):
    RULES = {"must_contain": {"sm_89": {"src/k4/k4_cfg0.cu": ["IMMA"]}},
             "must_not_contain": {"sm_89": ["IGMMA"]}}

    def diffs(self, mutate):
        new = copy.deepcopy(table())
        mutate(new)
        return ag.compare(new, {"table": table()}, self.RULES)

    def test_identical(self):
        self.assertEqual(self.diffs(lambda t: None), [])

    def test_each_change_is_reported(self):
        cases = {
            "register change": (lambda t: t["sm_89"]["src/k4/k4_cfg0.cu"]["kernels"]["_Zk"].update(regs=101), "changed"),
            "new spill": (lambda t: t["sm_90a"]["src/k4/k4_cfg0.cu"]["kernels"]["_Zk"].update(spill_st=16, regs=100), "SPILLS"),
            "new kernel": (lambda t: t["sm_89"]["src/k4/k4_cfg0.cu"]["kernels"].update(_Zn=dict(K)), "new kernel"),
            "kernel gone": (lambda t: t["sm_89"]["src/k4/k4_cfg0.cu"]["kernels"].clear(), "kernel gone"),
            "sass change": (lambda t: t["sm_89"]["src/k4/k4_cfg0.cu"]["sass"].update(IMMA=16), "families changed"),
            "unknown source": (lambda t: t["sm_89"].update({"src/new.cu": {"kernels": {}, "sass": {}}}), "not in the committed table"),
        }
        for name, (fn, want) in cases.items():
            with self.subTest(name):
                self.assertTrue(any(want in d for d in self.diffs(fn)), self.diffs(fn))

    def test_rules(self):
        d = self.diffs(lambda t: t["sm_89"]["src/k4/k4_cfg0.cu"]["sass"].update(IGMMA=2))
        self.assertTrue(any("must not contain IGMMA" in x for x in d), d)
        d = self.diffs(lambda t: t["sm_89"]["src/k4/k4_cfg0.cu"]["sass"].pop("IMMA"))
        self.assertTrue(any("must contain IMMA" in x for x in d), d)

    def test_committed_table_is_well_formed(self):
        t = json.load(open(ag.DEFAULT_TABLE))
        self.assertEqual(set(t["table"]), set(ag.DEFAULT_ARCHS))
        for arch, files in t["table"].items():
            self.assertIn("src/k4/k4_cfg0.cu", files)
            self.assertTrue(files["src/k4/k4_cfg0.cu"]["sass"].get("IMMA"), arch)
            for rel, d in files.items():
                if rel.startswith("src/k4/"):       # the K4 kernels must not spill on any architecture
                    for k, v in d["kernels"].items():
                        self.assertEqual((v.get("stack", 0), v.get("spill_st", 0), v.get("spill_ld", 0)), (0, 0, 0), (arch, rel, k))

    def test_kernel_key_drops_the_anonymous_namespace_hash(self):
        # issue 109: the per-translation-unit hash changes between builds; the key must not
        a = "_ZN3imd6detail44_GLOBAL__N__789ef9de_11_contract_cu_97df82c48k5_crt_nILi9ELi1EEE"
        b = "_ZN3imd6detail44_GLOBAL__N__89be24d6_11_contract_cu_0badc0de8k5_crt_nILi9ELi1EEE"
        self.assertEqual(ag.kernel_key(a), ag.kernel_key(b))
        self.assertEqual(ag.kernel_key("_Z10k_mma_peakiPi"), "_Z10k_mma_peakiPi")

    def test_object_sources_only_for_their_architecture(self):
        self.assertTrue(ag.built_for("src/k4/hopper/k4_wgmma_v0.cu", "sm_90a"))
        for arch in ("sm_89", "sm_100a", "sm_120a"):
            self.assertFalse(ag.built_for("src/k4/hopper/k4_wgmma_v0.cu", arch), arch)
        self.assertTrue(ag.built_for("src/k4/sm100/any.cu", "sm_100a"))
        self.assertFalse(ag.built_for("src/k4/sm100/any.cu", "sm_90a"))
        self.assertTrue(all(ag.built_for("src/contract.cu", a) for a in ag.DEFAULT_ARCHS))

    def test_no_trap_and_no_foreign_tensor_core_family(self):
        # issue 109: CUTLASS turns an MMA atom the target lacks into BPT.TRAP silently; the committed rules forbid it everywhere
        rules = json.load(open(ag.DEFAULT_TABLE))["rules"]
        for arch in ag.DEFAULT_ARCHS:
            self.assertIn("BPT", rules["must_not_contain"][arch], arch)
        for arch in ("sm_89", "sm_90a", "sm_120a"):
            self.assertIn("UTCIMMA", rules["must_not_contain"][arch], arch)
        new = copy.deepcopy(table())
        new["sm_89"]["src/k4/k4_cfg0.cu"]["sass"]["BPT"] = 1
        self.assertTrue(any("must not contain BPT" in x for x in ag.compare(new, {"table": table()}, rules)))

    def test_tcgen05_sources_have_the_reviewed_trap_baseline(self):
        # issue 109: a CUTLASS sm100 GEMM has exactly 2 traps of its own; any other count, or traps without a UTCIMMA (the
        # silent missing-atom case), is an error; other sources keep the no-trap rule
        rules = json.load(open(ag.DEFAULT_TABLE))["rules"]
        self.assertEqual(rules["trap_baseline"], {"sm_100a": {"src/k4/sm100/": 2}})
        self.assertIsNone(ag.trap_baseline(rules, "sm_100a", "src/contract.cu"))
        self.assertIsNone(ag.trap_baseline(rules, "sm_90a", "src/k4/sm100/k4_tc05_v0.cu"))
        rel = "src/k4/sm100/k4_tc05_v0.cu"
        ok = {"kernels": {"k": {"regs": 75}}, "sass": {"UTCIMMA": 4, "LDTM": 8, "BPT": 2}}
        base = {"sm_100a": {rel: ok}}
        self.assertEqual(ag.compare(base, {"table": base}, rules), [])
        for sass, msg in (({"UTCIMMA": 4, "LDTM": 8, "BPT": 3}, "exactly 2 BPT"),
                          ({"UTCIMMA": 4, "LDTM": 8}, "exactly 2 BPT"),
                          ({"LDTM": 8, "BPT": 2}, "must contain UTCIMMA")):
            new = {"sm_100a": {rel: {"kernels": ok["kernels"], "sass": sass}}}
            self.assertTrue(any(msg in x for x in ag.compare(new, {"table": {"sm_100a": {rel: dict(new["sm_100a"][rel])}}}, rules)), msg)
        other = {"sm_100a": {"src/contract.cu": {"kernels": {}, "sass": {"BPT": 2}}}}
        self.assertTrue(any("must not contain BPT" in x for x in ag.compare(other, {"table": other}, rules)))

    def test_hopper_only_fp64_kernels_may_trap_on_sm_89_only(self):
        # their launches need compute capability 9.x (hwgemm.cu sm90_here); everywhere else, and in any other source, a trap is an error
        rules = json.load(open(ag.DEFAULT_TABLE))["rules"]
        self.assertEqual(rules["trap_stubs"], {"sm_89": ["src/hwgemm/hw_sm90.cu", "src/hwgemm/hw_own_sm90.cu"]})
        for arch, rel, ok in (("sm_89", "src/hwgemm/hw_sm90.cu", True), ("sm_89", "src/hwgemm/hw_sm80.cu", False),
                              ("sm_90a", "src/hwgemm/hw_sm90.cu", False), ("sm_120a", "src/hwgemm/hw_own_sm90.cu", False)):
            new = {arch: {rel: {"kernels": {}, "sass": {"BPT": 8}}}}
            self.assertEqual(not any("must not contain BPT" in x for x in ag.compare(new, {"table": new}, rules)), ok, (arch, rel))


if __name__ == "__main__":
    unittest.main()
