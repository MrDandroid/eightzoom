import os
import tempfile
import unittest
from pathlib import Path

import judge


class EqualIterationsTests(unittest.TestCase):
    def test_short_or_unchained_exports_never_count_as_final(self):
        rec = dict(seed=11, iteration=300000000, snapshot_count=169,
                   extension_sha256="b"*64, checkpoint_sha256="a"*64)
        side = dict(rec)
        judge.check_final(rec, side, 11)
        for overrides in ({"iteration":150000000}, {"snapshot_count":168},
                          {"extension_sha256":"c"*64}, {"checkpoint_sha256":None}):
            with self.assertRaises(ValueError):
                judge.check_final({**rec, **overrides}, side, 11)

    def test_cost_uses_contiguous_measured_steps_and_preserves_missing_cpu(self):
        steps = [dict(from_iteration=a, to_iteration=b, wall_seconds=3., cpu_seconds=None)
                 for a,b in zip((0,*judge.STOPS[:-1]),judge.STOPS)]
        steps[0]["cpu_seconds"] = 45.
        summary = judge.cost_total(steps)
        self.assertEqual(summary["wall_seconds"], len(steps)*3.)
        self.assertIsNone(summary["cpu_seconds"])
        self.assertEqual(summary["recorded_cpu_seconds"], 45.)
        with self.assertRaises(ValueError):
            judge.cost_total(steps[:2]+steps[3:])
        with self.assertRaises(ValueError):
            judge.cost_total([*steps,steps[-1]])

    def test_same_rules_comparison_catches_an_unintended_sizing_change(self):
        cfg = {"format":"zoom8-mixed-depth-v6", "threads":20, "sizing":[.5,1],
               "mixed_depth":{"representation":"a","rake_bps":500}}
        v7 = {**cfg, "format":"zoom8-mixed-depth-v7",
              "mixed_depth":{**cfg["mixed_depth"], "representation":"b"}}
        self.assertEqual(judge.settings(cfg),judge.settings(v7))
        self.assertNotEqual(judge.settings(cfg),judge.settings({**v7,"sizing":[1]}))

    def test_interrupted_session_keeps_only_a_lower_bound_on_time(self):
        old = {"wall_seconds":1200.,"cpu_seconds":None}
        resources = dict(complete_accounting=False,interrupted_calls_without_totals=["native-1.log"],
                         native_training_wall_seconds=1000.,native_training_cpu_seconds=15000.)
        rec = dict(wall_seconds=1000.,cpu_seconds=15000.,resources=resources)
        partial = judge.compare_cost(old,rec)
        self.assertIsNone(partial["delta_wall_seconds"])
        self.assertIsNone(partial["v7_wall_seconds"])
        self.assertEqual(partial["v7_wall_lower_bound_seconds"],1000.)
        self.assertIn("至少",judge.cost_line("11",partial))
        resources.update(complete_accounting=True,interrupted_calls_without_totals=[])
        self.assertEqual(judge.compare_cost(old,rec)["delta_wall_seconds"],-200.)

    @unittest.skipUnless(os.environ.get("EIGHTZOOM_QA_MATCH"), "requires local release and historical ledger")
    def test_historical_300m_arm_replays_same_ticks_and_rake(self):
        from numpy import memmap, testing
        outputs = Path("E:/eightzoom/outputs")
        orig = next((outputs/"v6-150m-to-300m-local-validation/evaluation/final").glob("*/run.json"))
        reference = judge.stats.read(orig)
        candidates = []
        for index in (1,2,4):
            row = reference["input"]["models"][index]
            path = Path(row["path"])
            cfg = path.parents[3]/"jobs"/f"seed-{row['seed']}"/"config.json"
            candidates.append(judge.stats.identity(path,cfg,row["sha256"],"v6",row["seed"],row["stage"]))
        fixture = outputs/"v7-full-history-engineering-v1/zero-iteration"
        meta = judge.stats.read(fixture/"test-only-policy.bin.export.json")
        v7 = judge.stats.identity(fixture/"test-only-policy.bin",fixture/"config.json",meta["policy_sha256"],
                                  "v7",11,meta["iteration"])
        spec = dict(hero_seed=11,buckets=reference["input"]["buckets"],
                    models=[candidates[0],v7,*candidates[1:]])
        n=32
        with tempfile.TemporaryDirectory(dir=outputs) as temp:
            ledger,_ = judge.stats.run_seed(outputs,Path(os.environ["EIGHTZOOM_QA_MATCH"]),Path(temp),
                                            spec,n,reference["deck_seed"],2)
            old=memmap(orig.parent/"data.bin",mode="r",dtype="<i4",shape=(reference["clusters"],3,2,8,3,2))
            try:
                testing.assert_array_equal(ledger[...,0,:],old[:n,0,:,:,1,:])
            finally:
                del ledger,old
