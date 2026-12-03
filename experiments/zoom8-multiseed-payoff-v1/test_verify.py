"""Checks for independent net/rake parity, deal completeness and the control's forced cost."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from verify import check_header, hand_row, verify_file


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.game = dict(bb=200, sb=100, players=8, stacks=[40000]*8, cap_bb=10)
        self.model = dict(manifest="existing.json", seed=22, stage=1000000)
        self.f = dict(clusters=2, deck_seed=77, golden_clusters=2, golden_deck_seed=76,
                      fields=["a","b","c"], version="zoom8-multiseed-payoff-v1",
                      config=dict(game=self.game, sizing={}))
        self.header = dict(type="protocol", version=self.f["version"], phase="parity", deck_seed=76,
                           clusters_per_field=2, fields=3, hero_rotations=8, arm="existing.json", stage=1000000,
                           training_seed=22, search=False, passthrough=False, consumed_sha256={"m":"q"},
                           game=self.game, sizing={})
        self.row = dict(type="cluster", arm="existing.json", field="a", cluster=0, complete_hands=8,
                        conservation_failures=0, illegal_count=0, rake_ticks=[0]*8,
                        returns_ticks=[-100,-200,-400,0,0,0,0,0], returns_original_bb=[-.5,-1.,-2.,0,0,0,0,0])

    def test_draw_stage_and_bound_policy_identity(self):
        self.assertEqual(check_header(self.header,self.f,"parity",self.model,{"m":"q"}),2)
        for change in ({"phase":"fresh"},{"training_seed":11},{"consumed_sha256":{"m":"x"}},{"deck_seed":77}):
            with self.assertRaises(ValueError):
                check_header(self.header|change,self.f,"parity",self.model,{"m":"q"})

    def test_control_cannot_voluntarily_spend_and_rake_cap(self):
        row = self.row | {"arm":"fold_free_check"}
        self.assertEqual(hand_row(row,self.game)[0][2],-400)
        with self.assertRaises(ValueError):
            hand_row(row|{"rake_ticks":[2001]*8},self.game)
        with self.assertRaises(ValueError):
            hand_row(row|{"returns_ticks":[-101]+row["returns_ticks"][1:],
                          "returns_original_bb":[-.505]+row["returns_original_bb"][1:]},self.game)

    def test_all_clusters_present_and_both_return_and_rake_must_match(self):
        rows = [self.row|{"field":name,"cluster":c} for name in self.f["fields"] for c in range(2)]
        summary = dict(type="summary",arm="existing.json",complete_hands=48,illegal_count=0,
                       conservation_failures=0,low_reach=0,counts=[[1,1,0,0]]*4,
                       counter_order=["decisions","informed_or_matched","empty_uniform","missing_uniform"])
        reference = {(r["arm"],r["field"],r["cluster"]): (r["returns_ticks"],r["rake_ticks"]) for r in rows}
        def check_data(path, records, ref):
            path.write_text("\n".join(map(json.dumps,[self.header,*records,summary])),encoding="utf8")
            return verify_file(path,self.f,"parity",self.model,{"m":"q"},ref)
        with TemporaryDirectory() as folder:
            path=Path(folder)/"proof.jsonl"
            self.assertEqual(check_data(path,rows,reference),48)
            with self.assertRaises(ValueError):
                check_data(path,rows[:-1],reference)
            with self.assertRaises(ValueError):
                check_data(path,rows+[rows[-1]],reference)
            with self.assertRaises(ValueError):
                check_data(path,rows,{**reference,("existing.json","b",1):(rows[0]["returns_ticks"],[2]*8)})


if __name__ == "__main__":
    unittest.main()
