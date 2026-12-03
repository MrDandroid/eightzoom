import unittest
from score_candidate import gate


class CandidateGate(unittest.TestCase):
    def test_three_streets_and_two_seeds_required(self):
        rates={v:{s:dict(matched_fraction=.1 if v=="v1" else .2) for s in ("flop","turn","river")} for v in ("v1","v2")}
        f=dict(practical_gain_bb100=25,power_alternative_bb100=50,power=.8,power_sd_inflation=1.15,
               minimum_confirm_iid_deals=1024,max_confirm_deals=24576)
        seeds={"11":{"gain":{"bb100":2}},"22":{"gain":{"bb100":1}},"33":{"gain":{"bb100":-3}}}
        scores=dict(results={"iid":{"by_seed":seeds}},iid_paired_cluster_sd_bb100=800)
        good=gate(scores,dict(coverage=rates),f)
        self.assertTrue(good["eligible_for_blind"])
        self.assertGreaterEqual(good["planned_primary_power"],.8)
        rates["v2"]["river"]["matched_fraction"]=.1
        self.assertFalse(gate(scores,dict(coverage=rates),f)["eligible_for_blind"])
        rates["v2"]["river"]["matched_fraction"]=.3
        seeds["22"]["gain"]["bb100"]=0
        self.assertFalse(gate(scores,dict(coverage=rates),f)["eligible_for_blind"])
