"""Tests for the mixed-stack matchup scores, clustered uncertainty, and frozen gates."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import score_match as score


class ScoreTests(unittest.TestCase):
    def test_mixed_stack_bounds_and_singleton_seat(self):
        layout=np.array([[10_000,20_000,30_000,40_000,50_000,60_000,10_000,20_000]]*2)
        raw=np.zeros((2,8,9),dtype="<i4")
        for i in range(8):
            raw[:,i,i]=i+1
            raw[:,i,(i+1)%8]=-i-1
        with TemporaryDirectory() as tmp:
            file=Path(tmp)/"test.bin"
            raw.tofile(file)
            np.testing.assert_array_equal(score.read_focal(file,layout),np.tile(np.arange(1,9),(2,1)))
            raw[0,0,0]=-10_001
            raw[0,0,1]=10_001
            raw.tofile(file)
            with self.assertRaisesRegex(ValueError,"bound"):
                score.read_focal(file,layout)
            raw[0,0,0]=-10
            raw[0,0,1]=9
            raw.tofile(file)
            with self.assertRaisesRegex(ValueError,"conservation"):
                score.read_focal(file,layout)

    def test_lower_decile_with_fractional_mass(self):
        table=np.array([[-400,-100,200,200],[200]*4,[200]*4],dtype=np.int32)
        tail, infl=score.expected_shortfall(table)
        self.assertAlmostEqual(tail["cvar10_bb"],-1.75)
        self.assertAlmostEqual(tail["worst10_mean_bb"],-1.25)
        self.assertEqual(tail["worst_hand_bb"],-2)
        np.testing.assert_allclose(infl,[-8.75,-5,-5])

    def test_paired_deal_not_individual_action_or_seat(self):
        keys=[(11,22,"v2"),(33,22,"v2")]
        cells={}
        for key in keys:
            cells[(*key,"v2")]=np.zeros((3,8),dtype=np.int32)
            cells[(*key,"v3")]=np.array([[0]*8,[12]*8,[24]*8],dtype=np.int32)
        res=score.summarize(cells,keys)
        self.assertAlmostEqual(res["delta"]["bb100"],6)
        self.assertAlmostEqual(res["delta"]["se_bb100"],6/np.sqrt(3))
        self.assertEqual(res["tail"]["delta_cvar10_bb"],0)
        self.assertAlmostEqual(res["tail"]["paired95"][0],0)

    def test_equal_encounter_weights_and_stack_bin_ratios(self):
        n=4
        stacks=np.array([[10000,20000,40000,40000,52000,55000,55000,60000]]*n)
        stacks[0,4]=10000
        cells={}
        for h,o,ov in score.ENCOUNTERS:
            cells[h,o,ov,"v2"]=np.zeros((n,8),dtype=np.int32)
            raw=np.full((n,8),2 if ov=="v2" else 6,dtype=np.int32)
            raw[0,4]+=10
            cells[h,o,ov,"v3"]=raw
        res=score.summarize_stratum(cells,stacks)
        self.assertAlmostEqual(res["overall"]["delta"]["bb100"],2+5/32)
        self.assertEqual(len(res["by_encounter"]),12)
        self.assertEqual(len(res["by_seed_pair"]),6)
        self.assertEqual(res["by_hero_stack"]["50_to_under_100"]["focal_seat_layouts"],5)
        self.assertAlmostEqual(res["by_hero_stack"]["50_to_under_100"]["bb100"],3)
        for arm in score.VERSIONS:
            ci=res["by_opponent_version"][arm]["delta"]
            self.assertGreater(ci["simultaneous95"][1],ci["paired95"][1])

    def test_no_automatic_v3_with_tail_or_stack_harm(self):
        overall=dict(delta={"paired95":[1,2]},tail={"paired95":[-1,1]})
        strata={"iid":{"overall":overall,"by_focal_seed":{s:{"delta":{"bb100":x}} for s,x in enumerate([1,1,-1])},
                       "by_opponent_version":{"v2":{"delta":{"simultaneous95":[-1,1]}}}},
                "interior":{"overall":{"delta":{"paired95":[-1,1]}}},
                "boundary":{"overall":{"delta":{"paired95":[-1,1]}}}}
        self.assertEqual(score.decide(strata)["selected"],"V3")
        overall["tail"]["paired95"]=[-2,-1]
        self.assertEqual(score.decide(strata)["selected"],"V2")
        overall["tail"]["paired95"]=[0,1]
        strata["boundary"]["overall"]["delta"]["paired95"]=[-2,-1]
        self.assertEqual(score.decide(strata)["verdict"],"INCONCLUSIVE_OR_MIXED")
        overall["delta"]["paired95"]=[-3,-1]
        strata["iid"]["by_focal_seed"][0]["delta"]["bb100"]=-1
        self.assertEqual(score.decide(strata)["verdict"],"V2_ADVANTAGE")


if __name__=="__main__":
    unittest.main()
