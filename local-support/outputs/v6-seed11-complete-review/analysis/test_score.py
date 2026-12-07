from pathlib import Path
import hashlib
import json
import struct
import tempfile
import unittest
import numpy as np
import score as s
import postrun_qa_score as qa

def fixture(path,deck_seed,low_support=False):
    path.mkdir()
    n=80
    # Two distinct ordered histories with identical observed tokens.
    first=bytes([0,1,0,1,0]); second=bytes([0,2,1,2,0])
    paths=[first+second,second+first]; ids=[]
    with (path/"histories.bin").open("wb") as f:
        for item in paths:
            hi,lo=struct.unpack(">QQ",hashlib.sha256(item).digest()[:16])
            ids.append((hi,lo)); f.write(struct.pack("<QQH",hi,lo,2)+item)
    rows=[]
    hands=np.zeros((n,1,5,8,14),dtype="<i4")
    for d in range(n):
        for seed in range(1):
            for field in range(5):
                for seat in range(8):
                    pos=(d%2 if not low_support else int(d==0))
                    fpay=-100
                    # base is a pure fold, parent prefers fold (negative values larger).
                    cpay=fpay+(20+d%5 if pos else -30-d%3)
                    rows.append((d,123,*ids[pos],23,2,seed,field,seat,2,0,0,fpay,fpay,cpay,300))
                    hands[d,seed,field,seat]=[fpay,fpay,cpay if pos else fpay,0,0,0,1,1,1,1,1,1,pos,2*pos]
    np.array(rows,s.NODE).tofile(path/"nodes.bin")
    hands.tofile(path/"data.bin")
    (path/"run.json").write_text(json.dumps({"deck_seed":deck_seed,"clusters":n}))

class Verification(unittest.TestCase):
    def test_discovery_persistence_and_holdout_replay(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as q:
            root=Path(q); dev=root/"dev"; val=root/"final"; fit=root/"fit"; out=root/"results"
            fixture(dev,100); fixture(val,101)
            s.fit(dev/"nodes.bin",fit)
            rules=(fit/"rules.tsv").read_text().splitlines()
            self.assertEqual(len(rules),1+3)
            s.score(val/"nodes.bin",val/"data.bin",fit,out)
            result=s.jread(out/"results.json")
            for name in ["pairs","bagpairs"]:
                ev=result["reversals"][name]
                self.assertEqual(ev["holm_confirmed_exact_pairs"],1)
                self.assertTrue(ev["opposing_signs_confirmed_in_aggregate"])
            merged=result["groups"]["all"]["all"]
            self.assertEqual(merged["changed_hand_rate"],.5)
            self.assertAlmostEqual(merged["B-A_bb100"][0],5.5)
            self.assertEqual(merged["first_divergence_street_additive_bb100"]["turn"],merged["B-A_bb100"])
            self.assertTrue(result['all_single_seed_assessable_criteria_pass'])
            self.assertIsNone(result['criteria']['seed_replication'])
            self.assertFalse(result["recommend_separate_capped_abstraction_training_pilot"])

    def test_partitioning_matches_unpartitioned_for_many_keys(self):
        n=80; x=np.zeros(n*300,s.NODE); rng=np.random.default_rng(3)
        x['key']=rng.choice(np.array([2**64-1,0,2**63,2048,15,1234],dtype=np.uint64),len(x))
        x['deck']=rng.integers(0,n,len(x)); x['lo']=rng.integers(0,5,len(x)); x['field']=rng.integers(0,5,len(x))
        x['fold']=-80; x['call']=rng.integers(-160,128,len(x))
        standard=s.fit_seed(x,n); bounded=s.fit_bounded(x,n,1000)
        for k in standard: np.testing.assert_array_equal(standard[k],bounded[k])

    def test_same_deck_many_seats_do_not_give_child_support(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as q:
            p=Path(q)/"dev"; fixture(p,100,True)
            x,_=s.get_nodes(p/"nodes.bin")
            param=s.fit_seed(x[x["seed"]==0],80)
            self.assertEqual(len(param["pk"]),1); self.assertEqual(len(param["ck"]),1)
            self.assertEqual(len(s.pairing(param)),0)
            del x

    def test_duplicate_decks_rejected(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as q:
            root=Path(q); dev=root/"dev"; fixture(dev,111)
            s.fit(dev/"nodes.bin",root/"rules")
            with self.assertRaises(AssertionError):s.score(dev/"nodes.bin",dev/"data.bin",root/"rules",root/"score")

    def test_replay_drift_on_one_hand_rejected(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            root=Path(d); dev=root/'dev'; val=root/'val'; fixture(dev,1); fixture(val,2)
            s.fit(dev/'nodes.bin',root/'rules')
            with (val/'data.bin').open('r+b') as f: f.write(struct.pack('<i',-8))
            with self.assertRaisesRegex(AssertionError,'same hand'):
                qa.score(val/'nodes.bin',val/'data.bin',root/'rules',root/'score')

    def test_no_eligible_nodes_and_fractional_tail(self):
        q=s.fit_seed(np.empty(0,s.NODE),40)
        self.assertEqual(len(q["ck"]),0)
        self.assertEqual(s.pairing(q).shape,(0,2))
        vals=np.arange(13,dtype=np.int32).reshape(13,1,1,1)
        self.assertAlmostEqual(s.tail_series(vals,np.ones(1)).mean(),(.3/1.3)/200)

if __name__=="__main__":unittest.main()
