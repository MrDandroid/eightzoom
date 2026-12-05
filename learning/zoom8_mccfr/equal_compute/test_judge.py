"""No-training statistical QA and optional historical payoff replay, outside the blind deck."""
import argparse
import tempfile
import unittest
from pathlib import Path

import numpy as np
import judge


class ScoreTests(unittest.TestCase):
    def test_paired_affine_and_fractional_tail(self):
        rng = np.random.default_rng(3535)
        inputs = []
        for shift in (0, 100, -60):
            ledger = np.zeros((31, 2, 8, 2, 2), dtype="<i4")
            base = rng.integers(-1000, 1000, (31,2,8))
            ledger[...,0,0] = base + shift
            ledger[...,1,0] = base + shift + 28
            inputs.append(ledger)
        result = judge.score_group(inputs)
        np.testing.assert_allclose(result["net"]["gain"]["ci95"], [14,14], atol=1e-9)
        np.testing.assert_allclose(result["tail"]["gain"]["ci95"], [.14,.14], atol=1e-9)
        sorted_payoffs = np.sort(np.concatenate([x[...,0,0].ravel() for x in inputs]))
        mass = len(sorted_payoffs)*.1
        k = int(mass)
        tail = (sorted_payoffs[:k].sum() + (mass-k)*sorted_payoffs[k])/mass/200
        self.assertAlmostEqual(result["tail"]["v6"]["point"], tail)

    def test_noninferiority_is_not_evidence_of_zero_harm(self):
        criteria = dict(tail_margin_bb=.5, minimum_positive_seeds=2, practical_bb100=3)
        def g(mu, lo, hi):
            return dict(gain=dict(point=mu, ci95=[lo,hi]))
        groups = {str(s):dict(net=g(1, -1,3)) for s in judge.SEEDS}
        both = dict(net=g(1,.2,1.8),tail=g(-.2,-.3,-.1))
        state,_,details = judge.verdict(both,groups,criteria)
        self.assertEqual(state,"PASS")
        self.assertFalse(details["practical_point_gain"])
        self.assertEqual(judge.verdict({**both, "tail":g(-1,-2,-.51)},groups,criteria)[0],"FAIL")
        self.assertEqual(judge.verdict({**both, "tail":g(-.4,-1,.2)},groups,criteria)[0],"INCONCLUSIVE")
        self.assertEqual(judge.tail_evidence(both["tail"]["gain"],.5)["direction"],"worse")
        self.assertEqual(judge.tail_evidence(g(.2,.1,.3)["gain"],.5)["direction"],"improved")
        self.assertEqual(judge.tail_evidence(g(-.2,-.3,0)["gain"],.5)["direction"],"uncertain")
        self.assertEqual(judge.tail_evidence(g(.1,0,.3)["gain"],.5)["direction"],"uncertain")


def historical(native, out):
    """The V6 half must replay every payoff and rake byte of the original QA evaluator."""
    base=out/"v6-100m-to-150m-local-validation"
    old=out/"v6-150m-to-300m-local-validation/evaluation/qa_equal"
    original=next(old.glob("attempt-*/run.json"))
    ref=judge.read(original)
    candidates=[]
    for seed in judge.SEEDS:
        path=base/"exports"/str(seed)/"150000000/policy.bin"
        item=judge.identity(path, base/"jobs"/f"seed-{seed}"/"config.json",
                            ref["model_hashes"][2*judge.SEEDS.index(seed)],"v6",seed,150000000)
        candidates.append(item)
    fixture=out/"v7-full-history-engineering-v1/zero-iteration"
    path=fixture/"test-only-policy.bin"
    side=judge.read(fixture/"test-only-policy.bin.export.json")
    v7=judge.identity(path, fixture/"config.json", side["policy_sha256"], "v7",11,side["iteration"])
    spec=dict(hero_seed=11,buckets=ref["input"]["buckets"],models=[candidates[0],v7,*candidates[1:]])
    with tempfile.TemporaryDirectory(dir=out) as temp:
        folder=Path(temp)
        new,_=judge.run_seed(out,native,folder,spec,32,ref["deck_seed"],2)
        orig=np.memmap(original.parent/"data.bin",mode="r",dtype="<i4",shape=(ref["clusters"],3,2,8,3,2))
        np.testing.assert_array_equal(new[...,0,:],orig[:32,0,:,:,0,:])
        del new,orig
    print("512 paired V6 hands match the original QA evaluator in net ticks and rake; V7 used a zero-training fixture.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--native",type=Path)
    p.add_argument("--outputs",type=Path)
    opts=p.parse_args()
    if opts.native:
        historical(opts.native,opts.outputs)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(ScoreTests)
    raise SystemExit(not unittest.TextTestRunner().run(suite).wasSuccessful())
