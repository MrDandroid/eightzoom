import unittest
from pathlib import Path
import tempfile

import numpy as np

from score import DT, BB, choose, fit_one, open_rows, tail, summarize, SEEDS

def make(n):
    a=np.zeros((n,3,5,8), DT)
    a['raiser']=255
    a['base']=255
    for d in range(n):
        for s in range(3):
            # One eligible seat/layout each; duplicate exposures to the same deck
            # deliberately cannot qualify a parent/child by themselves.
            for f in range(5):
                x=a[d,s,f,0]
                x['key']=123
                x['bucket']=7
                x['raiser']=0 if d%2==0 else 4
                x['base']=0
                x['positive']=1
                x['check']=x['v6']=100
                x['bet']=100+(600 if d%2==0 else -1000)
    return a

class TestAnalysis(unittest.TestCase):
    def test_parent_never_reads_raiser(self):
        x=make(60)[:,0]
        p,st=fit_one(x)
        self.assertEqual(p['parent_decks'][0],60)
        self.assertEqual(p['child_decks'][0,0],30)
        self.assertEqual(p['a'][0],0)
        self.assertEqual(p['b'][0,0],1)
        self.assertEqual(p['b'][0,4],0)
        self.assertEqual(p['b'][0,2],0)
        a,b,_,_,diff,_,_=choose(x,p)
        self.assertFalse((a!=x['v6']).any())
        self.assertEqual(int(diff.sum()),150)
        self.assertTrue((b==np.where(x['raiser']==0,700,x['v6'])).all())
        new=x.copy(); new['key']=0
        a,b,*_=choose(new,p)
        self.assertTrue(np.array_equal(new['v6'],a)); self.assertTrue(np.array_equal(a,b))
    def test_low_support(self):
        a=make(3)[:,0]
        p,st=fit_one(a)
        self.assertEqual(p['a'][0],-1)
        self.assertTrue((p['b']==-1).all())
    def test_weighted_source(self):
        x=make(24)[:,0]
        x['bet'][:,:,0]=x['check'][:,:,0]+100
        x['bet'][:,3:,0]=x['check'][:,3:,0]-280
        p,_=fit_one(x)
        self.assertAlmostEqual(p['parent_ev'][0],5/200)
        self.assertEqual(p['a'][0],1)
    def test_full_outcome(self):
        x=make(60)
        arms=[np.empty(x.shape,t) for t in [np.int32,np.int32,bool,bool,bool,bool,bool]]
        for idx in range(3):
            p,_=fit_one(x[:,idx])
            for a,v in zip(arms,choose(x[:,idx],p)): a[:,idx]=v
        r=summarize(x,arms,[0,1,2],[0,1,2,3,4])
        self.assertEqual(r['raw_full_hands'],60*3*5*8)
        self.assertEqual(r['B_minus_A_BB100'][0],3*.5/8*100)
        self.assertEqual(r['A_B_different_hand_rate'],.5/8)
        self.assertEqual(r['B_minus_A_BB100_by_last_raiser_additive']['hero'][0],r['B_minus_A_BB100'][0])
        self.assertEqual(r['tail_B_minus_A_BB_per_hand_IF95'][0],0)
    def test_tail_fractional_and_weighted(self):
        x=np.array([[[[-1000],[-500]]],[[[500],[600]]],[[[700],[900]]]],dtype=np.int32)
        t,q=tail(x,np.array([.1,.9]))
        self.assertEqual(q,-500)
        self.assertAlmostEqual(t.mean(),(-.1*1000-.2*500)/.3/BB)
    def test_raw_consistency(self):
        x=make(3)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as td:
            p=Path(td)/"trace.bin"
            x.tofile(p)
            self.assertTrue(np.array_equal(x,open_rows(p)))
            x['check']+=1; x.tofile(p)
            with self.assertRaises(AssertionError): open_rows(p)
if __name__=="__main__": unittest.main()
