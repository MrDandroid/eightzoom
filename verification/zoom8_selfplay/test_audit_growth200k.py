import unittest
from .audit_growth200k import tick_row

class StrictRows(unittest.TestCase):
    def row(self):return dict(arm='a',field='rank_price_tree',cluster=0,complete_hands=8,illegal_count=0,conservation_failures=0,returns_ticks=[200]*8,returns_original_bb=[1.]*8,rake_ticks=[0]*8)
    def test_scalar_or_single_return_is_not_broadcast(self):
        for value in [200,[200]]:
            r=self.row();r['returns_ticks']=value
            with self.assertRaises(ValueError):tick_row(r,8,'a')
    def test_negative_cluster_and_wrong_units_are_rejected(self):
        r=self.row();r['cluster']=-1
        with self.assertRaises(ValueError):tick_row(r,8,'a')
        r=self.row();r['returns_original_bb']=[.5]*8
        with self.assertRaises(ValueError):tick_row(r,8,'a')

if __name__=='__main__':unittest.main()
