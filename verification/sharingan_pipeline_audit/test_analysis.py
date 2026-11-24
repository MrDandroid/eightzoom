import unittest
from .analyze import first_divergence,hand_group

class AttributionTests(unittest.TestCase):
    def test_empty_average_is_not_a_missing_key(self):
        self.assertEqual(hand_group([dict(output_source='CURRENT_REGRET_SUBSTITUTE')]),'TABLE_ONLY')
    def test_mixed_is_one_hand(self):
        self.assertEqual(hand_group([dict(output_source='HEURISTIC_FALLBACK'),dict(output_source='AVERAGE_BLUEPRINT')]),'MIXED_TABLE_FALLBACK')
    def test_first_changed_action_has_shared_prefix(self):
        def row(action,source,ret):return dict(history=[[2,0,action]],return_bb=ret,hero=2,hero_hole=[4,8],decisions=[dict(history_index=0,visible_board=[],actor=2,output_source=source)])
        a=row('Fold','HEURISTIC_FALLBACK',0);b=row('Call','CURRENT_REGRET_SUBSTITUTE',1)
        self.assertEqual(first_divergence(a,b),('HEURISTIC_FALLBACK -> CURRENT_REGRET_SUBSTITUTE',0))
    def test_identical_history_cannot_change_payoff(self):
        a=dict(history=[[2,0,'Fold']],return_bb=0)
        self.assertEqual(first_divergence(a,a),('IDENTICAL_ACTION_HISTORY',None))
        with self.assertRaises(AssertionError):first_divergence(a,dict(a,return_bb=1))

if __name__=='__main__':unittest.main()
