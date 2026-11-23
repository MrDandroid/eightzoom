import json
import pathlib
import tempfile
import unittest
from verification.compact_pilot.experiment import mixture_coverage, evaluation_records, write_frozen, judge, verify_probe_states


class ExperimentTests(unittest.TestCase):
    def test_exact_public_context_reconciliation_detects_wrong_pot(self):
        from verification.action_oracle.state_ref import State
        state=State(list(range(52)),0,[20000]*8)
        probe={'visible':{'actor':state.actor,'own_cards':state.holes[state.actor],'board':state.board},
               'context':{'street':state.street,'pot':sum(state.total),'to_call':state.to_call(),
                          'stacks':state.stacks,'live':len(state.live),'position':state.actor},
               'evaluation_only':{'deck':list(range(52)),'button':0,'stacks':[20000]*8,'actions':[]},'menu':state.menu()}
        self.assertEqual(verify_probe_states({'probes':[probe]})['exact_context_matches'],1)
        probe['context']['pot']+=1
        with self.assertRaises(ValueError):verify_probe_states({'probes':[probe]})

    def test_precondition_failure_stops_without_blind_or_claiming_profit(self):
        result=judge(coverage={'B_all_three_seeds_three_streets_pass':False},
                     alias_status='UNKNOWN',statistics=None,formal_complete=False)
        self.assertEqual(result['status'],'FAIL')
        self.assertIn('coverage',result['failed_gates'])
        self.assertFalse(result['teacher_promotion_allowed'])

    def test_no_formal_evidence_cannot_pass_from_engineering_only(self):
        result=judge(coverage={'B_all_three_seeds_three_streets_pass':True},
                     alias_status='CONDITIONAL_GATE_NOT_TRIGGERED',statistics=None,formal_complete=False)
        self.assertEqual(result['status'],'INCONCLUSIVE')

    def test_expected_mixture_support_is_not_union(self):
        document={'models':[dict(arm='b',seed=7,completed=t,path=str(t),
                    weighted_total_by_street=[1,1,1,1],weighted_found_by_street=[v]*4)
                    for t,v in [(10,0),(50,.5),(100,1)]]}
        result=mixture_coverage(document,'b',7,100)
        self.assertAlmostEqual(result['fractions_by_street'][1],.78125)
        self.assertFalse(result['three_streets_pass'])

    def test_records_divide_ticks_by_original_bb_and_share_seed_cluster(self):
        document={'inputs':{'arm_order':['teacher','constant_fold','a','b'],
            'blueprint_profile':{'bb':200},'phase':'dev','checkpoints':[
              {'arm':'a','abstraction_arm':'a','seed':7,'iterations':100,'mixture_members':[]},
              {'arm':'b','abstraction_arm':'b','seed':7,'iterations':100,'mixture_members':[]}]},
            'paired_deck_clusters':[{'source':'audit_recipes','style':'mixed',
              'cluster_indices':[2],'terminal_outcomes':[[[200,-100,0,100],[400,-100,0,200]]]}]}
        records=evaluation_records(document,7,100,mixture=False)
        self.assertEqual(len(records),8)
        b=[r for r in records if r['policy']=='B']
        self.assertEqual([r['payoff_bb'] for r in b],[.5,1.])
        self.assertNotIn('7',b[0]['cluster_id'])

    def test_freeze_cannot_overwrite_prior_design(self):
        with tempfile.TemporaryDirectory() as d:
            path=pathlib.Path(d)/'freeze.json'
            write_frozen(path,{'a':1})
            with self.assertRaises(FileExistsError):write_frozen(path,{'a':2})
            self.assertEqual(json.loads(path.read_text()),{'a':1})


if __name__=='__main__':unittest.main()
