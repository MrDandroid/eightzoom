import unittest
from verification.action_oracle.state_ref import State
from verification.action_oracle.calculator import calculate


class PublicCalculator(unittest.TestCase):
    def request(self):
        s=State(list(range(52)),0,[20000]*8)
        for _ in range(24):s.apply({'kind':'call'})
        return {'replay':{'deck':s.deck,'button':0,'actions':s.actions},'joint_worlds':[{'holes':{},'weight':1.}]},s

    def test_unknown_opponents_cannot_fall_back_to_actual_deal(self):
        request,state=self.request()
        with self.assertRaisesRegex(ValueError,'Every live opponent'):calculate(request)

    def test_complete_world_is_accepted(self):
        request,state=self.request()
        request['joint_worlds'][0]['holes']={str(i):state.holes[i] for i in state.live if i!=state.actor}
        result=calculate(request)
        self.assertTrue(result['complete']);self.assertIn('means_bb',result['result'])

    def test_nonpositive_time_budget_rejected_before_computation(self):
        request,state=self.request()
        with self.assertRaises(ValueError):calculate(request,0)

    def test_public_replay_rejects_free_fold_and_fractional_units(self):
        request,state=self.request()
        request['replay']['actions'].append({'kind':'fold'})
        with self.assertRaisesRegex(ValueError,'Fold when checking is free'):calculate(request)
        for button,stacks in [(8,[20000]*8),(0,[20000.5]*8)]:
            with self.assertRaises(ValueError):State(list(range(52)),button,stacks)
        with self.assertRaises(ValueError):State(list(range(52)),0,[20000]*8).apply({'kind':'raise','to':800.5})


if __name__=='__main__':unittest.main()
