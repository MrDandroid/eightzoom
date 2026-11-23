import unittest
from verification.action_oracle.state_ref import State, belief_best_value


class StateReference(unittest.TestCase):
    def test_units_straddle_and_round_order(self):
        s=State(list(range(52)),0,[20000]*8)
        self.assertEqual(s.actor,4)
        self.assertEqual(s.total,[0,100,200,400,0,0,0,0])
        self.assertEqual(s.bounds(),(800,20000))
        for _ in range(8):s.apply({'kind':'call'})
        self.assertEqual(s.street,1);self.assertEqual(s.actor,1)
        self.assertEqual(s.board,[16,17,18]);self.assertEqual(sum(s.total),3200)

    def test_short_allin_does_not_reopen_a_prior_actor(self):
        s=State(list(range(52)),0,[20000,20000,20000,20000,20000,900,20000,20000])
        s.apply({'kind':'raise','to':800})
        s.apply({'kind':'raise','to':900})
        while s.actor!=4:s.apply({'kind':'call'})
        self.assertIsNone(s.bounds())

    def test_fold_is_not_a_free_check(self):
        s=State(list(range(52)),0,[20000]*8)
        for _ in range(8):s.apply({'kind':'call'})
        actor=s.actor;s.apply({'kind':'fold'})
        self.assertFalse(s.folded[actor])

    def test_belief_best_response_cannot_see_world_identity(self):
        self.assertEqual(belief_best_value([[1,-1],[-1,1]],[.5,.5]),0)


if __name__=='__main__':unittest.main()
