import unittest
from verification.action_oracle.state_ref import State
from verification.action_oracle.oracle_core import river_values, exact_equity, terminal_net


def c(text):return ['23456789TJQKA'.index(x[0])*4+'cdhs'.index(x[1]) for x in text.split()]


class OracleCore(unittest.TestCase):
    def test_known_showdown_equity_and_blockers(self):
        result=exact_equity([c('Ac Ad'),c('Kc Kd')],c('2c 3d 7h 8s 9c'))
        self.assertEqual(result['equity'],[1.,0.]);self.assertEqual(result['runouts'],1)
        with self.assertRaises(ValueError):exact_equity([c('Ac Ad'),c('Ac Kd')],c('2c 3d 7h 8s 9c'))
        with self.assertRaises(ValueError):exact_equity([c('Ac'),c('Kc Kd')],c('2c 3d 7h 8s 9c'))

    def test_invalid_hidden_world_mixture_rejected(self):
        a=State(list(range(52)),0,[20000]*8)
        for _ in range(24):a.apply({'kind':'call'})
        b=a.clone();b.holes[a.actor]=[50,51]
        with self.assertRaises(ValueError):river_values([{'state':a,'weight':.5},{'state':b,'weight':.5}],a.actor,'station')
        with self.assertRaises(ValueError):river_values([{'state':a,'weight':-1.}],a.actor,'station')

    def test_river_allin_call_and_fold_have_exact_full_net_semantics(self):
        s=State(list(range(52)),0,[20000]*8)
        s.street=3;s.fullboard=c('2c 3d 7h 8s 9c');s.holes=[[] for _ in range(8)]
        s.holes[0]=c('Ac Ad');s.holes[1]=c('Kc Kd');s.actor=0
        s.folded=[False,False]+[True]*6;s.total=[10000,20000]+[0]*6
        s.paid=[0,10000]+[0]*6;s.stacks=[10000,0]+[0]*6;s.bet=10000;s.acted=[False,True]+[True]*6
        values=river_values([{'state':s,'weight':1.}],hero=0,response='station')
        self.assertEqual(values['0'],-50.)
        self.assertEqual(values['1'],95.)

    def test_single_survivor_does_not_need_hidden_hands(self):
        s=State(list(range(52)),0,[20000]*8);s.folded=[True]*8;s.folded[4]=False;s.terminal=True
        self.assertEqual(sum(terminal_net(s)),0)

    def test_correlated_multiway_ranges_not_two_independent_heads_up_games(self):
        s=State(list(range(52)),0,[20000]*8);s.street=3;s.fullboard=c('2c 3d 7h 8s 9c')
        s.actor=0;s.holes=[c('Qc Qd'),c('Ac Ad'),c('Jc Jd')]+[[] for _ in range(5)]
        s.folded=[False]*3+[True]*5;s.total=[10000,20000,20000]+[0]*5;s.paid=[0,10000,10000]+[0]*5
        s.stacks=[10000]+[0]*7;s.bet=10000;s.acted=[False]+[True]*7
        other=s.clone();other.holes[1]=c('Jh Js');other.holes[2]=c('Ah As')
        values=river_values([{'state':s,'weight':.5},{'state':other,'weight':.5}],0,'station')
        self.assertEqual(values['1'],-100.)
        self.assertEqual(values['0'],-50.)


if __name__=='__main__':unittest.main()
