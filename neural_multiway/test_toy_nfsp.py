import unittest
import numpy as np
from neural_multiway.toy_nfsp import Reservoir, NFSP, kuhn_observation, kuhn_episode, masked_probs

class ToySemantics(unittest.TestCase):
    def test_all_kuhn_rewards(self):
        # Check/check, bet/fold, bet/call, check/bet/fold, check/bet/call.
        for actions, expected in [([0,0],-1.),([1,0],1.),([1,1],-2.),([0,1,0],-1.),([0,1,1],-2.)]:
            queue=iter(actions)
            traces,reward=kuhn_episode((0,2),lambda p,s: next(queue))
            self.assertEqual(reward,[expected,-expected])
            for p in range(2):
                self.assertEqual(sum(t[2] for t in traces[p]),reward[p])
                for t in traces[p]: self.assertIn(t[1],(0,1))
    def test_neural_known_best_response_and_ce(self):
        import torch
        torch.set_num_threads(2)
        learner=NFSP(2,1,2,seed=42)
        # Matching Pennies vs fixed opponent action 0: player 0 must match.
        for _ in range(256):
            learner.ingest([[(0,0,1.,0,True),(0,1,-1.,0,True)],[(0,1,1.,0,True)]],[True,True])
        for _ in range(150): learner.train(1)
        avg,br=learner.agents[0].tables(0)
        self.assertEqual(int(br[0].argmax()),0)
        self.assertAlmostEqual(float(avg[0,0]),.5,delta=.08)
        self.assertGreater(learner.agents[0].counts()['q_parameter_l2_change'],.01)
        self.assertGreater(learner.agents[1].tables(0)[0][0,1],.9)

    def test_mask(self):
        p = masked_probs(np.array([10., 2., -4.]), [False, True, True])
        self.assertEqual(p[0], 0.)
        self.assertAlmostEqual(float(p.sum()), 1.)
        with self.assertRaises(ValueError): masked_probs(np.zeros(2), [False, False])
    def test_information(self):
        self.assertEqual(kuhn_observation(0, 1, ''), 2)
        self.assertEqual(kuhn_observation(0, 1, 'pb'), 3)
        with self.assertRaises(ValueError): kuhn_observation(0, 1, 'b')
    def test_rewards_transitions(self):
        # P0 checks, P1 bets, P0 calls: two P0 decision transitions.
        traces, reward = kuhn_episode((0, 2), lambda p,s: 0 if p == 0 and s % 2 == 0 else 1)
        self.assertEqual(reward, [-2., 2.])
        self.assertEqual(len(traces[0]), 2)
        self.assertEqual(traces[0][0], (0, 0, 0., 1, False))
        self.assertEqual(traces[0][1][2], -2.)
        self.assertTrue(traces[0][1][-1])
    def test_reservoir(self):
        r = Reservoir(100, np.random.default_rng(9))
        for x in range(10000): r.add(x)
        self.assertEqual(r.seen, 10000)
        self.assertEqual(len(r.data), 100)
        # Broad deterministic diagnostic against FIFO or first-k storage.
        self.assertTrue(3000 < np.mean(r.data) < 7000)
    def test_mode_conditioning(self):
        learner = NFSP(2, 6, 2, seed=7, reservoir_size=100)
        learner.ingest([[(0,0,1.,0,True)], [(0,1,-1.,0,True)]], [True,False])
        self.assertEqual([len(x.replay) for x in learner.agents], [1,1])
        self.assertEqual([x.average.seen for x in learner.agents], [1,0])
        modes = learner.sample_modes(1000)
        self.assertEqual(modes.shape,(1000,2))
        self.assertTrue(.07 < modes.mean() < .13)
        # Collector receives one fixed mode per player for the whole episode.
        seen=[]
        traces,_=kuhn_episode((0,2), lambda p,s: seen.append(p) or (0 if p==0 and s%2==0 else 1))
        learner.ingest(traces,[True,False])
        self.assertEqual(learner.agents[0].average.seen,3)
        self.assertEqual(learner.agents[1].average.seen,0)

if __name__=='__main__': unittest.main()
