import unittest
import copy
import io
import tempfile
from pathlib import Path
import numpy as np
import torch
from neural_multiway.model import Network, batch_observations, masked_probabilities
from neural_multiway.training import Reservoir, masked_double_q_target, Learner


def observation(history=()):
    global_features = [0.] * 46
    global_features[20] = global_features[21] = 1.
    return {"cards": [0.] * 208, "seats": [0.] * 176,
            "global": global_features, "history": list(history)}


class MathematicalTests(unittest.TestCase):
    def test_reproduction_budget_cannot_silently_exceed_72_hours(self):
        import json
        from neural_multiway.train import load_budget
        with tempfile.TemporaryDirectory() as folder:
            context=Path(folder)/"budget.json"
            context.write_text(json.dumps({"started_utc":"2026-01-01T00:00:00Z","deadline_utc":"2026-01-04T00:00:00Z","maximum_wall_hours":72}))
            load_budget(context)
            context.write_text(json.dumps({"started_utc":"2026-01-01T00:00:00Z","deadline_utc":"2026-01-05T00:00:00Z","maximum_wall_hours":96}))
            with self.assertRaises(ValueError):load_budget(context)

    def test_resume_rejects_a_changed_sampler(self):
        from neural_multiway.train import validate_resume_sampler, sha
        with tempfile.TemporaryDirectory() as folder:
            executable=Path(folder)/"sampler.exe"
            executable.write_bytes(b"pinned sampler")
            extra={"executable_sha256":sha(executable)}
            validate_resume_sampler(extra, executable)
            executable.write_bytes(b"different sampler")
            with self.assertRaises(ValueError):
                validate_resume_sampler(extra, executable)

    def test_double_q_bootstrap_cannot_choose_an_illegal_action(self):
        online = torch.tensor([[1., 1000., 4.], [99., 100., 101.]])
        target = torch.tensor([[2., 999., 7.], [55., 66., 77.]])
        mask = torch.tensor([[True, False, True], [False, False, False]])
        result = masked_double_q_target(torch.tensor([1., -2.]),
                                       torch.tensor([False, True]), online, target, mask)
        torch.testing.assert_close(result, torch.tensor([8., -2.]))

    def test_empty_nonterminal_menu_is_rejected(self):
        with self.assertRaises(ValueError):
            masked_double_q_target(torch.tensor([0.]), torch.tensor([False]),
                                   torch.zeros(1, 2), torch.zeros(1, 2),
                                   torch.zeros(1, 2, dtype=torch.bool))

    def test_mask_and_complete_public_sequence(self):
        net = Network()
        states = [observation(), observation([[0.] * 20 for _ in range(300)])]
        batch = batch_observations(states, "cpu")
        self.assertEqual(batch[3].shape[1], 300)
        self.assertEqual(batch[4].tolist(), [0, 300])
        with torch.no_grad():
            probabilities = masked_probabilities(net(*batch), batch[2][:, 20:33] > .5)
        torch.testing.assert_close(probabilities.sum(1), torch.ones(2))
        self.assertTrue(torch.all(probabilities[:, 2:] == 0))

    def test_reservoir_resume_preserves_the_sample_stream(self):
        reservoir = Reservoir(17, 19)
        for i in range(100): reservoir.add(i)
        resumed = Reservoir.from_state(reservoir.state())
        for i in range(100, 1000):
            reservoir.add(i); resumed.add(i)
        self.assertEqual(reservoir.items, resumed.items)
        self.assertEqual(reservoir.seen, 1000)
        self.assertEqual(len(reservoir.items), 17)
        self.assertEqual(reservoir.sample(12), resumed.sample(12))

    def test_reservoir_does_not_only_retain_recent_experience(self):
        means=[]
        for seed in range(100):
            reservoir=Reservoir(50, seed)
            for i in range(1000): reservoir.add(i)
            means.append(np.mean(reservoir.items))
        self.assertLess(abs(np.mean(means)-499.5), 15.)

    def test_training_resume_preserves_optimizer_rng_replay_and_next_updates(self):
        torch.set_num_threads(1)
        config={"q_lr":.0003,"average_lr":.0003,"replay_capacity":32,
                "reservoir_capacity":32,"batch_size":4,"warmup_transitions":4,
                "reward_scale_bb":100.,"gradient_clip":10.,"target_update_steps":2}
        learner=Learner(config,123,"cpu")
        for i in range(16):
            state=observation([[float(i%2)]*20])
            learner.add({"state":state,"action":i%2,"reward":float(i-8),
                         "next":None if i%3==0 else state,"br":i%2==0})
        learner.update(2)
        saved=io.BytesIO();torch.save(learner.state(),saved)
        expected_losses=learner.update(3)
        expected={key:value.clone() for key,value in learner.average.state_dict().items()}
        saved.seek(0);restored=Learner.from_state(torch.load(saved,weights_only=False),"cpu")
        actual_losses=restored.update(3)
        self.assertEqual(actual_losses,expected_losses)
        for key,value in restored.average.state_dict().items():
            torch.testing.assert_close(value,expected[key],rtol=0,atol=0)
        self.assertEqual(restored.q_updates,5)
        self.assertEqual(restored.reservoir.seen,8)


if __name__ == "__main__": unittest.main()
