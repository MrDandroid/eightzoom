"""The diagnostic control contains no learned state dependence."""
import json
from pathlib import Path
import unittest
import torch
from neural_multiway.constant_control import control_document
from neural_multiway.model import masked_probabilities


class ConstantControlTests(unittest.TestCase):
    def test_all_weights_and_hidden_biases_are_zero(self):
        profile = json.loads(Path("configs/neural-multiway-v1-profile.json").read_text())
        document = control_document(profile)
        expected = [80., 0.] + [-80.] * 11
        for name in ("avg", "q"):
            network = document[name]
            for group in ("card", "seat", "head"):
                for i, layer in enumerate(network[group]):
                    self.assertTrue(all(x == 0 for x in layer["weight"]))
                    if group == "head" and i == len(network[group])-1:
                        self.assertEqual(layer["bias"], expected)
                    else:
                        self.assertTrue(all(x == 0 for x in layer["bias"]))
            self.assertTrue(all(x == 0 for field in network["gru"].values() for x in field))
        self.assertTrue(document["metadata"]["diagnostic_control_not_learned"])
        self.assertFalse(document["metadata"]["counts_as_training_seed"])
        self.assertFalse(document["metadata"]["used_for_training"])

    def test_masked_distribution_folds_if_facing_and_checks_if_free(self):
        logits = torch.tensor([[80., 0.] + [-80.] * 11] * 2)
        mask = torch.ones((2, 13), dtype=torch.bool)
        mask[1, 0] = False
        probabilities = masked_probabilities(logits, mask)
        self.assertEqual(probabilities.argmax(1).tolist(), [0, 1])
        self.assertEqual(probabilities[0, 0].item(), 1.)
        self.assertEqual(probabilities[1, 1].item(), 1.)
        self.assertEqual(probabilities[1, 0].item(), 0.)


if __name__ == "__main__":
    unittest.main()
