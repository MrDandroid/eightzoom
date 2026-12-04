import hashlib
import importlib.util
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class FreshSchedules(unittest.TestCase):
    def test_fresh_heldout_shuffle_and_eight_iid_seats(self):
        path = HERE / "schedule.py"
        self.assertTrue(path.exists(), "turn-specific schedule registration is absent")
        spec = importlib.util.spec_from_file_location("turn_schedule", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        dev = module.make("dev", 3)
        confirm = module.make("confirm", 3)
        expected = hashlib.sha256(b"eightzoom/mixed-v3-turn-search-10s-v1/confirm/decks").digest()
        self.assertEqual(confirm["deck_seed"], int.from_bytes(expected[:8],"big"))
        self.assertNotEqual(confirm["deck_seed"], dev["deck_seed"])
        self.assertNotEqual(confirm["stacks"], dev["stacks"])
        self.assertTrue(all(len(row) == 8 and all(10_000 <= v <= 60_000 for v in row)
                            for row in confirm["stacks"]))


if __name__ == "__main__":
    unittest.main()
