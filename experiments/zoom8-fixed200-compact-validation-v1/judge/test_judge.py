"""Regression tests using the signed 200BB judge witnesses emitted by run_eval.py."""
import copy
import json
import unittest
from collections import Counter

from check_baselines import BASE, check_trace


class TraceChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (BASE / "raw/new-1000000-11.jsonl").open("rb") as handle:
            cls.header = json.loads(next(handle))
            cls.row = json.loads(next(handle))
        cls.hero = next(i for i, log in enumerate(cls.row["audit"]) if log["hero"])

    def replay(self, row):
        return check_trace(row, self.header, self.hero, {}, {}, Counter())

    def test_real_trace(self):
        self.assertGreater(self.replay(self.row).sum(), 0)

    def test_wrong_compact_key(self):
        row = copy.deepcopy(self.row)
        row["audit"][self.hero]["hero"][0]["key"] ^= 1
        with self.assertRaisesRegex(ValueError, "public abstraction"):
            self.replay(row)

    def test_wrong_terminal_chips(self):
        row = copy.deepcopy(self.row)
        row["net"][self.hero] += 1
        with self.assertRaisesRegex(ValueError, "eight-seat return"):
            self.replay(row)

    def test_optional_shove_status(self):
        row = copy.deepcopy(self.row)
        row["optional_shove"][self.hero] = not row["optional_shove"][self.hero]
        with self.assertRaisesRegex(ValueError, "shove classification"):
            self.replay(row)


if __name__ == "__main__":
    unittest.main()
