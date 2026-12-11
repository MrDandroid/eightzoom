import unittest
from server_batch_gate import score


def rows():
    cases = []
    for workers in (112, 224):
        for mode in ("normal", "growth"):
            for index, arm in enumerate(("fixed", "online", "online", "fixed")):
                cases.append(dict(workers=workers, mode=mode, arm=arm, order=index,
                                  seconds=10, iterations=8192, batch=4096, rows=1234, visits=999,
                                  splits=5 if arm=="online" and mode=="growth" else 0))
    return cases


class Gate(unittest.TestCase):
    def test_normal_and_growth_must_pass_individually_on_each_pool(self):
        data = rows()
        self.assertTrue(score(data)["pass"])
        data[1]["seconds"] = 30
        self.assertFalse(score(data)["pass"])

    def test_missing_growth_or_unequal_batch_fails(self):
        data = rows()
        for r in data:
            r["splits"]=0
        self.assertFalse(score(data)["pass"])
        data = rows()
        data[1]["batch"]=32768
        with self.assertRaises(ValueError):
            score(data)

    def test_incomplete_repeat_is_rejected(self):
        with self.assertRaises(ValueError):
            score(rows()[:-1])


if __name__ == "__main__":
    unittest.main()
