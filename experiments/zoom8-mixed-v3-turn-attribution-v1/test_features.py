import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

PATH = Path(__file__).with_name("features.py")

class ActionSemantics(unittest.TestCase):
    def setUp(self):
        self.assertTrue(PATH.exists(), "action semantic decoder missing")
        spec = importlib.util.spec_from_file_location("first_change_features",PATH)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def test_free_action_and_halfpot_bet(self):
        s = SimpleNamespace(actor=0,stacks=[10000,15000],paid=[0,0],total=[1000,1000],bet=0,live=[0,1],to_call=lambda:0)
        self.assertEqual(self.module.action({"kind":"call"},s)["action"],"CHECK")
        bet = self.module.action({"kind":"raise","to":1000},s)
        self.assertEqual((bet["action"],bet["size"],bet["paid_bb"]),("BET","HALF_POT",5))

    def test_jamming_and_covering_are_distinct(self):
        s = SimpleNamespace(actor=0,stacks=[20000,4000],paid=[0,2000],total=[4000,6000],bet=2000,live=[0,1],to_call=lambda:2000)
        self.assertEqual(self.module.action({"kind":"call"},s)["action"],"CALL")
        raise_to = self.module.action({"kind":"raise","to":8000},s)
        self.assertEqual((raise_to["size"],raise_to["all_in"],raise_to["covers_opponent"]),("HALF_POT",False,True))
        shove = self.module.action({"kind":"raise","to":20000},s)
        self.assertEqual((shove["action"],shove["size"],shove["all_in"]),("RAISE","ALL_IN",True))

if __name__ == "__main__":
    unittest.main()
