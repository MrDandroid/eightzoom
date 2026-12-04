import unittest
from pathlib import Path
import importlib.util

HERE = Path(__file__).resolve().parent

def load():
    path = HERE/"design.py"
    if not path.exists():
        raise AssertionError("missing transfer-specific design")
    spec=importlib.util.spec_from_file_location("transfer_design",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

class TransferDesign(unittest.TestCase):
    def test_distinct_development_final_and_old_schedule(self):
        d=load()
        a,b=d.schedule("dev",2),d.schedule("confirm",2)
        self.assertNotEqual(a["deck_seed"],b["deck_seed"])
        self.assertNotEqual(a["deck_seed"],d.prior.make("dev",2)["deck_seed"])
        self.assertNotEqual(a["stacks"],b["stacks"])
        self.assertTrue(all(len(row)==8 and all(10000<=x<=60000 for x in row) for row in b["stacks"]))
