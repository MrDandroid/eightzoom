import unittest
from pathlib import Path
from . import bank_portability as bp


class BankRelocation(unittest.TestCase):
    def test_rejects_absolute_traversal_and_empty_relative_names(self):
        root=Path(__file__).parent
        for text in ("", "../file", "C:/external/file", "/root/file", r"..\a", "."):
            with self.assertRaises(ValueError):
                bp.relative_file(root,text)

    def test_rejects_late_component_substitution_and_mismatched_seed(self):
        a=dict(seed=11,planned_iterations=256,config_sha256="a",components=list(range(16)))
        b=dict(a,components=list(range(64)))
        bp.prefix(a,b)
        for bad in (dict(b,seed=22),dict(b,components=[99,*range(1,64)]),dict(b,components=list(range(63)))):
            with self.assertRaises(ValueError):
                bp.prefix(a,bad)
