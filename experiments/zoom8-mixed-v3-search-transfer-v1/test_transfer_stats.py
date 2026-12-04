import unittest
from pathlib import Path
import importlib.util

class TransferStats(unittest.TestCase):
    def test_version_selection_and_units(self):
        file=Path(__file__).with_name("transfer_stats.py")
        self.assertTrue(file.exists(),"missing three-arm adjudication")
        spec=importlib.util.spec_from_file_location("transfer_stats_tested",file)
        m=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        self.assertEqual(m.select({"B-A":True,"C-B":False,"C-A":True}),"B")
        self.assertEqual(m.select({"B-A":False,"C-B":True,"C-A":False}),"KEEP_CURRENT")
        self.assertEqual(m.select({"B-A":True,"C-B":True,"C-A":True}),"C")
        import numpy as np
        a=np.zeros((4,24),dtype=np.int32)
        b=a.copy()
        b[0,0]=192
        s=m.compare(a,b)
        self.assertAlmostEqual(s["gain_bb100"]["estimate"],1.0)
        self.assertEqual(s["gain_bb100"]["clusters"],4)
        self.assertFalse(m.gates(s,s,True)["gain_at_least_3"])
