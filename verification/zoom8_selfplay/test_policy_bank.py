import json
from pathlib import Path
import tempfile
import unittest

from verification.zoom8_selfplay import policy_bank as bank


class PolicyBankTests(unittest.TestCase):
    def test_selector_ranges_and_early_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"bank.json"
            draws=[i*(1<<61) for i in range(8)]
            for count in (16,64):
                manifest=dict(format=bank.FORMAT,profile=bank.PROFILE,selection="uniform-per-seat-per-hand",
                              planned_iterations=64,iteration=count,components=[{"iteration":i+1} for i in range(count)])
                path.write_text(json.dumps(manifest))
                self.assertEqual([p["iteration"] for p in bank.select_hand(path,draws)],[i*count//8+1 for i in range(8)])
                self.assertEqual(bank.select_hand(path,[2**64-1]*8)[0]["iteration"],count)
                with self.assertRaises(ValueError):
                    bank.select_hand(path,draws[:7])
            manifest["components"][1]={"iteration":1}
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                bank.select_hand(path,draws)

    def test_publish_does_not_replace_changed_or_partial_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"cfg.json"
            bank.publish(path,{"key":"stable"})
            bank.publish(path,{"key":"stable"})
            with self.assertRaises(ValueError):
                bank.publish(path,{"key":"changed"})
            self.assertEqual(json.loads(path.read_bytes()),{"key":"stable"})


if __name__=="__main__":
    unittest.main()
