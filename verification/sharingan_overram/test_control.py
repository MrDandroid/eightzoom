import tempfile
import unittest
from pathlib import Path
from . import control


class ControlTests(unittest.TestCase):
    def test_budget_never_exceeds_authorized_deadline(self):
        self.assertEqual(control.authorized_deadline(), 1795518292.0)

    def test_cleanup_rejects_unknown_and_escaped_targets(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(ValueError):
                control.owned_cleanup(root, root / 'unrelated.bin')
            with self.assertRaises(ValueError):
                control.owned_cleanup(root, root.parent / 'dense.plcp')

    def test_cleanup_requires_ownership_marker(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p = root / 'dense.plcp'
            p.write_bytes(b'a')
            with self.assertRaises(ValueError):
                control.owned_cleanup(root, p)
            self.assertTrue(p.exists())

    def test_ready_requires_target_pid_and_live_session(self):
        self.assertFalse(control.collector_ready({'session_running': True, 'target_pid': None}, 42))
        self.assertFalse(control.collector_ready({'session_running': False, 'target_pid': 42}, 42))
        self.assertTrue(control.collector_ready({'session_running': True, 'target_pid': 42}, 42))


if __name__ == '__main__':
    unittest.main()
