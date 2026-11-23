"""Resource controls must reject work before launching it."""
import json
import pathlib
import sys
import tempfile
import unittest

from verification.compact_pilot.budget import initialize, run_job


class BudgetTests(unittest.TestCase):
    def test_unreconciled_controller_crash_prevents_new_work(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'budget.json'
            initialize(p,max_seconds=20)
            ledger=json.loads(p.read_text())
            ledger['jobs']=[{'name':'crashed','status':'running','pid':99999999}]
            p.write_text(json.dumps(ledger))
            with self.assertRaises(RuntimeError):
                run_job(p,'must_not_start',[sys.executable,'-c','raise SystemExit(0)'],max_seconds=1)

    def test_cap_refuses_to_launch(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d)
            initialize(p/'budget.json', max_seconds=0.01)
            with self.assertRaises(RuntimeError):
                run_job(p/'budget.json', 'refused', [sys.executable, '-c', 'raise SystemExit(0)'], max_seconds=1)
            self.assertEqual(json.loads((p/'budget.json').read_text())['jobs'], [])

    def test_failure_is_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d)
            initialize(p/'budget.json', max_seconds=10)
            result = run_job(p/'budget.json', 'failure', [sys.executable, '-c', 'raise SystemExit(7)'], max_seconds=3)
            self.assertEqual(result['exit_code'], 7)
            ledger = json.loads((p/'budget.json').read_text())
            self.assertGreater(ledger['charged_seconds'], 0)
            self.assertEqual(len(ledger['jobs']), 1)

    def test_timeout_kills_owned_process(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d)
            initialize(p/'budget.json', max_seconds=10)
            result = run_job(p/'budget.json', 'timeout', [sys.executable, '-c', 'import time; time.sleep(10)'], max_seconds=.2)
            self.assertEqual(result['stop_reason'], 'timeout')
            self.assertLess(result['wall_seconds'], 5)


if __name__ == '__main__':
    unittest.main()
