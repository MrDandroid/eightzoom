import json
import tempfile
import unittest
from pathlib import Path

from capacity_report import write_report


class CapacityReportTests(unittest.TestCase):
    def test_first_seen_counts_and_measured_recent_growth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = root / 'jobs/v7-11'
            ck = job / 'run-100000000/checkpoint-1000'
            ck.mkdir(parents=True)
            (job / 'native-1.log').write_text(
                '{"progress":500,"infosets":2200}\n{"progress":750,"infosets":3100}\n')
            stats = {s:dict(new_rows=1000, repeat_rows=250, repeat_visits=600, updated_rows=50)
                     for s in ('preflop','flop','turn','river')}
            stats.update(coverage_from_iteration=0, baseline_unclassified_rows=0)
            mark = dict(seed=11, iteration=1000, infosets=4000, slots=16000,
                        checkpoint_reason='capacity_checkpoint', runtime_index_guard_pct=65,
                        capacity_guard=dict(soft_index_rows=3990, soft_arena_slots=18000), street_stats=stats)
            write_report(root, {'seed':11}, ck, mark)
            report = json.loads((root/'capacity/summary.json').read_bytes())
            self.assertEqual(report['streets']['river']['seen_once'],750)
            self.assertEqual(report['growth']['last_quarter']['rows_per_iteration'],3.6)
            self.assertTrue((root/'capacity/结果.txt').is_file())
            stats['coverage_from_iteration']=10
            write_report(root, {'seed':11}, ck, mark)
            report = json.loads((root/'capacity/summary.json').read_bytes())
            self.assertIsNone(report['streets']['river']['seen_once'])
