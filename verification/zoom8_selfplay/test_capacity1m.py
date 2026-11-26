import unittest
from unittest.mock import patch
from . import capacity1m as c

class ReadOnlyCapacity(unittest.TestCase):
    def test_late_monitor_stop_or_missing_receipt_cannot_publish_pass(self):
        value={'conclusion':'PASS'}
        clean={'stop':None}
        self.assertEqual(c.confirmed_outcome(value,[clean,clean],c.DEADLINE-1)['conclusion'],'PASS')
        for receipts,now in [([clean,{'stop':'late stop'}],c.DEADLINE-1),([clean,None],c.DEADLINE-1),([clean,clean],c.DEADLINE)]:
            self.assertEqual(c.confirmed_outcome(value,receipts,now)['conclusion'],'INCONCLUSIVE')
    def test_every_checkpoint_component_must_match_frozen_manifest(self):
        m={'raw_proofs':{'500000':{'path':'raw','sha256':'good'}},'post_model':{'path':'mean','sha256':'good'},
            'post_sums':{'path':'sum','sha256':'good'},'storage_archive':{'path':'pack','sha256':'good'}}
        with patch.object(c,'sha',return_value='good'):c.validate_records(m)
        with patch.object(c,'sha',side_effect=lambda p:'bad'if str(p)=='mean'else 'good'):
            with self.assertRaises(ValueError):c.validate_records(m)
    def test_forecast_is_labelled_and_uses_both_observed_growth_rates(self):
        from .capacity1m_report import project_usage
        self.assertEqual(project_usage({200000:40,300000:60,500000:90}),{'low':165,'high':190,'target':1000000,'measured':False})
        with self.assertRaises(ValueError):project_usage({200000:40,300000:30,500000:90})
    def test_all_five_old_roots_are_charged_and_build_baseline_is_carried(self):
        import tempfile,json
        from pathlib import Path
        base=Path('E:/eightzoom/outputs/zoom8-test-temp');base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base)as d:
            root=Path(d);(root/'budget.json').write_text(json.dumps({'build_baseline':50}))
            with patch.object(c,'PRIOR',[root]*5),patch.object(c,'ROOT',root/'new'),patch.object(c,'_prior',None),patch.object(c,'allocated_tree',side_effect=[10]*5+[20,80]):
                self.assertEqual(c.added(),100)
        self.assertEqual(len(c.PRIOR),5)
        self.assertEqual(c.PRIOR[-1].name,'zoom8-growth500k-v1-r3')
    def test_deadline_and_guards_remain_binding(self):
        g=c.jobs.GIB;args=dict(now=c.DEADLINE-1,rss=0,available=5*g,free=90*g,added=19*g)
        self.assertIsNone(c.guard(**args))
        for change in [dict(now=c.DEADLINE),dict(rss=14*g+1),dict(available=4*g-1),dict(free=80*g-1),dict(added=20*g+1)]:
            self.assertIsNotNone(c.guard(**(args|change)))
    def test_readonly_runner_cannot_launch_training_or_new_profit_test(self):
        import inspect
        source=inspect.getsource(c.run)
        self.assertNotIn('train_growth',source)
        self.assertNotIn('evaluate_growth',source)
        self.assertIn("for mode in ['raw','mean']",source)
        self.assertIn("'live'",source)

if __name__=='__main__':unittest.main()
