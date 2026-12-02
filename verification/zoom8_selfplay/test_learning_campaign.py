"""Finite campaign control and independent statistical decisions; no training."""
import tempfile
import unittest
import contextlib
import time
from pathlib import Path
from unittest.mock import patch

from . import live_training as live


class CampaignTests(unittest.TestCase):
    def test_explicit_targets_and_seeds_are_validated(self):
        self.assertEqual(live.training_request(dict(seed=22,target_iteration=1400000)),(22,1400000))
        self.assertEqual(live.training_request({}),(11,100000000))
        for bad in [dict(seed=44),dict(target_iteration=1400001),dict(target_iteration=True)]:
            with self.assertRaises(ValueError):live.training_request(bad)

    def test_deadline_reserves_save_time(self):
        self.assertIsNone(live.deadline_reason(1000,400))
        self.assertEqual(live.deadline_reason(1000,701),'campaign_deadline_save')
        self.assertEqual(live.deadline_reason(1000,1000),'campaign_deadline')

    def test_campaign_never_resumes_another_seed_as_default_seed11(self):
        with tempfile.TemporaryDirectory(dir=live.OUTPUTS) as d:
            root=Path(d);wrong=root/'seed33.json';wrong.write_text('{}')
            good=root/'seed11.json';good.write_text('{}')
            status=dict(campaign=True,last_saved_manifest=str(wrong),last_saved_iteration=1400000,
                        resume_seed11_manifest=str(good),resume_seed11_iteration=1400000)
            with patch.object(live,'read',side_effect=[dict(root=str(root)),status]),patch.object(live,'OUTPUTS',root):
                self.assertEqual(live.source_manifest(),good)

    def test_power_is_not_silently_clamped_or_budget_ignored(self):
        from .learning_campaign import admission
        r=admission(200,100,20000,20)
        self.assertEqual(r['clusters'],8192)
        self.assertTrue(r['admitted'])
        self.assertFalse(admission(4000,100,20000,20)['admitted'])
        self.assertFalse(admission(200,10000,5000,20)['admitted'])

    def test_protocol_must_bind_model_rules_and_deck(self):
        from .learning_campaign import validate_evaluation
        m=dict(seed=22,completed_boundary=1400000,game={'x':1},sizing={'z':2})
        p=dict(arm='m',deck_seed=123,clusters_per_field=64,game=m['game'],sizing=m['sizing'],
               consumed_sha256={'m':'abc'},live_checkpoint_engineering_mode=True)
        validate_evaluation(m,p,'abc',22,1400000,64,123)
        for key,value in [('deck_seed',124),('consumed_sha256',{}),('game',{})]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate_evaluation(m,{**p,key:value},'abc',22,1400000,64,123)

    def test_control_cost_scales_with_final_cluster_count(self):
        from .learning_campaign import admission
        r=admission(1000,100,100000,200)
        self.assertGreater(r['clusters'],8192)
        self.assertEqual(r['projected_seconds'],300*r['clusters']/8192)

    def test_adverse_source_prevents_promotion_even_with_overall_gain(self):
        import numpy as np
        from .learning_campaign import score
        early=np.zeros((3,3,128,8));late=early.copy();late[:,0]=2;late[:,1]=2;late[:,2]=-.1
        r=score(early,late,np.zeros((3,128,8)))
        self.assertEqual(r['conclusion'],'FAIL')
        self.assertTrue(r['adverse_source'])

    def test_progress_names_fixed_target_and_campaign_phase(self):
        from .training_progress import progress_text
        text=progress_text(dict(campaign=True,campaign_phase='准备种子22',target_iteration=1400000,
                               seed=11,iteration=1400000,last_saved_iteration=1400000))
        self.assertIn('准备种子22',text)
        self.assertIn('1,400,000',text)

    def test_partial_saved_checkpoint_stops_campaign_without_blind_test(self):
        from . import learning_campaign as c
        from . import capacity
        with tempfile.TemporaryDirectory(dir=live.OUTPUTS) as d:
            output=Path(d);root=output/'zoom8-live-training-campaign-test';root.mkdir()
            baseline=output/'original';baseline.mkdir();source=baseline/'manifest.json'
            original=dict(completed_boundary=1000000,seed=11,game={},profile={},sizing={},snapshots=[],raw_proofs={})
            live.atomic(source,original);live.atomic(baseline/'config.json',{})
            initial_hash=c.sha(source);now=time.time()
            p=dict(created=now,deadline=now+43200,training_deadline=now+21600,workers=20,
                   rss_limit_bytes=20*live.GIB,scope='unit test only; no real training',
                   sources={'11':dict(path=str(source))},
                   files_sha256={str(root/'release/train_growth.exe'):'fake'})
            live.atomic(root/'protocol.json',p);live.atomic(root/'status.json',{})
            jobs=[]
            def fake_job(root,name,command,*args):
                jobs.append(name);self.assertEqual(name,'import-11')
                dest=Path(command[-1]);live.atomic(dest/'manifest.json',original)
            def stopped_run(child):
                state=live.read(child/'status.json');saved=child/'partial.json'
                live.atomic(saved,{**original,'completed_boundary':1050000})
                state.update(state='stopped',last_saved_iteration=1050000,last_saved_manifest=str(saved),
                             stop_reason='memory_save_watermark')
                live.atomic(child/'status.json',state)
            with patch.object(live,'OUTPUTS',output),patch.object(live,'CURRENT',output/'current.json'), \
                    patch.object(live,'source_manifest',return_value=source), \
                    patch.object(live,'controller_lock',side_effect=contextlib.nullcontext), \
                    patch.object(live,'run',side_effect=stopped_run), \
                    patch.object(c,'verify_frozen'),patch.object(c,'guarded',side_effect=fake_job), \
                    patch.object(capacity,'plan_from_manifest',return_value={}):
                c.run(root)
            r=live.read(root/'result.json')
            self.assertEqual(r['conclusion'],'INCONCLUSIVE')
            self.assertIn('memory_save_watermark',r['reason'])
            self.assertEqual(jobs,['import-11'])
            self.assertFalse((root/'final-freeze.json').exists())
            self.assertEqual(initial_hash,c.sha(source))
            self.assertEqual(r['training'][0]['saved'],1050000)


if __name__=='__main__':unittest.main()
