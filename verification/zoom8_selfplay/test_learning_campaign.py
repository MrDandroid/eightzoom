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

    def test_recovery_preserves_completed_and_partial_models_and_rejects_blind_restart(self):
        from . import learning_campaign as c
        with tempfile.TemporaryDirectory(dir=live.OUTPUTS) as d:
            root=Path(d);old=root/'old';old.mkdir()
            child=root/'zoom8-live-training-previous';model=child/'model';model.mkdir(parents=True)
            game=live.read(live.REPO/'configs/zoom8-selfplay-current.json')
            def fixture(seed,boundary):
                return dict(format='zoom8-lazy-growth-v1',seed=seed,completed_boundary=boundary,
                            runtime_allocation_slots=1<<29,game=game)
            base=old/'baseline-11';base.mkdir();live.atomic(base/'manifest.json',fixture(11,1000000))
            partial=model/'manifest-1034000.json';live.atomic(partial,fixture(22,1034000))
            live.atomic(old/'protocol.json',dict(final_deck=99,development_deck=88,created=1,deadline=43201))
            live.atomic(old/'status.json',dict(training=[dict(seed=22,saved=1034000,root=str(child))]))
            p,reused=c.recovery_state(old)
            self.assertEqual((p['final_deck'],p['development_deck']),(99,88))
            self.assertEqual(set(reused),{'11-1000000','22-1034000'})
            self.assertEqual(reused['22-1034000']['path'],str(partial))
            (old/'final-freeze.json').write_text('{}')
            with self.assertRaises(ValueError):c.recovery_state(old)

    def test_resume_freeze_keeps_original_decks_budget_and_gates_and_binds_binary(self):
        from . import learning_campaign as c
        previous=dict(created=100,deadline=43300,training_deadline=21700,seeds=list(c.SEEDS),stages=list(c.STAGES),
            workers=20,requested_memory_gib=0,rss_limit_bytes=20*live.GIB,available_floor_bytes=4*live.GIB,
            disk_floor_bytes=80*live.GIB,development_clusters=128,development_deck=88,final_deck=99,
            fields=c.FIELDS,hero_rotations=8,gates={'practical_bb100':25},final_stages=[1000000,1400000],
            final_attempts_per_arm=1,scope='unit fixture, never executed')
        with tempfile.TemporaryDirectory(dir=live.OUTPUTS) as d:
            output=Path(d);old=output/'old';old.mkdir();build=output/'build';build.mkdir()
            source=output/'source';source.mkdir()
            for seed in c.SEEDS:
                folder=source/f'seed-{seed}';folder.mkdir();live.atomic(folder/'config.json',{'seed':seed})
                fixture=dict(format='zoom8-lazy-growth-v1',seed=seed,completed_boundary=1000000,
                    runtime_allocation_slots=1<<29,game=live.read(live.REPO/'configs/zoom8-selfplay-current.json'),
                    sizing={},profile={'seed':seed},bucket_sha256={},snapshots=[],raw_proofs={},
                    native_config_sha256=c.sha(folder/'config.json'))
                live.atomic(folder/'manifest-1000000.json',fixture)
            for name in ('train_growth','evaluate_growth','history_audit','evaluate'):
                (build/f'{name}.exe').write_bytes(name.encode())
            (old/'release').mkdir();reference=old/'release/train_growth.exe';reference.write_bytes(b'old-reference')
            previous['files_sha256']={str(reference):c.sha(reference)}
            baseline=old/'baseline-11';baseline.mkdir()
            model=live.read(source/'seed-11/manifest-1000000.json')
            live.atomic(baseline/'manifest.json',model)
            live.atomic(old/'protocol.json',previous);live.atomic(old/'status.json',dict(training=[]))
            proof=output/'proof';(proof/'snapshots').mkdir(parents=True)
            live.atomic(proof/'pipeline-result.json',dict(status='passed',all_raw_average_sums_identical=True,
                        all_snapshot_metadata_identical=True))
            live.atomic(proof/'snapshots/result.json',dict(status='passed'))
            binding=dict(new_executable_sha256=c.sha(build/'train_growth.exe'),old_executable_sha256=c.sha(reference),
                pipeline_proof_sha256=c.sha(proof/'pipeline-result.json'),
                benchmark_proof_sha256=c.sha(proof/'snapshots/result.json'))
            live.atomic(proof/'binary-binding.json',binding)
            with patch.object(live,'OUTPUTS',output),patch.object(live,'SOURCE',source), \
                    patch.object(live,'active_run',return_value=None):
                for name in ('pipeline-result.json','snapshots/result.json'):
                    path=proof/name;original=path.read_bytes();value=live.read(path);value['changed']=True
                    live.atomic(path,value)
                    with self.assertRaisesRegex(ValueError,'proof'):c.freeze(old,build,proof)
                    path.write_bytes(original)
                live.atomic(proof/'binary-binding.json',{**binding,'old_executable_sha256':'wrong'})
                with self.assertRaisesRegex(ValueError,'reference'):c.freeze(old,build,proof)
                live.atomic(proof/'binary-binding.json',binding)
                original_exe=(build/'train_growth.exe').read_bytes()
                (build/'train_growth.exe').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'binary'):c.freeze(old,build,proof)
                (build/'train_growth.exe').write_bytes(original_exe)
                new=c.freeze(old,build,proof)
                p=live.read(new/'protocol.json')
                for key in ('created','deadline','training_deadline','workers','rss_limit_bytes',
                            'development_deck','final_deck','gates','final_attempts_per_arm'):
                    self.assertEqual(p[key],previous[key],key)
                self.assertIn('11-1000000',p['reused_models'])
                # A failed launch can resume through its latest successor with
                # the identical already-proved binary; never through ancestor A.
                latest=c.freeze(new,build,proof)
                self.assertEqual(live.read(latest/'protocol.json')['final_deck'],previous['final_deck'])
                (latest/'final-freeze.json').write_text('{}')
                with self.assertRaisesRegex(ValueError,'successor'):c.freeze(old,build,proof)
                with self.assertRaisesRegex(ValueError,'successor'):c.freeze(new,build,proof)
                with self.assertRaisesRegex(ValueError,'blind'):c.freeze(latest,build,proof)


if __name__=='__main__':unittest.main()
