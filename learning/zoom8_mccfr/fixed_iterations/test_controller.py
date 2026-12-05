import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controller import Campaign, JOBS, STAGES, STORE, checkpoint, latest, native_args, snapshot, training_env, claim
from controller import digest, save, load

class FixedIterationsTests(unittest.TestCase):
    def test_commands_follow_three_absolute_horizons_and_strip_cpu_cutoff(self):
        root=Path('ROOT')
        for k,t in enumerate(STAGES):
            args=native_args(root/'native',root/'config',root/'run',t)
            self.assertEqual(args[1], 'train' if k<3 else 'train-extension')
            self.assertEqual(args[-2], t)
        with patch.dict('os.environ',{'ZOOM8_CPU_BUDGET_SECONDS':'72000','zoom8_threads':'7'}):
            env=training_env(Path('buckets'),Path('STOP'),9.3)
            self.assertNotIn('ZOOM8_CPU_BUDGET_SECONDS',env)
            self.assertEqual(env['ZOOM8_THREADS'],'20')
        self.assertEqual([snapshot(i) for i in STAGES],[(1,6944000),(1,6944000),(54,98952000),(55,100688000),(83,149296000),(84,151032000),(169,298592000)])

    def test_resume_rejects_wrong_snapshot_and_damaged_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            iteration=STAGES[0]
            cfg={'format':'zoom8-mixed-depth-v7','mixed_depth':{'representation':'ordered'},'seed':11,'bucket_hashes':{}}
            save(run/'config.json',cfg)
            ck=run/f'checkpoint-{iteration}';ck.mkdir()
            row=dict(iteration=iteration, rules=cfg['format'],seed=11, mixed_depth=cfg['mixed_depth'],bucket_hashes={},
                     runtime_threads=20,runtime_store_budget_gb=9.5,snapshot_count=1,last_snapshot_iteration=6944000,
                     collisions=0,teacher_used=False,full=False,config_sha256=digest(run/'config.json'))
            for name,key in [('blueprint.bin','checkpoint_sha256'),('preflop-fill.bin','preflop_fill_sha256'),('snapshots.sum','snapshot_sha256')]:
                (ck/name).write_bytes(name.encode())
                row[key]=digest(ck/name)
            save(ck/'complete.json',row)
            (run/'checkpoint-12345678').mkdir()
            self.assertEqual(latest(run),iteration)
            self.assertEqual(checkpoint(run,iteration,cfg,row['config_sha256'],9.5),row)
            (ck/'snapshots.sum').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):checkpoint(run,iteration,cfg,row['config_sha256'],9.5)
            row['snapshot_count']=2;save(ck/'complete.json',row)
            with self.assertRaises(ValueError):checkpoint(run,iteration,cfg,row['config_sha256'],9.5)

    def test_nonblocking_lock_releases_on_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock=Path(tmp)/'worker.lock'
            with claim(lock):
                with self.assertRaises(RuntimeError):
                    with claim(lock): pass
            with claim(lock): pass

    def test_idle_no_writes_and_status_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            save(root/'protocol.json',{'jobs':JOBS,'stages':STAGES,'runtime_store_gb_by_seed':STORE,'target_iterations':STAGES[-1]})
            c=Campaign(root)
            self.assertEqual(c.status()['state'],'idle')
            self.assertEqual(c.status()['total_jobs'],3)
            self.assertEqual(c.status()['target_iterations'],300000000)
            self.assertFalse(c.runtime.exists())
            self.assertFalse(c.jobs.exists())

class QueueIntegration(unittest.TestCase):
    """Simulate native outputs to exercise controller orchestration without starting a training job."""
    def fixture(self,root):
        import controller as ctl
        cfg=dict(format='zoom8-mixed-depth-v7',memory_gb=9.5,buckets='synthetic-test-data-only',bucket_hashes={},
                 mixed_depth={'representation':'test-only'})
        save(root/'protocol.json',{'seeds':[11,22,33],'jobs':JOBS,'stages':STAGES,'runtime_store_gb_by_seed':STORE,'target_iterations':STAGES[-1]})
        (root/'profiles').mkdir()
        for seed in (11,22,33):
            save(root/f'profiles/v7-{seed}.json',cfg|{'seed':seed})
        class Fake(Campaign):
            interrupt_once = False
            def preflight(self):
                self.frozen=digest(self.root/'protocol.json')
                return True
            def check_resources(self,**flags):
                return 30*ctl.GIB,1000*ctl.GIB
            def guarded(self,args,log,*,env=None,native_stop=None):
                import shutil
                cmd=args[1]
                if cmd=='prepare-extension':
                    _,_,ck,dst,end=args
                    dst.mkdir()
                    shutil.copytree(ck,dst/ck.name)
                    shutil.copyfile(ck.parent/'config.json',dst/'config.json')
                    prev=ck.parent/'extension.json'
                    row=load(ck/'complete.json')
                    old_hash=digest(prev) if prev.exists() else None
                    if old_hash:shutil.copyfile(prev,dst/'parent-extension.json')
                    save(dst/'extension.json',dict(format='zoom8-v7-chained-horizon-v2' if old_hash else 'zoom8-v7-horizon-extension-v1',
                            config_sha256=row['config_sha256'],parent_marker_sha256=digest(ck/'complete.json'),seed=row['seed'],
                            from_iteration=row['iteration'],target_iteration=end,parent_extension_sha256=old_hash))
                elif cmd in ('train','train-extension'):
                    run,target=args[-3:-1]
                    run.mkdir(exist_ok=True)
                    if cmd=='train' and not (run/'config.json').exists():
                        shutil.copyfile(args[2],run/'config.json')
                    config=load(run/'config.json')
                    store=float(env['ZOOM8_STORE_GB'])
                    stop=self.interrupt_once and config['seed']==22 and target==150000000
                    iteration=target-12345 if stop else target
                    ck=run/f'checkpoint-{iteration}'
                    ck.mkdir()
                    row=dict(seed=config['seed'],iteration=iteration,rules=config['format'],mixed_depth=config['mixed_depth'],
                             bucket_hashes=config['bucket_hashes'],runtime_threads=20,teacher_used=False,collisions=0,full=False,
                             config_sha256=digest(run/'config.json'),runtime_store_budget_gb=store)
                    row['snapshot_count'],row['last_snapshot_iteration']=snapshot(iteration)
                    for name,key in ctl.shared.CHECKPOINT_FILES.items():
                        (ck/name).write_bytes(str((config['seed'],target,name)).encode())
                        row[key]=digest(ck/name)
                    if (run/'extension.json').exists():row['extension_sha256']=digest(run/'extension.json')
                    save(ck/'complete.json',row)
                    save(log.with_suffix('.resources.json'),{'wall_seconds':100,'native_user_kernel_cpu_seconds_final':120})
                    log.write_text(json.dumps(dict(reason='stop_file' if stop else 'target',finished_at=iteration,target=target))+'\n',encoding='utf8')
                    if stop:
                        raise ctl.shared.UserStop("test stop")
                elif cmd=='export-average':
                    row=load(args[2]/'complete.json')
                    args[3].write_bytes(json.dumps(row).encode())
                    save(Path(str(args[3])+'.export.json'),row|{'mode':'average_or_uniform','policy_sha256':digest(args[3])})
                else:
                    d=self.root/'evaluation'
                    d.mkdir()
                    save(d/'result.json',{'test':True})
        return Fake(root)

    def test_stopped_seed_resumes_and_reaches_three_terminal_pairs_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            c=self.fixture(root)
            c.interrupt_once=True
            c.run()
            self.assertEqual(c.status()['state'],'stopped')
            self.assertEqual(c.status()['jobs_completed'],1)
            self.assertTrue(c.status()['resumable'])
            first=root/'jobs/v7-11/receipt.json'
            first_hash=digest(first)
            c.interrupt_once=False
            c.run()
            self.assertEqual(c.status()['state'],'complete')
            self.assertEqual(c.status()['jobs_completed'],3)
            for s in (11,22,33):
                r=load(root/f'jobs/v7-{s}/receipt.json')
                self.assertEqual(r['iteration'],300000000)
                self.assertEqual(r['snapshot_count'],169)
                self.assertEqual(len(r['stage_receipts']),7)
                self.assertEqual(r['wall_seconds'],800 if s==22 else 700)
            self.assertEqual(digest(first),first_hash)
            c.run()
            self.assertEqual(len(list((root/'evaluation').iterdir())),1)

    def test_active_worker_loss_switches_to_explicit_resume_but_never_replays_judge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            c=self.fixture(root)
            c.runtime.mkdir()
            save(c.state_path,c.idle()|dict(state='training',worker_pid=2147483000,worker_create_time=1))
            self.assertTrue(c.status()['resumable'])
            self.assertEqual(c.status()['state'],'stopped')
            c.judge_claim.touch()
            self.assertFalse(c.status()['resumable'])
            self.assertEqual(c.status()['state'],'error')
