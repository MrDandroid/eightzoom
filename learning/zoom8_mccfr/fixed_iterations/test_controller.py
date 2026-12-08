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
            # A native verifier can accept an absent optional sidecar. At this frozen
            # iteration the queue requires one even when the main payload is compressed.
            save(ck/'complete.json', row | {'snapshot_sha256': None})
            with patch('controller.shared.verify_encoded_checkpoint', return_value=True), self.assertRaises(ValueError):
                checkpoint(run,iteration,cfg,row['config_sha256'],9.5)
            save(ck/'complete.json',row)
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

    def test_progress_preserves_latest_complete_street_summary(self):
        from controller import shared
        with tempfile.TemporaryDirectory() as tmp:
            log=Path(tmp)/'progress.log'
            first=dict(flop=dict(new_rows=120))
            log.write_bytes((json.dumps(dict(progress=256,street_stats=first))+'\n{"progress":512').encode())
            reader=shared.ProgressLog(log)
            reader.read()
            self.assertEqual(reader.street_stats,first)
            with log.open('ab') as f:
                f.write(b'}\n')
            reader.read()
            self.assertEqual(reader.street_stats,first)

class QueueIntegration(unittest.TestCase):
    """Simulate native outputs to exercise controller orchestration without starting a training job."""
    def fixture(self,root, *, seed11_only=False):
        import controller as ctl
        cfg=dict(format='zoom8-mixed-depth-v7',memory_gb=9.5,buckets='synthetic-test-data-only',bucket_hashes={},
                 mixed_depth={'representation':'test-only'})
        plan={'seeds':[11,22,33],'jobs':JOBS,'stages':STAGES,'runtime_store_gb_by_seed':STORE,'target_iterations':STAGES[-1]}
        if seed11_only:
            plan.update(run_mode='seed11_capacity', seeds=[11], jobs=['v7-11'], order=['v7-11'],
                        runtime_store_gb_by_seed={'11':STORE['11']}, evaluation={'enabled':False})
        save(root/'protocol.json',plan)
        (root/'profiles').mkdir()
        for seed in (11,22,33):
            save(root/f'profiles/v7-{seed}.json',cfg|{'seed':seed})
        class Fake(Campaign):
            interrupt_once = False
            capacity_once = False
            hard_stop = False
            def write_capacity_report(self, cfg, ck, mark):
                self.reported_checkpoint=ck
                assert cfg['seed']==11 and ck.name==f"checkpoint-{mark['iteration']}"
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
                    paused=self.capacity_once and config['seed']==11
                    iteration=target-1 if paused else target-12345 if stop else target
                    ck=run/f'checkpoint-{iteration}'
                    ck.mkdir()
                    row=dict(seed=config['seed'],iteration=iteration,rules=config['format'],mixed_depth=config['mixed_depth'],
                             bucket_hashes=config['bucket_hashes'],runtime_threads=20,teacher_used=False,collisions=0,full=False,
                             config_sha256=digest(run/'config.json'),runtime_store_budget_gb=store)
                    row['snapshot_count'],row['last_snapshot_iteration']=snapshot(iteration)
                    for name,key in ctl.shared.CHECKPOINT_FILES.items():
                        (ck/name).write_bytes(str((config['seed'],target,name)).encode())
                        row[key]=digest(ck/name)
                    if paused:
                        side=ck/'v7-street-stats.bin'
                        side.write_bytes(b'fixture stats')
                        row['v7_checkpoint_schema']=1
                        row['capacity_guard']={'rows':8}
                        row['street_stats_sha256']=digest(side)
                        row['street_stats']={s:dict(new_rows=2,repeat_rows=1,repeat_visits=19,updated_rows=1)
                                             for s in ('preflop','flop','turn','river')}
                    if (run/'extension.json').exists():row['extension_sha256']=digest(run/'extension.json')
                    save(ck/'complete.json',row)
                    save(log.with_suffix('.resources.json'),{'wall_seconds':100,'native_user_kernel_cpu_seconds_final':120})
                    reason=('store_capacity' if self.hard_stop else 'capacity_checkpoint') if paused else 'stop_file' if stop else 'target'
                    log.write_text(json.dumps(dict(reason=reason,finished_at=iteration,target=target,
                                                   resumable=paused,resource_halt=self.hard_stop))+'\n',encoding='utf8')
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

    def test_single_seed_finishes_without_advancing_or_judging(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=self.fixture(Path(tmp),seed11_only=True)
            self.assertEqual(c.status()['total_jobs'],1)
            c.run()
            status=c.status()
            self.assertEqual((status['state'],status['jobs_completed'],status['iteration']),('complete',1,STAGES[-1]))
            self.assertTrue((Path(status['checkpoint_path'])/'complete.json').is_file())
            self.assertEqual(c.reported_checkpoint,Path(status['checkpoint_path']))
            self.assertEqual([p.name for p in c.jobs.iterdir()],['v7-11'])
            self.assertFalse(c.judge_claim.exists())
            self.assertFalse((c.root/'evaluation').exists())

    def test_single_seed_capacity_stop_and_invalid_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=self.fixture(Path(tmp),seed11_only=True)
            c.capacity_once=True
            c.run()
            self.assertEqual((c.status()['total_jobs'],c.status()['phase']),(1,'capacity'))
            self.assertEqual(c.reported_checkpoint,Path(c.status()['checkpoint_path']))
            self.assertEqual([p.name for p in c.jobs.iterdir()],['v7-11'])
            self.assertFalse(c.judge_claim.exists())
            cfg=load(c.root/'protocol.json')
            cfg['seeds'].append(22)
            save(c.root/'protocol.json',cfg)
            with self.assertRaisesRegex(ValueError,'11'):
                Campaign(c.root).preflight()

    def test_capacity_pause_preserves_verified_checkpoint_without_advancing_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=self.fixture(Path(tmp))
            c.capacity_once=True
            c.run()
            state=c.status()
            self.assertEqual((state['state'],state['phase'],state['iteration'],state['jobs_completed']),
                             ('stopped','capacity',STAGES[0]-1,0))
            ck=Path(state['checkpoint_path'])
            self.assertEqual(state['street_stats'],load(ck/'complete.json')['street_stats'])
            self.assertTrue(state['resumable'])
            self.assertFalse((c.jobs/'v7-22').exists())
            self.assertFalse(c.judge_claim.exists())
            with patch.object(c,'guarded',side_effect=AssertionError('restarted at same capacity')):
                c.run()
            (ck/'v7-street-stats.bin').write_bytes(b'damaged')
            with self.assertRaises(ValueError):
                checkpoint(ck.parent,state['iteration'],load(ck.parent/'config.json'),digest(ck.parent/'config.json'))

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

    def test_hard_stop_reports_only_the_previous_completed_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=self.fixture(Path(tmp))
            c.capacity_once=c.hard_stop=True
            c.run()
            state=c.status()
            self.assertEqual((state['phase'], state['iteration']),('capacity', STAGES[0]-1))
            self.assertTrue(Path(state['checkpoint_path']).is_dir())
            self.assertIn('未完成',state['message'])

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
