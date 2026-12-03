from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import nullcontext
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from . import live_training as live


class ResidentControllerTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.outputs = Path(tmp.name).resolve()
        self.root = self.outputs / 'zoom8-live-training-test'
        self.model = self.root / 'model'
        self.model.mkdir(parents=True)
        self.status = dict(initial_iteration=1000000, last_saved_iteration=1000000,
                           iteration=1050000, requested_workers=1)
        self.game = live.read(live.REPO / 'configs/zoom8-selfplay-current.json')
        self.checkpoint = self.model / 'checkpoint-1050000'
        self.checkpoint.mkdir()
        raw = self.checkpoint / 'raw.bin'
        sums = self.checkpoint / 'snapshots.sum'
        for path in [raw, sums, self.checkpoint/'retention.lock']:
            path.write_bytes(b'1')
        self.manifest = dict(format='zoom8-lazy-growth-v1', seed=11, game=self.game,
                             completed_boundary=1050000, runtime_allocation_slots=1 << 26,
                             last_session=dict(resume_from=1000000, additional_iterations=50000),
                             parent_raw_sha256='parenthash',
                             raw_proofs={'1050000':dict(path=str(raw), sha256='nexthash')},
                             post_model=dict(storage=live.ROLLING), post_sums=dict(path=str(sums)))
        self.version = self.model/'manifest-1050000.json'
        live.atomic(self.version, self.manifest)
        live.atomic(self.model/'manifest.json', self.manifest)
        self.event = dict(event='live-checkpoint', boundary=1050000, manifest=str(self.version),
                          awaiting_ack=True)
        self.ack = self.root/'ack.json'

    def receive(self, free=200*live.GIB, available=12*live.GIB):
        with patch.object(live, 'OUTPUTS', self.outputs), \
                patch.object(live.shutil, 'disk_usage') as disk, \
                patch.object(live.psutil, 'virtual_memory') as ram:
            disk.return_value.free = free
            ram.return_value.available = available
            return live.receive_checkpoint(self.event, self.status, self.root, self.model,
                                           self.game, 11, 'parenthash', self.ack)

    def test_published_checkpoint_is_recoverable_before_next_batch(self):
        self.assertEqual(self.receive(), 'nexthash')
        status = live.read(self.root/'status.json')
        self.assertEqual(status['last_saved_manifest'], str(self.version))
        self.assertEqual(status['last_saved_iteration'], 1050000)
        self.assertEqual(status['next_autosave_boundary'], 1100000)
        self.assertEqual(live.read(self.ack), 1050000)

    def test_disk_guard_sizes_new_folds_by_admitted_capacity_not_old_file_length(self):
        arena = 10_000_000
        index = 4_000_000
        reserve = live.checkpoint_disk_reserve(self.manifest,
                    disk_average_plan=dict(allocation_slots=arena, index_capacity=index))
        self.assertGreaterEqual(reserve, 2*(8*arena) + (4*arena+18*index) + live.GIB)

    def test_insufficient_disk_or_ram_stops_at_durable_boundary(self):
        for free, available in [(50*live.GIB + 100, 8*live.GIB), (200*live.GIB, 4*live.GIB-1)]:
            with self.subTest(free=free, available=available):
                self.status['last_saved_iteration'] = 1000000
                self.receive(free, available)
                self.assertEqual(self.status['last_saved_iteration'], 1050000)
                self.assertTrue((self.root/'STOP').is_file())
                self.assertFalse(self.ack.exists())
                (self.root/'STOP').unlink()

    def test_stopping_while_awaiting_ack_and_final_publish(self):
        (self.root/'STOP').touch()
        self.receive()
        self.assertFalse(self.ack.exists())
        (self.root/'STOP').unlink()
        self.event['awaiting_ack'] = False
        self.status['last_saved_iteration'] = 1000000
        self.receive()
        self.assertFalse(self.ack.exists())

    def test_reject_wrong_parent_or_unpublished_payload(self):
        self.manifest['parent_raw_sha256'] = 'wrong'
        live.atomic(self.version, self.manifest)
        live.atomic(self.model/'manifest.json', self.manifest)
        with self.assertRaises(ValueError): self.receive()
        self.manifest['parent_raw_sha256'] = 'parenthash'
        live.atomic(self.version, self.manifest)
        live.atomic(self.model/'manifest.json', self.manifest)
        (self.checkpoint/'raw.bin').unlink()
        with self.assertRaises(ValueError): self.receive()
        self.assertEqual(self.status['last_saved_iteration'], 1000000)
        self.assertFalse(self.ack.exists())

    def run_worker(self, ending, checkpoint_minutes=None, checkpoint_on_postflop_average=False,
                   postflop_horizon=None):
        root = self.outputs/'zoom8-live-training-guest'
        root.mkdir()
        source = self.outputs/'legacy'
        source.mkdir()
        (source/'config.json').write_text('{}')
        base = dict(format='zoom8-lazy-growth-v1', seed=11, game=self.game,
                    completed_boundary=1000000, runtime_allocation_slots=1<<26,
                    raw_proofs={'1000000':dict(sha256='initial', path=str(source/'config.json'))},
                    post_sums=dict(path=str(source/'config.json')))
        live.atomic(source/'manifest.json', base)
        exe = source/'train.exe'
        exe.write_bytes(b'test executable')
        request = dict(manifest=str(source/'manifest.json'),
                    executable=str(exe), workers=1, requested_threads=1,
                    continuous=True, resident_checkpoints=True, capacity_plan={})
        if checkpoint_minutes is not None:
            request['checkpoint_minutes'] = checkpoint_minutes
        if checkpoint_on_postflop_average:
            request['checkpoint_on_postflop_average'] = True
        if postflop_horizon is not None:
            request['postflop_horizon'] = postflop_horizon
        live.atomic(root/'source.json', request)
        live.atomic(root/'status.json', dict(requested_workers=1, started=1))
        model = root/'model'

        def fake_native(command, **files):
            self.assertIn('--rolling', command)
            if postflop_horizon is None:
                self.assertNotIn('--postflop-horizon', command)
            else:
                self.assertEqual(command[command.index('--postflop-horizon')+1], str(postflop_horizon))
                self.assertGreater(int(command[command.index('--target')+1]), postflop_horizon)
            self.assertEqual('--checkpoint-on-postflop-average' in command, checkpoint_on_postflop_average)
            if checkpoint_minutes is None:
                self.assertEqual(command[command.index('--resident-checkpoint-every')+1], '50000')
            else:
                self.assertNotIn('--resident-checkpoint-every', command)
                self.assertEqual(command[command.index('--resident-checkpoint-seconds')+1], str(60*checkpoint_minutes))
            ack = Path(command[command.index('--resident-ack')+1])
            def publish(previous, boundary, waiting, announce=True):
                checkpoint = model/f'checkpoint-{boundary}'
                checkpoint.mkdir()
                for name in ('raw.bin', 'snapshots.sum', 'retention.lock'):
                    (checkpoint/name).write_bytes(b'1')
                m = dict(base, completed_boundary=boundary, parent_raw_sha256=previous,
                         last_session=dict(resume_from=boundary-50000, additional_iterations=50000),
                         raw_proofs={str(boundary):dict(path=str(checkpoint/'raw.bin'), sha256=str(boundary))},
                         post_model=dict(storage=live.ROLLING), post_sums=dict(path=str(checkpoint/'snapshots.sum')))
                if postflop_horizon is not None:
                    m['postflop_schedule'] = dict(format='sharingan-scaled-v1', origin_boundary=1000000,
                                                  origin_count=100, horizon=postflop_horizon)
                path = model/f'manifest-{boundary}.json'
                live.atomic(path, m)
                live.atomic(model/'manifest.json', m)
                log = files['stderr']
                events = [dict(event='growth-boundary', boundary=boundary, seconds=1)]
                if announce:
                    events.append(dict(event='live-checkpoint', boundary=boundary, manifest=str(path), awaiting_ack=waiting))
                for e in events:
                    log.write((json.dumps(e)+'\n').encode())
                log.flush()
            def finish(boundary):
                receipt = dict(status='completed', boundary=boundary, seed=11, manifest=str(model/'manifest.json'),
                               last_session=live.read(model/'manifest.json').get('last_session'),
                               live_stop_reason='user_stop')
                files['stdout'].write((json.dumps(receipt)+'\n').encode())
                files['stdout'].flush()
                (root/'STOP').touch()
            if ending == 'no_progress':
                finish(1000000)
            elif ending == 'reserve_crossed':
                files['stderr'].write(b'{"event":"live-stage","stage":"training"}\n')
                files['stderr'].flush()
            else:
                publish('initial', 1050000, True)
            samples = 0
            def poll():
                nonlocal samples
                if ending == 'reserve_crossed':
                    samples += 1
                    if samples == 1:
                        return None
                    self.assertTrue((root/'STOP').exists(), 'Disk reserve should cause a graceful stop')
                    publish('initial', 1050000, False)
                    finish(1050000)
                    return 0
                if (root/'STOP').exists():
                    return 0
                if not ack.exists():
                    return None
                self.assertEqual(live.read(ack), 1050000)
                self.assertEqual(live.read(root/'status.json')['last_saved_iteration'], 1050000)
                publish('mismatch' if ending == 'wrong_parent' else '1050000',
                        1100000, False, announce=ending != 'missing_event')
                finish(1100000)
                # The final stderr write and process exit occur between controller samples.
                return 0
            return SimpleNamespace(pid=123, returncode=0, poll=poll)

        tree = SimpleNamespace(sample=lambda:dict(cpu_seconds=1, rss=1024), stop=lambda:None)
        free = SimpleNamespace(free=200*live.GIB)
        disk_samples = [free, SimpleNamespace(free=50*live.GIB+500), free] if ending == 'reserve_crossed' else None
        plan = dict(allocation_slots=1<<26, index_max_infosets=100, index_capacity=142)
        with patch.object(live,'OUTPUTS',self.outputs), patch.object(live,'CURRENT',self.outputs/'current.json'), \
                patch.object(live,'controller_lock',return_value=nullcontext()), \
                patch('verification.zoom8_selfplay.resource_estimator.host_info',return_value=SimpleNamespace(bucket_bytes=1)), \
                patch.object(live,'plan_from_manifest',return_value=plan), \
                patch.object(live.psutil,'virtual_memory',return_value=SimpleNamespace(available=8*live.GIB)), \
                patch.object(live.shutil,'disk_usage',return_value=free,side_effect=disk_samples), \
                patch.object(live.subprocess,'Popen',side_effect=fake_native) as native, \
                patch.object(live,'ProcessTree',return_value=tree), patch.object(live.time,'sleep'):
            live.run(root)
        state = live.read(root/'status.json')
        self.assertEqual(native.call_count, 1)
        return root, state

    def test_two_generations_use_one_worker_with_controller_ack(self):
        root, state = self.run_worker('published')
        self.assertEqual(state['state'], 'stopped', state)
        self.assertEqual(state['last_saved_iteration'], 1100000)
        self.assertEqual(state['stop_reason'], 'user_stop')
        self.assertEqual(state['next_autosave_boundary'], 1150000)
        hashes = live.read(root/'run-config.json')['sources_sha256']
        for name in ('checkpoint_io.rs', 'wide_snapshot.rs'):
            path = Path('learning/zoom8_mccfr/src')/name
            self.assertEqual(hashes[str(path)], live.sha(live.REPO/path))

    def test_unlimited_cli_freezes_the_average_horizon_without_limiting_iterations(self):
        _, state = self.run_worker('published', checkpoint_minutes=7, postflop_horizon=live.SHA_LONG_HORIZON)
        self.assertEqual(state['state'], 'stopped', state)
        self.assertEqual(state['last_saved_iteration'], 1100000)
        saved = live.read(state['last_saved_manifest'])
        self.assertEqual(live.average_horizon(saved, None), live.SHA_LONG_HORIZON)

    def test_reject_receipt_without_final_checkpoint_publication(self):
        _, state = self.run_worker('missing_event')
        self.assertEqual(state['state'], 'failed', state)
        self.assertEqual(state['last_saved_iteration'], 1050000)

    def test_time_mode_sends_minutes_and_has_no_predicted_iteration_or_finished_clock(self):
        root, state = self.run_worker('published', 7)
        self.assertEqual(state['state'], 'stopped', state)
        self.assertEqual(state['checkpoint_minutes'], 7)
        self.assertIsNone(state.get('next_autosave_boundary'))
        self.assertIsNone(state.get('next_autosave_time'))
        self.assertEqual(live.read(root/'run-config.json')['checkpoint_minutes'], 7)

    def test_timed_worker_saves_as_disk_approaches_reserve_during_training(self):
        _, state = self.run_worker('reserve_crossed', 30)
        self.assertEqual(state['last_saved_iteration'], 1050000)
        self.assertEqual(state['stop_reason'], 'disk_checkpoint_reserve50GiB')

    def test_fold_save_keeps_time_fallback_and_acknowledges_generations(self):
        root, state = self.run_worker('published', 7, True)
        self.assertEqual(state['state'], 'stopped', state)
        self.assertEqual(state['last_saved_iteration'], 1100000)
        self.assertIs(state['checkpoint_on_postflop_average'], True)
        self.assertIs(live.read(root/'run-config.json')['checkpoint_on_postflop_average'], True)

    def test_clock_is_started_by_worker_and_cleared_for_save(self):
        state = dict(checkpoint_minutes=30)
        with patch.object(live.time, 'time', return_value=42):
            live.apply_event(state, dict(event='checkpoint-clock-started', interval_seconds=1800))
        self.assertEqual(state['next_autosave_time'], 1842)
        live.apply_event(state, dict(event='live-stage', stage='saving_checkpoint'))
        self.assertIsNone(state.get('next_autosave_time'))
        with self.assertRaises(ValueError):
            live.apply_event(state, dict(event='checkpoint-clock-started', interval_seconds=60))

    def test_final_event_while_exiting_cannot_bypass_parent_validation(self):
        _, state = self.run_worker('wrong_parent')
        self.assertEqual(state['state'], 'failed', state)
        self.assertEqual(state['last_saved_iteration'], 1050000)

    def test_stopped_without_new_iterations_keeps_original_resume_source(self):
        _, state = self.run_worker('no_progress')
        self.assertEqual(state['state'], 'stopped', state)
        self.assertEqual(state['last_saved_iteration'], 1000000)
        self.assertEqual(state['last_saved_manifest'], str(self.outputs/'legacy'/'manifest.json'))

    def test_gui_launch_requires_installed_time_capable_worker(self):
        from .resource_estimator_ui import EstimatorWindow
        panel = Mock()
        panel.variables = {'threads': Mock(), 'models': Mock()}
        panel.variables['threads'].get.return_value = '0'
        panel.variables['models'].get.return_value = '1'
        panel.checkpoint_minutes.get.return_value = '7'
        panel.checkpoint_on_postflop_average.get.return_value = False
        installed = self.outputs/'resident.exe'
        rolling = self.outputs/'rolling.exe'
        rolling.touch()
        control = self.outputs/'control'
        with patch.object(live, 'OUTPUTS', self.outputs), patch.object(live, 'CONTROL', control), \
                patch.object(live, 'active_run', return_value=None), \
                patch.object(live, 'SHA_AVERAGE_EXE', installed), patch.object(live, 'ROLLING_EXE', rolling), \
                patch.object(live, 'source_manifest', return_value=self.version), \
                patch.object(live, 'plan_from_manifest', return_value={}), \
                patch('verification.zoom8_selfplay.resource_estimator.host_info', return_value=SimpleNamespace(bucket_bytes=1)), \
                patch.object(live.subprocess, 'Popen'):
            EstimatorWindow.start_training(panel)
            panel._attach_progress.assert_not_called()
            self.assertIn('定时', panel.status.set.call_args.args[0])
            installed.touch()
            release = self.outputs/'release.json'
            live.atomic(release, {'train_growth.exe': live.sha(installed)})
            with patch.object(live, 'SHA_AVERAGE_RELEASE', release, create=True):
                EstimatorWindow.start_training(panel)
            run = panel._attach_progress.call_args.args[0]
            request = live.read(run/'source.json')
            self.assertEqual(request['executable'], str(installed))
            self.assertEqual(request.get('executable_sha256'), live.sha(installed))
            self.assertTrue(request['resident_checkpoints'])
            self.assertTrue(request['continuous'])
            self.assertEqual(request['postflop_horizon'], live.SHA_LONG_HORIZON)
            self.assertEqual(request['requested_threads'], 0)
            self.assertEqual(request['checkpoint_minutes'], 7)
            self.assertIs(request['checkpoint_on_postflop_average'], False)
            self.assertEqual(live.read(control/'settings.json')['checkpoint_minutes'], 7)
            self.assertEqual(live.read(run/'status.json')['checkpoint_minutes'], 7)
            with patch.object(live, 'SHA_AVERAGE_RELEASE', release, create=True):
                replay = live.start_background(continuous=True)
            self.assertEqual(live.read(replay/'source.json')['checkpoint_minutes'], 7)
            (control/'settings.json').unlink()
            with patch.object(live, 'SHA_AVERAGE_RELEASE', release, create=True):
                first = live.start_background(continuous=True)
            self.assertEqual(live.read(first/'source.json')['checkpoint_minutes'], 30)
            with patch.object(live, 'SHA_AVERAGE_RELEASE', release):
                opted_in = live.start_background(continuous=True, checkpoint_on_postflop_average=True)
                stored = live.read(opted_in/'source.json')
                self.assertEqual(stored['executable'], str(installed))
                self.assertEqual(stored['executable_sha256'], live.sha(installed))
                self.assertIs(stored['checkpoint_on_postflop_average'], True)
                resumed = live.start_background(continuous=True)
                self.assertTrue(live.read(resumed/'source.json')['checkpoint_on_postflop_average'])
                opted_out = live.start_background(continuous=True, checkpoint_on_postflop_average=False)
                self.assertEqual(live.read(opted_out/'source.json')['postflop_horizon'], live.SHA_LONG_HORIZON)
                self.assertIs(live.read(control/'settings.json')['checkpoint_on_postflop_average'], False)
                original_exe = installed.read_bytes()
                installed.write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    live.start_background(continuous=True, checkpoint_on_postflop_average=True)
                installed.write_bytes(original_exe)
            with patch.object(live, 'active_run', return_value=opted_in), self.assertRaises(RuntimeError):
                live.start_background(continuous=True, checkpoint_on_postflop_average=False)
            with patch.object(live, 'SHA_AVERAGE_RELEASE', release, create=True):
                for continuous in (False, True):
                    bounded_or_nonresident = live.start_background(continuous=continuous, resident_checkpoints=False)
                    chosen = live.read(bounded_or_nonresident/'source.json')
                    self.assertEqual(chosen['executable'], str(installed))
                    self.assertTrue(chosen['rolling_history_writer'])
                    self.assertEqual(chosen['postflop_horizon'], live.SHA_LONG_HORIZON if continuous else 100_000_000)
                bounded = live.start_background(target_iteration=1_100_000)
                self.assertEqual(live.read(bounded/'source.json')['postflop_horizon'], 1_100_000)
            for invalid in (0, -3, 1.5, True, '30', 2**64):
                with self.assertRaises(ValueError):
                    live.start_background(continuous=True, checkpoint_minutes=invalid)
