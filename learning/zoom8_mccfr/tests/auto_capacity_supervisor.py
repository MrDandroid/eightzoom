import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import auto_capacity as ac


class Supervision(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name)
        raw = b'{"seed":11,"planned_iterations":100,"memory_gb":10}'
        (self.run_dir / 'config.json').write_bytes(raw)
        self.sha = hashlib.sha256(raw).hexdigest()

    def test_incomplete_newest_does_not_rewind(self):
        (self.run_dir / 'checkpoint-5').mkdir()
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            ac.latest_marker(self.run_dir, self.sha, 11)

    def test_stopped_before_start(self):
        (self.run_dir / 'stop.request').touch()
        code = ac.main(['--run', str(self.run_dir), '--target', '100', '--',
                        'missing-binary', 'train-v7-timed', str(self.run_dir), '100'])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads((self.run_dir / '.auto-capacity.json').read_text())['reason'], 'stop_file')

    def test_exit_without_terminal_is_failure(self):
        script = self.run_dir / 'stub.py'
        script.write_text("print('{}')")
        cmd = [sys.executable, str(ROOT / 'auto_capacity.py'), '--run', str(self.run_dir),
               '--target', '100', '--ram-floor-gib', '0.001', '--disk-floor-gib', '0.001',
               '--', sys.executable, str(script), 'train-v7-timed', str(self.run_dir), '100']
        self.assertNotEqual(subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode, 0)
        state = json.loads((self.run_dir / '.auto-capacity.json').read_text())
        self.assertEqual(state['phase'], 'stopped')
        self.assertIsNone(state['pid'])

    def checkpoint(self, iteration, blocked):
        path = self.run_dir / ('checkpoint-' + str(iteration))
        path.mkdir()
        m = dict(seed=11, rules='zoom8-mixed-depth-v7', v7_checkpoint_schema=1, infosets=1,
                 slots=1, iteration=iteration, config_sha256=self.sha, runtime_index_gb=1,
                 runtime_arena_gb=2, runtime_store_budget_gb=4, collisions=0, full=False,
                 capacity_guard={'stop_before_next_batch': blocked},
                 checkpoint_reason='capacity_checkpoint' if blocked else 'target')
        for name, key, length in [('blueprint.bin', 'checkpoint_sha256', 46),
                                  ('preflop-fill.bin','preflop_fill_sha256',16),
                                  ('v7-street-stats.bin','street_stats_sha256',1)]:
            raw = bytes(length)
            (path / name).write_bytes(raw)
            m[key] = hashlib.sha256(raw).hexdigest()
        (path / 'complete.json').write_text(json.dumps(m))

    def invoke(self):
        return ac.main(['--run', str(self.run_dir), '--target', '100', '--',
                        'bin', 'train-v7-timed', str(self.run_dir), '100'])

    def test_existing_checkpoint_grows_and_stops_at_target(self):
        self.checkpoint(30, True)
        calls = []
        def child(cmd, env, *args):
            calls.append(env.copy())
            self.checkpoint(100, False)
            return 0, dict(reason='target', target=100, finished_at=100), None, 1000
        plan = {'ok': True, 'reason':'fits', 'environment':{'ZOOM8_INDEX_GB':'1.2'}}
        with patch.object(ac, 'resources', return_value=(128*ac.GIB, 250*ac.GIB)), \
                patch('capacity_plan.growth_plan',return_value=plan), \
                patch.object(ac.subprocess, 'run',return_value=subprocess.CompletedProcess([], 1, b'')), \
                patch.object(ac, 'child_run', side_effect=child):
            self.assertEqual(self.invoke(), 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual([calls[0][k] for k in ac.GEOMETRY], ['1.2','2','4'])
        s = json.loads((self.run_dir / '.auto-capacity.json').read_text())
        self.assertEqual((s['iteration'],s['growths'],s['reason']), (100,1,'target'))

    def test_online_resume_skips_old_geometry_and_never_restarts_after_capacity_stop(self):
        self.checkpoint(30, True)
        prior_geometry = dict(zip(ac.GEOMETRY, ['6', '8', '16']))
        state_path = self.run_dir / '.auto-capacity.json'
        ac.publish(state_path, dict(config_sha256=self.sha, target=100, iteration=30,
                                   growths=2, geometry=prior_geometry, last_planned_iteration=30))
        def child(cmd, env, *args):
            self.assertFalse(any(key in env for key in ac.GEOMETRY))
            self.assertEqual(env['ZOOM8_ONLINE_GROWTH'], '1')
            self.checkpoint(80, True)
            return 0, dict(reason='capacity_checkpoint', target=100, finished_at=80,
                           resumable=True, resource_halt=False, store_full=False,
                           capacity_stop_at='batch_boundary', checkpoint_written_this_run=True), None, 0
        with patch.dict(os.environ, dict(prior_geometry, ZOOM8_ONLINE_GROWTH='1')), \
                patch.object(ac, 'resources', return_value=(128 * ac.GIB, 250 * ac.GIB)), \
                patch('capacity_plan.growth_plan', side_effect=AssertionError('unexpected external plan')), \
                patch.object(ac, 'child_run', side_effect=child) as child_run:
            self.assertEqual(self.invoke(), 0)
            self.assertEqual(child_run.call_count, 1)
        state = ac.load_json(state_path)
        self.assertEqual((state['iteration'], state['growths'], state['geometry']), (80, 2, {}))
        self.assertEqual(state['reason'], 'capacity_checkpoint')

    def test_online_refuses_unsafe_capacity_checkpoint_before_loading(self):
        self.checkpoint(30, True)
        path = self.run_dir / 'checkpoint-30' / 'complete.json'
        marker = ac.load_json(path)
        marker['collisions'] = 1
        ac.publish(path, marker)
        with patch.dict(os.environ, {'ZOOM8_ONLINE_GROWTH': '1'}), \
                patch.object(ac, 'resources', return_value=(128 * ac.GIB, 250 * ac.GIB)), \
                patch.object(ac, 'child_run') as child_run:
            with self.assertRaisesRegex(ValueError, 'unsafe'):
                self.invoke()
            child_run.assert_not_called()

    def test_online_obeys_actual_floors_without_geometry_planning(self):
        self.checkpoint(30, True)
        argv = ['--ram-floor-gib', '64', '--disk-floor-gib', '50', '--run',
                str(self.run_dir), '--target', '100', '--', 'bin', 'train-v7-timed',
                str(self.run_dir), '100']
        for ram, disk, expected in [(64, 300, 'available_memory_floor'), (160, 50, 'free_disk_floor')]:
            with self.subTest(reason=expected), patch.dict(os.environ, {'ZOOM8_ONLINE_GROWTH': '1'}), \
                    patch.object(ac, 'resources', return_value=(ram * ac.GIB, disk * ac.GIB)), \
                    patch.object(ac, 'child_run') as child_run:
                self.assertEqual(ac.main(argv), 0)
                child_run.assert_not_called()
                self.assertEqual(ac.load_json(self.run_dir / '.auto-capacity.json')['reason'], expected)

    def test_stop_arriving_while_calculating_growth_wins(self):
        self.checkpoint(30, True)
        def plan(*_, **kwargs):
            (self.run_dir / 'stop.request').touch()
            return dict(ok=True, reason='fits', environment={'ZOOM8_INDEX_GB':'1.2'})
        with patch.dict(os.environ, {'ZOOM8_STOP_FILE':str(self.run_dir/'stop.request')}), \
                patch.object(ac, 'resources', return_value=(128*ac.GIB, 250*ac.GIB)), \
                patch('capacity_plan.growth_plan',side_effect=plan),\
                patch.object(ac.subprocess, 'run',return_value=subprocess.CompletedProcess([], 1, b'')), \
                patch.object(ac, 'child_run') as child:
            self.assertEqual(self.invoke(), 0)
            child.assert_not_called()
        self.assertEqual(json.loads((self.run_dir/'.auto-capacity.json').read_text())['growths'], 0)

    def test_nonprogress_retry_is_refused(self):
        self.checkpoint(30, True)
        end = dict(reason='capacity_checkpoint', target=100, finished_at=30, resumable=True,
                   resource_halt=False,store_full=False,capacity_stop_at='preflight',
                   checkpoint_written_this_run=False)
        plan = {'ok': True, 'reason':'fits', 'environment':{'ZOOM8_INDEX_GB':'1.2'}}
        with patch.object(ac, 'resources', return_value=(128*ac.GIB, 250*ac.GIB)), \
                patch('capacity_plan.growth_plan',return_value=plan), \
                patch.object(ac.subprocess, 'run',return_value=subprocess.CompletedProcess([], 1, b'')), \
                patch.object(ac, 'child_run', return_value=(0,end,None,0)) as child:
            with self.assertRaisesRegex(ValueError, 'no progress'):
                self.invoke()
            self.assertEqual(child.call_count, 1)

    def test_another_supervisor_cannot_acquire_active_run(self):
        with ac.run_lock(self.run_dir):
            with self.assertRaises(OSError):
                with ac.run_lock(self.run_dir):
                    self.fail('acquired an active supervisor lock')

    def test_snapshot_restore_counts_only_necessary_allocations(self):
        snapshot = self.run_dir/'snapshots.sum'
        for fmt, width, expected in [(b'PLSA1', 2, 0), (b'PLSA2', 8, 40)]:
            data = fmt + bytes(3) + (1).to_bytes(8,'little') + (4).to_bytes(8,'little')*2 + bytes(4*width)
            snapshot.write_bytes(data)
            self.assertEqual(ac.snapshot_restore_bytes(self.run_dir,snapshot,1),expected)
            self.assertFalse((self.run_dir/'.auto-capacity-snapshot-link').exists())
            self.assertEqual(snapshot.read_bytes(), data)
            with patch.object(ac.os, 'link', side_effect=OSError('unsupported')):
                self.assertEqual(ac.snapshot_restore_bytes(self.run_dir,snapshot,1),len(data))

    def test_relocated_cgroup2_subtree_uses_both_parent_and_leaf(self):
        mount = self.run_dir/'delegated memory'
        leaf = mount/'workers'
        leaf.mkdir(parents=True)
        for group, top, used in [(mount,1000,910),(leaf,500,300)]:
            (group/'memory.max').write_text(str(top))
            (group/'memory.current').write_text(str(used))
        escaped = mount.as_posix().replace(' ',r'\040')
        mounts = ['7 4 0:20 /foo/service '+escaped+' rw - cgroup2 cgroup rw']
        self.assertEqual(ac.cgroup_available(240,['0::/foo/service/workers'],mounts),90)
        (mount/'memory.max').write_text('max')
        self.assertEqual(ac.cgroup_available(240,['0::/workers'],mounts),200)

    def test_split_cgroup1_memory_ignores_other_controllers(self):
        mount=self.run_dir/'memory'
        leaf=mount/'service'
        leaf.mkdir(parents=True)
        for group,lim,use in [(mount,900,200),(leaf,420,350)]:
            (group/'memory.limit_in_bytes').write_text(str(lim))
            (group/'memory.usage_in_bytes').write_text(str(use))
        mounts=['8 1 0:24 / '+mount.as_posix()+' rw - cgroup cgroup rw,memory',
                '9 1 0:29 / /invalid rw - cgroup cgroup rw,cpu']
        self.assertEqual(ac.cgroup_available(100,['8:cpu:/other','7:memory:/service'],mounts),70)


if __name__ == '__main__':
    unittest.main()
