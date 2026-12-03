"""Live job status/lineage/resource safety, without launching long training."""
import importlib.util
import unittest


class LiveTrainingTests(unittest.TestCase):
    def module(self):
        name = 'verification.zoom8_selfplay.live_training'
        self.assertIsNotNone(importlib.util.find_spec(name), 'Actual training controller is missing')
        return __import__(name, fromlist=['resource_stop'])

    def test_actual_guards_preserve_ram_and_free_disk_floors(self):
        m = self.module()
        self.assertIsNone(m.resource_stop(10*m.GIB, 8*m.GIB, 200*m.GIB))
        self.assertEqual(m.resource_stop(14*m.GIB+1, 8*m.GIB, 200*m.GIB), 'owned_rss_above14GiB')
        self.assertEqual(m.resource_stop(10*m.GIB, 4*m.GIB-1, 200*m.GIB), 'available_ram_below4GiB')
        self.assertEqual(m.resource_stop(10*m.GIB, 8*m.GIB, 80*m.GIB-1), 'disk_below80GiB')

    def test_continuous_mode_has_only_host_ram_and_disk_resource_floors(self):
        m=self.module()
        self.assertIsNone(m.resource_stop(28*m.GIB,4*m.GIB,50*m.GIB,protection_only=True))
        self.assertEqual(m.resource_stop(8*m.GIB,4*m.GIB-1,200*m.GIB,protection_only=True),'available_ram_below4GiB')
        self.assertEqual(m.resource_stop(8*m.GIB,8*m.GIB,50*m.GIB-1,protection_only=True),'disk_below50GiB')

    def test_continuous_save_boundary_is_not_a_final_iteration_limit(self):
        m=self.module()
        self.assertEqual(m.session_target(1400000,None),1450000)
        self.assertEqual(m.session_target(100000000,None),100050000)
        self.assertTrue(m.continue_session(None,1400000,1450000,continuous=True))
        self.assertFalse(m.continue_session(None,1400000,1400000,continuous=True))
        self.assertFalse(m.continue_session('user_stop',1400000,1401000,continuous=True))
        self.assertEqual(m.training_request(dict(continuous=True)),(11,None))
        with self.assertRaises(ValueError):m.training_request(dict(continuous=True,deadline=1))

    def test_new_continuous_capacity_budget_tracks_available_ram_not_old_rss_cap(self):
        m=self.module()
        self.assertEqual(m.continuous_budget(available=25*m.GIB),21*m.GIB)
        with self.assertRaises(ValueError):m.continuous_budget(available=4*m.GIB)

    def test_continuous_progress_has_reserves_but_no_final_target_or_rss_limit(self):
        from .training_progress import progress_text
        m=self.module()
        text=progress_text(dict(state='training',continuous=True,protection_only=True,
                               target_iteration=None,rss_bytes=15*m.GIB,available_ram_bytes=6*m.GIB,
                               disk_free_bytes=200*m.GIB))
        self.assertIn('持续',text)
        self.assertIn('4GiB',text)
        self.assertIn('50GiB',text)
        self.assertNotIn('本轮内存上限',text)
        self.assertNotIn('本段目标',text)

    def test_auto_thread_selection_resolves_to_available_cpu_count(self):
        m = self.module()
        self.assertEqual(m.resolve_workers(0, 20), 20)
        self.assertEqual(m.resolve_workers(-1, 20), 20)
        self.assertEqual(m.resolve_workers(4, 20), 4)
        with self.assertRaises(ValueError):
            m.resolve_workers(21, 20)
        for available in [1,5,10,20,40,80]:
            self.assertEqual(m.resolve_workers(0,available),available)
            self.assertEqual(m.resolve_workers(-1,available),available)
            for chosen in [1,5,10,20,40,80]:
                if chosen<=available:self.assertEqual(m.resolve_workers(chosen,available),chosen)

    def test_automatic_and_fixed_memory_limits(self):
        m = self.module()
        self.assertEqual(m.resolve_memory_limit(0,32*m.GIB,22*m.GIB),18*m.GIB)
        self.assertEqual(m.resolve_memory_limit(20,32*m.GIB,22*m.GIB),20*m.GIB)
        for bad in [-1, float('nan'), float('inf'), 1e308, True, 32]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                m.resolve_memory_limit(bad,32*m.GIB,22*m.GIB)

    def test_monitor_uses_the_selected_limit(self):
        m = self.module()
        self.assertIsNone(m.resource_stop(15*m.GIB,8*m.GIB,200*m.GIB,rss_limit=20*m.GIB))
        self.assertIsNotNone(m.resource_stop(21*m.GIB,8*m.GIB,200*m.GIB,rss_limit=20*m.GIB))

    def test_active_automatic_budget_is_not_recomputed_while_already_running(self):
        from unittest.mock import patch
        m = self.module()
        existing = m.OUTPUTS/'existing-live-run'
        with patch.object(m, 'active_run', return_value=existing), \
                patch.object(m, 'read', return_value=dict(requested_workers=20,requested_memory_gib=0)), \
                patch.object(m.subprocess, 'Popen') as spawn:
            self.assertEqual(m.start_background(0,memory_gib=0), existing)
            with self.assertRaises(RuntimeError):
                m.start_background(0,memory_gib=20)
        spawn.assert_not_called()

    def test_actual_native_pool_must_match_requested_workers(self):
        m = self.module()
        state = dict(requested_workers=20, workers=None)
        m.apply_event(state, dict(event='live-runtime', workers=20))
        self.assertEqual(state['workers'], 20)
        self.assertTrue(state['workers_verified'])
        with self.assertRaises(ValueError):
            m.apply_event(state, dict(event='live-runtime', workers=1))

    def test_loading_status_never_invents_training_progress(self):
        m = self.module()
        state = dict(iteration=1000000, initial_iteration=1000000, last_saved_iteration=1000000)
        m.apply_event(state, dict(event='live-stage', stage='restoring_history'))
        self.assertEqual(state['iteration'], 1000000)
        self.assertEqual(state['state'], 'loading')
        self.assertEqual(state['last_saved_iteration'], 1000000)

    def test_real_boundary_advances_iterations_but_not_durable_checkpoint(self):
        m = self.module()
        state = dict(iteration=1000000, initial_iteration=1000000, last_saved_iteration=1000000)
        m.apply_event(state, dict(event='growth-boundary', boundary=1001000, seconds=10, infosets=123, used_slots=456))
        self.assertEqual(state['iteration'], 1001000)
        self.assertEqual(state['additional_iterations'], 1000)
        self.assertEqual(state['iterations_per_second'], 100)
        self.assertEqual(state['last_saved_iteration'], 1000000)

    def test_invalid_or_replayed_boundaries_do_not_fake_progress(self):
        m = self.module()
        state = dict(iteration=1001000, initial_iteration=1000000, last_saved_iteration=1000000)
        with self.assertRaises(ValueError):
            m.apply_event(state, dict(event='growth-boundary', boundary=999000, seconds=10))

    def test_rules_and_source_checkpoint_are_checked(self):
        m = self.module()
        game = dict(players=8, stacks=[40000]*8, sb=100, bb=200,
                    rake_bps=500, cap_bb=10, rake_preflop=False)
        src = dict(format='zoom8-lazy-growth-v1', seed=11, completed_boundary=1000000,
                   runtime_allocation_slots=1 << 29, game=game)
        m.validate_source(src, 11, game)
        with self.assertRaises(ValueError):
            m.validate_source(src | {'seed': 22}, 11, game)
        with self.assertRaises(ValueError):
            m.validate_source(src | {'game': game | {'cap_bb': 5}}, 11, game)

    def test_losslessly_expanded_geometry_remains_a_valid_resume_source(self):
        m = self.module()
        game = dict(players=8, cap_bb=10)
        src = dict(format='zoom8-lazy-growth-v1', seed=11, completed_boundary=1115000,
                   runtime_allocation_slots=700000000, runtime_index_max_infosets=260000000, game=game)
        m.validate_source(src,11,game)
        with self.assertRaises(ValueError):
            m.validate_source(src | {'runtime_index_max_infosets':0},11,game)

    def test_native_geometry_must_match_the_recorded_plan(self):
        m = self.module()
        s = dict(capacity_plan=dict(allocation_slots=700000000,index_max_infosets=260000000,
                                   index_capacity=371428571))
        event = dict(event='live-geometry',allocation_slots=700000000,index_max_infosets=260000000,
                     index_capacity=371428571,used_slots=402973154,infosets=140286558)
        m.apply_event(s,event)
        self.assertTrue(s['geometry_verified'])
        self.assertEqual(s['allocation_slots'],700000000)
        with self.assertRaises(ValueError):
            m.apply_event(s,event | {'allocation_slots':1 << 29})

    def test_no_progress_capacity_receipt_cannot_restart_forever(self):
        m = self.module()
        self.assertTrue(m.continue_session('capacity_save_watermark',1114000,1115000))
        self.assertTrue(m.continue_session('index_save_watermark',1114000,1115000))
        self.assertFalse(m.continue_session('capacity_save_watermark',1114000,1114000))
        self.assertFalse(m.continue_session('user_stop',1114000,1115000))

    def test_progress_explains_automatic_capacity_and_budget_stop(self):
        from .training_progress import progress_text
        text = progress_text(dict(state='stopped',stage='saved',stop_reason='capacity_memory_budget',
                                  capacity_plan=dict(allocation_slots=700000000,index_capacity=371428571,
                                                     planned_bytes=20*1024**3),
                                  used_slots=402973154,infosets=140286558))
        self.assertIn('自动',text)
        self.assertIn('700,000,000',text)
        self.assertIn('内存预算',text)
        self.assertIn('保留',text)

    def test_progress_text_keeps_saved_and_unsaved_iterations_distinct(self):
        name = 'verification.zoom8_selfplay.training_progress'
        self.assertIsNotNone(importlib.util.find_spec(name), 'Visible progress window is missing')
        m = __import__(name, fromlist=['progress_text'])
        text = m.progress_text(dict(state='training', stage='training', iteration=1002000,
                                   initial_iteration=1000000, last_saved_iteration=1000000,
                                   workers=1, additional_iterations=2000))
        self.assertIn('1,002,000', text)
        self.assertIn('1,000,000', text)
        self.assertIn('2,000', text)
        self.assertNotIn('100%', text)

    def test_finished_progress_freezes_elapsed_and_does_not_claim_still_stopping(self):
        from .training_progress import progress_text
        text = progress_text(dict(state='stopped', stage='saved', started=10, updated=70,
                                  iteration=1001000, initial_iteration=1000000,
                                  last_saved_iteration=1001000, stop_requested=True))
        self.assertIn('1.0 分钟', text)
        self.assertNotIn('正在等待', text)

    def test_average_horizon_is_inherited_across_stops_and_target_changes(self):
        m = self.module()
        self.assertEqual(m.average_horizon({}, None), 183_000_000_000)
        self.assertEqual(m.average_horizon({}, 2_500_000), 2_500_000)
        source = {'postflop_schedule': {'format': 'sharingan-scaled-v1', 'horizon': 2_500_000}}
        for target in [None, 12_000_000]:
            self.assertEqual(m.average_horizon(source, target), 2_500_000)
        for invalid in [0, True, -1, 2**64, '1']:
            with self.assertRaises(ValueError):
                m.average_horizon({'postflop_schedule': {'horizon': invalid}}, None)

    def test_progress_shows_actual_cumulative_updates_and_next_iteration(self):
        from .training_progress import progress_text
        m = self.module()
        state = {}
        m.apply_event(state, dict(event='postflop-averaging', bits=16, count=204, next_boundary=12_708_332_800))
        text = progress_text(state)
        self.assertIn('204 次', text)
        self.assertIn('12,708,332,800', text)
        self.assertIn('16 位', text)

    def test_launcher_does_not_overwrite_an_existing_controller_pointer(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        m = self.module()
        with TemporaryDirectory(dir=m.OUTPUTS/'zoom8-validation-tmp') as temp:
            output = Path(temp).resolve()
            self.assertTrue(output.is_relative_to(m.OUTPUTS.resolve()))
            control = output/'control'
            control.mkdir()
            current = control/'current.json'
            current.write_text('{"owned_by":"other_controller"}', encoding='utf-8')
            before = current.read_bytes()
            executable = output/'trainer.exe'
            executable.write_bytes(b'test trainer')
            release = output/'release.json'
            m.atomic(release, {'train_growth.exe': m.sha(executable)})
            with patch.object(m, 'OUTPUTS', output), patch.object(m, 'CONTROL', control), \
                    patch.object(m, 'CURRENT', current), patch.object(m, 'active_run', return_value=None), \
                    patch.object(m, 'SHA_AVERAGE_EXE', executable), patch.object(m, 'SHA_AVERAGE_RELEASE', release), \
                    patch.object(m, 'source_manifest', return_value=m.SOURCE/'seed-11/manifest.json'), \
                    patch.object(m.subprocess, 'Popen'):
                created = m.start_background(memory_gib=20)
            self.assertEqual(current.read_bytes(), before)
            self.assertEqual(m.read(created/'source.json')['rss_limit_bytes'],20*m.GIB)

    def test_reopening_attaches_without_starting_another_trainer(self):
        from unittest.mock import patch
        m = self.module()
        existing = m.OUTPUTS/'existing-live-run'
        with patch.object(m, 'active_run', return_value=existing), patch.object(m.subprocess, 'Popen') as spawn:
            self.assertEqual(m.start_background(), existing)
        spawn.assert_not_called()

    def test_validation_cannot_attach_to_another_active_job(self):
        from unittest.mock import patch
        m = self.module()
        with patch.object(m,'active_run',return_value=m.OUTPUTS/'other-job'):
            with self.assertRaises(RuntimeError):
                m.start_background(0,memory_gib=0,require_new=True)


if __name__ == '__main__':
    unittest.main()
