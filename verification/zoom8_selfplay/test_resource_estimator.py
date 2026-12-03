"""Resource arithmetic and UI/CLI contracts; never allocate a training table."""
import importlib.util
import json
import subprocess
import sys
import unittest


class ResourceEstimatorTests(unittest.TestCase):
    def module(self):
        name = 'verification.zoom8_selfplay.resource_estimator'
        self.assertIsNotNone(importlib.util.find_spec(name), 'The read-only calculator must exist')
        return __import__(name, fromlist=['estimate'])

    def host(self, m):
        return m.HostInfo(cpus=20, total_bytes=32*m.GIB,
                          available_bytes=24*m.GIB, bucket_bytes=276806192)

    def test_exact_existing_store_geometry(self):
        m = self.module()
        r = m.estimate(m.Config(threads=1), self.host(m))
        # Independently checked integer layout: two u64 index arrays, i32 arena.
        self.assertEqual(r['components_per_model']['index_bytes'], 383479222*16)
        self.assertEqual(r['components_per_model']['regret_bytes'], 2147483648)
        self.assertEqual(r['components_per_model']['post_sums_bytes'], 4294967296)
        self.assertEqual(r['native_preflight_per_model_bytes'], 20861269696)
        self.assertFalse(r['guaranteed_upper_bound'])
        self.assertFalse(r['launch_authorized'])

    def test_auto_uses_provided_host_cpu_limit(self):
        m = self.module()
        for n in [0, -1]:
            r = m.estimate(m.Config(threads=n), self.host(m))
            self.assertEqual(r['resolved_threads_per_model'], 20)
            self.assertTrue(r['production_entry_compatible'])

    def test_current_disk_mode_budgets_only_bounded_io_for_average_updates(self):
        m = self.module()
        result = m.estimate(m.Config(threads=1), self.host(m), disk_averages=True)
        parts = result['components_per_model']
        self.assertEqual(parts['post_sums_bytes'], 0)
        self.assertGreaterEqual(parts['io_allowance_bytes'], 132*m.MIB)
        self.assertEqual(result['native_preflight_per_model_bytes'], parts['index_bytes'] +
                         parts['regret_bytes'] + parts['bucket_bytes'] + 4*m.GIB)

    def test_more_threads_do_not_duplicate_shared_tables(self):
        m = self.module()
        a = m.estimate(m.Config(threads=1), self.host(m))
        b = m.estimate(m.Config(threads=20), self.host(m))
        self.assertEqual(a['array_capacity_per_model_bytes'], b['array_capacity_per_model_bytes'])
        self.assertEqual(b['subtotal_per_model_bytes']-a['subtotal_per_model_bytes'], 19*64*m.MIB)

    def test_independent_models_duplicate_model_memory(self):
        m = self.module()
        a = m.estimate(m.Config(threads=1), self.host(m))
        b = m.estimate(m.Config(threads=1, models=3), self.host(m))
        self.assertEqual(b['planning_peak_all_models_bytes'], 3*a['planning_peak_per_model_bytes'])
        self.assertEqual(b['total_worker_threads'], 3)
        self.assertTrue(b['owned_budget_exceeded'])
        self.assertGreater(b['available_ram_shortfall_bytes'], 0)

    def test_larger_capacity_is_forecast_not_admitted_training(self):
        m = self.module()
        r = m.estimate(m.Config(threads=1, slots=1 << 30), self.host(m))
        self.assertFalse(r['production_entry_compatible'])
        self.assertGreater(r['available_ram_shortfall_bytes'], 0)
        self.assertFalse(r['guaranteed_upper_bound'])

    def test_assumptions_and_margin_are_explicit(self):
        m = self.module()
        r = m.estimate(m.Config(threads=1, margin_percent=25), self.host(m))
        self.assertEqual(r['planning_peak_per_model_bytes'], (r['subtotal_per_model_bytes']*125+99)//100)
        self.assertEqual(r['assumptions']['per_thread_mib'], 64)
        self.assertEqual(r['assumptions']['history_mib'], 2048)
        self.assertIn('not measured', r['assumptions']['status'])

    def test_invalid_values_are_rejected(self):
        m = self.module()
        for args in [dict(threads=-2), dict(threads=True), dict(models=0),
                     dict(slots=123), dict(per_thread_mib=0),
                     dict(history_mib=-1), dict(margin_percent=-1)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                m.estimate(m.Config(**args), self.host(m))
        with self.assertRaises(ValueError):
            m.estimate(m.Config(), m.HostInfo(20, 32*m.GIB, 24*m.GIB, 0))

    def test_cli_outputs_read_only_json(self):
        self.module()
        p = subprocess.run([sys.executable, '-m', 'verification.zoom8_selfplay.resource_estimator',
                            '--json', '--threads', '0'], capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(p.returncode, 0, p.stderr)
        r = json.loads(p.stdout)
        self.assertGreaterEqual(r['resolved_threads_per_model'], 1)
        self.assertFalse(r['training_started'])
        self.assertFalse(r['launch_authorized'])

    def test_missing_bucket_data_cannot_produce_a_result(self):
        m = self.module()
        with self.assertRaises(ValueError):
            m.host_info(m.REPO / 'configs')

    def test_plain_summary_explains_estimate_and_actual_consumption_separately(self):
        m = self.module()
        r = m.estimate(m.Config(threads=1), self.host(m))
        text = m.plain_summary(r, historical=(13*m.GIB, int(13.4*m.GIB)))
        self.assertIn('建议预留', text)
        self.assertIn('上一轮实际训练', text)
        self.assertIn('不是已经消耗', text)
        self.assertNotIn('u64', text)
        self.assertNotIn('slots', text)

    def test_plain_summary_names_all_actual_blockers(self):
        m = self.module()
        r = m.estimate(m.Config(threads=20), self.host(m))
        text = m.plain_summary(r)
        self.assertIn('多线程的实际内存仍需监测', text)
        self.assertIn('14.0 G', text)
        self.assertNotIn('保证能运行', text)

    def test_plain_summary_distinguishes_free_ram_from_installed_ram(self):
        m = self.module()
        host = m.HostInfo(20, 32*m.GIB, 10*m.GIB, 276806192)
        r = m.estimate(m.Config(threads=1), host)
        text = m.plain_summary(r)
        self.assertIn('还需腾出', text)
        self.assertIn('不是要求另外购买', text)

    def test_disk_space_is_reported_separately_from_memory(self):
        m = self.module()
        host = m.HostInfo(20, 32*m.GIB, 24*m.GIB, 276806192, disk_free_bytes=600*m.GIB)
        report = m.estimate(m.Config(threads=1), host)
        self.assertIn('磁盘可用', m.plain_summary(report))
        self.assertIn('不能替代', m.plain_summary(report))
        self.assertFalse(report['guaranteed_upper_bound'])


class ResourceEstimatorGuiTests(unittest.TestCase):
    def setUp(self):
        import tkinter as tk
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from .resource_estimator import BUCKETS, Config, HostInfo, GIB
        from .live_training import SOURCE
        from .resource_estimator_ui import EstimatorWindow
        # UI behavior tests must not depend on concurrent real training RSS or
        # whichever large checkpoint the user's live controller last saved.
        host=patch('verification.zoom8_selfplay.resource_estimator_ui.host_info',
                   return_value=HostInfo(20,32*GIB,28*GIB,276806192,600*GIB))
        source=patch('verification.zoom8_selfplay.live_training.source_manifest',
                     return_value=SOURCE/'seed-11/manifest-1000000.json')
        active=patch('verification.zoom8_selfplay.live_training.active_run',return_value=None)
        control_dir = TemporaryDirectory()
        self.addCleanup(control_dir.cleanup)
        self.settings_path = Path(control_dir.name)/'settings.json'
        control = patch('verification.zoom8_selfplay.live_training.CONTROL', self.settings_path.parent)
        control.start()
        self.addCleanup(control.stop)
        current = patch('verification.zoom8_selfplay.live_training.CURRENT', self.settings_path.with_name('current.json'))
        current.start()
        self.addCleanup(current.stop)
        host.start();source.start();active.start()
        self.addCleanup(host.stop);self.addCleanup(source.stop);self.addCleanup(active.stop)
        self.root = tk.Tk()
        self.root.withdraw()
        self.window = EstimatorWindow(self.root, Config(), BUCKETS)

    def tearDown(self):
        self.root.destroy()

    def test_calculate_button_updates_peak_without_starting_training(self):
        w = self.window
        w.variables['threads'].set('1')
        w.calculate_button.invoke()
        first = w.report
        w.variables['threads'].set('20')
        w.calculate_button.invoke()
        self.assertGreater(w.report['planning_peak_per_model_bytes'], first['planning_peak_per_model_bytes'])
        self.assertEqual(w.report['array_capacity_per_model_bytes'], first['array_capacity_per_model_bytes'])
        self.assertFalse(w.report['training_started'])
        self.assertIn('预算估算', w.status.get())

    def test_bad_input_clears_previous_report_and_disables_copy(self):
        w = self.window
        self.assertIsNotNone(w.report)
        w.variables['models'].set('0')
        w.calculate_button.invoke()
        self.assertIsNone(w.report)
        self.assertEqual(str(w.copy_button['state']), 'disabled')
        self.assertIn('同时训练任务数', w.output.get('1.0', 'end'))

    def test_copy_uses_last_result_without_touching_system_clipboard_in_test(self):
        from unittest.mock import patch
        w = self.window
        with patch.object(self.root, 'clipboard_clear') as clear, patch.object(self.root, 'clipboard_append') as append:
            w.copy_button.invoke()
        clear.assert_called_once()
        result = append.call_args.args[0]
        self.assertIn('建议预留', result)
        self.assertIn('不是已经消耗', result)
        self.assertFalse(result.startswith('{'))

    def test_advanced_settings_are_not_on_the_main_screen(self):
        self.assertEqual(self.window.advanced_window, None)
        self.assertIn('全部', self.window.cpu_choice['values'][0])
        self.assertNotIn('slots', self.window.output.get('1.0', 'end'))

    def test_capacity_is_automatic_and_not_editable_in_gui(self):
        w = self.window
        self.assertFalse(hasattr(w, 'capacity_choice'))
        w.show_advanced()
        capacity = w.advanced_window.winfo_children()[0].grid_slaves(row=2, column=1)[0]
        self.assertEqual(str(capacity['state']), 'readonly')

    def test_changing_cpu_selection_clears_stale_result(self):
        w = self.window
        self.assertIsNotNone(w.report)
        w.cpu_choice.set('当前训练方式（1 线程）')
        w._choose_cpu()
        self.assertIsNone(w.report)
        self.assertEqual(str(w.copy_button['state']), 'disabled')
        w.calculate_button.invoke()
        self.assertEqual(w.report['resolved_threads_per_model'], 1)

    def test_start_passes_the_selected_auto_threads_to_the_trainer(self):
        from pathlib import Path
        from unittest.mock import patch
        self.window.variables['threads'].set('0')
        self.window.memory_gib.set('0')
        with patch('verification.zoom8_selfplay.live_training.start_background', return_value=Path('dummy')) as start, \
                patch('verification.zoom8_selfplay.training_progress.TrainingProgressPanel'):
            self.window.start_button.invoke()
        start.assert_called_once_with(0, continuous=True, checkpoint_minutes=30, checkpoint_on_postflop_average=False)
        self.assertEqual(self.window.notebook.select(), str(self.window.progress_tab))
        import tkinter as tk
        self.assertFalse(any(isinstance(child,tk.Toplevel) for child in self.root.winfo_children()))

    def test_reopen_running_auto_job_does_not_require_a_new_free_ram_estimate(self):
        from pathlib import Path
        from unittest.mock import patch
        self.window.memory_gib.set('0')
        with patch('verification.zoom8_selfplay.live_training.active_run', return_value=Path('running')), \
                patch('verification.zoom8_selfplay.live_training.start_background', return_value=Path('running')) as start, \
                patch('verification.zoom8_selfplay.training_progress.TrainingProgressPanel'), \
                patch.object(self.window, 'calculate') as calculate:
            self.window.start_button.invoke()
        calculate.assert_not_called()
        start.assert_called_once_with(0, continuous=True, checkpoint_minutes=30, checkpoint_on_postflop_average=False)

    def test_old_memory_setting_does_not_limit_or_block_continuous_start(self):
        from pathlib import Path
        from unittest.mock import patch
        self.window.memory_gib.set('14')
        with patch('verification.zoom8_selfplay.live_training.active_run',return_value=None), \
                patch('verification.zoom8_selfplay.live_training.start_background',return_value=Path('dummy')) as start, \
                patch('verification.zoom8_selfplay.training_progress.TrainingProgressPanel'):
            self.window.start_button.invoke()
        start.assert_called_once_with(0, continuous=True, checkpoint_minutes=30, checkpoint_on_postflop_average=False)
        self.assertEqual(self.window.report['owned_process_budget_bytes'],24*1024**3)

    def test_checkpoint_interval_is_visible_editable_and_sent_as_minutes(self):
        import time
        from unittest.mock import patch
        w = self.window
        self.root.geometry('1040x740')
        self.root.deiconify()
        self.root.update()
        self.assertTrue(hasattr(w, 'checkpoint_entry'), 'missing main-window autosave field')
        self.assertTrue(hasattr(w, 'fold_checkpoint_button'))
        for widget in (w.checkpoint_entry, w.fold_checkpoint_button, w.calculate_button, w.start_button, w.copy_button):
            self.assertTrue(widget.winfo_viewable())
            self.assertGreaterEqual(widget.winfo_height(), widget.winfo_reqheight())
            bottom = widget.winfo_rooty() + widget.winfo_height()
            self.assertLessEqual(bottom, self.root.winfo_rooty() + self.root.winfo_height())
        self.assertEqual(w.checkpoint_entry.get(), '30')
        w.checkpoint_entry.delete(0, 'end')
        w.checkpoint_entry.insert(0, '7')
        w.fold_checkpoint_button.invoke()
        run = self.settings_path.parent
        (run/'status.json').write_text(json.dumps(dict(
            state='training', stage='training', continuous=True,
            checkpoint_minutes=7, checkpoint_on_postflop_average=True, next_autosave_time=time.time()+420)), encoding='utf-8')
        with patch('verification.zoom8_selfplay.live_training.start_background', return_value=run) as start:
            w.start_button.invoke()
        start.assert_called_once_with(0, continuous=True, checkpoint_minutes=7, checkpoint_on_postflop_average=True)
        self.root.update()
        self.assertTrue(w.progress_panel.output.winfo_viewable())
        self.assertIn('翻后平均策略更新', w.progress_panel.output.get('1.0', 'end'))
        self.assertIn('距定时存档', w.progress_panel.output.get('1.0', 'end'))

    def test_reopening_reads_saved_checkpoint_interval(self):
        import tkinter as tk
        from .resource_estimator import Config, BUCKETS
        from .resource_estimator_ui import EstimatorWindow
        self.settings_path.write_text('{"checkpoint_minutes": 13, "checkpoint_on_postflop_average": true}', encoding='utf-8')
        second = tk.Toplevel(self.root)
        window = EstimatorWindow(second, Config(), BUCKETS)
        self.assertTrue(hasattr(window, 'checkpoint_minutes'))
        self.assertEqual(window.checkpoint_minutes.get(), '13')
        self.assertTrue(window.checkpoint_on_postflop_average.get())

    def test_bad_interval_blocks_training_only_and_keeps_multi_model_message(self):
        from unittest.mock import patch
        w = self.window
        self.assertTrue(hasattr(w, 'checkpoint_minutes'))
        with patch('verification.zoom8_selfplay.live_training.start_background') as start:
            for value in ('', '0', '-2', '2.5', 'abc'):
                with self.subTest(value=value):
                    w.checkpoint_minutes.set(value)
                    w.calculate_button.invoke()
                    self.assertIsNotNone(w.report)
                    w.start_button.invoke()
                    self.assertIn('正整数', w.status.get())
            w.variables['models'].set('2')
            w.start_button.invoke()
            self.assertIn('一次运行一个任务', w.status.get())
            start.assert_not_called()

    def test_progress_displays_wall_clock_countdown_only_while_training(self):
        from unittest.mock import patch
        from .training_progress import progress_text
        status = dict(continuous=True, checkpoint_minutes=7, next_autosave_time=1065,
                      state='training', stage='training', next_autosave_boundary=90000)
        with patch('verification.zoom8_selfplay.training_progress.time.time', return_value=1000):
            text = progress_text(status)
            self.assertIn('7 分钟', text)
            self.assertIn('1 分 05 秒', text)
            self.assertNotIn('90,000', text)
            for state in ('starting', 'loading', 'saving', 'stopping', 'completed', 'failed'):
                with self.subTest(state=state):
                    self.assertNotIn('1 分 05 秒', progress_text(dict(status, state=state)))
            self.assertNotIn('1 分 05 秒', progress_text(dict(status, stop_requested=True)))
            self.assertIn('已到自动存档时间', progress_text(dict(status, next_autosave_time=999)))
        legacy = dict(continuous=True, state='training', next_autosave_boundary=90000)
        self.assertIn('90,000', progress_text(legacy))

    def test_continuous_estimate_uses_host_available_memory_reserving_four_gib(self):
        self.window.memory_gib.set('20')
        self.window.calculate_button.invoke()
        self.assertEqual(self.window.report['owned_process_budget_bytes'],24*1024**3)
        self.assertNotIn('所选训练上限',self.window.output.get('1.0','end'))

    def test_live_preview_uses_checkpoint_based_automatic_capacity(self):
        self.window.calculate_button.invoke()
        plan = self.window.report['live_capacity_plan']
        self.assertGreater(plan['arena_save_slots'],plan['source_used_slots'])
        self.assertLessEqual(plan['planned_bytes'],24*1024**3)
        self.assertIn('自动',self.window.output.get('1.0','end'))

    def test_estimate_while_training_keeps_the_active_automatic_budget(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from .resource_estimator import HostInfo,GIB
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp,'status.json').write_text(json.dumps(dict(rss_limit_bytes=20*GIB)),encoding='utf-8')
            with patch('verification.zoom8_selfplay.live_training.active_run',return_value=Path(tmp)), \
                    patch('verification.zoom8_selfplay.resource_estimator_ui.host_info',
                          return_value=HostInfo(20,32*GIB,8*GIB,276806192,600*GIB)):
                self.window.memory_gib.set('0')
                self.window.calculate_button.invoke()
        self.assertIsNotNone(self.window.report)
        self.assertEqual(self.window.report['owned_process_budget_bytes'],20*GIB)
        self.assertIn('全部',self.window.cpu_choice['values'][0])

    def test_advanced_apply_keeps_newer_main_screen_cpu_selection(self):
        w = self.window
        w.variables['threads'].set('1')
        w.calculate_button.invoke()
        w.show_advanced()
        panel = w.advanced_window.winfo_children()[0]
        history = panel.grid_slaves(row=5, column=1)[0]
        history.delete(0, 'end')
        history.insert(0, '3072')
        w.cpu_choice.set(w.cpu_choice['values'][0])
        w._choose_cpu()
        apply_button = panel.grid_slaves(row=9, column=0)[0]
        apply_button.invoke()
        self.assertEqual(w.report['config']['threads'], 0)
        self.assertEqual(w.report['config']['history_mib'], 3072)


if __name__ == '__main__':
    unittest.main()
