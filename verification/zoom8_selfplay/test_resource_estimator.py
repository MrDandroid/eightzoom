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
            self.assertFalse(r['production_entry_compatible'])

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


class ResourceEstimatorGuiTests(unittest.TestCase):
    def setUp(self):
        import tkinter as tk
        from .resource_estimator import BUCKETS, Config
        from .resource_estimator_ui import EstimatorWindow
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
        self.assertIn('不是保证上限', w.status.get())

    def test_bad_input_clears_previous_report_and_disables_copy(self):
        w = self.window
        self.assertIsNotNone(w.report)
        w.variables['models'].set('0')
        w.calculate_button.invoke()
        self.assertIsNone(w.report)
        self.assertEqual(str(w.copy_button['state']), 'disabled')
        self.assertIn('models', w.output.get('1.0', 'end'))

    def test_copy_uses_last_result_without_touching_system_clipboard_in_test(self):
        from unittest.mock import patch
        w = self.window
        with patch.object(self.root, 'clipboard_clear') as clear, patch.object(self.root, 'clipboard_append') as append:
            w.copy_button.invoke()
        clear.assert_called_once()
        result = json.loads(append.call_args.args[0])
        self.assertEqual(result, w.report)
        self.assertFalse(result['launch_authorized'])


if __name__ == '__main__':
    unittest.main()
