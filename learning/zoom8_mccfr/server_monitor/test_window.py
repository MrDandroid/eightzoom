import unittest

if __package__:
    from .window import MonitorState, display_values
else:
    from window import MonitorState, display_values


class DisplayTests(unittest.TestCase):
    def test_sample_formats_training_progress_and_resources(self):
        gib = 1024**3
        values = display_values({
            "phase": "training", "iteration": 12500, "target": 50000,
            "elapsed_s": 90061, "workers": 24, "max_workers": 32,
            "ips": 1234.5, "cpu_pct": 62.25, "process_cpu_pct": 50,
            "rss_bytes": 12 * gib, "mem_available_bytes": 48 * gib,
            "mem_total_bytes": 64 * gib, "disk_used_bytes": 300 * gib,
            "disk_free_bytes": 200 * gib, "disk_total_bytes": 500 * gib,
            "checkpoint_iteration": 12000, "sampled_at": 0,
        })
        self.assertEqual(values["iteration"], "12,500")
        self.assertIn("50,000", values["target"])
        self.assertEqual(values["progress"], "25.00%")
        self.assertEqual(values["elapsed"], "1 天 01:01:01")
        self.assertIn("1,234.5", values["speed"])
        self.assertEqual(values["workers"], "24 / 32")
        self.assertIn("50.0%", values["process_cpu"])
        self.assertIn("62.", values["cpu"])
        for key, quantity in [("rss", 12), ("available", 48), ("ram", 64),
                              ("used", 300), ("free", 200), ("disk", 500)]:
            self.assertEqual(values[key], f"{quantity} GiB")
        self.assertIn("12,000", values["checkpoint"])
        self.assertIn("08:00:00", values["updated"])

    def test_unreported_rate_and_zero_are_distinct(self):
        values = display_values({"phase": "training", "iteration": 0})
        self.assertEqual(values["iteration"], "0")
        self.assertEqual(values["speed"], "—")
        self.assertEqual(values["progress"], "—")
        self.assertIn("0.0", display_values({"phase": "training", "ips": 0})["speed"])

    def test_wide_batch_sustained_rate_and_growth_are_separate(self):
        sample = dict(phase='training', runtime_batch=65536, ips=1000, ips_5m=2000,
                      growth_iteration=123456, growth_splits=2, growth_seconds=.125)
        values = display_values(sample)
        self.assertEqual("65,536", values["batch"])
        self.assertIn("2,000", values["speed_5m"])
        self.assertIn("123,456", values["growth"])
        self.assertIn("0.125", values["growth"])
        self.assertEqual("", display_values({})["growth"])
        self.assertIn("新增 1 段", display_values(dict(sample, growth_generations=1))["growth"])

    def test_restore_is_optional_and_only_shown_during_recovery(self):
        sample = dict(phase="restoring", restore_bytes=1024**3, restore_total_bytes=4*1024**3)
        self.assertIn("25.0%", display_values(sample)["restore"])
        self.assertIn("1 GiB", display_values(sample)["restore"])
        self.assertEqual(display_values(dict(sample, phase="training"))["restore"], "")
        self.assertEqual(display_values({})["checkpoint"], "")


class FreshnessTests(unittest.TestCase):
    def test_stale_requires_new_sample_and_preserves_snapshot(self):
        state = MonitorState(interval=5)
        self.assertEqual(state.connection(40), "waiting")
        state.accept("sample", {"iteration": 14, "elapsed_s": 10, "sampled_at": 0}, 40)
        self.assertEqual(state.connection(46), "live")
        self.assertEqual(state.connection(60), "stale")
        state.accept("status", "正在连接服务器", 61)
        self.assertEqual(state.connection(61), "stale")
        self.assertEqual(state.sample["elapsed_s"], 10)
        state.accept("sample", {"iteration": 16}, 62)
        self.assertEqual(state.connection(63), "live")

    def test_explicit_disconnect_is_immediate_and_status_cannot_clear_it(self):
        state = MonitorState(interval=30)
        state.accept("sample", {"iteration": 123}, 10)
        state.accept("error", "连接中断", 11)
        state.accept("status", "正在重连", 12)
        self.assertEqual(state.connection(12), "offline")
        self.assertEqual(state.sample["iteration"], 123)
        state.accept("sample", {"iteration": 456}, 14)
        self.assertEqual(state.connection(15), "live")


if __name__ == "__main__":
    unittest.main()
