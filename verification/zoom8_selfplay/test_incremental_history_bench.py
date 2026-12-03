from unittest import TestCase

from . import bench_incremental_history as bench


class VerificationReceipts(TestCase):
    def test_every_profiled_frame_has_one_shadow_comparison(self):
        frame = {"event": "incremental-history-verified", "rows": 42, "sha256": "d" * 64}
        events = [dict(frame, boundary=n) for n in (1000, 2000)]
        self.assertEqual(bench.verified_frames(events, [1000, 2000]), events)
        for invalid in (events[:1], events[::-1], events + events[1:],
                        [events[0], dict(events[1], rows=0)],
                        [events[0], dict(events[1], sha256="z" * 64)]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                bench.verified_frames(invalid, [1000, 2000])

    def test_speed_run_rejects_shadow_overhead(self):
        shadow = {"event": "incremental-history-verified", "boundary": 1000,
                  "rows": 1, "sha256": "1" * 64}
        with self.assertRaises(ValueError):
            bench.verified_frames([shadow], [])

    def test_missing_incremental_receipts_fail_even_with_valid_growth_events(self):
        rows = [{"event":"incremental-history-frame", "full": True, "boundary":1000,
                 "source_rows":24, "recorded_rows":24},
                {"event":"growth-boundary", "boundary":2000}]
        with self.assertRaises(ValueError):
            bench.recorded_frames(rows, [1000, 2000])
