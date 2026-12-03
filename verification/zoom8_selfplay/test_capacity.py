"""Lossless geometry admission: no training or large allocation in these tests."""
import struct
import tempfile
import unittest
from pathlib import Path

from .resource_estimator import GIB


class CapacityTests(unittest.TestCase):
    def plan(self, **changes):
        from .capacity import plan_capacity
        args = dict(infosets=140286558, used_slots=402973154,
                    archive_bytes=525518971, bucket_bytes=276806192,
                    workers=20, budget_bytes=20*GIB)
        return plan_capacity(**(args | changes))

    def test_current_checkpoint_grows_without_losing_index_or_average_room(self):
        p = self.plan()
        self.assertGreater(p['allocation_slots'], 1 << 29)
        self.assertLess(p['planned_bytes'], 20*GIB+1)
        self.assertGreaterEqual(p['allocation_slots']*70//100, 402973154)
        self.assertGreaterEqual(p['index_capacity']*55//100, 140286558)
        self.assertEqual(p['array_bytes'], 12*p['allocation_slots']+16*p['index_capacity']+276806192)
        self.assertFalse(p['guaranteed_peak_bound'])

    def test_too_small_budget_rejects_before_allocating_or_discarding_learning(self):
        from .capacity import CapacityBudgetError
        with self.assertRaises(CapacityBudgetError):
            self.plan(budget_bytes=8*GIB)

    def test_disk_backed_sums_do_not_reserve_a_resident_average_arena(self):
        p = self.plan(disk_averages=True, protection_only=True)
        self.assertEqual(p['array_bytes'], 4*p['allocation_slots'] + 16*p['index_capacity'] + 276806192)
        self.assertGreaterEqual(p['planned_bytes']-p['array_bytes'], 4*GIB)

    def test_more_workers_or_history_reduces_growth_not_system_reserve(self):
        a = self.plan(workers=1)
        b = self.plan(workers=20)
        c = self.plan(workers=20, archive_bytes=900000000)
        self.assertGreater(a['allocation_slots'], b['allocation_slots'])
        self.assertGreater(b['allocation_slots'], c['allocation_slots'])

    def test_small_serial_plan_also_fits_the_native_nonarray_reserve(self):
        p = self.plan(infosets=60000000,used_slots=180000000,workers=1,
                      archive_bytes=200000000,budget_bytes=10*GIB)
        self.assertGreaterEqual(p['planned_bytes']-p['array_bytes'],4*GIB)

    def test_segmented_history_allowance_does_not_scale_with_all_past_payload(self):
        a=self.plan(segmented_history=True,archive_bytes=512*1024**2)
        b=self.plan(segmented_history=True,archive_bytes=100*GIB)
        self.assertEqual(a['allocation_slots'],b['allocation_slots'])
        self.assertEqual(a['history_cache_bytes'],16*1024**2)

    def test_capture_structures_are_charged_without_consuming_growth_slack(self):
        a=self.plan(segmented_history=True)
        b=self.plan(segmented_history=True,capture_rows=27200198)
        self.assertEqual(b['allowances']['capture_structure_bytes'],48*27200198+128*1024**2)
        self.assertEqual(a['allowances']['growth_margin_bytes'],b['allowances']['growth_margin_bytes'])
        self.assertGreaterEqual(b['allowances']['growth_margin_bytes'],GIB)
        self.assertGreater(a['allocation_slots'],b['allocation_slots'])
        c=self.plan(segmented_history=True,capture_rows=27200198,capture_file_bytes=188946558)
        self.assertGreater(c['allowances']['capture_structure_bytes'],b['allowances']['capture_structure_bytes'])
        self.assertGreater(b['allocation_slots'],c['allocation_slots'])

    def test_delta_event_size_cannot_understate_full_frame_reserve(self):
        from .capacity import full_frame_size
        rows = 1_500_000
        delta = dict(identity_format="zoom8-preflop-policy-delta-v1", file_bytes=4000,
                     rows=rows, total_source_rows=4_000_000)
        self.assertGreaterEqual(full_frame_size(delta), rows*(16+24*4))
        self.assertEqual(full_frame_size(dict(file_bytes=4000)), 4000)

    def test_continuous_mode_does_not_stop_for_legacy_growth_runway(self):
        from .capacity import CapacityBudgetError
        values=dict(infosets=181300000,used_slots=513300000,archive_bytes=2*GIB,
                    capture_rows=28200000,capture_file_bytes=194000000,
                    segmented_history=True,budget_bytes=int(21.3*GIB))
        with self.assertRaises(CapacityBudgetError):self.plan(**values)
        p=self.plan(**values,protection_only=True)
        self.assertLessEqual(p['planned_bytes'],int(21.3*GIB))
        self.assertEqual(p['allowances']['growth_margin_bytes'],GIB)
        self.assertEqual(p['planned_bytes'],p['array_bytes']+4*GIB)
        self.assertGreater(p['estimated_peak_bytes'],p['planned_bytes'])
        self.assertFalse(p['estimated_peak_is_stop_limit'])
        self.assertGreater(p['arena_save_slots'],513300000)
        self.assertGreater(p['index_save_infosets'],181300000)

    def test_continuous_initial_geometry_does_not_spend_all_ram_on_unused_capacity(self):
        p=self.plan(segmented_history=True,protection_only=True,budget_bytes=24*GIB)
        self.assertEqual(p['allocation_slots'],(402973154*10+6)//7)
        self.assertLess(p['planned_bytes'],24*GIB)

    def test_tight_continuous_restore_can_hold_one_new_row_per_free_slot(self):
        source = dict(infosets=244561028, used_slots=681111171, segmented_history=True,
                      protection_only=True, budget_bytes=int(21.20*GIB))
        p = self.plan(**source)
        self.assertLessEqual(p['planned_bytes'], source['budget_bytes'])
        self.assertEqual(p['planned_bytes'], p['array_bytes'] + 4*GIB)
        self.assertEqual(p['index_capacity'], p['index_max_infosets']*10//7)
        self.assertEqual(p['index_save_infosets'], p['index_capacity']*3//5)
        self.assertEqual(p['arena_save_slots'], p['allocation_slots']*3//4)
        arena_room = p['arena_save_slots'] - source['used_slots']
        self.assertGreaterEqual(arena_room, 9_000_000)
        self.assertGreaterEqual(p['index_save_infosets'] - source['infosets'], arena_room)
        self.assertEqual(p['index_sizing'], 'one_new_row_per_remaining_slot')

    def test_fallback_respects_both_original_admission_modes(self):
        from .capacity import CapacityBudgetError
        source = dict(infosets=244561028, used_slots=681111171, segmented_history=True)
        with self.assertRaises(CapacityBudgetError):
            self.plan(**source, protection_only=True, budget_bytes=int(20.80*GIB))
        with self.assertRaises(CapacityBudgetError):
            self.plan(**source, protection_only=False, budget_bytes=int(21.20*GIB))
        p = self.plan(**source, protection_only=True, budget_bytes=24*GIB)
        self.assertEqual(p['index_sizing'], 'density_headroom')

    def test_index_remains_admitted_for_different_action_density(self):
        for n, used in [(100000000, 410000000), (180000000, 410000000)]:
            with self.subTest(n=n):
                p = self.plan(infosets=n, used_slots=used, budget_bytes=24*GIB)
                self.assertGreater(p['allocation_slots']*3//4, used)
                self.assertGreater(p['index_capacity']*3//5, n)

    def test_checkpoint_header_and_length_are_checked_without_reading_payload(self):
        from .capacity import checkpoint_shape
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/'raw.bin'
            p.write_bytes(struct.pack('<8sQQ', b'PLBP4\0\0\0', 2, 6)+bytes(60))
            self.assertEqual(checkpoint_shape(p), (2, 6))
            p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                checkpoint_shape(p)
            p.write_bytes(struct.pack('<8sQQ', b'WRONG!!!', 2, 6)+bytes(60))
            with self.assertRaises(ValueError):
                checkpoint_shape(p)

    def test_bad_counts_and_budget_cannot_create_a_geometry(self):
        for args in [dict(infosets=0), dict(used_slots=0), dict(infosets=True),
                     dict(infosets=500000000), dict(workers=0), dict(budget_bytes=-1)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.plan(**args)
