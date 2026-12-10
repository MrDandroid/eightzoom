import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capacity_plan import growth_plan


GIB = 1 << 30
MIB = 1 << 20


def checkpoint():
    # Observed production-format fields from the resident parity fixture.
    return dict(rules='zoom8-mixed-depth-v7', checkpoint_reason='capacity_checkpoint',
                runtime_storage_layout='v7-lossless-packed', snapshot_storage_mode='v7_timed_lossless',
                runtime_index_gb=.023, runtime_arena_gb=.070, runtime_store_budget_gb=.25,
                runtime_index_guard_pct=65, runtime_threads=20, snapshot_count=12,
                runtime_allocated_index_gb=.017258176, runtime_allocated_arena_gb=.003707598,
                infosets=830431, slots=4197280, capacity_guard=dict(rows=830431, slots=4197280,
                max_batch_new_rows=57744, max_batch_new_slots=298893, soft_index_rows=818885,
                soft_arena_slots=12600000, stop_before_next_batch=True))


class CapacityPlan(unittest.TestCase):
    def plan(self, marker=None, ram=9*GIB, disk=9*GIB, credit=0, env=None):
        return growth_plan(checkpoint() if marker is None else marker, env or {}, ram, disk,
                           credit, ram_floor=GIB, disk_floor=GIB)

    def test_row_stop_grows_only_index_and_has_room_after_a_full_batch(self):
        result = self.plan()
        self.assertTrue(result['ok'], result)
        self.assertGreater(float(result['environment']['ZOOM8_INDEX_GB']), .023)
        self.assertEqual(float(result['environment']['ZOOM8_ARENA_GB']), .070)
        self.assertGreater(result['soft_rows'], 830431+57744)
        self.assertGreater(result['soft_slots'], 4197280+298893)
        self.assertLess(result['packed_index_base_bytes'], result['index_nominal_bytes'])

    def test_arena_stop_does_not_enlarge_a_sufficient_index(self):
        marker = checkpoint()
        marker.update(runtime_arena_gb=.023, runtime_index_gb=.1,
                      runtime_allocated_index_gb=.075001)
        marker['capacity_guard'].update(soft_arena_slots=4002214, soft_index_rows=3656249)
        result = self.plan(marker)
        self.assertTrue(result['ok'], result)
        self.assertEqual(float(result['environment']['ZOOM8_INDEX_GB']), .1)
        self.assertGreater(float(result['environment']['ZOOM8_ARENA_GB']), .023)

    def test_try_smaller_safe_growth_before_stopping_and_obey_ram_floor(self):
        ideal = self.plan()
        smaller = self.plan(ram=GIB+ideal['estimated_peak_ram_bytes'])
        self.assertTrue(smaller['ok'], smaller)
        self.assertLess(smaller['planned_batches'], ideal['planned_batches'])
        blocked = self.plan(ram=GIB)
        self.assertFalse(blocked['ok'])
        self.assertEqual(blocked['reason'], 'ram_floor')
        self.assertEqual(blocked['environment'], {})

    def test_disk_requires_working_sum_and_exclusive_previous_payload_credit(self):
        ideal = self.plan()
        credit = 18*830431+4*4197280+24
        # Only the old main payload may be reclaimed. Free bytes alone are
        # insufficient for the desired next generation, including its work file.
        free = GIB + ideal['disk_required_bytes'] - credit + 1
        credited = self.plan(disk=free, credit=credit)
        self.assertTrue(credited['ok'], credited)
        self.assertEqual(credited['planned_batches'], ideal['planned_batches'])
        uncredited = self.plan(disk=free)
        self.assertTrue(not uncredited['ok'] or uncredited['planned_batches'] < ideal['planned_batches'])
        self.assertGreater(credited['working_disk_bytes'], GIB)
        self.assertFalse(self.plan(disk=GIB, credit=100*GIB)['ok'])

    def test_large_sparse_arena_and_raw_checkpoint_do_not_materialize_in_ram(self):
        m = checkpoint()
        scale = 30000
        for key in ('infosets', 'slots', 'runtime_index_gb', 'runtime_arena_gb',
                    'runtime_store_budget_gb', 'runtime_allocated_index_gb', 'runtime_allocated_arena_gb'):
            m[key] *= scale
        for key in ('rows', 'slots', 'soft_index_rows', 'soft_arena_slots'):
            m['capacity_guard'][key] *= scale
        result = self.plan(m, ram=1400*GIB, disk=2400*GIB, credit=m['infosets']*18+m['slots']*4+24)
        self.assertTrue(result['ok'], result)
        self.assertGreater(result['raw_checkpoint_bytes'], 800*GIB)
        self.assertLess(result['estimated_peak_ram_bytes'], result['raw_checkpoint_bytes']+200*GIB)

    def test_restore_working_copy_and_zstd_reserve_are_separate_from_payload_credit(self):
        m = checkpoint()
        raw = self.plan(m)
        m['_growth_restore_copy_bytes'] = 3*MIB
        compress = self.plan(m, env={'ZOOM8_CHECKPOINT_ZSTD':'1'})
        self.assertTrue(compress['ok'], compress)
        expected = raw['disk_required_bytes'] + 3*MIB + MIB + raw['raw_checkpoint_bytes']//256
        self.assertEqual(compress['disk_required_bytes'], expected)

    def test_overflow_density_observed_process_peak_and_wide_sums_are_accounted(self):
        m = checkpoint()
        baseline = self.plan(m)
        m.update(runtime_allocated_index_gb=.040, snapshot_count=257,
                 _growth_observed_peak_bytes=2*GIB, _growth_fill_bytes=16+16*120)
        measured = self.plan(m)
        self.assertTrue(measured['ok'], measured)
        self.assertGreater(measured['estimated_peak_ram_bytes'], 2*GIB)
        self.assertGreater(measured['index_exception_bytes'], baseline['index_exception_bytes'])
        self.assertGreater(measured['working_disk_bytes'], baseline['working_disk_bytes'])

    def test_reject_bad_inputs_and_never_change_semantic_settings(self):
        bad = checkpoint()
        bad['slots'] += 1
        self.assertFalse(self.plan(bad)['ok'])
        for value in (float('nan'), -1, 0, 'bad'):
            m = checkpoint()
            m['runtime_allocated_arena_gb'] = value
            self.assertFalse(self.plan(m)['ok'])
        env = self.plan(env={'ZOOM8_THREADS':'224', 'ZOOM8_CHECKPOINT_ZSTD':'1'})['environment']
        self.assertLessEqual(set(env), {'ZOOM8_STORE_GB','ZOOM8_INDEX_GB','ZOOM8_ARENA_GB'})


if __name__ == '__main__':
    unittest.main()
