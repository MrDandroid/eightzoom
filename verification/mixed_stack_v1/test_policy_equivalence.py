import struct
import unittest

from . import policy_equivalence as eq


def pack(rows, slots):
    return (
        struct.pack("<8sQQ", b"PLBP4\0\0\0", len(rows), len(slots))
        + b"".join(struct.pack("<QQBB", *row) for row in rows)
        + struct.pack(f"<{len(slots)}i", *slots)
    )


def snapshot(used, slots):
    return (
        struct.pack("<8sQ", b"PLSA1\0\0\0", len(used))
        + struct.pack(f"<{len(used)}Q", *used)
        + struct.pack("<Q", len(slots))
        + struct.pack(f"<{len(slots)}H", *slots)
    )


class EquivalenceTest(unittest.TestCase):
    rows = [(111, 0, 2, 1), (222, 5, 2, 0)]
    slots = [250000, 750000, 0, 0, -10, 0, 1000000]

    def check(self, rows, slots):
        left = eq.Policy(pack(self.rows, self.slots))
        right = eq.Policy(pack(rows, slots))
        return eq.compare(left, right)

    def test_permuted_index_is_identical_on_every_key_and_unindexed_slot(self):
        checked = self.check(self.rows[::-1], self.slots)
        self.assertTrue(checked["equivalent"])
        self.assertEqual(checked["changed_index_positions"], 2)
        self.assertEqual(checked["compared_rows"], 2)
        self.assertEqual(checked["unindexed_slots"], [1, 1])
        self.assertEqual(checked["canonical_sha256"][0], checked["canonical_sha256"][1])

    def test_weight_phi_and_unindexed_errors_are_separate(self):
        for off, field in [(0, "weight_mismatch_rows"), (2, "phi_mismatch_rows")]:
            changed = self.slots.copy()
            changed[off] += 1
            result = self.check(self.rows, changed)
            self.assertFalse(result["equivalent"])
            self.assertEqual(result[field], 1)
        changed = self.slots.copy()
        changed[4] += 1
        self.assertFalse(self.check(self.rows, changed)["unindexed_payload_equal"])

    def test_weights_and_normalized_actions_can_differ_independently(self):
        slots = self.slots.copy()
        slots[:2] = [1, 3]
        result = self.check(self.rows, slots)
        self.assertEqual(result["weight_mismatch_rows"], 1)
        self.assertEqual(result["probability_mismatch_rows"], 0)

    def test_duplicate_bad_shape_and_overlap_fail_closed(self):
        for rows in [[self.rows[0], self.rows[0]], [(7, 0, 0, 0)],
                     [(7, 0, 2, 2)], [(7, 6, 2, 0)],
                     [(7, 0, 3, 1), (8, 5, 2, 0)]]:
            with self.assertRaises(ValueError):
                self.check(rows, self.slots)

    def test_exact_export_of_phi_and_snapshot_also_checks_input_holes(self):
        src = eq.Policy(pack(self.rows, [-17, 31, 1, 3, -10, 19, -22]))
        sums = eq.Snapshot(snapshot([7], [0, 0, 0, 0, 0, 0, 255]))
        actual = eq.Policy(pack(self.rows[::-1], self.slots))
        checked = eq.verify_average(src, sums, actual)
        self.assertTrue(checked["accepted"])
        self.assertEqual((checked["phi_nonempty"], checked["snapshot_nonempty"]), (1, 1))
        damaged = self.slots.copy()
        damaged[6] = 1
        self.assertFalse(eq.verify_average(src, sums, eq.Policy(pack(self.rows, damaged)))["accepted"])

    def test_uniform_empty_marker_and_truncated_snapshot(self):
        src = eq.Policy(pack(self.rows, [7, 12, 0, 0, -10, 19, 27]))
        sums = eq.Snapshot(snapshot([], []))
        actual = eq.Policy(pack(self.rows, [0, 0, 0, 0, -10, 0, 0]))
        result = eq.verify_average(src, sums, actual)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["empty"], 2)
        with self.assertRaises(ValueError):
            eq.Snapshot(snapshot([8], [0] * 7))
