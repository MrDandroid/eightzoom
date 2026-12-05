import copy
import unittest
from pathlib import Path

from prepare import (OUTPUTS, OLD, NEW, read, frozen_model,
                     validate_profile, freeze_deck, schedule)


class PreparationTests(unittest.TestCase):
    def test_seed11_capacity_protocol_has_exactly_one_eligible_job(self):
        from prepare import training_protocol, STAGES
        plan = training_protocol((11,), {"11": schedule(11)}, {"enabled": False})
        self.assertEqual(plan["run_mode"], "seed11_capacity")
        self.assertEqual((plan["seeds"], plan["order"], plan["jobs"]), ([11], ["v7-11"], ["v7-11"]))
        self.assertEqual((plan["threads"], plan["stages"]), (20, STAGES))
        self.assertEqual(plan["runtime_store_gb_by_seed"], {"11": schedule(11)["stores"]})
        self.assertEqual((plan["min_available_ram_gib"], plan["min_free_disk_gib"]), (4, 50))
    def test_one_change_only_and_horizon(self):
        v6 = read(NEW / "jobs/seed-11/config.json")
        v7 = read(OUTPUTS / "v7-full-history-engineering-v1/profiles/seed-11.json")
        validate_profile(v6, v7, 11)
        for section, field in (("sizing","fractions"), ("mixed_depth","rake_cap_bb"),
                               ("schedule","avg_after"), (None,"planned_iterations")):
            altered = copy.deepcopy(v7)
            (altered[section] if section else altered)[field] = 300000000
            with self.assertRaises(ValueError):
                validate_profile(v6, altered, 11)

    def test_actual_models_and_runtime(self):
        for seed in (11,22,33):
            baseline = frozen_model(NEW, seed, 300000000)
            opp = frozen_model(OLD, seed, 150000000)
            self.assertNotEqual(baseline["sha256"], opp["sha256"])
            self.assertEqual(schedule(seed)["stores"][:3], [9.5,9.5,9.3])
        self.assertEqual(schedule(33)["stores"][3:5], [9.0,9.1])

    def test_reject_reused_holdout(self):
        from prepare import read, EQUAL
        old = read(EQUAL / "deck-namespace.json")
        with self.assertRaises(ValueError):
            freeze_deck(old["new_deck"], old["clusters"])
        self.assertEqual(freeze_deck()["shared_initializers"], 0)


if __name__ == "__main__":
    unittest.main()
