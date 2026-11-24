"""Tiny deterministic fixtures; no models, training or poker simulation."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from .score_teacher import Moments, critical95, score


def fixture(model=None):
    arms = ["teacher", "uniform", "fold_free_check"] + ([model] if model else [])
    fields = ["rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag"]
    rows = [{"type":"protocol", "version":"zoom8-mccfr-teacher-paired-v1",
             "hero_rotations":8,"original_bb_ticks":200,"clusters_per_field":2,
             "fields":fields,"arms":arms,"models":[{"path":model,"sha256":"a"*64}] if model else [],
             "deck_seed":123,"configuration":{"game":{"bb":200}},"bucket_hashes":{"flop":"b"}}]
    delta = {"decisions":[8,0,0,0],"parity_checks":8}
    sums = [[0.0]*len(arms) for _ in fields]
    for cluster in range(2):
        for field,name in enumerate(fields):
            ticks = [[cluster*400]*8,[(cluster*400)-200]*8,[0]*8]
            if model:
                ticks.append([cluster*200]*8)
            means = [sum(v)/1600 for v in ticks]
            for a,value in enumerate(means):
                sums[field][a] += value
            rows.append({"type":"cluster","cluster":cluster,"field_id":field,"field":name,
                "deck_seed":str(100+cluster),"returns_ticks_by_arm":ticks,
                "rake_ticks_by_arm":[[0]*8 for _ in arms],
                "hero_reached_street_mask_by_arm":[[1]*8 for _ in arms],
                "decisions_per_hand_by_arm":[[8]*8 for _ in arms],
                "diagnostic_delta_by_arm":[copy.deepcopy(delta) for _ in arms],
                "cluster_mean_bb_by_arm":means,"illegal_count":0,"conservation_failures":0,"state_parity_failures":0})
    for arm in arms:
        rows.append({"type":"arm_summary","arm":arm,"diagnostics":{
            "counts":{"decisions":[48,0,0,0],"parity_checks":48},"latency_ns":{"count":48,"p50":1}}})
    coefficients = [2,2,0] + ([1] if model else [])
    covariance = [[a*b/2 for b in coefficients] for a in coefficients]
    for f,name in enumerate(fields):
        rows.append({"type":"field_summary","field":name,"complete_clusters":2,
                     "cluster_covariance_bb2":covariance,
                     "cluster_mean_bb_sum_by_arm":sums[f]})
    rows.append({"type":"pooled_summary","complete_joint_clusters":2,
                 "cluster_covariance_bb2":covariance,
                 "cluster_mean_bb_sum_by_arm":[sum(s[a] for s in sums)/3 for a in range(len(arms))]})
    rows.append({"type":"complete","complete_clusters_by_field":[2]*3,"planned_clusters_per_field":2,
                 "deadline_reached":False,"elapsed_seconds":0.01,"illegal_count":0,
                 "conservation_failures":0,"state_parity_failures":0})
    return rows


class TeacherScoreTests(unittest.TestCase):
    def run_score(self, *inputs):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for i,rows in enumerate(inputs):
                path = Path(directory)/f"{i}.jsonl"
                path.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")
                paths.append(path)
            return score(paths)

    def test_complete_deck_is_the_sampling_unit_and_difference_is_paired(self):
        result = self.run_score(fixture())
        teacher = result["policies"]["teacher"]["overall"]
        self.assertEqual(teacher["independent_deal_clusters"],2)
        self.assertEqual(teacher["net_bb100"],100)
        self.assertEqual(teacher["se_bb100"],100)
        self.assertAlmostEqual(teacher["ci95"][1],1370.6205)
        paired = next(x for x in result["paired_comparisons"] if (x["left"],x["right"]) == ("teacher","uniform"))
        self.assertEqual(paired["overall"]["ci95"],[100,100])
        self.assertEqual(result["hands_per_arm"],48)

    def test_merge_new_model_deduplicates_baselines_without_extra_samples(self):
        result = self.run_score(fixture("model-a"),fixture("model-b"))
        self.assertEqual(result["duplicate_arm_cluster_rows_verified"],18)
        self.assertEqual(len(result["policies"]),5)
        self.assertEqual(result["policies"]["teacher"]["overall"]["independent_deal_clusters"],2)
        self.assertEqual(result["policies"]["teacher"]["tails"]["hands"],48)

    def test_conflicting_duplicate_baseline_rejected(self):
        changed = fixture("model-b")
        changed[1]["returns_ticks_by_arm"][0][0] += 200
        changed[1]["cluster_mean_bb_by_arm"][0] += 0.125
        with self.assertRaisesRegex(ValueError,"duplicate arm cluster differs"):
            self.run_score(fixture("model-a"),changed)

    def test_changed_protocol_or_deck_rejected(self):
        changed = fixture()
        changed[0]["deck_seed"] += 1
        with self.assertRaisesRegex(ValueError,"protocol mismatch"):
            self.run_score(fixture(),changed)
        changed = fixture()
        changed[2]["deck_seed"] = "different"
        with self.assertRaisesRegex(ValueError,"full-deck seed mismatch"):
            self.run_score(changed)

    def test_partial_and_inconsistent_summary_rejected(self):
        changed = fixture()
        del changed[1]
        with self.assertRaisesRegex(ValueError,"incomplete common clusters"):
            self.run_score(changed)
        changed = fixture()
        changed[-1]["illegal_count"] = 1
        with self.assertRaisesRegex(ValueError,"complete illegal_count mismatch"):
            self.run_score(changed)

    def test_condition_mask_means_hero_decision_and_tail_fraction_is_exact(self):
        rows = fixture()
        rows[1]["hero_reached_street_mask_by_arm"][0][0] = 0
        result = self.run_score(rows)
        teacher = result["policies"]["teacher"]
        self.assertEqual(teacher["conditional_street_reach"]["overall"]["preflop"]["hands"],47)
        self.assertEqual(teacher["conditional_street_reach"]["overall"]["flop"]["conditional_net_bb100"],None)
        self.assertEqual(teacher["tails"]["lower10_cvar_bb"],0)

    def test_one_cluster_has_no_interval(self):
        moments = Moments()
        moments.add(3)
        self.assertIsNone(moments.result()["ci95"])
        self.assertAlmostEqual(critical95(11),2.200985)
        self.assertAlmostEqual(critical95(100000),1.959964,places=4)

    def test_reported_covariance_is_independently_verified(self):
        changed = fixture()
        changed[-2]["cluster_covariance_bb2"][0][0] = 123
        with self.assertRaisesRegex(ValueError,"summary covariance mismatch"):
            self.run_score(changed)


if __name__ == "__main__":
    unittest.main()
