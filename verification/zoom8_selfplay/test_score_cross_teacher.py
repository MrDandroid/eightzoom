"""Small synthetic records only: no model files or simulations."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from .score_cross_teacher import DIAGNOSTICS, mix, score_cross
from .test_score_teacher import fixture

COMMON = "E:/run/seed-11/policy-50000.bin"
LATE = "E:/run/seed-11/policy-100000.bin"
SECOND = "E:/run/seed-22/policy-50000.bin"
SECOND_LATE = "E:/run/seed-22/policy-100000.bin"
THIRD = "E:/run/seed-33/policy-50000.bin"
THIRD_LATE = "E:/run/seed-33/policy-100000.bin"


def datasets(models=(COMMON,LATE),bound=True):
    bridge = fixture(COMMON)
    protocol = bridge[0]
    protocol["configuration"]["sizing"] = {"fractions":[[1,2],[1,1]]}
    protocol["configuration"]["bucket_hashes"] = protocol["bucket_hashes"]
    for row in bridge:
        if row["type"] == "cluster":
            row["deck_seed"] = mix(protocol["deck_seed"] ^ mix(row["cluster"]))
            for delta in row["diagnostic_delta_by_arm"]:
                delta.update({key:[0]*4 for key in ("matched","missing","shape_mismatch","empty_weights")})
        elif row["type"] == "arm_summary":
            row["diagnostics"]["counts"].update({key:[0]*4 for key in ("matched","missing","shape_mismatch","empty_weights")})
    p = {"type":"protocol","version":"zoom8-independent-synthetic-v1","models":list(models),
         "deck_seed":123,"clusters_per_field":2,"hero_rotations":8,"original_bb_ticks":200,
         "fields":3,"configuration":copy.deepcopy(protocol["configuration"])}
    if bound:
        p["model_sha256"] = {model:"a"*64 for model in models}
    native = [p]
    for arm in list(models)+["uniform","fold_free_check"]:
        total = {key:[0]*4 for key in DIAGNOSTICS}
        for r in bridge:
            if r["type"] != "cluster":
                continue
            index = protocol["arms"].index(arm) if arm in protocol["arms"] else 3
            ticks = r["returns_ticks_by_arm"][index].copy()
            if arm not in ("uniform","fold_free_check"):
                offset = (200 if "100000" in arm else 0) + (400 if "seed-22" in arm else 800 if "seed-33" in arm else 0)
                if "/average-" in arm:
                    offset += 1000 + (400 if "100000" in arm else 0)
                if "/average-dense-" in arm:
                    offset += 600
                ticks = [v+offset for v in ticks]
            delta = r["diagnostic_delta_by_arm"][index]
            row = {"type":"cluster","arm":arm,"cluster":r["cluster"],"field":r["field"],
                "complete_hands":8,"returns_ticks":ticks,"rake_ticks":[0]*8,"illegal_count":0,"conservation_failures":0}
            for key,target in DIAGNOSTICS.items():
                row[key] = delta[target].copy()
                total[key] = [a+b for a,b in zip(total[key],row[key])]
            native.append(row)
        native.append({"type":"summary","arm":arm,"complete_hands":48,"total_rake_ticks":0,
                       "illegal_count":0,"conservation_failures":0,**total})
        if bound and arm in models:
            native.append({"type":"model_integrity","arm":arm,"sha256":"a"*64,"unchanged_after_evaluation":True})
    return bridge,native


class CrossTeacherTests(unittest.TestCase):
    def run_score(self, bridge, *native, allow=False):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for i,records in enumerate((bridge,)+native):
                path = Path(directory)/f"{i}.jsonl"
                path.write_text("".join(json.dumps(r)+"\n" for r in records),encoding="utf-8")
                paths.append(path)
            return score_cross(paths[0],paths[1:],allow)

    def test_full_pairing_hashes_and_early_late(self):
        bridge,native = datasets()
        result = self.run_score(bridge,native)
        self.assertEqual(result["status"],"hash_bound_paired_evaluation")
        self.assertEqual(result["paired_validation"]["matched_common_arm_cluster_rows"],18)
        self.assertEqual(result["early_late"][0]["overall"]["ci95"],[100,100])
        self.assertEqual(result["native_minus_teacher"][COMMON.casefold()]["overall"]["net_bb100"],-50)

    def test_equal_seed_mixture_keeps_two_decks_and_uses_marginal_tails(self):
        bridge,native = datasets()
        _,second = datasets((SECOND,SECOND_LATE))
        _,third = datasets((THIRD,THIRD_LATE))
        result = self.run_score(bridge,native,second,third)
        name = "equal_seed_mixture:policy-50000"
        interval = result["native_minus_teacher"][name]["overall"]
        self.assertEqual(interval["independent_deal_clusters"],2)
        self.assertEqual(interval["net_bb100"],150)
        self.assertEqual(result["seed_mixtures"][name]["weights"],[1/3]*3)
        self.assertEqual(result["policies"][name]["tails"]["hands"],144)
        self.assertEqual(result["policies"][name]["tails"]["min_bb"],0)
        self.assertEqual(result["early_late"][-1]["overall"]["ci95"],[100,100])

    def test_unbound_requires_explicit_development_flag(self):
        bridge,native = datasets(bound=False)
        with self.assertRaisesRegex(ValueError,"hash binding missing"):
            self.run_score(bridge,native)
        result = self.run_score(bridge,native,allow=True)
        self.assertEqual(result["status"],"unbound_development_only")
        self.assertEqual(len(result["unbound_native_models"]),2)

    def test_policy_and_average_modes_never_share_mixtures_or_early_late(self):
        first = (COMMON,LATE,COMMON.replace("policy-","average-"),LATE.replace("policy-","average-"))
        second = (SECOND,SECOND_LATE,SECOND.replace("policy-","average-"),SECOND_LATE.replace("policy-","average-"))
        bridge,native = datasets(first)
        _,other = datasets(second)
        result = self.run_score(bridge,native,other)
        self.assertEqual(set(result["seed_mixtures"]),{
            f"equal_seed_mixture:{mode}-{iteration}" for mode in ("policy","average") for iteration in (50000,100000)})
        for name,mixture in result["seed_mixtures"].items():
            mode = name.split(":")[1].split("-")[0]
            self.assertEqual(len(mixture["members"]),2)
            self.assertTrue(all(f"/{mode}-" in arm for arm in mixture["members"]))
            self.assertEqual(result["policies"][name]["overall"]["independent_deal_clusters"],2)
        contrasts = result["early_late"]
        self.assertEqual(len(contrasts),6)  # two seeds x two modes plus two mixture contrasts
        for contrast in contrasts:
            mode = "average" if "average-" in contrast["left"] else "policy"
            self.assertIn(f"{mode}-",contrast["right"])
            self.assertEqual(contrast["overall"]["ci95"],[300,300] if mode == "average" else [100,100])
        self.assertIn("do not prove",result["mode_label_scope"])
        self.assertEqual(result["available_training_seeds_by_checkpoint"]["50000"],[11,22])
        self.assertEqual(result["available_training_seeds_by_checkpoint"]["average-50000"],[11,22])

    def test_hash_or_integrity_mismatch_never_bypassed(self):
        bridge,native = datasets()
        native[0]["model_sha256"][COMMON] = "b"*64
        with self.assertRaisesRegex(ValueError,"model hash differs"):
            self.run_score(bridge,native,allow=True)
        bridge,native = datasets()
        next(r for r in native if r["type"] == "model_integrity")["unchanged_after_evaluation"] = False
        with self.assertRaisesRegex(ValueError,"model changed"):
            self.run_score(bridge,native,allow=True)

    def test_density_modes_predefined_contrasts_and_original_average_are_isolated(self):
        models = [COMMON]
        for seed in (11,22,33):
            for mode in ("average-base","average-dense","average"):
                for iteration in (50000,200000):
                    folder = "base" if mode == "average-base" else "dense" if mode == "average-dense" else "original"
                    models.append(f"E:/root/averaging-density-v1/{folder}/seed-{seed}/{mode}-{iteration}.bin")
        bridge,native = datasets(tuple(models))
        result = self.run_score(bridge,native)
        contrasts = result["averaging_density_comparisons"]
        self.assertEqual(len(contrasts),8)  # three per-seed + one equal-seed mixture at each checkpoint
        self.assertEqual(result["averaging_density_unmatched_seed_groups"],[])
        for contrast in contrasts:
            self.assertIn("average-dense-",contrast["left"])
            self.assertIn("average-base-",contrast["right"])
            self.assertEqual(contrast["overall"]["ci95"],[300,300])
            self.assertEqual(contrast["overall"]["independent_deal_clusters"],2)
            self.assertEqual(len(contrast["by_source"]),3)
            self.assertEqual(len(contrast["by_position"]),8)
            self.assertEqual(contrast["tails"]["lower10_cvar_difference_bb"],3)
            self.assertIn("approx_mde80_bb100_at_current_n",contrast["power_estimate"])
        for name,mixture in result["seed_mixtures"].items():
            mode = name.split(":")[1].rsplit("-",1)[0]
            self.assertEqual(len(mixture["members"]),3)
            self.assertTrue(all(f"/{mode}-" in arm for arm in mixture["members"]))
        self.assertEqual(len(result["early_late"]),12)  # 3 separate modes x (3 seeds + mixture)

    def test_density_mixture_requires_exactly_identical_seed_members(self):
        models = [COMMON]
        for mode,seeds in (("average-base",(11,22)),("average-dense",(11,33))):
            models.extend(f"E:/root/seed-{seed}/{mode}-50000.bin" for seed in seeds)
        bridge,native = datasets(tuple(models))
        result = self.run_score(bridge,native)
        contrasts = result["averaging_density_comparisons"]
        self.assertEqual(len(contrasts),1)
        self.assertEqual(contrasts[0]["name"],"seed-11:average-dense-50000 minus average-base-50000")
        self.assertEqual(result["averaging_density_unmatched_seed_groups"][0]["base_seeds"],[11,22])
        self.assertEqual(result["averaging_density_unmatched_seed_groups"][0]["dense_seeds"],[11,33])

    def test_shared_baseline_diagnostic_and_rake_conflicts_rejected(self):
        for key in ("rake_ticks","matched_by_street"):
            bridge,native = datasets()
            row = next(r for r in native if r["type"] == "cluster" and r["arm"] == "uniform")
            row[key][0] += 1
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,"mismatch"):
                self.run_score(bridge,native)

    def test_protocol_mismatch_and_absent_common_model_rejected(self):
        bridge,native = datasets()
        native[0]["deck_seed"] += 1
        with self.assertRaisesRegex(ValueError,"cross protocol mismatch"):
            self.run_score(bridge,native)
        bridge,native = datasets((LATE,))
        with self.assertRaisesRegex(ValueError,"need common real model"):
            self.run_score(bridge,native)

    def test_price_versions_must_match_even_if_the_sample_actions_agree(self):
        bridge,native = datasets()
        native[0]["opponent_price"] = "payable-call-eligible-gross-v2"
        with self.assertRaisesRegex(ValueError,"opponent price"):
            self.run_score(bridge,native)
        bridge[0]["opponent_price"] = native[0]["opponent_price"]
        self.run_score(bridge,native)

    def test_native_summary_must_reconcile(self):
        bridge,native = datasets()
        next(r for r in native if r["type"] == "summary")["total_rake_ticks"] = 1
        with self.assertRaisesRegex(ValueError,"native rake summary mismatch"):
            self.run_score(bridge,native)


if __name__ == "__main__":
    unittest.main()
