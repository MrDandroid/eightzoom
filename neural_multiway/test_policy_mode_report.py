import copy
import unittest
from neural_multiway.policy_mode_report import summarize


def fixture():
    fields = ("deck_domain deal_seed_domain population_seed_domain population_seeds deals_per_cell stack_bb stacks_btn_first_ticks "
              "style_order fees on_menu_opponents teacher_sha256 student_sha256 blueprint_v1_sha256 anchor_sha256 "
              "blueprint_profile_sha256 executable_sha256 engine_source_sha256 opponent_source_sha256 benchmark_source_sha256 "
              "newparams_npc_source_sha256 neural_inference_source_sha256").split()
    inputs = {key:"same" for key in fields}
    baseline = ["random_legal","teacher","student_b","blueprint_v1"]
    inputs.update(phase="dev",network="average",cluster_deals=6,source_order=["audit_recipes"],historical_pools=[],
                  arm_order=baseline+["nn_100_seed11"],
                  checkpoints=[{"arm":"nn_100_seed11","seed":11,"stage_collected_decision_transitions":100,"sha256":"weights"}])
    row = {"source":"audit_recipes","style":"mixed","cluster_indices":[0,1],
           "all_net_ticks_by_arm":[[0,0,0,0,9600]]*2,
           "terminal_outcomes":[{"cluster_index":ci,"deck_index":ci*6+i//8,"position":i%8,"net_ticks_by_arm":[0,0,0,0,200]} for ci in (0,1) for i in range(48)]}
    a = dict(completed=True,ablation="none",inputs=inputs,neural_teacher_fallbacks=0,neural_random_fallbacks=0,
             paired_deck_clusters=[row],overall={},mandatory_original_three_sources={},same_seed_stage_progression=[],throughput={})
    b = copy.deepcopy(a)
    b["inputs"]["network"]="best_response_diagnostic"
    b["inputs"]["arm_order"][-1]="nnbr_100_seed11"
    b["inputs"]["checkpoints"][0]["arm"]="nnbr_100_seed11"
    b["paired_deck_clusters"][0]["all_net_ticks_by_arm"]=[[0]*5 for _ in (0,1)]
    for outcome in b["paired_deck_clusters"][0]["terminal_outcomes"]:
        outcome["net_ticks_by_arm"]=[0]*5
    return a,b


class PolicyModeReportTests(unittest.TestCase):
    def test_exact_paired_mode_difference_and_label(self):
        a,b=fixture()
        result=summarize(a,b)["mandatory_original_three_sources"]["nn_100_seed11"]
        self.assertEqual(result["average_minus_greedy_q_bb100"],100.)
        self.assertEqual(result["lower95"],100.)
        self.assertNotIn("normal_minus_masked_bb100",result)

    def test_artifact_or_pool_changes_rejected(self):
        for field in ("executable_sha256","historical_pools","teacher_sha256","on_menu_opponents"):
            a,b=fixture();b["inputs"][field]="changed"
            with self.assertRaises(ValueError):summarize(a,b)
        a,b=fixture();del b["inputs"]["executable_sha256"]
        with self.assertRaises(ValueError):summarize(a,b)

    def test_wrong_modes_or_checkpoint_weights_rejected(self):
        a,b=fixture();b["inputs"]["network"]="average"
        with self.assertRaises(ValueError):summarize(a,b)
        a,b=fixture();b["inputs"]["checkpoints"][0]["sha256"]="other weights"
        with self.assertRaises(ValueError):summarize(a,b)


if __name__=="__main__":unittest.main()
