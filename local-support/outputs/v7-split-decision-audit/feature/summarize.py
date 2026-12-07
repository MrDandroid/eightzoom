"""Present exact group counts and fixed-order increments from the frozen legal streams."""
import json
from math import factorial
from pathlib import Path

here = Path(__file__).resolve().parent
earlier = json.loads((here.parent.parent / "v7-readonly-root-frequency-audit/path-counts.json").read_text())["cells"]
items = {}
for name in ["uniform", "passive", "fixed-uniform", "fixed-passive"]:
    run = json.loads((here / (name + ".json")).read_text(encoding="utf-8-sig"))["result"]
    old = next(x for x in earlier if (x["stacks"]=="fixed200")==run["fixed200"]
               and (x["action_sampling"]=="70pct_check_or_call_else_uniform")==run["passive"])
    assert (run["native_rows"],run["visits"]) == (old["v7"]["distinct"],old["v7"]["visits"])
    total = run["total"]
    counts = {int(k):v for k,v in total["subset_counts"].items()}
    groups = {"stack_depth_spr":1,"gross_eligible_price":2,"current_role_menu":4,"other":8}
    # Since feature groups overlap, averaging all insertion orders assigns their shared contributions.
    shapley = {g:sum((counts[i|b]-counts[i])*factorial(i.bit_count())*factorial(3-i.bit_count())/24
                      for i in range(16) if not i&b) for g,b in groups.items()}
    extra = counts[15]-counts[0]
    assert abs(sum(shapley.values())-extra)<1e-7
    items[name] = dict(deals=run["deals"],visits=run["visits"],semantic_path_bucket=counts[0],
        v7=counts[15],extra=extra,extra_as_share_v7=extra/counts[15],extra_as_share_baseline=extra/counts[0],
        removable_if_only_omitted={g:counts[15]-counts[15^b] for g,b in groups.items()},
        by_street_extra=[r["subset_counts"]["15"]-r["subset_counts"]["0"] for r in run["streets"]],
        observed_split_base_groups=total["split_base_groups"],menu_identity_conflicts=total["multi_role_menu_base_groups"],
        different_count=total["different_arity_base_groups"],same_count_different_roles=total["different_roles_with_constant_arity_groups"],
        attribution_averaged_over_all_orders=shapley)
(here / "summary.json").write_text(json.dumps(dict(
    scope="Independent non-training legal-path controls. Four original streams reproduced by matching deal count, visits and current native row counts. Fields changing current raw wager amounts can be abstracted by V7; same role never means identical exact game.",
    street_order=["preflop","flop","turn","river"],cells=items),indent=2)+"\n",encoding="utf-8")
