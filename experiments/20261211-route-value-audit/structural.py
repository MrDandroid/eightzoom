"""Independently read three existing training-trajectory projections and the physical checkpoint header."""
import json
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
SOURCE = OUT / "20261209-v7-sha-attribution" / "run-98304"
STOCK = OUT / "v7-disk-live-seed11" / "run" / "checkpoint-2571670"

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def audit():
    rows = []
    for seed in (11, 22, 33):
        evidence = read(SOURCE / f"detail-{seed}.json")["counts"]
        native = evidence["full"]["rows"]
        history = evidence["history"]["rows"]
        menu = evidence["history_menu"]["rows"]
        coarse = evidence["no_precise_price"]
        assert native == evidence["new"] == sum(evidence["by_stage"])
        assert native >= menu >= history and evidence["history_menu"]["conflicting_groups"] == 0
        rows.append(dict(seed=seed, native=native, visited=evidence["visits"], by_street=evidence["by_stage"],
                         semantic_history_and_hand_bucket=history, semantic_history_actor_menu_bucket=menu,
                         different_actor_street_or_menu_shapes=menu-history,
                         extra_native_above_same_menu=native-menu,
                         history_group_with_multiple_menu_shapes=evidence["history"]["conflicting_groups"],
                         extra_native_above_coarse= native-coarse,
                         drop_one_coarse_field_from_common_coarse_reference={
                             f: coarse-evidence[key] for f,key in [
                                 ("initial_depth","drop_depth"),("spr","drop_spr"),("price","drop_price")]}))
    totals = {key:sum(x[key] for x in rows) for key in (
        "native","visited","semantic_history_and_hand_bucket","semantic_history_actor_menu_bucket",
        "different_actor_street_or_menu_shapes","extra_native_above_same_menu","history_group_with_multiple_menu_shapes")}
    totals["upper_percent_exact_compatible_on_this_sample"] = 100*totals["extra_native_above_same_menu"]/totals["native"]
    assert totals["native"] == totals["semantic_history_and_hand_bucket"]+totals["different_actor_street_or_menu_shapes"]+totals["extra_native_above_same_menu"]
    marker = read(STOCK / "complete.json")
    f = STOCK / "blueprint.bin"
    with f.open("rb") as fp:
        magic = fp.read(8)
        nr, ns = struct.unpack("<QQ", fp.read(16))
    assert marker["infosets"] == nr and marker["capacity_guard"]["slots"] == ns
    return {"stored_checkpoint":{"iterations":marker["iteration"],"rows":nr,"cells":ns,
               "bytes":f.stat().st_size,"header":magic.hex(),"snapshot_count":marker["snapshot_count"],
               "average_trigger_calls":marker["average_trigger_calls"]},
            "trajectory":"3 disjoint reported seed runs; distinct rows counted within each run. Same visited states across projections.",
            "seeds":rows,"totals":totals,
            "scope":"Coarser group uses full V7 semantic history, street, actor, bucket and ordered menu roles. Exact cost and every amount can only further limit merging of old rows if each physical row is stored once. Upper bound on these samples only. Drop-one fields overlap; do not add them. No policy or terminal utility is inferred."}

if __name__ == "__main__":
    result=audit()
    (HERE/"structural.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result["totals"]))
