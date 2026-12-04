"""Describe the frozen selected changes on discovery deals using the original event log."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from score import ACTIONS, FIELDS, FROZEN_SHA, GENERATED, HERE, SEEDS, STREETS, digest, require


SOURCES = ("learned", "empty_uniform", "missing_uniform")


def selected_groups(score):
    selected = {}
    for name, field in score["fields"].items():
        forward = field["forward"]["street_transition"]
        reverse = field["reverse"]["street_transition"]
        eligible = [(row["bb100"] + reverse[key]["bb100"], key) for key,row in forward.items()
                    if min(row["changes"], reverse[key]["changes"]) >= 100
                    and max(row["bb100"], reverse[key]["bb100"]) < 0]
        selected[name] = min(eligible)[1] if eligible else None
    return selected


def stats(count, ticks, hands):
    return dict(changes=count, delta_ticks=ticks, changes_per_100=100*count/hands,
                contribution_bb100=ticks*.5/hands)


def explain(directory):
    plan = HERE/"protocol.json"
    result_file = HERE/"result.json"
    receipt = directory/"judge-complete.json"
    require(digest(plan) == FROZEN_SHA, "protocol changed")
    result = json.loads(result_file.read_bytes())
    require(result["protocol_sha256"] == FROZEN_SHA and digest(receipt) == result["judge_receipt_sha256"],
            "original attribution result changed")
    selected = selected_groups(result)
    selection_file = HERE / "selection.json"
    require(json.loads(selection_file.read_bytes())["rules"] == selected, "frozen selection differs")
    n = result["clusters"]
    receipt_json = json.loads(receipt.read_bytes())
    out = {f:{} for f in selected}
    for direction, folder, hashes in [("forward","raw","raw_sha256"),("reverse","raw-reverse","reverse_raw_sha256")]:
        cells = defaultdict(lambda:[0,0])
        for seed in SEEDS:
            file = directory/folder/f"seed-{seed}.jsonl"
            require(digest(file) == receipt_json[hashes][file.stem], "source ledger changed")
            with file.open("rb") as stream:
                for record in map(json.loads,stream):
                    if record["type"] != "cluster":
                        continue
                    field = FIELDS[record["field"]]
                    for event in record["events"]:
                        street = STREETS[event["street"]]
                        corr = f'{street}/{ACTIONS[event["old"]]}/{ACTIONS[event["new"]]}'
                        if selected[field] != corr:
                            continue
                        key = (field, seed, event["raises"], event["facing"], SOURCES[event["old_src"]],
                               SOURCES[event["new_src"]], event["old"], event["new"])
                        summary = cells[key]
                        summary[0] += 1
                        summary[1] += event["delta"]
        for field in selected:
            hand_count = n*len(SEEDS)*8
            sources, raises, moves = (defaultdict(lambda:[0,0]) for _ in range(3))
            details = []
            for (f,seed,count_raises,facing,before,after,old,new),(count,ticks) in sorted(cells.items()):
                if f != field:
                    continue
                for group,key in [(sources,before+"/"+after), (raises,str(count_raises)),
                                  (moves,old+"/"+new)]:
                    row = group[key]
                    row[0] += count
                    row[1] += ticks
                details.append(dict(seed=seed, prior_voluntary_raises=count_raises,
                                    facing_one_voluntary_raise=facing and count_raises==1,
                                    early_source=before,late_source=after,early_action=old,late_action=new,
                                    **stats(count,ticks,n*8)))
            def pooled(rows):
                return {key:stats(count,ticks,hand_count) for key,(count,ticks) in sorted(rows.items())}
            total = stats(sum(v[0] for v in sources.values()),sum(v[1] for v in sources.values()),hand_count)
            if selected[field]:
                official = result["fields"][field][direction]["street_transition"][selected[field]]
                require(total["changes"] == official["changes"] and
                        abs(total["contribution_bb100"] - official["bb100"]) < 1e-9, "selected cell mismatch")
            out[field][direction] = dict(selected_cell=selected[field], total=total, sources=pooled(sources),
                                         prior_voluntary_raises=pooled(raises), actions=pooled(moves), by_seed_joint=details)
    return dict(protocol_sha256=FROZEN_SHA,result_sha256=digest(result_file), receipt_sha256=digest(receipt),
                selection_sha256=digest(selection_file),
                selected=selected, fields=out,
                interpretation="Descriptive partitions of the locked discovery cells. Each pooled denominator uses all 8 seats, 3 seeds and all deal clusters for this field. Joint seed rows use only that seed's scheduled hands. The live straddle is posted in Hand::deal without incrementing n_raises. Hand::apply increments for a legal voluntary raise-to. Effects are conditional on ordered policy switches. Lookup status is only an observed grouping.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=GENERATED/HERE.name)
    p.add_argument("--output",type=Path,default=HERE/"selected-context.json")
    args=p.parse_args()
    rows=explain(args.data)
    with args.output.open("x",encoding="utf-8",newline="\n") as file:
        json.dump(rows,file,allow_nan=False,separators=(",",":"))
        file.write("\n")
