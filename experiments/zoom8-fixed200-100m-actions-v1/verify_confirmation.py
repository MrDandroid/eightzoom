"""Independently replay three sealed strategies on the first 32 fresh confirmation deals."""
from collections import Counter

from verify import BASE, HERE, PRIOR, SAMPLE, STAGES, Policy, check, publish, read, replay, sample_buckets, sha
from pathlib import Path
import json


def verify_confirmation():
    selection_path=HERE/"selection.json"
    selection=read(selection_path)
    receipt=read(HERE/"confirmation.json")
    check(sha(selection_path)==receipt["selection_sha256"],"sealed selection differs")
    counts=Counter()
    buckets=None
    labels={"fold":"fold","call":"passive","raise":"raise"}
    streets=("preflop","flop","turn","river")
    checked_cells=Counter()
    for seed in (11,22,33):
        specs=[read(PRIOR/"specs"/f"compact-{t}-{seed}.json") for t in STAGES]
        models=[Policy(p) for p in specs]
        if buckets is None:
            buckets=sample_buckets(selection["deck_seed"],Path(specs[0]["buckets"]))
        ledger=BASE/"confirmation"/f"switch-{seed}.jsonl"
        check(sha(ledger)==receipt["raw_sha256"][ledger.name],"changed confirmation raw ledger")
        with ledger.open("rb") as stream:
            header=json.loads(next(stream))
            check(header["selection_sha256"]==sha(selection_path) and header["deck_seed"]==selection["deck_seed"] and
                  [header["early"],header["late"]]==[p["model_sha256"] for p in specs],"wrong input models or decks")
            for cluster in range(SAMPLE):
                for field,name in enumerate(("categorical_spend_budget","synthetic_stochastic_lag"),start=1):
                    rule=selection["rules"][name]
                    row=json.loads(next(stream))
                    check((row["c"],row["f"])==(cluster,field),"unexpected deal/field ordering")
                    for hero in range(8):
                        edits=[]
                        def switch(state, menu, key, bucket, u, late):
                            early,_=models[0].choose(key,bucket,len(menu),u)
                            group="/".join((streets[state.street],labels[menu[early]["kind"]],labels[menu[late]["kind"]]))
                            if early!=late and group==rule:
                                edits.append(group)
                                return early
                            return late
                        for arm, prefix in enumerate((0,1,1)):
                            edit=switch if arm==2 else None
                            net,rake,_,_=replay(specs[0],buckets,models,selection["deck_seed"],cluster,field,
                                                hero,prefix,4096,edit=edit)
                            check((net,rake)==(row["net"][arm][hero],row["rake"][arm][hero]),
                                  f"independent net/rake mismatch {seed}/{cluster}/{field}/{hero}/{arm}")
                            counts[("pure","pure","selected_switch")[arm]+"_seat_outcomes"]+=1
                        check(len(edits)==row["changed"][hero],"wrong actions selected for replacement")
                        checked_cells[name]+=len(edits)
                        counts["intervention_trajectories_with_action_changed"]+=bool(edits)
    return dict(accepted=True,selection_sha256=sha(selection_path),confirmation_sha256=sha(HERE/"confirmation.json"),
                independent_deal_clusters=SAMPLE,fields=2,training_seeds=3,hero_rotations=8,
                sample_counterfactual_checks=dict(counts),action_substitutions=dict(checked_cells))


if __name__=="__main__":
    result=verify_confirmation()
    publish(HERE/"confirmation-verification.json",result)
    print(json.dumps(result))
