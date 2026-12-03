"""Estimate checkpoint-ticket variation at fixed cards, stacks and action random numbers."""
from collections import defaultdict
import json
import math
from pathlib import Path
import numpy as np
from design import HERE, OUT, STRATA, check, publish, read, sha


def stats(bb_per_hand):
    # Axes deal, seed, field, ticket replica, seat. The random ticket is shared across
    # strategies/opponents for a deal-seat. Average the paired rows before estimating SE.
    clustered=100*bb_per_hand.mean(axis=(1,2,4))
    within=clustered.var(axis=1,ddof=1)
    return dict(per_draw_bb100=clustered.mean(axis=0).tolist(),
        rms_within_deal_sd_single_ticket_bb100=float(math.sqrt(within.mean())),
        estimated_conditional_se_four_tickets_bb100=float(math.sqrt(within.mean()/(4*len(clustered)))),
        total_deal_cluster_se_bb100=float(clustered.mean(axis=1).std(ddof=1)/math.sqrt(len(clustered))),
        rms_within_identical_seat_hand_sd_bb=float(math.sqrt(bb_per_hand.var(axis=3,ddof=1).mean())))


def main(out=OUT):
    f=read(out/"freeze.json")
    phases=["dev"]+(["confirm"] if read(out/"verdict.json")["blind_deals_played"] else [])
    reports={}
    for p in phases:
        scored=read(out/(p+".scores.json"))
        n=scored["deal_clusters"]
        matrices={}
        receipts={}
        for stage in ("early","late"):
            box=np.empty((n,3,3,4,8),dtype=np.int32)
            for j,seed in enumerate(f["seeds"]):
                name=f"bank-{stage}-{seed}"
                raw=out/p/(name+".jsonl")
                digest=sha(raw)
                check(digest==read(Path(str(raw)+".receipt.json"))["raw_sha256"],"raw digest changed")
                receipts[name]=digest
                pairs=set()
                with raw.open("rb") as stream:
                    head=json.loads(next(stream))
                    check(head["arm"]==name and head["deals"]==n and head["replicates"]==4,"raw phase mismatch")
                    for line in stream:
                        row=json.loads(line)
                        if row["type"]=="cluster":
                            key=row["cluster"],row["field"]
                            check(key not in pairs,"duplicate cluster-field")
                            pairs.add(key)
                            box[key[0],j,key[1]]=row["nets"]
                check(len(pairs)==3*n,"incomplete native input")
            matrices[stage]=box
        main_iid=np.array([STRATA[i%4]=="iid" for i in range(n)])
        a,b=(matrices[k][main_iid].astype(float)/200 for k in ("early","late"))
        results={}
        for label,x in (("bank_early",a),("bank_late",b),("bank_gain",b-a)):
            aggregate=stats(x)
            check(abs(np.mean(aggregate["per_draw_bb100"])-scored["results"]["iid"][label]["bb100"])<1e-7,
                  "conditional mean does not reproduce frozen estimator")
            results[label]=dict(pooled=aggregate,by_field={field:stats(x[:,:,k:k+1])
                                                    for k,field in enumerate(f["fields"])})
        reports[p]=dict(iid_deals=int(main_iid.sum()),raw_sha256=receipts,scores_sha256=sha(out/(p+".scores.json")),
                        results=results)
    result=dict(freeze_sha256=sha(out/"freeze.json"),estimation="Using exactly the four already-played independent per-hand ticket replicas, same game/action coins. Conditional SE estimates only ticket sampling at the observed deals; total uncertainty uses independent deal clusters.",phases=reports)
    path=out/"draw-variation.json"
    publish(path,result)
    archived=HERE/"receipts/draw-variation.json"
    if not archived.exists():
        with archived.open("xb") as w:
            w.write(path.read_bytes())
    check(sha(archived)==sha(path),"supplemental archive changed")
    return result


if __name__=="__main__":
    print(json.dumps(main()["phases"]["dev"]["results"]["bank_gain"]["pooled"]))
