"""Percentile bootstrap sensitivity for the two requested sources on the same held-out clusters."""
import hashlib
import json
import numpy as np
from attribution import DATA, ORIGINAL, rows, read

def check_intervals():
    labels = ("rank_price_tree","categorical_spend_budget")
    source = read(ORIGINAL/"confirm-score.json")
    clusters = source["deal_clusters"]
    # Tick gains for all 24 rotations/model seeds per field and independent deal.
    sums = np.zeros((clusters,2),dtype=np.int64)
    for r in rows(DATA/"first-divergence.jsonl"):
        if r["source"] in labels:
            sums[r["cluster"],labels.index(r["source"])] += r["b_ticks"]-r["a_ticks"]
    # Consolidating identical paired vectors (including zero/zero) is exactly
    # equivalent to drawing the underlying clusters with replacement.
    values, counts = np.unique(sums,axis=0,return_counts=True)
    seed = int.from_bytes(hashlib.sha256(b"mixed-v3-turn/paired-retrospective/bootstrap").digest()[:8],"big")
    rng=np.random.default_rng(seed)
    blocks=[]
    for _ in range(100):
        sample=rng.multinomial(clusters,counts/clusters,size=1000) @ values
        blocks.append(np.column_stack((sample,sample[:,1]-sample[:,0]))*(100/(clusters*24*200)))
    boots=np.vstack(blocks)
    result=dict(draws=len(boots),seed=seed,summary="Exploratory paired cluster percentile bootstrap. All 2809 clusters retained; both fields share each draw. Original registered normal intervals remain primary.",
                ci95=dict(zip((*labels,"budget_minus_rank"),np.percentile(boots,[2.5,97.5],axis=0).T.tolist())))
    (DATA/"bootstrap.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8",newline="\n")
    print(result)

if __name__=="__main__":
    check_intervals()
