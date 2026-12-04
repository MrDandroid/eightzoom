"""Independent fixed-200BB rank intervention cross-check using Python's standard library."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRIAL = HERE.parent
PROTOCOL = TRIAL / "protocol.json"
LOCK = "2cb3051dd14a27c35f80082b8ecbc6d50facbe2ab7227f1cf5eb42acdf028c48"
SEEDS = (11,22,33)
LABELS = ("first_optional_shove", "postflop_unsupported")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def need(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path,obj):
    with path.open("x",encoding="utf8") as stream:
        json.dump(obj,stream,indent=2,allow_nan=False)
        stream.write("\n")


def interval(values):
    avg = statistics.fmean(values)
    se = statistics.stdev(values) / math.sqrt(len(values))
    return {"mean":avg, "ci95":[avg-1.96*se,avg+1.96*se]}


def check_gate(old, candidate):
    contrast = interval([b-.5*a for a,b in zip(old,candidate,strict=True)])
    lo,hi = contrast["ci95"]
    result = "PASS" if interval(old)["ci95"][0]>0 and hi<0 else "FAIL" if lo>0 else "INCONCLUSIVE"
    return {"verdict":result, "new_minus_half_old":contrast,
            "new_minus_old":interval([b-a for a,b in zip(old,candidate,strict=True)])}


def vector(vec, low, high, name):
    need(isinstance(vec,list) and len(vec)==8 and
         all(type(v) is int and low<=v<=high for v in vec),f"bad {name}")


def cluster_effects(row):
    net,rake = row["net"],row["rake"]
    vector(net,-40000,280000,"baseline net")
    vector(rake,0,2000,"baseline rake")
    deltas, reached, actions = [], [], []
    for k in ("rank_arms","rank_rakes","rank_changed"):
        need(len(row[k])==2,"two counterfactuals required")
    for mode,(alt,alt_rake,changes) in enumerate(zip(row["rank_arms"],row["rank_rakes"],row["rank_changed"])):
        vector(alt,-40000,280000,"alternative net")
        vector(alt_rake,0,2000,"alternative rake")
        vector(changes,0,1 if mode==0 else 4096,"changed count")
        for i,total in enumerate(changes):
            if total==0:
                need((alt[i],alt_rake[i])==(net[i],rake[i]),"unchanged path has different terminal payoff/rake")
        deltas.append(sum(alt)-sum(net))
        reached.append(sum(c>0 for c in changes))
        actions.append(sum(changes))
    return tuple(deltas),tuple(reached),tuple(actions),sum(net)


def arm_scores(path,n,deck):
    rows = [None] * n
    receipt = read(Path(str(path)+".receipt.json"))
    need(sha(path)==receipt["raw_sha256"],"native raw hash mismatch")
    binding = read(receipt["arguments"][0])
    need(binding["protocol_sha256"]==LOCK and binding["arm"]==path.stem,"wrong arm receipt")
    with path.open("rb") as stream:
        head = json.loads(next(stream))
        need(head.get("deck_seed")==deck and head.get("type")=="header" and head["arm"]==path.stem and
             head["stage"]==1000000 and head["clusters"]==n and head["model_sha256"]==binding["model_sha256"] and
             head["protocol_sha256"]==LOCK,"wrong deck, stage or model")
        last_type = None
        for line in stream:
            item = json.loads(line)
            last_type = item["type"]
            if last_type!="cluster" or item["field"]!=0:
                continue
            c = item["cluster"]
            need(type(c) is int and 0<=c<n and rows[c] is None,"missing/duplicate rank cluster")
            rows[c] = cluster_effects(item)
            need(all(count==int(flag) for count,flag in zip(item["rank_changed"][0],item["optional_shove"],strict=True)),
                 "first optional shove coverage incomplete")
        need(last_type=="summary" and item["complete_hands"]==n*24 and item["intervention_hands"]==n*16 and
             item["illegal"]==item["settlement_errors"]==0 and all(x is not None for x in rows),
             "truncated or failed rank file")
    return rows


def summarize(raw):
    need(sha(PROTOCOL)==LOCK,"sealed protocol changed")
    e = read(PROTOCOL)["evaluation"]
    n = e["clusters"]
    returns, result, hashes = {}, {}, {}
    for version in ("old","new"):
        paths = [raw/f"{version}-1000000-{s}.jsonl" for s in SEEDS]
        books = [arm_scores(path,n,e["deck_seed"]) for path in paths]
        hashes.update({path.name:sha(path) for path in paths})
        version_stats = {}
        for mode,label in enumerate(LABELS):
            # Each cluster contributes one paired observation regardless of all seat and seed outcomes.
            gains = [sum(book[c][0][mode] for book in books)/(len(books)*8*2) for c in range(n)]
            hands = [sum(book[c][1][mode] for book in books) for c in range(n)]
            actions = sum(book[c][2][mode] for book in books for c in range(n))
            version_stats[label] = {"delta_bb100":interval(gains),
                "changed_hands":sum(hands),"changed_actions":actions,
                "changed_hands_per100":interval([100*x/24 for x in hands]),
                "per_seed":{str(s):interval([row[0][mode]/16 for row in book]) for s,book in zip(SEEDS,books)}}
            if mode==0:
                returns[version] = gains
        version_stats["baseline_bb100"] = interval([sum(book[c][3] for book in books)/48 for c in range(n)])
        result[version] = version_stats
    return {"protocol_sha256":LOCK,"clusters":n,"hero_hands_per_version":n*24,
            "raw_sha256":hashes,"versions":result,"shove_gate":check_gate(returns["old"],returns["new"])}


def verify_main(independent,main):
    def eq(x,y):
        need(math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-9),"primary and independent scorers differ")
    def measure(ind,official):
        eq(ind["mean"],official["point"])
        for a,b in zip(ind["ci95"],official["ci95"],strict=True):
            eq(a,b)
    for version,arms in independent["versions"].items():
        for name in LABELS:
            mine = arms[name]
            theirs = main["rank_interventions"][version][name]
            measure(mine["delta_bb100"],theirs["bb100"])
            measure(mine["changed_hands_per100"],theirs["hands_per100"])
            need(mine["changed_hands"]==theirs["affected_hands"],"change counts differ")
            for seed,score in mine["per_seed"].items():
                measure(score,theirs["by_seed"][seed])
    measure(independent["shove_gate"]["new_minus_half_old"],main["rank_salvage_minus_half_old"])
    measure(independent["shove_gate"]["new_minus_old"],main["rank_salvage_change"])
    need(independent["shove_gate"]["verdict"]==main["gates"]["first_optional_shove"],"gate differs")
    need(all(main["raw_sha256"].get(k)==v for k,v in independent["raw_sha256"].items()),"raw identity differs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--compare",type=Path)
    args = parser.parse_args()
    result = summarize(args.raw)
    if args.compare:
        verify_main(result,read(args.compare))
        result["score_comparison_sha256"] = sha(args.compare)
    write(args.output,result)
