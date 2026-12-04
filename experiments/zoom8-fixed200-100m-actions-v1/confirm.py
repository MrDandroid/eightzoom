"""Test one sealed action replacement per synthetic field using fresh deck clusters."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from build import OLD, PINS

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
GEN = EXP / "generated"
BUILD = GEN / "zoom8-fixed200-100m-confirm-build"
OUT = GEN / HERE.name / "confirmation"
ORIGINAL = GEN / "zoom8-fixed200-100m-validation-v1"
SEEDS = (11, 22, 33)
FIELDS = ("categorical_spend_budget", "synthetic_stochastic_lag")
RULES = HERE / "protocol.json"
SELECTED = HERE / "selection.json"
FROZEN = "e1f23b205dca4ad348ae3909bb94246342f9c8ab41e009a145fb80aec545bf6b"
sys.path.insert(0, str(EXP / "zoom8-mixed-holdout-v1"))
from protocol import check, publish, read, sha
from run import execute


def choose():
    check(sha(RULES) == FROZEN, "protocol changed")
    design = read(RULES)["confirmation"]
    source = HERE / "result.json"
    diagnostic = read(source)
    rules = {}
    for field in FIELDS:
        directions = diagnostic["fields"][field]
        a, b = (directions[d]["street_transition"] for d in ("forward", "reverse"))
        eligible = [(0.5*(row["bb100"] + b[key]["bb100"]), key) for key, row in a.items()
                    if min(row["changes"], b[key]["changes"]) >= 100 and max(row["bb100"], b[key]["bb100"]) < 0]
        rules[field] = min(eligible)[1] if eligible else None
    publish(SELECTED, dict(protocol_sha256=FROZEN, discovery_sha256=sha(source), rules=rules,
                           clusters=design["clusters"], deck_seed=design["deck_seed"]))
    return read(SELECTED)


def replace_once(text, before, after):
    check(text.count(before) == 1, "archived code binding failed")
    return text.replace(before, after)


def build():
    src = BUILD / "src"
    src.mkdir(exist_ok=True, parents=True)
    for name, digest in PINS.items():
        path = OLD / "src" / name
        check(sha(path) == digest, "archived source changed")
        if name != "main.rs":
            shutil.copyfile(path, src / name)
    base = (OLD / "src/main.rs").read_text(encoding="utf8").split("fn play(", 1)[0]
    base = replace_once(base, "mode:usize,trace:bool)->Res<Outcome>",
                        "mode:usize,trace:bool,edit:Option<(&Strategy,&Rule)>)->Res<Outcome>")
    anchor = '            if raw>=menu.len(){return Err("out of range raw action".into());}'
    edit = """
            let mut picked=raw;
            if let Some((early,rule))=edit {
                if st==rule.street && action_class(menu[raw])==rule.late {
                    let (other,_,_)=choice(early,&state,&hist,&prefix,sizing,menu.len(),u,false)?;
                    if other!=raw && action_class(*menu.get(other).ok_or("early choice")?)==rule.early {
                        picked=other;
                        changes+=1;
                    }
                }
            }
            let raw=picked;
"""
    base = replace_once(base, anchor, anchor + edit)
    (src/"main.rs").write_text(base + (HERE/"confirm.rs").read_text(encoding="utf8"), encoding="utf8")
    for name in ("Cargo.toml","Cargo.lock"):
        (BUILD/name).write_text((OLD/name).read_text(encoding="utf8").replace("fixed_compact_judge","fixed_confirm"),encoding="utf8")
    subprocess.run(["cargo", "build", "--release", "--offline", "--locked", "--manifest-path", BUILD/"Cargo.toml"], check=True)
    return BUILD/"target/release/fixed_confirm.exe"


def collect(selection, exe):
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = OUT/"deck.json"
    publish(protocol, {"evaluation": {"deck_seed":selection["deck_seed"], "clusters":selection["clusters"]}})
    official = OLD/"target/release/fixed_compact_judge.exe"
    binding = read(ORIGINAL/"judge-binding.json")
    prior = EXP/"zoom8-fixed200-100m-validation-v1/protocol.json"
    check(sha(prior) == read(RULES)["source_protocol_sha256"] and sha(official) == read(prior)["judge_sha256"], "original judge changed")
    for seed in SEEDS:
        specs = []
        for stage in (25000000,100000000):
            arm = f"compact-{stage}-{seed}"
            original = ORIGINAL/"specs"/(arm+".json")
            check(sha(original) == binding["arm_specs"][arm], "historical binding changed")
            spec = read(original)
            check(sha(spec["model"]) == read(prior)["models"][arm] and
                  all(sha(Path(spec["buckets"])/name) == h for name,h in spec["bucket_hashes"].items()), "model inputs changed")
            spec.update(protocol=str(protocol), protocol_sha256=sha(protocol))
            path = OUT/(arm+".json")
            publish(path, spec)
            execute(official, [path, OUT/"unused-parity.jsonl"], OUT/(arm+".jsonl"))
            specs.append(path)
        execute(exe, [*specs, SELECTED], OUT/f"switch-{seed}.jsonl")


def pure_rows(path):
    with path.open("rb") as stream:
        for line in stream:
            x = json.loads(line)
            if x["type"] == "cluster" and x["field"] in (1,2):
                yield x


def score(selection):
    n = selection["clusters"]
    # Each element of the last axis is the eight-seat total for one independent deal.
    net = np.empty((3,2,3,n),dtype=np.int64)
    affected = np.zeros((3,2,n),dtype=np.int32)
    raw = {}
    for j, seed in enumerate(SEEDS):
        pure = [OUT/f"compact-{stage}-{seed}.jsonl" for stage in (25000000,100000000)]
        path = OUT/f"switch-{seed}.jsonl"
        for p in [*pure,path]:
            raw[p.name] = sha(p)
            check(raw[p.name] == read(p.with_suffix(".jsonl.receipt.json"))["raw_sha256"], "incomplete evaluation")
        with path.open("rb") as ledger:
            head=json.loads(next(ledger))
            check(head["selection_sha256"]==sha(SELECTED) and head["seed"]==seed and
                  head["deck_seed"]==selection["deck_seed"] and head["clusters"]==n, "intervention identity mismatch")
            controls = [pure_rows(p) for p in pure]
            for c in range(n):
                for i in range(2):
                    row=json.loads(next(ledger))
                    check((row["c"],row["f"]) == (c,i+1), "unmatched cluster")
                    for h,control in enumerate(controls):
                        base=next(control)
                        check((base["cluster"],base["field"])==(c,i+1) and base["net"]==row["net"][h]
                              and base["rake"]==row["rake"][h], "pure endpoint disagrees with original binary")
                    net[j,i,:,c]=[sum(v) for v in row["net"]]
                    affected[j,i,c]=sum(v>0 for v in row["changed"])
            check(all(next(q,None) is None for q in controls), "extra pure outcome")
            check(json.loads(next(ledger))=={"type":"summary","hands":48*n,"illegal":0,"settlement_errors":0}
                  and next(ledger,None) is None, "incomplete mixed ledger")
    fields={}
    for i,field in enumerate(FIELDS):
        # 100 BB-reporting hands per 200 ticks per BB, eight seats. Average seeds inside each cluster.
        a,b,m=net[:,i].mean(axis=0)*(.5/8)
        gain=m-b
        point=float(gain.mean())
        half=2.241402727604947*float(gain.std(ddof=1))/math.sqrt(n)
        changed=int(affected[:,i].sum())
        fields[field]=dict(rule=selection["rules"][field],early_bb100=float(a.mean()),late_bb100=float(b.mean()),
            switched_bb100=float(m.mean()),recovery_bb100=point,simultaneous_ci=[point-half,point+half],
            by_seed_bb100={str(s):float(np.mean(net[k,i,2]-net[k,i,1]))*.5/8 for k,s in enumerate(SEEDS)},
            changed_hands=changed,changed_hands_per100=100*changed/(n*3*8),positive_lower_bound=bool(point-half>0))
    publish(HERE/"confirmation.json",dict(selection_sha256=sha(SELECTED),clusters=n,seeds=SEEDS,
            pure_seat_outcomes_cross_checked=2*3*2*n*8,raw_sha256=raw,fields=fields))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("select","build","run","score"))
    arg=parser.parse_args()
    if arg.phase=="build":
        print(build())
    else:
        selection=choose()
        if arg.phase=="select":
            print(selection)
        elif arg.phase=="run":
            collect(selection,build())
            score(selection)
        else:
            score(selection)
