"""Hindsight ceiling for changing only the last heads-up river call/fold vs an all-in opponent."""
import os
from pathlib import Path
import subprocess

from score import rows,summary
import run as base
import numpy as np

OUT=base.OUT.parent/"zoom8-mixed-hu-river-bound-v1"
PHASES={"original":base.OUT,"final":base.OUT.parent/"zoom8-mixed-rank-actions-dose-v1"/"4194304"}


def build():
    original=base.V1/"src/main.rs"
    lock=base.read(base.EXP/"zoom8-mixed-holdout-v2/receipts/version-lock.json")
    assert base.sha(original)==lock["source_sha256"]["zoom8-mixed-holdout-v1/src/main.rs"]
    code=original.read_text(encoding="utf8")
    for a,b in [
        ("    let mut steps = 0;","    let mut river_event:Option<Value>=None;\n    let mut steps = 0;"),
        ("        if trace {\n            path.push(index);", """        if let Some(event)=terminal_hu_oracle(&s,&history,deal,policy,menu,act,hero)? {
            if river_event.replace(event).is_some(){return Err("two terminal decisions in one hand".into());}
        }
        if trace {
            path.push(index);"""),
        ("    Ok((paid[hero], rake, visits, sample))","""    if let Some(e)=&river_event {if e["actual"].as_i64()!=Some(paid[hero]){return Err("recorded outcome differs".into());}}
    let _=sample;
    Ok((paid[hero], rake, visits, river_event.unwrap_or(Value::Null)))"""),
        ("for field in 0..3","for field in 0..1"),
        ("&policy, i < 16)?","&policy, false)?"),
        ("                if i < 16 {\n                    audit.push(sample);","                if !sample.is_null() {\n                    audit.push(sample);"),
        ("            if i < 16 {\n                row[\"audit\"] = json!(audit);\n                row[\"deck\"] = json!(deal.deck.as_slice());\n            }",
         "            row[\"terminal_hu_river\"] = json!(audit);"),
        ('"complete_hands":n*24','"complete_hands":n*8')]:
        if code.count(a)!=1:raise ValueError(a)
        code=code.replace(a,b)
    build=OUT/"build"
    (build/"src").mkdir(parents=True,exist_ok=True)
    (build/"src/main.rs").write_text(code+(base.HERE/"river_bound.rs").read_text(encoding="utf8"),encoding="utf8")
    cargo=(base.V1/"Cargo.toml").read_text(encoding="utf8").replace("mixed_holdout_judge","mixed_terminal_ceiling")
    cargo=cargo.replace("../../learning/zoom8_mccfr",(base.ROOT/"learning/zoom8_mccfr").as_posix())
    (build/"Cargo.toml").write_text(cargo,encoding="utf8")
    dest=OUT.parent/"zoom8-mixed-v2-street-attribution-build"/"target"
    subprocess.run(["cargo","build","--offline","--release","-j","3","--manifest-path",build/"Cargo.toml",
                    "--target-dir",dest],check=True)
    return dest/"release/mixed_terminal_ceiling.exe"


def group(events,seed,high):
    events=[e for e in events if (seed is None or e["seed"]==seed) and (not high or e["high"])]
    nr_seeds=len(base.SEEDS) if seed is None else 1
    slots=nr_seeds*8
    gain=np.zeros(base.COUNT)
    hits=np.zeros(base.COUNT)
    for e in events:
        gain[e["cluster"]]+=e["gain"] / (slots*2)
        hits[e["cluster"]]+=100/slots
    prices=[e["cost"]/(e["cost"]+e["pot"]) for e in events]
    return dict(hands=base.COUNT*slots,eligible=len(events),wrong=sum(e["gain"]>0 for e in events),
        fold_when_call_better=sum(not e["call"] and e["gain"]>0 for e in events),
        call_when_fold_better=sum(e["call"] and e["gain"]>0 for e in events),
        chosen_calls=sum(e["call"] for e in events),unique_clusters=int(np.count_nonzero(hits)),
        event_percent=summary(hits),hindsight_upper_gain_bb100=summary(gain),
        observed_price_span=[min(prices),max(prices)] if prices else None)


def run():
    exe=build()
    os.environ["RAYON_NUM_THREADS"]="2"
    results={};all_events=[];receipts={}
    for phase,prior in PHASES.items():
        group_events=[]
        for seed in base.SEEDS:
            arm=f"late-{seed}"; path=OUT/f"{phase}-{seed}.jsonl"
            base.run_one(exe,["eval",prior/"freeze.json","dev",base.COUNT,arm],path)
            previous=[r for r in rows(prior/f"official-{arm}.jsonl") if r.get("type")=="cluster" and r["field"]==0]
            records=list(rows(path))
            assert records[0]["type"]=="header" and records[-1]["complete_hands"]==base.COUNT*8
            assert len(previous)==len(records)-2==base.COUNT
            for ref,r in zip(previous,records[1:-1]):
                assert all(r[k]==ref[k] for k in ("cluster","net","rake","support","stacks"))
                for e in r["terminal_hu_river"]:
                    assert e["actual"]==r["net"][e["hero"]]
                    assert e["gain"]==max(e["fold_net"],e["call_net"])-e["actual"]>=0
                    assert e["high"]==(e["cost"]*3>e["pot"]+e["cost"])
                    group_events.append(dict(phase=phase,seed=seed,cluster=r["cluster"],**e))
            receipts[path.name]=base.sha(path)
        all_events.extend(group_events)
        results[phase]={k:group(group_events,seed,high) for k,seed,high in (
            [("all",None,False),("price_above_third",None,True)]+
            [(f"seed_{s}",s,False) for s in base.SEEDS]+[(f"seed_{s}_high",s,True) for s in base.SEEDS])}
        same_public=[e for e in group_events if e["key"]==12961275162080287132]
        results[phase]["toy_public_key"]=group(same_public,None,False)
        results[phase]["toy_public_key_and_bucket_187"]=group([e for e in same_public if e["bucket"]==187],None,False)
    result=dict(deal_clusters=base.COUNT,layout_sha256=base.sha(base.OUT/"dev.json"),
        eligible="Exactly two nonfolded players, other already all-in, native raise impossible, positive effective price, legal menu fold/call and either choice ends the hand on the river.",
        definition="Perfect hindsight chooses the better net utility on the actual privately dealt cards. Earlier actions and rank_price_tree responses fixed. Only an upper bound on changing this specified terminal decision.",
        inference="Paired/deal-cluster 95% normal intervals over this development distribution are descriptive; a zero-width when no events are observed is only a sample ceiling and no population guarantee.",
        baseline_exact_parity=True,raw_sha256=receipts,results=results)
    base.publish(base.HERE/"river-bound-result.json",result)
    base.publish(base.HERE/"river-bound-events.json",all_events)
    for k,v in results.items():print(k,v["all"],v["price_above_third"],flush=True)


if __name__=="__main__":
    run()
