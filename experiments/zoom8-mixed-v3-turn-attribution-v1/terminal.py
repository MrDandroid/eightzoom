"""Enable complete action transcripts for recorded changed hands; verify against the original closed ledgers."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import tempfile

from features import HERE,EXP,OLD,DATA,OUT,read,rows,ref,key,require

FIELDS = ("rank_price_tree","categorical_spend_budget","synthetic_stochastic_lag")
MODEL = EXP/"generated/mixed-v3-desktop-16m-review-v1/selfmatch"
RIVER = EXP/"zoom8-mixed-v3-river-search-5s-v1/river_search.rs"


def native(build):
    frozen = read(OLD/"freeze.json")
    source = OLD/"judge.rs"
    for p,h in ((source,frozen["source_sha256"]["judge.rs"]),(RIVER,frozen["archived_river_sha256"]),
                (OLD/"turn_search.rs",frozen["source_sha256"]["turn_search.rs"])):
        require(hashlib.sha256(p.read_bytes()).hexdigest()==h,"source differs from pre-registered binary")
    code = source.read_text(encoding="utf8")
    def replace(old,new):
        nonlocal code
        require(code.count(old)==1,"unexpected frozen source layout")
        code=code.replace(old,new)
    replace('../zoom8-mixed-v3-river-search-5s-v1/river_search.rs',RIVER.as_posix())
    replace('mod turn_search;',f'#[path="{(OLD/"turn_search.rs").as_posix()}"]\nmod turn_search;')
    replace('if self.cluster < 128 && !decisions.is_empty() {','if !decisions.is_empty() {')
    replace('let n: usize = args[2].parse()?;', 'let selection: Vec<[usize;3]> = serde_json::from_slice(&std::fs::read(&args[2])?)?;')
    code=code[:code.index("    if n == 0",code.index("fn main()"))] + '''
    let deck_seed = schedule["deck_seed"].as_u64().ok_or("deck seed")?;
    for [cluster,field,hero] in selection {
        let mut game = cfg.clone();
        game.stacks=stacks[cluster];
        let deal=Deal::random(&mut Rng::new(mix(deck_seed ^ mix(cluster as u64))));
        let pair=Table { policy:&policy, deal:&deal, cfg:&game, deck_seed,cluster,model_seed,field,hero }.pair()?;
        write_line(&mut hands,&pair.hand)?;
        for d in pair.decisions {write_line(&mut decisions,&d)?;}
    }
    hands.flush()?;
    decisions.flush()?;
    Ok(())
}
'''
    src = build/"transcript.rs"
    src.write_text(code,encoding="utf8")
    deps=EXP/"generated/zoom8-mixed-local-migration-v1-judge-build/target/release"
    exe=build/"transcript.exe"
    cmd=["rustc","--edition=2021","-C","opt-level=3","-A","warnings",src,"-o",exe,"-L",f"dependency={deps/'deps'}"]
    for name in ("zoom8_mccfr","serde","serde_json","ring","rayon"):
        lib,=(deps/"deps").glob(f"lib{name}-*.rlib")
        cmd+=["--extern",f"{name}={lib}"]
    for p in (deps/"build").glob("*/out"):
        cmd+=["-L",f"native={p}"]
    subprocess.run(cmd,check=True)
    return exe


def terminal(row,arm,schedule,sizing):
    h=row["hero"]
    deck=ref.deck(schedule["deck_seed"],row["cluster"])
    st=ref.state_ref.State(deck,7,schedule["stacks"][row["cluster"]])
    path=row[f"audit_{arm}_path"]
    for i in path:
        last_street=st.street
        require(not st.terminal,"action after end")
        st.apply(ref.menu(st,sizing)[i])
    require(st.terminal,"incomplete transcript")
    payout=ref.math_ref.settle(st.total,st.folded,st.holes,deck[16:21],7,500,2000,False,True)
    require(payout["utilities"][h]==row[f"{arm}_ticks"] and payout["rake"]==row[f"{arm}_rake_ticks"],"independent terminal values differ")
    if st.folded[h]:
        tag="HERO_FOLD"
    elif len(st.live)==1:
        tag="OPP_FOLD"
    else:
        opp,=[s for s in st.live if s!=h]
        x=ref.math_ref.rank7([*st.holes[h],*st.fullboard])
        y=ref.math_ref.rank7([*st.holes[opp],*st.fullboard])
        tag="SHOWDOWN_WIN" if x>y else ("SHOWDOWN_LOSS" if x<y else "SHOWDOWN_TIE")
    return tag,last_street


def excluding_clock(r):
    return {k:v for k,v in r.items() if not k.endswith("_us")}


def selection_calibration(features, clusters):
    result={}
    for source in FIELDS:
        subset=[r for r in features.values() if r["source"]==source]
        for name, cases in (("all",subset),("check_to_bet",[r for r in subset if r["direct_action"]=="CHECK" and r["search_action"]=="BET"])):
            cell={}
            for measure in ("actual","model0","model1","actual_minus_model0","actual_minus_model1"):
                sums=[0.]*clusters
                sizes=[0]*clusters
                for r in cases:
                    actual=(r["b_ticks"]-r["a_ticks"])/200
                    if measure=="actual":
                        value=actual
                    else:
                        forecast=r["model_gain_bb"][int(measure[-1])]
                        value=forecast if measure.startswith("model") else actual-forecast
                    sums[r["cluster"]]+=value
                    sizes[r["cluster"]]+=1
                mean=sum(sums)/len(cases)
                influence=[(s-mean*n)*clusters/len(cases) for s,n in zip(sums,sizes)]
                half=1.96*statistics.stdev(influence)/math.sqrt(clusters)
                cell[measure]=dict(mean_bb_per_changed_hand=mean,nominal_cluster_ci95=[mean-half,mean+half])
            result[f"{source}/{name}"]=dict(changed_hands=len(cases),measures=cell)
    return result


def run(dest):
    features={key(r):r for r in rows(dest/"first-divergence.jsonl")}
    source=DATA/"confirm-runs"
    schedule=read(DATA/"confirm.json")
    totals=Counter()
    out=[]
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        build=Path(temp)
        exe=native(build)
        for seed in (11,22,33):
            chosen=[k for k in sorted(features) if k[1]==seed]
            save=build/f"seed-{seed}.json"
            save.write_text(json.dumps([[c,FIELDS.index(s),h] for c,_,s,h in chosen]))
            target=build/f"s{seed}"
            subprocess.run([exe,MODEL/f"late-{seed}.json",DATA/"confirm.json",save,str(seed),"1",target],check=True)
            originals={key(r):r for r in rows(source/f"seed-{seed}"/"hands.jsonl") if key(r) in features}
            d=defaultdict(list)
            for r in rows(source/f"seed-{seed}"/"decisions.jsonl"):
                if key(r) in features:
                    d[key(r)].append(excluding_clock(r))
            for r in rows(target/"decisions.jsonl"):
                require(excluding_clock(r)==d[key(r)].pop(0),"reconstructed turn choice/model EV differs")
                totals["turn_decisions_reproduced"]+=1
            require(all(not v for v in d.values()),"unmatched original turn decisions")
            for r in rows(target/"hands.jsonl"):
                k=key(r)
                original=originals.pop(k)
                for name,v in excluding_clock(original).items():
                    require(r[name]==v,"reconstructed outcome, action support or existing transcript differs")
                totals["previously_saved_exact_path_pairs"]+=int("audit_a_path" in original)
                f=features[k]
                record={k:f[k] for k in ("cluster","seed","source","hero","a_ticks","b_ticks","direct_action","search_action","direct_size","search_size")}
                for arm,choice in (("a","direct"),("b","chosen")):
                    name=f"audit_{arm}_path"
                    t=len(f["public_path"])
                    require(r[name][:t]==f["public_path"] and r[name][t]==f[choice],"first action diverged incorrectly")
                    tag,street=terminal(r,arm,schedule,read(MODEL/f"late-{seed}.json")["sizing"])
                    record[f"{arm}_end"]=tag
                    record[f"{arm}_last_action_street"]=street
                    record[name]=r[name]
                    totals["independent_settlements_replayed"]+=1
                out.append(record)
            require(not originals,"missing changed hand")
    require(len(out)==len(features),"terminal ledger incomplete")
    with (dest/"terminal-transitions.jsonl").open("w",encoding="utf8",newline="\n") as w:
        for r in out:
            w.write(json.dumps(r,separators=(",",":"))+"\n")
    summary=defaultdict(lambda:defaultdict(lambda:[0,0]))
    for r in out:
        for group in ("ALL",f"{r['direct_action']}->{r['search_action']}"):
            cell=summary[f"{r['source']}/{group}"][f"{r['a_end']}->{r['b_end']}"]
            cell[0]+=1
            cell[1]+=r["b_ticks"]-r["a_ticks"]
    totals["first_divergences"]=len(out)
    result=dict(checks=totals,cells_count_and_full_hand_delta_ticks=summary,
                conditional_selected_action_gain_bb=selection_calibration(features,len(schedule["stacks"])))
    (dest/"terminal-summary.json").write_text(json.dumps(result,indent=2,sort_keys=True),encoding="utf8")
    print(json.dumps(totals))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUT)
    run(p.parse_args().output)
