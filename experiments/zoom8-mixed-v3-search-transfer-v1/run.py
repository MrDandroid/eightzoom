"""Build and execute the frozen three-policy Windows evaluator on one registered schedule."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
GEN = EXP/"generated"
OUT = GEN/HERE.name
DEPS = GEN/"zoom8-mixed-local-migration-v1-judge-build/target/release"
MODELS = GEN/"mixed-v3-desktop-16m-review-v1/selfmatch"
RIVER = EXP/"zoom8-mixed-v3-river-search-5s-v1"
TURN = EXP/"zoom8-mixed-v3-turn-search-10s-v1"
EXE = OUT/"transfer-judge.exe"
SEEDS = (11,22,33)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def check(condition,message):
    if not condition:
        raise ValueError(message)


def write(path,data):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


def build(test=False):
    frozen=read(TURN/"freeze.json")
    check(digest(RIVER/"river_search.rs")==frozen["archived_river_sha256"],"river source changed")
    check(digest(TURN/"turn_search.rs")==frozen["source_sha256"]["turn_search.rs"],"turn source changed")
    OUT.mkdir(exist_ok=True,parents=True)
    dest=OUT/"transfer-judge-tests.exe" if test else EXE
    cmd=["rustc","--edition=2021","-C","opt-level=3","-C","link-arg=/Brepro",HERE/"judge.rs","-o",dest,
         "-L",f"dependency={DEPS/'deps'}"]
    if test:
        cmd.append("--test")
    for name in ("zoom8_mccfr","serde","serde_json","ring","rayon"):
        lib,=(DEPS/"deps").glob(f"lib{name}-*.rlib")
        cmd.extend(["--extern",f"{name}={lib}"])
    for path in (DEPS/"build").glob("*/out"):
        cmd.extend(["-L",f"native={path}"])
    subprocess.run(cmd,check=True)
    if test:
        subprocess.run([dest],check=True)
    print(dest,digest(dest),flush=True)


def execute(exe,schedule,n,workers,stage,suite=None):
    stage.mkdir(exist_ok=False)
    def one(seed):
        folder=stage/f"seed-{seed}"
        folder.mkdir()
        cmd=[exe,MODELS/f"late-{seed}.json",schedule,str(n),str(seed),str(workers),folder]
        if suite:
            cmd.append(suite)
        with (folder/"stderr.log").open("xb") as log:
            subprocess.run(cmd,check=True,stderr=log)
    with ThreadPoolExecutor(max_workers=len(SEEDS)) as pool:
        list(pool.map(one,SEEDS))


def lines(path):
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def legacy_check(n,workers):
    schedule=OUT/"dev.json"
    stages=[OUT/x for x in ("legacy-river","legacy-turn","legacy-transfer")]
    for name,src,exe,stage in (("river",RIVER,"river-judge.exe",stages[0]),("turn",TURN,"turn-judge.exe",stages[1])):
        path=GEN/src.name/exe
        check(digest(path)==read(src/"freeze.json")["executable_sha256"],f"archived {name} executable changed")
        execute(path,schedule,n,workers,stage)
    execute(EXE,schedule,n,workers,stages[2],"legacy")
    num, searches=0,0
    for seed in SEEDS:
        rr,tt,zz=[x/f"seed-{seed}" for x in stages]
        reference={}
        def key(item,arm,street,i):
            return (item["cluster"],item["source"],item["hero"],arm,street,i)
        for r,t,z in zip(*(lines(p/"hands.jsonl") for p in (rr,tt,zz)),strict=True):
            for from_arm,ref,to_arm in (("a",r,"a"),("b",r,"b"),("a",t,"b"),("b",t,"c")):
                for k in ("_ticks","_rake_ticks","_support"):
                    check(z[to_arm+k]==ref[from_arm+k],f"archived whole-hand data mismatch {seed}/{num}/{to_arm+k}")
                if "audit_"+from_arm+"_path" in ref:
                    check(ref["audit_"+from_arm+"_path"]==z["audit_"+to_arm+"_path"],"archived hand trajectory mismatch")
            for old,new in (("a","b"),("b","c")):
                for k in ("count","switch","timeout"):
                    check(t[f"{old}_river_{k}"]==z[f"{new}_river_{k}"],"archived river counts differ")
            check(t["b_count"]==z["c_turn_count"],"archived turn count differs")
            for i,d in enumerate(t["audit_b_river"],1):
                reference[key(z,"c","river",i)]=d
            num+=1
        for stage,arm,street in ((rr,"b","river"),(tt,"c","turn")):
            for d in lines(stage/"decisions.jsonl"):
                reference[key(d,arm,street,d["ordinal"])]=d
        for d in lines(zz/"decisions.jsonl"):
            expected=reference.pop(key(d,d["arm"],d["street"],d["ordinal"]))
            for k in ("public_path","direct","chosen","key","bucket","base_source","status","pairs","menu","hole","board"):
                check(d[k]==expected[k],f"archived search decision differs: {k}")
            searches+=1
        check(not reference,"archived search calls missing")
    check(num==n*72,"missing old-field matched triples")
    result=dict(complete_hand_triples=num,compared_search_decisions=searches,clusters=n,
                transfer_executable_sha256=digest(EXE),dev_schedule_sha256=digest(schedule))
    write(OUT/"legacy-check.json",result)
    print(json.dumps(result),flush=True)


def run(a):
    stage=OUT/a.stage
    check(stage.parent==OUT and a.workers>0 and a.count>0,"invalid output or worker/count")
    schedule=OUT/f"{a.phase}.json"
    if a.phase=="confirm":
        check(a.stage=="confirm-runs" and a.freeze,"formal run requires registration and single canonical destination")
        freeze=read(a.freeze)
        check(freeze["clusters"]==a.count and freeze["executable_sha256"]==digest(EXE)
              and freeze["schedule_sha256"]==digest(schedule),"registration mismatch")
    start=time.perf_counter()
    execute(EXE,schedule,a.count,a.workers,stage,"transfer")
    result=dict(clusters=a.count,seeds=list(SEEDS),workers_per_model=a.workers,schedule_sha256=digest(schedule),
                executable_sha256=digest(EXE),opponents_sha256=digest(HERE/"opponents.rs"),
                judge_sha256=digest(HERE/"judge.rs"),turn_sha256=digest(TURN/"turn_search.rs"),
                river_sha256=digest(RIVER/"river_search.rs"),wall_seconds=time.perf_counter()-start)
    write(stage/"run.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest="mode",required=True)
    modes.add_parser("build")
    modes.add_parser("test")
    modes.add_parser("legacy-check")
    r=modes.add_parser("run")
    r.add_argument("--phase",choices=("dev","confirm"),required=True)
    r.add_argument("--stage",required=True)
    r.add_argument("--count",type=int,required=True)
    r.add_argument("--workers",type=int,default=4)
    r.add_argument("--freeze",type=Path)
    a=p.parse_args()
    if a.mode=="run":
        run(a)
    elif a.mode=="legacy-check":
        legacy_check(16,4)
    else:
        build(a.mode=="test")
