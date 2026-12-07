import argparse,collections,concurrent.futures,csv,gzip,hashlib,importlib.util,json,os,shutil,sys,tempfile,time
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
prior=here.parents[1]/"v6-postflop-overlap-actions"
spec=importlib.util.spec_from_file_location("previous",prior/"run_diagnostics.py")
previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous);old=previous.old
p=argparse.ArgumentParser()
p.add_argument("block",choices=("holdout","replay","post_holdout","original_holdout","actual_replay"))
p.add_argument("--seeds",nargs="+",type=int,default=[11,22,33]);a=p.parse_args()
ref,_=old.frozen.frozen_code()
block="holdout" if "holdout" in a.block else "replay"
scheme={"replay":"original","holdout":"actual","original_holdout":"original","post_holdout":"post","actual_replay":"actual"}[a.block]
os.environ["PROBE_SCHEME"]=scheme
folder=here/a.block;folder.mkdir(exist_ok=True)
plan=old.read(prior/"protocol.json")["frozen"][block]
def one(seed):
    cfg,models,ident=old.frozen.verify_seed(old.PREV/'training',seed,ref)
    start=time.monotonic()
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        raw=Path(tmp)/"rows"
        old.guarded([here/"key_probe.exe",cfg,old.BUNDLE/"buckets",plan["n"],plan["deck"],raw,*models],old.BUNDLE)
        rawsha=old.filehash(raw)
        out=folder/f"seed-{seed}.tsv"
        if out.exists():raise FileExistsError(out)
        priorfile=prior/"trace"/block/f"seed-{seed}.jsonl.gz"
        if scheme=="post": priorfile=prior/"price"/block/f"seed-{seed}.jsonl.gz"
        def old_clusters(f):
            for line in f:
                if b'"type":"cluster"' not in line:continue
                if scheme=="post" and b'"arm":"LL_actual"' not in line:continue
                yield json.loads(line)
        sumw=np.zeros((2,3));sumn=np.zeros((3,3),dtype=np.int64);sumd=np.zeros((3,3),dtype=np.int64)
        more_check_visits=fewer_check_visits=same_check_visits=visits=nkeys=pure=multi=matched=0
        with out.open("x",encoding="utf8",newline="") as handle,gzip.open(priorfile,"rb") as priorhandle:
            wr=csv.writer(handle,delimiter="\t",lineterminator="\n"); hist=old_clusters(priorhandle)
            wr.writerow(["key","bucket","visits","pcheck7","pcheck100","bet_check","check_bet","bet_check_delta_ticks","check_bet_delta_ticks","pbet7","pbet100","pshove7","pshove100","multi","early_pure"])
            for line in raw.open("rb"):
                r=json.loads(line);t=r["type"]
                if t=="protocol":
                    assert r["probe_scheme"]==scheme and r["configuration"]["seed"]==seed and r["deck_seed"]==plan["deck"]
                elif t=="cluster":
                    if scheme=="actual":continue
                    q=next(hist)
                    assert (q["field"],q["cluster"])==(r["field"],r["cluster"])
                    for ours,oldcol in [("ll_ticks","returns_ticks"),("ll_rake","rake_ticks")]:
                        assert q[oldcol if scheme=="post" else ours]==r[ours]
                    matched+=8
                elif t=="probe":
                    n=r["visits"]; w=np.asarray(r["weights"]);m=np.asarray(r["sampled"]);d=np.asarray(r["delta"])
                    assert m.sum()==n and abs(w[0].sum()-n)<0.00001 and abs(w[1].sum()-n)<0.00001
                    sumw+=w;sumn+=m;sumd+=d;visits+=n;nkeys+=1
                    pure+=r["early_pure"];multi+=r["multi"]
                    if abs(w[0,0]-w[1,0])<1e-7*n:same_check_visits+=n
                    elif w[1,0]>w[0,0]:more_check_visits+=n
                    else:fewer_check_visits+=n
                    w=w/n
                    wr.writerow([r["key"],r["bucket"],n,w[0,0],w[1,0],m[1,0],m[0,1],d[1,0],d[0,1],w[0,1],w[1,1],w[0,2],w[1,2],r["multi"],r["early_pure"]])
                elif t=="summary":
                    assert r["hands"]==plan["n"]*24 and r["keys"]==nkeys
                elif t=="model_integrity":assert r["unchanged_after_evaluation"]
                else:raise ValueError(t)
            if scheme!="actual":assert next(hist,None) is None and matched==plan["n"]*24
        if scheme=="original":
            aligned=old.read(prior/"trace"/block/"score.json")["by_seed"][str(seed)]["marginal"]["street_old_new"]
            for i,j,labels in [(1,0,["flop","bet","check"]),(0,1,["flop","check","bet"])]:
                was=next(x for x in aligned if x["group"]==labels)
                assert was["events"]==sumn[i,j] and was["net_ticks"]==sumd[i,j]
        payload=dict(seed=seed,block=a.block,deck=plan["deck"],clusters=plan["n"],hands=plan["n"]*24,price=scheme,keys=nkeys,
          visits=visits,mean_policy=(sumw/visits).tolist(),action_counts=sumn.tolist(),delta_ticks=sumd.tolist(),delta_bb100=(sumd/(plan["n"]*24)*.5).tolist(),
          with_higher_new_check=more_check_visits,with_lower_new_check=fewer_check_visits,with_unchanged_check=same_check_visits,early_nearly_pure=pure,multi=multi,
          prior_parity_hands=matched,binary_sha256=old.filehash(here/"key_probe.exe"),config_sha256=old.filehash(cfg),model_id=ident,
          raw_sha256=rawsha,tsv_sha256=old.filehash(out),seconds=round(time.monotonic()-start,2))
        old.write(folder/f"seed-{seed}-summary.json",payload);print(a.block,seed,"done",visits,nkeys,payload["mean_policy"],flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(one,a.seeds))
