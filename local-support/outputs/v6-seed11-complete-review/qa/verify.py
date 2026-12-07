"""Independent single-hero evidence. Uses published ledgers, native receipts and no training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import NormalDist

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
import numpy as np

QA = Path(__file__).resolve().parent
ROOT = QA.parent
OUT = ROOT.parent
OLD = OUT / "v6-100m-to-150m-local-validation"
NEW = OUT / "v6-150m-to-300m-local-validation"
STREETS = ("preflop", "flop", "turn", "river")
Z = NormalDist().inv_cdf(.975)

def sha(p):
    with p.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def save(name, result):
    p = QA / name
    if p.exists():
        assert result == read(p)
    else:
        with p.open("x", encoding="utf8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)

def ci(x):
    m = float(x.mean())
    delta = Z * np.linalg.norm(x-m)/np.sqrt(len(x)*(len(x)-1.))
    return [m, float(m-delta), float(m+delta)]

def metric(x, weights, names):
    # x: [deck, lineup, seat, arm]. Compute every interval from deck-level contributions.
    n, f, chairs, arms = x.shape
    assert arms == 3 and f == len(weights)
    den = chairs * weights.sum()
    def by_deck(y):
        return np.einsum("dfp,f->d",y,weights,dtype=np.int64)/den
    net = []
    tail = []
    for arm in range(arms):
        y = x[...,arm]
        net.append(by_deck(y)/2)  # 200 integer ticks/BB, scale by 100
        low,high = int(y.min()),int(y.max())
        hist = np.zeros(high-low+1, np.int64)
        for i,w in enumerate(weights):
            hist += w*np.bincount((y[:,i,:]-low).ravel(),minlength=len(hist))
        assert hist.sum() == n*den
        end = int(np.searchsorted(hist.cumsum(), (n*den+9)//10))
        q = low + end
        series = (q-10*by_deck(np.maximum(q-y,0)))/200
        target = n*den/10
        direct = ((np.dot(hist[:end],np.arange(low,q)) +
                   q*(target-hist[:end].sum()))/target/200)
        assert np.isclose(series.mean(),direct,rtol=0,atol=1e-11)
        tail.append(series)
    def summarize(a):
        pairs = [(1,0),(2,0),(2,1)]
        return {**{k:ci(v) for k,v in zip(names,a)},
                **{names[i]+"-"+names[j]:ci(a[i]-a[j]) for i,j in pairs},
                names[1]+"-"+names[2]:ci(a[1]-a[2])}
    return {"net":summarize(net),"tail":summarize(tail)}

def support(receipt):
    # Native [arm,street,neither/new-only/old-only/both] lacks hero index. For the
    # unrelated hero slots, parent and candidate are byte-identical. At each reached
    # node A,B,H then take identical actions. On common-positive H uses old and on
    # joint-empty H uses new. Their old empty and new positive counters recover
    # the nuisance heroes' exact contributions independently for each arm.
    q = np.array(receipt["queries_hero_opp_model_street_positive_empty_missing"])[0]
    s = np.array(receipt["hero_support_arm_street_neither_gained_lost_both"])
    assert q.shape==(6,4,3) and s.shape==(3,4,4)
    for old in [2,4]:
        assert receipt["model_hashes"][old] == receipt["model_hashes"][old+1]
        assert np.array_equal(q[old,:,0], 2*q[old+1,:,0])
        assert np.array_equal(2*q[old,:,1:], q[old+1,:,1:])
        s[:,:,0] -= q[old,:,1:].sum(axis=1)
        s[:,:,3] -= q[old+1,:,0]
    assert (s>=0).all()
    assert not q[:2,:,2].any(), "empty/missing type decomposition requires no access to missing keys"
    checks = {}
    # A uses old on every node; B uses new on every node; H uses old only on both.
    for i, arm in enumerate(("A","B","H")):
        z = s[i]
        positive = (z[:,2]+z[:,3]) if arm=="A" else (z[:,1]+z[:,3])
        empty = z.sum(axis=1) - positive
        checks[arm]={street: {"decisions":int(total), "both_positive":int(z[k,3]),
                        "only_300m_positive":int(z[k,1]),"only_150m_positive":int(z[k,2]),"both_absent_or_empty":int(z[k,0]),
                        "selected_model_positive":int(positive[k]),"empty_fallback":int(empty[k]),
                        "key_missing":0}
                     for k,(street,total) in enumerate(zip(STREETS,z.sum(axis=1)))}
    old_positive = s[0,:,2]+s[0,:,3]+s[2,:,3]
    new_positive = s[1,:,1]+s[1,:,3]+s[2,:,1]
    assert np.array_equal(q[0,:,0],old_positive) and np.array_equal(q[1,:,0],new_positive)
    assert np.array_equal(q[0,:,1], s[0,:,0]+s[0,:,1])
    assert np.array_equal(q[1,:,1], s[1,:,0]+s[1,:,2]+s[2,:,0]+s[2,:,2])
    return checks

def learning(folder):
    result=read(folder/"seed11-result.json")
    r=read(folder/"run.json")
    raw=folder/"data.bin"
    assert r["after_rake"] and r["bb_ticks"]==200 and r["illegal_moves"]==r["settlement_errors"]==0
    assert sha(raw)==r["data_sha256"]==result["data_sha256"]
    n=r["clusters"]
    assert raw.stat().st_size==n*3*2*8*3*2*4
    x=np.memmap(raw,dtype="<i4",mode="r",shape=(n,3,2,8,3,2))[:,0,:,:,:,0]
    scores={}
    for name,sl in [("pooled",slice(None)),("4x22_3x33",slice(0,1)),("3x22_4x33",slice(1,2))]:
        y=x[:,sl]
        scores[name]=metric(y,np.ones(y.shape[1],dtype=np.int64),["A","B","H"])
    for k in ("net","tail"):
        for name,v in result[k].items():
            assert np.allclose(scores["pooled"][k][name],[v["point"],*v["ci95"]],rtol=0,atol=1e-10)
    return {"deck_seed":r["deck_seed"],"clusters":n,"hands_per_arm":n*16,"raw_sha256":r["data_sha256"],
            "A_B_H":"150M / 300M / hybrid (old at shared positive row, otherwise new)",
            "units":"Net BB/100 and lower-tail mean BB per hand. Arrays = [estimate, lower95, upper95].",
            "scores":scores,"hero11_support_by_arm_street":support(r)}

def engineering():
    stages={}
    for book,end in [(OLD,150000000),(NEW,300000000)]:
        job=book/"jobs/seed-11"; ck=job/f"checkpoint-{end}"; dest=book/f"exports/11/{end}"
        r=read(ck/"complete.json"); ex=read(dest/"policy.bin.export.json"); sign=read(dest/"validated.json")
        assert r==read(dest/"checkpoint.json")
        assert r["seed"]==11 and not r["teacher_used"] and not r["full"] and r["collisions"]==0 and r["iteration"]==end
        assert ex["mode"]=="average_or_uniform" and not ex.get("diagnostic_only",False)
        paths={"checkpoint_sha256":ck/"blueprint.bin","snapshot_sha256":ck/"snapshots.sum",
               "preflop_fill_sha256":ck/"preflop-fill.bin","extension_sha256":job/"extension.json",
               "config_sha256":job/"config.json","policy_sha256":dest/"policy.bin","protocol_sha256":book/"protocol.json"}
        verified={k:sha(p) for k,p in paths.items()}
        assert all(sign[k]==v for k,v in verified.items())
        assert all(ex[k]==v for k,v in verified.items() if k!="protocol_sha256")
        assert all(r[k]==v for k,v in verified.items() if k not in ("policy_sha256","protocol_sha256"))
        assert ex["street_identification"].startswith("with_avg identifies preflop")
        stages[str(end)]={"verified_sha256":verified, "snapshot_count":r["snapshot_count"],
          "last_snapshot_iteration":r["last_snapshot_iteration"],"player_traversals":r["player_traversals"],
          "infosets":r["infosets"],"allocated_preflop_rows":ex["counts_by_street"]["preflop"],
          "allocated_postflop_rows_all_streets":ex["postflop_unknown_street"],
          "trainer_threads":r["runtime_threads"],"collisions":r["collisions"],"store_full":r["full"]}
    job=NEW/"jobs/seed-11"
    ext=read(job/"extension.json")
    assert ext["parent_marker_sha256"]==sha(OLD/"jobs/seed-11/checkpoint-150000000/complete.json")
    assert ext["parent_extension_sha256"]==sha(OLD/"jobs/seed-11/extension.json")==sha(job/"parent-extension.json")
    mid=read(NEW/"exports/11/151032000/validated.json")
    restarts=[]
    for p in sorted(job.glob("native-*.log")):
        with p.open("r",encoding="utf8") as f:
            first=json.loads(f.readline()); last={}; marker=None
            for line in f:
                row=json.loads(line)
                if "stage_iterations" in row: marker=row
                last=row
        assert last["reason"]=="target" and not last["resource_halt"] and not last["store_full"]
        assert marker["iteration"]==last["finished_at"] and marker["seed"]==11
        start=last["finished_at"]-marker["stage_iterations"]
        assert 0 < first["progress"]-start<=256
        restarts.append(dict(start=start,end=last["finished_at"],initial_snapshot_count=first["snapshot_count"],
            final_snapshot_count=marker["snapshot_count"],infosets_at_restart=first["infosets"],
            average_trigger_calls_stage=marker["average_trigger_calls"],visits=marker["visits_by_street"],
            updates=marker["regret_update_calls_by_street"],log_sha256=sha(p)))
    assert [(s["start"],s["end"]) for s in restarts]==[(150000000,151032000),(151032000,300000000)]
    assert restarts[0]["initial_snapshot_count"]==stages["150000000"]["snapshot_count"]
    assert restarts[1]["initial_snapshot_count"]==mid["snapshot_count"]==restarts[0]["final_snapshot_count"]
    assert restarts[1]["final_snapshot_count"]==stages["300000000"]["snapshot_count"]
    fixture=read(NEW/"engineering/chain-qa/result.json")
    assert fixture["trainer_sha256"]==sha(NEW/"bin/zoom8_mccfr.exe") and fixture["full_and_reopened_raw_regrets_snapshot_sums_fill_identical"]
    return {"seed":11,"checkpoints":stages,"chain_from_parent":"actual parent complete.json and parent-extension.json checksums matched",
        "continuation_sessions":restarts,"serial_fixture":fixture,
        "caveats":["Native stage counters refer to that process only.","Bitwise reproducibility demonstrated in a separate single-thread fixture, not asserted for the 20-thread production run.","Exported allocated rows do not measure visits. Postflop stored rows cannot be split into three streets from the key alone."]}

def history():
    published=read(ROOT/"results/results.json")
    plan=read(ROOT/"protocol.json")
    r=read(ROOT/"replay/run.json")
    n=r["clusters"]
    assert [r["deck_seed"],n]==plan["new_streams"]["history_holdout"] and r["matchup_shape"]==[n,1,5,8]
    assert r["seeds"]==[11] and r["model_stages"]==[300000000,150000000,150000000] and r["model_seeds"]==[11,22,33]
    p=ROOT/"replay/data.bin"
    assert r["data_sha256"]==published["replay_sha256"]==sha(p) and p.stat().st_size==n*5*8*14*4
    x=np.memmap(p,dtype="<i4",mode="r",shape=(n,5,8,14))
    assert r["illegal_actions"]==r["settlement_errors"]==0
    counts=np.zeros(5,dtype=np.int64)
    for start in range(0,n,1024):
        y=x[start:start+1024]
        no=y[...,13]==0
        assert np.all(y[...,1][no]==y[...,2][no]) and np.all(y[...,4][no]==y[...,5][no])
        assert np.all(y[...,7][no]==y[...,8][no]) and np.array_equal(~no,y[...,12]>0)
        assert y[...,3:6].min()>=0 and y[...,3:6].max()<=1000 and y[...,6:].min()>=0 and y[...,13].max()<=3
        assert np.all(y[...,9]<=y[...,7]) and np.all(y[...,10]<=y[...,8]) and np.all(y[...,12]<=y[...,11]) and np.all(y[...,11]<=y[...,10])
        counts+=(~no).sum(axis=(0,2))
    groups={"all":slice(None),"synthetic":slice(0,3),"rank_price":slice(0,1),"budget":slice(1,2),
            "aggressive":slice(2,3),"foreign":slice(3,5)}
    scores={}
    for key,sl in groups.items():
        y=x[:,sl,:,:3]; scores[key]=metric(y,np.array([2,2,2,1,1])[sl],["pure","A","B"])
        main=published["groups"]["all"][key]; local=scores[key]
        for i,arm in enumerate(["pure","A","B"]):
            for field,ref in [("net","net_bb100_V6_A_B"),("tail","tail_bb_per_hand_V6_A_B")]:
                assert np.allclose(local[field][arm], main[ref][i],rtol=0,atol=1e-10)
        for k,m in [("B-A","B-A_bb100"),("B-pure","B-V6_bb100"),("A-pure","A-V6_bb100")]:
            assert np.allclose(local["net"][k],main[m],rtol=0,atol=1e-10)
        assert np.allclose(local["tail"]["B-A"],main["tail_B-A_bb_per_hand"],rtol=0,atol=1e-10)
    return {"raw_sha256":r["data_sha256"],"deck_seed":r["deck_seed"],"decks":n,"B_A_diverged_hands_per_lineup":counts.tolist(),"groups":scores}

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=["learning","history"])
    opt=cli.parse_args()
    if opt.mode=="history":
        save("history-independent.json",history())
    else:
        save("training-independent.json",engineering())
        for name,loc in [("learning-independent.json",ROOT/"learning"),("preview-independent.json",OUT/"v6-seed11-150m-300m-development-readout")]:
            save(name,learning(loc))
    print("verified",opt.mode)
