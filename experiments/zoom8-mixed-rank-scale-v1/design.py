"""Freeze a fresh IID 50–300BB dose-response test independently of the three training runs."""
import hashlib
import importlib.util
from pathlib import Path
import random
import sys

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
G=EXPS/"generated"
OUT=G/HERE.name
V1=EXPS/"zoom8-mixed-holdout-v1"
V2=EXPS/"zoom8-mixed-holdout-v2"
sys.path.insert(0,str(V1))
from protocol import GAME,SIZING,SEEDS,FIELDS,check,publish,read,sha
from reference import mix

spec=importlib.util.spec_from_file_location("prior_mixed_v2_binding",V2/"design.py")
v2=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
STAGES=(262144,1048576,4194304)
N=6144
TRAIN=G/"zoom8-mixed-rank-training-dose-v1"
JUDGE=G/"zoom8-mixed-judge-build-v2/release/mixed_holdout_judge.exe"
JUDGE_SHA="99b3a73b37e7121085ed3dbedb65ba83d4def00c9379ab670a240c6a9b8ae81e"


def domain(phase,kind):
    return int.from_bytes(hashlib.sha256(f"eightzoom/mixed-rank-dose/v1/{phase}/{kind}".encode()).digest()[:8],"big")


def identity(schedule):
    return ({tuple(sorted(v)) for v in schedule["stacks"]},
            {schedule["deck_seed"]^mix(c) for c in range(len(schedule["stacks"]))})


def design(out=OUT):
    out.mkdir(parents=True,exist_ok=True)
    orbits=set()
    roots=v2.old_rootset()
    prior={}
    saved=[(s,k) for s in ("zoom8-mixed-holdout-v1","zoom8-mixed-holdout-v2","zoom8-mixed-bank-judge-v3")
           for k in ("dev","confirm")]
    saved.extend([("zoom8-mixed-v2-street-attribution","dev"),("zoom8-bank-judge-engineering-v3","dev")])
    saved.extend((s,"smoke") for s in ("zoom8-mixed-judge-smoke","zoom8-mixed-v2-judge-smoke-v1","zoom8-mixed-v2-judge-smoke-v2"))
    for s,k in saved:
        path=G/s/(k+".json")
        frozen=G/s/("fixture.json" if k=="smoke" else "freeze.json")
        digest=sha(path)
        check(digest==read(frozen)["layouts_sha256"][k],"previous stack/deck file changed")
        prior[s+"/"+k]=digest
        cs,ds=identity(read(path))
        roots.update(ds)
        orbits.update(cs)
    rank_rng=random.Random(4915735217897952865)
    rank_actions=dict(deck_seed=16675323187180315747,
                      stacks=[[rank_rng.randint(10000,60000) for _ in range(8)] for _ in range(2048)])
    cs,ds=identity(rank_actions)
    orbits.update(cs)
    roots.update(ds)
    excluded=len(orbits)
    layouts={}
    # A single unused engineering sentinel supplies the legacy native exclusion command's
    # dev input without playing even one handshake deal before the frozen test.
    for phase,size in (("dev",1),("confirm",N)):
        rng=random.Random(domain(phase,"stacks"))
        doc=dict(phase=phase,deck_seed=domain(phase,"decks"),
                 stacks=[[rng.randint(10000,60000) for _ in range(8)] for _ in range(size)])
        cs,ds=identity(doc)
        check(len(cs)==len(ds)==size and not(cs&orbits or ds&roots),"rank-scale holdout collision")
        orbits.update(cs)
        roots.update(ds)
        path=out/(phase+".json")
        publish(path,doc)
        layouts[phase]=sha(path)
    obj=dict(version=HERE.name,game=GAME,sizing=SIZING,seeds=list(SEEDS),fields=list(FIELDS),
        early_iteration=262144,late_iteration=4194304,stages=list(STAGES),prior_horizon=262144,
        layout_population="Each of eight seats iid inclusive integer ticks [10000,60000]; independent deck per cluster. All eight Hero positions and the same seven frozen opponent policies per field.",
        deals=N,training_sha256=sha(TRAIN/"protocol.json"),prior_schedules=prior,
        excluded_prior_unique_stack_multisets=excluded,layouts_sha256=layouts,
        rank_action_domain=dict(deck_seed=rank_actions["deck_seed"],layout_rng=4915735217897952865,clusters=2048),
        design="Only the 6144 registered confirmation clusters are played, once. No optional stopping, new blind or policy edits. The 262144 models share the same new long horizon; previous short-H end models included solely as scheduling control. Other model differences from parallel stochastic training mean this control cannot uniquely identify a scheduler effect.",
        rank_inference="The two rank-field adjacent stage changes form one Bonferroni family, each paired two-sided 97.5% CI (simultaneous at least 95%). All three fixed training seeds and eight Hero seats inside one independent deal. Five additional registered change views 95% descriptive per subgroup; 3 other field/pooled x 2 adjacent contrasts also receive simultaneous Bonferroni6 intervals. Absolute field returns against zero and paired versus fold, tail changes, depth and other seed estimates reported separately.",
        full_server="Technical consideration requires latest absolute rank and rank-minus-fold lower bounds (95%) above zero, both adjacent rank adjusted CIs above zero, last improvement at least +25 BB/100, >=2 seed gains, positive budget/LAG absolute lower bounds, pooled 262144-to-final useful gain and no reliable source or lower-tail decline. Mixed IID only; full server additionally needs independent boundary/interior confirmation and a measured local hardware limitation/economic approval.",
        staged_paid="Above both adjacent rank trends with latest rank vs fold 95% lower > -25; two out of three rank-positive seeds for latest increment, latest rank point increment >=+25. Existing pooled >=25 and 97.5% lower>0, no significant any-source or tail decline and nonnegative tail point across full stage span, all four streets supported; budget and LAG absolute lower >0. Only if a specific workload cannot be run locally at acceptable cost, independently quoted and approved. No spend here.",
        local="Latest rank gain point >=25, adjusted lower>0, >=2 positive seeds plus total rank growth lower>0; pooled tail upper>=0 and no evidence the now-profitable non-rank sources fell below absolute zero. If outside fields exhibit a reliable stage decline report legacy gate failed independently. Supplying enough compute never guarantees further improvement.",
        guards="No paid services. Remain above 4 GiB available RAM and 50 GiB disk. Exclude all historical reserved fixture/deal-layout roots, rank-action domain and 12,582,912 training root multisets before playing new outcomes.")
    publish(out/"design.json",obj)
    return obj


def bind(out,path):
    f=design(out)
    controls=read(V2/"receipts/freeze.json")
    b=read(path)
    check(b["planned_iterations"]==STAGES[-1] and set(b["seeds"])=={str(s) for s in SEEDS},"training manifest/horizon")
    models={}
    for s in SEEDS:
        old=controls["models"][f"late-{s}"]
        check(sha(Path(old["file"]))==old["sha256"],"archived short-horizon control changed")
        models[f"short-{s}"]=old
        config=b["seeds"][str(s)]
        for n in STAGES:
            cfg,meta=v2.provenance(config,s,str(n),n,STAGES[-1],v2.VERSION)
            check(cfg["bucket_hashes"]==controls["bucket_hashes"] and Path(cfg["buckets"]).resolve()==Path(controls["buckets"]).resolve(),
                  "rules/buckets drifted")
            models[f"at{n}-{s}"]=meta
    obj=dict(**f,models=models,buckets=controls["buckets"],bucket_hashes=controls["bucket_hashes"],
             design_sha256=sha(out/"design.json"),training_bind_sha256=sha(path))
    publish(out/"freeze.json",obj)
    return obj


if __name__=="__main__":
    design()
    print(sha(OUT/"design.json"))
