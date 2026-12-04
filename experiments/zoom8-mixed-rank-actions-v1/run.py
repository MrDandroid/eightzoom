"""Freeze new iid development deals and diagnose the original V2 late average vs rank_price_tree."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import random
import subprocess
import sys


HERE=Path(__file__).resolve().parent
EXP=HERE.parent
ROOT=EXP.parent
OUT=EXP/"generated"/HERE.name
OLD=EXP/"zoom8-mixed-v2-street-attribution"
V1=EXP/"zoom8-mixed-holdout-v1"
sys.path.insert(0,str(OLD))
from protocol import check,mix,publish,read,sha
from runner import ORIGINAL,run_one

COUNT=2048
SEEDS=(11,22,33)


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    roots=set()
    orbits=set()
    for prior in ("zoom8-mixed-holdout-v1","zoom8-mixed-holdout-v2","zoom8-mixed-v2-street-attribution",
                  "zoom8-mixed-bank-judge-v3"):
        for phase in ("dev","confirm"):
            path=OUT.parent/prior/(phase+".json")
            if not path.exists():continue
            r=read(path)
            for c,s in enumerate(r["stacks"]):
                orbits.add(tuple(sorted(s)))
                roots.add(r["deck_seed"]^mix(c))
    domain=lambda k:int.from_bytes(sha256((f"eightzoom/{HERE.name}/"+k).encode()).digest()[:8],"big")
    d=domain("decks")
    rng=random.Random(domain("layouts"))
    s=[[rng.randint(10000,60000) for _ in range(8)] for _ in range(COUNT)]
    for c,v in enumerate(s):
        key=tuple(sorted(v))
        check(key not in orbits and d^mix(c) not in roots,"preexisting deck/layout")
        orbits.add(key);roots.add(d^mix(c))
    publish(OUT/"dev.json",dict(stacks=s,deck_seed=d,kind="iid-ticks-per-seat-10000-60000"))
    old=read(EXP/"zoom8-mixed-holdout-v2/receipts/freeze.json")
    selected={k:old[k] for k in ("models","game","sizing","buckets","bucket_hashes")}
    publish(OUT/"freeze.json",dict(**selected,version=HERE.name,layouts_sha256={"dev":sha(OUT/"dev.json")},
            training_seeds=list(SEEDS),raw_model_kind="original V2 late conventional average",native_judge_sha256=sha(ORIGINAL),
            diagnostic_driver_sha256=sha(HERE/"driver.rs"),clusters=COUNT,opponents=["rank_price_tree"],
            units="net BB/100, one BB = 200 ticks. Average 8 rotations and 3 fixed seed effects inside deal before paired CI.",
            passive="free check else fold",source="matched=allocated row with nonzero average, unsupported=empty or absent",
            intervention="Replace every eligible selected action on the resulting trajectory until settlement. Always retain other late policy choices and common action RNG.",
            factors="All 16 four-street passive coalitions plus 2x2 matched/unsupported-pass; exact Shapley decompositions. Smallest nonallin abstract raise replaces a shove only when one exists. Paid call includes short allin calls. Free bet checks and priced raise calls are separate experiments. Effects of independent interventions are not summed.",
            accounting="Positive gross paid incl excess. Pot award excludes uniquely unmatched refund. Final street is last actual decision by anyone; no-decision runouts do not move it to river. Fold-by-street records when Hero folded; fifth bin survived to payout.",
            multiplicity="Exploratory paired 95% CIs; family-wise Bonferroni sensitivity for intervention contrasts. Development only; no tuning or promotion."))


def build():
    source=V1/"src/main.rs"
    lock=read(EXP/"zoom8-mixed-holdout-v2/receipts/version-lock.json")
    check(sha(source)==lock["source_sha256"]["zoom8-mixed-holdout-v1/src/main.rs"],"frozen helper changed")
    text=source.read_text(encoding="utf8")
    shared=text[:text.index("fn exclusions(")]+text[text.index("fn learned("):text.index("struct Policy<")]
    build=OUT/"build"
    (build/"src").mkdir(exist_ok=True,parents=True)
    (build/"src/main.rs").write_text(shared+(HERE/"driver.rs").read_text(encoding="utf8"),encoding="utf8")
    cargo=(V1/"Cargo.toml").read_text(encoding="utf8").replace("mixed_holdout_judge","mixed_rank_actions")
    cargo=cargo.replace("../../learning/zoom8_mccfr",(ROOT/"learning/zoom8_mccfr").as_posix())
    (build/"Cargo.toml").write_text(cargo,encoding="utf8")
    target=OUT.parent/"zoom8-mixed-v2-street-attribution-build"/"target"
    subprocess.run(["cargo","build","--offline","--release","-j","3","--manifest-path",build/"Cargo.toml",
                    "--target-dir",target],check=True)
    return target/"release/mixed_rank_actions.exe"


def run():
    prepare()
    exe=build()
    freeze=OUT/"freeze.json"
    os.environ["RAYON_NUM_THREADS"]="2"
    for arm in ("fold",*(f"late-{s}" for s in SEEDS)):
        print("Frozen reference",arm,flush=True)
        run_one(ORIGINAL,["eval",freeze,"dev",COUNT,arm],OUT/f"official-{arm}.jsonl")
    for s in SEEDS:
        print("Controlled action replays",s,flush=True)
        run_one(exe,[freeze,s],OUT/f"seed-{s}.jsonl")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--freeze-only",action="store_true")
    args=p.parse_args()
    if args.freeze_only:prepare()
    else:run()
