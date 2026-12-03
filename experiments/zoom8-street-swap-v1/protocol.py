"""Seal the inputs and the decision for the preflop/postflop swap before evaluating hybrids."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT / "experiments/zoom8-late-paired-v1"
GENERATED = ROOT / "experiments/generated"
OLD_RAW = GENERATED / PREVIOUS.name
OUTPUT = GENERATED / HERE.name


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def prepare():
    prior = read(PREVIOUS/"freeze.json")
    results = read(PREVIOUS/"result.json")
    assert sha(PREVIOUS/"freeze.json") == results["freeze_sha256"]
    assert [s["stage"] for s in prior["models"]] == [1_000_000, 2_009_000]
    assert all(s["seed"] == 11 for s in prior["models"])
    previous = {}
    for label in ("early", "late", "controls"):
        data = OLD_RAW/(label+".jsonl")
        digest = sha(data)
        assert digest == results["receipts"][label]["raw_sha256"] == read(OLD_RAW/(label+".ok.json"))["raw_sha256"]
        previous[label] = dict(file=str(data), sha256=digest)
    models = {}
    for arm, spec in zip(("early","late"), prior["models"], strict=True):
        m = read(spec["manifest"])
        assert sha(spec["manifest"]) == spec["sha256"]
        assert m["completed_boundary"] == spec["stage"] and m["seed"] == 11
        assert m["game"] == prior["config"]["game"] and m["sizing"] == prior["config"]["sizing"]
        models[arm] = {k:spec[k] for k in ("stage","manifest","sha256","seed")}
        models[arm].update(preflop_history={k:m["storage_archive"][k] for k in ("path","format","sha256")},
                           postflop_average={k:m["post_model"][k] for k in ("path","sha256")})
    label = "eightzoom-street-swap-v1|fixed-before-hybrids|independent-confirmation|2026-12-03"
    new_deck = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],"big")
    assert new_deck != prior["deck_seed"]
    freeze = dict(clusters=prior["clusters"], seed=11, deck_seed=prior["deck_seed"], fields=prior["fields"],
        models=models, buckets=prior["buckets"], config=prior["config"], previous_data=previous,
        previous_freeze_sha256=results["freeze_sha256"], previous_result_sha256=sha(PREVIOUS/"result.json"),
        stages=dict(early=["early","early"],late_pre=["late","early"],late_post=["early","late"],late=["late","late"]),
        primary="Full-hand net payoff in original BB/100, 200 ticks per BB; average equally over the eight Hero positions and three frozen synthetic opponent sources. Common deal and action uniforms, fixed seed 11, no search or training.",
        inference="Two-sided paired 95% normal intervals using independently dealt clusters. Positions and fields within a cluster remain paired. Contrasts descriptive conditional on a training seed; do not claim independent confirmation on reused deals.",
        effects="A early/early, B late/early, C early/late, D late/late. Report B-A, D-C, C-A, D-B, D-B-C+A. Symmetric pre=(B-A+D-C)/2, post=(C-A+D-B)/2. Attribute by rerunning the entire hand under each combination; report uncertainty of both components and their differences.",
        integrity="Replay pure endpoints for technical verification against all prior integer returns and rake, decision categories and rules. Use identical missing/empty handling, no other strategy fallback. Compare preflop decision counts between arms sharing preflop. Report aggregate and per-source four-street coverage.",
        practical_bb100=25, selection="For each hybrid vs A, overall point >=25 and lower>0; rank_price_tree gain lower>0 (report vs D as well); categorical_spend_budget point >=0 vs A and lower>0 vs D; no source with upper<0 vs A; overall hybrid-minus-fold upper>=0; original CVaR10 rule NO_OBSERVED_REGRESSION. These screen for an independent test and do not establish equal performance. Choose the higher overall point if both qualify; fixed tie break late_pre.",
        confirmation=dict(deck_seed_label=label,deck_seed=new_deck,clusters=prior["clusters"],
            stop="If neither hybrid qualifies do not access this deck. For one preselected hybrid evaluate against A, D and fold on all fresh clusters exactly once, no tuning. Same gates plus categorical-vs-A lower >=0 for confirmed restoration; unresolved if precision insufficient. No generalization across training seeds established."),
        stopping="Finish all 17,408 diagnostic clusters. No stopping based on interim returns. Abort on integrity, legality or settlement failure, system available RAM below 4 GiB, or disk below 50 GiB; safe reruns retain the same protocol.",
        costs=dict(new_training=0,search=False,paid_api_usd=0))
    publish(HERE/"freeze.json",freeze)


if __name__ == "__main__":
    prepare()
