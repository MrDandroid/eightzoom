"""Freeze a diagnostic decomposition of the rank/price opponent losses."""
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = HERE.parent/"zoom8-multiseed-payoff-v1"
OUTPUT = HERE.parent/"generated"/HERE.name
OLD_ID = "fffcac8e4fe4863139c9463936bd363689bdf8c62fca7130528321a5b77612d8"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def publish(path, value):
    with Path(path).open("x", encoding="utf8", newline="\n") as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write("\n")


def external(path, name):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare():
    if sha(PRIOR/"freeze.json") != OLD_ID:
        raise ValueError("previous experiment changed")
    old = read(PRIOR/"freeze.json")
    verified = read(PRIOR/"verified.json")
    old_run = read(PRIOR/"run.json")
    if not verified["accepted"] or sha(PRIOR/"verified.json") != old_run["verified_sha256"]:
        raise ValueError("bad parent receipt")
    models = []
    for m in old["models"]:
        key = f"seed-{m['seed']}-{m['stage']}/fresh.jsonl"
        reference = OUTPUT.parent/PRIOR.name/"raw"/key
        if sha(reference) != verified["raw_sha256"][key] or sha(m["manifest"]) != m["sha256"]:
            raise ValueError("reference or manifest changed")
        models.append(dict(seed=m["seed"],stage=m["stage"],manifest=m["manifest"],sha256=m["sha256"],
                           reference_file=str(reference),reference_sha256=sha(reference)))
    label = "eightzoom-rank-loss-attribution-v1|2026-12-04|first-action-probes|new-common-deals"
    deck = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],"big")
    n = 8192
    roots = external(HERE.parent/"zoom8-single-raise-budget-v1/protocol.py","previous_deck_seal").deal_inputs
    fresh_roots = roots(deck,n)
    excluded = {int(k):v for k,v in old["earlier_schedules"].items()}
    excluded[old["deck_seed"]] = old["clusters"]
    if len(fresh_roots) != n or any(fresh_roots & roots(s,k) for s,k in excluded.items()):
        raise ValueError("overlap with earlier evaluation")
    sealed = dict(version=HERE.name,models=models,buckets=old["buckets"],config=old["config"],fields=old["fields"],
        field_index=0,opponent=old["fields"][0],seeds=old["seeds"],stages=old["stages"],
        replay_clusters=old["clusters"],replay_deck_seed=old["deck_seed"],
        fresh_clusters=n,fresh_deck_seed=deck,fresh_deck_label=label,excluded_prior_schedules=excluded,
        previous_freeze_sha256=OLD_ID,previous_result_sha256=old_run["result_sha256"],
        probes=["raise_to_passive","call_to_fold","fold_to_call","check_to_small_raise","allin_to_small_raise"],
        fallback=["unsupported_check_fold","matched_check_fold","unsupported_check_call"],
        family_tests=23,
        baseline="Full terminal net after rake in original BB/100. Identify street of last actual action, Hero's last action, "
                 "and amount paid per street and action. Separate forced postings, returns/awards, and folding. Reproduce on original decks "
                 "for both 500k and 1M for each seed; this accounting does not by itself assign decision value.",
        experiment="Rank/price opponent field index 0. Use native visible state, action uniform, positions and pure frozen checkpoint. "
                   "From the baseline, fork separately for the FIRST eligible Hero decision per (street,probe) and resume identical model; "
                   "for check or all-in size switches choose the smallest legal non-all-in raise. Other hands have zero delta. "
                   "Separate whole-hand source switches modify all applicable postflop Hero decisions, including on newly reached paths. "
                   "Preserve native treatment of empty/missing before a test intervention and distinguish both from informed matches.",
        inference="Mean over three fixed trained seeds and eight Hero positions per independent deal, in BB/100; also report by seed. "
                  "Integer baseline+paired returns; no pooling of discovery and confirmation. 1M confirmatory family consists of 20 local "
                  "single-action probes and 3 whole-postflop treatment arms; use simultaneous two-sided 95% Bonferroni intervals with "
                  "divisor 23 on new deals and require matching direction on original deals. Conditional, support, size and stage details descriptive. "
                  "Distinct arms can concern the same hand; do not sum their effects to explain total losses.",
        decision="An exact mismatch in input identity, state/action, terminal payment, or baseline reproduction is a wiring/error lead. "
                 "A robust benefit replacing otherwise legal fallback choices identifies a policy-design weakness under this opponent; "
                 "a robust benefit changing an informed action is evidence about learned strategy, not a trainer arithmetic error. "
                 "Compare coverage and losses from 500k to 1M; these cannot establish convergence or predict when further training will cure a defect.",
        limits=dict(training=False,search=False,paid_api_usd=0,min_available_gib=4,min_free_disk_gib=50))
    dest = HERE/"freeze.json"
    if not dest.exists():
        publish(dest,sealed)
    elif read(dest) != json.loads(json.dumps(sealed)):
        raise ValueError("existing frozen protocol differs")
    print(sha(dest), flush=True)


if __name__ == "__main__":
    prepare()
