"""Freeze the old decks, untouched confirmation, estimand and selection before any simulation."""
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = HERE.parent / "zoom8-street-swap-v1"
OUTPUT = HERE.parent / "generated" / HERE.name
GOLD = "44d876e3e71df9dde7e10eff0216486850c97ff893d9cd392f9ad78817897e33"
GROUPS = ["unopened", "limped", "single_raise", "reraised"]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def publish(path, data):
    with Path(path).open("x", encoding="utf8", newline="\n") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def prepare():
    if sha(OLD / "freeze.json") != GOLD:
        raise ValueError("prior protocol changed")
    prior = read(OLD / "freeze.json")
    label = "eightzoom-preflop-first-divergence-v1|2026-12-04|single-independent-confirmation|seed11"
    deck = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big")
    if deck in (prior["deck_seed"], prior["confirmation"]["deck_seed"]):
        raise ValueError("deck collision")
    frozen = {key: prior[key] for key in ("clusters","seed","deck_seed","fields","models","buckets","config","previous_data")}
    frozen.update(
        previous_freeze_sha256=GOLD, groups=GROUPS,
        design="Same 8 rotations and three fields in both phases. Until first sampled Hero preflop action divergence, same state, legal menu and same native action uniform for both models. At first divergence force early or late action; use late strategy everywhere thereafter, including subsequent preflop decisions. Pair deal and native action tapes. Score late minus forced-early net of rake in original BB.",
        group_definition="Count voluntary raises before the fork; 0 plus no prior voluntary paid call = unopened, 0 plus such a call = limped, 1 = single_raise, >=2 = reraised. Blinds, forced live straddle and free checks are excluded. Count each Hero hand at most once.",
        selection="On old deals choose exactly one group with largest absolute equally source-weighted signed BB/100 contribution per ALL hands. Ties in frozen group order. Zero effect across all groups or integrity failure: stop. No outcome-based sample extension or intervention.",
        estimation="Common-uniform first differing sampled action under late continuation. All other hands contribute zero to each group. Mean per-deal cluster across all eight positions and three fields (within a field: eight). Two-sided paired normal 95% intervals over independent deals. Conditional effects descriptive. Categories sum only within this first-decision estimand.",
        confirmation=dict(deck_seed_label=label, deck_seed=deck, clusters=prior["clusters"],
            rule="Lock selected group and discovery result hash before reading the new decks. Test that group once. Direction replicates if holdout overall 95% interval excludes zero on the discovery side. Report all three source intervals; confirm rank versus categorical tradeoff only if both exclude zero in opposite directions matching discovery. No tuning or model promotion. Positions, action/size transitions, auxiliary contrasts exploratory."),
        integrity="Frozen model input identities, original late lane must match all development net returns and rake for every hand; validate legal actions, no-fork equality, counts and classification. Refuse fresh phase if verification or selection fails.",
        safety=dict(system_available_gib_min=4, free_disk_gib_min=50, training=False, paid_api_usd=0),
    )
    dest = HERE / "freeze.json"
    if dest.exists():
        if read(dest) != frozen:
            raise ValueError("refusing to modify an existing freeze")
    else:
        publish(dest, frozen)
    print(sha(dest), flush=True)


if __name__ == "__main__":
    prepare()
