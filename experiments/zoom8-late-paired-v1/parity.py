"""Verify a candidate evaluator against the frozen seed-11, 2,009,000-iteration replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


REFERENCE_SHA256 = "ea8a959ae7b19a0343bc4e64daabee204d3af881054e5f3d6af4e072b13ce2fc"
FIELDS = ("rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag")
CLUSTERS, SEATS = 512, 8


def unique_members(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON member")
    return obj


def read_replay(path):
    digest = hashlib.sha256()
    records = {}
    clusters = {}
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line, object_pairs_hook=unique_members)
            kind = row["type"]
            if kind == "cluster":
                field, cluster = row["field"], row["cluster"]
                if field not in FIELDS or type(cluster) is not int or not 0 <= cluster < CLUSTERS:
                    raise ValueError("unexpected field or cluster")
                key = (field, cluster)
                if key in clusters:
                    raise ValueError("duplicate paired cluster")
                clusters[key] = row
            elif kind in ("protocol", "summary", "model_integrity") and kind not in records:
                records[kind] = row
            else:
                raise ValueError(f"unexpected or duplicate record type: {kind}")
    if len(records) != 3 or len(clusters) != len(FIELDS) * CLUSTERS:
        raise ValueError("replay incomplete")
    return records, clusters, digest.hexdigest()


def compare(expected, actual, location, ignore=()):
    # A copy of the authoritative replay binds every semantic member, including
    # the model and bucket digests and the position of each seat in the arrays.
    for key, value in expected.items():
        if key in ignore:
            continue
        if key not in actual or json.dumps(actual[key], sort_keys=True, allow_nan=False) != json.dumps(
                value, sort_keys=True, allow_nan=False):
            raise ValueError(f"replay differs in {location}/{key}")


def publish_new(receipt, result):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=receipt.parent,
                                     prefix=f".{receipt.name}.", delete=False) as stream:
        staged = Path(stream.name)
        try:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            staged.unlink(missing_ok=True)
            raise
    try:
        if os.name == "nt":
            os.rename(staged, receipt)  # Windows fails if the destination exists.
        else:
            os.link(staged, receipt)
    finally:
        staged.unlink(missing_ok=True)


def verify(reference, output, receipt):
    reference, output, receipt = map(Path, (reference, output, receipt))
    if receipt.exists():
        raise FileExistsError(receipt)
    wanted, truth, expected_sha = read_replay(reference)
    if expected_sha != REFERENCE_SHA256:
        raise ValueError("historical replay differs from the frozen published SHA256")
    got, replay, observed_sha = read_replay(output)
    compare(wanted["protocol"], got["protocol"], "protocol")
    compare(wanted["model_integrity"], got["model_integrity"], "model_integrity")
    compare(wanted["summary"], got["summary"], "summary", ignore=("seconds", "query_latency_ns"))
    for key, expected in truth.items():
        compare(expected, replay[key], f"cluster {key}")
    result = dict(equal=True, reference_sha256=expected_sha, output_sha256=observed_sha,
                  clusters=CLUSTERS, fields=len(FIELDS), hero_rotations=SEATS,
                  full_hands_checked=CLUSTERS*len(FIELDS)*SEATS)
    publish_new(receipt, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "output", "receipt"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    verify(args.reference, args.output, args.receipt)
    print("Historical parity passed for all 12,288 hands.")
