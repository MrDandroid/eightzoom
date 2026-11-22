"""Descriptive uniform-legal action comparison, separate from frozen admission."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from public_range_score import AXES, Group, forecast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wire", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    groups = defaultdict(Group)
    with args.wire.open("rb") as stream:
        classes = json.loads(next(stream))["action_classes"]
        for line in stream:
            row = json.loads(line)
            if row["kind"] != "public_action":
                continue
            meta = row["meta"]
            legal = [p > 0 for p in row["models"]["unconditioned_population"]]
            baseline = [float(allowed) / sum(legal) for allowed in legal]
            predictions = {
                "candidate": forecast(row["models"]["candidate"], row["label"], False, ()),
                "uniform_legal": forecast(baseline, row["label"], False, ()),
            }
            for axis, value in [("overall", "all")] + [(a, meta[a]) for a in AXES]:
                groups[axis, str(value)].add(meta["session"], meta["player"], predictions, "uniform_legal")
    data = {}
    for (axis, value), group in sorted(groups.items()):
        data.setdefault(axis, {})[value] = group.report(classes, False)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump({"purpose": "Supplementary uniform-legal comparison; frozen admission unchanged", "scores": data},
                  stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
