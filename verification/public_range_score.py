"""Score synthetic action probabilities and private ranges from the frozen JSONL wire."""

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path


AXES = ("split", "source", "style", "seen", "profile_state", "position", "street", "action", "size", "depth")
CALIBRATION_BINS = 10
CREDIBLE_LEVELS = (0.50, 0.90, 0.95)
PROBABILITY_TOL = 1e-9
MIN_GATE_ROWS = 50
MIN_GATE_SESSIONS = 20
CARD_COMBOS = [(a, b) for b in range(1, 52) for a in range(b)]
BASELINES = {
    "conditional_action": "without_player_profile",
    "public_action": "unconditioned_population",
    "private_combo": "board_uniform",
}


@dataclass
class CalibrationBin:
    count: int = 0
    predicted: float = 0.0
    observed: float = 0.0

    def add(self, p, y):
        self.count += 1
        self.predicted += p
        self.observed += y

    def report(self):
        return {
            "n": self.count,
            "mean_confidence": self.predicted / self.count if self.count else None,
            "frequency": self.observed / self.count if self.count else None,
        }


def bins():
    return [CalibrationBin() for _ in range(CALIBRATION_BINS)]


def calibration_report(buckets):
    n = sum(b.count for b in buckets)
    return {
        "ece": sum(abs(b.predicted - b.observed) for b in buckets) / n if n else None,
        "bins": [b.report() for b in buckets],
    }


def bin_index(p):
    return min(CALIBRATION_BINS - 1, int(p * CALIBRATION_BINS))


@dataclass
class ForecastScore:
    count: int = 0
    log_loss: float = 0.0
    brier: float = 0.0
    accuracy: int = 0
    zero_label_mass: int = 0
    top: list = field(default_factory=bins)
    outcomes: dict = field(default_factory=lambda: defaultdict(bins))
    credible: list = field(default_factory=lambda: [0.0] * len(CREDIBLE_LEVELS))

    def add(self, score):
        self.count += 1
        self.log_loss += score["log_loss"]
        self.brier += score["brier"]
        self.accuracy += score["accuracy"]
        self.zero_label_mass += score["zero_label_mass"]
        top = score["confidence"]
        self.top[bin_index(top)].add(top, score["accuracy"])
        for index, probability, label in score["classes"]:
            self.outcomes[index][bin_index(probability)].add(probability, label)
        for i, value in enumerate(score["credible"]):
            self.credible[i] += value

    def report(self, classes, is_range):
        return {
            "n": self.count,
            "log_loss": self.log_loss / self.count,
            "multiclass_brier": self.brier / self.count,
            "top_accuracy": self.accuracy / self.count,
            "true_label_at_zero": self.zero_label_mass,
            "top_calibration": calibration_report(self.top),
            "action_calibration": ({classes[i]: calibration_report(covered)
                                    for i, covered in sorted(self.outcomes.items())}
                                   if not is_range else None),
            "posterior_credible_set_coverage": (dict(zip(
                map(str, CREDIBLE_LEVELS), (s / self.count for s in self.credible)
            )) if is_range else None),
        }


def forecast(probabilities, label, is_range, board):
    required = len(CARD_COMBOS) if is_range else 7
    if len(probabilities) != required or not 0 <= label < required:
        raise ValueError("invalid probability vector width or true class")
    if any(not math.isfinite(p) or not 0 <= p <= 1 + PROBABILITY_TOL for p in probabilities):
        raise ValueError("non-finite/out-of-range probability")
    if abs(math.fsum(probabilities) - 1) > PROBABILITY_TOL:
        raise ValueError("probabilities do not sum to one")
    if is_range:
        if (len(board) not in (0, 3, 4, 5) or len(set(board)) != len(board)
                or not all(isinstance(c, int) and 0 <= c < 52 for c in board)):
            raise ValueError("invalid public board")
        public = set(board)
        if public.intersection(CARD_COMBOS[label]):
            raise ValueError("true synthetic label overlaps board")
        if any(p > PROBABILITY_TOL and (a in public or b in public)
               for p, (a, b) in zip(probabilities, CARD_COMBOS, strict=True)):
            raise ValueError("board-blocked combo has reported mass")
    picked = max(range(required), key=probabilities.__getitem__)
    true = probabilities[label]
    credible = []
    if is_range:
        before = math.fsum(p for p in probabilities if p > true + PROBABILITY_TOL)
        tied = math.fsum(p for p in probabilities if abs(p - true) <= PROBABILITY_TOL)
        # Fractional membership avoids assigning arbitrary advantage to a
        # card ID when a credible set cuts a block of tied probabilities.
        credible = [min(1., max(0., (level - before) / tied)) if tied else 0.
                    for level in CREDIBLE_LEVELS]
    return {
        "log_loss": -math.log(max(1e-15, true)),
        "brier": math.fsum(p * p for p in probabilities) + 1 - 2 * true,
        "confidence": probabilities[picked],
        "accuracy": int(picked == label),
        "zero_label_mass": int(true == 0),
        "credible": credible,
        "classes": ([] if is_range else
                    [(i, p, int(i == label)) for i, p in enumerate(probabilities)]),
    }


@dataclass
class Pair:
    sessions: dict = field(default_factory=lambda: defaultdict(lambda: [0, 0.0, 0.0]))
    player_sessions: dict = field(default_factory=lambda: defaultdict(lambda: [0, 0.0, 0.0]))

    def add(self, session, candidate, baseline, player=None):
        changes = [1, candidate["log_loss"] - baseline["log_loss"],
                   candidate["brier"] - baseline["brier"]]
        for group in (self.sessions[session], self.player_sessions[session, player]):
            for i, change in enumerate(changes):
                group[i] += change

    def report(self):
        rows = list(self.sessions.values())
        players = list(self.player_sessions.values())
        n = sum(row[0] for row in rows)

        def interval(index):
            value = math.fsum(row[index] for row in rows) / n
            def half_width(clusters):
                k = len(clusters)
                if k < 2:
                    return None
                variance = math.fsum((row[index] - row[0] * value) ** 2 for row in clusters)
                return 1.96 * math.sqrt(variance * k / (k - 1)) / n

            widths = [half_width(rows), half_width(players)]
            half = max(widths) if None not in widths else None
            return {"mean": value, "lower95": value - half if half is not None else None,
                    "upper95": value + half if half is not None else None}

        return {"session_clusters": len(rows), "player_session_clusters": len(players),
                "log_loss": interval(1), "brier": interval(2)}


@dataclass
class Group:
    models: dict = field(default_factory=lambda: defaultdict(ForecastScore))
    comparison: Pair = field(default_factory=Pair)

    def add(self, session, player, predictions, baseline):
        for model, score in predictions.items():
            self.models[model].add(score)
        self.comparison.add(session, predictions["candidate"], predictions[baseline], player)

    def report(self, classes, is_range):
        return {
            "models": {name: score.report(classes, is_range) for name, score in self.models.items()},
            "candidate_minus_baseline": self.comparison.report(),
        }


def improvement(scores):
    gates = []
    for split in ("unseen_player_test", "held_source_test"):
        for kind, metric in (("public_action", "log_loss"), ("public_action", "brier"),
                             ("private_combo", "log_loss")):
            bucket = scores.get(kind, {}).get("split", {}).get(split)
            if bucket is None:
                gates.append({"split": split, "kind": kind, "metric": metric,
                              "status": "INCONCLUSIVE", "reason": "missing held-out forecast cohort"})
                continue
            n = bucket["models"]["candidate"]["n"]
            paired = bucket["candidate_minus_baseline"]
            interval = paired[metric]
            if n < MIN_GATE_ROWS or paired["session_clusters"] < MIN_GATE_SESSIONS:
                status, reason = "INCONCLUSIVE", "insufficient sampled forecasts or sessions"
            elif interval["upper95"] is not None and interval["upper95"] < 0:
                status, reason = "PASS", "upper paired bound supports lower loss"
            elif interval["lower95"] is not None and interval["lower95"] > 0:
                status, reason = "FAIL", "lower paired bound supports higher loss"
            else:
                status, reason = "INCONCLUSIVE", "paired interval does not separate from zero"
            gates.append({"split": split, "kind": kind, "metric": metric, "status": status,
                          "reason": reason, "n": n, "session_clusters": paired["session_clusters"],
                          "player_session_clusters": paired["player_session_clusters"],
                          "candidate_minus_baseline": interval})
    statuses = {gate["status"] for gate in gates}
    overall = "PASS" if statuses == {"PASS"} else "FAIL" if "FAIL" in statuses else "INCONCLUSIVE"
    return {"status": overall, "minimum_rows": MIN_GATE_ROWS, "minimum_sessions": MIN_GATE_SESSIONS,
            "gates": gates}


def calculate(path):
    groups = defaultdict(Group)
    validated = defaultdict(int)
    identities_by_session = {}
    seen_ids = set()
    unseen_ids = set()
    kinds_per_event = defaultdict(set)
    digest = sha256()
    classes = None
    with path.open("rb") as wire:
        for number, line in enumerate(wire, start=1):
            digest.update(line)
            try:
                row = json.loads(line)
                kind = row["kind"]
                if number == 1:
                    if kind != "header" or row["format"] != "zoom8-public-range-wire-v1":
                        raise ValueError("missing frozen wire header")
                    if row["showdown_propensity_known"]:
                        raise ValueError("this scorer applies no inverse-propensity adjustment")
                    classes = row["action_classes"]
                    if len(classes) != 7 or len(set(classes)) != 7:
                        raise ValueError("action order/classes schema")
                    continue
                meta = row["meta"]
                baseline = BASELINES[kind]
                label = row["label"]
                is_range = kind == "private_combo"
                if not is_range and classes[label] != meta["action"]:
                    raise ValueError("true class and grouping action disagree")
                if set(row["models"]) != {"candidate", baseline}:
                    raise ValueError("missing or unexpected action/range model")
                session = meta["session"]
                identity = (meta["source"], meta["style"], meta["split"], meta["chronological_session"])
                prior = identities_by_session.setdefault(session, identity)
                if prior != identity:
                    raise ValueError("one session ID crosses split, time, style, or source")
                ids = seen_ids if meta["seen"] == "seen" else unseen_ids
                ids.add(meta["player"])
                event = (session, meta["hand"], meta["decision"], meta["player"])
                if kind in kinds_per_event[event]:
                    raise ValueError("duplicate scored decision")
                kinds_per_event[event].add(kind)
                predictions = {name: forecast(probs, label, is_range, row.get("board", ()))
                               for name, probs in row["models"].items()}
                kind_scopes = [kind]
                if is_range and row["showdown_selected"]:
                    kind_scopes.append("private_combo_showdown_selected")
                for scope in kind_scopes:
                    validated[scope] += 1
                    scopes = [("overall", "all"), *((axis, meta[axis]) for axis in AXES)]
                    for axis, value in scopes:
                        groups[scope, axis, value].add(session, meta["player"], predictions, baseline)
            except (ValueError, IndexError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    if not classes or not validated:
        raise ValueError("wire has no scored rows")
    if seen_ids & unseen_ids:
        raise ValueError("known and unseen cohorts reused player IDs")
    if "conditional_action" not in validated:
        raise ValueError("missing all-action label cohort")
    for event, kinds in kinds_per_event.items():
        if kinds != {"conditional_action"} and kinds != set(BASELINES):
            raise ValueError(f"incomplete multi-model prediction event: {event}")
    scores = {}
    for (kind, axis, value), group in sorted(groups.items()):
        scores.setdefault(kind, {}).setdefault(axis, {})[value] = group.report(
            classes, kind.startswith("private_combo"))
    gate = improvement(scores)
    return {
        "format": "zoom8-public-range-independent-scores-v1",
        "input_sha256": digest.hexdigest(),
        "action_classes": classes,
        "rows_by_scope": dict(validated),
        "verified_sessions": len(identities_by_session),
        "seen_player_ids": len(seen_ids),
        "unseen_player_ids": len(unseen_ids),
        "paired_intervals": "Paired normal 95% intervals using the wider of complete-session and "
                            "player-session cluster half widths. Conditional on the chosen synthetic "
                            "populations and chronological profiles.",
        "independent_improvement": gate["status"] == "PASS",
        "improvement_gate": gate,
        "action_grouping": "The action and size breakdowns group by the realized class; "
                           "the overall and public-state breakdowns contain forecast calibration.",
        "prediction_scopes": {
            "conditional_action": "Full action sample, conditional on actual synthetic actor hole. "
                                  "This measures likelihood estimation.",
            "public_action": "Public odds marginalize all candidate actor combos before the action. "
                             "These rows are subsampled without using outcomes.",
            "private_combo": "All sampled complete synthetic deals, including hands that later fold. "
                             "True combo is scoring-only.",
            "private_combo_showdown_selected": "Selection-conditioned on simulated terminal reveal. "
                                               "No identifiable selection weights. Unrevealed real combo "
                                               "accuracy is unverifiable from showdown-only records.",
        },
        "scores": scores,
    }


def self_test():
    perfect = forecast([1, 0, 0, 0, 0, 0, 0], 0, False, ())
    assert perfect["log_loss"] == perfect["brier"] == 0 and perfect["accuracy"] == 1
    uniform = forecast([1 / len(CARD_COMBOS)] * len(CARD_COMBOS), 17, True, ())
    assert all(abs(a - b) < 1e-12 for a, b in zip(uniform["credible"], CREDIBLE_LEVELS))
    paired = Pair()
    paired.add("a", perfect, perfect)
    paired.add("b", perfect, perfect)
    assert paired.report()["brier"] == {"mean": 0., "lower95": 0., "upper95": 0.}
    assert improvement({})["status"] == "INCONCLUSIVE"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wire", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("Independent public range score self-test passed.")
        return
    if args.wire is None or args.output is None:
        parser.error("provide the wire and a new output path, or use --self-test")
    result = calculate(args.wire)
    if args.export:
        metadata = json.loads(args.export.read_bytes())
        if metadata["rows_sha256"] != result["input_sha256"]:
            raise ValueError("export metadata refers to different forecast rows")
        failures = metadata["failed_or_late_forecasts"]
        result["failed_or_late_forecasts"] = failures
        if failures:
            result["independent_improvement"] = False
            result["improvement_gate"]["status"] = "INCONCLUSIVE"
            result["improvement_gate"]["forecast_failure_reason"] = "some fixed sampled forecasts were unavailable"
    else:
        result["independent_improvement"] = False
        result["improvement_gate"]["status"] = "INCONCLUSIVE"
        result["improvement_gate"]["forecast_failure_reason"] = "missing export metadata"
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(result, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
    print(f"Scored {sum(result['rows_by_scope'].values()):,} grouped observations into {args.output}.")


if __name__ == "__main__":
    main()
