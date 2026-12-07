"""Score frozen reject/shared matches using the independent deck cluster as sampling unit."""

import argparse
import json
from pathlib import Path

import numpy as np


BOOTSTRAP_SEED = 0xB8D2_A9C0_1E16_7B4A
REPLICATES = 1999


def read_span(path, arm, snapshot):
    with Path(path).open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
        if header["type"] != "protocol" or header["arm"] != arm:
            raise ValueError(f"invalid {arm} header")
        n = header["clusters"]
        nf = len(header["fields"])
        if n != 4096 or nf != 3 or header["ticks_per_bb"] <= 0 or (
            header["snapshot_index"] != snapshot or header["first_cluster"] != snapshot * n
        ):
            raise ValueError("invalid evaluation dimensions")
        ticks = np.empty((n, nf, 8), dtype=np.int64)
        routes = np.zeros((nf, 4, 4), dtype=np.int64)
        empty = np.zeros((nf, 4), dtype=np.int64)
        identities = []
        for c in range(n):
            entry = json.loads(next(stream))
            if entry["type"] != "cluster" or entry["cluster"] != header["first_cluster"] + c or len(entry["fields"]) != nf:
                raise ValueError(f"missing, duplicate or misordered cluster {c}")
            identities.append(entry["identity"])
            for field, row in enumerate(entry["fields"]):
                values = np.asarray(row["ticks"])
                counts = np.asarray(row["routes"])
                zeros = np.asarray(row["empty"])
                if (
                    values.shape != (8,) or values.dtype.kind != "i"
                    or counts.shape != (4, 4) or counts.dtype.kind != "i" or (counts < 0).any()
                    or zeros.shape != (4,) or zeros.dtype.kind != "i" or (zeros < 0).any()
                    or (zeros > counts.sum(axis=1)).any()
                ):
                    raise ValueError(f"invalid cluster payload at {c}")
                ticks[c, field] = values
                routes[field] += counts
                empty[field] += zeros
        footer = json.loads(next(stream))
        if (
            footer["type"] != "end" or footer["clusters"] != n or footer["hands"] != n * nf * 8
            or footer["illegal"] or footer["settlement_errors"] or stream.read().strip()
        ):
            raise ValueError("incomplete or invalid evaluation footer")
        if len(set(identities)) != n:
            raise ValueError("repeated deal/stack identity")
        return header, identities, ticks, routes, empty


def read_arm(directory, arm):
    spans = [read_span(Path(directory) / f"{arm}-{snap}.jsonl", arm, snap) for snap in range(4)]
    headers, hashes, chips, routes, empty = zip(*spans)
    headers = [
        {k: v for k, v in hdr.items() if k not in ("first_cluster", "snapshot_index")}
        for hdr in headers
    ]
    if any(h != headers[0] for h in headers):
        raise ValueError("inconsistent snapshot protocol")
    identities = [h for block in hashes for h in block]
    if len(set(identities)) != len(identities):
        raise ValueError("repeated deal across snapshots")
    return (
        headers[0], identities, np.concatenate(chips, axis=0),
        np.sum(routes, axis=0), np.sum(empty, axis=0),
    )


class Tail:
    """Exact empirical lower-tail mean, including fractional weight at the cutoff."""

    def __init__(self, ticks):
        # ticks has one row per cluster; the bootstrap resamples rows, never seats.
        self.size = ticks.size
        order = np.argsort(ticks.reshape(-1), kind="stable")
        self.pay = ticks.ravel()[order]
        self.owner = order // ticks.shape[1]

    def value(self, counts):
        # Typical bootstrap cutoff is close to 10%; extend to the whole sample if needed.
        end = min(self.size, max(1, (self.size * 12 + 99) // 100))
        while True:
            w = counts[self.owner[:end]]
            cum = np.cumsum(w)
            k = int(np.searchsorted(cum, (self.size + 9) // 10))
            if k < end:
                break
            if end == self.size:
                raise ValueError("invalid cluster bootstrap weights")
            end = min(self.size, end * 2)
        full = int(cum[k - 1]) if k > 0 else 0
        remainder_tenths = self.size - 10 * full
        tick_tenths = int(self.pay[:k] @ w[:k]) * 10 + int(self.pay[k]) * remainder_tenths
        return tick_tenths / self.size


def ci(samples):
    return [float(x) for x in np.quantile(samples, [0.025, 0.975])]


def score(directory):
    a_h, a_id, a, ar, az = read_arm(directory, "reject")
    b_h, b_id, b, br, bz = read_arm(directory, "shared")
    common = lambda h: {k: v for k, v in h.items() if k != "arm"}
    if common(a_h) != common(b_h) or a_id != b_id:
        raise ValueError("arm protocols or deck/stack identities differ")
    n = len(a)
    bb = a_h["ticks_per_bb"]
    totals = {}
    panels = []
    # Report pooled hand-level tail, not the average of three source-specific tails.
    for field, name in enumerate([*a_h["fields"], "all"]):
        ta = a[:, field, :] if field < 3 else a.reshape(n, -1)
        tb = b[:, field, :] if field < 3 else b.reshape(n, -1)
        tails = Tail(ta), Tail(tb)
        one = np.ones(n, dtype=np.int64)
        reject_cvar, shared_cvar = (tail.value(one) / bb for tail in tails)
        delta_ticks = np.sum(tb - ta, axis=1)
        factor = 100.0 / (bb * ta.shape[1] * n)
        panels.append((name, tails, delta_ticks, factor))
        totals[name] = dict(
            hands=len(ta.ravel()),
            reject_net_bb100=float(ta.mean() * 100 / bb),
            shared_net_bb100=float(tb.mean() * 100 / bb),
            net_delta_bb100=float(delta_ticks.sum() * factor),
            reject_cvar10_bb_hand=reject_cvar,
            shared_cvar10_bb_hand=shared_cvar,
            cvar_delta_bb_hand=shared_cvar - reject_cvar,
            changed_outcome_hands=int(np.count_nonzero(ta != tb)),
            reject_min_bb=float(ta.min() / bb),
            shared_min_bb=float(tb.min() / bb),
        )
        for arm, routes, empty in [("reject", ar, az), ("shared", br, bz)]:
            counts = routes[field] if field < 3 else routes.sum(axis=0)
            zeros = empty[field] if field < 3 else empty.sum(axis=0)
            totals[name][arm + "_routes_by_street"] = counts.tolist()
            totals[name][arm + "_empty_by_street"] = zeros.tolist()

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    intervals = {name: np.empty((2, REPLICATES)) for name in totals}
    for i in range(REPLICATES):
        stratum_n = n // 4
        counts = np.concatenate([
            np.bincount(rng.integers(stratum_n, size=stratum_n), minlength=stratum_n)
            for _ in range(4)
        ])
        for name, (ra, rb), deltas, factor in panels:
            intervals[name][0, i] = float(counts @ deltas) * factor
            intervals[name][1, i] = (rb.value(counts) - ra.value(counts)) / bb
    for name, (net, cvar) in intervals.items():
        totals[name]["net_delta_ci95_bb100"] = ci(net)
        totals[name]["cvar_delta_ci95_bb_hand"] = ci(cvar)
    return {
        "clusters": n,
        "deck_seed": a_h["seed"],
        "bootstrap_method": "paired deck-cluster percentile within four predetermined snapshot strata, same draws across fields and arms",
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": REPLICATES,
        "cvar_sign": "positive delta means a smaller loss",
        "route_columns": ["base_exact", "new_exact", "shared", "rejected"],
        "illegal_actions": 0,
        "settlement_errors": 0,
        "scores": totals,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("out")
    args = parser.parse_args()
    report = score(args.directory)
    with Path(args.out).open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
