"""Run the frozen off-grid paired match and compute deck-cluster intervals. Requires numpy."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

FROZEN_HASH = "02bfe9db0f69ecdfbe72ad5bd2f684b570c15cdda0fb9e6bad848b89f6c1c30e"
LAYOUT = np.dtype([("band", "u1", (8,)), ("ledger", "<i4", (3, 8, 2))])
ALPHA = 0.10


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def paired(a, b, included):
    """Tick endpoints have [independent deal, training seed, opponent, hero seat] shape."""
    count = included.sum(axis=(1, 2, 3))
    if (included.shape != a.shape or a.shape != b.shape
            or count.sum() == 0 or len(count) < 2):
        raise ValueError("bad paired observation mask")
    def quantities(ticks):
        bb = ticks / 200.0
        # q + E[min(X-q,0)]/alpha assigns exact fractional weight at the empirical cutoff.
        values = bb[included]
        q = np.quantile(values, ALPHA, method="inverted_cdf")
        tail = q + np.minimum(bb - q, 0) / ALPHA
        return [(np.where(included, x, 0.).sum(axis=(1, 2, 3)), unit)
                for x,unit in [(bb, 100.), (tail, 1.)]]
    results = {}
    for name, (ax, unit), (bx, _) in zip(
            ["net_BB100", "cvar10_BB_per_hand"], quantities(a), quantities(b)):
        x, y = ax.sum() / count.sum(), bx.sum() / count.sum()
        delta = y - x
        influence = (bx - ax - delta * count) / count.mean()
        se = influence.std(ddof=1) / math.sqrt(len(count))
        results[name] = dict(A=x*unit, B=y*unit, B_minus_A=delta*unit,
                             paired_CI95=[(delta-1.95996398454*se)*unit,
                                          (delta+1.95996398454*se)*unit])
    return dict(hands_per_arm=int(count.sum()), clusters=int((count>0).sum()), **results)


def match_model(root, exe, name, protocol):
    ev = protocol["evaluation"]
    run = root / name
    output = run / "offgrid"
    subprocess.run([exe, run/"profile.json", run/"average.bin", str(ev["clusters"]),
                    str(int(ev["deck_seed_hex"],16)), output, "20"], check=True)


def analyze(root, p):
    ev = p["evaluation"]
    n = ev["clusters"]
    observations = {arm:[] for arm in "AB"}
    coverage = {}
    depths = None
    for arm in "AB":
        for seed in p["seeds"]:
            folder = root / f"{arm}{seed}" / "offgrid"
            meta = json.loads((folder/"run.json").read_bytes())
            path = folder / "hands.bin"
            if not (meta["seed"] == seed and meta["iteration"] == p["training"]["iterations"]
                    and meta["mode"] == "average_or_uniform" and meta["clusters"] == n
                    and meta["cards_seed"] == int(ev["deck_seed_hex"],16)
                    and meta["illegal"] == meta["settlement_errors"] == 0
                    and meta["fields"] == ev["fields"] and meta["bb_ticks"] == 200
                    and path.stat().st_size == n*LAYOUT.itemsize
                    and sha(path) == meta["ledger_sha256"]):
                raise ValueError(f"incomplete/mismatched ledger for {folder}")
            raw = np.memmap(path, mode="r", dtype=LAYOUT)
            if depths is None:
                depths = raw["band"].copy()
            elif not np.array_equal(depths, raw["band"]):
                raise ValueError(f"unpaired stacks for {folder}")
            observations[arm].append(raw["ledger"][:,:,:,0].copy())
            counts = np.asarray(meta["counts_by_band_field_street_positive_empty_missing"], dtype=np.int64)
            def rates(c):
                return dict(positive=int(c[0]), empty=int(c[1]), missing=int(c[2]),
                            positive_pct=float(100*c[0]/c.sum()) if c.sum() else None)
            coverage[f"{arm}{seed}"] = {
                "overall":rates(counts.sum(axis=(0,1,2))),
                "by_hero_depth":{str(bb):rates(counts[d].sum(axis=(0,1)))
                                 for d,bb in enumerate(meta["bands_bb"])},
                "by_street":{street:rates(counts[:,:,s].sum(axis=(0,1)))
                             for s,street in enumerate(["preflop","flop","turn","river"])},
                "model_sha256":meta["export_sha256"], "ledger_sha256":meta["ledger_sha256"]}
    a, b = (np.stack(observations[arm], axis=1) for arm in "AB")
    def summarize(aa, bb, depth=None):
        mask = (depths==depth if depth is not None else np.ones_like(depths,dtype=bool))[:,None,None,:]
        return paired(aa,bb,np.broadcast_to(mask,aa.shape))
    return {
        "clusters":n,"rules":"8-max, original BB=200 ticks, 5% 5BB cap no flop no drop",
        "policy":"native average_or_uniform, no search or Teacher","evaluation_seed":ev["deck_seed_hex"],
        "tail_definition":"lower 10% hand net return over all hands and pooled seed/field/seat. Paired cluster normal intervals for conditional ratio means and tail influence.",
        "all":summarize(a,b),
        "by_hero_BB":{str(bb):summarize(a,b,d) for d,bb in enumerate([75,180,260])},
        "by_field":{name:summarize(a[:,:,f:f+1],b[:,:,f:f+1]) for f,name in enumerate(ev["fields"])},
        "by_seed":{str(s):summarize(a[:,i:i+1],b[:,i:i+1]) for i,s in enumerate(p["seeds"])},
        "coverage":coverage
    }


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--exe",type=Path)
    opts=ap.parse_args()
    protocol=opts.root/"protocol.json"
    if sha(protocol)!=FROZEN_HASH:
        raise ValueError("frozen protocol mismatch")
    p=json.loads(protocol.read_bytes())
    if opts.exe:
        for run in p["runs"]:
            match_model(opts.root,opts.exe,run,p)
    result=analyze(opts.root,p)
    with (opts.root/"offgrid-results.json").open("x",encoding="utf-8") as out:
        json.dump(result,out,indent=2,allow_nan=False)
    print(json.dumps(result["all"],indent=2))


if __name__=="__main__":
    main()
