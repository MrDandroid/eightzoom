"""Read saved measurements. No trainer, simulation, or model writes."""
import json
import math
from pathlib import Path
from statistics import linear_regression

out = Path(__file__).resolve().parent
outputs = out.parent
release = outputs.parent / "releases/mixed-50-300bb-v6-fill"
gib = 2**30
target = 300_000_000
total_visible = 33_253_984 * 1024
protected = 4 * gib

def read(name):
    return json.loads(name.read_text(encoding="utf-8-sig"))

def observations(files):
    points = {}
    for file in sorted(files):
        for line in file.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            if not line.startswith("{"):
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if "progress" in row and "infosets" in row:
                points[row["progress"]] = row["infosets"]
    return sorted(points.items())

rows = read(out / "record-codec/measurements.json")["results"][:3]
shape = read(out / "action-shapes.json")["cells"]
growth = read(outputs / "v7-readonly-root-frequency-audit/growth-comparison.json")
t, n = growth["last_v7"]
recent = growth["last_interval"]["new_keys_per_iteration"]
ratio = sum(row["packed_with_directory_bytes"] for row in rows) / sum(row["arena_uncompressed_bytes"] for row in rows)
ks = [min(row["i32_cells"] / row["rows"] for row in rows), max(row["avg_cells_per_row"] for row in shape)]
sizes = {
    "original_64_36": [max(16 / (.65 * .64), 4*k / (.80 * .36)) for k in ks],
    "rebalance_only": [16 / .65 + 4*k / .80 for k in ks],
    "packed_and_rebalanced_conditional": [12 / .65 + 4*ratio*k / .80 for k in ks],
}
scenarios = []
for r in [1, 3, 5, 10, 20, 50, recent]:
    end_rows = n + (target-t)*r
    scenarios.append(dict(mean_new_rows_per_remaining_iteration=r, rows_at_target=round(end_rows),
                          main_table_gib={name:[round(end_rows*b/gib, 2) for b in bs] for name,bs in sizes.items()}))
backtests = []
for s,row in zip([11,22,33],rows):
    files = (list(release.glob("*/experiments/generated/v6-local-pilot-700w-seed11/seed-11/native-*.log")) if s == 11 else
             list((outputs / f"v6-seeds-22-33-100m/training/seed-{s}").glob("native-*.log")))
    pts = [(x,y) for x,y in observations(files) if 57_856 <= x <= t]
    if len(pts) < 2:
        raise ValueError(f"missing historical logs for seed {s}")
    slope, intercept = linear_regression([math.log(x) for x,y in pts],[math.log(y) for x,y in pts])
    predicted = math.exp(intercept + slope*math.log(target))
    backtests.append(dict(seed=s, points=len(pts), first=pts[0], last=pts[-1], log_log_projection=round(predicted),
                          actual_rows=row["rows"], projected_over_actual=round(predicted/row["rows"], 3)))
result = dict(
    source_log=growth["observed_source"], last_reported_iteration=t, last_reported_rows=n,
    target=target, recent_observed_rate=recent, seed_completion="one resident at a time",
    visible_ram_gib=total_visible/gib, reserve_gib=protected/gib,
    model="R=last_rows+(target-last_iteration)*r. k is action counter cells per row. This is sensitivity analysis, not a prediction interval.",
    scope="Main training table only. Excludes OS, buckets, thread stacks, preflop-fill, checkpoint work buffers, shard rounding/directory and allocator/reallocation slack. Online lossless encoding not implemented or tested under concurrent updates. Synthetic paths do not identify endogenous training distribution.",
    k_endpoints=ks, k_sources="smallest observed V6 checkpoint mean and largest non-training V7 synthetic-path mean",
    measured_action_packed_ratio=ratio, bytes_per_row=sizes, scenarios=scenarios,
    max_feasible_mean_r_if_entire_nonreserved_ram_available={name:sorted(round(((total_visible-protected)/b - n)/(target-t), 3) for b in bs) for name,bs in sizes.items()},
    v6_early_only_curve_backtest=backtests)
(out/"capacity-estimate.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
print(json.dumps(result,indent=2))
