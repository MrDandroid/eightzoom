# Three-seed 200k → 300k continuation — research gate PASS

Completed 2026-11-26 12:21:52 China. Three seeds 11/22/33 each continued
200,000→300,000 iterations, adding 2,400,000 player CFR traversals in total.
This is a research-scale learning result, not a product or human-strength pass.
500,000 iterations were **not** run. The practice app and its strategy remain unchanged.

## Frozen scope and execution

Source base `3d6f78dad72e94148384af582eef41899790262b`.
Eight players, each 200 original BB; SB=100 ticks, BB=200, UTG live straddle=400;
1 tick=0.01 Chip; 5% rake capped at **10 original BB**, preflop-ending exemption.
Same legacy information abstraction, real 200-bucket postflop tables, action menu,
MCCFR schedule, selected-boundary own-reach preflop average and native postflop
snapshot average as the frozen 200k source. No Teacher labels/EV/fallback.
Missing learned rows retain the explicit uniform-legal-action behavior.

The allocator enlarged from 2^27 to 2^28 without changing the rule profile or
keys. Two independent single-worker seed processes overlapped, then seed 33
ran alone. Immutable old inputs and all 200 earlier preflop snapshots per seed
were preserved; new checkpoints contain 300 preflop and 30 postflop snapshots.
Completed checkpoint recovery/export/temporal source-frame verification passed.
This selected-boundary average is not an exact average of every CFR iteration;
no multiplayer general-sum Nash convergence guarantee is claimed.

Root: `E:/eightzoom/outputs/zoom8-growth300k-v1-r2`.
The earlier root without `-r2` was refused by serial time admission before any
training/final returns; it is retained and charged in the independent accounting.
Original loaded r2 sources are preserved in `frozen-sources` with `source-freeze.json`.
Later branch changes harden guards and independent audits, not the trained policy.

## Independent new-deck results

Development: deck 202611261701, 256 clusters. Frozen final: deck 202611261702,
8,192 independent full-deal clusters (development estimate required 5,108 for
80% power of a zero-effect test at true +25 BB/100). The +25 point-estimate gate
does not itself have 80% passing probability when the true effect equals +25.
Three synthetic sources × eight Hero seats × three fixed training seeds are
averaged **within** each independent deal. CIs are conditional on these seeds
and sources, not uncertainty over the target human-player population.
Six learned arms plus two controls completed **1,572,864 full evaluation hands**.
Each final arm ran once; audit rereads did not generate new deals or returns.

| Comparison | Net BB/100 difference | 95% paired CI |
|---|---:|---:|
| 300k − 200k, overall | +32.13 | [+18.86, +45.40] |
| Seed 11 | +29.47 | [+7.46, +51.47] |
| Seed 22 | +25.97 | [+4.22, +47.73] |
| Seed 33 | +40.95 | [+18.97, +62.92] |
| rank_price_tree | +69.88 | [+51.70, +88.06] |
| categorical_spend_budget | −8.10 | [−17.03, +0.82] |
| synthetic_stochastic_lag | +34.61 | [+0.93, +68.30] |
| 300k − fold/free-check | +123.09 | [+76.98, +169.20] |

On this same new final deck, 200k net is +54.45 [6.67,102.23], 300k net is
+86.58 [40.46,132.70] BB/100. Earlier 200k absolute returns came from a different
deck; do not add improvements from different decks or compare their point
estimates as another paired experiment. The rank-price source remains a major
weakness: 300k absolute net **−994.79 BB/100**. The equal-source aggregate is
not a calibrated real-player mixture. The categorical negative point has not
been resolved; its interval crosses zero, so it does not trip the *unchanged*
source veto (paired upper endpoint below zero).

Both stages have CVaR10/worst10/worst hand = −200 BB. The paired tail diagnostic
is 0 [0,0]; the quantile is at the buy-in-loss atom, so this metric is insensitive
to some distribution changes and is not a safety certificate. Full-buy-in loss
frequency fell from 12.6148% to 12.0227% (point diagnostic only).
Illegal actions and settlement conservation failures: **0** across all arms.

## Coverage, cost and remaining limits

| Same frozen postflop probes, positive mean rows | 200k | 300k |
|---|---:|---:|
| Flop | 639/3846 = 16.61% | 874/3846 = 22.72% |
| Turn | 94/1482 = 6.34% | 175/1482 = 11.81% |
| River | 14/801 = 1.75% | 33/801 = 4.12% |

These are common-probe postflop lookup/support measurements, not an EV score
or a causal attribution of the return improvement. River support remains low.

Each extra 100k took 475.99/474.70/468.14 seconds including startup, restore,
capture, save, verification and export: about 210–214 iterations/second.
Last ten 1k batches took 45.68/45.41/45.07 seconds. Training CPU sampled maxima
sum to 1,372.89 CPU-seconds; this may miss very short-lived child processes.
Training phase with overlapping first two jobs: about 16 minutes; full pipeline
1,232.84 seconds (20.55 minutes). GPU unused; no paid API/cloud resources.
Aggregate process-tree RSS peak 11.36 GiB, minimum available RAM 10.00 GiB;
charged new artifacts including the refused attempt/build growth 9,618,600,031
bytes (8.96 GiB), within 20 GiB. Watchdog had 1,801 samples, maximum observed
gap <0.78 seconds, no stop. Completion was before the original 13:00 deadline.

Each retained 300k bundle is 3.12–3.16 GB. Three preflop archives total
436,232,311 bytes; all 900 original snapshot identities were reconstructed and
verified. Canonical cumulative snapshot byte counts are reconstruction sizes,
not evidence that an additional uncompressed run was physically written.
300k query P50 ≈13.3–13.4 μs, P95 58.4–59.3 μs, P99 82.8–83.4 μs;
maximum observed 689.4 μs. This excludes startup/model load/state reconstruction;
it is not product end-to-end latency certification.

Research gate PASS: +25 practical point threshold, lower CI >0, at least two
positive seeds, no significantly negative source veto, fold-control and tail
gates pass. Product/human strength is **not accepted**. Keep the current practice
version. The next justified measurement is a common 500k checkpoint using the
same algorithm and independent judge; do not jump to 100 million or rent hardware.
Under the remaining 13:00 budget a conservative full three-seed 500k run plus
evaluation is not admitted. At the current last-10k rate, adding 200k to three
seeds already costs about 45 minutes before further growth/save/validation;
safe overlapping at 500k has not been demonstrated. No budget extension received.

## Data and reproducibility

Root files: `protocol-initial.json`, `inputs-freeze.json`, `source-freeze.json`,
`final-freeze.json`, `scores.json`, `independent-result.json`, `delivery.json`,
`parent-watchdog.jsonl`, `jobs/`, `common-coverage.json`, and all raw final JSONL.
`delivery.json` contains full SHA256s for raw checkpoint, postflop sums/export,
preflop archive and each full composite strategy manifest.

Independent audit checks raw integer ticks /200, full eight-seat returns,
cluster completeness, protocol/consumed-input identity, old frozen 200k content
and hash, snapshot/raw-proof lineage, source/fold/tail gates, completion deadline,
continuous aggregate resource log and retained first-attempt storage charge.
The manifest is reserialized on copy, so whole parsed content and **both**
original/copy frozen hashes are checked; formatting bytes are not conflated
with model changes. 35 Rust and 33 Python relevant tests passed.

```powershell
Set-Location E:/eightzoom/worktrees/universal-zoom8
cargo test --offline --locked --manifest-path learning/zoom8_average_v2/Cargo.toml --lib --bin train_growth --bin evaluate_growth --target-dir E:/eightzoom/build/zoom8-coverage-storage-build -j 2
& E:/eightzoom/outputs/eightzoom-neural-runtime/Scripts/python.exe -X utf8 -m unittest verification.zoom8_selfplay.test_corrected_growth verification.zoom8_selfplay.test_growth_adjudication verification.zoom8_selfplay.test_growth200k verification.zoom8_selfplay.test_audit_growth200k verification.zoom8_selfplay.test_growth300k verification.zoom8_selfplay.test_audit_growth300k
```

To replay a **fixed** final arm to a new, previously absent output file, without
training or changing the frozen experiment:

```powershell
$run='E:/eightzoom/outputs/zoom8-growth300k-v1-r2'
$buckets='E:/eightzoom/data/eightzoom-real-v1-20261124/buckets-200'
& "$run/release/evaluate_growth.exe" "$run/seed-11/manifest-300000.json" $buckets 8192 202611261702 "$run/replay-seed11-300000.jsonl"
```

Repeat the command with seed 22/33 and stage 200000/300000, each to its own new
filename. Replay results must not be used to retune/select another policy.
The native checkpoints remain resumable; campaign CLI refuses expired budgets
and existing output directories. Original run commands were `growth300k initialize`
then `growth300k run`; do not modify the system clock to bypass the deadline.
