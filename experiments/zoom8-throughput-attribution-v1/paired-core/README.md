# Paired early-stage traversal benchmark

From the repository root on the measurement host, with the pinned Sharingan tree in `experiments/generated/sharingan-runtime-v1/upstream`, use a new output directory for each invocation.

```powershell
cargo build --release --locked --offline --manifest-path experiments/zoom8-throughput-attribution-v1/paired-core/Cargo.toml --target-dir experiments/generated/zoom8-throughput-attribution/build
python experiments/zoom8-throughput-attribution-v1/paired-core/run.py experiments/generated/zoom8-throughput-attribution/build/release/paired-core.exe E:/eightzoom-real-v1-20261124/buckets-200 experiments/generated/zoom8-throughput-attribution/paired-run
```

Each profile and seed starts a fresh process and empty Store. The default runner warms 1,000 iterations and measures the next 12,000 in joined batches of 1,000, on 20 workers and seeds 11, 22 and 33. Both libraries run their native external-sampling trainer with per-iteration seed derivation. Shared asynchronous regret updates make multiworker trajectories scheduling-dependent. The four real bucket table file hashes and executable hash appear in the result directory.

Elapsed time covers native MCCFR traversal and regret updates, plus batch joins and capacity checks. Table loading, pool creation, warmup and process startup precede measurement. The benchmark disables discounting, pruning and averaging in both libraries and takes no snapshots. It requires all requested iterations to complete and rejects collisions, an arena at 80% capacity or an index at 65% capacity. Nodes count visited nonterminal decisions while the traverser is still in the hand. Each iteration traverses once per seat.

The upstream medium preset and the 100BB, 50/100 unit configuration come directly from Sharingan. Upstream supports up to six players. Changing five seats to six, or six-player depth from 100BB to 200BB, changes only that parameter within the upstream trainer. At six players and 200BB the compact menu replaces the entire medium menu, including raise caps. Its pot fractions produce 4BB/6BB opens at the unopened root, with pot-dependent sizes after limpers. Target Zoom8 uses fixed 4BB/6BB opens. The two trainers also differ in chip rounding, state representation, settlement, counters and regret update implementation.

All eight-seat cases use native Zoom8 with a live 2BB straddle, original BB of 200 ticks, target menu and CAS regret updates. The 100/200BB no-rake pair changes stack depth alone. Switching on rake at 200BB charges 5% capped at 10 original BB, with preflop-ended hands exempt. The six-to-eight endpoint comparison therefore measures the combined effect of rule, menu and implementation changes. These fresh-table runs characterize early-stage traversal cost. They do not estimate convergence or the cost of mature strategy averaging and checkpointing.

## Recorded results

All 27 invocations passed the capacity, collision and completed-iteration checks. In the 20-worker matrix, each line below pools 36,000 measured iterations across three fresh processes. Rates use the total nodes or iterations divided by the sum of their measured times. Individual time windows were 0.14–0.27 seconds. Refer to `results/matrix/runs.jsonl` for the per-seed timings and Store occupancy.

| Engine and profile | Decisions/iteration | Million decisions/s | Iterations/s |
| --- | ---: | ---: | ---: |
| Sharingan, 5 players, 100BB, medium | 267.53 | 13.85 | 51,774 |
| Sharingan, 6 players, 100BB, medium | 272.31 | 14.10 | 51,778 |
| Sharingan, 6 players, 200BB, medium | 302.33 | 13.80 | 45,645 |
| Sharingan, 6 players, 200BB, compact proxy | 180.44 | 14.73 | 81,641 |
| Zoom8, 8 players, 100BB, no rake | 194.85 | 13.85 | 71,067 |
| Zoom8, 8 players, 200BB, no rake | 214.47 | 13.84 | 64,529 |
| Zoom8, 8 players, 200BB, target rake | 213.59 | 13.65 | 63,916 |

At six seats and 200BB the compact proxy cut sampled decisions per iteration by 40.3%. Doubling stack depth increased decisions per iteration by 11.0% under upstream medium and 10.1% under the Zoom8 no-rake profile. Turning on the Zoom8 rake reduced pooled iterations/s by 1.0% in these short runs. The gap is small relative to variation across seeds. Holding the upstream rules fixed, the measured five-to-six seat change added 1.8% decisions per iteration. Neither library supports a six-to-eight change with identical remaining rules.

The two endpoint profiles were also measured with one worker, using the following command after building. Moving to 20 workers increased pooled iterations/s by 3.75× for Sharingan six-player medium and 5.51× for Zoom8 target. The three-seed statistics and ratio calculations are in `results/summary.json`. Only text is archived here.

```powershell
python experiments/zoom8-throughput-attribution-v1/paired-core/run.py experiments/generated/zoom8-throughput-attribution/build/release/paired-core.exe E:/eightzoom-real-v1-20261124/buckets-200 experiments/generated/zoom8-throughput-attribution/paired-serial --threads 1 --profiles up6-100-medium z8-200-rake10
```
