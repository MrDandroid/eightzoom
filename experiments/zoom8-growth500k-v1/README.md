# Three-seed 500k continuation — research PASS

Three fixed seeds11/22/33 each reached500,000 iterations. Independent audit
finished2026-11-26 15:22 China, before the explicitly approved17:00 cutoff.
The research result supports continued self-play training. It does not approve
a practice-app replacement or establish strength against human regular players.

## What stayed frozen

Source base182d4291f8252744f398d1b0219a935360ad5a85. Eight players, all200
original BB, SB=100 ticks, BB=200 ticks, live UTG straddle=400 ticks, no ante;
1tick=0.01Chip=0.005BB. Rake5%, cap**10 original BB**, preflop-ending exemption.
Same native MCCFR trainer, schedule, real200-bucket tables, legacy information
keys, legal action menu, sampling, selected-boundary preflop own-reach mean and
postflop native snapshot mean. Same2^28 allocator as300k, one worker per seed,
serial jobs. Training/evaluation executables are byte-identical to the300k
release. No Teacher labels, leaf EV or fallback, NFSP retraining, public model
weights substituted, GPU training, API fee, cloud purchase or rules migration.

Each completed model has500 preflop snapshots and50 postflop snapshots. This is
a selected-boundary approximation, not the exact average of every iteration;
no eight-player general-sum Nash convergence guarantee is claimed.
Missing/empty learned rows use explicit uniform legal actions, not Teacher.

## Frozen new-deck assessment

Development deck202611261801:256 independent deals,55,296 full evaluation hands
across9 learned arms. The development-only power calculation required10,893
deals for500k−200k and6,778 for500k−300k (80% zero-effect-test power at true
+25BB/100). Final count rounded to**11,264** before final returns.
The +25 point gate itself does not have80% passing probability at a true+25.

Final deck202611261802:9 learned arms (3seeds×200k/300k/500k) plus uniform and
fold/free-check controls;3 sources×8 Hero rotations per deal. Total**2,973,696
complete final hands**. Each final arm ran once. Independent audit rereads did
not generate another deal or choose a different model.
One statistical observation is one complete independent deal; sources, seats
and fixed training seeds are averaged within that deal before the95% normal
paired CI. Intervals are conditional on these training seeds and synthetic
sources, not a calibrated target-player population.

| Same fresh final deck | Net BB/100 | 95% CI |
|---|---:|---:|
| 200k | +31.03 | [−9.41,+71.47] |
| 300k | +70.53 | [+31.54,+109.53] |
| 500k | +109.43 | [+71.93,+146.93] |
| Fold/free-check | −36.54 | [−36.74,−36.33] |
| Uniform legal | −297.25 | [−349.84,−244.66] |

| Paired contrast | Difference BB/100 | 95% CI |
|---|---:|---:|
| **500k−200k, primary** | **+78.40** | **[+61.17,+95.63]** |
| **500k−300k, marginal** | **+38.90** | **[+25.99,+51.80]** |
| 500k−fold/free-check | +145.97 | [+108.48,+183.45] |
| Seed11,500k−200k | +80.61 | [+53.81,+107.41] |
| Seed22,500k−200k | +79.66 | [+53.05,+106.27] |
| Seed33,500k−200k | +74.93 | [+48.41,+101.45] |
| Seed11,500k−300k | +45.43 | [+24.48,+66.38] |
| Seed22,500k−300k | +41.77 | [+21.22,+62.33] |
| Seed33,500k−300k | +29.49 | [+8.64,+50.34] |

Earlier reports used different decks. Do not add their paired gains or subtract
their absolute point estimates to manufacture another learning comparison.

| Synthetic source | 500k absolute | 500k−200k,95% CI | 500k−300k,95% CI |
|---|---:|---:|---:|
| rank_price_tree | **−902.82** | +168.29[143.23,193.34] | +106.82[87.77,125.88] |
| categorical_spend_budget | +820.87 | **−9.78[−20.97,1.41]** | **−7.82[−16.41,0.78]** |
| synthetic_stochastic_lag | +410.24 | +76.69[33.66,119.73] | +17.68[−14.80,50.17] |

The rank-price source is still a severe weakness despite improvement. The
categorical adverse point remains unresolved; crossing zero is not proof of
non-inferiority. Additional LAG gain over300k is also uncertain. The unchanged
source veto is an upper paired95% endpoint below zero; neither contrast trips
it. These are synthetic mechanisms, not observed/calibrated human regulars.

Primary gate(+25 point,lowerCI>0,>=2positive seeds) and marginal gate(lowerCI>0,
>=2positive seeds,no additional+25 point floor) both PASS. Each also passes the
existing source/fold/tail vetoes. Combined research decision**PASS**. This is
not product promotion and not evidence that the ultimate human-strength goal
has been achieved. The practice app, Teacher and other frozen models remain.

## Risk, support and latency

Illegal actions/conservation failures:**0** in all final arms. CVaR10, worst10%
mean and worst hand all remain−200BB. Their paired tail diagnostic is0[0,0].
The quantile sits at the full-buy-in atom, making this diagnostic insensitive
to some risk changes; it is not a safety certificate. Buy-in-loss frequency
12.7170%→12.1080%→11.2490% is a point diagnostic, not an added promotion test.

| Common frozen postflop probes, positive mean rows | 200k | 300k | 500k |
|---|---:|---:|---:|
| Flop | 639/3846=16.61% | 874/3846=22.72% | 1178/3846=30.63% |
| Turn | 94/1482=6.34% | 175/1482=11.81% | 272/1482=18.35% |
| River | 14/801=1.75% | 33/801=4.12% | **84/801=10.49%** |

These are common-probe support measurements, not conditional EV accuracy or a
causal attribution of profit. They do not validate the corrected preflop mean;
the probe uses only the native postflop export for these reported streets.
500k hot query P50≈22.7μs,P95=97.5–103.6μs,P99=139.6–142.8μs,max945μs.
This excludes model startup/loading/state reconstruction. Complete500k evaluator
wall time was94–98sec per arm, largely integrity/load cost; simulation itself
12.6–12.8sec. Product end-to-end latency/integration was not accepted here.

## Actual resources and the two recovery events

Effective300k→500k continuation:600,000 new iterations across3seeds,4,800,000
player CFR traversals. Each retained seed has500k total iterations; the three
models total1.5M iterations/12M nominal player traversals from origin. Traversals,
decision nodes and full training hands are different units; full training-hand
count is not available and is not fabricated.
Successful200k blocks took1490.25/1502.14/1514.58sec, about25min each including
restore,capture,save,verification and export (~132–134iterations/sec). Do not
linearly extrapolate this rate to100M as state and IO costs continue growing.

1. Attempt1 retained a complete500k seed11. A planned pre-final restart changed
   the next-bundle estimate from uncompressed size to measured inherited-compressed
   allocation; seed22's uncommitted24k prefix was repeated. The hard20GiB actual
   cap did not change. Seed11 was adopted by hash/lineage, not trained twice.
2. Attempt2 retained complete500k seed22. Seed33 reached500k but a synchronous
   metadata scan held up the primary heartbeat for>3sec during archive saving;
   the independent sentinel stopped the owner. This was a monitoring design
   error, not a failed native training iteration. No completed seed33 manifest
   had been published. All partial files and logs remain.
3. Attempt3 adopted seeds11/22 and repeated only seed33 from verified300k. Slow
   disk sampling runs in a separate bounded thread; heartbeat/RAM/deadline checks
   continue every~0.5sec, disk sample age is recorded and limited to60sec. A
   regression test simulates slow IO; another stops only an owned toy parent
   whose monitor heartbeat stalls while it does no foreground polling.

The repeated seed33 raw checkpoint, postflop cumulative sums and preflop archive
are **byte-identical** to the corresponding interrupted files. The prior181
boundary traces also match exactly. The interrupted files were not used for
inference. There was no seed replacement, profit-based model selection or
discarded final return; the first two attempts never began final evaluation.

Including retries, at least824,000 completed logged iterations and5536.91
sampled training CPU-seconds were executed. Effective retained work is600k;
the extra224k are explicitly charged. Sampling may miss fractional final blocks
and very short-lived processes. Total from first500k campaign initialization
through supervised audit:7937.86sec (~132.30min); audit ended**15:22:02**, not17:00.
No extra API/cloud charge, GPU training, Linux/WSL installation or weight download.

Main validation controller tree peak8.19GiB; lowest available RAM over the main
attempt monitor logs≈13.85GiB (child-job samples reach≈13.72GiB). Final primary
heartbeat gap max1.61sec; disk sample age max3.09sec, demonstrating the slow IO
no longer blocks the heartbeat. Independent audit was separately supervised:
25.27sec,monitor tree peak~214MiB,no stop. No owned training job remains running.

Disk guard includes the earlier300k attempts, all500k attempts/partials and
earlier build growth:19,148,199,925bytes≈**17.83GiB**, below20GiB. All retained
root logical lengths total~27.51GiB; they are explicitly not called allocated
disk usage. NTFS compression applies only to new outputs and leaves every byte
and SHA unchanged. Ordinary files use FileStandardInfo allocation with conservative
tiny-file rounding; compressed/sparse files use compressed allocation. See
[Microsoft FileStandardInfo](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_standard_info)
and [GetCompressedFileSizeW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getcompressedfilesizew).
Both logical/allocated sizes and every prior root charge are retained; the
quota was not reset by recovery. Old frozen checkpoints were not deleted.

## Deliverables, identities and replay

Authoritative root:**E:/eightzoom/outputs/zoom8-growth500k-v1-r3**.
`delivery.json`:all composite/raw/average/sum/archive SHA256s,successful and
interrupted job costs,coverage and audit receipt. `resource-summary.json`:all
retained root logical/allocated sizes. `scores.json` and `independent-result.json`:
raw-tick independently checked results. Also retain final JSONL,protocol/input/
source/final freezes,all job logs,all monitor phases,`frozen-sources`,
`frozen-audit`,adoption provenance and interrupted-state reproduction witnesses.
The composite preflop+postflop strategy identity is its full manifest, not the
postflop average file alone.

| Seed | Composite500k manifest SHA256 |
|---|---|
| 11 | 610ece2842fd9ab9aa7a93f614c02e4ebbd3adc3e8b1a22859378a686e6c763a |
| 22 | 7f1f4f812e3a5151d21abc89947969958b10e41d27079d81952dcbf412806c65 |
| 33 | 70dd92a0109a2095d90bf6c645a75097e21bbbda77d7fb7924abdc9136c8a8aa |

Composite manifests reference retained seed11 files in attempt1 and seed22
files in attempt2; preserve those dependencies. All are underE:/eightzoom.
Release training/query binaries are under the authoritative root/release.
No automatic1M training or practice rollout was launched.
Final verification passed55 Python and35 Rust checks. Current source hashes
match the executed r3 source freeze. Both the training controller and supervised
audit exited cleanly; their monitor receipts show no final-attempt guard stop.

```powershell
Set-Location E:/eightzoom/worktrees/universal-zoom8
& E:/eightzoom/outputs/eightzoom-neural-runtime/Scripts/python.exe -X utf8 -m unittest verification.zoom8_selfplay.test_corrected_growth verification.zoom8_selfplay.test_growth_adjudication verification.zoom8_selfplay.test_growth200k verification.zoom8_selfplay.test_audit_growth200k verification.zoom8_selfplay.test_growth300k verification.zoom8_selfplay.test_audit_growth300k verification.zoom8_selfplay.test_growth500k verification.zoom8_selfplay.test_audit_growth500k verification.zoom8_selfplay.test_growth_disk
cargo test --offline --locked --manifest-path learning/zoom8_average_v2/Cargo.toml --lib --bin train_growth --bin evaluate_growth --target-dir E:/eightzoom/build/zoom8-coverage-storage-build -j 2
```

One frozen final-arm replay to a new absent file (no training):

```powershell
$run='E:/eightzoom/outputs/zoom8-growth500k-v1-r3'
$buckets='E:/eightzoom/data/eightzoom-real-v1-20261124/buckets-200'
& "$run/release/evaluate_growth.exe" "$run/seed-11/manifest-500000.json" $buckets 11264 202611261802 "$run/replay-seed11-500000.jsonl"
```

Change seed/stage and use a new output filename for the other frozen arms.
Replay must not become another selection/tuning round. Original continuation
commands were `growth500k initialize`,then`growth500k run`,with explicit new
E output roots; final audit used`growth500k audit` under the sameROOT environment.
These campaign commands reject expired17:00 budgets and pre-existing outputs;
do not alter the system clock or reuse old logs to bypass the study boundary.

Next justified step: verify larger lossless storage capacity/RAM before1M.
Current500k stores already use183–184.5M of268.4M allocated slots. Keep the same
self-play direction and independent judge; do not infer a100M cost or rent a
server from this small-run rate. Postflop support and the rank-price loss remain
the largest measured strategy limitations; only further controlled evidence can
separate training scale from representation/generalization limits.
