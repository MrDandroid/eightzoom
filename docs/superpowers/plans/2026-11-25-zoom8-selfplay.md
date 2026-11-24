# Zoom8 200BB self-play implementation plan

**Goal:** Train and independently evaluate an eight-seat blueprint on the actual 1/2/4 straddled cash profile while the user sleeps.
**Architecture:** A separately versioned Rust crate reuses the frozen production Hand engine and evaluator, the public Sharingan Store/snapshot/file code, and an auditable mechanical adaptation of its external-sampling trainer. Eight-seat deal generation, action abstraction and terminal utility are explicit adapters. No old model is replaced.
**Profile:** Eight players, each200 originalBB=400Chip=40000ticks. BB200ticks, SB100ticks, UTG live straddle400ticks. Noante;5% rake capped5BB;preflop-ended hands no rake;tick=.01Chip. Profiles retain configurable stacks.
**Execution:** User explicitly requests continuous autonomous work until they take over. The previously assistant-selected two-hour stopping point is superseded. Work occurs in checkpointed bounded batches, with memory/disk protection and zero additional API/server spend. No automatic promotion based on engineering completion.

- [x] Implement production-engine adapter and meaningful tests for eight-seat order, terminal payoffs, legal menus and card blocking.
- [x] Port the fixed upstream trainer with recorded source diff, preserving regret update/sampling/discount/pruning/averaging mechanisms.
- [x] Add rule-versioned configuration, atomic committed checkpoint bundles, fixed schedule resume, per-street average and query diagnostics.
- [x] Run short real throughput/memory pilot, then freeze a feasible three-seed training campaign and unseen evaluation protocol before seeing acceptance outcomes.
- [ ] Train in bounded batches, independently score checkpoints against fixed opponents/baselines, distinguish average/current/empty/missing actions and source-specific results.
- [ ] Review, fix generic reproducible issues, preserve results and continue toward a worthwhile target-rule strategy until user takes over. A failed candidate may be stopped without abandoning the overall task.

**Priorities:** Target rules remain fixed. Do not resume medium-menu checkpoints under a different menu/rule profile. Hashing current-street buckets plus full abstract action history is the explicit lossy public Sharingan abstraction; no universal multiplayer convergence claim. Pure blueprint evaluation uses documented uniform fallback, never silently Teacher. Original Teacher is a separately audited opponent/baseline only. No cost-bearing resources without approval.

## Current execution ledger

Active user request is to keep working until they take over. An active goal tracks that request. Worktree branch experiment/zoom8-200bb-selfplay-v1 is isolated from released models. The earlier assistant-selected two-hour stop is superseded by the user's explicit continuous-work instruction.

Implementation uses learning/zoom8_mccfr plus verification/zoom8_selfplay. Main binaries are built in experiments/generated/sharingan-training-v1/target/release. Frozen target-rule model files are on E:/eightzoom-selfplay-200bb-v1-20261125. Campaign seeds11/22/33 target10k/50k/200k/1M iterations with fixed schedules. All acceptance data and warmup data have separate deck domains. Seed11 resource-only adjustments16→8threads and8→4→5.5GB are recorded; no rule/menu/learning-schedule changes.

Resource protection keeps at least4GiB available RAM,20GiB processRSS ceiling and500GiB disk free. The first run stopped at280k on RAM floor, resumed to690k and hit transient I/O memory at a later snapshot. Original checkpoints survived. Bounded chunk I/O fixed the large inherited scratch buffers, tests passed, and the campaign resumed from690k. Heap/storage headroom prevents the inherited concurrent capacity allocation race from being reached; tainted partial batches are discarded.

Fresh adapter/library/evaluation/resume tests passed. Exact source-conditioned phi approximation inherited from Sharingan is documented. A private candidate Teacher-evaluation bridge compiles and completed1152hands with actual153Teacher planning calls and46 unprojected raises. Three independent opponent mechanisms are shared verbatim with the native evaluator. Actual frozen public warmup priors are disjoint from held-out decks. Full legacy candidate suite was not completed because it entered a long unrelated training test; targeted adapter tests passed.

Development only: seed11 on512jointclusters showed true averaged-policy decision mass~0.05% at10k and~20% at200k, with paired200k−10k gain+237.17BB/100 CI[32.32,442.02]. This small one-seed result is not promotion evidence. Full three-seed campaign and stronger Teacher/field comparison are still pending. Reserved final deck seed9080199 remains unused. Do not promote or claim human performance.

Seed11 has now completed1M iterations (=8M player traversals),123,149,498 allocated information sets and357,455,314 scalar slots; seed22 training continues.52 adapter/library/evaluator/resume tests passed before the latest export-ablation additions. Original exported policies preserve upstream average-or-current fallback; therefore their returns must not be described as pure-average results. A separate average-or-uniform export and independently hash-bound provenance isolate that contribution without changing training. Existing model files remain intact.

Actual Teacher512-cluster development bridge completed with no reported legality/conservation/state-parity errors; its same-deck model50k/uniform/fold outputs match native evaluation exactly. Teacher+584.19BB/100 versus50k−41.09BB/100 is against the three fixed synthetic fields, not human evidence. This establishes a large current quality gap, not a reason to silently replace the learning objective with Teacher imitation. Large-checkpoint and three-seed comparisons remain pending.
