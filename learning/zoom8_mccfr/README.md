# Eightzoom target-rule self-play

The adapted trainer and file/snapshot implementation originate from [Poker Sharingan](https://github.com/markokraemer/poker-sharingan), pinned commit `6a11d9b4e44e4819ed5eacb53552118ed1374f1b`. Upstream attribution and Apache-2.0 terms are retained in UPSTREAM-NOTICE and UPSTREAM-LICENSE. This independent eight-seat adaptation is not original Pluribus or an assertion of Sharingan's published playing strength.

This crate adapts the fixed public Sharingan6a11d9 external-sampling trainer to the existing eightzoom production Hand engine. The target profile uses eight seats, independent configurable stacks (default200 originalBB), SB100ticks, BB200ticks, liveUTGstraddle400ticks, no ante, 500bps rake capped5BB, preflop-ended hands exempt. One tick is0.01Chip, so200BB=400Chip=40000ticks. The canonical button is seat7, giving SB0,BB1,straddle2 and first actor3.

The original production engine/cards/evaluator are included unchanged. Actual eight-seat sampled deals provide current-street buckets and terminal ranks. Betting states may carry dummy cards during traversal because their action legality depends only on public betting. Independent adapter tests compare settlement against actual-card production hands.

The public signed-regret update, external opponent sampling, traverser enumeration, linear discounting and negative-regret pruning remain in trainer.rs. Changes to the pinned implementation include cloning the production state, eight-seat context, resource guards, counters and snapshot-boundary batch clamps. The trainer uses current-street card buckets and full abstract action history, a lossy abstraction. Upstream preflop phi accumulation skips currently zero-probability opponent branches. Its support-conditioned approximation is retained and does not establish exact standard-CFR average or multiplayer equilibrium guarantees.

checkpoint_io.rs and snapshot.rs retain the original PLBP4/PLSA1 formats and mathematics with smaller streaming buffers. The default upstream loader reserved about1.2GB for index records and0.5GB for slot bytes irrespective of a small file. The local loader uses approximately18MB index/16MB slot buffers; snapshot accumulation uses64M-slot chunks. These changes reduce transient memory and preserve model values.

Training publishes immutable checkpoint directories. complete.json is written only after syncing the data and recording SHA256. Resume verifies the rule/config identity, bucket file hashes and checkpoint/snapshot hashes. Each batch follows fixed discount/snapshot boundaries. A resource-headroom halt discards the incomplete in-memory batch and resumes later from the last committed directory.

The inherited PLSA1 snapshot accumulator uses saturating u16 sums of probabilities quantized to255. The present100-snapshot campaign cannot saturate a slot (upper bound25500). Beyond257 snapshots, a deterministic action can saturate65535 and distort later averages; a larger campaign must first address accumulator width or a separately validated averaging schedule. Increasing iteration count alone is not a safe extension.

The frozen configuration contains the maximum resource budget. ZOOM8_STORE_GB and ZOOM8_THREADS may reduce operational resources without changing game/menu/schedule/seed. Actual values are written into each checkpoint. Parallel Hogwild runs are stochastic and do not promise bitwise identity across thread counts. Tests verify exact serial save/load continuation.

The separately frozen averaging-density candidate uses configuration v3 and adds preflop phi samples every10iterations in an independent RNG domain, retaining every original1000-iteration averaging event and primary RNG consumption. Default v2 has no extra samples. Extra averaging only reads existing regrets and increments phi. Serial tests and the independent raw-checkpoint verifier require identical current-regret bytes and postflop snapshots; the actual A/B is separately versioned under averaging-density-v1. Denser sampling does not repair the inherited support-conditioned approximation or establish multiplayer equilibrium guarantees. It must improve independent outcomes before being considered useful.

CLI at the repository root:

```powershell
python -m verification.zoom8_selfplay.dependencies
cargo build --release --locked --offline --manifest-path learning/zoom8_mccfr/Cargo.toml --bins
./learning/zoom8_mccfr/target/release/zoom8_mccfr.exe init NEW_CONFIG.json 11
./learning/zoom8_mccfr/target/release/zoom8_mccfr.exe train NEW_CONFIG.json NEW_RUN 50000 300
./learning/zoom8_mccfr/target/release/zoom8_mccfr.exe export NEW_RUN NEW_POLICY.bin
./learning/zoom8_mccfr/target/release/zoom8_mccfr.exe export-average NEW_RUN/checkpoint-50000 NEW_AVERAGE_POLICY.bin
```

The generated upstream dependency tree is not checked into Git. On a fresh checkout, supply a pristine Poker Sharingan source tree at the pinned commit with `python -m verification.zoom8_selfplay.dependencies --source ABSOLUTE_SOURCE_DIRECTORY`. The helper verifies all422 original Git blob identities, applies the existing Windows-only shim in a new scratch copy, and verifies423 resulting file hashes. It never downloads anything or overwrites an existing dependency tree. Cargo's offline build also requires its locked dependencies in the local registry cache. Real bucket files remain separate under the exact paths/hashes in each training configuration; source verification does not restore or fabricate bucket/model data.

Both export commands accept either a run directory or an exact committed checkpoint. `export` retains upstream average-or-current semantics. `export-average` uses an available accumulated average and exports zero weights otherwise; evaluation then uses explicit uniform legal actions. This ablation is required to distinguish current-regret fallback from genuine accumulated learning. New exports publish `.export.json` sidecars with mode, raw/snapshot/policy hashes and available/empty counts. The stored hash does not reveal separate postflop streets, so whole-file counters report postflop in aggregate; actual query logs provide street-specific counts. No original training checkpoint is changed by either export.

The main campaign controller and resource logs live under verification/zoom8_selfplay and experiments/generated/zoom8-selfplay-v1. Actual model/checkpoint files are retained under E:/eightzoom-selfplay-200bb-v1-20261125. CLI arguments use iterations, each containing eight player traversals. These are distinct from terminal leaf evaluations and independent complete evaluation hands.

Native evaluate compares frozen exports, uniform and fold/free-check under three fixed synthetic mechanisms and eight Hero positions per common full-deal cluster. All opponents are restricted to the candidate action menu in this first benchmark. Missing rows use explicit uniform legal fallback. The source_query histogram supports independent checks of genuine accumulated policy versus empty-average current-regret substitutions. Candidate's evaluation-only mccfr-eval bridge adds the unchanged frozen Teacher against the same field; Teacher's emitted legal sizes remain unprojected. Human strength and arbitrary off-menu opponent robustness require further evidence.
