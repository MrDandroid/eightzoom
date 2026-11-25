# Versioned preflop averaging correction

This separate crate depends on the frozen `learning/zoom8_mccfr` trainer. It does not overwrite that trainer, its binaries, checkpoints, phi values or released policies. The inherited implementation and Apache-2.0 attribution are documented in the parent crate's UPSTREAM-NOTICE and UPSTREAM-LICENSE.

The old average-policy traversal stops at missing infosets and skips zero-probability opponent branches. This candidate samples the averaging player's actions and enumerates **all** opponent actions, continuing through missing rows with a declared uniform policy. It reads an immutable current-regret snapshot after a completed native iteration boundary. Its independent random stream does not consume the native trainer's RNG. Independent finite-tree tests compare the actual counts with an explicitly enumerated reference and check that the native training state remains unchanged.

These are own-reach counts over explicitly selected frozen snapshots. They do not reproduce the paper's per-player microstep timing, establish perfect recall, or provide an eight-player equilibrium guarantee. The [Pluribus supplement's UPDATE-STRATEGY procedure](https://noambrown.com/papers/19-Science-Superhuman_Supp.pdf) motivates the full opponent traversal; the source adaptation and snapshot cadence remain our implementation choices.

Every complete cycle contains all eight player passes. Censoring any pass discards that cycle's increments. Each saved row includes an action-history witness, preflop bucket and counts; loading reconstructs the legal menu and checks its key and shape. Checked u64 counts replace the old phi accumulator. A format/profile/source mismatch is rejected. Missing corrected rows use explicit uniform legal actions. There is no Teacher or current-regret inference fallback.

The current pilot uses the existing eight-player, 200 original BB engine: SB100ticks, BB200ticks, fixed live UTG straddle400ticks, no ante, 5% rake capped10BB and preflop exemption. One tick is0.01Chip. The active game profile is embedded from `configs/zoom8-selfplay-current.json`, and new runs use the separate `zoom8-corrected-early-pilot-rake10-config-v1` identity. Actual preflop169 and postflop200/200/200 bucket tables and the original full action menu are retained. No100BB constant is introduced into the engine.

The previous correction/continuation experiments, their100000-iteration models and released practice versions remain frozen under the5BB cap. Their model/config hashes and source archives are unchanged. A current10BB run cannot resume a5BB checkpoint as the same trajectory: the config/rule comparison rejects it before creating child output. Start a new versioned run for the changed payoff rules. The old benchmark-root resource fixtures and historical controllers are legacy5BB tools, not10BB experiment evidence.

The three-seed pilot freezes corrected preflop samples every1000 completed iterations, starting at1000, with equal selected-snapshot weights. Postflop uses the native pure average of snapshots at10000-iteration intervals. This **new declared schedule differs from the old dense-average candidate**; early-versus-late results are not a clean causal estimate of the averaging correction versus that older candidate.

Immutable checkpoint directories at10000 and50000 contain native raw training state, postflop sums, corrected overlay, a separate hybrid PLBP4 inference export, its descriptor and a hash manifest. The export discards old preflop phi/current values, includes corrected keys absent from the native store, and uses only pure postflop snapshot weights. Its sidecar marks it inference-only. Resume loads the raw parent and all averaging state, never the inference export. Tiny native tests require byte-identical uninterrupted versus resumed bundles.

Build and verify from the repository root, with the pinned upstream dependency prepared as described in the parent README:

```powershell
$env:CARGO_TARGET_DIR = "$PWD/experiments/generated/zoom8-rake10-target"
cargo test --locked --offline --manifest-path learning/zoom8_average_v2/Cargo.toml
cargo build --release --locked --offline --manifest-path learning/zoom8_average_v2/Cargo.toml
```

The historical guarded experiment commands below reproduce the **5BB** experiment using its archived source/release. They are retained for historical evidence, not as the current10BB training controller:

```powershell
$env:ZOOM8_AVERAGE_ROOT = 'E:/eightzoom-average-reproduction-NEW'
$env:ZOOM8_AVERAGE_LOGS = "$PWD/experiments/generated/average-reproduction-NEW"
python -m verification.zoom8_selfplay.average_correction matrix
python -m verification.zoom8_selfplay.average_correction pilot
python -m verification.zoom8_selfplay.average_correction judge
python -m verification.zoom8_selfplay.average_correction audit
python -m verification.zoom8_selfplay.average_correction resume-check
```

The controller requires the actual bucket files at its configured path and the unchanged native evaluate.exe. It enforces cumulative7200seconds of child-process wall time including a300second development reservation, >=4GiB available RAM, >=500GiB free E:, and <=28GB new unique logical file bytes. Hard-linked export aliases count once. It does not change the Windows cache/pagefile or call paid services. Existing jobs and experiment artifacts are not overwritten. This controller is a bounded experiment, not a background training service.

For a production checkpoint load without another training iteration, use the completed pilot path, same seed/buckets/config, target50000 and `--resume`; the requested target must equal its latest saved checkpoint. To continue beyond50000, a new reviewed profile/controller and budget are required.

The resource matrix measures the initial policy and a1000-iteration warmup. It does not measure copying or averaging the old750000-iteration policy. Positive exported-weight decisions in the judge measure coverage on that trajectory; counts can originate from uniformly sampled unvisited regret rows and are not independently verified strong actions. Training iterations, eight-player traversals, averaging-tree node visits and complete evaluation hands are reported separately.

The delivered5BB raw evidence and final figures are in `experiments/zoom8-average-correction-v1` and `experiments/zoom8-average-continuation-v1`. Current10BB rule checks and Windows build evidence are in `experiments/zoom8-rake10-v1`; no10BB bulk training or strategy-strength result is claimed by the rule change. This is not a replacement for the practice table or evidence of profitability against human players.
