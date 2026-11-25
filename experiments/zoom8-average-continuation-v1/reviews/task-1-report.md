# Native continuation implementation

Status: implemented, all 16 native tests passed, release built, ready for independent review. No real model was opened or trained. No commit made.

Changed files:
- learning/zoom8_average_v2/src/continuation.rs (native CLI, independent child plan, read-only parent restore, child checkpoint and resume, three new native fixtures)
- learning/zoom8_average_v2/src/pilot.rs (share verified-manifest restore and production bucket/config loading, explicitly supply the publication boundaries, expose existing tiny fixture within the pilot module)
- learning/zoom8_average_v2/src/main.rs (dispatch continue)

The parent descriptor includes its canonical path, exact complete.json SHA256 and the existing verified manifest with all five bundle file SHA256 values plus config SHA256. On every invocation the full parent bundle and supplied configuration are checked. Parent top-level export aliases are ignored and are never modified. Parent and child directories must be disjoint. The child writes its own lock, continuation-plan.json and a byte-exact copy of config.json. On child resume every committed child bundle is verified and its child-only export aliases checked/repaired. Already-published targets may be verified idempotently with --resume. Interrupted work after a committed checkpoint restarts from that checkpoint. An interruption before the first committed checkpoint can restart from the parent after a complete child plan was initialized; an interrupted initialization lacking ownership/config/plan is rejected. An unpublished private .stage directory can remain after a forced stop; it is never considered committed.

Proof and commands (relative to repository root):
- experiments/generated/zoom8-average-continuation-implementation/red.log: two fixture compile failures as intended before the interface/predicate existed.
- green.log in the same directory: 2 targeted tests passed; full.log: cargo test --locked --manifest-path learning/zoom8_average_v2/Cargo.toml --target-dir experiments/generated/zoom8-average-continuation-target -j 2, 10 library + 6 binary + 0 doctests; no failures. Thirteen prior tests plus three continuation tests.
- Tests cover all six checkpoint files byte-identical to uninterrupted at 4 and 6 after parent 2; unchanged parent inventory and config bytes; rejects wrong seed, changed parent identity or raw data, output nested inside parent, repeated fresh initialization, partial committed directory. The third fixture publishes between two native postflop folds, resumes with an expired deadline, confirms the prior checkpoint, resumes successfully, and verifies the parent alias remains absent.
- build.log: cargo build --locked --release --manifest-path learning/zoom8_average_v2/Cargo.toml --target-dir experiments/generated/zoom8-average-continuation-target -j 2, exit 0.
- invalid-cli.log: release continue --seed 11 --target 25000 --seconds 10 rejected before any I/O, exit 1.
- New binary SHA256 66ba54d7712c652be4b109e42a8afa384b06f191c5b5e11a3b731444b1034b6e. Frozen old binary verified SHA256 7c44d50b237ce7f70b9ea81faef5a6c1efd75fb239a24dc26ec91947e2af9d88.

Existing dependency warning for unused resample_hidden_profiled persists. Real scale, memory headroom, time guards, parent archive identity and live trajectory remain the controller/review task. CLI arguments --seed, --buckets, --parent-run, --out-dir, --target and --seconds are required. The seed set is 11/22/33, targets 75000/100000, child deadline 1..1800 s.

## Controller fix 1

Changed only verification/zoom8_selfplay/average_continue.py and verification/zoom8_selfplay/test_average_continue.py. The original 512-cluster deck selects all common milestones, including the 75000 intermediate exports if all seeds reached 100000. The new 2048-cluster deck uses the 50000 parents and common final stage. Before each judge job, all four bucket files are checked against the identities frozen from the parent configs and checked across seeds. Selected model and sidecar bytes must match the immutable checkpoint manifest, parent manifests must match the freeze, and sidecar identities must match the model, original config, buckets and requested boundary. Freeze verifies the evaluator against the previous pilot-native-judge.result.json executable SHA.

The controller refuses any differently named future launch when either log directory has stdout, stderr or resource evidence without its corresponding wall-time result. Negative or nonfinite results also fail closed. Each job gets a 10-second allowance for monitor polling and shutdown within the existing remaining shared budget. OS monitor checks are sampled. A genuinely interrupted historical job requires reconciliation before another job may start.

Validation command: C:/Users/Administrator/.codex/outputs/eightzoom-neural-runtime/Scripts/python.exe -m unittest -v verification.zoom8_selfplay.test_average_continue. The default system Python lacks psutil; the existing project runtime was used to reproduce the pre-fix failures against fix1-before and then run the fixed tests. Logs in experiments/generated/zoom8-average-continuation-implementation/fix1-red.log and fix1-green.log. Red: two failing assertions and two missing provenance/model-selection helpers; green: eight tests passed, including every deck/common-stage pairing, replaced model/sidecar, changed evaluator/bucket, orphan evidence in either directory and shutdown reserve. No real job, model, build, or freeze was run in this fix.
