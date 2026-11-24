# SHARINGAN Training Reproduction V1

**Goal:** Pinned public six-player 100BB medium/169/200/200/200 training from scratch, seeds 11/22/33, honest independent evaluation.
**Budget:** 2026-11-24T13:17:18Z to 15:17:18Z. No paid API/server/full public weights/8max migration.
**Source:** 6a11d9b4e44e4819ed5eacb53552118ed1374f1b; inherited OS-only shim, no MCCFR replacement.

- [x] Audit original train/export/compact, traversal, schedule, regrets/phi, snapshots and PLBP4 resume.
- [x] Original CLI 16-iteration pilot, real bucket tables, explicit 6GB store and 16 threads; stop before full, RAM below4GiB or deadline.
- [x] Freeze config, stages and immutable complete checkpoint bundles; verify schedule equivalence and resume metadata.
- [x] Three seeds with same stage/traversal budget and independent exports.
- [x] PLBP4 semantic restore/export check and single-thread continuous-vs-resumed comparison.
- [x] Freeze independent paired clusters/opponents; evaluate early/late and fold/check. Teacher/public full comparisons stopped after negative quality gate, explicitly uncompleted.
- [x] Cluster CI, tails, coverage, real resource limits, server costs from official dated sources.
- [x] Independent review, artifacts and commands ready for Git delivery; no automatic next phase.

Ruling: Changing CLI stage total requires identical full scaled Schedule and snapshot interval to frozen final target; no hidden shortened warmup/pruning.
Ruling: Upstream checkpoint/progress/sums are not one atomic transaction. Publish only quiescent hashed immutable bundles; never resume a half-written working directory.
Ruling: Iterations, traversals and nodes differ. Uninstrumented terminal leaves/full played training hands are unavailable, not fabricated.

Final experimental status: FAIL on the frozen aggregate gain/fold/tail gates. Completed actual training and correctness checks; no further training after negative evaluation. Full Teacher/public-model return baselines remain uncompleted under the authorized stopping condition.
