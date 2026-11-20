# Universal Zoom8 Implementation Plan

> For agentic workers: execute inline with superpowers:executing-plans; use TDD and one whole-branch independent review.

**Goal:** Deliver mixed-stack MCCFR training and honest, reproducible evaluation, then controlled tree expansion and evidence-based knowledge/opponent adaptation.
**Architecture:** Preserve the cash engine. Add a separate versioned universal trainer/policy using stable action identities, public state abstraction and a shared regret table. Keep old formats and entry points independent.
**Tech Stack:** Rust, existing rand/rayon/bincode/serde dependencies, Python for frozen experiment orchestration.
**Spec:** User's eightzoom master brief and approved audit/roadmap in this chat (2026-11-20).

## Global constraints

- 8 seats; SB/BB/live UTG straddle 1/2/4; no ante; original BB=2 table chips; internal chips=0.01 table chips.
- Each starting stack independently 50–300 original BB, increments 0.005BB.
- Default rake 5%, cap 5BB per hand, preflop rake off; configurable and checked on load.
- One trained policy across stacks; preserve position-specific stack structure. Do not package separate fixed-profile policies as generalization.
- Retain original license. Preserve existing mix model and entry points. No live gambling integration.
- Actual MCCFR counterfactual updates; report abstraction, fallback, coverage and multiplayer theoretical limitations explicitly.
- No claims about human win rates; promotion requires held-out paired evaluation. Books have not been supplied.

## Review focus

1. Distinct legal action identities must never share regret vector positions after clipping/aliasing.
2. Public state keys must not read opponents' cards or undealt board.
3. Resuming must reject rule/abstraction/config mismatches and preserve deterministic single-thread training.
4. Runtime invalid/unsupported state must be explicit; a fallback must not count as learned.
5. Evaluation/adaptation must not leak held-out outcomes into baseline training or invent measured EV.

## Task 1 — Repair and pin the baseline

Files: candidate/src/engine.rs, clone.rs, slumbot.rs, cfr.rs; probe/src/engine.rs.

Interface: add checked public-board installation distinct from force_board_card (solver-only overwrite). Preserve a valid unseen deck for later reveals; validate duplicates and monotonic visible prefixes before mutation.

- [ ] RED: reproduce the existing clone/slumbot failures; add board-prefix reveal/preservation/invalid-input regressions.
- [ ] GREEN: fix replay injection at the correct boundary and retain dealt-card solver semantics.
- [ ] Establish deterministic small-training tests using local Rayon pools; keep parallel smoke separately.
- [ ] Verify baseline suite and probe suite; commit.

## Task 2 — Universal strategy state and MCCFR core

Files: new candidate/src/universal.rs, universal_state.rs, universal_tests.rs; candidate/src/main.rs.

Interfaces: UniversalConfig, UniversalTrainer::new/train/checkpoint/load, UniversalPolicy::decide; public decision key and ActionId mapping shared by train/play. Versioned file envelope separates checkpoint from inference policy.

State: normalize seats to BTN. Record actor/street, ordered stack-depth abstraction, per-seat normalized remaining/committed chips, folded/all-in/raise-rights state, public betting history, own private bucket and ordered legal ActionIds. Never use actual opponent cards. Keep full public history; private abstraction remains lossy and labeled as such.

Actions: stable Fold/CheckCall/Bet(size-id)/AllIn identities; concrete amounts from legal engine bounds, aliases deterministically deduplicated. Keep menu identity in keys and saved entries.

Training: external sampling, a root stack distribution sampled by traversal index and seed independently of worker schedule; own-action expansion, opponent sampling, regret matching, weighted average. Start with no pruning/off-policy focus. Single-thread determinism is contractual; parallel runs are asynchronous and statistically evaluated.

- [ ] RED: old 50BB/300BB collision, clipped sizing identity, hidden-card independence, mixed-profile sharing, save/resume equality and incompatible/corrupt format rejection.
- [ ] GREEN: implement state/action encoder and standalone shared-table external-sampling trainer.
- [ ] Add exact tiny-game reference for regret update and average accumulation; enforce finite normalized legal distributions.
- [ ] Verify checkpoint continuation equals uninterrupted single-thread execution; commit.

## Task 3 — CLI and end-to-end mixed-stack play

Files: new candidate/src/universal_cli.rs; main.rs; root .gitignore; README.txt.

Commands: zoom8-universal train/play/inspect. Train accepts iterations, seed, threads, resume, checkpoint/output, memory/node budget and fees. Play accepts model, explicit eight stacks or held-out random lineups, hands/seed and trace.

- [ ] RED: CLI trains two different profiles in one run, saves/restores, rejects changed metadata, completes all four streets with normalized legal action output.
- [ ] GREEN: implement typed argument validation and bounded execution; preserve old files.
- [ ] Emit visits/fallback per street and peak table size; make resource truncation explicit.
- [ ] Verify release build, old-model smoke and all suites; commit M1.

## Task 4 — Frozen cross-stack evaluation (M2)

Files: new candidate/src/universal_eval.rs; evaluation fixtures/config.

Use frozen independent decks and held-out fractional stacks and ordered combinations; paired duplicate-deal comparison against mix/fixed baselines and independently implemented synthetic opponents. Cluster uncertainty by independent deck, not seat actions. Separate calibration and final sets.

- [ ] RED/GREEN: fixture separation, identical-policy paired zero, chip/fee invariants, report per-street learned coverage and per-pool/position uncertainty.
- [ ] Implement fail-closed promotion gate, including minimum independent deals and no claiming quality from smoke budgets.
- [ ] Run bounded experiment, preserve actual report; allow gate failure without relabeling it a success.

## Task 5 — Controlled tree/abstraction expansion (M3)

- [ ] RED/GREEN: configurable coarse/wide action menu and card bucket settings persisted and checked on resume.
- [ ] Compare candidates on calibration data, final gate only on frozen final set; benchmark memory and throughput.
- [ ] Retain baseline unless candidate passes the gate.

## Task 6 — Evidence-based learning interfaces (M4)

- [ ] RED/GREEN: separate player observations from posterior inference and player-pool priors; condition by position/street/opportunity.
- [ ] RED/GREEN: knowledge records retain source, conditions, counterexamples, evidence and validation status; only validated candidates may affect an experiment.
- [ ] Offline candidate generation/evaluation only; never silently replace a promoted strategy. No book-derived learning claims without supplied source material.

## Status interpretation

Implementation, tests and strategy-quality validation are separate. A failed statistical gate leaves a functioning research prototype and an unpromoted candidate; it does not establish a strong poker strategy.

## Implementation record — 2026-11-20

- M1 implemented and independently reviewed. Public state key version 3 includes all seats' raise rights and suit-canonical MC inputs. Fixed raw observation/deck synchronization; generic checkpoint configuration and training modes are preserved.
- M2 evaluation implemented. Reports bind both artifacts to pre-load/post-run hashes; compare with designated incumbent SHA256; retain per-pool and per-position paired confidence intervals. Smoke runs, calibration data, other references and experimental knowledge cannot authorize promotion.
- M3 includes persistent coarse/wide menus and a tested reduction of folded-seat unused-stack distinctions. The latter discards historical stack context and is an explicit lossy-recall approximation. Bounded coarse and wider-menu calibration candidates failed. No quality upgrade is claimed.
- M4 data/experiment interfaces implemented: immutable scoped observations; leave-one-player-out pool priors with posterior uncertainty; source-backed executable knowledge conditions; candidate-only distribution reweighting and evaluation. Book extraction and proven strategy adaptation remain unfinished because sources/validation are absent.
- A 100,000-traversal attempt hit the 4,000,000-node limit after its valid 75,000 checkpoint. Recovery produced a 75,001-traversal policy. No partial failed batch was exported.
- Full source-built CLI commands and actual experiment reports are linked in the root README. Large unpromoted models/checkpoints remain local under experiments/generated; the frozen mix model stays unchanged.
- Deferred minor: preflop checked-to observation metadata does not yet enforce position 3; observations are scoped and do not auto-activate a policy.
