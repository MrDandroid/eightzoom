# Three-seed continuation and independent assessment implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Execute inline; one independent code review before running the campaign.

**Goal:** Continue frozen 1M models to 1.2M and 1.4M without changing learning math, then assess on independent full-deal clusters.

**Architecture:** Parameterize the existing guarded live controller with explicit seed, target and deadline. A small campaign orchestrator runs it sequentially and reuses the native evaluator and existing paired statistics. Preserve every old checkpoint; new history stays segmented and bounded in RAM.

**Tech Stack:** Python, existing Windows Release binaries, unittest, NumPy, psutil.

**Spec:** User's accepted recommendation: fixed-budget continuation of three seeds, 20 workers, automatic RAM budget, independent learning curves and no automatic promotion.

## Global Constraints

- 8 players, 200 original BB, 1/2/4 Chip UTG live straddle, 5% rake capped at 10BB, existing tick/menu/algorithm unchanged.
- Three common frozen 1M baselines, seeds 11/22/33; targets 1.2M and 1.4M. Existing seed11 1.122M branch remains intact.
- Resolve RAM once as available minus 4GiB, hard available floor 4GiB, soft save floor 5GiB; E free floor 80GiB; all 20 available workers, no simultaneous Stores.
- Maximum 12h campaign wall time, training sub-budget 6h; reserve save time. API/server cost zero.
- Freeze code/executable/config/source hashes and independent development/final deck seeds before execution. Final per arm once only, with exact sample size frozen after development power/cost calculation.
- Practical improvement +25BB/100, lower 95% paired CI >0, >=2 positive seeds; inherited source/fold/tail gates. Minimum 8192, maximum 65536 independent clusters. Insufficient budget => INCONCLUSIVE without underpowered blind test.
- Synthetic opponent evidence is not human strength; Teacher practice default unchanged.

## Review Focus

- Resuming seed22/33 must never become the default seed11 source.
- Resource stops or incomplete checkpoints must prevent final PASS, preserve all durable data.
- A required sample size above the cap must stop, not be silently clamped.
- Final sample must use new deck seeds, paired complete-hand returns and frozen manifests.
- GUI must attach to the actual campaign and show seed/target/saved progress, not create a second trainer.

### Task 1: Guarded controller parameters

Files: `verification/zoom8_selfplay/live_training.py`, `verification/zoom8_selfplay/test_learning_campaign.py`.

- [x] Add failing tests for seed/target validation, default seed11 source protection, campaign identity and time guard.
- [x] Add explicit request fields, retain existing default behavior, validate source against actual seed.
- [x] Run controller/progress/capacity tests; keep learning math untouched.

### Task 2: Frozen campaign runner and statistics

Files: `verification/zoom8_selfplay/learning_campaign.py`, `verification/zoom8_selfplay/test_learning_campaign.py`.

- [x] Test sample-size cap and budget rejection, native protocol/hash rejection and paired scoring.
- [x] Implement freeze -> sequential continuation -> development assessment -> power/cost freeze -> one final assessment -> report.
- [x] Reuse guarded process ownership and existing statistical functions; serialize all heavy jobs and record real CPU/RAM/disk/wall metrics.
- [x] Independent review, correct material findings, run tests, commit before freezing campaign inputs.

### Task 3: Execute and deliver

- [ ] Launch campaign; attach existing progress UI and monitor actual durable progress/resources.
- [ ] Complete until target/evidence or a declared budget/resource stop. Do not replace failed runs with new deck sets.
- [ ] Preserve raw data, summarize actual learning/tail/source results, commands and commit; mark PASS/FAIL/INCONCLUSIVE honestly.

## Ledger

- Initial inventory: no active native trainer, ~558GiB E free, automatic budget ~19.9GiB. Common 1M models exist for all three seeds. Historical 500k->1M result had a significant adverse categorical source; no promotion was earned.
- Ruling: 1.4M is a finite local target because current measured arena use fits the automatic plan at this scale; 2M cannot be promised within 32GB. This is a budgeted learning assessment, not a claim that 1.4M reaches final strength.
- Verification: 275 Python tests pass; git diff --check clean. Independent review found control cost scaling and GUI transition gaps, both corrected. Added partial-checkpoint campaign-stop test: resources stop -> durable partial checkpoint retained -> no blind test. Remaining test limitation: no fully mocked successful long campaign; actual native execution is the integration verification.
