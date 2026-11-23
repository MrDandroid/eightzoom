# Compact Abstraction Blueprint Pilot V1 Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development. User authorized continuous execution, with no intermediate approval stops.

**Goal:** Execute one controlled A/B representation experiment, measure recall, common-probe support, conditional aliasing and held-out eight-seat returns within16h development /8h aggregate computation.

**Architecture:** Existing linked worktree, new independent experiment branch. Preserve production engine/models and old behavior. New child module may inspect existing private Blueprint keys; both arms use one regret-only Linear external-sampling kernel and identical historical snapshot mixtures. Independent Python Oracle and statistics assess the candidate.

**Tech Stack:** Existing Rust Windows Release/Cargo, standard Python and existing psutil for resource accounting; no new ML runtime or API.

**Spec:** Current user's Compact Abstraction Blueprint Pilot V1, plus rule and architecture context in `docs/LEARNING_ARCHITECTURE_DECISION_V1.md`.

## Global Constraints

-8 seats,100BB each,SB100/BB200/Straddle400 ticks;5% rake cap5BB, noflopnodrop. Profile remains configurable.
-Only representation differs between paired A/B. No Teacher labels, leaf values or fallback; uniform missing-row fallback recorded.
-Three paired seeds; shared probes and decks. End task on PASS/FAIL/INCONCLUSIVE, no next algorithm or budget increase.
-All expensive subprocesses go through one aggregate budget ledger;16h calendar development bound and8h aggregate subprocess wall cap. Build/test/generation/audit/evaluation costs included. Conservative initial setup charge recorded separately.

## Review Focus

-Merged own observations violate perfect recall even when raw engine could reconstruct them: provide actual same-B/different-A witnesses.
-Menu identity must include concrete amounts, not just abstract action IDs; audit merged states.
-Coverage uses common cluster-normalized probes and snapshot mixture mass, never a union of keys or policy-specific denominator.
-Snapshot selected once per seat/hand; missing rows remain explicit. Historical mixture is not CFR realization-weighted average.
-Paired inference clusters include seat rotations and correlated seeds. Point floor25 and CI>0 power planned at true50, not25.

## Tasks

- [ ] Resource controller: failing cap/failure/timeout tests, implement metered subprocess runner; initialize immutable resource limits.
- [ ] Rust representation/train/probe/coverage interfaces: test A unchanged and B current-only fields; add regret-only kernel without altering old step; test checkpoint resume, hidden-card invariance, suit equivalence and mixtures.
- [ ] Independent recall/aliasing: audit legal semantics and unique real states; exact conditional river values with finite visible-only ranges; test Jensen gap and collision handling.
- [ ] Independent statistics: paired-cluster CI/tails/combined-gate power tests; implement frozen methods and clear insufficient-power handling.
- [ ] Baseline then Windows Release build in isolated target dir, preserve old executable; run relevant existing and new tests under budget.
- [ ] Freeze common probes, three seeds, representation specification, collision/risk gates. Pilot throughput to choose shared work budget before final data.
- [ ] Train paired arms and export10/50/100% snapshot stages, unless a documented hard stop applies; measure resources/support/aliasing.
- [ ] Use development variance and throughput to freeze independent final sample size and hashes; one new held-out evaluation only if its gates and budget permit.
- [ ] Independent review, raw artifacts and complete result summary, reproduce commands, commit/push experiment branch. No further development after final conclusion.
