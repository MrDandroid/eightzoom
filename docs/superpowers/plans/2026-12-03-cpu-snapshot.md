# Exact snapshot collection acceleration plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Execute inline; independent final review before resuming training.

**Goal:** Remove the measured serial snapshot bottleneck while preserving every strategy record and its exact fingerprint/encoding, then resume the already authorized three-seed continuation.

**Architecture:** Parallel read of the quiescent Store, sort collected key/regret records and bulk-build the same BTreeMap. Keep the old serial implementation behind an audit feature as an independent comparator. Measure both on the same real checkpoint. No MCCFR, menu, reward, cadence, averaging weights or policy file changes.

**Tech Stack:** Existing Rust/Rayon, Windows Release, Python resource guards.

**Spec:** User Dec03 explicitly reprioritized CPU utilization fix before further training. Existing campaign froze at `4ae6f13`; live ETW identified capture_resumed51.33% CPU samples and history encoding12.93% over86.87s. Original campaign stopped cleanly; seed11=1.4M, seed22=1.034M, seed33=1M, all preserved. No blind test started.

## Global Constraints

- Existing 8-player200BB, 1/2/4Chip straddle, rake5% cap10BB; original BB200ticks unchanged.
- Preserve all models, snapshots, raw sums and fingerprints. Do not reduce snapshot frequency or skip records.
- API/server cost0; existing automatic ~19.99GiB memory budget and system available4GiB/diskfree80GiB floors remain.
- New benchmarks max30min local compute; compare one frozen state sequentially to avoid simultaneous Stores.
- Reuse the original development/final deck seeds and quality gates when training resumes. Record new implementation hashes; do not overwrite original frozen protocol or rerun blind results.

## Approaches

- Chosen: parallel collection, parallel sort and sorted bulk BTreeMap construction; deterministic output, isolated collector change.
- Deferred: maintain a dirty-key/incremental index; more complex persistence and correctness state.
- Rejected: fewer snapshots, dropped rows or changed averaging; changes the learning experiment.

## Review Focus

- Quiescence and atomic read visibility; no capture during updates.
- Duplicate keys and invalid slot shapes must still fail.
- Empty/postflop-only states, negative regrets and unusual action counts must be preserved.
- Parallel output and serialized bytes must exactly match the serial reference, including resumed profile identity.
- Additional temporary vectors must stay within the existing RAM guard.

### Task1: Parallel exact collector

Files: `learning/zoom8_average_v2/src/policy.rs`, existing `tests.rs`, `Cargo.toml`.

- [x] Add independent old-loop comparison tests before implementation, observe missing audit reference failure.
- [x] Replace only row collection with parallel read/sort/bulk build; retain validation and canonical fingerprint logic.
- [x] Run full library/default feature tests and keep all previous behavioral tests passing.

### Task2: Real-state benchmark

Files: new audit-feature-only `capture_bench.rs`, guarded output scripts.

- [x] Load the same real1.4M state once at its actual Store geometry; record serial and parallel timings, worker count, peak RAM, snapshot SHA/size and fingerprint.
- [x] Verify byte equality and unchanged raw checkpoint hash. Preserve all raw outputs.
- [x] If speed has not improved, inspect the new profile before another change; do not bundle unrelated fixes.
- [x] Independent review and Release build, commit verified implementation.

### Task3: Resume original experiment

- [ ] Re-freeze implementation hashes while preserving original decks/gates and all completed checkpoints.
- [ ] Resume seed22 from1.034M and seed33 from1M; reuse seed11 completed1.2M/1.4M states.
- [ ] Complete the independent assessment or explicit frozen resource/power stop; deliver actual outcome and measured speedup.

## Evidence and rulings

- Real1.4M checkpoint: 27,200,198 source rows, 188,946,558-byte canonical snapshot. Median of3trials: serial8.4594781s, parallel20 2.4955309s (3.39x collector speedup), parallel1 8.6297973s. Whole snapshot SHA/fingerprint identical in all methods. Peak guarded charge11,035,381,760 bytes (~10.28GiB).
- Real full pipeline old/new defaultRelease, one worker, same1.4M source ->1.401M: raw/average/sums SHA and all snapshot metadata identical. Both output directories retained. This is exactness evidence, not a20worker whole-training speed claim.
- 277 Python and101 Rust default-feature tests pass. Independent Rust review clean; initial serial-pool concern was retracted after inspecting actual live train_growth --threads20 wiring. Recovery review identified ancestor blind-restart and proof-binding gaps; fixed with exclusive successor claims, chained identical-binary checks and mutation tests. Final review has no important findings; chained-resume test also added.
- Raw evidence: `E:/eightzoom/outputs/zoom8-cpu-snapshot-1796232786823720800`. Summary: `experiments/zoom8-cpu-snapshot-v1/result.json`.
- Ruling: re-freeze implementation only, retaining original budget deadlines/decks/gates; reuse seed11 completed states and seed22 partial state. Old protocol/result are not overwritten. Only the latest recovery successor may be resumed; no second blind attempt through an ancestor.
