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

### User-prioritized second optimization (Dec03)

User judged the first2.3–2.5x whole-batch gain insufficient and asked about further optimization. New live ETW60.45s/0lost still shows large parallel record-copy/allocation work (~40% identifiable CPU branch), history encoding14.37%, post-mean fold19.06%. Campaign successor stopped cleanly at seed22=1.127M; seed11=1.4M retained, no blind run.

- [ ] Add opt-in, sharded allocation observations in Trainer (metadata only; no RNG, regret, reward or strategy changes).
- [ ] Add quiescent capture cache: rebuild structural key/slot index once after restore, discover new preflop keys, recycle row containers; refresh every current regret value at every existing snapshot boundary.
- [ ] Preserve Store/checkpoint/policy formats. Reinitialize cache on native10k restart; use weak Store identity to reject wrong-state reuse.
- [ ] Charge additional structural-cache memory explicitly in capacity planning, preserving at least1GiB growth margin and unchanged hard RAM/disk guards.
- [ ] Buffer byte-identical fingerprint/snapshot hashing if isolated evidence and tests support it; never change floating summation order or omit rows.
- [ ] Prove cache across updates/new keys/restart against independent serial capture, then same real-state and full-pipeline SHA comparisons. Re-profile/measure whole batches; no assumed20x/10x guarantee.
- [ ] Re-freeze through the latest successor only, retain original decks/gates/budgets, and continue the original learning assessment.

### Latest user override: continuous main training

User explicitly superseded the finite campaign: first finish CPU optimization and correctness/performance validation, then continue the latest main seed11 checkpoint with all available20workers. No total time/final iteration cap; only system available RAM4GiB and disk free50GiB resource floors, or manual stop/program failure. The previous fixed RSS cap and campaign deadline do not apply. Preserve every old seed/model/report; no automatic blind test or policy promotion.

- [x] Frozen real1.4M capture: cached20 median0.499s vs parallel20 median2.518s; original golden snapshot SHA/fingerprint unchanged. One-time cache initialization1.736s.
- [x] New-key refresh, concurrent1/4/20worker observations and save/load/rebuild checked against independent serial capture.
- [ ] Live-mode one-worker full training/raw/average/sums/snapshot equality.
- [ ] Paired20worker whole-batch speed measurement, including native10k postflop fold.
- [ ] Independent code/resource-controller review and all relevant tests.
- [ ] Publish verified Release and start one continuous main job, observe real saved checkpoint/resume.

Allocation admission is recalculated from currently available RAM minus4GiB; it is not a fixed RSS stop. Checkpoint disk reservation must not spend the50GiB floor. Periodic50k saves and per-process save windows automatically resume and are not final endpoints.

## Second optimization final verification

- Exact cache, all fresh values/new-key observation and recycle/restart lifecycle implemented. Cache/container memory explicitly charged; principal encoder peak also charged using source count N and snapshot bytes F: max(48N,40N+2F,24N+4F)+128MiB.
- Actual1.4M canonical snapshot golden SHA unchanged across real1/5/10/20worker tests.40/80pools cover concurrency correctness only, not server speed. Windows default cross-group counting fixed with read-only APIs; special affinity/job/CPUset constraints still need host validation.
- Intermediate whole-batch v2 showed history encoding as a major remaining cost. Added ordered independent-row parallel encoding, preserving original per-row f32 operations and complete byte stream; old encoder retained as reference/small-input fallback.
- Final defaultRelease one-worker1000-update proof: all raw/average/sums SHA and snapshot metadata exactly match previous reference.20worker10k batches including postflop fold:52.7924s ->18.872s (~2.797x); total load/train/save/export jobs278.55s ->236.04s.
-287Python +104averageRust +120MCCFRRust tests pass. Independent code/controller/encoder reviews have no remaining important findings.
- Raw evidence: E:/eightzoom/outputs/zoom8-cpu-snapshot-v2-1796236507021735800; compact result experiments/zoom8-cpu-snapshot-v2/result.json.
- Next: publish the bound verified binary, launch one continuous seed11run from1.4M, observe durable autosave/resume. No automatic old campaign, blind test, algorithm change or promotion.

### Continuous integration correction

First live segment saved1.45M correctly, but legacy large-runway estimate(21.53GiB vs21.30GiB budget) stopped continuation before actual host protection. Fixed continuous-only planner: minimum74% occupancy remains below unchanged75%save/80%native guards, keep1GiB transient/growth slack instead of old10%extra reserve, all cache/history/worker allowances unchanged. Launcher/controller/UI explicitly pass mode. Actual restore-admission failure has separate reason memory_restore_protection; it is not falsely reported as an observed4GiB floor.288Python tests pass and independent review is clean. Resume from durable1.45M, same verified nativebinary, no new training algorithm/model rewrite.

Final controller semantics: continuous mode only gates initial full arrays+4GiB working-space admission (same nativecheck_live, Python additionally includes bucket bytes) against host available minus4GiB. Broader cache/history/worker/growth peak forecast is retained as estimated_peak_bytes and explicitly not a runtime/forecast stop ceiling. Actual4GiBRAM/50GiBdisk guards remain; no fixed RSS/iteration/deadline.288Python tests pass, independent review clean. Apply at a saved recovery boundary; retain maintenance journal and every model.

Continuous allocation additionally avoids spending spare RAM on an empty maximum-sized table: choose the source70% occupancy target, or a74% constrained minimum, and resize at durable recovery points. No strategy storage cap or final iteration limit introduced.289Python tests pass; independent boundary/safety review clean. Controller maintenance saved1.511M; resume this durable state with unchanged verified nativebinary.
