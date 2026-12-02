# Automatic training capacity implementation plan

> For agentic workers: use superpowers:executing-plans inline. User explicitly delegated routine decisions and requested implementation without repeated approval.

**Goal:** Resume existing training with lossless Store geometry selected from the user's memory budget, rather than always stopping at 75% of a fixed 2^29 arena.

**Architecture:** Read the streamed PLBP4 header; size arena and hash index independently, reserving space for u64 postflop sums, buckets, workers, temporal archive growth, save/restore and UI. Use the existing streamed restore so old and new Stores never coexist. Preserve offsets, regret cells, average sums, profile and archive semantics. Native guards and controller RSS/system-memory/disk floors remain active. Replan at saved boundaries; stop with an explicit budget reason if safe growth cannot fit. Do not freeze new information sets or change CFR/math/abstraction.

**Tech Stack:** Existing Python/psutil/Tk controller and Rust/Rayon native trainer.

**Constraints:** E-drive only; preserve every historical file; system RAM floor 4GiB, disk floor 80GiB; no paid resources; selected memory limit remains fixed per launch. Estimates are not guaranteed peaks. Historical non-live CLI stays unchanged. Existing worktree is already isolated on codex/zoom8-regression-attribution-v1.

**Review focus:** corrupt checkpoint header/length, source larger than selected budget, index saturation before arena, no-progress restart loops, save/restore memory overhead and unchanged frozen sources.

## Tasks

- [x] Write failing planner tests: actual current checkpoint geometry grows within budget, both watermarks have runway, too-small budget fails before allocation, corrupt/truncated headers rejected.
- [x] Implement capacity.py planner and tests; keep allowances explicit and record planned array bytes separately from measured RSS.
- [x] Write native regression tests for explicit live geometry admission, index save watermark and lossless streamed reindex plus snapshot export/query equality. Run RED then implement resume-only live index selection, native budget preflight and full snapshot reservation.
- [x] Integrate automatic plan into launch/controller and progress display. Cover expanded checkpoint validation and budget-limited terminal state; prevent repeated zero-progress restarts.
- [x] Run complete Python selfplay and relevant native crate suites, build Windows Release, review whole change, fix important findings with regression tests.
- [x] Run real checkpoint read/restore validation and bounded continuation/save/resume using the selected 20-worker automatic memory configuration; preserve source hashes and record actual result. Stop validation cleanly rather than leave an unbounded surprise job.
- [x] Commit source and provide concise measured results and remaining memory limits.

## Execution ledger

- Existing linked worktree and named branch retained; no additional worktree, model replacement, rule change, new algorithm or paid resource.
- Baseline: Python249/249, both native crate suites green. Tests were first run RED for new planner, live geometry admission, source validation, no-progress guard, preview and active-job budget reuse, then GREEN.
- Review: capacity_review, three Important findings, all fixed: verifier shares controller lock (`test_readonly_comparison_excludes_training_allocation` RED→GREEN); validation requires a newly created job and stops only its own root (`test_validation_cannot_attach_to_another_active_job` RED→GREEN); source geometry and exact sorting allocation checked before loading (`independent_index_rebuild_preserves_all_slots_and_query_bits` RED→GREEN). No deferred review findings.
- Native reindex oracle additionally rejects duplicate source keys, verifies every regret/average cell, frozen query bits, wide snapshot bytes and average export equality. No training performed by the oracle.
- Python264/264, MCCFR118/118, average/training tools93/93 green; Release train_growth/capacity_verify built. Existing unused-code warnings only.
- Initial real whole-source canonical comparison:140,286,558 infosets,402,973,154 used slots, identical SHA256 `0dcdd0810f11345174be6b068f7fe67303b0cb6b8589f9ccf08707233d65c89b`, no traversals,32.30s monitored. Source preserved.
- First actual continuation:1114000→1116000,20 verified workers,743300735 arena slots,388146582 index entries,peak RSS14683320320 bytes, durable save completed.
- Second actual continuation:1116000→1118000,20 verified workers,741776711 arena slots,387392718 index entries,peak RSS14679007232 bytes. Latest four artifact SHA256s verified; original manifest and four source artifacts unchanged. Whole validation1273.10s; no active training remains.
- Final rebuilt verifier under shared controller lock repeated the whole original-source comparison successfully in24.76s, same canonical SHA256; correct source counts and exact sorting reservation validated. New smoke locking/ownership paths covered by real Windows file-lock and active-job regressions.
- Remaining limitation: history still grows and finite RAM eventually requires saved stop; this change does not add disk-backed online storage or silently discard new infosets. Capacity estimates are planning allowances, not strict peak proofs. Policy strength was not evaluated or promoted.
- Final verification: Python264/264 and Rust118+93/211 passed, no active training; refreshed native console displays1118000 saved,20 workers and automatic capacity. Small committed evidence: `experiments/zoom8-automatic-capacity-v1/result.json`. Keep the existing branch/worktree; no merge or push requested.
- Evidence root: `E:/eightzoom/outputs/zoom8-capacity-validation-1796217653546127200` (first diagnostic invocation rejected a Path object at the Windows disk-usage boundary and terminated its owned verifier; corrected to str before the successful run).
