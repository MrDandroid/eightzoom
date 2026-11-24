# SHARINGAN-2 True Over-RAM V1 Implementation Plan

> **For agentic workers:** Use executing-plans for the guarded integration; independent native runner, ETW collector and verifier are delegated with disjoint files.

**Goal:** Actually visit all 9,119,920 synthetic probability pages and then run independent global random queries for at least 1,800 seconds, with attributable Windows I/O.

**Architecture:** Preserve the old V2 artifacts and native Compact algorithm. Add a versioned runner, reuse the tested default-cache mapping and resource watchdog, and aggregate a private ETW session without an unbounded trace file. Independently verify bitmap coverage and histogram quantiles.

**Tech Stack:** Windows x64 Rust, Python 3.12/ctypes, ETW, PSAPI/PDH, NTFS.

**Spec:** User task “SHARINGAN-2 True Over-RAM Random Working Set V1”, approved 240-minute budget.

## Global Constraints

- Authorized execution starts 2026-11-24T07:04:52Z; hard deadline 2026-11-24T11:04:52Z (240 minutes).
- New actual allocation <=45,000,000,000 bytes; E: free >=500,000,000,000 bytes; available RAM >=4 GiB.
- One query thread; default cache policy; no cache purge, installs, full weights, training or search.
- No forecast-only early termination. Resource/error/deadline stops preserve partial evidence.
- No automatic weights download, WSL installation, eight-player migration or follow-on experiment.

## Review Focus

- Deadline during a pass: preserve latest bitmap and partial histogram; never label complete.
- Permutation domain is not a power of two: reject out-of-domain outputs without duplicates.
- Different pass seeds: independently ordered complete-domain traversal, no hot-region substitution.
- ETW paging events can be issued by System: correlate file/thread/IRP where possible and disclose unattributable events/loss.
- Synthetic 64-action rows differ from real policy: mechanics success alone cannot establish active-query representativeness.

## Tasks

- [x] Native runner: tests for coverage, independent order and partial prefix; implement full pass plus timed global second pass and raw histograms.
- [x] ETW collector: test event decoding and small native trace, aggregate file/disk/hard-fault counters with lost-event reporting.
- [x] Supervisor: freeze approved deadline, default-cache protocol, paths and resource rules; test deadline/cleanup and reuse prior guard.
- [x] Integration: tiny end-to-end fixture and offline Release build before dense workload.
- [x] Actual experiment: generate and independently validate 40 GiB dense fixture; run first pass and >=30-minute second pass under the watchdog, without forecast stop.
- [x] Verification/delivery: independent bitmaps/histograms, I/O scope, safety/accounting, representativeness assessment, owned-file cleanup, raw evidence and reproducible commands; experimental branch prepared for commit.

## Execution rulings

- Native deadline reserves 60 seconds for trace shutdown and owned fixture cleanup; the approved overall deadline stays unchanged.
- First pass requires complete page coverage. Second pass stops only after at least 1,800 seconds of an independent global permutation, not another entire sweep; actual second-pass coverage is reported.
- Existing mapping reconstruction every 8,192 queries is retained and timed. This is not a cache purge or access hint; its effect on working-set behavior limits extrapolation to a permanently held full-model mapping.
- The primary trace provides full-run issuing-process disk/hard-fault attribution. Live filename events did not identify an existing NTFS stream object. A new, separately versioned supplementary FileObject collector started at 07:18:24.559151Z and uses final rundown; its earlier coverage gap remains explicit. The primary trace and native executable were not changed or restarted.
- A naming-only 0.444-second trace confirmed the dense-file stream identity; this is time-local evidence, not a guarantee against unobserved pointer reuse.
- Independent review found an emergency-shutdown cleanup exception path; postrun independently check both owned UUID traces and the exact dense fixture regardless of the controller result.
- Attempt 1 was terminated at 07:39:53Z by a telemetry FileNotFoundError, with 2,695,168 independently verified distinct page IDs. No observed RAM, disk, paging, responsiveness or data-integrity protection breach occurred. Its evidence and failure latch remain intact. The exact vanished live pathname was not logged; a deterministic atomic-name replacement reproduced the same failure in the old directory scanner.
- Attempt 2 uses a bounded complete-rescan adapter (missing-name errors only, at most five attempts, one-second retry cutoff; persistent/other failures remain fatal) and a separately reported 16MiB temporary-allocation allowance. It shares the original 11:04:52Z deadline and accounting parent. Same native executable and seeds; prior partial coverage is excluded. FileObject attribution now begins before the first query.
- Review found a captured cleanup default in the frozen executor. A separate tested postrun watcher waits for confirmed process exit and explicitly cleans only Attempt 2's owned fixture; original controller cleanup evidence is never rewritten.

## Verified result

Attempt 2 completed 9,119,920/9,119,920 distinct first-pass pages in 4,962.8369909 seconds, then 3,361,387 independent-order queries in 1,800.0251677 seconds. Independent ordered-trace/bitmap/histogram checks passed. ETW issuing-process/file attribution and independent device counters agree within their recording windows; all event/buffer/callback loss counters are zero. Owned file and directory deletion completed at 09:41:16.335589Z, 156.41 minutes after the original session start.

Engineering PASS; overall/download INCONCLUSIVE because real-model active-query representativeness is not established. No weights, WSL, training, search or strategy changes. Lossless publication preserves both attempts: 162 artifacts, 122,862,368 raw bytes; portable replay reproduces the verdict without the original E: files. Whole-branch independent review found no critical/important issues; final Python suite 50 passed/2 opt-in live tests skipped, Release overram unit tests 4 passed.
