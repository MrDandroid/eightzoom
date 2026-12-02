# Training Resource Estimator Implementation Plan

> Execute inline in the existing isolated worktree. The user has already opted out of repeated design approvals. Use executing-plans and focused mathematical tests.

**Goal:** Select training workers (including auto maximum), table capacity and simultaneous models, then click Calculate to obtain an honest memory planning estimate.

**Architecture:** Independent read-only Python calculator plus a small Tk desktop window. Reuse the pinned Store geometry and u64 postflop-array layout by calculation; read bucket file sizes and host RAM without loading models or allocating training tables. No trainer changes or training launch button.

**Tech Stack:** Existing Python runtime, psutil and standard-library tkinter; no installation or download.

**Spec:** The user's current request and this document. Native window chosen to avoid changing the practice server or adding a web framework.

## Constraints and interpretation

- Thread count alone cannot determine memory. Expose arena slots and simultaneous independent models.
- 0 and -1 mean host-available CPUs in this calculator only. Production training remains one worker.
- Exact array capacity is not observed RSS. Additional worker and history/buffer allowances are explicit editable assumptions.
- A planning peak with a percentage margin is not a proven upper bound. Do not certify multithreading, unadmitted capacities, or resource authorization.
- Show current aggregate14GiB process budget and4GiB available-RAM floor separately from host capacity.
- Preserve all frozen code/models; no training, expensive model load, fees, or limits changed.

## Review focus

1. Auto maximum must respect available CPU affinity and must not change the trainer.
2. Threads share a table; independent models duplicate per-model memory.
3. Missing bucket metadata and invalid values cannot produce a reassuring estimate.
4. Oversized scenarios show shortfalls and production incompatibility rather than starting work.
5. Editable numeric fields must validate errors, and the Calculate/Copy buttons must work.

## Tasks

- [x] Write focused tests for known geometry, auto CPUs, shared versus independent storage, invalid input and honest resource status. Eight tests first failed because the calculator was missing.
- [x] Implement `verification/zoom8_selfplay/resource_estimator.py`: pure validated calculation, read-only host/bucket context, JSON CLI and lazy GUI entry point.
- [x] Implement `verification/zoom8_selfplay/resource_estimator_ui.py`: Chinese labels, thread/capacity/model controls, assumptions, detailed results and copy output.
- [x] Add a root Windows launcher using the existing E-drive Python runtime; no PATH/install changes.
- [x] Run calculator tests and existing related controller tests. Exercise GUI calculation/error handling and inspect the actual window. Record exact verification and remaining limitations here.

## Completion

Implemented with no trainer/model/config changes. Defaults: auto workers,2^29 slots,one independent model,64MiB/worker,2GiB history,128MiB I/O and25% additional planning margin. These allowances are explicitly assumptions, not a measured peak or a guaranteed limit. The full-capacity calculation is deliberately distinct from historical partially occupied RSS.

Verification: `python -X utf8 -m unittest verification.zoom8_selfplay.test_resource_estimator verification.zoom8_selfplay.test_resource_target verification.zoom8_selfplay.test_resource_continue verification.zoom8_selfplay.test_regression_attribution verification.zoom8_selfplay.test_growth1m verification.zoom8_selfplay.test_capacity1m verification.zoom8_selfplay.test_growth500k verification.zoom8_selfplay.test_audit_growth500k verification.zoom8_selfplay.test_corrected_growth` —66 passed (12 new calculator/UI tests plus54 existing tests). Tests exercised actual Tk calculation/error callbacks; clipboard payload verified with the system clipboard methods patched to preserve user clipboard contents.

Native screenshot inspection found the initial bottom Copy button clipped; moved it to the right header, then inspected again. Actual Calculate click refreshed host available memory and the report. The `.cmd` launcher was separately executed and its window observed. Tool left open for the user.

Fixed a real Windows CLI encoding failure exposed by the first post-implementation test run: UTF-8 parent initially received GBK from the child. CLI now sets UTF-8 explicitly; subprocess JSON test passed. No training, allocation of large tables, downloads, paid services or authorization changes.

Independent focused code review completed: no actionable correctness issues in geometry, u64 sums, CPU resolution, validation or upper-bound disclosures. No production training changes are included.

## Plain-language revision after user feedback

User could not understand the original controls/results. Main screen now uses named CPU, independent-task and capacity presets. Internal numeric fields moved to an optional Advanced window. Large headline shows recommended training reservation; Chinese explanation separates installed/free RAM, startup reservation, historic actual consumption and existing process limits. Copy produces Chinese prose; unchanged technical report remains behind Details. Launcher defaults to the currently supported one-worker mode. Estimation math and permissions are unchanged.

Tests added before presentation changes verified the missing summaries and old JSON-copy behavior failed. Parameter changes clear stale results. Independent follow-up review found Advanced could overwrite a newer main-screen selection; reproduced using real Tk controls, then fixed by applying only fields actually edited in that dialog. Regression keeps the new CPU setting while updating a separate history allowance.

Final related Python suite:72 passed (18 calculator/UI tests plus54 existing controller/audit tests). Native screenshots verified all basic controls, Chinese explanation and Details button are visible; launcher opens the simplified screen. Historic13.0–13.3GiB rounded measurements are read from the existing resource report, not inferred from the new estimate. No training or model changes.

## Automatic capacity presentation

User clarified they should not select storage size. Removed the capacity dropdown and made the corresponding Advanced field read-only; the estimator automatically uses the supplied current training configuration. This does not implement a dynamically growing or disk-backed trainer. Host context now also reads project-drive free disk space separately; explanation explicitly distinguishes RAM from checkpoint storage and states that unconstrained future checkpoint growth has no established maximum. No trainer resource guards were changed.

Two additional tests first failed for the missing disk metadata and still-editable capacity. After implementation the full related Python suite passed74 tests. Existing memory arithmetic unchanged. No training, large allocation, downloads, or model edits.
