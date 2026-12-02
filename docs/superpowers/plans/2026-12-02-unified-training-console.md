# Unified Training Console

**Goal:** One native window for selected workers, configurable memory protection, resource estimate, actual launch and real progress/stop. User selected automatic memory: use startup available RAM minus4GiB, retaining runtime available-RAM guard.

**Scope:** Reuse current native trainer unchanged. Preserve all model/checkpoints and verified thread forwarding. Existing hardcoded14GiB is retained only as backward-compatible default for old calls/jobs; new launches receive explicit resolved budgets. System4GiB and disk80GiB free floors remain. No fees/server use or changes to poker policy/quality standards.

**Design:** Add validated0=automatic/fixed-GiB memory input. Persist requested and resolved limits; soft-save watermark derives from the selected hard limit. Compare active job settings rather than silently applying a different value. Estimation uses the same chosen budget. Embed progress panel in a Notebook tab inside the main window and auto-select it after combined Estimate+Start. All desktop launchers open this same console. Advanced/details windows remain optional; actual training progress no longer opens another application window.

**Resource wording:** Distinguish estimate, requested limit and actual RSS. Automatic limit is frozen at job startup; runtime available-RAM floor remains independent. Higher memory limit does not enlarge the fixed native strategy table or promise longer play/stronger policy.

## Tasks

- [x] Tests: custom limits, automatic startup budget, invalid/unsafe values, active-job setting mismatch and selected limits forwarded; one-window launch/progress contract.
- [x] Implement controller/request/manifest limits; keep old default guard behavior for historical callers.
- [x] Refactor progress window into embedded panel, wire unified console, normalize launchers.
- [x] Run regressions, independent focused review, inspect native UI, click combined start with auto RAM/all20 workers and confirm actual status/progress.

User has opted out of repeated intermediate approvals. Implement inline in the existing isolated worktree. No unapproved fixed RAM increase: automatic mode was explicitly selected in this turn.

## Verification and execution

Four initial regression cases failed for missing limits/combined UI, then passed after implementation. Independent review found active-auto reattachment could be blocked by recalculating free RAM during an existing job, and1e308 could overflow before validation; both reproduced, fixed and regression-tested. Related Python suite92 passed. Native trainer unchanged in this task.

Actual native UI inspection: old separate estimator/progress windows closed; one `eightzoom · 训练控制台` window opened through Start-Eightzoom.cmd. Actual combined button click switched Notebook tab and launched the controller; window inventory confirmed one main application window and no separate progress window.

Real run `E:/eightzoom/outputs/zoom8-live-training-1796213117983165500` resumed durable1,078,000. Requested0-auto RAM resolved to21,610,885,120bytes (~20.13GiB), with native-confirmed20workers and retained4GiB system-available /80GiB disk-free floors. Status showed actual model/history loading; no new iterations claimed during restoration. Source/weights were not overwritten, no fees.

Automatic budget is determined once on launch. Active jobs retain their original resolved limit on reconnect, even when free RAM is now lower. Input changes apply to a new launch after saving/stopping the active job. Higher RAM allowance does not expand the native strategy table in this milestone; table-capacity stop remains explicit.
