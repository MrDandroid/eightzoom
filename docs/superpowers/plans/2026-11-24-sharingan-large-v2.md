# SHARINGAN Large File & Memory Pressure Pilot V2

> Execute inline with executing-plans; parallel skill delegates native runner, safety telemetry, and independent layout. User has specified continuous authorized execution within limits.

**Goal:** Test native addressing and out-of-core synthetic PLCP1 queries, not real weights or poker strength.
**Architecture:** Reuse immutable V1 OS shim/upstream Compact. New experiment-only generator/probe plus independent decoder. Guard every heavy subprocess. Remove only owned temporary files after use or failure.
**Tech:** Existing Rust/Python/Win32/PDH; no software installation.
**Spec:** Current user's SHARINGAN-2 Large File & Memory Pressure Pilot V2.

## Frozen constraints
- Total elapsed cap120min, including development: start2026-11-24T05:20:13Z, deadline07:20:13Z; do not reset.
- Additional actual disk<=45,000,000,000bytes; Efree>=500,000,000,000; availableRAM>=4GiB; childRSS<2GiB.
- No cache-policy/pagefile/system changes; no WSL/install/download/train/search/eight-seat modifications.
- Treat IO/offset/decode errors or stop condition as stop, retain logs and clean owned files.
- Dense40GiB file completely written, allocation verified nonsparse/noncompressed. Probability body itself exceeds32GiB and actual hostRAM; all its distinct pages must be queried.
- Sparse169906172488-byte file tests high metadata/payload offsets only, no physical performance claim.
- Original lookup/hash/quantization/fileformat/Windows shim unchanged.

## Workload and interpretation frozen before data
- PLCP64-action synthetic rows encode rowID in six5-bit probability fields, seventh completes255; no real strategy/menu claim.
- Full deterministic pseudorandom bijection over payload pages; one actualCompact.find/entry per page, exact row bytes verified. Bitset records distinct payload pages. Index/na/base/dir references are extra reads.
- Drop/reopen mapping every8192queries for bounded RSS, without cache purge. Thus address working set exceedsRAM, process residency intentionally does not.
- Pass0 first full traversal; pass1 identical full traversal. Neither is called disk-cold or fully hot. An extra bounded repeated hot subset is a control, not the primary pressure gate.
- Conservative performance gate applies to full repeated pressure traversal P95<=1s/P99<=3s, as well as the hot control; no passing based only on tiny hot subset.
- Count actual probability bytes separately from unique4KiB page-address coverage and measured system/drive diskIO. No multiplication pretending actual payload bytes equal page coverage.
- PDHPageReads/sec are system hard-fault read operations; not per-process major faults. PageInputs tracked separately. TotalPF not promoted to hardfaults.
- Severe paging operational proxy: PagesOutput/sec>4096 ANDPageWrites/sec>32 ANDpagefile%usage increase>=0.5points for5consecutive1s samples; global/proxy scope disclosed. Hard RAM/RSS/free-space checks remain independent.
- Two successive monitor scheduling gaps>2s conservatively signal responsiveness trouble. A user report can trigger STOP sentinel.

## Tasks
- [x] Test-first guard + PDH telemetry; preflight actual counters and safety stops.
- [x] Test-first independent layouts/decoder; verify sparsehighoffsets before biggeneration.
- [x] Build new experiment tool offline preserving V1 binaries/shim and originalsource.
- [x] Freeze concrete layout/trace/thresholds; allocate and verify dense file; no heavy run before guards.
- [x] Run bounded throughput pilot then full2pressurepasses if deadline feasible; recordpartial if stopped.
- [x] Independent decode/samples/coverage check, clean owned binaries safely, resourceverification.
- [x] Final PASS/FAIL/INCONCLUSIVE, raw logs/commands/report/commit; stop for user decision.

## Actual stopping outcome
169906172488-byte sparse address test1024rows/9markers passed after a pre-data sparse creation helper repair; original interruption evidence preserved. Dense40GiB file fully written and1039independentrows passed. Only65536distinct probability pages(256MiB) were queried per pilot traversal. Frozen throughput estimate25813.98s exceededremaining5466.09s, so full2passes were NOT run; no >RAM claim. INCONCLUSIVE, download gatefalse. All large temporaryfilesdeleted, no thresholdbreach or budgetextension. Report docs/SHARINGAN_LARGE_FILE_MEMORY_PILOT_V2.md.
