# SHARINGAN Runtime Pilot implementation plan

> Execute inline with superpowers:executing-plans; independent source/WSL reviews use dispatching-parallel-agents. User authorized this bounded compatibility spike without intermediate implementation approval.

**Goal:** Verify native Windows small-file PLCP1 loading/query/IO, document WSL2 feasibility without installation or invented measurements.
**Architecture:** Preserve fixed upstream and production. Prepare hash-checked disposable upstream copy; replace only OS IO boundary. Python independently writes/decodes PLCP1. Rust uses unchanged upstream Compact, buckets, information keys and legal menus. One dense1GiB synthetic PLCP1 stress file on E plus synthetic264MiB bucket files, no trained weights.
**Tech stack:** Existing Rust/Python, Win32 file mapping/ReOpenFile, no added software or GPU.
**Spec:** Current user's SHARINGAN-2 Runtime Compatibility Pilot V1.

## Constraints and review focus
- No WSL/Linux installation/config changes, cache purge, full weights, training/search, formal code changes, cloud purchase.
- WSL missing means NOT_MEASURED; final cross-runtime compatibility remains INCONCLUSIVE.
- First process touch is not disk-cold cache. No system cache purge. Label all cache limitations.
- Windows total faults are not Linux major/minor; private commit is not actual swap. Measure explicitly and leave unsupported counts null.
- Preflight fixtures independently; upstream reader does not fully validate corrupt alignment/dir/na. Do not pass unsafe malformed files to it.
- Positional IO must preserve caller file cursor and concurrent offsets. Windows seek_read alone does not.

## Tasks
- [x] Independent PLCP fixture/decoder: RED tests for layout, keys, quantization, bad bounds; implement and pass.
- [x] Native OS shim: RED upstream Windows compile reproduced, tests of mapping lifetime/empty/error and positional concurrent reads; implement only in generated copy, preserve format/query bodies and compare hashes.
- [x] Build offline isolated runner, generate synthetic standard-layout buckets and legal six-seat query fixtures. Compare upstream results to independent decoder including missing/action-count guards.
- [x] Generate dense1GiB PLCP file, measure repeated bounded sequential/random/mapped access and memory/fault snapshots without changing caches/system.
- [x] Record WSL availability, source audit, official docs; do not install. Deliver actual table with unmeasured cells.
- [x] Independent review, raw data/commands/report, commit and push isolated experiment. Stop and await user decision.

## Measured completion
Native controlled subtest PASS:96contexts/95entries match independent f32 decoding;1GiB dense fixture,three identical-trace process runs,2shim+1quantization+5Python tests. WSL uninstalled so no cross-runtime comparison; overall INCONCLUSIVE. Full serve offline build missing cached dependency; no download. Original cache/production preserved. Final report docs/SHARINGAN_RUNTIME_COMPATIBILITY_PILOT_V1.md. Stop and await user decision; no install or full weights.
