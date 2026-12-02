# Bounded disk history implementation plan

> Execute inline with superpowers:executing-plans and test-driven-development. User approved the previously described storage change and opted out of repeated confirmation.

**Goal:** Preserve exact selected f32 snapshot policies and lazy own-reach averages while removing full historical payload/Builder retention from live resume and inference.

**Architecture:** Keep the existing temporal archive and frozen CLI as a reference. Introduce immutable segmented history indexes referring to existing verified legacy archives and new <=16-frame temporal segments. Archive segments retain the global Profile, original snapshot headers and hashes using an explicit first_frame offset. New training holds only the current segment Builder. Inference uses positional reads through one bounded shared page cache (16MiB default), not full segment buffers. First legacy import verifies original snapshot lineage; resumed trusted index verifies every referenced file digest and metadata without rebuilding all old snapshots. Explicit full verification remains available. New live outputs use the new format; old models remain immutable and readable.

**Constraints:** Same CFR, abstractions, rewards, rules, scheduling and averaging. E-drive artifacts only. No paid resources. Preserve source SHA256s. Existing automatic RAM budget,4GiB available RAM and80GiB free-disk guards remain. Frame metadata and current segment size still grow with current strategy coverage; cap individual segments and fail safely rather than silently drop data. This does not make the main Store disk-backed or establish playing strength.

## Tasks

- [x] Add RED tests for nonzero-start temporal segments preserving original snapshot bytes; implement offset metadata with backwards compatible zero default.
- [x] Add bounded disk reader and shared positional page cache; compare every fixture policy, reset/reappearance, own-reach averages and corrupt/budget failures with the independent existing reader.
- [x] Add immutable segmented Writer/Reader index: import legacy, append bounded windows, resume without old Builder, verify referenced digests, preserve source bytes and reject gaps/profile changes/partial publication.
- [x] Integrate live trainer/controller, lazy inference and evaluator with explicit storage format dispatch; preserve old CLI. Update memory planning to budget bounded cache/current segment rather than all history bytes.
- [x] Run full Python and both Rust suites, Release builds and fresh whole-change review. Fix important findings with RED→GREEN regressions.
- [x] Use the real1118000 checkpoint for isolated old/new history/query/RSS/timing comparison; actual guarded continuation/save/resume. Report measured costs and known limits, preserve old hashes, leave training saved/stopped.
- [x] Commit source and small JSON evidence, keep branch/worktree; no policy promotion.

## Review focus

Immutable dependencies and missing segments; untrusted digest/lineage binding; cache bounds shared across all files; correct global/local frame mapping and arithmetic order; crash/orphan behavior; restart/legacy compatibility; distinguish disk reads, resident cache, current-state memory and overall peak.

## Execution ledger

- Existing linked worktree/branch retained. No CFR, action menu, poker rule, reward, sampling schedule or averaging formula changed. Existing u64 postflop arrays remain resident.
- RED→GREEN: offset segment API, segmented Writer/Reader and bound-history loader, fixed history allowance, audit/model config collision, explicit engineering live-checkpoint evaluator admission. Default frozen evaluator boundaries unchanged.
- Fresh disk_history_review found no important correctness issue. Coverage observation addressed by independent0.26 nonempty-own-reach test,338 real queries covering root/repeated hero decisions, and interrupted/uncommitted segment recovery test. No deferred findings or design rulings.
- Native deterministic controls1000→2000 and10000→20000 both produced identical raw, exported average and sum file SHA256s across backends; second control exercised two nonzero postflop snapshots. Snapshot metadata also identical.
- Real1118000 history baseline:338 query JSON rows byte-identical. Old restore247.387s and peak process-tree RSS1923887104B; new restore0.203693s and41594880B. QueryP99 rises0.3301ms→32.1964ms. One-time import245.412s. Default Windows cache retained; no cold-cache claim.16MiB is payload cache only, not total process or system file cache.
- Live20-worker source1118000→1120000→1122000: two successful durable saves/restores, all original artifacts and latest components/segments SHA-verified. Peak owned RSS14105174016B. GUI displays new disk history/window/cache and saved1122000; no active training remains.
- Latest model engine smoke24 complete hands: illegal0, settlement errors0; consumed model/dependency hashes unchanged. Hero decision coverage in this tiny smoke was preflop only, so it is not a four-street strategy acceptance or playing-strength test.
- Python266/266, MCCFR118/118, average/tools100/100 passed. Release binaries built. Existing unused-code warnings only.
- Audit harness initially overwrote its own config when native import copied config.json. Fixed using audit-config.json; real input identity recovered from immutable import receipt/source hashes and all samples retained. Initial benchmark RAM-budget number was not retained; no invented replacement. Native observed peak was below the minimum4GiB admitted budget; live run budgets are retained. Regression test RED→GREEN.
- Evidence root:E:/eightzoom/outputs/zoom8-history-validation-1796221423564348500. Committed summary:experiments/zoom8-disk-history-v1/result.json.
- Limits: metadata/current segment still consume RAM; main Store/u64 sums still grow with coverage; max16frames/512MiB per new segment fails safely if exceeded. Segmentation trades additional disk space for bounded historical payload RAM; checkpoints reference immutable segment dependencies that must be retained. No unlimited-memory, cold-start or policy promotion claim.
