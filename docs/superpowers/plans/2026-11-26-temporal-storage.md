# Lossless temporal policy storage implementation plan

> **For agentic workers:** use superpowers:executing-plans inline and one independent final review. User explicitly authorized step1 only and previously opted out of intermediate confirmation.

**Goal:** reduce repeated policy snapshot storage without changing any strategy and measure long-training capacity; no new training.
**Architecture:** retain exact original snapshot headers/hashes, store per-key time-ordered changes with explicit missing resets, and intern identical mixed-f32 payloads. An opt-in LazyAverage backend reads timelines while accumulating frames in original order. Immutable restored snapshots must match original full SHA256. Legacy format/read path retained.
**Tech Stack:** Rust existing serde/ring, Python existing guarded process tools. No new dependencies or paid services.
**Spec:** user selected step1: lossless snapshot storage, strategy/recovery equivalence and measured capacity. Deadline2026-11-26T13:00+08:00, existing14GiB process-treeRSS/4GiBavailableRAM/80GiBdiskfree guards, max8GiB additional artifacts this step. No bigger training/algorithm/menu/Teacher changes.

## Alternatives and evidence

Generic compression retains repeated full-snapshot RAM/query buffers. Byte-block delta references are simpler but struggle with shifted sorted keys. Chosen keyed temporal changes permit direct lookup and exact source reconstruction. Measured seed11 last two snapshots:1084168/1097438records identical,including140267unchangedmixedrecords. Seed22/33also86%unchangedpure alone. No claim that measured compression scales unchanged to1million.

## Review focus

- Missing after present must reset to uniform, not retain old policy.
- Mean frames/ownreach/f32 bits and f64 addition order must stay identical.
- Truncation, checksum, overflow, epoch/index/payload corruption must fail closed.
- Save/resume must reproduce uninterrupted archives without overwriting old paths.
- Capacity projections must distinguish actual measurements from extrapolations and allocation guards.

### Task1: temporal archive and exact query backend
Files:learning/zoom8_average_v2/src/temporal_average.rs,lazy_average.rs,temporal_average_tests.rs.
- [x] RED tests:latekey,reset/reappear,analyticownreach,exactrestore,corruptfiles,immutablepublish,resumeequality.
- [x] GREEN: deterministic sorted key/event archive, validated header/checksum, raw snapshot reconstruction and optionalbackend.
- [x] Legacytests unchanged; originalfloatbits/additionorder retained.

### Task2: actual-model conversion and inference equivalence
Files:src/snapshot_storage.rs,src/evaluate_growth.rs,Cargo.toml,verification/zoom8_selfplay/temporal_storage.py.
- [x] Pack existing seeds11/22/33through100k,validateall300originalsnapshotSHA by streamingreconstruction; write actual sample restores.
- [x] Compare all169rootclasses and common frozen preflop visible probes at10k/50k/100k with exact query fields.
- [x] New development deck202611261401,128clustersperseed,oldvsarchive end-to-end outcomes/rake equality;no formal profit retest.
- [x] Record original/archivebytes,pack/load/querytime,process-treeRSS and systemRAM;originals read-only.

### Task3: capacity and delivery
Files:src/storage_capacity.rs,experiments/zoom8-temporal-storage-v1/README.md.
- [x] Read-only100k checkpoint load/save/reload using2^26,2^27,2^28geometry;single-threadsamegeometryrawSHA and canonicalkey/regret/offset projection equality for resizedstores. No traversals.
- [x] Use observed10k/50k/100kgrowth to report20万/50万/100万 scenarios for arena/index/CPU/time/storage,clearly estimated and notguaranteedbounds. ExistingStore80%arena and65%indexguards unchanged.
- [x] Independentreview,targetedfixes,65Rust/28Pythontests; commit-ready small evidence/source; existing practice tables/models unchanged.

## Ledger

Ruling: temporal schema selected from measured99k/100k unchangedrecords,not strategy returns. Wrong design costs bounded local conversion work; no trainedmodel loss.
Task1done:28librarytests including6newtemporaltests pass; checksum-forgedlegalpolicyalteration testRED→GREENafter in-memoryframe-sourceSHA verification. Livepush/sourcefilepush produce identical archive and metadata. Added independent0.26ownreachreference for archivedbackend ratherthan incorrect0.5unweightedmean.
Task2done:3.177791875GB→151.426140MB,20.9858x;300snapshotSHAexact;61479querycomparisons;9216developmenthandsperarm exact. ArchivedRAMP99measured,not extrapolated fullstrength. 318originalsourcehashes unchanged.
Task3done:3allocationgeometries canonicalPython/Rustprojections match; singlethreadsamegeometryfileSHAmatch. 3realzeroiterationresumes atlargergeometry and one finalpublish-verificationzeroiterationresume; no productiontrainingincrease.
Finalreviewfixed: inference now verifies reconstructed SHA on the same in-memory archive; new saved archive similarly verified before publishing verified_snapshots metadata. Directlivepush API test added. No secondfullalgorithmrewrite.
Ruling: preserve initialINCONCLUSIVE and followupfailurelogs; parallelphysicalrawfileordering differs but values/offsets/keys remain identical. One boundedserialretry provedoriginalfullSHA. Costifwrong: semanticmatchwouldneedreconsideration; independentfullprojectionchecksavailable.
Ruling: completedcheckpoint recovery uses a fresh outputdirectory if failedpublicationleft partialfiles. No in-placeoverwrite/delete. Cost: partialunsavedwork may be discarded and recovery path differs,not loss of priorcompletecheckpoint.
Ruling: future20万/50万/100万 CPU/storage figures are explicitly linear/quadratic scenarios from oldmeasuredruns,not new temporaltrainer throughput or confidencebounds. Milliongeometry2^29unmeasured/notopened. Cost: estimated resourceheadroom may be wrong; require measuredadmission nextstage.
Ruling: optional trainer --temporal and resume-only --allocation-slots added as storage/capacity plumbing; allactual native invocations targetexisting100kboundary so0newiterations. Defaultoldformat retained. Cost: future nonzero continuation remains to be independently assessed under nextauthorizedtask.
Ruling: retain namedbranch and oldartifacts; no merge,push,practicechangeorstep2. No deferredminor reviewfindings.
