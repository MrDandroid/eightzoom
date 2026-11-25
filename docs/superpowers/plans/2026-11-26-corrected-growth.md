# Corrected-average cross-seed growth implementation plan

> **For agentic workers:** use superpowers:executing-plans. Continue autonomously under the user's existing no-intermediate-confirmation instruction.

**Goal:** determine whether unchanged eight-player MCCFR with repaired selected-policy averaging improves as training grows across seeds11/22/33.
**Architecture:** a separately named runner reuses Trainer, FrozenPolicy/lazy_average and ResidentSnapshots. A new evaluator accepts hash-bound native-average bundles. Old experimental executables and validation remain frozen.
**Tech Stack:** Rust, Python, existing Windows Release tools.
**Spec:** user authorizes continued project work until2026-11-26T13:00:00+08:00; next experiment identified in experiments/zoom8-coverage-storage-v1/README.md.

## Global Constraints

- Rules unchanged:8players/200originalBB/1-2-4Chip/5%rake10BBcap/no-flop-no-drop.
- Absolute deadline2026-11-26T05:00:00Z; no paid API/cloud/new algorithms/Teacher replacement.
- Serial seed jobs;14GiB process-tree RSS,4GiB availableRAM,80GiB disk free,20GiB new outputs+incremental build cap. Stop admission before overrun.
- Seeds11,22,33;predeclared stages10000,50000,100000,200000. All use same1000-iteration preflop and10000-iteration postflop snapshots. No threshold/seed/menu tuning after outcomes.
- Formal returns only after common highest resource-admitted stage across all seeds is fixed. If not all seeds reach100000, report resource-limited INCONCLUSIVE, not algorithmFAIL.
- Frozen new final deck seed202611261301;development202611261300;common exogenous probes from prior frozen set. Before any final returns,256developmentclusters estimate pairedSD and n=ceil(((1.95996398454+.84162123357)*sd_BB100/25)^2),rounded up1024,minimum8192,maximum65536. This is80%power for testingzero attrue25,not80%probability of satisfying the additional point>=25gate. If capped,report remaining power/cost limitation.3sources,8seats. Each arm once. Pooled means over fixed3training seeds;CI clustered by deck and conditional on these seeds. Also report each seed/source.
- Research improvement reference+25BB/100,95%paired lower>0,at least2of3seeds positive late-minus50k; no promotion if significantly below fold/free-check or significant adverse source or tail reversal. Report accuracy/power limits. No human-strength claim.

## Review Focus

- Resume must reproduce uninterrupted raw strategy and snapshot hashes at completed boundaries.
- Mean snapshots bind seed/profile/boundary; old model manifests cannot masquerade as new ones.
- Export must never overwrite live regrets; use a loaded raw copy.
- Store guard interrupted batches never publish a checkpoint;retain previous completed one.
- Resource/deadline stop must terminate only owned processes and preserve prior outputs.

### Task1: bounded continuation and inference bundle
Files:learning/zoom8_average_v2/src/train_growth.rs,src/evaluate_growth.rs,Cargo.toml.
- [x] Add failing tests for strict plan validation. Existing tiny restart tests retained; actual new runner10k→50k proof supplements them (see ruling).
- [x] Implement native trainer loop,immutable snapshot/raw/postsum bundles and separate pure-average export.
- [x] New evaluator reuses old full-hand decision path but enforces new bundle lineage;all old binaries remain unchanged.
- [x] Run Rust default suites and seed11at50k nativeSHA/50snapshot fingerprint equivalence with previous frozen output;384hands corrected-evaluator equality and independent full postflop row comparison.

### Task2: guarded campaign and frozen independent assessment
Files:verification/zoom8_selfplay/corrected_growth.py,test_corrected_growth.py.
- [x] Failing guard/admission/paired-statistics tests.
- [x] Implement deadline monitor,source/model freeze,staged seed training,resource admission,strict result completeness and score summaries.
- [x] Run3seeds in increasing common stages;freeze admitted stages before returns.20万notadmitted under20GiBforecast;allseeds reached100k.
- [x] Query identical frozen probes,run one final evaluation per admitted arm,report pooled/perseed/source/tails/coverage/latency/legality and measured resource growth.

### Task3: finish
- [x] Independent code review and targeted fixes,complete relevant checks.
- [x] Commit-ready source plus small evidence/reproduction instructions; preserve models onE. Named experimental branch retained without merge/push.
- [x] User report prepared distinguishing implementation,learning-growthPASS,qualitypromotionFAIL,and unverified humanstrength;nextstep is bounded long-training storage/capacity before expansion.

## Execution ledger

Ruling: no design approval pause because user repeatedly authorized autonomous implementation and explicitly extended this run; no new algorithm or paid action. Wrong call costs bounded local compute only.
Ruling: implementation freezes a development-variance sample-size rule before final returns rather than fixing8192regardlessofpower; this uses the longer authorized budget for a more informative comparison,with65536cap and absolute deadline. It cannot guarantee80%power if capped or80%PASSchance attrue25.
Task1 complete: native raw and50snapshots SHA equality; post-sums SHA equality; independent reviewer verified3169037postflop key/menu/weight rows equal;384developmenthands equal. DefaultRust suites58pass.
Task2 complete:3seeds9checkpoints,8192finaldeckclusters,2162688evaluationhands. Growth+61.01[44.74,77.28],all3seedspositive;sourceguardfails;overallqualityFAIL. Actualrun516.97s.
Final fixed: manifest/protocolseedandSHA identity — dedicated wrong-seed and consumed-hash tests RED→GREEN; independent actual run auditpassedall9arms and controls. Futurecontroller directlycalls same validator.
Final fixed: point-only tailveto — significance rule frozen before any finaloutput; independentadjudicator used it;actualCVaRdelta0 so verdictunchanged. Parent-inclusive watchdog addedbeforeformalprocessing, and futurecontroller launches it. Streamed futureparsing.
Final fixed: custom-output environment strippedfromhelper — testfailedNonevsownedROOT thenpassedwithpreservedexplicitROOT; allunrelatedZOOM8overridesstillremoved.
Ruling: no second bespoke tiny-trainer harness; use existing mathematical/restart suites plus actual newrunner's10k→50k raw/strategy/fullpostproof. Costifwrong: untested partial-stage recovery; explicitly notclaimed.
Ruling: mid-stageorphan snapshots preserved; no automatic deletion or in-place retry. Complete-checkpointrestoreworks; interruptedstage requires newoutputdirectory referencing priorimmutablefiles. Costifwrong: manualrecovery and discardedpartialcompute,notlostcheckpoint.
Ruling: parent watchdog attached during current100kphase rather than frominitialization; earlier childmonitors and actual metrics show no resourceviolation. Futurecontroller starts parentguard first. No claim of continuous parentmeasurement beforeattachment.
Ruling:20GiBartifactcap retained after user extended timeonly;200knotstartedfromforecast,notCPU/RAMfailure. No automaticthresholdorresourcecapincrease.
Final verification:58Rusttests and26Pythontests pass;gitdiffcheckclean after normalizing only versionedJSONcopies toLF. OriginalrawJSON/weights/checkpoints untouched. No deferredminor findings.
