# SDD ledger — plan: experiments/zoom8-growth500k-v1/plan.md

Pre-flight: reuse native trainer500k admission from previous branch; do not
change Rust algorithm. New executor/watchdog must share exact approved budget
and cumulative disk accounting. Independent judge must bind both200k and300k
originals to their prior final freezes. One-worker seeds serial for RSS safety.

Task1 complete: allocation/hardlink/missing-file checks and explicit-deadline,
serial admission, prior charge, primary/marginal tests RED→GREEN. Old default
remains13:00. Small real-checkpoint16MiB storage probe allocated16,777,216→
9,949,184 bytes with identical fullSHA. Existing old checkpoint files untouched.
Ruling: directory-only NTFS compression inheritance is enabled for new500k
seed output directories so newly created checkpoint children are compressed
while written; this avoids an unnecessary uncompressed disk peak. Real local
inheritance test passed. Existing manifest/config bytes unchanged and logged
in inherited-compression.json. Active runner source snapshot is retained;
the extra directory operation changes storage allocation, not native policy.
Cost: filesystem compression may slow checkpoint IO; actual budget/latency logged.

Task2 running: rootE:/eightzoom/outputs/zoom8-growth500k-v1, three serial seeds,
resume300k→500k, same2^28 allocator; initial parent started about13:10China.
Seed11 reached350k, current resources safe. No fees, rule or algorithm changes.
Task3 implementation: independent auditor+tests added before final data exists.
Checks both original200k and300k trusted freezes, full lineage and both paired
contrasts from original integer ticks. Includes every logged disk sample.
Fresh reviewer /root/growth500k_final_review is reviewing the whole branch.

Whole-branch review complete. One fix pass in progress: guard-kill missing
controller files, partial-run resource audit, stale heartbeat, partial completion
publication, independently supervised audit deadline, precise ordinary-file
allocation/missing-tree failure and earliest build charge, development sample
count/freeze-time validation. Regression tests RED→GREEN (40 Python checks so far).
Ordinary NTFS files now use FILE_STANDARD_INFO allocation with conservative
tiny-file rounding, compressed/sparse files retain GetCompressedFileSizeW.
Microsoft official API docs consulted; legacy EOF counter discrepancy was about
14MB, far below the quota, and corrected physical evidence is retained separately.
Ruling: preserve the original active runner/source freeze rather than silently
hot-patching training. A new independent safety monitor with corrected accounting
is attached before any500k checkpoint is created; existing actor policy unchanged.
Its first launch safely refused a PowerShell-rounded owner creation timestamp;
retry passes the exact JSON float and is healthy. The original watcher stayed live.
Cost: duplicated monitors add small metadata/CPU overhead; both resource logs retained.
Independent audit will run as its own owned, monitored phase, not unbounded after
the main controller. No result or deadline assertion may bypass that receipt.

Ruling: first full500k bundle measured5,350,213,098 logical bytes versus
2,555,281,408 allocated bytes. The original uncompressed-next-bundle admission
would falsely refuse seed33 despite streaming inheritance and actual room.
Performed a planned, owned pre-final restart; seed11 complete500k is adopted
with full hash/profile/lineage verification, not retrained or selected by profit.
An unfinished seed22 prefix is discarded and restarted from the same frozen300k.
No final return was generated or discarded. Original attempt/result/STOP cause
and all files retained; both earlier300k roots and entire500k attempt1 are charged
in r2. New rootE:/eightzoom/outputs/zoom8-growth500k-v1-r2.
Next-bundle estimate now uses verified allocated size with1.2× margin +1GiB
reserve; hard actual20GiB guard is unchanged. Cost: extra short seed22 prefix
compute is reported separately and retained in attempt1 logs.
All53 relevant Python and35 Rust tests pass. New r2 source freeze includes
review fixes, inherited compression, exact physical counter, atomic completion,
heartbeat checks and planned pre-final adoption validation. Seed22 is training.

Seed22 completed500k (1502.14sec), restore/export/hash/byte-identical compression
verified. Seed33 running; cumulative allocation about14.78GB (<20GiB cap).
Native train/eval executable SHA256s match300k,attempt1,r2 exactly.
Added one regression for hung-watchdog detection while the owned parent does
no foreground polling: a newly created toy process is stopped safely by an
independent heartbeat sentinel. RED (unsupported sentinel mode)→GREEN,54 Python
checks now. Sentinel uses no expensive disk traversal; if the primary monitor
stalls/crashes, it stops only the known PID+creation-time controller and children.
It is attached to active r2 before final parent-side scoring and will also be
inside the separate audit phase. Existing actual primary heartbeat gaps <1sec.
All five important review groups addressed in the one fix pass; no re-review.

Actual runtime finding: at2026-11-26 14:28 China, attempt2 reached seed33 500k
but its synchronous disk metadata scan paused the primary heartbeat for>3sec
during temporary archive saving. The sentinel stopped the owner as designed,
but this was a false liveness classification of slow IO, not a training error.
No seed33 completed manifest/export was published and no formal data ran.
Raw500k and snapshot sums are retained as an interrupted-state witness.

Ruling: retain all prior artifacts, adopt complete seeds11/22 into fresh r3,
restart only unfinished seed33 from the verified frozen300k. All three earlier
attempt roots are charged (both300k roots plus500k attempts1/2). No budget or
deadline reset, no alternative seed, no profit-based selection. Cost: another
200k seed33 traversal block and partial saved files, counted in actual resources.
Resource implementation fix: asynchronous bounded disk sampler; deadline/RAM
and heartbeat remain every~0.5sec even if metadata IO blocks. Disk age is logged,
fails after60sec, allocation cap stays20GiB. Slow-scan regression RED→GREEN.
Current rootE:/eightzoom/outputs/zoom8-growth500k-v1-r3. Its source freeze includes
the split sampler and sentinel from launch. Complete seed11/22 are not retrained.
Third seed has reached414k; corrected primary heartbeat and IO age remain healthy.

Task2 complete: all3seeds500k,500/50pre/post snapshots per model. Seed33's raw,
post sums and full preflop archive SHA exactly match interrupted attempt2 files.
Effective additional600k iterations/4.8M player traversals; actual logged work
824k iterations across recovery attempts is reported, not hidden.
Task3 complete: new frozen finalN11264,deck202611261802,2,973,696 full hands,
once per arm. Primary500−200 +78.4003[61.1740,95.6267]; marginal500−300
+38.8972[25.9947,51.7997]. All3training seeds positive in both. Independent
rawtick/lineage/priorcharge/power/freezeorder audit PASS, supervised25.27sec,
ended15:22:02. Original returns reruns0. Actual quota~17.83GiB including all
earlier roots,peak main tree8.19GiB,latest heartbeatgap1.61sec/diskage3.09sec.
Rank source still loses−902.82BB/100; categorical adverse point remains unresolved;
river fixed-probe support10.49%. Research PASS only, no practice/human promotion.
Task4 report complete; fresh verification/commit pending. One fresh review plus
tested fix pass and the observed IO/heartbeat repair; no second review or new
algorithm. Rulings/costs are fully exposed in README, including discarded compute.

Task4 complete: fresh55/55 Python and35/35 Rust checks pass. Independent audit
receipt exit0/no stop; both primary and audit sentinel receipts no stop; current
source hashes match executed r3 source freeze; owned training controller exited.
All important review findings and runtime IO misclassification repaired with
regression evidence; no deferred minors. Kept local branch, no merge/push or
practice replacement. Final report contains every Ruling and actual retry cost.
