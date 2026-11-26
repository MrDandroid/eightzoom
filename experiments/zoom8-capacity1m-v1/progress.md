# SDD ledger — plan: experiments/zoom8-capacity1m-v1/plan.md

Pre-flight: current raw/probability files are immutable; new verifier independent
of training admission. Existing cumulative17.83GiB charge leaves room for one
compressed raw copy, not three full bundles. Source seed33 has largest500k store.
New output root must share17:00/14GiB/4GiB/80GiB/20GiB guards and existing IO
sampler/heartbeat separation. Source trace expected probabilities apply to mean
postflop only; raw-current strategy is compared geometry-to-geometry separately.

Task1 complete: read-only2^29 verifier compiled;4 native tests passed, including
full semantic fingerprint change detection and query-shape/probability checks.
The first compile failed on Rust .95 syntax and was corrected; initial verifier
tests were not observed RED before implementation. Do not claim otherwise.

Task2 complete: largest seed33 raw state60921500 keys/184502179 slots migrated,
saved, reloaded with canonical hash ceafe93dff4995de4101210a7c09a83a74d71520792008f018fbe810f4890c62.
Mean canonical hash9ee97048d9c09187366517eef15d64cc46cfeddfbd23129872f31894465c0042.
2043 frozen public postflop query outputs bit-identical in both comparisons;
these include missing-key uniform outputs, not2043 true learned-strategy hits.
Source byte SHA unchanged. Serialized raw SHA differs with index geometry;
full sorted key/slot/arena semantic identity is the relevant migration test.

Task3 complete: real Trainer+50 sums+500-frame Archive+Builder+FrozenPolicy
restored simultaneously. Fingerprint e97f93d09fd890092c39b70670452b57a8514adb4c79b777605acca2cdd5f117.
Zero iterations/traversals/updates. Live child peak9.894GiB; owned campaign
including monitors peak10.0208GiB, minimum system available12.035GiB. No stops.

Task4 complete: actual build/raw/mean/live jobs2.594/76.531/15.297/71.766seconds.
Original source/input files reconciled again after review. Cumulative physical
charge18.898GiB, remaining1.102GiB. Historical200/300/500k slopes project
366.97–371.11M slots at1M, below429.50M arena guard; not a prediction interval.
Current compression extrapolation projects14.39–14.68GiB extra for three new
checkpoint bundles, excluding safety reserve/logs. No1M memory/save measurement.
Capacity PASS;1M training NOT_ADMITTED; full1M readiness INCONCLUSIVE.

Final review: fresh capacity1m_review found2 Important issues. Fixed publication
of PASS before monitor receipts and missing manifest-expected mean SHA precheck.
Both regression tests observed RED(AttributeError), then GREEN; whole relevant
suite34 Rust +27 Python passed. Independent post-review verification confirmed
actual earlier pilot mean SHA matches frozen manifest and both monitors clean.
Additional replay accounting carries earlier capacity roots; no quota reset.
Forecast test observed RED(missing module), then GREEN. No second review needed.

Ruling: retain the named local experimental branch without merge/push — user
requested completed work, not another integration prompt; cost is a separate
branch awaiting any future integration. Original accepted versions unchanged.
