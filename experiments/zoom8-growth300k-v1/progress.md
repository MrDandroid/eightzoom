# SDD ledger — plan: experiments/zoom8-growth300k-v1/plan.md

Pre-flight: trainer boundary and evaluator manifest admission must agree;
runner, watchdog and independent auditor must use the same root/deadline/stage.
Base clean; isolated branch codex/zoom8-growth300k-v1.
Ruling: complete a common 300k checkpoint before attempting 500k because the
previous 13:00 cutoff leaves insufficient conservatively estimated time.
Cost: this turn may deliver 300k only, rather than the proposed 500k.

Task 1: complete. Rust boundary admission tests failed on the old limits and
passed after admitting 300k/500k; 7/7 targeted Rust tests green.
Ruling: first initialized attempt was refused by pre-training serial time
admission (no training or final evaluation ran). Preserve it unchanged and
use fresh r2 directory. Two independent single-worker seed jobs may overlap;
the parent watchdog retains aggregate 14 GiB RSS protection. This changes
execution scheduling only, with separate RNG/store/files for every seed.
Cost: simultaneous state capture may hit the guard and stop the campaign;
all immutable 200k checkpoints remain recoverable. RED→GREEN wave-admission
test protects the reserve; no deadline extension is assumed.

Task 2: implemented and running. Frozen r2 uses the initial runner; training
code and binaries are unchanged after startup. Seeds 11 and 22 reached 300k.
The original runtime sources are preserved under r2/frozen-sources.
Final fresh-context review identified admission-stop audit, independent
verdict/lineage, watchdog liveness, terminal deadline and retry charging gaps.
One fix pass: deadline/lineage/incomplete/verdict/watchdog regression tests
RED→GREEN; 30 Python tests green. Added independent raw-tick source/fold/tail
gate recomputation and immutable source-200k lineage verification.
Runtime distinction: new watchdog handshake/parent hook apply to future
launches, not a silent hot replacement of the active controller. Actual r2
aggregate watchdog remains alive and its full timing/resource log will be
checked before certification; completion must precede the original deadline.
Prior refused attempt contains no training/final returns and remains intact.

Task 3: complete. All three immutable 300k checkpoints/restores/exports verified.
Frozen new final deck 202611261702, 8192 clusters, 1,572,864 full eval hands;
formal once per arm. Independent raw-tick verification PASS: +32.1293 BB/100
[18.8558,45.4028] vs 200k, all three seeds positive. Research gate PASS;
rank source still loses heavily, categorical delta -8.10 CI crosses zero,
river common-probe support 4.12%; no product/human-strength pass.
Audit initially rejected byte-different reserialization of the unchanged 200k
manifest. Regression reproduced RED→GREEN; original and copy hashes are now
individually bound to their prior freezes and parsed full contents must match.
No formal return rerun. All review findings addressed in the one fix pass.
Aggregate RSS max11.36GiB/min available10.00GiB, charged9.62GB including first
refusal, complete12:21:52 before13:00. No extension or paid compute consumed.

Task 4: complete. Fresh final verification: 35/35 Rust and 33/33 Python tests,
git diff --check clean, owned campaign controller exited, independent original
raw-tick audit PASS. Report/replay commands and exact composite model hashes
delivered. No deferred review findings. No formal return reruns or promotion
of the practice app. Whole-branch reviewer was /root/growth300k_final_review.
Rulings carried to final report: bounded300k rather than claiming500k; two
independent one-worker seeds overlapped under the same aggregate cap. Their
costs (partial proposed endpoint / possible resource-guard stop) are explicit.
