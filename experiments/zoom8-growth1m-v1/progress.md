# Ledger — experiments/zoom8-growth1m-v1/plan.md

Started16:40China. Reviewed existing500k/native/controller. Last50native1000-step
boundaries average6.8937s; constant rate forecast for1.5M added iterations across
three seeds is2.872h before restore/save/evaluation or increasing per-step cost.
Asked user to extend deadline from17:00 to22:00; awaiting explicit reply. No
training launched. Existing source/training rules remain frozen.

16:46 user explicitly approved extension to22:00China, finish earlier if done.
Authorization persisted in new E output root. No cost/server/GPU permission.
Native target/allocation tests observed RED(undefined function), thenGREEN;
evaluator1Mlineage test observed RED(assertion), thenGREEN.35? Count current
suite:28library+3trainer+5evaluator=36Rust;31Python relatedtests passed.
Live campaign started~16:49, firstseed11 from500k, same schedule/menu/profile.
Initial1Mdeadline forecast5400s/seed is last50 measured6.8937s*500 with growth
and restore/save reserve, plus1200s final judge reserve; it is not a guarantee.
Native restore/query tested previously; memory guard remains14GiB aggregate.
Added independent integer-tick result audit while training (not a training-code
change); final review includes this audit and source provenance distinguishes
initial executed trainer/controller from post-launch audit wrapper additions.

Final fresh reviewer growth1m_review completed read-only branch review: no
Important/Critical findings, no code blocker to continuing supervised campaign.
Full executed source freeze retained; judge-code-freeze.json additionally binds
post-launch independent audit wrapper before any final returns. No original
weights, strategy formulas or training update logic changed.

17:52 first attempt stopped by owned14GiBRSS guard, peak15182155776bytes,
minimum available8487272448bytes. Last fully logged boundary849k; no1Mcheckpoint
or formal return exists. Lost349k logged addediterations and partial nextbatch,
not usable as a final model. All original500k artifacts remain frozen.
Event coincides with850kpostfold: ResidentSnapshots::fold try_reserve_exact of
growing Vec can copy the whole~2.5GB sums while retaining oldbuffer. Trace grows
from~12.6GB to15.18GB exactly at this phase. Fixed only allocation: reserve full
admitted arena capacity at restore, without changing length/values/coverage.
Test reserved_growth_preserves_pointer_and_exact_snapshot_bytes observedRED
(method absent), thenGREEN; repeatedfolds compare exactu64 sums/header/payload.
Actual real500kseed33 reservedrestore held536870912slots capacity, unchanged
fingerprint,0updates, campaignpeak10758868992bytes, no guardstops. This confirms
restore safety, not yet the full1Mworking-set/save peak; next run must prove it.

17:57 reservation check attempt also exposed metadatawalk race: rustc temporary
directory removed during disk scan caused falsefailure. Added bounded5 whole
scan retries ONLY FileNotFoundError, no zero charge or timestamprefresh on
failure; persistentmissing/othererrorsstillstop. Regression observedRED then
GREEN. Successful realreservedrestore under same14GiBguard completed18:00.

Runtime memory fault warrants one minimal engineering fix, not strategy tuning.
No formal results have been examined. Earlier61min plus repair means three
complete seeds+judge no longer fit22:00. Requested23:30 extension; pending user
reply. Do not start a whole campaign with inadequate remaining admission.

Post-fix verification complete:59core+7snapshotintegration+28average+4capacity
+5evaluator+3trainer=106Rust tests,33Python relatedtests, all passed.
Reservation regression also rejects undersized/overflowcapacity unchanged.
Persistent missingdiskpaths stillfail; one disappearingtemp retried successfully.
No second whole-branch review: this is the single post-review runtime fix pass,
verified RED→GREEN and full relevant suites. Old failed artifacts preserved.

18:12 user explicitly approved23:30China deadline, finish earlier if complete.
Second attempt output root zoom8-growth1m-v1-r2, prior failedattempt and reserved
restore outputs included in same cumulative40GiB charge. From original500k for
all seeds; same newDEV/FINALdeck because no formalreturns previously started.
No original failed iteration is counted toward successful model training.

19:49 secondattempt completed native1M,125951012infosets,364178399usedslots,
100postfolds,1000preflopsnapshotmetadata in memory. Saved complete3723831836byte
raw. Parent5926s equal-slice timer stopped at5928.282s while snapshot-sumtemp
had2319450936bytes (truncated). No complete sums/archive/average, so this is
NOT a usable average-policy/continuation checkpoint. Partial raw retained with
SHA in partial-1m-state.json, no finalprofitreturns accessed. Memory guard did
notfire; sampledchildpeak13853552640bytes (<14GiB). This is own time-allocation
error, not a new strategy fault. One attempted control command had SyntaxError
before executing anything; no process was suspended or monitoring bypassed.

Changed only orchestration: native training+checkpoint share approved global
window, with15sparent/30snative margin; all independent user resource guards
remain. No equal division acrossseeds. Whole-time admission estimates110minper
seed plus20minjudge until actual cost; disk reserves nextbundle with same20%
plus2GiB margin and hardcumulative40GiB. Test training_and_checkpoint_share...
observedRED(missingfunction), thenGREEN;34Python relatedtests pass. No strategy,
regret update, snapshot weighting or final statistical gate changed.

20:02 user explicitly approved Nov27 02:30China, finish earlier if complete.
Thirdattempt E:/eightzoom/outputs/zoom8-growth1m-v1-r3, active execsession28385.
AuthorizationUTC=Nov26 18:30. Prior attempts/partialraw/tempfiles all still
charged within40GiB; no deletion/reset/adoption of incomplete average state.
From original500k for all3seeds again, newblinddecks unchanged as no formal
returns previouslystarted. Must compare completedseed11rawSHA against retained
secondattempt1MrawSHA, then all3seeds, newonce-onlyformal and supervised audit.

After main session exits: set ZOOM8_CORRECTED_GROWTH_ROOT to r3 and run
python -X utf8 -u -m verification.zoom8_selfplay.growth1m audit before02:30.
No new blind deals in audit. If incomplete, report INCONCLUSIVE and resources.
