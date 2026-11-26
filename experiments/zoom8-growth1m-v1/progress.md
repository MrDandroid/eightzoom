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

23:37 thirdattempt seeds11/22 both completed full1M checkpoint/export/lineage.
Nativejob wall6311.437/6317.375seconds, peaks14326067200/14302560256bytes,
no guardstop. Each has100postflopsums and1000preflopframes, first500metadata
unchanged. Seed11raw matches retained secondattempt1MrawSHA byte-for-byte;
the old truncatedpostsum prefix also matches the recovered fullsum prefix.
Proof JSONs retained under r3. These prove deterministic replay, not strength.
Seed33 automatically resumed original500k and has reached509k. Cumulative
charge34259603933bytes includes all failedattempts; nextseed admission passed.
Inspected canonical debug/incremental cache in case space was needed, but
NO cache/model/checkpoint was deleted. Formalreturns not yet started.

Nov27 01:20 all3 full1M checkpoints/export/lineage passed. Native continuation
and IO wall6311.437/6317.375/6319.860seconds; thirdjob peak13971742720bytes.
Each adds500kiterations and4Mplayertraversals; total1.5Mnewiterations/12Mnew
playertraversals, excluding failed repeatedwork. No paidservices used.
Commonprobes completed108.73seconds. Samepostflopqueries across3seeds:
500k positive1178/3846flop,272/1482turn,84/801river;1M1525/3846,
394/1482,160/801 respectively. Bothemptycounts0; remainingqueries missing.
Raw common-probes.jsonl and derived coverage-summary.json retained in r3.
Nov27 01:26 fresh regressions:106Rust+34Python, allpassed,0filteredout.
Nov27 01:40 finaldevelopmentarm dev33-1M in progress. Nativefullgame loops
in completed256clusterarms report0illegal/0conservationerrors; startup/IO
cost83-89seconds for500k and283-294seconds for1M. Not formalstrength evidence.
Active session still28385. After main finishes MUST run supervised audit;
authorization hardstop remains02:30China,40GiBcumulative,14GiBRSS,0fees.

Nov27 02:02 maincompleted;02:07 independentaudit completed264.95seconds,
exit0. Bothmainmonitors andbothauditmonitors stop=null. Frozeninputs unchanged.
8192independentfull-dealclusters, onceperarm,1179648learnedpolicyhands plus
393216controlhands=1572864completeformalhands. Noformalprofitreruns.0illegal,
0conservationerrors. Integers-tick audit exactly matches primary and sourceCIs.
Research verdict FAIL promotion:1Mminus500k+57.250177[40.423303,74.077051],
positive3seeds(+63.421611,+53.424324,+54.904597). Growth evidence passes;
categorical_spend_budgetdelta-18.199079[-29.733902,-6.664255] triggers frozen
adverse-source veto. Rankprice delta+134.230632[109.675679,158.785584] but1M
absolute still-702.295520BB/100; stochasticLAGdelta+55.718979[14.043732,97.394226].
1Moverall156.079730 vs500k98.829553. NoTeachercomparison/humanstrengthclaim.
BothCVaR10/worst10mean/worsthand=-200BB: floor-saturated tailmetric is NOT
evidence of controlledtailrisk, despite noobservedregression on thismetric.
Effectivecampaignpeak13.43972GiB, minavailable8.00430GiB; all priorcosts remain
charged, deliverycharge39684731982bytes(~36.96GiB). Effectivecontinuation+IO
18948.672seconds (~5h16min) across3seeds; priorfailedwork NOT extraindependence.
Originalfailedattempts remain preserved and describedabove.
delivery.json hascompleteartifact/modelSHAcatalog; reproduce_primary.py is
read-only and was executed successfully, no newdeals/training/overwrites.
experiments/zoom8-growth1m-v1/result.json contains compact tracked evidence.
Allmilestoneworkfinished within02:30. Keepcodex/zoom8-growth1m-v1 isolated;
no practicepromotion, no furthertraining/server/API/newmilestone authorized.
