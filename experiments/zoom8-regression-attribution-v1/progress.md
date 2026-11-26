# SDD ledger — plan: experiments/zoom8-regression-attribution-v1/plan.md

Base8028c3d, branchcodex/zoom8-regression-attribution-v1, existing linkedworktree
E:/eightzoom/worktrees/universal-zoom8. Otherzoom6worktree untouched. Baseline
34relatedPython tests passed. No original source/model/evaluation mutated.

Ruling: User repeatedly opted out of design/stage confirmations and now asks
to solve these issues; proceed inline with root-cause-first work. Explicit
compute deadline/resource limits still require a new time authorization.
120minute extension asked asynchronously; pending. Until then no longreplay.

Initial observed categorical deltas perseed11/22/33:
-10.482773[-29.393638,8.428093],-16.556313[-35.804018,2.691393],
-27.558151[-46.679770,-8.436533]BB/100. Allnegative point estimates.
Wincomponent1588.704979→1534.472905BB/100, losscomponent
-779.383087→-743.350093. Winfrequency.567932→.544250; fullstacklossfraction
.032878→.031214. Netregression is reduced positive returns partly offset by
reduced negative returns. This is not proof of a Fold/Call causal mechanism.

Same frozen postflopprobes:1534positive→positive,545missing→positive,
4050missing→missing,0positive→missing. For categoricalexogenousprobes:
39positive→positive,38missing→positive,1630missing→missing. These are
offpolicy common probes, not actualonpolicy return attribution. Existingdata
contains no individual finaldecision traces; causal discrimination needs replay.

Pre-flight: factorialprotocol/bitorder must match Rust→Python; test endpoint
identity before trusting any effect. Shared modelinputs bound by original SHA.
No mathematical or productionstrategy fix identified/applied yet.

02:29 existing-analysis.json saved under E:/eightzoom/outputs/
zoom8-growth1m-v1-attribution, binding hashes of original outcome/probe inputs.
6newPython math/parser tests observedRED thenGREEN;8newRust frozenpolicy,
metadata/trace tests observedRED thenGREEN. FirstRusttest had incorrect
Slot.unwrap API usage, corrected before the intended missingimplementation
RED run; do not count the compiler error as behavioral proof.
Formal evaluator source untouched; only Cargo adds a separate diagnosticbin.
At02:29 the binary still refused execution pending replayrunner implementation;
this historical state is superseded by the preparation update below.
No realmodels loaded, no retraining, no newevaluation or formalrerun yet.

Ruling: pendingtimeapproval blocks longmodel loading/replay/validation. Stop
those computations at original02:30cutoff. Source/config preparation for this
newlyauthorized task can continue without launching a batch experiment; do
not claim prepared code has been run/accepted until actual checks execute.
Do not silently reuse or extend the previous campaign's time allowance.

Preparation update: source/controller implemented; normal light engineering
checks continued for the user's new task, but NO longmodel work was started
after02:30. No authorization.json, jobs/, or run-started.json exists in newroot.
An actual missing-approval preflight refused before model load/job creation.
Runtime code requires explicitfresh approval,<=7200seconds from approval epoch,
14GiBRSS/40GiBcumulative/0fees/no-training; independent guards reuse oldlimits.
Supervisor customroot propagation observedRED→GREEN; all oldmodule identities
retained. No deadline reset or perseed equal-slice timer is used.

One fresh review by regression_attribution_review:0Critical,1Important,2Minor.
Important: oldMissing→lateEmpty can change native action via rounding despite
no newinformation. Concrete6actionuniformu=.8333333333333333 givesindex5
through directMissing route vsindex4 through normalizedEmpty route. This is
NOT a confirmed cause of the real regression. Preserved both frozen endpoints;
renamed factors to preflop_late/old_informed_post_late/old_uninformed_post_late.
Now record3x4x3x3 supporttransitions and routing-only actiondisagreements.
New regression test observedRED→GREEN including this exactcounterexample.
Minor summarytrust: strict tensor dimensions/nonnegative integer limits,
decision/action/source accounting, terminalhandtotals and streetreturn totals
now validated against raw outcomes; malformed fixturetests observedRED→GREEN.
Minor historicalledger statement clarified above. Single postreviewfixpass,
no second review. Latest suites117Rust+47Python allpassed, nofilteredtests.
Original models/formal evaluator/training algorithm still untouched. Release
build and sourcefreeze preflight were pending at that point; see finalprep below.
True model replay/cause/repair remain unexecuted until fresh compute approval.
Do not claim this milestone solved.

Finalpreparation: WindowsRelease attribute_growth built successfully, SHA
ca9deeceedf70bc39e4da9c9c7d046d9868541bbaa65302e7f871f2187c6e971.
Postreview suites117Rust+47Python passed. Known6actionuniform routing edge
has its own passing regression and is explicitly not diagnosed as realcause.
Sourcehash preflight confirms only2oldsource changes: Cargo.toml newbin entry
and growth_watchdog.py ownedmodule admission. Original formal evaluator,
game/training/bucketing and otheroldsource hashes unchanged. All6original
modelmanifestSHA unchanged. Initialpreflight compared slash/backslash spelling
incorrectly; normalizedpaths thenpassed (no actual extra sourcechange).
Currentcumulativephysicalcharge39720445006bytes=36.99255GiB including prior
failedruns and newbuildgrowth. No metadataquota reset or model/cache deletion.
Existinganalysis and preparation.json under newoutputroot are actual saved
artifacts. Root has NOauthorization.json, jobs/, or run-started.json; the real
authorizationgate was exercised and refused before build/modelloading.
Fresh120minute compute request still pending. Main replay/controller/analysis
are implemented and tested at unit/fixture level, but realendpoint identity,
realmodelmemory, attribution and any strategyrepair remain unverified.

Nov27 user explicitly replied "不设时间限制，去做吧" to the pending request.
Time-only change: no aggregate deadline; keep14GiB RSS/40GiB cumulative files/
4GiB available/80GiB free/no-training/zero API andserverfees. New authorization
recorded with no_time_limit=true,deadline=null (no nonstandardJSONInfinity).
Runtime normalizes this explicit flag to an infinite deadline for existing
resource guards. Perprocess2hour stall protection remains operational only.
New authorization regression observedRED(ValueError), thenGREEN;48Python
tests pass. No policy math/model weights/source opponent changed. First combined
docpatch failed validation and made no changes; corrected individually.

Unlimited-time actualrun launched with execsession82761 under same outputroot
E:/eightzoom/outputs/zoom8-growth1m-v1-attribution. Sourcecommitf9a5ab4.
Seed11 completed495.14seconds; strict parser/summary accounting passed and
393216pureendpoint fullhands exactlymatch original everyheropayoff tick.
endpoint-verified-11.json retained. Seed22 automatically started. All3seeds
required before interpreting effects or selecting a candidate. No live source
changes during frozen replay; this ledger alone may be updated.
After controller finishes inspect replay-result.json/factorial-analysis.json
and bothmonitor receipts, then decide if a general evidence-based repair or
candidate composition is justified. Original formalstudy remains immutable;
any candidate needs a newly frozen independent holdout, not these olddeals.

Actualdiagnostic all3seeds completed:495.14/515.27/512.31seconds,
4718592completehands. Bothmonitorstop=null; parentpeak7124914176bytes.
Everypureendpoint payoff AND rake matchedoriginal acrossall3seeds. Independent
rawreader plus all6factorpermutations reproduces contributionmeans/CIs.
Firstoneoffaudit used exactnormalquantile1.959963... instead of frozen rounded
1.96 and asserted; corrected auditorconstant, not outcomes. Final auditpasses.
Allobserved uninformedrouting actiondisagreements0; knownroundingcounterexample
remains separately tested and not presented as actualregressioncause.
Historical categorical contributions:preflop-18.256688[-29.761397,-6.751979],
oldinformedpost+.157832[-.264063,.579727],olduninformedpost-.100222
[-.702881,.502436]. Overallpreflop+53.303417[36.648723,69.958111].
Category preflopactionsper100hands old→late:Fold37.8047→40.4048,
CheckCall18.9891→18.2795,Raise51.5244→49.1160 (counts, not distincthands).
No implementationdefect demonstrated; read-only pipelineexactness confirmed.

Ruling: original frozenpolicy cannot be patched just to recover one script's
exploit profit. Test one predeclared rollback controlmask6 on newfrozendeals,
alongside pure0/7, to verify the tradeoff outofsample. This is NOT a newly
trained strategy or CFR-average, not an automatically promoted candidate.
Allother masks remain mechanism-only and cannot be selected after newreturns.
OriginalFAIL remains. No threshold relaxation. If practicalgain is excluded,
report no acceptable generalrepair within current frozen/no-training scope.
New root zoom8-growth1m-v1-attribution-confirmation, newdeck202611270429,
8192clusters, comparisons0/6/7 frozen before firstnewreturn. Authorization
copied byte-for-byte from explicitunlimited grant; no timer/quota reset.
New mode/protocolfreeze regression observedRED→GREEN;49Python tests pass.

Fresh replication launched execsession39248, sourcecommit90fc150. Env
ZOOM8_ATTRIBUTION_ROOT=E:/eightzoom/outputs/zoom8-growth1m-v1-attribution-confirmation;
python -X utf8 -u -m verification.zoom8_selfplay.regression_attribution confirm.
Selected rollbackcontrol6 was frozen before anynewreturns. It is diagnostic,
not a proposed change to CFRmath or a productionstrategy. No othermask may be
selected afterthisnewdata. Same originalnativebinary SHA required. Newdeals
cannot be compared tick-for-tick to olddeals; schema verification states this
explicitly and does not fake an endpoint-match claim. Oldall3endpointproofs
and samebinary establish the unchanged evaluator reference.
Independent fresh auditor frozen before interpreting anynewreturns:
independent_verify.py SHA c0cc1e413095b952887780db59609dff427bab49473ec20bf09c59c569009b4e.
Selftests pass for unitconversion, pairedcluster interval, identicaltailcontrast.
Plan saved in confirmation/independent-audit-plan.json. Explicitly no historical
endpoint equality claim on newdeals. No productionparser or Shapley helper is
reused. Only planned0/6/7 comparisons may be qualityinterpreted; no maskselection.
Seed11 fresh replication finished normally524.609seconds, peakownedRSS
6940295168bytes, minavailable15881138176bytes. All8arms complete; source and
model freeze maintained. No partialseed returns interpreted or maskselected.
Independent tracevalidator checked1536terminaltrajectories,20984actionrows,
2224Hero decisions for seed11; actionmenu/history/publicview/carduniqueness,
phaseprefix and rawpayoff/rake correspondence passed. This is boundedtrace
sanity, not a standalone theorem about absence of all possible leakage.
Historical onpolicy queryweighted positiveaverage hits old→late:
Flop29.7009→38.5260%,Turn12.7564→21.0872%,River5.3157→12.5616%.
Categoricalold→late:3.7721→6.3198%,1.0921→2.2562%,.2201→.9337%.
These are actualquery fractions, not the separate common-probe coverage.
Coverage remains a limitation; this alone does not establish it as the causal
source of categoricalreturnregression. Freshall3results still pending.

Final fresh replication completed normally; seeds11/22/33 wallseconds
524.609/513.703/511.188. Controller status REPLICATION_COMPLETE; both monitor
receipts stop=null. Native executable unchanged. All consumed model and source
hash checks passed. No newtraining, weightchange, Teacherchange or paidservice.
Fresh8192 independentdealclusters; 4718592 completehands across8diagnosticarms,
3sources,3fixedseeds,8Hero seats. These hands are NOT independent observations.

Frozen independent raw/permutation audit passes and confirms both predeclared
mechanism hypotheses. Fresh1M-minus500k overall+60.970102[44.372456,77.567749]
BB/100, all3seeds positive; categorical-16.688787[-28.192653,-5.184921]. FAIL
sourcegate remains. Preflop allocated overall+56.915381[40.509535,73.321226],
category-17.120146[-28.569224,-5.671068]. Otherfactorinterpretations unchanged.
Rollback6-minus500k+4.119627[1.531585,6.707670]: practical25BB100excluded, FAIL.
Rollback6-minus1M-56.850475[-73.305678,-40.395272]. No othermask selected.
No need to run foldcontrol to establishFAIL of either preregistered option;
that gate remains unmeasured on newdeals, never relabeledpassed. No newpromotion.

FreshCVaR10:500k/rollback=-200BB;1M=-199.987605BB. Paired1Mdelta+.012395BB,
CI[-.110003,.134793], worsthand-200BB. Quantilefloor/atoms limit this metric;
no claim of tail safety or humanwinning strength. Actualqueryweighted1M
positiveaverage hits:Flop38.8149%,Turn21.1647%,River13.0827%; most actual
postflopqueries stilluninformed. This is descriptive and not a unique training
rootcause. No implementationfault shown as the observedregression cause.
Training noise, abstraction loss and strategic tradeoff remain unseparated.

Boundedtraceaudit all3seeds passes:4608terminaltrajectories,62376actionrows,
6542Hero decisions. Selectedactions match menus/history and publicview schema;
terminalHero payoff/rake match rawclusterdata. This is not a standalone proof
against every possible informationleak. Routing-only disagreements=0; illegal
moves=0; settlementerrors=0. Historicalpure endpoints again independently
verified every payoff/rake tick against original outcomes; originalFAIL immutable.

Freshparent peakownedRSS7125667840bytes; minavailable15645851648bytes.
Sampled cumulative physicalcharge39897134139bytes, including previousattempts.
Two initial disk-guard bootstrap reservations excluded from physicalmeasurement:
these had pending=true and conservative80GiBfree/1GiBreservation placeholders.
Measured minEfree698721005568bytes; no guard stopped. Sentinel intentionally
checks primarydiskguard health rather than rescanning disk; itsadded=0 is not
reported as a physicalusage measurement. No quota reset or file deletion.

Final relevant checks freshly rerun:117Rust+49Python passed, noignored/filtered
Rust tests. Independent historical/fresh/trace readers pass. Repositorycopies
have only configurable ZOOM8_AUDIT_ROOT path selection; computationalbodies are
identical to originalauditors, provenancehashes saved. All3 repositoryreaders
actually rerun and assert identical existing auditresults. Only readonly
auditors/report/docs added after scientificsourcefreeze finished.

Decision: attribution validationPASS, acceptedpolicyrepairNOTACHIEVED;
1M and rollback qualitypromotionFAIL. Stop this frozen/no-training repairattempt.
Keep currentpractice and all originalmodels. No serverrental, no nexttraining
or diagnosticcampaign automatically started. Continued training would require
its own fixed budget and predeclared cross-source/coverage acceptance; do not
claim moreiterations automatically repair this tradeoff. Result.json records
actualdata, unresolvedcauses, resources and readonly reproductioncommands.
