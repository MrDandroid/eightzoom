# Regression attribution and conditional repair

> Execute inline with systematic debugging, TDD, and one final fresh review.

**Goal:** Resolve the confirmed1M-vs500k categorical-source regression without
targeting individual hands/opponent identities or hiding missing learned policy.
**Spec:** User Nov27 "那去解决吧" following8028c3d; frozen study result at
experiments/zoom8-growth1m-v1/result.json. User has already opted out of stage
confirmation questions. This plan chooses the necessary diagnostic mechanism.
**Architecture:** Read existing outcomes/probes first; then replay frozen policy
factorials with identical rules/deals/randomness. Separate preflop average,
late policy on old-informed postflop states, and late policy on old-uninformed
states. The latter includes newly informed support AND fallback routing;
support transitions and routing-only action disagreements are separate counters.
Keep original evaluators and models unchanged. Only fix demonstrated general
implementation defects; do not force a source-specific monotonic winrate.
**Stack:** Existing Rust engine/Store/LazyAverage and Python integer-tick scoring.

## Constraints and alternatives
- No new training, Teacher changes, model replacement, downloads, or fees.
- Same8players200BB,1/2/4Chip liveUTG,5%rake cap10BB,preflopexempt,BB200ticks.
- Keep14GiB aggregate ownedRSS,>=4GiB available,40GiB cumulative physical
  artifacts including prior failedattempts/buildgrowth,>=80GiB Efree.
- User explicitly replied Nov27: "不设时间限制，去做吧". This supersedes the
  prior02:30 cutoff and requested120minute aggregate window. No aggregate
  deadline; retain all RAM/disk/no-training/zero-fee limits. Each process has
  an operational stall timeout, not a new total-time cap.
- Rejected: moretraining before cause; Fold/Teacher fallback substitutions to
  mask coverage; source-ID/hand-specific patches; post-result threshold changes.
- Old final deals are now diagnostic-only. A fix needs a new frozen holdout;
  original final outputs/verdict remain immutable, never relabeled PASS.

## Review focus
Exact old/new endpoint replay; bounded traces; future-card secrecy in policy
inputs; attribution is conditional on frozen opponents; controls are not fixes.

## Tasks
- [x] Existing-data decomposition: source/seed/seat returns, positive/negative
  payoff components, paired common-probe support/probability transitions.
  Record observations as associations, not causal contribution.
- [x] TDD analysis helpers: strict factorial parser rejects duplicates/missing
  clusters/wrongunits; known additive and interacting games verify3factor
  Shapley efficiency and order-conditional contrasts before realanalysis.
- [x] TDD diagnostic Rustbin, leaving formal evaluator source unchanged:
  factor bits preflop-prefix, late policy on old-informed states, late policy
  on old-uninformed states (not all of this is newly learned coverage).
  Test bits000/111 exactly reproduce pure endpoints including absent/empty/
  zero-probability rows and legal action order. Strict frozen component binding.
- [x] Supervised bounded run after explicit time approval: three seeds serial,
 8arms x3sources x8192clusters x8seats, same historical finaldeck202611262202.
  Compare every pure endpoint payoff byte-for-byte with original formal data.
  Capture only first64clusters/source rotatingonehero trajectories; bounded
  tracebytes and aggregate allother decisions. No output model exports.
- [x] Diagnose through all8 conditional contrasts, interactions, perstreet
  support/actions/terminal outcomes. If a defect is reproduced: failing test,
  one minimal general fix, then once-only independently frozen validation with
  unchanged original quality gates. If no defect: report policy tradeoff or
  uncertainty honestly; do not manufacture a repair or claim the AI is ready.
- [x] Complete the once-only new-deck replication frozen at90fc150:
  deck202611270429,8192clusters,all3seeds; only predeclared0/6/7 comparisons
  may support quality conclusions. Independently recompute raw outcomes,
  paired intervals and six-order contributions. Rollback6 is a diagnostic
  control, not a new trained policy. OriginalFAIL and originalgates unchanged.
- [x] Run relevant regression tests, independent whole-branch review, save raw
  evidence/commands/localcommit and final explanation; no automatic training.
