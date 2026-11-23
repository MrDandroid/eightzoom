# Practice Environment & Decision Quality V1

Base: `7df325e88261c1ac6b73d01899503b3928064c64`; branch `feat/practice-quality-v1`.
The user authorizes autonomous implementation and verification, preserving all frozen policies and models.

## Boundaries and parallel ownership

- Policy worker: new versioned quality candidate, independent player instances, effective action menu; module registration only in existing parent modules.
- Journal worker: web backend, durable transactions, recovery/replay, public snapshots and settlement breakdown.
- Evaluation worker: new independent paired full-hand benchmark, development budget, variance/power and admission outcome.
- Root: frontend, launch/package integration, independent review and final validation.

Current live service on port 8765 must remain untouched. Its 46-hand state/history was archived outside the repository before work. New service uses a distinct executable, store and port.

## Acceptance sequence

1. Implement mechanisms with focused regressions for effective amounts, information boundaries and journal recovery.
2. Integrate optional frontend fields: persistent identifiers, settlement refunds/pots, candidate explanations, replay and full export. Preserve the existing visual design and old API compatibility.
3. Build Windows Release and web assets; run full Rust tests, TypeScript build and frontend tests.
4. Validate a separate real server: action legality, conservation, terminal payout/refunds, restart equality, idempotency, replay and hidden-card isolation. Exercise browser desktop/mobile and capture evidence outside the repo.
5. Run development experiments for at most 30 minutes. Save raw paired cluster outcomes and timing; estimate +3 BB/100 power from actual variance. Freeze any formal admission sample/cost/stops before its sole run; do not call development evidence admission.
6. Independently review changed code, fix material findings and repeat affected checks. Package the versioned executable/assets/config and reproducible commands. Keep Teacher as default unless all admission gates pass.
7. Commit and push the new branch using the user's prior repository authorization. Report implementation, measured strategy outcome and remaining limits distinctly in chat.

No retraining, single-hand patches, threshold relaxation or human-strength claims.

## Executed outcome

Engineering verified: 259 Release tests, five frontend precision/menu tests, successful TypeScript/Vite build, and an isolated real Windows service exercising 24 complete hands/replays, two forced restarts, duplicate ACKs, stale actions and public visibility. Independent review's three findings were fixed and re-reviewed. Browser desktop 1440×900 and mobile 390×844 passed without relevant console errors.

Strategy candidate FAIL: the final frozen development run used 4,800 independent deck clusters and 38,400 hands per arm. Related NPC sources inflated the five-source average; the three independent-source subset has C−Teacher −275.40 BB/100, 95% CI [−380.56,−170.25]. Candidate CVaR10 −181.51BB versus Teacher −41.61BB fails the frozen risk gate. Total actual development evaluation 323.87s; formal domain remains unopened. +3BB/100 power estimate requires about 17.14 million clusters / 75.33 machine hours. Keep Teacher advice default; candidate is explicitly marked unpromoted in the UI.

Exact configurations, compressed raw cluster outcomes, source/model hashes, source/depth/street/cohort metrics and reproducible scripts are in `experiments/practice-quality-v1`. Existing real-user records remain local, imported as incomplete legacy records, and are never included in repository evidence or the portable package.
