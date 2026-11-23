# NFSP Read-only Diagnostics Plan

**Goal:** Inspect frozen NFSP learning and failure modes within the user's 120-minute limit, without training or strategy changes.

**Architecture:** Reuse saved states, the existing Windows evaluator and paired statistics. Add only a read-only measurement script and a bounded runner; Codex is the research entry, not an embedded model API.

**Spec:** User authorization of 2026-11-23; `experiments/nfsp-no-training-v1/resource-budget.json` and Project Charter V2.

## Constraints

- Start 12:34:35 UTC, stop by 14:34:35 UTC; additional API budget USD 0.
- Preserve Teacher, all weights, buffers, training code and formal evaluation gates.
- No optimizer steps, new training, new algorithm or formal blind test.
- Existing development-domain deals are diagnostic only; no promotion claims.
- Use at most eight evaluator CPU threads; forward diagnostics use two threads and CPU only.

## Tasks

- [x] Freeze authorization and verify existing model/archive inventory.
- [x] Verify helper calculations with known inputs: expired budget, legal-action frequency baseline and bijective suit renaming.
- [x] Inspect all six trained states: legal labels, buffer coverage, reward scale, fixed-network losses, average imitation and Q choices.
- [x] Run six fixed diagnostic arms: Average/Q × normal/postflop-cards-masked/postflop-history-masked, 24 deals per source/style, same six checkpoints and unchanged evaluator.
- [x] Compare modes and feature interventions with existing cluster-paired statistics, verify frozen controls and provenance.
- [x] Check input sensitivity and suit-renaming consistency on frozen visible probes; distinguish sensitivity from useful decisions.
- [x] Update Charter/preparation report; deliver findings, unresolved causes, resource ledger and one recommended next investment.

## Review focus

- Timeouts terminate the child process; no automatic retries or budget renewal.
- Checkpoints and replay remain unchanged before/after reads.
- Analysis of stored labels is not independent poker truth or an unbiased on-policy EV estimate.
- Masking can be outside training support; suit-renaming comparisons are distinct from zero-input ablations.
- Q is a learned approximation, not an oracle; historical exploration and averaging are not uniquely causal explanations.

Execution is inline as requested; no intermediate approval checkpoints. A short independent final review may inspect the read-only artifacts without running additional simulations.

Completion record: three new helper checks and three existing mode-report checks pass; frozen exports/states and eight raw archives verify. Supplemental legal-Fold value reference is read-only and exploratory, adds no simulation or optimizer step. Independent final review verified archive/sample/mode/interval consistency; its timing/provenance and timeout-scope observations are reflected in the final report. No independent review rerun or additional simulation was needed.
