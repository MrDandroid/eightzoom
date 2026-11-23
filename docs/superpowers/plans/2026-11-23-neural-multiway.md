# Neural Multiway Learning V1 Implementation Plan

> For agentic workers: use subagent-driven-development or executing-plans; the user explicitly authorizes autonomous implementation and verification without intermediate approvals.

**Goal:** Test whether a teacher-free neural average strategy learns reusable eight-player poker behavior and improves independently within a maximum 72-hour development-and-compute window.

**Architecture:** NFSP with approximate best response (masked Double DQN, explicitly documented deviation from original DQN) and a BR-behavior-only uniform reservoir for the supervised average strategy. Rust production game engine and CPU exported-network inference generate complete episodes. Python/PyTorch trains on the GPU; the pure average network is evaluated and exported for Windows. No teacher labels, teacher leaves, table lookup or teacher fallback enters neural sampling/inference. Historical and cross-seed policies form a separate cross-play pool.

**Tech stack:** existing Rust engine/Serde/Clap, Python3.12 isolated venv, pinned PyTorch2.9.1 CUDA12.8, NumPy, standard-library independent exact toy references.

**Spec:** User's “eightzoom — Neural Multiway Learning Feasibility V1”, 2026-11-23. Base `e7f496838c85bc995c6a6d535b528e33ba5d5fcf`; branch `feat/neural-multiway-learning-v1`.

## Global constraints

- Start 2026-11-23T07:23:14Z; stop no later than 2026-11-26T07:23:14Z, including development. Stop individual runs earlier on sufficient failure evidence; do not automatically open a new round.
- 8 seats, fixed100BB first stage; central BB=200 integer ticks=2Chip, SB=100ticks=1Chip, straddle=400ticks=4Chip=2BB; one tick=0.005BB=0.01Chip. No ante, 5% rake capped5BB, no-flop-no-drop.
- Existing versions, models, practice server and real-user logs remain untouched. New profile/config/model paths only.
- The neural input is acting-player private cards plus complete public history and public table information. Separate player identities and positions; encode seats relative to the acting seat and positions relative to the button.
- Mathematical correctness in two-player zero-sum toys does not establish multiplayer general-sum Nash convergence. All multiplayer claims empirical; synthetic profits do not establish human strength.
- Distinguish full hands, decision transitions, BR reservoir samples, optimizer updates and effective retained samples. Do not label sampled transitions “CFR traversals”.

## Review focus

- Per-player next-decision transitions must receive the correct final net reward even after folding/all-in; no reward from other players' private cards as input.
- Only best-response episode actions enter the average-policy reservoir, including the explicitly configured epsilon exploration; stream-uniform reservoir must survive checkpoints.
- Terminal-only undiscounted BB rewards, masked bootstrap for nonterminal next states; target network and optimizer/RNG/replay/reservoir state must resume exactly.
- Rust GRU gate order/reset placement, seat rotation, card ordering and feature scaling must numerically match PyTorch export; reject invalid/incompatible checkpoints rather than silently falling back.
- Evaluation uses pure average network, frozen disjoint deck clusters and independent opponent mechanisms; uncertainty and risk gates remain frozen after final-domain opening.

## Parallel ownership

- `neural_game_bridge`: new Rust neural game/encoding/inference/rollout/decide files, main CLI registration, bridge tests.
- `neural_research`: algorithm applicability/primary references and independent exact toy reference implementations.
- `neural_eval`: new five-baseline paired evaluator, protocol, generalization/cross-play reports; root registers its fast CLI route.
- Root: Python network/trainer/replay/checkpoints/toy learning runner, orchestration/resource ledger, independent review, Windows release and delivery.

## Tasks

- [x] Inspect frozen repository, engine/units, hardware and primary algorithm sources; establish distinct branch and isolated environment.
- [x] Verify exact toy references, probabilities, reservoir and masked Q targets before full-table scaling. Neural toy residual exploitability is retained; exact reference arithmetic does not certify convergence.
- [x] Implement/export network: card208→64→32; shared seat22→32→16 across8 actor-relative seats; complete public action sequence GRU20→32; globals46; concatenate238→256→128→13. Separate Q and average networks with identical encoder architecture, no shared optimizer state.
- [x] Integrate full-hand teacher-free sampling, BR/average episode mixture, per-player delayed transitions and supervised BR records. Compare CPU exported-network outputs to GPU/Python on real states. Preserve the borderline CUDA absolute-logit check failure and independent FP64 explanation.
- [x] Train three seeds through100k collected decision samples, evaluate fixed development/cross-play/generalization probes. Diagnose target/representation/sampling failures before scaling.
- [x] Complete the predeclared bounded1M stage for all three seeds; preserve nine neural exports and six complete training states. Freeze numeric margins, sample size, all models, and final costs before opening the sole final domain. No10M was started; postflop utility is heterogeneous.
- [x] Compare random, Teacher, StudentB, frozen Blueprint, fixed fold/check diagnostic, and pure neural checkpoints on identical100BB full hands. Sole frozen final completed4,608clusters/221,184Hero hands per arm in1,673.13s; zero illegal actions/settlement/fallbacks. Historical/cross-seed cross-play remains development evidence, not correctness labels.
- [x] Independent raw-CI/freeze review and Windows Release/full tests/resume checks completed:273Rust+35Python tests pass. Nine neural models, six complete training states, visible-state action interface, curves, raw exact-byte gzip results, and provenance are delivered. Final **INCONCLUSIVE**: real repeated learning improvement, but source noninferiority and postflop card utility do not pass across seeds. No major regression stop confirmed; no10M/mixed-stack/new-round training. Human strength unverified; strict CUDA numerical caveat preserved.
