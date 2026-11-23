# Neural NFSP toy diagnostics

The learner is `neural_multiway/toy_nfsp.py`. These experiments use CPU MLPs,
not the full poker GRU. Every player's BR/average mode is sampled independently
once per episode, with eta=0.1. All own-decision transitions enter FIFO RL
replay. Only own BR-mode sampled actions (including epsilon exploration) enter
an Algorithm-R uniform reservoir. Double DQN learns from replay; cross entropy
fits the average network to reservoir samples. Kuhn observations contain only
own card and public betting history. Per-player networks separate player roles.
All actions are legal at each of these toy information sets.

`references.py` independently enumerates exact unilateral deviations. Kuhn BRs
commit to one action at each information set and cannot see opponents' cards.
General-sum coordination is reported using NashConv, never exploitability.
Exploitability is NashConv/2 only for the two-player constant-sum games.

The initial training average network is uniform. A separate pre-initialization
random neural profile is recorded in the 200k outputs; it is an additional
comparator, not the actual training start. MP/RPS uniform is already an exact
Nash equilibrium, so a learned nonuniform profile or decreasing loss alone is
not evidence of convergence.

## Recorded outcomes

Seeds are 11, 22, 33. No outcome threshold was used to rewrite or discard runs.
The 50k/200k baseline uses replay capacity 50,000. Baseline 200k final NashConv:

| Game | Seed 11 | Seed 22 | Seed 33 |
|---|---:|---:|---:|
| Matching Pennies | .583498 | .481567 | .526318 |
| Rock Paper Scissors | .584814 | .604815 | .691744 |
| Kuhn | .378895 | .401289 | .371342 |
| Three-player unequal coordination | .297149 | .287525 | .299181 |

Kuhn baseline 50k exploitability was .146958/.148993/.134749, versus uniform
11/24=.458333. At 200k it regressed to .189447/.200644/.185671. This is genuine
learning relative to uniform, with finite-time instability; it is not a proof
of convergence. Coordination improves uniform NashConv=.5 but retains a
measurable deviation incentive.

A diagnostic changed ONLY generic RL replay capacity from 50,000 to 2,048,
keeping seeds, 200k horizon, networks, learning rates, eta, exploration schedule,
reservoir capacity, batch size and update schedule fixed. Matrix results:

| Game | Seed 11 | Seed 22 | Seed 33 |
|---|---:|---:|---:|
| Matching Pennies | .020640 | .008384 | .045135 |
| Rock Paper Scissors | .027143 | .043516 | .030956 |

Across seeds, checkpoint-integrated mean Q-greedy gap against independent exact
BR falls .061741→.013569 for MP and .070343→.012769 for RPS. Reservoir-to-average
network projection MAE stays similar (.006616→.008050 and .007114→.007060).
These controls support stale nonstationary replay as the primary matrix failure
mechanism. Checkpoint integration is sparse diagnostic quadrature, not a
per-step guarantee. Capacity 2,048 is a toy diagnostic choice; the poker state
space is much larger and this does not establish an appropriate poker capacity.

The same replay-2,048 setting on Kuhn at 200k yields exploitability
.173180/.188411/.176202. This is a modest improvement over the 200k baseline,
and remains worse than the original 50k result. Matrix success therefore does
not establish monotone imperfect-information convergence.

`exact_br_control.py` is explicitly an arithmetic exact-BR fictitious-play
CONTROL, without neural RL/SL or replay. Its 10k iteration final matrix NashConv
is .0138–.0142 (MP), .0176–.0184 (RPS); coordination .00070–.00100. This validates
the exact game/evaluator/control calculation and is separate from neural NFSP.

## Reproduction and evidence

Use the runtime recorded in `toy-runtime.json`; all runs use CPU and 2 Torch
threads. Run `python -m unittest -v neural_multiway.test_toy_nfsp` for seven
semantic/functional tests, and `python -m neural_multiway.toy_nfsp --episodes
200000 --seeds 11 22 33 --output <path>` for the baseline. Add `--games
matching_pennies rock_paper_scissors --replay-size 2048` for the matrix control.

JSON outputs contain configuration, per-seed timing, raw checkpoint policies,
independent metrics, Q values/greedy responses, reservoir action counts,
projection error, update counts, total observed transitions, and actual parameter
movement. `toy-summary.json` pins result hashes and summarizes diagnostics;
regenerate it with `summarize_toys.py`. `toy-unit-tests.txt` records the passing
unit test output. The 2k seed11 pilot is retained separately; the requested
controlled comparison uses 2,048 and all three seeds.
