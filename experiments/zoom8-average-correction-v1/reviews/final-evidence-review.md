# Independent development evidence review

**Verdict.** The six pilot exports were evaluated on the frozen development protocol. Positive exported-weight coverage increased at every street. The paired results leave the direction of the playing-strength change unresolved.

## Outcome verification

I read the native JSONL, score JSON, frozen protocol, manifests, inference sidecars and controller/scorer source. I checked the six native model digests against the manifests, sidecars and post-evaluation integrity records. The separate guarded artifact audit performed the bulk hashing. This review did not open model binaries or corrected overlay files and did not rerun evaluation.

Every arm has 512 distinct deal identifiers in each of three fields, with eight seat returns per deal and field, for 12,288 hands per arm. All arms have the same complete set of field/deal keys. Integer ticks agree with the recorded original-big-blind returns at 200 ticks per big blind. The native evaluator reported zero illegal actions and zero chip-conservation failures. The evaluator generates the deal from the frozen seed 6070611 and deal identifier and pairs the action draws across arms.

I independently recomputed the means and nominal 95% intervals from integer ticks, retaining 512 independent deal clusters. Each overall observation averages seats and fields on the same deal. The three-seed mixture also averages the seeds on that deal. For the checkpoint contrast I subtracted the early return from the late return within the same deal. The overall, field and position results for all named policies and the four early/late contrasts matched the scorer in 672 comparisons of means, standard errors and interval endpoints.

| Equal-seed mixture | Net original BB/100 | Nominal 95% interval |
| --- | ---: | ---: |
| 10,000 iterations | +13.71 | −237.70 to +265.13 |
| 50,000 iterations | +2.45 | −227.12 to +232.03 |
| Paired change | −11.26 | −92.61 to +70.08 |

The paired changes for seeds 11, 22 and 33 were −3.37, −109.99 and +79.57 BB/100 respectively. Each interval included zero. Relative to the uniform baseline, the paired mixture differences were +1.57 [−37.89, +41.03] at 10,000 and −9.69 [−100.77, +81.39] at 50,000. Among the 36,864 individual member-hand returns per checkpoint, 5,626 and 5,454 respectively lost the full 200BB stack. The lowest tenth therefore averaged −200BB at both checkpoints.

## What the query counters establish

Each fraction below uses the number of actual Hero decisions that found a positive exported row divided by all model queries on that street. Counts pool the three seeds and three fields at each checkpoint. The numerator comes directly from `source_query.query_source == MATCHED_EXPORT_WEIGHT`. It also equals the native matched count minus the empty-weight count for each of the six models and four streets. No shape mismatch or nonpositive-nonzero weight was observed.

| Street | 10,000 positive / queried | 50,000 positive / queried |
| --- | ---: | ---: |
| Preflop | 2,798 / 42,959 (6.51%) | 12,502 / 42,506 (29.41%) |
| Flop | 41 / 14,462 (0.28%) | 339 / 13,686 (2.48%) |
| Turn | 3 / 4,684 (0.06%) | 17 / 4,486 (0.38%) |
| River | 0 / 1,802 (0.00%) | 2 / 1,737 (0.12%) |

At 50,000, 8,170 preflop queries missed their key and 21,834 found an empty exported row. The frozen uniform fallback applied to both. Postflop positive coverage was 358 of 19,909 queried decisions (1.80%). A positive preflop export can arise from accumulating a uniform strategy at a missing native regret row. The counters measure coverage on these evaluation trajectories. They do not identify nonuniform learning, quantify the full game tree or explain the return difference causally. The experiment used the development deck and synthetic opponents only.
