# Independent continuation evidence review

**Verdict.** The evidence verifies continuation of seeds 11, 22 and 33 through 75000 and 100000, and supports a positive pooled return change on the preselected 2048-cluster synthetic development deck. At 100000 the pooled return on that deck remains negative. The reused 512-cluster deck gives an inconclusive change. These development results do not establish human strength or a promotion.

## Lineage and run integrity

Each child config is byte-identical to its own frozen seed parent. Each plan references its corresponding parent path, complete manifest, manifest digest and both expected milestones. For all nine seed-stage bundles I checked the config and bucket identities, snapshot counts of 5, 7 and 10, source fingerprint, model, raw, overlay and snapshot digest references, and the sidecar bytes against the manifest. The six native training receipts confirm resume points 50000 and 75000 and the exact final iteration at each target. All six training jobs and four judge/score jobs exited zero with clear stop reasons. Combined old/new wall time including both engineering reservations was 3013.29 of 7200 seconds at review. Peak owned-tree RSS was 16.93 GiB, minimum sampled available RAM 4.09 GiB and minimum sampled E free space 594.34 GiB across these ten jobs.

The 512-cluster protocol used exactly nine stage/seed models and the 2048-cluster protocol exactly six. Every model digest in both protocols equals its manifest digest and the native post-evaluation integrity digest. All selected arms had exactly three fields, eight rotations per complete cluster, zero reported illegal actions, conservation failures and shape mismatches. This review used manifests, sidecars, logs and native evidence. The large raw, overlay and model files were not reopened independently.

## Return results

I summed integer return ticks across eight rotations, three fields and three seeds within each deck cluster, converted to bb/100 at 200 ticks per BB, and paired the same cluster across stages. Intervals use the sample standard deviation of cluster differences with a 1.96 multiplier. Absolute returns, paired changes, intervals and marginal tail measures agree with the score files to numerical precision. The two decks are reported separately.

| Deck | Estimate | bb/100 | Nominal 95% interval |
| --- | --- | ---: | ---: |
| Reused 512 | 50000 | 2.45 | −227.12 to 232.03 |
| Reused 512 | 75000 | −10.44 | −226.34 to 205.46 |
| Reused 512 | 100000 | 30.23 | −175.42 to 235.89 |
| Reused 512 | 75000 minus 50000 | −12.89 | −70.73 to 44.95 |
| Reused 512 | 100000 minus 75000 | 40.67 | −13.00 to 94.34 |
| Reused 512 | 100000 minus 50000 | 27.78 | −55.80 to 111.36 |
| New 2048 | 50000 | −261.51 | −373.10 to −149.93 |
| New 2048 | 100000 | −171.82 | −273.65 to −70.00 |
| New 2048 | 100000 minus 50000 | 89.69 | 48.42 to 130.96 |

On the new deck, the 100000 minus 50000 changes by field were +125.69 [72.03, 179.34] for rank/price, −38.56 [−69.13, −7.99] for categorical spend/budget and +181.93 [78.75, 285.12] for stochastic lag. Seed-specific point changes were +82.74, +56.57 and +129.76 for seeds 11, 22 and 33. These field intervals are nominal and unadjusted. The worst single hand and the mean of the worst 10% of pooled actual seed hands were both −200 BB at every evaluated stage on both decks.

## Positive exported decision weights

I summed MATCHED_EXPORT_WEIGHT source-query counts across fields and seeds and reconciled the numerators and denominators to each arm's summary counters. These are decision-weighted proportions on visited states. Uniform fallback can still supply a legal decision when exported weights are absent.

| Deck | Stage | Preflop | Flop | Turn | River |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reused 512 | 50000 | 29.412% | 2.477% | 0.379% | 0.115% |
| Reused 512 | 75000 | 39.671% | 3.953% | 0.577% | 0.119% |
| Reused 512 | 100000 | 49.554% | 6.538% | 1.058% | 0.307% |
| New 2048 | 50000 | 29.171% | 2.273% | 0.505% | 0.069% |
| New 2048 | 100000 | 48.709% | 6.306% | 1.389% | 0.324% |

At 100000 on the new deck the counts were 81849/168037 preflop, 3228/51191 flop, 234/16848 turn and 22/6792 river. Better observed coverage coexists with sparse late-street support and a worse categorical-field return.
