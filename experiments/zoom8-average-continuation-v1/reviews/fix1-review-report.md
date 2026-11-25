# Controller fix 1 review

**Verdict.** All three findings are addressed. The pre-training review gate is clear for the frozen, serial experiment.

1. **ADDRESSED — stage selection.** With all three seeds at 100000, the 512-cluster deck receives nine exports across three stages. The 2048-cluster deck receives six across two stages. Both decks receive six when the common stage is 75000. The fixture checks every pairing.
2. **ADDRESSED — evaluation identity.** Freeze checks the executable against the prior pilot judge record and the bucket identities across all parent configurations. Before each deck, the controller verifies all four bucket files, selected model and sidecar hashes, and sidecar stage, configuration, bucket and model identities. Parent manifests are bound to their frozen digests. The fixtures exercise changed aliases, sidecars, evaluator and bucket files.
3. **ADDRESSED — interrupted time accounting.** Evidence files missing a corresponding job result in either accounting directory prevent another launch. Invalid elapsed times fail closed. A ten-second margin within the shared cap covers normal monitor polling and shutdown. The fixtures exercise orphan evidence under all three log suffixes and the binding budget case.

I reviewed the controller delta, implementation note, test fixtures and the supplied log recording eight passes. No additional blocker surfaced in this delta. Actual resource consumption and evaluation results remain for the post-run review.
