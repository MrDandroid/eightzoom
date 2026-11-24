# Training-to-Inference Pipeline Audit V1

**Goal:** Audit the 21 frozen Sharingan checkpoints without training or changing policy behavior.
**Architecture:** Independent read-only PLBP4/PLSA1 scans; a new diagnostic executable wraps the original BlueprintPolicy, duplicates Shadow tracking without affecting its RNG, and replays exactly the old evaluation. Historical state recovery is explicitly distinguished from reconstructed evaluation states.
**Constraints:** Current branch; upstream 6a11d9b4e44e4819ed5eacb53552118ed1374f1b; baseline b3f07c5; zero training/download/API; deadline 2026-11-24T17:16:52Z; no old output overwritten.

- [x] Hash frozen inputs and inspect schedule/export/key construction source.
- [x] Scan all21 checkpoints: regret/average/snapshot/export populations, complete export formula checks, retained metadata limitations.
- [x] Trace reconstructed states through trainer HistKey, exported index, native Source and Shadow; record action indices, menus, buckets and probabilities, not hash alone.
- [x] Replay the original 16,384 clusters/13arms/3sources/6seats with read-only attribution; require identical original hand returns. Separate average hits, current-regret substitutes, missing/shape/desync and heuristic fallback; zero-action is an orthogonal flag.
- [x] Summarize observational hand groups and coverage by source/street/stage; do not call group returns causal contributions.
- [x] Verify original hashes unchanged, tests, resource/deadline checks, publish raw evidence and one final A/B/C decision. No subsequent research automatically launched.

**Review focus:** Raw training states and per-visit counts were not logged; never fabricate them. Snapshot coverage denominators vary by allocation time. The exporter legitimately substitutes current regret matching when average weight is empty. Off-menu shadow states differ from real states by design. Replay output must remain identical, including RNG and actions.

**Outcome:** B, bounded to observed source/checkpoint/runtime consistency. 34,703,537 records fully checked;6,960 authentic root witnesses;13,818 common native probes;6,566,615 decisions logged. Original result rows (returns, last street, action counts) byte-identical; historical full action sequences were not archived, so actions are checked against the new replay history only. Full original postflop visit states/update counts remain unavailable. No strategy fix or new training. Final fresh review found no blocking code/statistical issue; requested scope wording corrected. Current short-budget training configuration is not approved for expansion or server rental.
