# Real native query smoke runner

Build offline:

```powershell
cargo test --offline --manifest-path verification/sharingan_real/native/Cargo.toml --target-dir experiments/generated/sharingan-real-v1/target -j 2
cargo build --release --offline --manifest-path verification/sharingan_real/native/Cargo.toml --target-dir experiments/generated/sharingan-real-v1/target -j 2
```

Commands:

- `contexts BUCKETDIR [hands=8]`: emit JSON containing actual legal upstream contexts on passive trajectories. Eight hands give 192 contexts spanning all four streets. Passive actions only generate query contexts and are never substituted for missing policy actions.
- `query POLICY BUCKETDIR [hands=8]`: one JSONL request batch for those contexts, then actual upstream Compact results.
- `drive POLICY BUCKETDIR [hands=200] [batch=32]`: all six seats use the actual Compact distribution. Decisions advance in batches. Every fixed dealt hand is attempted once. An absent or invalid policy record aborts only that hand; it is never replaced with another deal.

For each JSONL `{"event":"requests","requests":[...]}` batch, the parent must populate the sparse file with verified upstream bytes, close all writable file handles, then write exactly one JSONL acknowledgement:

```json
{"ready":true,"ranges":[[0,4096],[8192,12288]]}
```

Ranges are verified hydrated byte intervals with exclusive ends. Supply the union of intervals required by this batch, or the entire accumulated verified union. Unsorted and overlapping intervals are accepted. The intervals must cover header bytes 0..4096, both directory slots, **the entire candidate key span** between those directory indices, the action-count block from its 64-entry boundary through the actual record, the base slot, and all raw probability bytes. Merely supplying the binary search probe positions is insufficient.

The runner checks interval coverage before reading those bytes and before opening unchanged upstream Compact. The guard is a local access proof, not an independent HTTP authenticity check: the parent owns verification and must report ranges truthfully. A missing hydration interval aborts the run. Compact is dropped before the next request batch so the Windows mapping cannot prevent the parent writing the next batch.

A result preserves its visible request and adds actual index, exact raw bytes, upstream f32 probabilities and bits, probability sum, and source offsets. Missing records are explicit and verify upstream `probs` leaves the sentinel unchanged. Menu mismatch is explicit; neither condition generates a replacement strategy. Per-action sampling pushes the actual upstream f32 Compact weights into unchanged upstream `runtime_bench::policy::Dist`, reports `Dist.prob` normalized probabilities, and samples using `Dist.sample` and upstream `Rng.f64`. The concrete sampled action is mapped back to the original menu index for history. Output includes the uniform draw, Dist index, original menu index, and concrete action. Per-result find/probs timings and batch access-proof/mapping/native-window timings exclude parent hydration latency. They describe a verified, already populated cache and include instrumentation overhead. Settlement uses upstream terminal payoffs and validates zero-sum chips and 60,000 total chips.

Requests contain only the actor's two private cards, the currently visible public board and public action/state information. Full deals remain inside the simulator. Seed metadata is emitted only in the final summary or the offline context container. Default configuration is six players, 100 BB, 50/100 blinds, no ante/straddle/rake, medium action sizing. The caller must supply the pinned real 169/200 bucket tables and real policy; this tool never constructs weights or downloads data.
