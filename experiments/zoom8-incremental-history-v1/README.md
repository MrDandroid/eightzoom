# Incremental preflop history

The rolling trainer keeps the 1,000-iteration sampling interval. Each new segment begins with an independent policy frame. Between anchors it records new or potentially updated preflop rows, then stores only changes to normalized action probabilities. Returning to a uniform policy clears the previous row. Sealing a segment or applying a global regret discount forces a fresh anchor. Existing segments remain readable. New frame hashes bind their changed records, profile, boundary and previous identity within the segment. File checksums and the checkpoint index also bind the saved data.

## Reproduce on the measurement host

The runner uses the seed 11 checkpoint at 1,400,000 iterations, the frozen 20-worker geometry and local real bucket tables. Use a new scratch root for each repeat. The speed arm creates the checkpoint consumed by the restore arm. The controller retains at least 4 GiB available system RAM and 50 GiB of free disk.

```powershell
cargo build --offline --locked --release --features batch-profile --manifest-path learning/zoom8_average_v2/Cargo.toml --target-dir experiments/generated/zoom8-incremental-history-v1/final --bin train_growth --bin evaluate_growth --bin history_audit
$trainer = 'experiments/generated/zoom8-incremental-history-v1/final/release/train_growth.exe'
$trial = 'experiments/generated/zoom8-incremental-history-v1/reproduce'
$python = 'E:/eightzoom/outputs/eightzoom-neural-runtime/Scripts/python.exe'
& $python -m verification.zoom8_selfplay.bench_incremental_history $trainer $trial speed
& $python -m verification.zoom8_selfplay.bench_incremental_history $trainer $trial shadow
& $python -m verification.zoom8_selfplay.bench_incremental_history $trainer $trial restore
& $python -m verification.zoom8_selfplay.bench_incremental_history $trainer $trial legacy
```

Shadow runs compare every newly sampled frame of one joined training stream. The reference uses the old full-store collector, serializer and decoder. At the end of the run the verifier reopens the new segments and hashes all sorted nonuniform keys, action counts and exact f32 probability bits. Both formats use the same uniform default for every omitted key. A mismatch prevents publication of the checkpoint manifest. Per-frame probabilities therefore feed the same own-reach weighted average. The analytic test exercises the average through the ordinary inference reader, including a case where an earlier action affects the weight.

The speed arm disables shadow verification. Its training time includes collection, indexing, any segment seals inside the measured interval and postflop accumulation. Its wall time additionally includes loading, verification and the final durable checkpoint. Parallel updates can produce different trajectories in independent processes, including slightly different segment sizes. Only the same-stream shadow comparisons are used for bit-exact equality.

The rolling trainer selects incremental history by default. `--verify-incremental-history` additionally computes the old full-store reference on every joined batch. `--legacy-full-history` selects the original writer for timing or regression work. The two switches are mutually exclusive. The legacy benchmark uses the same Release executable and start checkpoint as the speed arm.

## Result on the local 20-worker machine

| Metric, 32,000 new iterations | Full recording | Incremental recording |
| --- | ---: | ---: |
| Training including history | 68.36 s | 10.37 s |
| Iterations per training second | 468.11 | 3,086.55 |
| Preflop capture and archive during training | 63.33 s | 5.36 s |
| Complete process including restore and save | 241.58 s | 175.35 s |
| Peak process working set | 14.91 GiB | 15.09 GiB |
| Newly written history segments | 768,369,700 bytes | 768,407,166 bytes |

All 32 shadow frame comparisons passed, covering 326,769,331 nonuniform records across the frames. The separate recovery process resumed the speed checkpoint at 1,432,000 and verified all 10,291,116 nonuniform rows after another 1,000 iterations. The normal inference executable also loaded the 1,400 legacy and 32 new frames and answered three legal preflop queries. Timings and receipts are in `measured/`. Large private test checkpoints were discarded after these checks. The original checkpoint and models are retained.
