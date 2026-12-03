# Zoom8 and Sharingan training throughput

The mature Zoom8 run starts from the frozen seed 11 checkpoint at 1,400,000 iterations. It profiles 32 batches of 1,000 with the production averaging schedule and 20 workers. The opt-in Cargo feature adds timers around the existing operations. The immutable source manifest hash is checked before and after the run. The input checkpoint, real buckets, native binaries and disk space must be available locally.

```powershell
cargo build --locked --offline --release --features batch-profile --manifest-path learning/zoom8_average_v2/Cargo.toml --target-dir experiments/generated/zoom8-throughput-attribution/build --bin train_growth
python -m verification.zoom8_selfplay.profile_mature_batches experiments/generated/zoom8-throughput-attribution/build/release/train_growth.exe experiments/generated/zoom8-throughput-attribution/repro-mature
python experiments/zoom8-throughput-attribution-v1/measure_sharingan.py --output experiments/generated/zoom8-throughput-attribution/repro-sharingan
```

`mature-batches.jsonl` contains the per-batch measurements. `mature.json` sums them and identifies the frozen input. The 68.64 seconds in the training stage include all 32 averaging boundaries. Loading and the final durable checkpoint are timed separately. Frame bytes are the logical serialized size before archive compression. `sharingan.json` records the six unmodified upstream trainer runs from early checkpoints at iteration 8,592. The 1,000 and 4,096 batch sizes are reported separately. Each rate divides newly completed iterations by the elapsed time for that batch.

The paired-core directory contains an independent early-stage control across both libraries, with three seeds, identical batch sizes and no averaging or checkpoints. Its README specifies all rules, starting conditions and timing boundaries.
