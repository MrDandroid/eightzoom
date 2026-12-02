# Live Self-Play Training and Progress

**Goal:** Actually resume native8max200BB1/2/4,rake5%cap10BB self-play from the frozen1M checkpoint, with visible honest progress and safe stopping. User explicitly requested formal training, not resource calibration.

**Scope:** Preserve frozen models and legacy command behavior. Reuse native MCCFR and own-reach average code. Continue with verified1worker; do not silently enable unvalidated20worker training. No fees, servers or model downloads.

**Resource interpretation:** User removed the earlier time limit. The latest instruction permits available disk use and expansion warnings; retain at least80GiB free, never delete old files. Existing14GiB owned-process RSS and4GiB system available floor still apply. No claim that physical disk replaces RAM. Current table can only support limited further growth; stop and save before its75%arena watermark rather than promise indefinite training.

**Implementation:** Add explicitly opt-in `--live-stop FILE` to the existing train_growth binary. Legacy targets/options stay frozen. Live mode permits longer continuation, reports loading stages, checks STOP after complete1000iteration batches, and saves the actual completed boundary on voluntary stop or proactive capacity stop. Existing hard guards preserve the last immutable checkpoint if exceeded. Keep supplied live RNG/update/snapshot algorithm unchanged.

**Controller:** New read-only source clone in an exclusive E/output directory; verify source metadata/rules and native checksums. Capture native logs, atomically publish status including cumulative/additional iterations, resource metrics, last saved checkpoint and stages. Monitor own PID tree only. Graceful STOP through native sentinel; hard limits terminate only the owned process tree. New live outcomes are training artifacts, not promotion evidence. Single-run controller lock prevents duplicate jobs.

**UI:** Add distinct Start formal continuation button to existing tool; open progress window and poll actual status. Keep estimation separate. Progress shows no fictional overall percentage or invented ETA for an open-ended run. Stop asks the trainer to save, does not delete. Closing the progress window does not kill training; reconnect via current-run pointer.

## Steps

- [x] Native opt-in behavior and focused tests; default legacy admission remains unchanged.
- [x] Controller + state/guard/progress tests before implementation.
- [x] Native Release build and regression suites; bounded actual trainer smoke for live save/resume.
- [x] Connect progress UI; verify native task stages in the actual window.
- [x] Review resource/lineage behavior, launch real1M continuation and observe truthful loading/resource progress.

No strategy-quality acceptance gates are relaxed. Training progress alone is not stronger-play evidence.

## Executed evidence

- Release build succeeded. Relevant Rust suites125 passed; Python suites83 passed. Existing unused-code compiler warnings remain.
- Native integration smoke at `E:/eightzoom/outputs/zoom8-live-smoke-1796208735733114200/result.json`: actual production8player trainer completed1000 iterations, voluntary STOP saved a partial-target checkpoint, stopped resume preserved the raw checksum, then resumed to2000. This is a new bounded startup check, not the formal model or a playing-strength result.
- Independent review found two P2 defects: parent/lock-owner race publishing CURRENT, and terminal UI elapsed/waiting messages continuing as if active. Parent publication removed; only lock owner publishes. Regression verifies launch cannot clobber an existing pointer. Terminal display freezes elapsed at its final timestamp and suppresses active-stop wording; dedicated regression passed.
- Real formal continuation started at `E:/eightzoom/outputs/zoom8-live-training-1796209019092192700`, seed11,one worker, base1M. Controller PID24012,native PID2600 at observation. Stage progressed through input checking, raw model loading, average restoration and history restoration. CPU time and monitor timestamps increased; no newly completed training iterations were claimed during loading.
- Source manifest checksum still matched the recorded freeze during the live run. Frozen originals remain untouched. Root `run-config.json` records source and executable SHA256 plus relevant source hashes; status/logs track live progress. No fees or server use.
- Current-run pointer: `E:/eightzoom/outputs/zoom8-live-training-control/current.json`. `Start-Training.cmd` attaches to an active run and does not duplicate native training; on a later restart it selects the last durably saved live manifest.

## Known operational limits

Only the verified single-worker configuration is admitted. The table allocation remains2^29 slots. Live mode saves at75%arena occupancy, before the inherited80%hard guard, or after50knew iterations, and resumes periodic checkpoints automatically. Capacity/memory/user stops are terminal and visible. Resource hard stops retain the last durable checkpoint; uncommitted updates can be lost. No claim of unlimited training,20worker correctness, full-growth memory bound, independent payoff improvement, or human strength.

## Thread-selection correction (supersedes single-worker-only UI wiring)

User explicitly selected0/all20 and rejected the formal button's fixed1worker behavior. Old job was gracefully stopped and saved1,015,000 iterations. Live mode now accepts `--threads`;0/-1 resolve to host parallelism, while legacy commands still require1. UI passes the selected value. Worker count is emitted from inside the real Rayon pool, checked against the request by the controller, displayed separately from the request, and recorded in live manifests/session metadata. New checkpoints can mix historical1worker learning with a documented20worker continuation; parallel scheduling is not bitwise reproducible.

Before implementation, tests reproduced missing native resolution, missing actual-worker verification and GUI not forwarding0. Added20thread atomic-add exact-count and bounded shared-trainer invariants across3seeds. An initial river-visit assertion was invalid for40random short-stack iterations, where every hand may end before a river decision; replaced with guaranteed root visitation. No poker/update algorithm changed. Full relevant Rust128/Python86 tests passed; Release built. Independent focused review found no actionable issues in current thread forwarding/source/guard behavior.

Actual20worker native smoke: `E:/eightzoom/outputs/zoom8-live20-smoke-1796209926350829400/result.json`: native pool reported20, completed1000, saved on STOP, resumed2000; original raw checksum unchanged. This remains a bounded engineering check, not playing-strength evidence.

New actual run: `E:/eightzoom/outputs/zoom8-live-training-1796210073905874400`, started from durably saved1,015,000. Observed requested20, native-confirmed20, workers_verified=true; entered self-play and completed1,017,000 at observation. Existing14GiB aggregate charge,4GiB available-RAM and80GiB free-disk protections preserved. Multi-thread long-run correctness/performance remains empirically bounded by these checks; no convergence or strength claims.
