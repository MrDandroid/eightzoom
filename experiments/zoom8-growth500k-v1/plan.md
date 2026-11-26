# Authorized 17:00 continuation, 300k to 500k

Base 182d4291f8252744f398d1b0219a935360ad5a85. User explicitly extended
2026-11-26 local compute cutoff to 17:00 China, permitting early completion.
No API/cloud fee; retain14GiB RSS,4GiB available RAM,80GiB free E and20GiB
actual added disk usage, including the two earlier300k attempt roots.

1. Check lossless NTFS compression on a small new file. Never modify an old
checkpoint. Transparent compression changes storage allocation only; full
file SHA and native byte layout must be unchanged. Log logical and allocated
sizes separately, retaining the physical20GiB cap, not silently resetting it.
2. Separate branch/output root and approved17:00 budget. Preserve old13:00
budgets and source. Serial three one-worker seed jobs, starting from300k,
same2^28 allocator, same profile/algorithm/menu/averaging/sampling schedule.
Save500k, hash-check and compress only newly generated checkpoints before
admitting the next seed. Halt if actual space/time/memory cannot fit.
3. New development/final decks202611261801/1802. Compare200k,300k,500k on
the same new independent deal clusters. Primary gate remains proposed
500k minus200k (+25 practical point,95%lower>0,>=2positive seeds,
source/fold/tail vetoes unchanged). Report500k minus300k separately, including
   source/tail results; do not hide marginal regressions behind the primary gain.
   Combined PASS requires both primary PASS and marginal lowerCI>0 with at least
   two positive seeds and the same source/fold/tail gates. Marginal has no extra
   +25 point threshold; conclusive regression is FAIL, uncertainty INCONCLUSIVE.
4. Freeze final sample count before examining final returns, once per arm.
Independent raw-tick, lineage, resource/deadline/storage audit. Tests, one
fresh whole-branch review, report and commit. No automatic1M or practice rollout.

Ruling: retain the original 20GiB *physical disk* protection cumulatively and
explicitly record logical file bytes. The earlier helper conservatively counted
logical bytes. NTFS allocation accounting is necessary to retain all checkpoints
without exceeding actual disk limit; compression never changes model bytes.
Cost: Windows-specific disk accounting/compression must be verified, otherwise stop.

Review focus: only this campaign receives the approved deadline; monitors
cannot silently die; no resetting prior disk charge; compressed file bytes
must remain identical; no policy/algorithm change; all three seeds required;
primary200k and secondary300k contrasts use one observation per independent deal.
