param([string]$OutputRoot = 'E:/eightzoom/outputs/zoom8-capacity1m-v1-reproduction')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath 'E:/eightzoom/worktrees/universal-zoom8'
# Carries all original quotas and the original 2026-11-26 17:00 deadline.
# Previous pilot artifacts also count. A new run may therefore be refused by
# resource admission; this script never enlarges budgets or starts training.
$env:ZOOM8_CORRECTED_GROWTH_ROOT = $OutputRoot
& 'E:/eightzoom/outputs/eightzoom-neural-runtime/Scripts/python.exe' -X utf8 -u -m verification.zoom8_selfplay.capacity1m run
if ($LASTEXITCODE -ne 0) { throw 'Capacity pilot stopped; inspect the preserved resource receipts.' }
& 'E:/eightzoom/outputs/eightzoom-neural-runtime/Scripts/python.exe' -X utf8 -m verification.zoom8_selfplay.capacity1m_report
if ($LASTEXITCODE -ne 0) { throw 'Capacity report reconciliation failed.' }
