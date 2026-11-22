param(
    [string]$Output = 'experiments/generated/public-range-reproduction'
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
if (Test-Path -LiteralPath $Output) { throw 'Choose a new output directory.' }
New-Item -ItemType Directory -Path $Output | Out-Null
function Assert-Command { if ($LASTEXITCODE -ne 0) { throw "Command exited with $LASTEXITCODE" } }
cargo build --release --locked --manifest-path candidate/Cargo.toml --target-dir candidate/target
Assert-Command
$exe = '.\candidate\target\release\pluribus.exe'
$common = @('zoom8-fit','--anchor','zoom8-mix-trained.nrm','fast','public-range')
& $exe @common config --output "$Output/config.json"
Assert-Command
& $exe @common train --config "$Output/config.json" --model "$Output/model.json" --output "$Output/training.json"
Assert-Command
& $exe @common bench --phase dev --model "$Output/model.json" --output "$Output/dev.json"
Assert-Command
py -3 verification/public_range_experiment.py freeze experiments/reports/public-range-v1-protocol.json "$Output/dev.json" verification/public_range_score.py "$Output/frozen.json"
Assert-Command
& $exe @common score --model "$Output/model.json" --rows "$Output/predictions.jsonl" --output "$Output/score-export.json"
Assert-Command
py -3 verification/public_range_score.py "$Output/predictions.jsonl" "$Output/scores.json" --export "$Output/score-export.json"
Assert-Command
py -3 verification/public_range_uniform.py "$Output/predictions.jsonl" "$Output/uniform-scores.json"
Assert-Command
& $exe @common trace --model "$Output/model.json" --profiles "$Output/profiles.json" --output "$Output/trace.json"
Assert-Command
$plan = Get-Content -LiteralPath "$Output/frozen.json" -Raw | ConvertFrom-Json
if (-not $plan.authorized) {
    py -3 verification/public_range_experiment.py score "$Output/frozen.json" "$Output/scores.json" "$Output/verdict.json"
    Assert-Command
}
Write-Output "Diagnostics written to $Output. Read the frozen size and accuracy evidence before any new independent evaluation."
