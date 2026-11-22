param(
    [string]$Output = '',
    [switch]$Build,
    [switch]$IndependentFinal
)
$ErrorActionPreference = 'Stop'
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
Set-Location -LiteralPath $repo
if (-not $Output) { $Output = Join-Path $repo ('experiments/generated/blueprint-reproduction-' + (Get-Date -Format 'yyyyMMdd-HHmmss')) }
$Output = [IO.Path]::GetFullPath($Output)
if (Test-Path -LiteralPath $Output) { throw "Use a new output directory: $Output" }
New-Item -ItemType Directory -Path $Output | Out-Null
$exe = Join-Path $repo 'pluribus-blueprint-v1.exe'
function Run-Binary([string[]]$Items) {
    & $exe @Items
    if ($LASTEXITCODE -ne 0) { throw "Program exited with $LASTEXITCODE" }
}
function Run-Python([string[]]$Items) {
    & py -3 @Items
    if ($LASTEXITCODE -ne 0) { throw "Python exited with $LASTEXITCODE" }
}
if ($Build) {
    & cargo test --release --locked --offline --manifest-path candidate/Cargo.toml --target-dir candidate/target
    if ($LASTEXITCODE -ne 0) { throw 'Release tests failed' }
    & cargo build --release --locked --offline --manifest-path candidate/Cargo.toml --target-dir candidate/target
    if ($LASTEXITCODE -ne 0) { throw 'Release build failed' }
    $exe = Join-Path $repo 'candidate/target/release/pluribus.exe'
}
Run-Binary @('zoom8-blueprint','profile','--output',"$Output/profile.json")
$profile = "$Output/profile.json"
$env:EIGHTZOOM_BLUEPRINT_REFERENCE_OUT = "$Output/reference-raw.json"
try {
    & cargo test --release --locked --offline --manifest-path candidate/Cargo.toml --target-dir candidate/target blueprint_reference_export -- --nocapture
    if ($LASTEXITCODE -ne 0) { throw 'Production-kernel reference export failed' }
} finally { Remove-Item Env:EIGHTZOOM_BLUEPRINT_REFERENCE_OUT -ErrorAction SilentlyContinue }
Run-Python @('verification/blueprint_reference.py',"$Output/reference-raw.json","$Output/reference.json")
Run-Binary @('zoom8-blueprint','train','--profile',$profile,'--seed','0','--traversals','1000','--checkpoint',"$Output/seed0-1000.chk",'--policy',"$Output/seed0-1000.policy",'--report',"$Output/seed0-1000.json")
Run-Binary @('zoom8-blueprint','train','--profile',$profile,'--resume',"$Output/seed0-1000.chk",'--traversals','9000','--checkpoint',"$Output/seed0-10000.chk",'--policy',"$Output/seed0-10000.policy",'--report',"$Output/seed0-10000.json")
foreach ($seed in 1,2) {
    Run-Binary @('zoom8-blueprint','train','--profile',$profile,'--seed',"$seed",'--traversals','10000','--checkpoint',"$Output/seed$seed-10000.chk",'--policy',"$Output/seed$seed-10000.policy",'--report',"$Output/seed$seed-10000.json")
}
foreach ($seed in 0,1,2) {
    Run-Binary @('zoom8-blueprint','inspect','--model',"$Output/seed$seed-10000.chk",'--profile',$profile) | Set-Content -Encoding UTF8 "$Output/seed$seed-10000-inspect.json"
}
Run-Binary @('zoom8-blueprint','inspect','--model',"$Output/seed0-1000.chk",'--profile',$profile) | Set-Content -Encoding UTF8 "$Output/seed0-1000-inspect.json"
Run-Binary @('zoom8-blueprint','compare','--profile',$profile,'--left',"$Output/seed0-1000.policy",'--right',"$Output/seed0-10000.policy",'--output',"$Output/policy-drift.json")
$models = (0,1,2 | ForEach-Object { "$Output/seed$_-10000.policy" })
$models = (@("$Output/seed0-1000.policy") + $models) -join ','
Run-Binary @('zoom8-fit','--anchor','zoom8-mix-trained.nrm','fast','blueprint-eval','--phase','dev','--models',$models,'--output',"$Output/dev-10000.json")
Run-Binary @('zoom8-fit','--anchor','zoom8-mix-trained.nrm','fast','blueprint-eval','--phase','dev','--on-menu-opponents','--models',$models,'--output',"$Output/on-menu-diagnostic.json")
Run-Binary @('zoom8-blueprint','decide','--profile',$profile,'--model',"$Output/seed0-10000.policy",'--state','experiments/fixtures/blueprint-v1-public-state.json','--seed','17') | Set-Content -Encoding UTF8 "$Output/public-decision.json"
Run-Binary @('zoom8-blueprint','play','--profile',$profile,'--model',"$Output/seed0-10000.policy",'--hands','16','--seed','17') | Set-Content -Encoding UTF8 "$Output/selfplay-smoke.json"
if ($IndependentFinal) {
    # Repeat the archived experiment, never use a repeated holdout to retune it.
    $freeze = Get-Content -Raw experiments/reports/blueprint-v1/final-freeze.json | ConvertFrom-Json
    $dev = Get-Content -Raw "$Output/dev-10000.json" | ConvertFrom-Json
    $freeze.checkpoints = $dev.inputs.checkpoints
    $freeze.executable_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $exe).Hash.ToLowerInvariant()
    $freeze | ConvertTo-Json -Depth 100 | Set-Content -Encoding UTF8 "$Output/final-freeze.json"
    Run-Binary @('zoom8-fit','--anchor','zoom8-mix-trained.nrm','fast','blueprint-eval','--phase','final','--models',$models,'--output',"$Output/final.json")
    Run-Python @('verification/blueprint_audit.py',"$Output/final.json","$Output/final-freeze.json","$Output/independent-audit.json")
    Run-Python @('verification/blueprint_report.py',$Output,"$Output/final-freeze.json","$Output/final-report.json")
}
Write-Host "Artifacts: $Output"
Write-Host 'The frozen experiment failed poker-strength admission. Teacher remains the practice default.'
