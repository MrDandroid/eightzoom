param(
    [string]$Repo = 'E:/eightzoom/worktrees/v7-full-betting-history',
    [string]$Output = (Join-Path $PSScriptRoot ("attribution-reproduced-{0}.json" -f (Get-Date -Format 'yyyyMMdd-HHmmssfff')))
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) { throw "Choose a new output filename: $Output" }
$project = Join-Path $Repo 'learning/zoom8_mccfr'
$build = 'E:/eightzoom/build/v7-full-history'
$manifest = Join-Path $project 'Cargo.toml'
$config = 'E:/eightzoom/outputs/v7-capacity-seed11-local-v1/profiles/v7-11.json'
$checkpoint = 'E:/eightzoom/outputs/v7-capacity-seed11-local-v1/jobs/v7-11/run-100000000/checkpoint-760237'
cargo build --manifest-path $manifest --offline --locked --release --example v7_postflop_alias_probe --target-dir $build
if ($LASTEXITCODE -ne 0) { throw 'Diagnostic example did not compile' }
& (Join-Path $build 'release/examples/v7_postflop_alias_probe.exe') $config $checkpoint $Output 100000
if ($LASTEXITCODE -ne 0) { throw 'Archive intersection failed' }
$baseline = Join-Path $PSScriptRoot 'attribution.json'
if ((Get-FileHash -LiteralPath $baseline).Hash -ne (Get-FileHash -LiteralPath $Output).Hash) {
    throw 'Output differs from the saved attribution'
}
Get-FileHash -LiteralPath $Output
