$ErrorActionPreference='Stop'
$crate='E:/eightzoom/worktrees/v7-full-betting-history/learning/zoom8_mccfr'
$diag='E:/eightzoom/outputs/v7-seed11-alias-audit-v1/value'
$checkpoint='E:/eightzoom/outputs/v7-capacity-seed11-local-v1/jobs/v7-11/run-100000000/checkpoint-760237/blueprint.bin'
$profile='E:/eightzoom/outputs/v7-capacity-seed11-local-v1/profiles/v7-11.json'
Set-Location -LiteralPath $crate
$example=Join-Path $crate 'examples/river_alias_value.rs'
if (!(Test-Path -LiteralPath $example)) { Copy-Item -LiteralPath (Join-Path $diag 'river_alias_value.rs') -Destination $example }
if ((Get-FileHash -LiteralPath $example).Hash -ne (Get-FileHash -LiteralPath (Join-Path $diag 'river_alias_value.rs')).Hash) {throw 'Independent example differs from the frozen copy.'}
cargo run --locked --offline --release --target-dir E:/eightzoom/build/v7-full-history --example river_alias_value -- $profile $checkpoint | Out-File -Encoding utf8 (Join-Path $diag 'river_pairs_reproduced.json')
if ($LASTEXITCODE -ne 0) {throw 'Read-only diagnostic failed'}
