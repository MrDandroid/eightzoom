param([string]$Output='experiments/practice-quality-v1/reproduction')
$ErrorActionPreference='Stop'
Set-Location (Join-Path $PSScriptRoot '../..')
if (Test-Path -LiteralPath $Output) { throw 'Output must be new to preserve raw evidence' }
New-Item -ItemType Directory -Path $Output | Out-Null
cargo build --release --locked --manifest-path candidate/Cargo.toml
if ($LASTEXITCODE -ne 0) { throw 'Release build failed' }
Copy-Item -LiteralPath candidate/target/release/pluribus.exe -Destination "$Output/evaluation.exe"
$files=@('candidate/src/zoom8fit_quality.rs','candidate/src/zoom8fit_quality_bench.rs','zoom8-mix-trained.nrm','models/zoom8-fit-v1.nrf','models/zoom8-fast-v1-r3.nrf','models/zoom8-public-range-v1.json','models/adaptive-v1.json','experiments/practice-quality-v1/development-protocol.json',"$Output/evaluation.exe")
$files | ForEach-Object { Get-FileHash -Algorithm SHA256 -LiteralPath $_ } | ConvertTo-Json | Set-Content -LiteralPath "$Output/manifest.json"
& "$Output/evaluation.exe" zoom8-fit --anchor zoom8-mix-trained.nrm fast quality-bench --deals-per-cell 2 --seconds 600 --output "$Output/development-raw.json" 2> "$Output/development-stderr.txt"
if ($LASTEXITCODE -ne 0) { throw 'Development evaluation failed; preserve stderr' }
python experiments/practice-quality-v1/summarize.py "$Output/development-raw.json" experiments/practice-quality-v1/development-protocol.json "$Output/development-summary.json"
if ($LASTEXITCODE -ne 0) { throw 'Summary failed' }

$qualityFinalConfig = Get-Content -LiteralPath experiments/practice-quality-v1/final-development-config.json -Raw | ConvertFrom-Json
& "$Output/evaluation.exe" zoom8-fit --anchor zoom8-mix-trained.nrm fast quality-bench --deals-per-cell 40 --seconds 330 --domain $qualityFinalConfig.domain_decimal --output "$Output/final-instrumented-development-raw.json" 2> "$Output/final-instrumented-development-stderr.txt"
if ($LASTEXITCODE -ne 0) { throw 'Final instrumented development failed' }
$qualityPilot = Get-Content -LiteralPath "$Output/development-raw.json" -Raw | ConvertFrom-Json
python experiments/practice-quality-v1/summarize.py "$Output/final-instrumented-development-raw.json" experiments/practice-quality-v1/development-protocol.json "$Output/final-instrumented-development-summary.json" $qualityPilot.throughput.wall_seconds
if ($LASTEXITCODE -ne 0) { throw 'Final instrumented summary failed' }
