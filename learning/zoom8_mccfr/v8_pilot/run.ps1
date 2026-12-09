# Run from this checkout with its pinned, Windows-compatible upstream sources present.
param(
  [Parameter(Mandatory=$true)][string]$OutputDirectory,
  [string]$Config='E:/eightzoom/outputs/v7-disk-live-seed11/run/config.json',
  [string]$FrozenState='E:/eightzoom/outputs/v7-bounded-storage-seed11-2571670-v1/state',
  [string]$Python='E:/eightzoom/outputs/eightzoom-neural-runtime/Scripts/python.exe'
)
$ErrorActionPreference='Stop'
if (Test-Path -LiteralPath $OutputDirectory) { throw 'Choose a fresh output path.' }
$Out=(New-Item -ItemType Directory -Path $OutputDirectory).FullName
$Buckets=(Get-Content -LiteralPath $Config -Raw | ConvertFrom-Json).buckets
$env:CARGO_TARGET_DIR='E:/eightzoom/build/v8-generalization'
$env:CARGO_PROFILE_RELEASE_LTO='false'
$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS='8'
$env:RAYON_NUM_THREADS='10'
$Binary=Join-Path $env:CARGO_TARGET_DIR 'release/v8_pilot.exe'
function Invoke-PilotStep {
  param([string]$Program, [string[]]$Arguments, [string]$Log)
  & $Program @Arguments 2>&1 | Tee-Object -FilePath (Join-Path $Out $Log)
  if ($LASTEXITCODE -ne 0) { throw "Pilot step failed. See $Log" }
}
Push-Location (Join-Path $PSScriptRoot '..')
try {
  $digests=@{
    'index/records.bin'='2ecf13dc7d9212433ea441f9fcb698bf68d9419bc70a195c51761bec1f8ee19d'
    'arena.i32'='56c2ee16d4b1465c311d9f6f52d7ff172c0912253460806d1c7fa805e4528f11'
    'v7-street-stats.bin'='d1c23beae6331f83e0357fd03026606966eb540211a5f869ebc9d9c3d794eb86'
  }
  foreach ($item in $digests.GetEnumerator()) {
    if ((Get-FileHash -LiteralPath (Join-Path $FrozenState $item.Key)).Hash -ne $item.Value) {
      throw 'Frozen generation digest mismatch'
    }
  }
  Invoke-PilotStep cargo @('test','--release','--offline','--locked','--lib','--bin','v8_pilot') 'test.log'
  Invoke-PilotStep cargo @('build','--release','--offline','--locked','--bin','v8_pilot') 'build.log'
  Invoke-PilotStep $Python @('-B','v8_pilot/score_league.py','--self-test') 'self-test.log'
  Invoke-PilotStep $Binary @('collect',$Config,$FrozenState,$Buckets,$Out) 'collect.log'
  Invoke-PilotStep $Python @('-B','v8_pilot/fit.py',$Out) 'fit.log'
  Invoke-PilotStep $Binary @('league',$Config,$FrozenState,$Buckets,$Out) 'league.log'
  Invoke-PilotStep $Python @('-B','v8_pilot/score_league.py',$Out,'--expected-clusters','16384') 'score.log'
  Invoke-PilotStep $Python @('-B','v8_pilot/crosscheck.py',$Out) 'crosscheck.log'
  Invoke-PilotStep $Python @('-B','v8_pilot/decide.py',$Out) 'decide.log'
} finally {
  Pop-Location
}
