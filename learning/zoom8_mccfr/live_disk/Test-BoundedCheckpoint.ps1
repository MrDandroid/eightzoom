param(
    [Parameter(Mandatory)][string]$Checkpoint,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [Parameter(Mandatory)][string]$ReleaseDirectory,
    [Parameter(Mandatory)][string]$Python,
    [switch]$UseVerifiedImport
)
$ErrorActionPreference = 'Stop'
$origin = (Resolve-Path -LiteralPath $Checkpoint).Path
$targetDir = [IO.Path]::GetFullPath($OutputDirectory)
$release = (Resolve-Path -LiteralPath $ReleaseDirectory).Path
$guard = Join-Path $PSScriptRoot 'measure_bounded_checkpoint.py'
$tools = Join-Path $release 'examples'
$converter = Join-Path $tools 'v7_bounded_checkpoint.exe'
$comparison = Join-Path $tools 'v7_compare_compact_save.exe'
$run = Join-Path $targetDir 'audit-run'
$state = Join-Path $targetDir 'state'
$name = Split-Path $origin -Leaf
$generated = Join-Path $run $name
$reference = Join-Path $targetDir 'reference-check'
$reopened = Join-Path $targetDir 'reopened'
$parentRun = Split-Path $origin -Parent
if ($targetDir.StartsWith($parentRun + '\', [StringComparison]::OrdinalIgnoreCase) -or
    $targetDir -eq $parentRun) { throw 'An independent output directory is required.' }
foreach ($exe in @($converter,$comparison,(Join-Path $tools 'v7_compact_lookups.exe'),(Join-Path $release 'zoom8_mccfr.exe'))) {
    if (!(Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Missing Release executable: $exe" }
}
function Measure-Task([string]$Label, [int]$Cap, [string[]]$CommandLine) {
    $result = Join-Path $targetDir ($Label + '.json')
    & $Python -E -s -B -X utf8 $guard --cwd $targetDir --out $result --private-mib $Cap -- @CommandLine
    if ($LASTEXITCODE -ne 0) { throw "Stopped in $Label. See $result" }
}
if ($UseVerifiedImport) {
    $receipt = Get-Content -LiteralPath (Join-Path $targetDir 'import.json') -Raw | ConvertFrom-Json
    $manifest = Get-Content -LiteralPath (Join-Path $state 'state.json') -Raw | ConvertFrom-Json
    $original = Get-Content -LiteralPath (Join-Path $origin 'complete.json') -Raw | ConvertFrom-Json
    if (!$receipt.passed -or $manifest.source_marker.checkpoint_sha256 -ne $original.checkpoint_sha256) {
        throw 'The prior import does not match this checkpoint.'
    }
} else {
    if (Test-Path -LiteralPath $targetDir) { throw 'Choose a fresh output directory.' }
    New-Item -ItemType Directory -Path $targetDir,$run | Out-Null
    Copy-Item -LiteralPath (Join-Path $parentRun 'config.json'),(Join-Path $parentRun 'disk-origin.json') -Destination $run
    Measure-Task 'import' 512 @($converter,'import',$origin,$state)
}
$horizon = (Get-Content -LiteralPath (Join-Path $run 'disk-origin.json') -Raw | ConvertFrom-Json).target
Measure-Task 'save' 128 @($converter,'save',$state,$generated)
Measure-Task 'lookups' 128 @((Join-Path $tools 'v7_compact_lookups.exe'),$origin,(Join-Path $state 'index'))
Measure-Task 'reference' 512 @($comparison,'reference',$origin,$reference)
Measure-Task 'comparison' 128 @($comparison,'compare',$origin,$generated,$reference)
Measure-Task 'native' 512 @((Join-Path $release 'zoom8_mccfr.exe'),'verify-v7-disk-run',$run,[string]$horizon)
Measure-Task 'restore' 512 @($converter,'import',$generated,$reopened)
$one = Get-Content -LiteralPath (Join-Path $state 'state.json') -Raw | ConvertFrom-Json
$two = Get-Content -LiteralPath (Join-Path $reopened 'state.json') -Raw | ConvertFrom-Json
foreach ($f in 'directory.bin','records.bin','complete.bin') {
    if ($one.index_sha256.$f -ne $two.index_sha256.$f) { throw "Reopened index differs: $f" }
}
if ($one.arena_sha256 -ne $two.arena_sha256) { throw 'Reopened counter values differ.' }
if ($one.source_marker.infosets -ne $two.source_marker.infosets -or
    $one.source_marker.slots -ne $two.source_marker.slots) { throw 'Reopened state dimensions differ.' }
Write-Output 'Finished full checkpoint audit with zero training iterations.'
