param(
    [ValidateSet('dev', 'freeze', 'final', 'diagnostic')][string]$Phase = 'dev',
    [Parameter(Mandatory = $true)][string[]]$Models,
    [Parameter(Mandatory = $true)][string]$Output,
    [Parameter(Mandatory = $true)][string]$Anchor,
    [string[]]$PoolModels = @(),
    [string]$Criteria,
    [string]$Freeze,
    [int]$MaxSeconds = 3600,
    [int]$DiagnosticDeals = 12,
    [ValidateRange(0,768)][int]$Deals = 0,
    [switch]$BestResponse,
    [ValidateSet('none','cards','history','cards-postflop','history-postflop')][string]$Ablation = 'none',
    [string]$ProbesOutput,
    [int]$ProbeLimit = 2048,
    [string]$Binary = 'candidate/target/release/pluribus.exe'
)
$ErrorActionPreference = 'Stop'
if ($MaxSeconds -lt 1 -or $MaxSeconds -gt 259200) { throw 'Evaluation cap must be within the total 72-hour project budget.' }
if (Test-Path -LiteralPath $Output) { throw "Output already exists: $Output" }
$evalPhase = if ($Phase -in @('freeze','final')) { 'final' } else { 'dev' }
$cli = @('zoom8-fit','--anchor',$Anchor,'fast','neural-eval','--models',($Models -join ','),'--output',$Output,'--phase',$evalPhase,'--max-seconds',"$MaxSeconds")
if ($PoolModels.Count) { $cli += @('--pool-models',($PoolModels -join ',')) }
if ($Criteria) { $cli += @('--criteria',$Criteria) }
if ($Phase -eq 'freeze') { $cli += '--freeze-only' }
if ($Phase -eq 'final') {
    if (-not $Freeze -or -not $Criteria) { throw 'Final requires the previously frozen design and its predeclared criteria.' }
    $cli += @('--freeze',$Freeze)
}
if ($Deals -gt 0) { $cli += @('--deals',"$Deals") }
elseif ($Phase -eq 'diagnostic') { $cli += @('--deals',"$DiagnosticDeals") }
if ($BestResponse) { $cli += '--best-response' }
$cli += @('--ablation',$Ablation)
if ($ProbesOutput) { $cli += @('--probes-output',$ProbesOutput,'--probe-limit',"$ProbeLimit") }
& $Binary @cli
if ($LASTEXITCODE -ne 0) { throw "Evaluator exited with code $LASTEXITCODE" }
