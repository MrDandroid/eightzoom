<#
.SYNOPSIS
Reproduce Neural Multiway V1 using an isolated Python 3.12 environment.
.DESCRIPTION
Run from any directory. Relative paths resolve against this repository. Training
uses the explicitly selected immutable budget context; expired original budgets
are never extended. Resume requires the exact pinned sampler SHA from the state.
.EXAMPLE
./scripts/neural-multiway-v1.ps1 -Action setup -BasePython312 C:/Python312/python.exe
.EXAMPLE
./scripts/neural-multiway-v1.ps1 -Action setup -BasePython312 C:/Python312/python.exe -NewBudgetContext experiments/generated/my-trial-budget.json -BudgetHours 24
.EXAMPLE
./scripts/neural-multiway-v1.ps1 -Action train -BudgetContext experiments/generated/my-trial-budget.json -TargetRoot experiments/generated/my-trial -Seed 11 -TargetSamples 100000
.EXAMPLE
./scripts/neural-multiway-v1.ps1 -Action resume -TargetRoot experiments/generated/my-trial -BudgetContext experiments/generated/my-trial-budget.json -Seed 11 -TargetSamples 1000000
.EXAMPLE
./scripts/neural-multiway-v1.ps1 -Action infer -Checkpoint experiments/generated/my-trial/seed11/policy-100003.json -Replay public-replay.json
.EXAMPLE
./scripts/neural-multiway-v1.ps1 -Action report -Output experiments/generated/my-trial/ledger.json -Plot experiments/generated/my-trial/curves.png -TargetRoot experiments/generated/my-trial
#>
param(
    [Parameter(Mandatory=$true)][ValidateSet('setup','train','resume','evaluate','infer','report')][string]$Action,
    [string]$Python312,
    [string]$BasePython312,
    [string]$TargetRoot = 'experiments/generated/neural-multiway-v1',
    [string]$BudgetContext = 'experiments/neural-multiway-v1/resource-budget.json',
    [string]$NewBudgetContext,
    [ValidateRange(0.01,72)][double]$BudgetHours = 72,
    [int]$Seed = 11,
    [ValidateRange(1,9223372036854775807)][long]$TargetSamples = 100000,
    [string]$ResumeState,
    [string]$SamplerExe = 'experiments/generated/neural-multiway-v1/training-sampler.exe',
    [string]$EvalExe = 'candidate/target/release/pluribus.exe',
    [string]$Config = 'configs/neural-multiway-v1.json',
    [string]$Profile = 'configs/neural-multiway-v1-profile.json',
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda',
    [int]$MaxSeconds = 3600,
    [ValidateRange(12,100000)][int]$DiagnosticDeals = 12,
    [ValidateRange(0,768)][int]$Deals = 0,
    [string[]]$Models = @(),
    [string]$Checkpoint,
    [string]$Replay,
    [string]$Observation,
    [string]$Anchor,
    [ValidateSet('dev','freeze','final','diagnostic')][string]$Phase = 'dev',
    [string]$Criteria,
    [string]$Freeze,
    [ValidateSet('none','cards','history','cards-postflop','history-postflop')][string]$Ablation = 'none',
    [string]$ProbesOutput,
    [string]$Output,
    [string]$Plot
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repoRoot
function RepoPath([string]$Path) {
    if ([System.IO.Path]::IsPathRooted($Path)) { return [System.IO.Path]::GetFullPath($Path) }
    return [System.IO.Path]::GetFullPath((Join-Path $repoRoot $Path))
}
function RunChecked([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code $LASTEXITCODE" }
}
if (-not $Python312) { $Python312 = Join-Path $repoRoot '.venv-neural312/Scripts/python.exe' }
$Python312 = RepoPath $Python312
$BudgetContext = RepoPath $BudgetContext
if ($NewBudgetContext -and $Action -ne 'setup') { throw 'Create new budget manifests explicitly with -Action setup; pass -BudgetContext when starting the trial.' }
if ($Action -eq 'setup') {
    if ($BasePython312) {
        RunChecked (RepoPath $BasePython312) @('-c','import sys; assert sys.version_info[:2] == (3,12), sys.version')
        if (-not (Test-Path -LiteralPath $Python312)) {
            $venvRoot = Split-Path -Parent (Split-Path -Parent $Python312)
            RunChecked (RepoPath $BasePython312) @('-m','venv',$venvRoot)
        }
    }
    if (-not (Test-Path -LiteralPath $Python312)) { throw 'Provide -BasePython312 pointing to Python 3.12 to create the isolated environment, or -Python312 pointing to an existing isolated environment.' }
    RunChecked $Python312 @('-c','import sys; assert sys.version_info[:2] == (3,12); assert sys.prefix != sys.base_prefix, "An isolated Python environment is required"')
    RunChecked $Python312 @('-m','pip','install','-r',(Join-Path $repoRoot 'requirements-neural-multiway-v1.txt'))
    if ($NewBudgetContext) {
        $newPath = RepoPath $NewBudgetContext
        if (Test-Path -LiteralPath $newPath) { throw 'New budget context already exists; it will not be extended or overwritten.' }
        $started = [DateTimeOffset]::UtcNow
        $context = @{version=1;started_utc=$started.ToString('o');deadline_utc=$started.AddHours($BudgetHours).ToString('o');maximum_wall_hours=$BudgetHours;purpose='Explicit new reproduction trial; separate from the original 2026-11-23 run';automatically_start_next_round=$false}
        [System.IO.Directory]::CreateDirectory((Split-Path -Parent $newPath)) | Out-Null
        [System.IO.File]::WriteAllText($newPath,($context | ConvertTo-Json -Depth 8)+[Environment]::NewLine)
        Write-Output "Created explicit reproduction budget: $newPath. Pass -BudgetContext with this path for the new trial."
    }
    exit 0
}
if ($Action -in @('train','resume','report')) {
    if (-not (Test-Path -LiteralPath $Python312)) { throw 'Missing isolated Python 3.12. Run setup or pass -Python312.' }
    RunChecked $Python312 @('-c','import sys; assert sys.version_info[:2] == (3,12); assert sys.prefix != sys.base_prefix, "An isolated Python environment is required"')
}
if ($Action -in @('train','resume','evaluate')) {
    $budget = Get-Content -Raw -LiteralPath $BudgetContext | ConvertFrom-Json
    $begin = [DateTimeOffset]::Parse($budget.started_utc)
    $deadline = [DateTimeOffset]::Parse($budget.deadline_utc)
    $now = [DateTimeOffset]::UtcNow
    if ($deadline -le $begin -or ($deadline-$begin).TotalHours -gt 72.001 -or $budget.maximum_wall_hours -gt 72) { throw 'Budget context must define a positive duration of at most 72 hours.' }
    if ($now -lt $begin -or $now -ge $deadline) { throw 'Selected budget is inactive or expired. Future reproduction requires an explicitly created new context; the original budget is never extended automatically.' }
    if ($MaxSeconds -lt 1 -or $MaxSeconds -gt 259200) { throw 'MaxSeconds must be between 1 and 259200.' }
}
if ($Action -in @('train','resume')) {
    $runRoot = Join-Path (RepoPath $TargetRoot) "seed$Seed"
    $sampler = RepoPath $SamplerExe
    if (-not (Test-Path -LiteralPath $sampler)) { throw 'Missing pinned sampler executable. Preserve the sampler used for the original generation; resume validates its SHA256 against the saved state.' }
    $cli = @('-m','neural_multiway.train','--exe',$sampler,'--seed',"$Seed",'--target-samples',"$TargetSamples",'--output',$runRoot,'--config',(RepoPath $Config),'--profile',(RepoPath $Profile),'--device',$Device,'--max-seconds',"$MaxSeconds",'--budget-context',$BudgetContext)
    if ($Action -eq 'resume') {
        if (-not $ResumeState) { $ResumeState = Join-Path $runRoot 'state-latest.pt' }
        $cli += @('--resume',(RepoPath $ResumeState))
    }
    RunChecked $Python312 $cli
    exit 0
}
if ($Action -eq 'evaluate') {
    if (-not $Models.Count -or -not $Anchor -or -not $Output) { throw 'Evaluate requires -Models, -Anchor and a new -Output.' }
    $parameters = @{Phase=$Phase;Models=$Models;Output=$Output;Anchor=$Anchor;MaxSeconds=$MaxSeconds;Binary=(RepoPath $EvalExe);Ablation=$Ablation;DiagnosticDeals=$DiagnosticDeals;Deals=$Deals}
    if ($Criteria) { $parameters.Criteria=$Criteria }
    if ($Freeze) { $parameters.Freeze=$Freeze }
    if ($ProbesOutput) { $parameters.ProbesOutput=$ProbesOutput }
    & (Join-Path $PSScriptRoot '../experiments/neural-multiway-v1/evaluate.ps1') @parameters
    exit 0
}
if ($Action -eq 'infer') {
    if (-not $Checkpoint -or ((-not $Replay) -eq (-not $Observation))) { throw 'Infer requires -Checkpoint and exactly one of -Observation (visible state) or -Replay (simulator deck/actions).' }
    $inferPython = if (Test-Path -LiteralPath $Python312) { $Python312 } else { 'python' }
    $inferArguments = @('-m','neural_multiway.decide','--exe',(RepoPath $EvalExe),'--checkpoint',(RepoPath $Checkpoint),'--seed',"$Seed")
    if ($Observation) { $inferArguments += @('--observation',(RepoPath $Observation)) }
    else { $inferArguments += @('--replay',(RepoPath $Replay)) }
    RunChecked $inferPython $inferArguments
    exit 0
}
if ($Action -eq 'report') {
    if (-not $Output -or -not $Plot) { throw 'Report requires new -Output JSON and -Plot PNG paths.' }
    RunChecked $Python312 @('-m','neural_multiway.report','--generated',(RepoPath $TargetRoot),'--budget-context',$BudgetContext,'--output',(RepoPath $Output),'--plot',(RepoPath $Plot))
}
