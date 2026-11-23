param(
    [Parameter(Mandatory=$true)][ValidateSet('prepare','bridge','infer','references','locked','analyze','features','math-audit','training-audit')][string]$Phase,
    [string]$Budget = 'experiments/action-value-oracle-v1/resource-budget.json',
    [string]$OutputRoot,
    [string]$Python = 'C:/Users/Administrator/.codex/outputs/eightzoom-neural-runtime/Scripts/python.exe'
)
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent $PSScriptRoot
$budgetPath=if ([IO.Path]::IsPathRooted($Budget)) {$Budget} else {Join-Path $repo $Budget}
$limits=Get-Content -LiteralPath $budgetPath -Raw -Encoding UTF8 | ConvertFrom-Json
$deadline=[DateTimeOffset]$limits.deadline_utc
$start=[DateTimeOffset]$limits.started_utc
if (($deadline-$start).TotalSeconds -gt 7200 -or $deadline -le $start -or [DateTimeOffset]::UtcNow -lt $start -or [DateTimeOffset]::UtcNow -ge $deadline) {throw 'Inactive or oversized budget; never extended automatically'}
$folder=if ($OutputRoot) {if ([IO.Path]::IsPathRooted($OutputRoot)) {[IO.Path]::GetFullPath($OutputRoot)} else {[IO.Path]::GetFullPath((Join-Path $repo $OutputRoot))}} else {Join-Path $repo 'experiments/generated/action-value-oracle-v1'}
New-Item -ItemType Directory -Force -Path $folder | Out-Null
$stdout=Join-Path $folder "wrapper-$Phase.stdout.txt"
$stderr=Join-Path $folder "wrapper-$Phase.stderr.txt"
if ((Test-Path -LiteralPath $stdout) -or (Test-Path -LiteralPath $stderr)) {throw 'Phase logs already exist; inspect evidence instead of rerunning automatically'}
$arguments=@('-u','-m','verification.action_oracle.experiment',$Phase,'--budget',('"'+$budgetPath+'"'))
if ($OutputRoot) {$arguments+=@('--output-root',('"'+$folder+'"'))}
$process=Start-Process -FilePath $Python -ArgumentList $arguments -WorkingDirectory $repo -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
while (-not $process.WaitForExit(1000)) {
    if ([DateTimeOffset]::UtcNow -ge $deadline) {
        & taskkill.exe /PID $process.Id /T /F | Out-Null
        throw 'Global deadline reached: diagnostic process tree terminated, no retry'
    }
}
$process.Refresh()
if ($process.ExitCode -ne 0) {throw "Phase $Phase failed ($($process.ExitCode)); inspect $stderr"}
Write-Output "Completed $Phase within the fixed global deadline; logs: $stdout"
