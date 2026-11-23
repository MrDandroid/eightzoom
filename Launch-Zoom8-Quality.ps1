param([ValidateRange(1024,65525)][int]$Port = 8766, [switch]$NoBrowser, [string]$Store, [string]$ImportLegacy)
$ErrorActionPreference = 'Stop'
$taskRoot = [IO.Path]::GetFullPath($PSScriptRoot)
$taskBinary = Join-Path $taskRoot 'pluribus-practice-quality-v1.exe'
$taskData = if ($Store) { [IO.Path]::GetFullPath($Store) } else { Join-Path $env:LOCALAPPDATA 'eightzoom/practice-quality-v1' }
New-Item -ItemType Directory -Force -Path $taskData | Out-Null
if (-not (Test-Path -LiteralPath $taskBinary)) { throw "Missing Windows program: $taskBinary" }
if (-not (Test-Path -LiteralPath (Join-Path $taskRoot 'web/dist/index.html'))) { throw 'Missing web/dist. Restore the complete application folder.' }
function Get-QualityPractice([int]$TestPort) {
    try {
        $value = Invoke-RestMethod -Uri "http://127.0.0.1:$TestPort/api/state" -TimeoutSec 3
        if ($value.persistence.durable -and $value.opponent_version -eq 'parameterized-practice-v1' -and $value.seats.Count -eq 8) { return $value }
    } catch { }
    return $null
}
$taskRecord = Join-Path $taskData 'server.json'
if (Test-Path -LiteralPath $taskRecord) {
    $taskSaved = Get-Content -Raw -LiteralPath $taskRecord | ConvertFrom-Json
    $taskExisting = Get-Process -Id $taskSaved.pid -ErrorAction SilentlyContinue
    if ($null -ne $taskExisting -and [string]::Equals($taskExisting.Path,$taskBinary,[StringComparison]::OrdinalIgnoreCase) -and $null -ne (Get-QualityPractice $taskSaved.port)) {
        $taskUrl = "http://127.0.0.1:$($taskSaved.port)/"
        if (-not $NoBrowser) { Start-Process $taskUrl }
        Write-Host "eightzoom quality practice is ready: $taskUrl"
        exit 0
    }
}
$taskChosenPort = $null
foreach ($attempt in $Port..($Port + 9)) {
    $taskProbe = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,$attempt)
    try { $taskProbe.Start(); $taskChosenPort = $attempt; break } catch { } finally { $taskProbe.Stop() }
}
if ($null -eq $taskChosenPort) { throw 'No free local port was found.' }
$taskArguments = @('zoom8-fit','--anchor','zoom8-mix-trained.nrm','web','--assets','web/dist','--port',"$taskChosenPort",'--store',('"' + $taskData + '"'),'--quality-config','configs/practice-quality-v1.json')
$taskLegacy = Join-Path $taskRoot 'practice-legacy-history.json'
if ($ImportLegacy) { $taskLegacy = [IO.Path]::GetFullPath($ImportLegacy) }
if (Test-Path -LiteralPath $taskLegacy) { $taskArguments += @('--import-legacy',('"' + $taskLegacy + '"')) }
$taskProcess = Start-Process -FilePath $taskBinary -WorkingDirectory $taskRoot -ArgumentList $taskArguments -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $taskData 'server.log') -RedirectStandardError (Join-Path $taskData 'server.error.log')
@{pid=$taskProcess.Id;binary=$taskBinary;port=$taskChosenPort;started_utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json | Set-Content -Encoding UTF8 $taskRecord
$taskReady = $false
for ($attempt = 0; $attempt -lt 100; $attempt++) {
    if ($null -ne (Get-QualityPractice $taskChosenPort)) { $taskReady = $true; break }
    $taskProcess.Refresh()
    if ($taskProcess.HasExited) { break }
    Start-Sleep -Milliseconds 200
}
if (-not $taskReady) { throw "Practice did not start. See $(Join-Path $taskData 'server.error.log')" }
$taskUrl = "http://127.0.0.1:$taskChosenPort/"
if (-not $NoBrowser) { Start-Process $taskUrl }
Write-Host "eightzoom quality practice is ready: $taskUrl"
Write-Host "Durable records: $taskData"
