param([ValidateRange(1024,65525)][int]$Port = 8765, [switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$taskRoot = [IO.Path]::GetFullPath($PSScriptRoot)
$taskBinary = Join-Path $taskRoot 'pluribus-web.exe'
$logRoot = Join-Path $env:LOCALAPPDATA 'eightzoom/practice'
New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
if (-not (Test-Path -LiteralPath $taskBinary)) { throw "Missing Windows program: $taskBinary" }
if (-not (Test-Path -LiteralPath (Join-Path $taskRoot 'web/dist/index.html'))) { throw 'Missing web/dist. Restore the complete application folder.' }

function Get-Practice([int]$TestPort) {
    try {
        $value = Invoke-RestMethod -Uri "http://127.0.0.1:$TestPort/api/state" -TimeoutSec 2
        if ($value.seats.Count -eq 8 -and $null -ne $value.hand_id -and $null -ne $value.stats -and $value.hero_seat -eq 0 -and $null -ne $value.config.stack_mode) { return $value }
    } catch { }
    return $null
}
$chosenPort = $null
foreach ($attempt in $Port..($Port + 9)) {
    $existing = Get-Practice $attempt
    if ($null -ne $existing) {
        $url = "http://127.0.0.1:$attempt/"
        if (-not $NoBrowser) { Start-Process $url }
        Write-Host "eightzoom is ready: $url"
        exit 0
    }
    $probe = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,$attempt)
    try { $probe.Start(); $chosenPort = $attempt; break } catch { } finally { $probe.Stop() }
}
if ($null -eq $chosenPort) { throw 'No free local port was found. Close an existing practice window or choose another port.' }
$stdout = Join-Path $logRoot "server-$chosenPort.log"
$stderr = Join-Path $logRoot "server-$chosenPort.error.log"
$process = Start-Process -FilePath $taskBinary -WorkingDirectory $taskRoot -ArgumentList @('zoom8-fit','--anchor','zoom8-mix-trained.nrm','web','--assets','web/dist','--port',"$chosenPort") -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
@{pid=$process.Id;binary=$taskBinary;port=$chosenPort;started_utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $logRoot 'server.json')
$ready = $false
for ($attempt = 0; $attempt -lt 80; $attempt++) {
    if ($null -ne (Get-Practice $chosenPort)) { $ready = $true; break }
    $process.Refresh()
    if ($process.HasExited) { break }
    Start-Sleep -Milliseconds 200
}
if (-not $ready) { throw "Practice did not start. See $stderr" }
$url = "http://127.0.0.1:$chosenPort/"
if (-not $NoBrowser) { Start-Process $url }
Write-Host "eightzoom is ready: $url"
Write-Host 'Use Stop-Zoom8-Web.cmd to stop the local practice server.'
