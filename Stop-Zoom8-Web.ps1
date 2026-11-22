$ErrorActionPreference = 'Stop'
$record = Join-Path $env:LOCALAPPDATA 'eightzoom/practice/server.json'
if (-not (Test-Path -LiteralPath $record)) { Write-Host 'No launcher-owned practice server is recorded.'; exit 0 }
$saved = Get-Content -Raw -LiteralPath $record | ConvertFrom-Json
$expectedBinary = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot 'pluribus-web.exe'))
if (-not [string]::Equals([string]$saved.binary,$expectedBinary,[StringComparison]::OrdinalIgnoreCase)) { throw 'The recorded server belongs to a different application folder.' }
$serverProcess = Get-Process -Id $saved.pid -ErrorAction SilentlyContinue
if ($null -ne $serverProcess -and [string]::Equals($serverProcess.Path,$expectedBinary,[StringComparison]::OrdinalIgnoreCase)) {
    Stop-Process -Id $serverProcess.Id
    Write-Host 'eightzoom practice server stopped.'
} else { Write-Host 'The practice server is already stopped.' }
