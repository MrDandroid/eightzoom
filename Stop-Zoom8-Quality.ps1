param([string]$Store)
$ErrorActionPreference = 'Stop'
$taskData = if ($Store) { [IO.Path]::GetFullPath($Store) } else { Join-Path $env:LOCALAPPDATA 'eightzoom/practice-quality-v1' }
$taskRecord = Join-Path $taskData 'server.json'
if (-not (Test-Path -LiteralPath $taskRecord)) { Write-Host 'No quality practice server is recorded.'; exit 0 }
$taskSaved = Get-Content -Raw -LiteralPath $taskRecord | ConvertFrom-Json
$taskExpected = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot 'pluribus-practice-quality-v1.exe'))
if (-not [string]::Equals([string]$taskSaved.binary,$taskExpected,[StringComparison]::OrdinalIgnoreCase)) { throw 'The recorded server belongs to a different application folder.' }
$taskProcess = Get-Process -Id $taskSaved.pid -ErrorAction SilentlyContinue
if ($null -ne $taskProcess -and [string]::Equals($taskProcess.Path,$taskExpected,[StringComparison]::OrdinalIgnoreCase)) {
    Stop-Process -Id $taskProcess.Id
    Write-Host 'Quality practice stopped. Saved hands will recover on restart.'
} else { Write-Host 'The server is already stopped.' }
