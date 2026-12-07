$ErrorActionPreference='Stop'
$deps='E:/eightzoom/build/v7-full-history/release/deps'
function Lib([string]$name) {
    Get-ChildItem -Path (Join-Path $deps "lib$name-*.rlib") | Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName
}
$zoom=Lib zoom8_mccfr
$ring=Lib ring
$serde=Lib serde_json
Push-Location -LiteralPath $PSScriptRoot
try {
    rustc --edition=2021 -O -C lto=thin -C codegen-units=1 -C embed-bitcode=yes root_deal_audit.rs -L "dependency=$deps" --extern "zoom8_mccfr=$zoom" --extern "ring=$ring" --extern "serde_json=$serde" -o root_deal_audit.exe
    if ($LASTEXITCODE -ne 0) {throw 'Unable to build archive-independent chance audit'}
} finally {
    Pop-Location
}
