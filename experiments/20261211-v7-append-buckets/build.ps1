param(
    [Parameter(Mandatory)][string]$Dependencies,
    [Parameter(Mandatory)][string]$Output
)

$ErrorActionPreference = 'Stop'
$dependenciesPath = (Resolve-Path -LiteralPath $Dependencies).Path
$arguments = @('--edition=2021', '-C', 'opt-level=3', '-C', 'lto=thin', '-C', 'embed-bitcode=yes', '-L', "dependency=$dependenciesPath")
foreach ($crate in @('blueprint','rayon')) {
    $libraries = @(Get-ChildItem -LiteralPath $dependenciesPath -Filter "lib$crate-*.rlib" -File)
    if ($libraries.Count -ne 1) {
        throw "Expected one compiled $crate library under $dependenciesPath. Use a clean release build."
    }
    $arguments += @('--extern', "$crate=$($libraries[0].FullName)")
}
& rustc @arguments (Join-Path $PSScriptRoot 'bench.rs') -o $Output
exit $LASTEXITCODE
