$ErrorActionPreference = 'Stop'
$dir = $PSScriptRoot
$dep = 'E:/eightzoom/build/v7-full-history/release/deps'
$profile = 'E:/eightzoom/outputs/v7-capacity-seed11-local-v1/profiles/v7-11.json'
$engine = Get-Item -LiteralPath (Join-Path $dep 'libzoom8_mccfr-319d1c369019af7c.rlib')
$serde = Get-Item -LiteralPath (Join-Path $dep 'libserde_json-ed938d0cca8f54d6.rlib')
rustc --edition 2021 -C opt-level=3 -C lto=thin -C embed-bitcode=yes -C debuginfo=0 (Join-Path $dir 'same_cost.rs') -o (Join-Path $dir 'same_cost.exe') -L "dependency=$dep" --extern "zoom8_mccfr=$($engine.FullName)" --extern "serde_json=$($serde.FullName)"
if ($LASTEXITCODE -ne 0) { throw 'Could not build the isolated audit' }
$output = & (Join-Path $dir 'same_cost.exe') $profile
if ($LASTEXITCODE -ne 0) { throw 'One of the engine or independent arithmetic checks failed' }
$output | Out-File (Join-Path $dir 'same_cost.json') -Encoding utf8
$average = 'E:/eightzoom/outputs/v7-five-start-depths-pilot-v1/A11/average.bin'
foreach ($experiment in @('scan', 'real_average_witness')) {
    $src = Join-Path $dir "$experiment.rs"
    $exe = Join-Path $dir "$experiment.exe"
    rustc --edition 2021 -C opt-level=3 -C lto=thin -C embed-bitcode=yes -C debuginfo=0 $src -o $exe -L "dependency=$dep" --extern "zoom8_mccfr=$($engine.FullName)" --extern "serde_json=$($serde.FullName)"
    if ($LASTEXITCODE -ne 0) { throw "Could not build $experiment" }
    if ($experiment -eq 'scan') {
        $output = & $exe $profile $average
        $outFile = Join-Path $dir 'positive-pairs.json'
    } else {
        $output = & $exe $profile (Join-Path $dir 'positive-pairs.json')
        $outFile = Join-Path $dir 'average-witness.json'
    }
    if ($LASTEXITCODE -ne 0) { throw "$experiment did not pass" }
    $output | Out-File $outFile -Encoding utf8
}
