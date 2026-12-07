param([int]$MaxDealSets = 3000000)
$ErrorActionPreference = 'Stop'
$deps = 'E:/eightzoom/build/v7-full-history/release/deps'
$profile = 'E:/eightzoom/outputs/v7-capacity-seed11-local-v1/profiles/v7-11.json'
$output = Join-Path $PSScriptRoot 'street_singletons.exe'
& rustc --edition=2021 -O -C lto=thin -C codegen-units=1 -C embed-bitcode=yes (Join-Path $PSScriptRoot 'street_singletons.rs') -L "dependency=$deps" --extern "zoom8_mccfr=$deps/libzoom8_mccfr-319d1c369019af7c.rlib" --extern "nlhe=$deps/libnlhe-fc3beec3978ef457.rlib" --extern "serde_json=$deps/libserde_json-ed938d0cca8f54d6.rlib" -o $output
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $output $profile $MaxDealSets
exit $LASTEXITCODE
