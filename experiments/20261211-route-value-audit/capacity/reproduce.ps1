$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    $deps='E:/eightzoom/build/v7-full-history/release/deps'
    $profile='E:/eightzoom/outputs/v7-v6-300m-equal-iterations-v1/profiles/v7-11.json'
    $checkpoint='E:/eightzoom/outputs/v7-disk-live-seed11/run/checkpoint-2571670/blueprint.bin'
    rustc --edition 2021 -C opt-level=3 -C lto=fat -C codegen-units=1 -L "dependency=$deps" --extern "zoom8_mccfr=$deps/libzoom8_mccfr-319d1c369019af7c.rlib" --extern "serde_json=$deps/libserde_json-ed938d0cca8f54d6.rlib" audit.rs -o audit.exe
    if ($LASTEXITCODE) { throw 'build failed' }
    ./audit.exe $profile $checkpoint | Out-File -Encoding utf8 result.json
    if ($LASTEXITCODE) { throw 'audit failed' }
} finally { Pop-Location }

