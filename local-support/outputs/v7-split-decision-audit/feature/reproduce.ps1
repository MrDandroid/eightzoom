$ErrorActionPreference='Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $deps='E:/eightzoom/build/v7-full-history/release/deps'
    $profile='E:/eightzoom/outputs/v7-v6-300m-equal-iterations-v1/profiles/v7-11.json'
    python make_include.py
    if ($LASTEXITCODE) { throw 'feature extraction failed' }
    rustc --edition 2021 -C opt-level=3 -C lto=fat -C codegen-units=1 -L "dependency=$deps" --extern "zoom8_mccfr=$deps/libzoom8_mccfr-319d1c369019af7c.rlib" --extern "serde_json=$deps/libserde_json-ed938d0cca8f54d6.rlib" attribute.rs -o attribute.exe
    if ($LASTEXITCODE) { throw 'build failed' }
    foreach ($mode in 'uniform','passive','fixed-uniform','fixed-passive') {
        ./attribute.exe $profile $mode | Out-File -FilePath "$mode.json" -Encoding utf8
        if ($LASTEXITCODE) { throw "diagnostic failed: $mode" }
    }
    python summarize.py
    if ($LASTEXITCODE) { throw 'result verification failed' }
}
finally { Pop-Location }
