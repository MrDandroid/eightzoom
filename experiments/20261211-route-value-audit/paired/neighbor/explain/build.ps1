$srcRoot='E:/eightzoom/worktrees/v7-disk-io/learning/zoom8_mccfr'
$d="$srcRoot/target/release/deps"
$o='E:/eightzoom/outputs/20261211-route-value-audit/paired/neighbor/explain'
$par=@('--edition=2021','-C','opt-level=3','-C','lto=thin','-C','embed-bitcode=yes','-L',"dependency=$d")
foreach($n in @('zoom8_mccfr','serde','serde_json','rayon','ring','memmap2','abstraction','cards')) { $a=Get-ChildItem -Path "$d/lib$n-*.rlib" | Select-Object -First 1; $name=if($n -eq 'cards'){'sha_cards'}else{$n};$par+=@('--extern',"$name=$($a.FullName)") }
foreach($a in Get-ChildItem "$srcRoot/target/release/build/ring-*/out" -Directory){$par+=@('-L',"native=$($a.FullName)")}
& rustc @par "$o/audit.rs" -o "$o/audit.exe"
exit $LASTEXITCODE


