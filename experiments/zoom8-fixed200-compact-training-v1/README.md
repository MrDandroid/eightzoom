# 固定 200BB 紧凑策略复现

在仓库根目录的 PowerShell 中使用以下命令。训练器使用八席各 40,000 ticks、1/2/4 活 Straddle、5% 抽水封顶 10BB。独立训练种子为 11、22、33。工程恢复测试另用种子 721。

```powershell
$py = $env:TEXASSOLVER_PYTHON
$build = 'experiments/generated/zoom8-fixed200-compact-build-v1'
$trainer = "$build/release/zoom8_mccfr.exe"
$tables = 'E:/eightzoom/data/eightzoom-real-v1-20261124/buckets-200'
cargo build --offline --release --manifest-path learning/zoom8_mccfr/Cargo.toml --target-dir $build --bin zoom8_mccfr
```

已有实验目录可直接复核六个模型的检查点、快照数、规则和策略文件哈希。

```powershell
& $py -B experiments/zoom8-fixed200-compact-training-v1/train.py
```

独立重跑请使用新的空目录。以下命令按同样的预算训练三个种子并分别导出早、晚平均策略。20 线程并发更新的实际顺序取决于调度，同参数重跑可能产生不同的模型哈希。运行中每个已完整提交的边界可恢复。

```powershell
$fresh = 'experiments/generated/fixed200-local-reproduction'
& $py -B learning/zoom8_mccfr/tests/mixed_resume.py $trainer $tables "$fresh/engineering" --variant 3
foreach ($seed in 11,22,33) {
    $run = "$fresh/seed-$seed"
    foreach ($stage in 500000,1000000) {
        & $py -B verification/zoom8_selfplay/mixed_run.py train --trainer $trainer --buckets $tables --profile fixed200 --run $run --seed $seed --planned 1000000 --target $stage --threads 20 --store-gb 6
        if ($LASTEXITCODE -ne 0) { throw "Training stopped at seed $seed target $stage" }
        & $py -B verification/zoom8_selfplay/mixed_run.py export --trainer $trainer --run $run --iteration $stage --output "$run/policy-$stage.bin"
        if ($LASTEXITCODE -ne 0) { throw "Export failed at seed $seed target $stage" }
    }
}
```

以下只读检查使用正式裁判日志中已经记录的前 16 个独立牌序簇。它重放旧模型采取的每一步，在完全相同的可见局面和手牌桶上读同种子新模型，同时使用新模型自己的轨迹验证独立读取器。结果中每条街的 3×3 矩阵按旧策略来源分行、新策略来源分列，顺序均为有效平均策略、空权重、查无此项。

```powershell
& $py -B experiments/zoom8-fixed200-compact-training-v1/matched_support.py
```
