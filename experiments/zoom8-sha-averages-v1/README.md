# 翻后平均策略的磁盘累计

双击仓库根目录的 `Start-Training.cmd`，训练窗口会使用本目录 `windows-x64` 下的程序。进度窗口显示翻后已累计多少次、当前采用多少位以及下一次累计的迭代位置。窗口中的定时存档间隔单独控制完整训练进度的备份。

正式持续训练按 1830 亿次的参考长度安排翻后累计，可以继续超过这个长度。从零开始，第一次累计在第 12,708,332,800 次迭代，此后每 3,177,083,200 次累计一次，到参考长度共 54 次。旧存档带来的累计次数和数值全部保留。按此长期日程续训，抵达下一次累计之前，新存档的翻后平均值会与旧存档相同。

独立有限测试可用 `train_growth --postflop-horizon N` 指定参考长度，并用 `--target N` 指定实际训练终点。短测在每个到期的迭代点累计，因此小于上游回调步长的间隔也能生效。参考长度和继承的起点写入检查点，重启会沿用它们。不同日程抽取的策略时刻不同，比较位宽要用同一批策略。

每个动作一般占 2 字节。每块处理完写回磁盘。旧 64 位数据逐项检查后转换，某个数值确实超过 65,535 时，保留其完整数值，使用磁盘上的 64 位格式。翻前累计沿用既有实现。

## Windows 复核

以下命令在仓库根目录执行。实测使用种子 11、同一线程和同一份冻结源模型。测试工作目录必须是新目录。

```powershell
$py = 'E:/eightzoom/outputs/eightzoom-neural-runtime/Scripts/python.exe'
$verify = 'experiments/zoom8-sha-averages-v1/verify.py'
& $py $verify small experiments/generated/sha-small-repeat
& $py $verify mature-legacy experiments/generated/sha-wide-repeat
& $py $verify mature-compact experiments/generated/sha-compact-repeat
& $py $verify report experiments/generated/sha-small-repeat experiments/generated/sha-wide-repeat experiments/generated/sha-compact-repeat
```

每组产生独立的 `result.json` 和原生日志。两组大存档测试均从 2,041,000 次续算到 2,042,000 次，逐项校验此前翻后累计值。小测试还比较同牌序对局、断点续训与一次跑完的训练结果。过程只在临时副本上训练。已交付的两个 Windows 程序可用本目录 `release.json` 核对 SHA256。重新编译的命令如下。

```powershell
cargo build --release --locked --offline --features batch-profile --manifest-path learning/zoom8_average_v2/Cargo.toml --bin train_growth --bin evaluate_growth --target-dir experiments/generated/zoom8-sha-averages-v1/build
```
