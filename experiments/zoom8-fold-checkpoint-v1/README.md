# 翻后平均策略更新时保存完整检查点

双击 `Start-Training.cmd`，在自动存档间隔下勾选“翻后平均策略更新时也存档（Sharingan）”，然后点击“估算并开始 / 继续训练”。默认按有效训练时间存档，初始间隔为 30 分钟。勾选后，翻后平均策略累计、定时到期、正常结束或保护性停止都可以触发完整存档。同一边界只提交一次。下次打开控制台会显示上次启动训练时的选择。

原生实现观察翻后平均策略的实际累计次数。按本项目的学习日程，每 10,000 次迭代累计一次。训练规则、动作菜单和学习日程都沿用基线版本。保留现有的父代校验、发布确认、最近两代保留和里程碑固定机制。新程序安装在 `E:/eightzoom/build/zoom8-fold-checkpoint-v1/release/train_growth.exe`，控制器按 `release.json` 的 SHA256 校验文件。

Sharingan 上游在一次翻后平均更新、存档计时到期或训练结束时保存。它还会根据目标迭代数缩放策略累计日程，计时从上次开始保存按墙钟计算。eightzoom 沿用自己的有效训练时间计时和累计日程。[固定版本上游源码](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/sharingan-1/pluribus/src/main.rs#L140-L161)

## 低迭代数时的同机比较

种子 11、八人桌 200BB、20 个工作线程，从 20,000 次的同一检查点开始，均训练至 52,000 次。表中 eightzoom 数字取正序与逆序两次测试的均值。三种方式都进行了 32 次翻前记录和 3 次翻后平均。完整存档字节数为各代训练表和平均值文件长度之和，历史分片另计。[小模型原始数据与恢复验证](small/README.md)

| eightzoom 存档策略 | 保存的边界（万次迭代） | 训练含平均（秒） | 完整存档合计（秒） | 从启动到退出（秒） | 训练表及平均值（MB） |
| --- | --- | ---: | ---: | ---: | ---: |
| 定时 | 5.2 | 1.07 | 1.93 | 4.36 | 358 |
| 定时加翻后平均 | 3、4、5、5.2 | 0.99 | 6.27 | 7.96 | 1,212 |
| 固定 4,000 次间隔，匹配 8 次写入 | 2.4、2.8、3.2、3.6、4、4.4、4.8、5.2 | 1.17 | 11.33 | 13.20 | 2,089 |

前轮同机的 Sharingan 六人桌 100BB、种子 11 从 20,000 到 52,000 次，实际写 8 次，合计用时 6.28 秒，整段 10.60 秒。eightzoom 的定频对照与它完整存档次数相同，两者的实际边界、规则及数据格式各异。[Sharingan 实测与训练配置](../zoom8-sharingan-production-compare-v1/sharingan/README.md)

## 从正式 200.9 万次父代到 202 万次

两臂分别从同一冻结父代启动 20 线程，使用同一二进制和相同表容量，各新增 11,000 次迭代，在 201 万次和 202 万次累计翻后平均。先运行随平均策略存档，再运行定时存档，各一次，保留 Windows 默认文件缓存。每代的训练表、翻后平均值和历史索引都通过独立哈希检查。[原生计时、文件大小和内存记录](mature/result.json)

| 指标 | 定时 | 定时加翻后平均 |
| --- | ---: | ---: |
| 完整存档点（万次） | 202 | 201、202 |
| 训练含策略累计 | 5.63 秒 | 7.46 秒 |
| 完整存档阶段合计 | 159.50 秒 | 320.06 秒 |
| 从启动到退出 | 333.81 秒 | 496.81 秒 |
| 各代新写训练表和平均值合计 | 12.63 GB | 25.21 GB |
| 新生成的翻前历史分片 | 0.48 GB | 0.96 GB |

多提供一个中间恢复点，本次整个进程多用 162.99 秒，累计多写 12.58 GB 的训练表及平均值，以及 0.48 GB 的历史分片。GB 采用十进制，文件大小按各代相加，盘上保留量受轮换影响。按现有格式每次存档会封存当前历史分片，下一批从完整策略帧开始。正式长训建议保留定时存档默认值，需要降低意外中断的重算量时可勾选新模式。

单线程验证中，从 30,000 次中间检查点新开进程续训到 31,000 次，其最终训练表和翻后平均值与两种连续训练方式的 SHA256 完全一致。测试关注可恢复性和开销，未评估对战收益。

## 复现

在仓库根目录执行。实验工作区和输出目录均使用新目录。在同一台电脑上顺序运行以保持测速条件。`mature.py` 两臂使用相同训练器、相同分配容量和同一份 2,009,000 次父代，目标为 2,020,000 次。它逐代独立验证训练表和翻后平均值的 SHA256，并在发布中间存档后向常驻训练进程确认。每臂结束后释放该臂的临时权重，保留日志和指标。

```powershell
cargo build --offline --locked --release --features batch-profile --manifest-path learning/zoom8_average_v2/Cargo.toml --target-dir experiments/generated/zoom8-checkpoint-on-fold-build --bin train_growth
$exe = 'experiments/generated/zoom8-checkpoint-on-fold-build/release/train_growth.exe'
$py = 'E:/eightzoom/outputs/eightzoom-neural-runtime/Scripts/python.exe'
& $py experiments/zoom8-fold-checkpoint-v1/run_small.py $exe experiments/generated/repeat-save-small experiments/generated/repeat-save-small-results
& $py experiments/zoom8-fold-checkpoint-v1/mature.py $exe experiments/generated/repeat-save-mature
```
