# Sharingan 六人桌训练对照

同一台 Windows 主机，20 个 Rayon 工作线程。种子 11、22、33 分别从本地真实的 20,000 次检查点继续训练到 52,000 次。每个种子新增 32,000 次整桌迭代和 192,000 次逐席遍历。桶表、六人 100BB、无抽水、medium 下注菜单均沿用上游配置。6 GB 为训练表的配置预算。独立收益评估在计时期间关闭。

| 计时范围 | 种子 11 | 种子 22 | 种子 33 | 三种子合并，迭代/秒 |
| --- | ---: | ---: | ---: | ---: |
| 遍历与翻前抽样平均，秒 | 0.711 | 0.627 | 0.683 | 47,501 |
| 上一行加翻后平均策略快照及调度，扣除全部完整检查点写入，秒 | 3.008 | 2.930 | 2.791 | 10,999 |
| 从加载完成至末次检查点写入前，含七次中间检查点，秒 | 8.303 | 8.178 | 8.262 | 3,880 |
| 从加载完成至末次检查点写入结束，秒 | 9.292 | 9.334 | 9.256 | 3,443 |
| 从启动进程至退出，秒 | 10.603 | 10.027 | 9.882 | 3,146 |

合并速率取 96,000 除以对应三次实耗之和。每个种子的八次翻后快照本身分别用时 2.292、2.296、2.104 秒，八次完整检查点保存分别用时 6.284、6.405、6.465 秒。完整写入走上游保存、文件替换和进度记录流程，耗时受 Windows 文件缓存影响。上游这一流程没有显式调用磁盘同步。进程写入计数包含文件系统缓冲写入，物理设备写入量未测。

训练时每个种子的快照计数均从 5 增至 13。独立读取检查点内翻前平均策略权重之和，三个种子分别从 128 增至 1,814，从 430 增至 3,331，从 525 增至 2,805。每个种子在 20,000、30,000、40,000、50,000 这四个迭代点为六个席位各执行一次翻前策略更新。峰值进程工作集约 4.50 GiB。

上游 `scaled_schedule(total)` 根据目标迭代数缩放日程。本次 `total=52,000`，从第 3,200 次开始允许更新平均策略。翻后快照周期计算为 800 次，并在每个 4,096 次批次的回调处合并触发。三个输入检查点按原 20,000 次目标生成。表中记录的是这套续训日程。公开 SHARINGAN-2 终局检查点来自 1,830 亿次迭代；此处没有测量那个阶段和规模下的吞吐或牌力。

源码位置（上游固定版本）：

- [翻前策略更新及逐席遍历](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/sharingan-1/blueprint/src/trainer.rs#L210-L258)
- [时间日程的缩放](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/sharingan-1/pluribus/src/lib.rs#L34-L40)
- [翻后快照和检查点](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/sharingan-1/pluribus/src/main.rs#L140-L161)

在仓库根目录使用现有 Windows 环境重新运行。两个输出参数都需指向新目录。重跑时 CPU 调度、操作系统缓存与并行更新顺序会影响时间和具体权重。

```powershell
E:/eightzoom/outputs/eightzoom-neural-runtime/Scripts/python.exe experiments/zoom8-sharingan-production-compare-v1/sharingan/run.py experiments/generated/sharingan-speed-rerun experiments/generated/sharingan-speed-rerun-results
```

`measured/runs.json` 含每个种子的计数、检查点与可执行程序哈希、时间和资源读数。`measured/seed-*.txt` 保存每个批次的原始日志。`measured/inputs.json` 记录配置和实测所用源码、桶表的 SHA256。
