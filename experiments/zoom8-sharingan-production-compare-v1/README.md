# eightzoom 与 Poker Sharingan 正式训练速度对照

在同一台 Windows 主机上顺序运行，CPU 为 Core Ultra 7 265KF，20 个工作线程，32 GB RAM。两边均从自己真实的种子 11、20,000 次检查点开始，各续训 32,000 次，加载真实桶表，启用各自训练器的正式平均策略累计和检查点保存。eightzoom 使用八人桌、200BB、固定 2BB 活 straddle、5% 抽水封顶 10BB。Sharingan 使用原生六人桌、100BB、medium 菜单、无 straddle、无抽水。测速期间关闭独立牌力评估。进程依次执行，Windows 文件缓存保持默认。

| 同起点、同种子实测 | eightzoom | Sharingan |
| --- | ---: | ---: |
| 玩家遍历次数 | 256,000 | 192,000 |
| 访问的非终局节点 | 7,045,113 | 9,471,127 |
| 核心遍历时间 | 0.500 秒 | 0.711 秒 |
| 每秒处理的非终局节点 | 1,410 万 | 1,332 万 |
| 含策略累计、扣除完整存档的训练时间 | 1.006 秒 | 3.008 秒 |
| 含策略累计的迭代/秒 | 31,819 | 10,639 |
| 整段完整存档次数及合计耗时 | 1 次，1.879 秒 | 8 次，6.284 秒 |
| 从启动至进程退出 | 4.052 秒 | 10.603 秒 |
| 采样所得进程工作集峰值 | 1.27 GiB | 4.50 GiB |

一次迭代对每位玩家分别做一次遍历，两个游戏的每次迭代涉及不同数量的决策。节点吞吐比整桌迭代速度更适合比较核心计算，但每个节点的成本仍受各自游戏与菜单影响。Sharingan 的核心计时包含原生翻前抽样平均。它的三个种子合并得到每秒 10,999 次含平均的迭代，整进程每秒 3,146 次。eightzoom 的同起点对照只使用双方共有的种子 11。Windows 文件缓存会影响首次加载及写入耗时。

eightzoom 在这一区间记录了 32 个翻前策略帧、3 次翻后平均和 1 次完整存档。独立解码显示，非零翻前累计权重行从 2,353 增至 11,512，非零翻后动作槽从 2,620,182 增至 6,604,223。Sharingan 的 52,000 次目标触发上游缩放日程，实际进行了 8 次翻后平均和 8 次完整存档。种子 11 的翻前权重总和从 128 增至 1,814。这些计时覆盖本机小模型的生产代码路径，尚不能比较两款策略的收益。

## 当前 eightzoom 模型从 200.9 万次续训

原检查点包含 244,561,028 个信息集和 681,111,171 个已用动作槽。旧规划器在保留系统 4 GiB 后还要求至少可分配 21.93 GiB。每个新信息集至少消耗一个动作槽，因此新版本可以在内存紧张时，根据剩余动作槽可容纳的新信息集上界分配索引。最低恢复预算降至 20.85 GiB。实验保留已有权重，并沿用原存档阈值和资源保护线。

| 从 2,009,000 到 2,041,000 次，20 线程、种子 11 | 实测 |
| --- | ---: |
| 启动、加载与恢复 | 169.30 秒 |
| 其中恢复翻前历史 | 104.73 秒 |
| 训练含策略累计 | 15.17 秒，2,110 次/秒 |
| 其中核心遍历、翻前采集与归档、翻后策略累计 | 0.85、6.89、7.41 秒 |
| 完整存档、校验和退出 | 162.34 秒 |
| 整进程 | 346.81 秒 |
| 峰值进程工作集 / 系统最低可用 RAM | 19.21 / 6.15 GiB |

独立核对了新一代训练表、翻后累计和历史索引的 SHA256。32 个翻前策略帧、4 次翻后累计和最终存档均落到独立目录。上一遍从相同父代成功发布 2,041,000 次存档，用时 350.78 秒至发布事件，训练阶段 15.38 秒。额外校验脚本处理路径类型时失败，未保存该遍内存读数。修正后完整重测的数据在 `latest/profile.json`，两遍原生日志均保留。两次算作对同一增长区间的重复测量。

另起进程重新打开 2,041,000 次存档，训练表、平均策略及历史分片均通过恢复，未新增迭代，共 155.19 秒。回执在 `latest/reopen.json`。正式训练启动器仍指向原 2,009,000 次模型。经验证的新存档保存在 `experiments/generated/zoom8-sharingan-production-latest-2009k-verified/manifest-2041000.json`，第一次测量的重复权重已清理。训练控制器与容量规划的 311 项回归测试通过。

本次新存档覆盖 2,041 个历史帧，索引引用的分片共约 30.87 GiB。程序启动需要读旧分片校验哈希，写新存档又会重新打开历史进行核验。上述计时包括操作系统缓存的影响。长期常驻训练可以跨存档继续运行，一次短测的全程速率不代表连续多小时的平均吞吐。

## 复现

在仓库根目录运行以下命令，每次重跑选用新的输出目录，依次执行以避免资源竞争。大模型验证使用发布的 `train_growth.exe` 和不可变的 2,009,000 次清单。验证另行核对新检查点与父代的关系，并重新计算新策略数据、平均值和历史索引的 SHA256。额外核对发生在进程计时结束之后。

```powershell
$py = 'E:/eightzoom/outputs/eightzoom-neural-runtime/Scripts/python.exe'
$base = 'experiments/zoom8-sharingan-production-compare-v1'
& $py "$base/sharingan/run.py" experiments/generated/repeat-sha-build experiments/generated/repeat-sha-results
& $py "$base/zoom8/run.py" experiments/generated/repeat-z8-20k
& $py "$base/zoom8/audit_saved.py" experiments/generated/repeat-z8-20k
& $py -m verification.zoom8_selfplay.bench_latest_resume experiments/generated/repeat-z8-2009k
& $py -m verification.zoom8_selfplay.bench_latest_resume experiments/generated/repeat-z8-2009k --reopen
```

双方输入、各批次计数、耗时和输出校验值分别在 `sharingan/measured/` 和 `zoom8/measured/`。本机没有能从 200.9 万次继续的 Sharingan 同规模训练检查点，因此成熟阶段单列 eightzoom。公开推理权重不包含继续训练所需的原始遗憾值。Sharingan 作者给出的服务器规模、阶段速度和训练日程见[固定版本的训练说明](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/docs/TRAINING.md)。
