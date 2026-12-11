# V7 正式训练源码与运行记录

2026 年 12 月 11 日 20:50:26（北京时间），服务器上的 V7 正在从零开始的种子 11 任务中运行，已完成 **559,043,968 次迭代**，记录 **45,665,128,653 个局面**。本页是该时刻的快照。目标为 300 亿次，当前记录支持评估工程容量，牌力仍需独立牌局验证。

## 运行的是哪份代码

| 项目 | 核对结果 |
|---|---|
| 实际参与构建的 Git 版本 | [9bd4faf](https://github.com/MrDandroid/eightzoom/commit/9bd4fafb8d18ecf51626c63d8f020b5fd627bedc)，来自 `codex/v7-retained-home` |
| 构建输入 | 85 个文件逐一匹配部署清单。[清单](build-inputs.json)本身的 SHA256 为 `f36b41de9d23e77ef8d96e331c0364292697c4e976decbf10f1069d1881f4851` |
| 正式 Linux 可执行文件 | 启动回执 SHA256 为 `c9bfb477335d3d556a4df37967a71557339c5c97d805077348623213815a7302` |
| 原始服务器配置 | SHA256 为 `21964ed8e5b56cbb2e5d6e6216aa5d701b48d36e95e7a5f278ecfe6a6398d734` |
| [可移植配置](run-config.json) | 桶表位置改为相对路径 `inputs/buckets`，重新序列化为 JSON。SHA256 为 `0635c1a03e381f13df003c20279f33b24cc234ae14c68438a448f9bf84c5f027` |

相对 12 月 8 日发布，训练器支持运行中按分片扩展索引、按机器可用内存规划初始表、在批次之间按可用资源调整工作量。正式版本拆分时保留原分片，新增一个子分片，把需要换位置的记录迁过去。线程池可使用真实训练批次比较单路和双路的效率。新分片在 Linux 上对齐并提前触页。[索引扩容](../../../learning/zoom8_mccfr/src/packed_index/online.rs) · [分片内存分配](../../../learning/zoom8_mccfr/src/packed_index/backing.rs) · [线程选择](../../../learning/zoom8_mccfr/src/worker_choice.rs)

独立的 [V7 索引开发分支](https://github.com/MrDandroid/eightzoom/tree/codex/v7-online-capacity)与正式构建清单有五个文件不同。[监控工具](https://github.com/MrDandroid/eightzoom/tree/codex/v7-server-monitor/learning/zoom8_mccfr/server_monitor)可读取运行状态。[V8 共享策略试验](https://github.com/MrDandroid/eightzoom/tree/codex/v8-generalization-pilot/learning/zoom8_mccfr/v8_pilot)记录的结论为 **INCONCLUSIVE**。

12 月 11 日的索引存法对照和行动路线研究另有[实验源码、数据与复现说明](https://github.com/MrDandroid/eightzoom/blob/codex/v7-offline-index-route-research-20261211/experiments/20261211-offline-research.md)。

## 训练和容量观测

| 20:50:26 的现场读数 | 数值 |
|---|---:|
| 已记录局面中属于河牌的数量 | 21,841,344,277 |
| 当前工作线程 | 224 |
| 训练进程常驻内存 | 1,283.05 GiB |
| 系统可用内存 / 保护线 | 207.21 / 64 GiB |
| 数据盘可用空间 / 保护线 | 1,888.51 / 50 GiB |
| 本次任务已记录的在线分片扩容事件 | 0 |

启动时允许最多 224 个工作线程，完整存档间隔为 21,600 秒。配置文件的名义线程数为 112，服务器以启动环境覆盖该值。[实际启动参数和带时间的现场快照](launch.json)

剪枝门槛为 517,241,379。以完成 517,241,380 次为分界，对前后各 1,000 万次按批次边界插值，并用边界外完整批次复核。每百万次迭代的新增量如下。

| 指标 | 剪枝前 | 剪枝后 | 观察变化 |
|---|---:|---:|---:|
| 全表新增局面 | 4,145 万 | 3,879 万 | −6.4% |
| 河牌新增局面 | 2,206 万 | 2,081 万 | −5.7% |

V7 在河牌照常展开可用动作，先前街道的剪枝会改变到达河牌的路径。剪枝前已有下降趋势，后窗口还包含 5.25 亿次的定期折扣。单次前后对照无法独立估出剪枝的因果贡献。[逐街计数和完整批次复核](pruning-windows.json)

剪枝后另有一段 10,057,792 次的直接测量，训练进程常驻内存增加 2.19 GiB，系统可用内存减少 2.18 GiB。剪枝前的系统可用内存来自 10 分钟粒度的历史采样和时间插值。[实际采样](memory-samples.jsonl) · [计算口径与时间锚点](memory-method.json)

20:37 的预测以 3.21 万次/秒、每次迭代新增约 38.8 条、各分片负载均匀为前提，估计累计约 6.81 亿次时，平均占用率达到最早一档分片的 55% 门槛。到 20:50 的后续观测中，每次实际新增约 38.3 条，仍处于首次扩容前。每个初始分片拆分后新增约 16 MiB 逻辑槽位。**部署的 Linux 实现**在正常映射路径上会将实际申请向上对齐至 18 MiB 并逐页触页；最早一档 8,193 个分片若全部拆完，新增映射约 **144 GiB**，其中逻辑槽位约 **128 GiB**。这是分批发生的条件预测。实际触及资源保护线的时间和最终容量仍未知。

上线前的配对索引测试对照了固定表和在线表。在连续 32 个分片扩容的测试中，112 线程达到固定表速度的 95.5%，224 线程达到 90.3%。这些数据代表该测试负载，正式大表的扩容吞吐仍待现场观测。[验收数据](index-validation.json)

## 取得依赖、检查源码并构建

从本仓库根目录执行。准备固定版本的上游代码需要 Git，构建需要 Python 和 Rust。Cargo 的离线模式要求依赖已经缓存。

```sh
git -c core.autocrlf=false clone https://github.com/markokraemer/poker-sharingan.git ../sharingan-pinned
git -C ../sharingan-pinned -c core.autocrlf=false checkout --detach 6a11d9b4e44e4819ed5eacb53552118ed1374f1b
python -m verification.zoom8_selfplay.dependencies --source ../sharingan-pinned
python -c "import json, hashlib, pathlib; p=pathlib.Path; m=json.loads(p('docs/releases/v7-20261211/build-inputs.json').read_bytes()); bad=[f for f,h in m.items() if hashlib.sha256(p(f).read_bytes()).hexdigest()!=h]; print('files',len(m),'mismatches',bad); raise SystemExit(bool(bad))"
cargo build --locked --release --offline --manifest-path learning/zoom8_mccfr/Cargo.toml --features server-ram64 --bin zoom8_mccfr -j6
```

运行还需要配置中校验过的四个桶表文件。固定上游版本、各文件长度和 SHA256 见[桶表清单](../../../experiments/sharingan-real-v1/bucket-files.json)，下载位置见[来源记录](../../../verification/sharingan_real/source_audit.json)。本次发布上传源码、配置和观测数据；正在增长的训练存档保存在数据盘。
