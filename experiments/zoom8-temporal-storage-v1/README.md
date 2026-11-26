# 无损快照存储与长训练容量：第1项交付

**最终结论PASS，仅表示存储、查询与恢复通过。没有新增正式训练或牌力提升声明，也未启动第2项。**

源码起点a49777c，实验分支codex/zoom8-temporal-storage-v1。规则、MCCFR更新、随机抽样、下注菜单、平均策略时点与数学定义、Teacher、NFSP和练习桌均未改变。新存储和运行时扩容均显式选择，默认旧格式保留。新产物在`E:/eightzoom/outputs/zoom8-temporal-storage-v1`，旧模型没有删除或覆盖。

## 真实文件实测

输入是种子11、22、33既有10万迭代检查点各100份翻前策略，保留每份原始头、来源指纹、f32位模式和完整SHA256。按键存储发生变化的时点，共用相同混合概率；消失的键显式重置为均匀策略，不能沿用前一时刻的值。

| 指标 | 旧格式 | 新格式 |
|---|---:|---:|
| 三个种子的快照合计 | 3,177,791,875B，约3.18GB | 151,426,140B，约151MB |
| 大小比例 | 100% | 约4.77%，缩小20.99倍 |
| 单种子完整推理监测工作集 | 1.60–1.63GiB | 0.67–0.68GiB |
| 10万快照共同翻前探针查询P99 | 66.4–85.3μs | 30.1–33.8μs |
| 快照加载含校验 | 1.58–1.60s | 2.01–2.09s |

大小为十进制GB/MB，工作集为GiB。工作集采样是进程树RSS，可能重复计入共享页面，不是虚拟地址空间或完整未来训练峰值。加载新格式要逐份重建并核对SHA，因此略慢；查询更快不表示训练快21倍。查询延迟不包含模型加载、完整状态重建和网络通信。本轮没有受控清空缓存，以上是同机实际时序下的数据，不能冒称冷缓存结果。

生成每个档案约7.4秒，包含半程存盘恢复与连续生成的逐字节对账。压缩比例只在当前真实10万模型得到验证，不能原样外推至百万迭代。

旧文件全部保留，所以这里表示新格式体积减少，未通过删除旧文件实际释放3GB空间。

## 正确性证据

- 300份不同原始快照逐份重建，完整SHA256全部一致；每种子实际另写首、中、末样本文件对账。
- 同一组6831个翻前探针（含169类起点），在3个种子×1万/5万/10万三个前缀上共61479次查询，对照字段和概率完全一致。不是61479个独立收益样本。
- 128个新开发牌序簇×3来源×8位置×3种子，每臂9216手完整牌局，旧版与归档版收益及抽水逐项相同。没有重新运行正式盲测或报告新的盈利能力。
- 审核后另用独立开发牌序，每种子384手，比对旧版、强化校验归档版、真实恢复版，全部一致。
- 三个真实10万检查点均执行target=100000的恢复，新增迭代为0；raw键/偏移/动作/数值、导出权重、翻后累计、完整归档和牌局结果均一致。另追加一次发布前强校验版本的零迭代恢复。
- 活策略`push_policy`与先保存旧文件再归档生成的文件、元数据相同；直接保存的归档在发布manifest前逐份重建校验。没有使用新格式实际执行20万训练。
- 318项原输入文件重新计算SHA256一致，收据为originals-integrity.json。

独立审查发现结构校验最初不足以证明归档中的源SHA声明：改为在同一内存对象上重建所有选用快照，再用于推理，避免校验后重新打开；重算容器校验和的合法概率篡改用例先失败、修复后通过。均匀重置、晚出现、重新出现、损坏、预算、菜单和恢复测试保留。

## 实际容量核对

只加载、保存和重新加载现有10万raw，不做任何CFR遍历。Rust程序和独立Python分别按键排序核对全部记录、偏移与arena数值。

| arena槽数 | 与默认相比 | 加载/保存100k监测工作集 | 状态数值一致 |
|---|---:|---:|---|
| 2^26 | 1倍 | 1.21GiB | 通过 |
| 2^27 | 2倍 | 1.83GiB | 通过 |
| 2^28 | 4倍 | 3.26GiB | 通过 |

这些是装入现有10万状态的工作集，不能当作把整个容量训练填满时的实际内存需求。容量门槛仍保留80%arena、65%index和外部资源保护。

初次两线程重载的文件SHA与原文件不同，原结果INCONCLUSIVE及日志保留。原因是哈希表并行插入后物理写出顺序改变，所有内容已先通过独立数值指纹对比。随后一次单线程复核得到与原文件相同的完整SHA。最终不把排列变化冒充策略改变，也没有用忽略数值错误的方式绕过失败。

## 更长训练的资源判断

以下是基于5万→10万增长率的推算，不是实际长训练数据。新格式时间不能由本轮转换速度替代。

| 每种子目标 | 推算所需arena档位 | 两Store加4GiB预检门槛 | 档位是否实测装载 |
|---|---:|---:|---|
| 20万 | 2^27 | 约7.86GiB可用RAM | 已测 |
| 50万 | 2^28 | 约11.71GiB可用RAM | 已测 |
| 100万 | 2^29 | 约19.43GiB可用RAM | **未测** |

两Store预检不是总训练内存预测，还需要快照累计、构建器、牌桶、临时序列化和进程开销。百万档尚未开放为可用参数，不承诺当前32GB电脑能够完整运行。

三种子单档raw＋导出＋翻后累计＋翻前归档，在设定的线性/平方两种情景下：20万约6.2–6.5GB，50万约15.2–18.2GB，100万约30.1–43.8GB。它们不是有保证的上下界，未包含保留所有历史检查点的额外空间。仅翻前归档减少并不能消除raw和翻后累计的增长。

resource-estimates.json同时保留旧存储训练的CPU采样与墙时、线性和平方情景。**这些时间情景不作为新存储训练工期承诺**：冻结策略捕获、访问覆盖和策略变化频率都可能非线性。下一阶段要先实测20万吞吐和内存，不能直接声称百万或亿次训练可行。

## 保存、恢复和运行接口

训练器增加可选`--temporal`；恢复时可显式指定已测的`--allocation-slots 134217728`或268435456。它们改变分配容量，不改变游戏、动作或遗憾值公式。初始配置保留训练来源身份，实际运行分配单独写入runtime_allocation_slots。默认旧存储仍可使用。

中断时最近完整发布的检查点保留。若目标目录已留下未完成文件，须从最近完整manifest与config在**新目录**恢复；本轮没有实现任意中途中断的原地覆盖重试。三次真实恢复正是新目录引用原不可变文件，原始数据没有迁移或删除。

完整Windows Release程序在原始产物目录的release-final。以下命令是只读/转换/零迭代复现，输出必须使用新路径；不默认启动后续训练。

```powershell
Set-Location E:/eightzoom/worktrees/universal-zoom8
$py = 'E:/eightzoom/outputs/eightzoom-neural-runtime/Scripts/python.exe'
cargo build --release --offline --locked --manifest-path learning/zoom8_average_v2/Cargo.toml --bin snapshot_storage --bin storage_capacity --bin train_growth --bin evaluate_growth --target-dir E:/eightzoom/build/zoom8-coverage-storage-build -j 2
& $py -m unittest verification.zoom8_selfplay.test_temporal_storage
```

转换既有模型及逐份校验：

```powershell
$exe = 'E:/eightzoom/build/zoom8-coverage-storage-build/release/snapshot_storage.exe'
$model = 'E:/eightzoom/outputs/zoom8-corrected-growth-v1/seed-11/manifest-100000.json'
$dest = 'E:/eightzoom/outputs/temporal-reproduce-NEW'
New-Item -ItemType Directory -Path $dest
& $exe pack $model "$dest/seed-11.pack" "$dest/pack.json"
& $exe verify $model "$dest/seed-11.pack" 'E:/eightzoom/outputs/zoom8-coverage-storage-v1/probe-traces.jsonl' "$dest/verify.json"
```

真实检查点零迭代恢复（仍为10万，不会继续训练）：

```powershell
$base = 'E:/eightzoom/outputs/zoom8-temporal-storage-v1'
$dest = 'E:/eightzoom/outputs/resume-reproduce-NEW'
New-Item -ItemType Directory -Path $dest
Copy-Item -LiteralPath 'E:/eightzoom/outputs/zoom8-corrected-growth-v1/seed-11/config.json' -Destination "$dest/config.json"
Copy-Item -LiteralPath "$base/manifest-11.json" -Destination "$dest/manifest.json"
& "$base/release-final/train_growth.exe" --seed 11 --target 100000 --buckets 'E:/eightzoom/data/eightzoom-real-v1-20261124/buckets-200' --out-dir $dest --seconds 500 --resume --temporal --allocation-slots 134217728
```

本轮总开发与计算均在用户13:00截止前完成；转换、查询和恢复任务保持14GiB监测工作集、4GiB可用RAM、80GiB磁盘余量，新增产物约5.85GiB，低于本步8GiB上限。没有收费API、服务器、GPU训练、模型重训或练习桌替换。最终PASS是进入后续受控续训的工程依据，不是AI牌力晋级。
