# SHARINGAN-2 Off-Blueprint Interaction V1 — INCONCLUSIVE

**机制审查已完成；任意合法历史交互能力没有通过验收。** 原有 192 个探针逐一重跑，83 命中、109 真实缺失。40 条新连续脚本轨迹完成，但 880 个 AI 席位待测决策中有 781 个缺少本地真实页面；尤其在已经发生菜单外行动后的 420 个决策中，只有 **1 命中、1 缺失、418 数据不足**。不能用这两个已知结果推断整体表现。

全部使用已有真实权重片段、真实桶表、既有 Windows 兼容层；新增权重下载 **0 字节**。未训练、未搜索、未接入 Teacher/NFSP、未迁移八人桌。本轮没有修改上游扑克算法。

## 1. 缺失时究竟发生什么

下列为固定 [上游提交 6a11d9b4e44e4819ed5eacb53552118ed1374f1b](https://github.com/markokraemer/poker-sharingan/tree/6a11d9b4e44e4819ed5eacb53552118ed1374f1b) 的实际调用链。422 个源码文件重新核对 Git blob SHA1；原始源码副本和哈希见 source-review.json / source/。编译仍沿用上轮 OS 兼容适配，不能把“原始缓存全匹配”误解为没有 Windows 适配。

| 层级 | 文件、函数与行为 |
|---|---|
| 底层索引 | [blueprint/src/compact.rs:312](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/sharingan-1/blueprint/src/compact.rs#L312)，`Compact::find` 二分检索，缺失返回 None。 |
| 底层概率 | [compact.rs:341](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/sharingan-1/blueprint/src/compact.rs#L341)，`Compact::probs` 在键不存在或动作数不匹配时返回 false，输出缓冲区不变；找到记录中的某动作权重为零，仍返回 true。 |
| 包装层 | [arena/bench/src/compact.rs](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/arena/bench/src/compact.rs)，`CompactPolicy -> BlueprintPolicy::from_source -> BpPlayer`，Source 调用实际 Compact。 |
| 缺失回退 | [bp.rs:290–357](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/arena/bench/src/bp.rs#L290)，`BpPlayer::dist` 检查同步状态，再查询 Source；false 时默认调用 `fallback_action`，返回概率为 1 的单个动作。 |
| 实际回退内容 | [bp.rs:530](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/arena/bench/src/bp.rs#L530)，用当前底牌、当前公共牌及仍在局玩家数，对随机手牌做 400 次权益抽样，按权益/价格阈值选择 Check、Fold、Call 或合法 Raise。它是上游原有启发式，不是训练出的策略或新 Solver。 |
| 均匀分布 | [policy.rs:Dist::prob](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/arena/bench/src/policy.rs#L91)，容器总权重≤0 时才按容器条目均匀取值。这与缺失键分支不同。本次真实命中权重和为 255，未触发此机制。 |

部分上游注释仍写“check/call fallback”，与当前默认代码不一致：默认 `TrackOpts.keep_sync=true` 是权益启发式；显式旧配置 keep_sync=false 才是直接 Check/Call。**本次运行默认配置，没有把注释当结论。** 多人底池没有额外的“缺失键求解器”；回退只把仍在局对手数传给随机权益估计。

192 个探针中，109 次真实缺失运行包装层后，实际返回 **101 次 Check、8 次 RaiseTo(450)** 的纯分布；均匀随机回退 0 次。该分布与 Blueprint 真实概率在日志中分开保存。

## 2. 菜单外下注与跨街历史

[engine/nlhe/src/abstraction.rs](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/engine/nlhe/src/abstraction.rs#L481) 的 `Shadow` 保存抽象游戏。默认配置：确定性 pseudo-harmonic 映射、BelowMenu::Smallest、shadow=true、allin_snap=0.5、keep_sync=true。

`BpPlayer::observe -> Shadow::observe/observe_with -> translate/bracket_frac -> keep_in_step` 将外部下注映射到抽象索引，历史不断累计；街道边界由行动序列隐含，不在新街重置键。下一次命中后，`Shadow::real_action` 根据真实底池、跟注价格和合法加注范围映回实际动作，`Dist::push` 合并相同动作的概率。

本轮实际发生 **45 次菜单外下注**。其中轨迹 8、ply 1 在翻前映射后命中真实策略，输出包含合法 RaiseTo(477/616/753/1029/10000)；轨迹 2、ply 22 在河牌映射后真实缺失，默认回退为 Fold。**映射能工作不等于映射后都存在策略。** 其他 418 个 after-off-menu 查询没有足够缓存，未伪造概率。

日志 `preliminary_*` 是 keep_in_step 修正前的候选映射，不能称为最终映射；`post_history` 是实际 Shadow 更新后的键。当前 40 条轨迹没有发生 desync。另用上游状态逻辑做单测：合法连续最小再加注可超过抽象表示能力，触发 reason=4，后续合法行动仍不能解除该锁定。该单测不使用模型记录，也不计入 40 条轨迹。

## 3. 192 个探针重新分类

| 街道 | 命中 | 真实缺失 | 数据不足 |
|---|---:|---:|---:|
| Preflop | 48 | 0 | 0 |
| Flop | 35 | 13 | 0 |
| Turn | 0 | 48 | 0 |
| River | 0 | 48 | 0 |
| 合计 | **83** | **109** | **0** |

每个探针的 history、桶、key、动作菜单、当前底牌和可见公共牌均与原始记录一致；全部真实索引/字节重新独立解码，再实际调用原生 Compact 和 BlueprintPolicy。查找前证明完整候选键区及记录所需页面已验证，稀疏文件的未获取区域不能参与查询。

已命中记录中，外部脚本有 **47 次选择概率为零的动作**；这些仍是 FOUND，不能计作缺失。所有查询的真实概率、包装层输出、索引位置、偏移及回退来源见原始 JSONL。

## 4. 40 条连续偏离轨迹

八类脚本各 5 条：Limp 后河牌偏离、翻前非典型加注、Open 后冷跟、翻牌连续 Check 后转牌偏离、翻牌下注路径改变、转牌偏离、河牌多人下注、翻牌/转牌/河牌连续偏离。

每条从合法六人桌 100BB 完整发牌产生，按原引擎走到结算，固定原先可用的牌序种子，没有按命中率重选牌。座位 2 为外部人类席位，允许菜单外下注；其他五席在每次行动前探测实际模型/包装层，但行动继续由公开、合法、预定的 Check/Call 脚本推进。

**这 40 条是诊断轨迹，不是 40 手纯 Blueprint 闭环对局。** 缺数据时不调用包装层，不把 false 假装成模型缺失，也不替换成随机/Teacher 策略。脚本行动明确标为 external，不冒充模型建议。所有查询输入仅含当前行动者底牌及已公开信息；其他隐藏底牌和未来公共牌只在离线引擎中生成、结算。

| 街道 | 五个 AI 席位待测数 | 命中 | 真实缺失 | 数据不足 |
|---|---:|---:|---:|---:|
| Preflop | 200 | 32 | 0 | 168 |
| Flop | 220 | 18 | 9 | 193 |
| Turn | 230 | 0 | 28 | 202 |
| River | 230 | 0 | 12 | 218 |
| 合计 | **880** | **50** | **49** | **781** |

另有 160 次外部人类行动，共 1,040 条状态记录、40 个零和结算。源码中显式检查每个包装层输出及脚本动作的合法性、每步 60,000 筹码守恒和终局效用零和；本批非法动作/结算守恒错误均为 0。

49 次真实缺失实际返回 42 次 Check、6 次 RaiseTo(450)、1 次 Fold；没有观察到均匀随机或 Teacher 回退。新轨迹中另有 29 次已命中策略的零概率动作被外部脚本选择，仍不计缺失。

781/880（88.75%）数据不足，全部首先缺在目录页，涉及 **752 个不同的 4KiB 页，至少 3,080,192 字节**。这只是第一处缺口下界；后续键区、计数、基址及概率区还需哪些数据目前未知，不能将 3.08MB 说成补齐全部实验的下载成本。真实缺失率只能给逐街上下界，不能把 49/99 当全部新状态的无偏缺失率；上下界见 street-results.csv。

## 5. 缺失会不会恢复

两种情况要分开：

- **仅键缺失：** BpPlayer 不因此锁死，下一次仍会使用新历史与桶查询。原探针中有两次同一手“某玩家缺失、下一位玩家命中”，但不是同一个玩家恢复。新增脚本有一例同样现象。**本批没有观察到同一玩家缺失后再次命中。** 不足以证明这种恢复永远不可能。
- **Shadow 无法跟踪：** `desync` 在 observe_with 入口直接返回，没有同手恢复逻辑；新手重建 Shadow 才重置。源码及合法连续再加注单测均验证锁定。本批真实模型轨迹没有出现该状态，不能声称测出了真实 desync 发生率。

每条轨迹保存首次菜单外行动、首次确认零概率脚本行动、逐玩家逐街状态及最长连续确认缺失。部分后续状态数据不足，对恢复只能标记未知。完整过程见 trajectories-audit.json 和原始 JSONL。

## 6. 性能与重复性

以下是 **detailed-timing 版本**，单进程单条同步请求；首轮和重跑使用完全相同输入。均使用已有缓存、Windows 默认缓存策略；未清缓存。**真实物理冷缓存未测，不能把新进程首轮称为冷盘测试。**

| 192 探针 | 请求到响应 P50/P95/P99/最大，ms |
|---|---|
| 首轮，命中 83 次 | 5.857 / 7.022 / 22.101 / 22.101 |
| 重跑，命中 83 次 | 5.815 / 6.996 / 10.743 / 10.743 |
| 首轮，缺失 109 次 | 3.803 / 4.527 / 4.617 / 4.729 |
| 重跑，缺失 109 次 | 3.566 / 4.513 / 4.783 / 4.792 |

该端到端口径从父进程收到 request 到收到对应 result，包括真实页认证、独立解码、缓存字节一致检查、IPC、原生查询和必要的上游回退；不含进程启动和桶表全量加载，也不是生产应用总延迟。

首轮命中：索引 `Compact::find` P50/P95/P99 为 501.7/671.2/890.7μs；原始记录 `entry().to_vec()` 读取为 769.5/1004.3/1217.5μs。随后 `Compact::probs` 已被前两步预热，且内部还会再次查找，不能称为独立冷读取/纯解码成本。缺失根本没有概率记录可读，其 entry 计时为空而不是伪造零读取。新轨迹和其他分位数均保存在 audit JSON。

详细计时版本四个完整进程的运行时间分别为 1.312、0.918、1.246、0.972 秒；之前无 entry 分拆的四次诊断日志也保留，不能把重复测试计为更多独立轨迹。所有重复运行的分类、模型输出、包装层动作、外部行动和映射日志一致。

本轮批准窗口为 2026-11-24 20:11:45—22:11:45（中国标准时间），实际在窗口内完成。没有权重下载、收费 API 或超 RAM 压力测试。3 项 Python 分类测试、3 项 Rust Release 测试通过；另经独立审查和保存真实页的再次解码。

## 7. 交付与复核

本次分支 `experiment/sharingan-offblueprint-v1`，基点 `bbb427b59d2302019f977996464bb73cebb9b5ab`。源代码位于 verification/sharingan_offblueprint；原有正式策略及上一轮文件未修改。

- evidence.tar.gz / evidence-manifest.json：本轮所有原始请求、原生输出、独立参考、时延与会话记录；包括详细计时和最初诊断两版。
- probes-audit.json：192 个探针、真实缺失回退、逐玩家连续性及性能。
- trajectories-audit.json：40 条轨迹逐街、逐玩家状态，恢复、数据缺口及性能。
- source/、source-review.json、UPSTREAM-LICENSE：固定上游源码和校验。
- sharingan-offblueprint-native.exe：Windows Release JSONL 实验驱动；不是人机练习 GUI 或独立完整模型。

在当前本机完整原始数据仍保留时，可离线复核：

```powershell
$py = 'C:/Users/Administrator/.codex/outputs/eightzoom-neural-runtime/Scripts/python.exe'
& $py -m unittest verification.sharingan_offblueprint.test_audit -v
cargo test --release --offline --manifest-path verification/sharingan_offblueprint/native/Cargo.toml --target-dir experiments/generated/sharingan-real-v1/target -j 2
& $py -m verification.sharingan_offblueprint.summarize
```

summarize 会重新认证已有真实片段、重算所有分类/原生输出对账及统计，写研究报告文件；不重新出牌或下载。依赖上一轮 genuine real-pages、固定上游源码及本轮 generated 原始日志。原生运行命令为 `python -m verification.sharingan_offblueprint.run --tag detailed-timing --mode probes` / `--mode trajectories`（重复加 --repeat）。这些命令已实际执行；为遵守本轮预算，保留 22:11:45 绝对截止和拒绝覆盖原始日志，未来不能直接再次启动。原始证据可以从归档核对，不需要购买或下载完整权重。

## 8. 六个直接结论

1. **未收录信息集：** 底层 false，默认包装层采用上游权益启发式；不是模型真实策略，也不是均匀随机。
2. **菜单外下注：** 上游有 Shadow 映射，已看到映射后真实命中；不能保证任意尺寸/历史都表示得了，也不能保证对应信息集存在。
3. **连续偏离后恢复：** 普通缺失不锁定，后续会重试；本批未见同一玩家恢复。Shadow desync 则本手不能自行恢复。
4. **哪些只能随机回退：** 本轮没有发现“只能均匀随机”的案例；已知缺失的默认实际行为是启发式。未知页面状态不执行任何假回退。
5. **是否已有足够证据直接下载完整 169.9GB：** 不建议直接跳到全量。仍缺 418 个实际菜单外后继状态的可核实覆盖；可以另行批准受限真实页增量去补齐相同脚本，本轮未执行。全量下载只能消除本地未获取数据，不会补出原模型缺失的键。
6. **是否值得六人桌人工交互：** 值得用于暴露问题的隔离诊断，但目前不能作为可靠纯 Blueprint 练习对手验收通过。应让用户看到“真实策略/上游启发式/数据不足/影子失同步”来源，不能把回退表现宣传为 SHARINGAN-2 学到的牌力。本轮没有开发或启动新界面。

**最终：机制验证 PASS；完整交互验收 INCONCLUSIVE；“任意合法历史都有纯 Blueprint 策略”已被真实反例否定。** 本轮不评估真人盈利，不自动进入下一阶段。
