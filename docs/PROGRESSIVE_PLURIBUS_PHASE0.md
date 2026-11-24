# Progressive Pluribus Reproduction — 阶段0实测准备报告

日期：2026-11-24。当前分支 `research/progressive-pluribus-phase0`，起点 `499eb5c9d52ec775acfe3f23ace475c7ab6438fe`。

**阶段0准备审查完成；六人100BB基线尚未完整复现，复现结论为INCONCLUSIVE；没有证据允许进入八人100BB。** 本次没有训练、下载大权重／桶表、启动推理服务、修改正式策略或购买资源。旧Teacher继续作为现有八人练习桌默认。

## 1 七项直接回答

| 问题 | 本次结论 |
|---|---|
| 是否真正复现六人100BB？ | 尚未。完成固定版本源码审查、公开权重目录／校验清单检查和部分上游测试，未加载公开权重、未运行Blueprint对战、未验证训练恢复或搜索。 |
| 与公开结果有何差异？ | 本机没有新的公开模型收益结果，不能计算复现差值。作者公布的六人跨检查点收益不是我们的实测，更不是八人结果。 |
| 哪些可直接复用？ | 可在上游六人规则内保留牌力计算、牌张同构、200桶查询、medium菜单、训练／导出／评估工具；eightzoom可保留原Oracle、日志、配对统计和UI外壳。规则相同且单位转换经过验证才可连接。 |
| 哪些需重构？ | Linux运行环境／Windows文件映射、模型与规则清单、跨引擎公开事件接口、六人到八人的数组／位置／牌序、Straddle／抽水、精度、训练恢复事务和平均策略审计。当前只设计，没有实施。 |
| 本机能做什么？ | 已完成源码与元数据核验；原生Windows可运行上游规则／牌力／同构的Release测试。原样Blueprint目前不能原生编译。若以后准备Linux环境，32GB RAM配E盘可尝试内存映射推理和小规模验证；吞吐与P99未知，不能承诺大规模复训。 |
| 下一阶段资源？ | 最小下一项是Linux下公开六人权重的加载、纯Blueprint查询与小规模资源试跑，不必先重训。完整Sharingan规模作者报告400–500GB RAM、64核／576GB机器、约8天；不是本机或云端实测。报价情景见第8节，未采购。 |
| 能否进入八人100BB？ | 不能。六人推理、平均策略／恢复、独立学习与收益复现尚未验收，按要求停在阶段0。 |

## 2 来源固定与模型检查

本地复用目录：`C:/Users/Administrator/.codex/cache/eightzoom-research/poker-sharingan-main`，原有约6.3MB源码压缩包没有重复下载。缓存是解压源码，不包含`.git`，因此本次通过GitHub公开tree核对Git blob，而非在缓存中假装运行`git rev-parse`。

- GitHub实时main：`6a11d9b4e44e4819ed5eacb53552118ed1374f1b`。
- **422/422个源码／资料blob与该提交一致**，递归tree没有截断；详情`source-cache-verification.json`。
- SHARINGAN-2 Hugging Face revision：`c97c4736260db5b34d5e6ebd0a1544fccb401cf1`。
- SHARINGAN-1 revision：`7cc90baa6c4350692668dd70e29601d5590a0d71`。
- 获取了两个模型仓库的公开目录、README、整文件与分片校验清单。**没有获取实际权重和bucket payload，因而不能声称这些权重的SHA已由本机验算。**

| 文件 | 公开目录记录大小 | 状态 |
|---|---:|---|
| SHARINGAN-2，7片合并 | 169,906,172,488 bytes，约158.24GiB | 仅元数据与期望校验和 |
| SHARINGAN-1，5片合并 | 124,681,168,783 bytes，约116.12GiB | 仅元数据与期望校验和 |
| buckets-200.tar，两版共享 | 276,817,920 bytes，约264MiB | 仅元数据与期望校验和 |

SHARINGAN-2整文件期望SHA256：`0f57b29605cb0fc5f2ecf4c1fcb266df6321d8459784b1577a30d54bb94c5b8f`；SHARINGAN-1：`2a4484f6fabf61470a67c941552f5a97c6f6474e14ea010ef94a41d7b5861300`；桶tar：`72c46597e63c6a245037d65989e72e8d03e76078aa758f149a9b2c61694227bc`。

两版模型加在一起约274.36GiB；若保留下载分片再合并，临时占用接近548.71GiB，另加桶表、构建和日志。E盘空间容得下这一流程，C、D盘当前各自都放不下一份完整SHARINGAN-2。下载SHARINGAN-1时必须筛选`sharingan-1.plcp.part-*`，仓库还有A/B/C其他大权重，不能整仓无筛选下载。

PLCP1是量化后的可出牌策略，不是神经网络，也不是PLBP4训练状态。公开目录未提供这两版模型对应的完整PLBP4＋PLSA1＋进度状态，不能从PLCP1直接恢复原训练。

## 3 六人规则与动作抽象：代码证据

以下路径相对于固定上游源码；报告末尾链接使用固定commit，不使用可漂移的main。

| 项目 | 源码及语义 |
|---|---|
| 玩家／单位 | `engine/nlhe/src/lib.rs:41,68–86,171–197`：最多6席，默认10,000整数筹码、SB50、BB100，即100原始BB；无Ante／Straddle／抽水字段或扣取路径。 |
| 行动顺序 | 同文件8–23、194–197、332–350：0=SB、1=BB、最后席=BTN，翻前从2开始，翻后从0开始并跳过弃牌／全下席；HU另设BTN=SB。 |
| 加注 | 98–115、356–406：RaiseTo为本街累计投入，最小加注保留上一完整加注增量；短全下不单独重开，**多个短全下也不累积重开**。 |
| 结算 | 425–482：按贡献层划主边池、弃牌者无获胜资格；未匹配部分在终局以单人贡献层退回；净收益零和；整数平分余数从BTN左侧逐一分配。 |
| 动作金额 | `engine/nlhe/src/abstraction.rs:159–186`：按底池加封顶call后的比例算raise-to，f32 round，合法区间夹取并去重。须复现这个原舍入顺序。 |
| medium菜单 | `arena/bench/src/bp.rs:78–91`：翻前8个初始比例，后续加注分层缩小；Flop比例0.33/0.5/1，Turn/River为0.5/1，后续为1；含all-in，街加注上限4/3/3/3。精确比例在代码，不可换成eightzoom菜单后声称同一模型。 |

### 与最终eightzoom规则的明确差异

1. 当前eightzoom练习桌走`candidate/src/engine.rs`的`new_zoom8`分支，固定8席并强制UTG活Straddle。同文件另有支持2–6席普通NLHE的`Hand::new/new_with_stacks`构造器，可以作为未来对账候选，但本次未验收它与上游完全等价。阶段1先保留上游独立六人引擎，不偷偷改练习桌规则冒充复现。
2. 上游100整数单位／BB，eightzoom200 ticks／BB；相同无抽水规则时，一上游单位可表示为2 ticks，不能把Straddle改作BB基准。上游原动作粒度0.01BB，比最终0.005BB粗：奇数tick金额无法无损映射，必须显式拒绝或另开版本，不能静默取整。缩放后也不能重新舍入菜单金额改变原策略树。
3. 当前eightzoom支持累计短全下重开，上游明确不支持；不能在未对账时把两者称为同一个规则实现。
4. 抽水、Straddle、多席筹码、未匹配退款时机和自愿弃牌都存在接口／规则差异。后续按阶段迁移逐项验收；不在阶段0修正。

## 4 MCCFR、信息表示与平均策略

`blueprint/src/trainer.rs:93–166,209–251`逐个玩家进行遍历：各自抽全牌序，本玩家展开抽象动作，其他玩家按当前regret-matching策略抽样；一个外层iteration含每玩家一次遍历。不能把1830亿外层iteration叫1830亿完整独立牌局。

遗憾为整数，更新有四舍五入和上下界；`store.rs:15,225–276`的下界为−310,000,000、上界i32::MAX，正遗憾归一，无正遗憾均匀。算法是**早期LCFR折扣＋外部抽样＋后期负遗憾剪枝**，不是全程迭代线性加权、通用DCFR或CFR+。

`pluribus/src/lib.rs:34–39`按总`--iters`映射11,520“论文分钟”：早期每10单位折扣，400单位前结束；200单位后95%玩家遍历尝试剪枝，阈值−300M，River和终局分支等例外；800单位后开始翻前φ采样。实际公式与分支须在下一阶段单独数学验证，源码能读到不等于已验证正确。

信息集为完整**抽象动作下标历史哈希＋当前街牌桶**，`trainer.rs:104–110`、`store.rs:41–47`、`engine/nlhe/src/abstraction.rs:190–207`。不保留过去私人桶序列；也没有把规则、席数、筹码、菜单、桶版本写入策略键的独立命名空间。不能因八人状态碰巧命中六人键就认定可迁移。

牌桶：`abstraction/src/tables.rs:38–89`、`pluribus/src/lib.rs:14–23`。翻前169类，翻后分别使用`[2,3]`、`[2,4]`、`[2,5]`同构索引；发布配置为每街200桶。Flop/Turn用权益直方图EMD聚类，River用对8个对手类的OCHS向量；不是eightzoom旧made/draw手工桶。桶数从文件读取。构建器默认200万采样，文档重建命令显式20万，**重建表不自动等于发布表**。

**平均策略必须分开解释：**

- Preflop：定期独立φ采样计数，归一后出牌；零φ使用当前遗憾策略，见`trainer.rs:169–215`。
- Postflop：每200单位累计当前策略快照，`snapshot.rs:106–120`把255×概率取整累加到饱和u16；对覆盖行归一，未覆盖行回当前策略。
- PLCP1：最终再量化到总和255的字节概率，`compact.rs:1–28,445–502`。这是φ＋有限快照平均＋当前策略回退，不能称为精确的每迭代realization平均。
- `compact --min-visits`并非所有街通用访问门槛，复现用0，记录各类回退占比。需独立检查φ／快照覆盖、量化误差和回退，不能以“平均策略文件存在”替代验证。

### 保存恢复尚不能认定完整通过

`pluribus/src/main.rs:68–89,140–160`依次保存checkpoint、重命名snapshot、写progress；单文件tmp+rename不构成三文件原子事务。恢复会按arena裁剪快照覆盖，但没有恢复配置一致性验证，且会覆盖`config.txt`；不存在checkpoint时`--resume`会开始新训练。更改`--iters`还改变后续快照间隔，不能假定早期阶段过后就完全无影响。同种子多线程更新也不保证逐位重现。

这些是已识别的审计风险，不是已经执行故障注入、证明所有恢复都会错误或已经修复。下一阶段先验证不中断／恢复／中断窗口对照，再允许正式训练。

## 5 推理、搜索与评估接口

优先复用上游`sharingan-serve`的stateless公开历史重放接口；原模型对照先`--no-search`。每次请求仅含Hero底牌、已揭示公共牌、起始筹码和完整公开行动，服务器重放并校验，返回合法动作、概率、来源、回退原因和耗时。接口最多6席，不支持Ante／Straddle。搜索是另一个Rust模块，默认Turn/River、5秒；不是权重的一部分，也不等于eightzoom已实现3秒搜索。

内部库接口为`PolicyFactory::new_player`和`Player::observe/observe_board/dist`；`View`公开状态加本席底牌。Blueprint有影子状态／离菜单金额翻译和强度型兜底；必须区分原始键命中、翻译、失同步、搜索、fallback，不能把兜底合法动作算作策略覆盖。

`arena/bench`和`pluribus h2h`提供重复牌序／座位轮换和AIVAT。独立样本是牌序均值，不是同副牌的轮换手数。H2H有3+3、1vs5、反向1vs5三个格式；CLI的`--deals`是每格式独立牌序数。

AIVAT代码只在约定的公开概率和估值条件下讨论无偏；cards模式实际上只校正最初发牌，不是所有公共牌节点。整数零头和部分估值的分数平分也需对账。迁移Straddle／抽水后必须重新验证，不能把六人零和估值器无修改用于八人抽水。

避免误执行：`search/examples/eval.rs`在缺少bp-cache时会训练；`scripts/eval_checkpoint.sh`包含远程构建、传输、清理和exploiter训练。本轮未调用它们。

### eightzoom桥接设计（未实现）

保持上游独立进程、独立6p profile，不把六人权重塞入当前八人练习服务。版本清单包含源commit、模型SHA、席数、原始BB／tick、逐席筹码、BTN／位置映射、Straddle／Ante／rake、短全下重开、零头规则、菜单／桶／翻译版本。

公开事件包含hand_id、单调sequence、街、actor、动作、raise-to整数金额及已揭示board；引擎私有底牌与未来牌序不进入策略请求。返回完整合法分布、抽样种子、来源／miss／desync、端到端耗时。终局对账逐席投入／退款、主边池资格、rake、零头、净ticks并检查`sum(net)=-rake`。配置不匹配、奇数tick不可无损换算或6席模型收到8席状态必须拒绝。

现有`candidate`与`probe`不是可以随便互换的引擎副本。接口及日志固定引擎版本，独立Oracle作数学参考；Teacher只在其匹配的八人规则内保留，不直接拿来当六人基线真值。

## 6 本次实际执行结果

| 实际命令／检查 | 结果 | 墙钟／采样峰值进程树RSS |
|---|---|---|
| GitHub blob核对 | 422/422一致 | 文件／网络审查未单独计CPU峰值 |
| `cargo check --locked -p blueprint`，原生Windows | 退出101，14个编译错误，Unix FileExt／fd／mmap接口 | 4.391秒／约573MiB |
| `cargo test --locked -p cards -p iso -p nlhe` | cards9通过；iso4通过3失败，随后停止，不能声称nlhe也运行了 | 5.046秒／约737MiB |
| `cargo test --release --locked -p cards -p iso -p nlhe` | 44通过，0失败 | 38.813秒／约1.41GiB |

三次构建／测试累计48.250秒；CPU采样下界120.734375秒，峰值1,514,090,496 bytes。独立target目录位于`experiments/generated/progressive-pluribus-phase0/target`，未覆盖任何eightzoom程序。计量器自行限定本阶段构建／测试900秒、4GiB进程树RSS，不是用户批准的新训练预算。

Debug失败定位于`engine/iso/src/lib.rs:124`的u64组合数表加法。[2,3,1,1]路径的max_suit为720720，构造到`C(n,4)`时n=145057已经超u64；Release关闭溢出检查后44项测试通过。发布桶查询使用[2,3]/[2,4]/[2,5]，后者max_suit为36036。**这解释已观察到的配置差异，不是证明所有溢出均无害，也不是证实公开权重错误。** 未修改源码或关闭测试配置来冒充原测试通过。

本机实查：Intel Core Ultra7 265KF、20核／20逻辑处理器、34,052,079,616 bytes物理RAM（约31.71GiB）；采样空闲约9GiB，会随其他程序变化。RTX4080 16,376MiB存在，但上游本路线是Rust CPU／内存策略表，不能把16GB VRAM加到RAM作训练容量。C盘空闲约148.8GB、D约143.9GB、E约1.283TB。WSL命令返回未安装，Docker／bash不在PATH；没有安装系统组件或重启。

没有实际模型加载，因此模型加载RSS、查询P95／P99、有效训练遍历速率和完整评估耗时均为**未测**，不能拿48秒小测试外推。源码／文档／网络审查不在三次子进程CPU计量中；保留证据的观察窗口不等于研究人员纯工作时长。

## 7 最小复现计划与阶段闸门

下一项仅建议**六人公开权重的Linux纯Blueprint复现**；本轮没有执行。

1. 准备Linux／WSL2环境，保持独立目录；锁源码、Rust／构建profile、线程、桶、菜单、翻译参数。先解决／界定已有测试失败与Windows依赖，暂不改多人算法。
2. 在E盘准备足够空间，筛选下载分片，逐片＋合并SHA检查；读取真正的桶meta与每街文件，不能以README的“200”替代文件核验。
3. 先只加载SHARINGAN-2，关warm、关搜索，采集启动RSS、page faults、少量查询端到端延迟和来源诊断。32GB内存映射只代表可能运行，不代表吞吐合格。加载失败或严重抖动先报告，不以替代小模型冒充同一基线。
4. 固定六人100BB无Ante／Straddle／rake；先小规模查询及重复牌序流程检查，再依据本机方差／吞吐冻结正式比较N、预算、主要指标、等效或差异容忍标准。200副牌只能验证流程，不能证明牌力复现。
5. 对照SHARINGAN-1时只下载该模型必需文件。原作者三格式比较为每格式400万独立牌序；如果预算不足，不声称复现其窄区间。公开两版同一run不是三个独立训练种子。
6. 若还要宣称完整训练流程复现，必须追加已知答案博弈、φ／snapshot／fallback、故障恢复，以及多个独立训练种子的未见收益学习曲线；使用tiny菜单或小样本通过只能算部分工程验证。此项需要独立明确预算，不在当前阶段0运行。

只有六人工程／算法／学习／独立收益全部达到预先冻结标准，才允许阶段2八人100BB。后续严格按照用户确定的席数→深度→Straddle→抽水→混合筹码顺序验收。精度、重开规则、信息键／manifest兼容性也要显式处理，不能夹在某次迁移中不披露。没有跨六八人合理状态映射时，记录迁移臂不成立，不强行复制权重。旧紧凑候选的25BB/100门槛没有被自动挪来当六人公开结果复现标准。

## 8 资源与费用：参考报价，不是采购

**目前不需要购买API、GPU或服务器。** 下一项最小运行先考虑已有机器＋E盘＋Linux环境；本轮不安装、不下载大文件、不启动下一项。

作者文档的完整medium训练示例使用`--mem-gb 460`，描述64核／576GB机器、约8天。这个规模本机32GB无法容纳；增加GPU显存不能解决表格存储问题。没有本机有效训练吞吐，不能据核心数线性算出可靠工期。

为避免用想象价格讨论，读取AWS官方公开Linux共享租户N.Virginia价目，发布2026-11-23T17:10:05Z，本次读取2026-11-24；原始价目及筛选结果在`aws-official-price-raw.json`、`aws-price.json`。没有调用付费API、开户、申请配额或启动实例。

| 参考情景 | 配置／算价 | 明确边界 |
|---|---|---|
| 可选云端资源试跑，当前未授权 | r7i.12xlarge，48vCPU／384GiB，$3.1752/小时；2小时计算$6.3504；1,000GB gp3按$0.08/GB月约$80/月，按30天算2小时约$0.2222；合计约$6.57 | 仅2小时试跑预算算例，不承诺在2小时完成正式收益复现。 |
| 完整训练容量参考，当前未授权 | r7i.24xlarge，96vCPU／768GiB，$6.3504/小时；2,000GB gp3基础约$160/月 | 96vCPU不是作者64个物理核心；CPU／IO不同，工期未知。 |
| 若假设恰好8天／16天，非实测 | 上述计算约$1,219.28／$2,438.55；对应基础存储约$42.67／$85.33；合计约$1,261.94／$2,523.89 | 8天引用作者、16天为敏感性算例，均不是预测保证。冻结全部检查点可能需要更多磁盘。 |

报价不含税、网络出口、额外IOPS／吞吐、IPv4、快照、下载与构建时间、任务结束后继续保留的磁盘等费用。基础gp3 3,000IOPS／125MiB/s可能拖慢随机查询与数百GB检查点保存；不以基础价格保证作者性能。真正租赁前还需确定账户／区域／可用性／配额、短资源测试和完整停止预算，等待批准；当前没有此授权。

## 9 命令、证据与结论边界

本次实际Windows命令（源码只读，target隔离；完整argv／退出码／日志见账本）：

```powershell
$src = 'C:/Users/Administrator/.codex/cache/eightzoom-research/poker-sharingan-main'
$target = 'C:/Users/Administrator/.codex/worktrees/universal-zoom8/Zoom8-Decision-Audit-V1/experiments/generated/progressive-pluribus-phase0/target'
Push-Location $src
cargo check --locked -p blueprint --target-dir $target
cargo test --locked -p cards -p iso -p nlhe --target-dir $target
cargo test --release --locked -p cards -p iso -p nlhe --target-dir $target
Pop-Location
```

将来阶段1获得相应执行范围后，在Linux上使用的命令模板；**本轮未运行，所需文件未下载**：

```bash
# checkout固定源码commit，不使用漂移main；在独立Linux源码目录运行
git checkout 6a11d9b4e44e4819ed5eacb53552118ed1374f1b
cargo build --locked --release -p pluribus -p bench
cargo build --locked --profile serve -p sharingan-serve

# 文件先按固定HF revision下载、筛选、验片／合并SHA、解桶，并记录所有参数
# 先纯Blueprint，禁止warm，不开启搜索
./target/serve/sharingan-serve --blueprint /data/sharingan-2.plcp \
  --buckets /data/buckets-200 --sizing medium --no-search --warm=false \
  --model-id sharingan-2 --bind 127.0.0.1:8768 --no-auth

# 示例200副牌只做流程与资源检查，不是作者收益复现
./target/release/pluribus h2h --a /data/sharingan-2.plcp --sizing-a medium \
  --b /data/sharingan-1.plcp --sizing-b medium --buckets /data/buckets-200 \
  --players 6 --deals 200 --threads 4 --seed 1 --out /data/h2h-smoke.json

# 正式三格式收益比较的N必须先冻结；作者参考为每格式4000000副牌
```

文档训练／恢复／导出命令仅供审查，**不是当前授权命令**：

```bash
./target/release/pluribus train --out /data/run-medium --buckets /data/buckets-200 \
  --stack 10000 --iters 183000000000 --sizing medium --players 6 --mem-gb 460 \
  --checkpoint-min 360 --seed 2019 --eval-min 60 --eval-deals 2000 --eval-threads 8
# 恢复是在原配置原路径上追加 --resume；必须先验证四个状态文件与配置一致
./target/release/pluribus compact --ckpt /data/run-medium/blueprint.bin \
  --sums /data/run-medium/snapshots.sum --out /data/C.plcp --min-visits 0 --threads 4
```

上述是现存源码／文档配方，不证明历史发布run的完整配置与当前配方逐位一致；历史线程、分段目标和原始完整状态没有由本机重建。原作者公开3+3结果+5.09±1.16 **mbb/game**应换算为+0.509±0.116 **BB/100**，并非+5.09BB/100。作者另公布了对最终模型有大幅正收益的冻结攻击者；模型公开、训练规模大都不等于不可利用或真人超人类。

来源：

- [固定源码](https://github.com/markokraemer/poker-sharingan/tree/6a11d9b4e44e4819ed5eacb53552118ed1374f1b)
- [训练配方](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/docs/TRAINING.md)
- [平均策略／量化／加载实现](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/sharingan-1/blueprint/src/compact.rs)
- [模型说明及限制](https://huggingface.co/markokraemer/sharingan-2/blob/c97c4736260db5b34d5e6ebd0a1544fccb401cf1/README.md)
- [评估结果](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/docs/RESULTS.md)
- [AWS官方按需报价](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ec2-ondemand-without-sec-sel/US%20East%20%28N.%20Virginia%29/Linux/index.json)
- [EBS价格](https://aws.amazon.com/ebs/pricing/)

本轮只完成阶段0。没有将上游44项测试通过当作完整六人复现，没有把六人成绩当作八人成绩，没有以模拟收益证明真人盈利，也没有自动进入下一阶段。
