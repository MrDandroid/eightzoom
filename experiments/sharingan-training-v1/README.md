# SHARINGAN Training Reproduction V1 — FAIL

已经真正使用 Poker Sharingan 公开训练器，从头训练出三个种子的自有策略，并验证保存、恢复与导出。
两个独立合成对手来源有小幅改善，但冻结总体收益显著退步，三个种子都明显弱于固定弃牌/免费过牌，本轮没有通过晋级。
目前不建议租服务器扩大训练：本机已能运行该规模，尚未证明增加算力能解决当前策略退步。

## 执行范围与真实成果

- 基点：`42e628318040a4a5604042820f351c659f1b8212`，独立分支 `experiment/sharingan-training-reproduction-v1`。
- 固定[上游提交](https://github.com/markokraemer/poker-sharingan/tree/6a11d9b4e44e4819ed5eacb53552118ed1374f1b)。沿用已经验证的Windows文件映射/随机读兼容层，编译原版 `pluribus` CLI 并执行16次迭代试跑；随后使用同一公开CLI源码，仅加一条只读JSON进度输出。Trainer、遗憾更新、平均策略、规则、桶表和动作菜单未改写；这不意味着整个Linux源码工作区未经任何OS适配。
- 六人桌、100BB；SB=50、BB=100、每席10,000，整数单位0.01BB；无 Ante、Straddle、抽水。翻前169类，后三街各200桶，medium菜单。不能用于 eightzoom 八人桌1/2/4及抽水规则。
- 三个种子11/22/33，每个保留20,000次迭代，合计60,000次迭代、360,000次玩家CFR遍历。另有原CLI试跑、恢复一致性诊断和一次丢弃的未提交尝试，分别列账，未冒充主训练样本。
- 每种子保存16、400、4,496、8,592、12,688、16,784、20,000共7个检查点，共21个；每个都独立导出了 `final.bin`。16是早期已训练状态，不是未训练策略。
- 三个后期模型信息集分别为 **3,543,932 / 3,593,114 / 3,541,885**。原生Compact导出每个约42MB，未筛除信息集。
- 没有使用 Teacher 标签、Teacher EV、Teacher回退或公开SHARINGAN-2策略权重训练。沿用真实公开桶表作为固定输入抽象。

训练的“一次迭代”包含六次玩家遍历；每次遍历预采样完整发牌并分支评估多个后续终局。它们不是六手实际对战。训练器只提供非终局节点计数，未提供完整已打牌局/终局叶子计数，本报告不伪造这些数量。独立评估完整牌局另行计数。

## 真实训练入口与算法调用链

| 要求 | 实际固定源码与函数 |
|---|---|
| 训练入口 | [`sharingan-1/pluribus/src/main.rs::train`](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/sharingan-1/pluribus/src/main.rs#L44)，读取规则、桶表、资源参数及恢复状态，再调用 `Trainer::run`。 |
| External Sampling | [`blueprint/src/trainer.rs`](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/sharingan-1/blueprint/src/trainer.rs)，`run -> iteration -> sample_ctx/traverse`，枚举遍历者动作，按当前策略抽样其他玩家动作。 |
| 信息集与可见性 | `Trainer::slot` 只使用当前行动者、当前街的桶和公开抽象历史；预计算的未来街桶不进入当前信息集。完整私有发牌用于离线采样与终局效用，不作为实时策略输入。 |
| Linear CFR | `Schedule::paper`、`Trainer::run`与 [`Store::discount`](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/sharingan-1/blueprint/src/store.rs)，在规定边界按k/(k+1)折扣遗憾和φ。 |
| Negative-Regret Pruning | `Trainer::traverse`；晚期以0.95概率开启，阈值−300,000,000；河牌、直接终局和遍历者弃牌等路径有明确例外。没有改小阈值来加速本轮。保存检查点中阈值以下槽位为0；未额外统计实际剪枝次数。 |
| 遗憾更新 | `Store::strategy/add_regret`，正遗憾匹配、整数舍入、−310,000,000下限和i32饱和；保留上游并行Hogwild行为。 |
| 平均策略 | `Trainer::update_strategy -> Store::bump_avg/average` 累计翻前φ；[`snapshot.rs`](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/sharingan-1/blueprint/src/snapshot.rs) 累计翻后快照。没有φ/快照证据时，上游允许使用当前遗憾匹配策略。 |
| 保存恢复 | [`blueprint/src/io.rs::save/load`](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/sharingan-1/blueprint/src/io.rs)，PLBP4索引和整数槽位；CLI另外管理progress/config/snapshot文件。 |
| 导出 | CLI `export -> snapshot::export_in_place -> io::save`；`compact -> compact_checkpoint` 输出PLCP1。导出单独加载检查点，不覆盖原训练状态。 |

真实训练日程：discount_interval=10、lcfr_until=400、prune_after=200、prune_prob=0.95、prune_threshold=−300,000,000、strategy_interval=10,000、avg_after=800。各阶段目标都使上游 `scaled_schedule` 的per_min=1，完整日程与快照间隔相同，未通过短阶段偷改预热或平均策略。

上游run回调粒度在预热后为4,096，短预算下虽snap_every=200，实际只折叠5次翻后快照。20,000迭代只触发一次翻前策略更新时点（t=10,000）。后期φ非零信息集分别仅128/430/525个，φ总质量同样为128/430/525；没有将稀疏平均计数包装为充分稳定的平均策略。

## 持久化与恢复验证

恢复需要：**原始blueprint.bin、progress.txt、config.txt、snapshots.sum（若存在）、对应桶表，以及相同种子/规则/菜单/日程。** PLBP4自身不包含全部元数据。每次迭代RNG由seed和迭代号重新派生，不依赖持久化一个跨迭代RNG对象。

`blueprint.bin` 才是原始遗憾值与φ训练状态。`final.bin`虽仍是PLBP4容器，遗憾槽已被导出概率覆盖；`final.bin`和PLCP1都不能冒充原训练检查点。公开SHARINGAN-2推理权重不能据此恢复原训练。

- 12个真实检查点加载、保存后，键/偏移/动作形状和全部整数槽位语义完全一致。
- 单线程seed777：连续训练10,002次，与10,001次后保存/加载再训练1次完全一致，包含φ更新。该诊断单列120,024次额外CFR遍历。
- 21份导出完整核对信息集身份与形状，并独立抽检 **158,474个信息集** 的φ、快照和当前遗憾匹配导出公式，通过舍入精度检查。
- 三个Compact策略各抽查4,096条实际原生find/entry，动作数、概率和为255、与导出策略量化误差均通过。
- 本轮完整评估加只读概率样例记录后重放，**3,833,856手结果文件逐字节相同**。重放不是新独立样本。

收益评估使用 `final.bin` 中尚未进行PLCP1八位量化的导出概率。`policy.plcp` 已通过量化一致性校验，但未另跑完整收益对照，不能将收益表当作该八位量化版本的精确战绩。

上游PLBP4/progress/snapshot不是跨文件事务，也不能承诺多线程Hogwild位级可重现。本实验仅发布进程正常退出后、文件完整且哈希通过的不可变阶段包。一次资源监控器在进程退出时遇到NoSuchProcess竞争，已修复；seed33未提交目录被隔离，从已提交8,592阶段恢复重跑，没有使用半成品检查点或修改训练算法。

## 独立收益：冻结总体FAIL

评估使用新的冻结发牌种子1977031933711、**16,384个独立牌序簇**。每簇相同牌序复用于六个Hero座位、三种对手机制、13个策略臂：三个训练种子×四个训练阶段，加固定弃牌/免费过牌。

合计 **3,833,856手完整六人牌局**。置信区间先在同一牌序簇内平均三个来源和六次座位轮换，再计算簇间标准误；没有把轮换、来源或模型种子当成新增独立牌序。

收益是被测Hero从开局到结算的净筹码变化；不是六席收益相加（无抽水时六席收益和恒为零）。

开发集64簇只用于方差/吞吐估计。以+25BB/100作为功效计算参考效应（不是新增晋级门槛），预计需要6,527/6,518/10,321簇。测得吞吐足够后，在正式评估前将内部4,096簇上限修订为16,384，完整冻结记录保留；未看正式结果后换牌或改门槛。

| 种子 | 早期16次，BB/100 | 后期20,000次，BB/100 | 后期−早期，95%配对CI | 后期−Fold/Check，95%配对CI |
|---|---:|---:|---|---|
| 11 | +21.65 | −67.92 | **−89.56 [−101.59, −77.53]** | **−51.66 [−63.57, −39.76]** |
| 22 | +23.78 | −74.11 | **−97.89 [−110.00, −85.78]** | **−57.86 [−69.83, −45.88]** |
| 33 | +22.34 | −73.46 | **−95.80 [−107.62, −83.98]** | **−57.20 [−69.00, −45.41]** |

Fold/Check总体为−16.25BB/100。所有数据都是本次合成对手评估，不是目标真人玩家群的盈利证明。

### 来源差异必须保留

| 来源 | Seed11 后期−早期，BB/100 | Seed22，BB/100 | Seed33，BB/100 |
|---|---:|---:|---:|
| 上游TAG/LAG同源家族 | −300.73 | −325.83 | −326.35 |
| 独立Rank/Price Tree | +8.18 | +8.06 | +12.13 |
| 独立Categorical Budget | +23.86 | +24.09 | +26.82 |

这些来源内描述性95%区间均在对应符号一侧，完整区间见independent-results.json。TAG/LAG共用上游Chen/牌力百分位生成机制，算一个来源；另外两个分别为牌力/价格阈值树和类别/累计投入预算机制，共享数学牌型计算，但没有共享训练标签或对手回应函数。三个来源全部不参与训练。

因此存在对两类合成对手的学习改善证据，**不是每一类对手都退步**；冻结等权总体仍明显失败。没有按结果重调来源权重。TAG/LAG标签也不等于已经校准真人常客。

### 尾部风险

| 种子 | 早期CVaR10，BB/手 | 后期CVaR10，BB/手 | 最差单手 |
|---|---:|---:|---:|
| 11 | −11.26 | −56.35 | 两阶段均−100BB |
| 22 | −10.70 | −56.55 | 两阶段均−100BB |
| 33 | −11.33 | −56.12 | 两阶段均−100BB |

最差10%平均值与CVaR近似，精确值在JSON中。三个种子均未通过既有2BB尾部退步容忍线；这些尾部值是描述统计，不冒充额外独立样本的置信结论。所有分布动作合法，未发现筹码守恒或结算错误。

![独立收益学习曲线](learning-curve.png)

## 学到了什么、限制在哪里

真实参数变化、遗憾更新、信息集增长和四街输出都存在；三个后期模型在未见牌序上均有真实Flop、Turn、River命中，实际概率及公开状态见real-own-strategy-examples.json。

但后期真实模型命中率为：

| 种子 | Preflop | Flop | Turn | River |
|---|---:|---:|---:|---:|
| 11 | 65.99% | 0.820% | 0.261% | 0.022% |
| 22 | 66.21% | 1.110% | 0.349% | 0.151% |
| 33 | 66.37% | 0.929% | 0.144% | 0.020% |

分母包含该街所有Hero决策，包括失同步回退。Source查询失败（键缺失或动作数不匹配）与Shadow失同步分开计数。未命中时保留上游默认权益启发式，明确记录，没有Teacher回退。因此总体收益衡量的是**新训练表＋原生运行包装层**，不能宣称单独验证了学到的翻后策略质量。早期收益也主要包含启发式行为，不能称为未经训练的模型牌力。

已证实的问题是平均策略证据稀疏、翻后泛化覆盖很低、TAG/LAG来源及尾部风险严重退步。尚未隔离证明退步唯一来自训练量、平均策略、抽象或运行回退的哪一项。导出公式和保存恢复本身已通过验证，未通过修改这些模块来追求更好结果。发现正式收益退步后停止扩大训练，没有改菜单、改阈值、训练更大模型或挑选更有利牌序。

各位置结果在independent-results.json；各街按Hero最后行动街道分组报告整手收益（Hero未行动的walk归入Preflop），仅作描述。这些分组由策略影响，不能当成局部街道EV或直接做跨策略配对归因。

## 尚未完成的比较

公开SHARINGAN-2和Teacher的完整六人桌收益对照未运行。公开模型仍只有已校验片段，不能让稀疏洞或其他策略填充完整对战；Teacher的六人桌跨引擎接口尚未完成规则对账。本轮已经触发“独立收益明确退步”的停止条件，没有继续扩展基线适配，也没有伪造C、D结果。不能声称本轮完成了全部五组收益复现。

## CPU、RAM、SSD与服务器预算

显式资源参数为16线程、6GB Store预算；训练出现容量拒绝会导致上游均匀行为，本轮所有进度记录full=false、collisions=0，没有依靠容量耗尽降级完成运行。GPU没有参与本训练。

外部0.25秒采样观察到最大工作集 **4,705,173,504字节，约4.38GiB**；快速退出作业可能漏采峰值，不能作为严格上界。65个有完整结果标记的作业累计墙钟约66.66秒、CPU采样下界481.47秒，包含评估重放、导出和检查；不包含全部开发/编译时间。源CLI在Windows上读取ps的rss列会显示0，报告不采用该列。进程I/O计数和资源原始采样全部保留，不能冒充物理设备I/O。

单个20,000次检查点约126MB、快照约31MB、Compact策略约42MB；SSD实占及完整文件清单见resources.json/models.json。当前32GB机器足以完成本轮，小规模没有表现出必须租服务器的内存障碍。

末段纯训练迭代速度约4.95–5.29万次/秒（不含加载、保存）。在同样增长率下，百万级迭代可能达到约1.7亿信息集，当前6GB配置会先遇到存储容量；这是小表区间的粗外推，未实测百万规模。不能把当前速度线性外推为达到公开模型牌力的可信时间。提高资源预算还需要重新冻结总目标对应的日程，不应静默更改现有恢复参数。到达成熟牌力所需的迭代数和总费用目前无法可靠估算。

仅供未来资源讨论：2026-11-24读取[Hetzner AX102官方页面](https://www.hetzner.com/dedicated-rootserver/ax102/)及其[官方价格JSON](https://www.hetzner.com/_resources/app/data/app/live_data_prices.json)，该页组合SKU `ROBOT_1721+ROBOT_1266` 为 **€259/月、€0.415/小时、一次性安装费€129**；8小时含安装费约€132.32，税费/Windows授权/增配以最终订单为准。硬件为7950X3D、128GB RAM、2×1.92TB NVMe；更大内存不等于可按核心数线性预测训练提速。官网原始报价和组成保存于server-price-source.json。这不是租赁建议，更不是达到牌力目标的总报价。512GB级实例等配置只能在更大存储需求得到实测后再评估。

本轮服务器支出0、额外模型API费用0，没有购买硬件、额度或安装WSL。Rust构建依赖与公开报价页面有网络获取，没有下载完整SHARINGAN权重。

## 交付文件与复现

- `models/`：三个种子的16/400/4,496/20,000检查点包；后期包附真实自训Compact策略。大包拆成≤16MB片段，**不要直接把单个part当模型**。`model-bundles.json`记录完整归档和成员校验。
- 全部21阶段的原始训练状态、独立final.bin导出、完整快照仍保存在当前机器 `experiments/generated/sharingan-training-v1/seed-*/it-*`。`models.json`逐文件给出绝对路径、大小和SHA256；没有删除旧版模型。
- `bin/pluribus.exe`为直接编译上游CLI；`bin/sharingan-train-native.exe`只增加只读进度打印；`state_audit.exe`、`independent_eval.exe`为诊断和独立裁判。
- `metadata.tar.gz`保存全部训练/资源/恢复/导出日志、冻结配置与独立检查；`final-hands.jsonl.gz`是正式原始牌局结果，SHA与重放相同。
- 学习曲线PNG/CSV、independent-results.json、independent-export-audit.json、真实四街概率样例及全部校验清单均已交付。

当前仓库根目录PowerShell，只恢复和核验，不训练：

```powershell
$py = 'C:/Users/Administrator/.codex/outputs/eightzoom-neural-runtime/Scripts/python.exe'
& $py -m unittest verification.sharingan_training.test_export -v
& $py -m verification.sharingan_training.verify_artifacts
& $py -m verification.sharingan_training.restore_models --destination experiments/generated/sharingan-training-restored --seed 11 --iterations 20000
& './experiments/sharingan-training-v1/bin/state_audit.exe' 'experiments/generated/sharingan-training-restored/seed-11/it-20000/blueprint.bin' 'experiments/generated/sharingan-training-restored/roundtrip.bin'
# 当前本机原始模型仍在，可重放同一冻结评估；它不会训练，也不增加独立样本。
& './experiments/sharingan-training-v1/bin/independent_eval.exe' 'experiments/generated/sharingan-training-v1' 'E:/eightzoom-real-v1-20261124/buckets-200' 16384 1977031933711 'experiments/generated/sharingan-training-v1/manual-reproduced-hands.jsonl'
```

恢复目录必须尚不存在。解包工具逐片、逐成员验证SHA256，已实际用后期包验证恢复成功。`final.bin`可从恢复包再用公开export命令生成；公开并行存储的物理行顺序可能变化，数学策略语义应一致。

以下为**手动新实验**的原生训练/恢复接口示例，本轮没有继续执行；初次训练的输出目录必须选择尚不存在的新路径：

```powershell
$native = './experiments/sharingan-training-v1/bin/sharingan-train-native.exe'
& $native train --out experiments/generated/manual-new-seed11 --iters 20000 --players 6 --stack 10000 --sizing medium --buckets E:/eightzoom-real-v1-20261124/buckets-200 --mem-gb 6 --seed 11 --eval-min 0
# 正常保存后，使用相同规则、种子、日程与元数据恢复；不要把final.bin替换blueprint.bin。
# 下例22000仍对应相同日程，属于另行批准的新训练；本轮未执行。
& $native train --out experiments/generated/manual-new-seed11 --iters 22000 --players 6 --stack 10000 --sizing medium --buckets E:/eightzoom-real-v1-20261124/buckets-200 --mem-gb 6 --seed 11 --eval-min 0 --resume
& $native export --run experiments/generated/manual-new-seed11 --out experiments/generated/manual-new-seed11/final.bin
& $native compact --run experiments/generated/manual-new-seed11 --out experiments/generated/manual-new-seed11/policy.plcp --threads 4 --group-gslots 0.05 --part-mb 32 --chunk 65536 --min-visits 0
```

本轮stage脚本保留原始两小时绝对截止并拒绝覆盖旧日志；不是后台自动续训服务。进一步训练/租赁必须由用户另行决定。当前Teacher练习版本保持不变，新模型不晋级。
