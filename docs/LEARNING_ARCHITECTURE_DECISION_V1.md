# eightzoom — Learning Architecture Decision V1

目前不应继续把现有 NFSP V1 作为主线扩训；保留其冻结模型和诊断能力，停止的是当前主线投入，不是否定整个 NFSP 或神经自我对弈方向。

主方向选择 **C：Pluribus/Sharingan 式多人 External-Sampling MCCFR Blueprint，以可复用的信息抽象和可审计的策略平均为核心**；选择的是架构机制，不是移植六人桌权重，也不是恢复旧 Blueprint 的原样扩量。

下一步只建议一个实验：**八人桌 100BB Blueprint 的信息抽象、跨牌序覆盖与完整牌局学习曲线实验**；本轮没有实现或启动它。

## 1 决策范围与证据等级

本报告基于实际工作树起点 `66fad036fbde6a9759d49e3517682d911d55aa88`，核对 NFSP 原提交 `47c53d1616451954d952c7dbcda91725bcb13330` 的保留代码/结果和 Action Value Oracle 原始结果。报告分支为 `research/learning-architecture-decision-v1`。本轮只读取源码、数据和论文，下载小型外部源码，不编译、不模拟、不训练、不修改正式策略，也不下载外部大模型权重。旧实验结果不是新独立验收结果。

规则继续使用原始 BB：SB=100 ticks=1 Chip=0.5BB；BB=200 ticks=2 Chip；UTG 活 Straddle=400 ticks=4 Chip=2BB；1 tick=0.01 Chip=0.005BB。最终八席独立 50–300BB；下一项实验仅 100BB 等筹码。抽水 5%、封顶 5 原始 BB，默认翻前结束免抽水。真实目标群为普通常客，当前没有规则匹配的真人分布数据。

证据区分为：本项目实际运行、外部源码可检查、作者报告但本轮未复现、研究推断及待检验假设。没有一种现有候选已证明能长期战胜目标玩家群绝大多数人。

## 2 NFSP 实际学到了什么

### 2.1 实现语义核对

`candidate/src/neural_multiway.rs:431–500` 按席、按整手抽取 BR/Average 模式；中间奖励为零，同一席下一次决策连接到前一动作，终局给该席整手净收益除以原始 BB。奖励包括已投入损失、退款、主边池和抽水。Fold 的整手价值不能一律写成零。

`neural_multiway/training.py:47–109` 使用合法动作 Mask 的 Double DQN：online 选下一动作、target 取值、终局不 bootstrap，当前 gamma=1。奖励除以 100，Q 报告乘回 100BB。所有行为进入 Replay，仅 BR 模式行为进入 Algorithm R Reservoir；Average 用交叉熵拟合历史 epsilon-greedy BR 行为，不是拟合当前贪心 Q。配置 eta=0.1、epsilon 0.4→0.06，Replay=20,000、Reservoir=100,000。

`candidate/src/neural_multiway.rs:131–198` 和 `neural_multiway/model.py:56–75` 确认输入有自身底牌、当前公共牌、八席公开状态和完整公开历史；牌张使用原始花色 ID，没有强制全局花色等价性。历史虽未截断，但被 GRU 压缩，不能据此宣称网络有效利用了全部历史。

### 2.2 学习改善真实存在，最终实力仍不足

下表引用原始三种强制独立来源子集，便于与此前报告一致比较：2,304 个独立牌序簇，每版 110,592 手 Hero 完整牌局。数据来自 `experiments/neural-multiway-v1/final-result.json` 的 `mandatory_original_three_sources` 和 `positive_learning_evidence_original_three`。

| 种子 | 100万阶段净 BB/100 | 相对同种子10万阶段改善，95%配对区间 |
|---|---:|---:|
| 11 | −434.59 | +93.19 [59.24, 127.14] |
| 22 | −458.69 | +117.33 [84.59, 150.06] |
| 33 | −408.95 | +192.07 [159.56, 224.57] |
| Teacher | +180.28 | 普通对照，不是动作真值 |
| 固定弃牌／免费过牌 | −32.34 | 描述性安全对照，不是训练种子 |
| 随机合法策略 | −599.44 | 同一有限菜单 |

三种子共 3,000,007 个决策转移、184,221 手训练牌局；不是 300 万手。六来源总体也有跨种子正向改善，但其中部分来源共享机制，不能冒充六份完全独立证据。六来源最终每版 221,184 手、4,608 簇，旧全局结论仍为 INCONCLUSIVE，只有种子33通过全部内置可行性子门槛。以上只说明学习从很差改善到较差，不能支持直接训练到1000万。

### 2.3 已证实、支持但未确认、尚无证据

| 判断 | 等级与依据 |
|---|---|
| Q 有绝对值校准错误，也有动作排序错误 | **已证实。**12个目标对齐、立即终局题中，三个100万Q均6/12正确：六个必胜题Call正确，六个公共皇家同花顺平局题却全部Fold；Q MAE依次52.50、48.40、40.41BB/动作。不能以正比例缩放解释所有排序错误。 |
| Average 未保留全部有效选择 | **已证实。**六个必胜题中Q均Call，Average仍分配Fold概率；期望机会损失依次50.99、122.34、45.95BB/题。它可能反映旧Q、探索、历史混合、拟合及泛化，尚未证明是监督代码错误。 |
| Average 是唯一问题，直接改用Q即可 | **被现有反例否定。**普通条件河牌中Average机会损失反而小于贪心Q；不能整体替换。 |
| 花色结构泛化不足 | **已证实存在反例。**种子11在保持战略结构的全局换花色后，三个原本正确的必胜Call变成Fold。规范化表示能消除这类人工花色标签差异，但能否提高整桌收益尚未验证。 |
| 奖励口径、单位或Double DQN目标接线是主因 | **当前检查不支持。**3,072条抽查目标与独立重算一致，留存动作无非法标签；97/97终局效用和抽水对账一致。不是穷尽证明，不能宣称训练器绝无错误。 |
| 表示、稀疏覆盖和非平稳训练对手共同影响Q | **有证据支持，贡献未分离。**原始花色输入、稀疏状态、历史混合和有限训练均可解释部分现象，没有受控因果分解。 |
| 牌面完全没有被利用 | **不成立。**确定值题屏蔽牌面会损害Q；有效利用与可靠泛化是不同要求。 |
| 行动历史稳定增加收益 | **尚无稳定证据。**现有跨种子结果混合，静态屏蔽还可能产生分布外输入。 |
| 当前Q是可靠最佳回应，或现有策略接近均衡 | **尚无证据。**独立收益改善不能替代最佳回应正确性、低可利用性或多人均衡证明。 |

Oracle 普通河牌是固定范围及回应下的条件 EV，不是未知真人的唯一正确动作。48个精确河牌状态中33个最优动作随条件变化；不得把这些变化全部归为Q错误。Flop/Turn参考固定了Hero后续Check/Call，更不能直接当作最优BR真值。原始边界见 `docs/POKER_ACTION_VALUE_ORACLE_V1.md`。

若将来重新考虑 NFSP，最小合理改动是一次保持花色关系的通用规范化表示对照，并分别检查Q排序和Average对其真实历史目标的拟合；不是添加“皇家同花顺必须Call”等手牌规则。当前没有证据支持改写奖励口径、扩大网络或单纯增加样本能解决主要问题。本轮不实施这一支实验。

## 3 外部源码与论文审查

外部源码先查本地。`D:/Texastest/noregrets` 只有指向上游的 `.git`，没有有效 HEAD 和可审源码，不能当成已下载并审查的完整实现。新增研究缓存位于 `C:/Users/Administrator/.codex/cache/eightzoom-research/`，不进入生产依赖。

### 3.1 Poker Sharingan / SHARINGAN-2

源码固定为 [6a11d9b4e44e4819ed5eacb53552118ed1374f1b](https://github.com/markokraemer/poker-sharingan/commit/6a11d9b4e44e4819ed5eacb53552118ed1374f1b)，Apache-2.0。Git clone遭连接重置后使用源码ZIP，ZIP提交标识与GitHub提交页一致；不是根据README推断实现。

| 实际检查位置 | 实现及对本项目的意义 |
|---|---|
| [blueprint/src/trainer.rs:106](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/sharingan-1/blueprint/src/trainer.rs#L106) `slot`、`traverse`、`iteration` | 信息集为完整抽象下注历史哈希＋**当前街**手牌桶；自己枚举动作、他人抽样、终局效用回传，早期Linear折扣和负遗憾剪枝。不是神经网络策略，也不是固定脚本标签。 |
| [abstraction/src/tables.rs](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/sharingan-1/abstraction/src/tables.rs) `build`、`cluster`、`bucket` | 花色同构索引；Flop/Turn按最终权益分布聚类，River使用对手簇权益向量。200桶有特征和聚类依据，不是随机取模。使用单挑权益原语不等于已验证八人范围／抽水特征。 |
| [blueprint/src/snapshot.rs](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/sharingan-1/blueprint/src/snapshot.rs)、[compact.rs:446](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/sharingan-1/blueprint/src/compact.rs#L446) | 翻前策略累计、翻后概率快照平均确实实现；快照未覆盖行退到当前regret matching，无正遗憾则均匀。必须区分平均策略与退回策略，不能只读取regret便称为平均。 |
| [engine/nlhe/src/abstraction.rs](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/engine/nlhe/src/abstraction.rs) `abstract_actions`、[arena/bench/src/bp.rs](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/arena/bench/src/bp.rs) | 按底池与跟注价生成尺寸、限制到合法范围并去重；另有off-tree影子状态和缺失／失同步回退。运行时回退含手工权益阈值，其效果不能计作Blueprint学会。 |
| [search/src/solver.rs](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/sharingan-1/search/src/solver.rs) `SearchParams`、`rollout` | 实际有信念更新、局部CFR和每席四类后续策略。当前默认`play_final=false`、`preflop_search=true`；旧说明中的默认最终迭代或不做翻前搜索不完全对应当前代码。服务默认关闭Flop搜索、预算5秒，不能照搬成我们的3秒实测。 |
| [engine/nlhe/src/lib.rs:41](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/engine/nlhe/src/lib.rs#L41)、[Deal::random:137](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/engine/nlhe/src/lib.rs#L137)、`payoffs` | MAX_PLAYERS=6，初始化限制2–6席；仅大小盲，未实现本项目Straddle和抽水。发牌公共牌偏移固定从第12张开始；仅把人数改8会与新增底牌重叠。支持部分不等筹码配置，不等于混合筹码策略已训练验证。 |

其当前街桶避免了我们旧键中跨街私人桶路径的乘积，但会引入牌面信息的 imperfect recall；保留完整抽象下注历史也仍可能有组合爆炸。**这是可以检验的工程取舍，不是免费且无损的泛化。**

SHARINGAN-2 权重库版本为 `c97c4736260db5b34d5e6ebd0a1544fccb401cf1`，公开文件清单没有足够的训练源码提交／完整配置日志来独立确认与当前源码逐项一致。未下载或运行权重。[固定模型卡](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/model-cards/sharingan-2/README.md)标记六人100BB、单次训练C、1.83e11迭代、约169.9GB压缩策略、145亿信息集；[训练说明](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/docs/TRAINING.md)要求约400–500GB内存，使用64核服务器。这是作者报告，不是本机测得。

[冻结攻击者记录](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/docs/RESULTS.md#L2854)中，作者运营的另一工作进程对照报告攻击者面对最终S2、无搜索时为+2465.87±74.94 mbb/game，约+246.59±7.49 BB/100，120万手、两评估种子；原始大产物留在作者机器，本轮未复现。它明确说明该蓝图仍有重大漏洞，不能称为可直接采用的可靠强AI。与早期检查点的正收益不抵消这个问题。

### 3.2 原版 Pluribus

[Science原论文](https://noambrown.com/papers/19-Science-Superhuman.pdf)和[技术附录](https://noambrown.com/papers/19-Science-Superhuman_Supp.pdf)，DOI `10.1126/science.aay2400`，2019；本轮检查算法与资源相关正文及附录，不声称取得原版完整源码。

公开机制：多人外采样MCCFR、早期Linear折扣、负遗憾剪枝、有限下注与手牌分桶；翻前平均策略、翻后策略快照平均；深度限制搜索允许每名玩家在叶节点选择多种后续策略，而非假定所有人永远遵循一套固定回应。其真实六人桌实验是当前候选家族中最直接的多人扑克实证依据，但不包含我们的八人、强制Straddle、行动相关抽水和混合筹码验证。

论文报告Blueprint用64核、8天、约12,400核时、内存小于512GB；实战28核、小于128GB，单次子博弈搜索1–33秒。因此“Pluribus能运行”不能证明本机三秒满足相同质量。2019年的144美元是当时估算，不是本项目报价。精确原版代码、全部部署参数和八人版本未公开提供；Sharingan是独立复现，不能继承其成绩。

### 3.3 NFSP 与 Deep CFR 的公开实现

论文：[NFSP，1603.01121v2](https://arxiv.org/abs/1603.01121v2)；[Deep CFR，1811.00164／PMLR97](https://proceedings.mlr.press/v97/brown19b.html)。公开代码检查选择维护中的OpenSpiel，固定提交 `4956843d7375e29a4c986425c66f897d7ac15340`；它是公开框架实现，不冒称原论文训练产物。

[pytorch/nfsp.py](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/python/pytorch/nfsp.py)的`_sample_episode_policy`、`step`、`_learn`，对应整局BR/Average混合、BR行为进入监督池、交叉熵平均策略。与本项目基本结构相符，外部存在同类方法不证明本项目训练结果已经可靠。

[pytorch/deep_cfr.py:366](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/python/pytorch/deep_cfr.py#L366) `solve` 遍历玩家；`_traverse_game_tree` 抽样chance和他人动作、枚举本方动作、回传终局收益；`_learn_advantage_network`拟合采样优势，`_learn_strategy_network`拟合迭代加权平均策略。代码人数从游戏读取，**不能说Deep CFR不能执行多人**；但其论文的双人零和、perfect recall均衡保证不能延伸到本项目。它保留平均策略网络和高方差反事实采样，切换后不会自动消除平均拟合、表示和覆盖问题。

NFSP原文大游戏证据主要是双人Limit Hold'em，其FP适用收敛类别不能覆盖任意八人抽水NLHE；近似BR和神经拟合又增加条件。Deep CFR原文大容量记忆可达每类4000万样本、逐轮重训优势网，说明“有GPU便能便宜扩到八人”没有依据；本轮未核实可用于八人预算的GPU数量或吞吐，不填造。

### 3.4 ReBeL

[论文2007.13544v2](https://arxiv.org/abs/2007.13544v2)的Nash保证与扑克实证为双人零和／HUNL。官方源码固定为 `7960a42750f3407ea9eb2c3333d4c2a7961f6df4`，本地缓存已核对Git HEAD。

[公开仓库README](https://github.com/facebookresearch/rebel/blob/7960a42750f3407ea9eb2c3333d4c2a7961f6df4/README.md)明确只发布Liar's Dice。[recursive_solving.cc](https://github.com/facebookresearch/rebel/blob/7960a42750f3407ea9eb2c3333d4c2a7961f6df4/csrc/liars_dice/recursive_solving.cc)的`RlRunner::step`交替两名玩家；[subgame_solving.cc](https://github.com/facebookresearch/rebel/blob/7960a42750f3407ea9eb2c3333d4c2a7961f6df4/csrc/liars_dice/subgame_solving.cc)编码两方私有状态信念，叶值按对手reach缩放；[models.py](https://github.com/facebookresearch/rebel/blob/7960a42750f3407ea9eb2c3333d4c2a7961f6df4/cfvpy/models.py)输出骰子手牌价值。不是公开的可配置八人扑克后端。

ReBeL把Public Belief State、价值学习和反复求解联在一起，策略网可用于求解初始化。八人联合阻断、信念相关性、每席价值及边池不是把两个belief数组改成八个便完成。论文附录E的HUNL数据生成使用90台DGX-1、每台8张32GB V100；“1张GPU＋60CPU线程”是另一个Liar's Dice实验。不能拿后者估算八人扑克，也不能把前者当成所有ReBeL实验的最低硬件要求。

### 3.5 补充方法的边界

[SD-CFR论文1901.07621](https://arxiv.org/abs/1901.07621)及[作者实现](https://github.com/EricSteinberger/Deep-CFR/blob/2e664ebbe5bf3c8f8ab56057205cbe4c2c7baeb5/DeepCFR/EvalAgentDeepCFR.py)以历史优势策略混合替代平均网络，确实针对一类平均拟合误差；代价是历史网络保存／推理。它不修正错误遗憾目标，也不解决八人规模或提供新多人均衡保证。本轮不将其增加为第二个待开发训练器。

## 4 对同一套需求的比较

下表“可实现”不等于“已验证”。任何一列都没有八人抽水博弈的通用强度或收敛保证。

| 维度 | A：当前NFSP有限修复 | B：Deep CFR式 | C：多人Blueprint，本次选择 | ReBeL式 |
|---|---|---|---|---|
| 八人一般和 | 可运行，当前已实跑；无通用Nash保证 | 遍历可扩人数，论文保证不可迁移 | 有六人实证家族；八人需独立验证 | 官方公开实现为双人，扩展工作最大 |
| 无Teacher自我对弈 | 已实现 | 采样自博弈优势标签 | 自博弈终局反事实收益 | 搜索生成策略／价值目标 |
| 相似状态共享 | 神经输入泛化，但已有结构反例 | 遗憾值网共享，有近似误差 | 花色同构＋可解释街桶共享，桶内有偏差 | PBS条件神经泛化，输入规模大 |
| 平均策略 | 历史BR行为监督网 | 加权策略监督网 | 显式reach加权累计或明示快照；不需要Average分类器 | 求解策略及历史训练目标，非单纯Average分类 |
| 后续价值 | 自举Q，目前已见错误 | 标准采样可到终局，无须先有Teacher叶值 | Blueprint训练到真实终局；以后搜索用多后续策略 | 私有状态条件价值网截断搜索 |
| 多人相互影响 | 同一完整牌局，学BR非静态对手 | 全多人状态树中采样 | 多人树及每席独立效用，不拆成单挑 | 需新多人PBS及价值／搜索处理 |
| 混合筹码 | 输入已有，当前只训100BB | 必须显式编码及重新验证 | Profile、状态／桶上下文和菜单需含筹码，不能复用100BB权重宣称泛化 | 需同时扩信念、价值、树与训练分布 |
| 无限注尺寸 | 有限菜单，离菜单需映射／搜索 | 仍须动作抽象 | 有限菜单及影子状态／后续搜索，映射可被利用 | 仍须菜单／动态树，公开骰子代码不解决 |
| 抽水 | 本机引擎终局已处理 | 使用真实每席终局效用；无双人零和保证 | 保留本机效用，不能用Sharingan零和结算 | 改变原双人零和理论条件，不可照搬安全性 |
| 几秒实时 | 网络容易满足；速度不等于质量 | 网络推理快，局部搜索需另验 | Blueprint查表快，搜索预算需完整测量 | 搜索是核心，八人延迟无实测依据 |
| 训练资源 | 本机已有实测，继续扩量价值未知 | 网络／大缓存／树遍历；无本机八人吞吐 | 小桶试验可本地尝试；公开完整规模远超当前RAM | HUNL公开规模很大；本机八人费用未知 |
| 可复用本机代码 | 当前训练／推理大部 | 引擎、编码接口、裁判；需新优势训练链 | 引擎、Profile、MCCFR骨架、持久化、裁判最多 | 主要复用引擎／裁判，新建学习搜索链较多 |
| 最可能失败点 | Q泛化／覆盖／平均行为共同限制 | 树展开与优势样本误差，Average仍有误差 | 抽象失真、历史分支、覆盖、内存、多人循环 | PBS／叶值错误与求解成本叠加，理论越界 |

抽水使参与玩家效用和等于负的、随终局变化的抽水；加入一个不行动的“庄家”也不会把问题变回双人零和。即使无抽水，八人也没有双人零和CFR的同一保证。有限博弈可以有Nash，不等于这些训练过程必然找到它；多人平均策略的乘积也不能直接当作Nash。牌面桶的imperfect recall再增加一层限制。

## 5 为什么选择C，而不是其他主线

这是研发优先级选择，**不是已证明C会优于NFSP的实验结论**。主要依据有三项：原版家族有真正多人扑克证据；本机已有可审计的多人MCCFR骨架和完整规则，无须同时增加Q自举及Average分类两个近似链；旧Blueprint已暴露可明确测量的支持失败，外部源码提供了不同的街桶／历史结构，可以用一个有限实验直接判断是否改善。

旧表格不是仅仅没训练够：`candidate/src/blueprint.rs:431–471` 把此前所有私人桶、公共纹理及下注历史累积进键，`probabilities`要求精确命中；`blueprint_mccfr.rs:289–362`虽确实更新遗憾和平均，平均访问与遗憾访问却几乎没有重合。`experiments/reports/blueprint-v1/seed0-10000-inspect.json`记录翻后遗憾行无复访，`on-menu-diagnostic.json`表明即使对齐下注菜单，翻后留出命中仍为零。因此不能靠换菜单、改MAX_PLAYERS或继续原样扩量宣称修复。完整历史与累计桶造成碎裂的解释受到代码支持，但尚未完成受控键消融，不能认作唯一原因。

不选A为主线：最便宜的花色规范化值得作为未来假设，但尚不能解释全部Q错误、稀疏覆盖和Average损失；继续无限拆修当前链不符合本轮止损目的。保留冻结NFSP作对照，不同时开发修复训练器。

不选B为主线：反事实优势目标有价值，但目前没有同规则八人收益或本机资源证据足以抵偿新优势采样、网络、缓存和平均拟合链的风险。Deep CFR不是“天然多人正确”的升级按钮。

不选ReBeL为主线：原始保证和公开游戏不匹配；多人信念与价值搜索相当于同时新增数个难题。SD-CFR也没有足够八人依据改变这个选择。现阶段无需继续扩大方法搜索。

C仍未解决：抽象后的阻断牌／坚果优势表达、历史分支覆盖、imperfect recall、多人策略循环、真实玩家适应、50–300BB迁移、off-tree尺寸、三秒搜索和大规模内存。当前手牌桶不会“理解扑克知识”；知识研究与出牌学习仍分别验证。不能承诺本机最终一定训练出战胜普通常客的策略。

## 6 只建议一个后续实验

**名称：Eight-Max Compact Abstraction Blueprint Pilot V1。状态：仅建议，未实现、未运行，本报告不授权自动执行。**

### 6.1 设计与唯一变化

保持八人100BB、1/2/4、现行抽水、整数tick、原有限下注菜单、加注上限及完整四街真实终局。复用同一个外采样MCCFR内核，两臂均使用现有`Algorithm::Linear`遗憾更新，首个实验不启用剪枝；不加局部搜索、不用Teacher标签／叶值／回退，不同时修NFSP。

实验内部只有两个信息表示臂：旧累计键与紧凑街抽象键。它们是一个训练器的受控表示对照，不是两套新学习算法。训练牌序、种子、菜单、更新变体、策略导出、预算及评估对手相同；旧键臂是重新运行的受控对照，已发布旧Blueprint另作冻结参考。先保证两种臂都能用同一小型已知答案游戏验证更新与策略导出，再比较覆盖和收益。

候选表示保留完整抽象公开行动序列、位置、合法菜单，以及区分当前筹码／投入、存活／全下、底池资格所需的上下文；私人牌面使用保持花色关系的规范化和**当前街**权益分布桶，不直接相乘此前私人桶路径。桶仅使用开发随机世界拟合，样本、质心和查询规则版本化，未见牌面按同一特征映射；不能将原始牌ID简单hash成200桶。不要从最终评估对手的隐藏底牌、未来公共牌或Oracle测试答案训练桶。

先用有上限的抽样特征／质心实现，不承诺构建原版全部牌面查表；特征生成与查询也计入成本。保留合法动态状态，不能为了命中率合并不兼容边池资格或动作菜单。遗忘旧私人桶会产生imperfect recall，不能沿用旧内核“同信息集own reach相同”的perfect-recall注释当作平均正确性证明。

为避免这个歧义，两臂统一导出预先固定遍历时点的策略快照混合：在开发冻结的训练量T的10%、50%、100%保存快照，快照权重取对应累计遍历数并归一；每席每手开始抽一个快照，该席整手坚持该策略，不是每个动作重新抽。早／中／晚阶段使用截至该阶段的快照集合；缺失行明确为均匀回退并计数。这个平均的目标是指定历史策略的混合，非宣称精确的perfect-recall CFR平均或Nash。小型可枚举的“合并旧观察”游戏必须独立核对混合后的行动分布和整手收益后才允许训练；仅通过原perfect-recall玩具不够。旧average采样pass的权重不未经验证套用到新键。

三个新种子；每臂保存早、中、晚检查点。计数分别报告根牌序、遍历者pass、决策节点、终局轨迹、regret更新和average更新。先用开发小样实测速率／内存／配对方差，再冻结相同可行训练工作量和一次新留出；不照搬NFSP的“100万决策”作为MCCFR等价规模。

### 6.2 有终点的预算建议

以下是**未来实验的上限建议，不是本轮已获批的追加机时，也不是已实测成本**：开发最多16小时；本机计算累计最多8小时，全部子进程墙钟合计计费，并另设日历硬截止。建议分配为抽象与吞吐开发1小时、两个表示臂×三个种子每个至多1小时共6小时、独立对战和统计1小时。前15分钟吞吐试跑计入该8小时；不够则缩小预定实验或INCONCLUSIVE，不自动增加。

只使用现有CPU／RAM，首个试验不需要额外API、GPU或服务器。聚合RSS限制为`min(8GiB, 开始时可用RAM−2GiB)`；当前快照约可给5.9GiB，若不够应停止，而不是自动占满系统。缓存／检查点总新增磁盘上限10GiB，不删除旧模型腾空间。GPU不是扩大表格内存的替代品。

完整Sharingan的400–500GB是外部六人规模的参考，不能给八人直接乘4/3；目前无法可靠报价最终八人训练时间、内存或服务器费用。只有试跑测到每信息集成本、分支增长和收益趋势，才能做下一次资源估算；不能现在承诺“几天必成”。

### 6.3 冻结门槛与停止条件

下列为下一实验的拟定研究门槛，应在开发结束、读取新留出前写入协议；不是修改现有正式标准：

1. **工程与数学必须先过。**独立效用／抽水／阻断、动作概率、平均累计、小型博弈、保存恢复和无信息泄漏；非法动作、结算不守恒为零。保持战略关系的全局花色置换必须得到相同键与策略。需要终局真值时必须独立于训练器核对。
2. **覆盖必须真实提高。**先冻结由独立、同菜单行为产生的一份共同公开状态探针，两臂查询完全相同的状态；不能用两种策略自己到达的不同状态作唯一分母。Flop/Turn/River分别至少80%的探针查询落在有真实regret更新且被导出策略快照覆盖的行；按快照混合概率计算覆盖质量并计入缺失快照的回退概率，不能取快照命中行的并集冒充覆盖率。独立牌序簇等权、簇内决策归一，并另报原始查询比例、位置／行动历史分层及各自实战到达覆盖率。均匀初始化／缺失回退不计有效学习，有更新依据的均匀策略不因概率均匀被排除。80%是预算内可用性的拟定支持门槛，不是数学定理或牌力证明。所有回退单独计数；不得偷偷用Teacher或手工权益规则填补。
3. **独立收益必须随训练改善。**拟定实用学习幅度为25BB/100，专指很弱的早期／旧键对照，不是Teacher替换标准。至少两个种子的晚期相对早期、以及候选相对同工作量旧键，点估计达到该幅度且完整牌局配对收益95%区间下界高于零；报告全部三种子及每来源，不挑胜者。固定弃牌／免费过牌、随机、Teacher、旧Blueprint和冻结NFSP均保留对照。晚期仍可靠弱于弃牌对照时，不得以命中率提高宣称路线可用。
4. **保留既有风险／晋级层级。**研究可行性沿用NFSP冻结协议的CVaR10下降不超过5BB、单来源损失容忍25BB/100及其原比较对象，不转称Teacher晋级线。正式Teacher替换仍须至少+3BB/100、配对区间下界>0，并通过既有松凶／尾部／3秒标准；旧河牌晋级协议中CVaR10下降2BB、松凶区间下界−15BB/100、最差单手恶化25BB等更严门槛不能被研究门槛覆盖。进入正式全桌晋级前按适用协议锁定对象和口径，不能混用容忍度。
5. **统计功效先检查。**用开发方差和实测速率，按真实改善50BB/100、点估计至少25且95%下界>0这个组合门槛，计算达到80%功效的独立簇数；预先指定主要对比及多重比较处理。不能在真实改善恰为25时，声称观察值也至少25的概率可达80%。若8小时内不足以识别该规划量级，最终只允许INCONCLUSIVE，报告实际最小可辨差异和所需成本。这个可行性实验可以发现远大于3BB/100的改善，但不因此具备判别+3Teacher提升的精度；正式晋级需要单独足够功效和相应授权，不能降低+3门槛。新留出仅一次，训练／调参不得接触，不复用旧49题、Oracle开发题或此前公开盲测作为新晋级证据。

小型正确性失败、内存／时间到顶、任一街持续无学习支持、跨种子出现明确重大退步或可观测学习停滞时，停止当前候选，不自动换桶、换牌序再测。预算内支持与收益都通过，只表示**值得扩大C路线研究**；不代表战胜Teacher，更不代表真人牌力。若高覆盖仍无完整牌局改善，记录抽象偏差／多人动态仍未解决，停止该候选而不是立即增加搜索或扩转牌。

## 7 统一 Poker AI Judge 的层级

| 层级 | 参考及现有可复用部分 | 允许的结论与边界 |
|---|---|---|
| 精确数学 | `verification/action_oracle/math_ref.py`；97项旧对账 | 指定终局的牌力、分池、退款、抽水、净效用；不评价整体打法 |
| 条件动作价值 | `oracle_core.py`、`calculator.py` | 指定联合范围与完整后续策略下的排序；需标记MODEL_SENSITIVE，不是未知真人唯一EV |
| 小型已知答案博弈 | MCCFR/NFSP旧小博弈工具及独立参考 | 检查真实适用的更新／平均性质，不将双人NashConv当八人保证 |
| 多人压力测试 | 冻结多种机制、历史策略池、off-menu探针 | 暴露特定可利用性；战胜脚本不能外推真人 |
| 完整八人独立收益 | `zoom8fit_neural_eval.rs`、独立牌序簇和冻结协议 | 同规则扣抽水收益、配对CI、来源／松凶／尾部分层；不把行动节点当独立样本 |
| 真人对照 | 当前缺少规则匹配、获准使用的代表性数据 | 未来按玩家、会话、时间留出与预注册验证；目前不得宣称已打赢普通常客 |

候选训练器不能修改评分程序和门槛，也不能用自己的Q／EV证明自己正确。共享Engine的裁判继续接受独立小数学参考检查，不能因为两个模块同用Engine就宣称完全独立。`by_street_teacher_reached`仍是到达某街牌局的完整终局收益，不是该街因果利润。

## 8 复用、资源与Research Agent

直接保留 `candidate/src/engine.rs` 的八人动作和整数结算、`eval.rs`、`blueprint.rs`的Profile／合法菜单／持久化接口、`blueprint_mccfr.rs`的可审计遍历骨架、Oracle独立参考、完整牌局配对评估、版本哈希、练习桌和日志。旧表格键／权重不等于新候选，Sharingan引擎和权重也不直接替换本机规则。

Teacher继续作为当前练习桌的既有默认版本。它自身有已发现问题，只是尚无合格替代者；Student B、Adaptive、Public History Range和河牌CFR+保持冻结研究对照，不在本轮重训／扩展。

本机已记录CPU为Core Ultra7 265KF、20核；本轮只读硬件快照RAM约31.71GiB、可用约7.90GiB，RTX4080总16,376MiB、空闲14,653MiB。旧NFSP三种子训练进程墙钟合计约4,676秒，不是总日历时间；旧完整评估约1,673秒。以上不能换算成新MCCFR吞吐。外部ReBeL和Sharingan硬件是不同游戏／规模的作者数据，不是本机测量。

Research Agent当前可通过获准的Codex读取源码／论文／日志、调用本地工具、核对结果、保存版本和形成研究假设；它不是实时出牌模型，也不是已完成的自主训练后台。仍缺少统一长期任务恢复、证据分级记忆和受限实验编排。现阶段无需先开发这些模块，继续使用现有Codex与脚本即可。本轮项目侧额外模型API调用和费用为0，没有购买额度、GPU或服务器。

## 9 本轮交付与只读复核

本轮交付是这份报告与 `experiments/learning-architecture-decision-v1/source-audit.json` 的固定源码／本地证据哈希清单。未改变训练器、正式门槛、模型、练习服务或已有实验结果；没有产生新的策略收益测量。

在仓库根目录可只读核对：

```powershell
git show 66fad036fbde6a9759d49e3517682d911d55aa88:neural_multiway/training.py
git show 66fad036fbde6a9759d49e3517682d911d55aa88:candidate/src/blueprint.rs
$r = Get-Content experiments/neural-multiway-v1/final-result.json -Raw | ConvertFrom-Json
$r.positive_learning_evidence_original_three | ConvertTo-Json -Depth 4
Get-Content experiments/learning-architecture-decision-v1/source-audit.json -Raw
git diff 66fad036fbde6a9759d49e3517682d911d55aa88 -- candidate neural_multiway models configs verification
```

最后一项应为空。本报告不附可一键误启动训练的命令：下一实验尚未实现，其机时预算只是建议。当前明确决定为**C路线、有止损的抽象与收益可行性实验优先；NFSP冻结，Teacher继续练习，真人目标尚未达到**。本轮到此结束，不自动启动后续开发或训练。
