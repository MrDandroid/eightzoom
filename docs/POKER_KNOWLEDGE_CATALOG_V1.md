# eightzoom 扑克资料清单 V1

本清单服务于八人桌1/2/4活Straddle Cash研究。2026-11-23已核对本机七个PDF，共1,809个物理页、六个书名。除出处和原书明确的赛制说明外，下列策略性内容均是文献候选，不是已经通过本项目独立验收的打法。

本轮自动提取全部页面的文本与页定位，并检查标题、目录及代表性正文；七个代表页面已渲染目视核对。这不是逐页策略审计，也没有建立生产级RAG、云端向量库或模型微调。

## 文件与实际内容

| ID | 书名 | PDF页数 | 内容定位 | 关键限制 |
|---|---|---:|---|---|
| B01 | Beyond GTO: Poker Exploits Simplified | 252 | 剥削框架、范围视角、节点锁定；含多种赛制实例。 | 案例常有特定范围、筹码和后续策略；本次仅把概念用于研究假设，不迁移表格或假定目标常客频率。 |
| B02 | Endgame Poker Strategy: The ICM Book | 348 | 锦标赛奖金效用、风险溢价与阶段性决策。 | ICM奖金结构和生存效用不进入Cash奖励函数；Cash对比段落可用于核对两域差异。 |
| B03 | GTO Poker Simplified 彩色排版版 | 254 | 通用GTO、范围/阻断牌/各街概念，含少量多人底池讨论。 | 与常规版同书且页码不同；多人均衡的绝对表述需纠正；不视为独立理论来源。 |
| B04 | GTO Poker Simplified 常规排版版 | 324 | 12章覆盖GTO、剥削、价值下注、范围优势、阻断牌、牌面覆盖和各街。 | 含特定筹码/对手范围/赛制示例，不能据其范围百分比直接生成八人Straddle Cash策略；并非完整多人体系。 |
| B05 | Mystery Bounty Poker Strategy | 242 | 神秘赏金机制、赏金阶段、覆盖关系、多人争夺及翻后调整。 | 赏金折算虚拟筹码和额外底池收益只属于该奖励结构，禁止加到本项目Cash底池。 |
| B06 | PKO Poker Strategy | 174 | 渐进赏金与ICM拉扯、范围和覆盖关系。 | 淘汰赏金、非线性奖金和相关范围是PKO专属，不充当Cash动作标签。 |
| B07 | Poker Satellite Strategy | 215 | 同额门票、卫星赛阶段与泡沫期决策。 | 门票/生存目标和锦标赛紧打结论不迁移为Cash规则。 |

B03和B04为同名书籍的两种排版。常规版324页，彩色版254页；按英文五词片段比较，Jaccard重叠约86.2%，彩色版约94.1%的片段在常规版出现。这是内容高度重叠的佐证，不是版本逐字一致证明。两份文件都保留；主引用采用B04，不能把它们计作两份独立理论证据，也不能混用页码。

## 六类知识覆盖

| 分类 | 当前准备状态 |
|---|---|
| 通用扑克理论 | B01、B03/B04可作为范围、频率、价值下注、阻断牌与研究方法的来源，需按条件验证。 |
| 常规Cash策略 | 有Cash比较和部分可借鉴概念；未确认有完整匹配本项目八人Straddle、筹码和抽水的教材。 |
| MTT/PKO专属知识 | B02、B05、B06、B07是主要专题来源。独立域保存，ICM、赏金和门票目标不进入Cash收益函数。 |
| 多人底池策略 | 有零散启发和限定场景实例；GTO书亦明确未系统覆盖多人底池，不当作八人系统解。 |
| 博弈论与求解算法 | 有通俗GTO、节点锁定内容；数学命题需原始论文核验。项目已有CFR/NFSP等论文来源记录。 |
| 机器学习与自我对弈 | 七份书中未识别出专门教材。仓库有算法文献链接和实现，尚未形成统一可检索学习资料库。 |

## 带来源与边界的知识候选

下面11条是本轮审阅形成的初始记录，不代表已经完整提取或验证1,809页知识。它们没有导入运行中的策略库，也没有转成动作权重。

### K01 用完整范围和重复场景评估决策，而非只看单手结果。

- 来源：B01：PDF物理页14。
- 适用：研究问题、复盘切片和评估设计。
- 限制：不能由一次输赢给动作贴正确/错误标签。
- 状态：`LITERATURE_HYPOTHESIS_NOT_POLICY_VALIDATED`；不允许直接导入正式策略。

### K02 图格面积和行动频率不等于组合在范围中的实际权重。

- 来源：B04：PDF物理页8。
- 适用：范围表示、组合权重和训练/评估数据解释。
- 限制：原图是简化展示；需保留组合可达概率、阻断和上下文，不能直接抄图作为全量标签。
- 状态：`LITERATURE_HYPOTHESIS_NOT_POLICY_VALIDATED`；不允许直接导入正式策略。

### K03 混合动作应按长期频率审查，而非用少量混合频率替每次动作辩护。

- 来源：B04：PDF物理页293；B03：PDF物理页228。
- 适用：评估策略分布和跨手频率。
- 限制：书中示例频率不是本项目的目标频率，也不证明本网络已校准。
- 状态：`LITERATURE_HYPOTHESIS_NOT_POLICY_VALIDATED`；不允许直接导入正式策略。

### K04 身后玩家和多个继续范围会改变抓诈唬、价值下注与下注尺寸的权衡。

- 来源：B03：PDF物理页229；B01：PDF物理页52。
- 适用：多人条件回应的实验候选。
- 限制：零散启发与特定案例，不是完整八人Cash解；不固化成一律少诈唬/多弃牌规则。
- 状态：`LITERATURE_HYPOTHESIS_NOT_POLICY_VALIDATED`；不允许直接导入正式策略。

### K05 节点锁定只在给定对手偏差及后续回应假设下给出条件结果。

- 来源：B01：PDF物理页20, 21。
- 适用：构造模型敏感性和对手假设对照。
- 限制：锁定一个节点不表示其余街的真人行为已知；不能把该模型的EV当作唯一真值。
- 状态：`LITERATURE_HYPOTHESIS_NOT_POLICY_VALIDATED`；不允许直接导入正式策略。

### K06 Cash净筹码目标与锦标赛奖金效用必须分开。

- 来源：B02：PDF物理页13, 21；B07：PDF物理页30。
- 适用：定义奖励、结算和数据域。
- 限制：对本项目仍要扣指定抽水；不使用ICM风险溢价替代Cash收益。
- 状态：`LITERATURE_HYPOTHESIS_NOT_POLICY_VALIDATED`；不允许直接导入正式策略。

### K07 PKO淘汰奖励和ICM会改变继续范围及风险权衡。

- 来源：B06：PDF物理页7, 16。
- 适用：PKO文献隔离与跨赛制差异研究。
- 限制：本项目无赏金；相关宽跟注/覆盖关系策略不得直接迁移。
- 状态：`LITERATURE_HYPOTHESIS_NOT_POLICY_VALIDATED`；不允许直接导入正式策略。

### K08 Mystery Bounty中的额外奖赏仅在相应覆盖及奖励条件下进入估值。

- 来源：B05：PDF物理页201。
- 适用：识别不同收益函数。
- 限制：禁止将赏金折算筹码加入Cash底池或训练奖励。
- 状态：`LITERATURE_HYPOTHESIS_NOT_POLICY_VALIDATED`；不允许直接导入正式策略。

### K09 同额门票的卫星赛目标与Cash累计净筹码不同。

- 来源：B07：PDF物理页5, 30。
- 适用：卫星赛知识域标记。
- 限制：泡沫期生存结论不成为Cash自动弃牌规则。
- 状态：`LITERATURE_HYPOTHESIS_NOT_POLICY_VALIDATED`；不允许直接导入正式策略。

### K10 商业实例的范围百分比必须连同筹码、位置、行动顺序和对手范围保存。

- 来源：B04：PDF物理页264；B01：PDF物理页52。
- 适用：文献案例检索与实验生成。
- 限制：这些示例并非八人1/2/4、50–300BB、指定抽水的已验策略，不能照搬数字。
- 状态：`LITERATURE_HYPOTHESIS_NOT_POLICY_VALIDATED`；不允许直接导入正式策略。

### K11 有限多人博弈的均衡存在性、均衡选择和单方安全保证是不同问题。

- 来源：B04：PDF物理页293；B03：PDF物理页228；R01：48–49 https://doi.org/10.1073/pnas.36.1.48；R02：PDF物理页1, 2。
- 适用：固定离散筹码、有限单手规则的数学建模。
- 限制：原书关于多人无稳定Nash的绝对表述不作为一般定理。存在性不证明当前算法收敛、可计算或对任意对手稳健盈利。
- 状态：`BOOK_GENERAL_CLAIM_REJECTED_PRIMARY_MATH_REFERENCE_VERIFIED`；不允许直接导入正式策略。

## 一项已识别的理论表述冲突

R01为Nash的1950年均衡存在性论文；R02为Brown与Sandholm的2019年Pluribus论文。

B04物理第293页及B03第228页将多人底池的均衡问题表述得过于绝对。已查看原页，确认不是文本提取造成的误读。[Nash原论文](https://doi.org/10.1073/pnas.36.1.48)证明有限博弈的混合策略均衡存在；[Pluribus原论文](https://noambrown.com/papers/19-Science-Superhuman.pdf)第1–2页区分均衡存在、多人均衡选择、双人零和安全保证与算法收敛。

因此，只将“多人不能直接沿用双人零和的安全性与收敛保证”作为有条件的数学边界，不采用“多人必然没有Nash均衡”的一般断言。这项纠正不证明我们的求解器已找到均衡，也不证明八人桌盈利。其他书籍内容仍需各自评估，不因这一句而一概作废。

## 页码、可读性与资料存储

所有记录采用从1开始的PDF物理页码。不同版本不假定固定页码偏移；书面页码需另行核对。1,737页提取到至少100个字符；其余72页包含封面、空白或图表等情况，不能据此判作损坏。B01、B02、B05的提取器报告了局部字体编码警告，关键取用页面应继续与原页核对。图表未全量OCR。

本次仅在本地生成审阅用逐页JSONL，位于`experiments/generated/project-charter-v2/pdf-pages/`。这不是已上线的检索、语义索引或验证知识库。购入PDF和完整提取文本不提交Git或项目云端知识库；必要摘录和代表性渲染页用于当前获准审阅。未配置项目模型API或外部向量服务。Git内仅保存清单、出处、范围、哈希及自写摘要。

## 本地出处定位

- B01：[原书](<D:/Texastest/pdf/Beyond GTO - Simplify Poker.pdf>). PDF页数252；SHA256：`e3283471c63662813c0c225cfce9b840bfb2415c7fbc8fd26fbe7afa8414ea37`。
- B02：[原书](<D:/Texastest/pdf/Engame Poker Strategy The ICM Book- Simplify Poker.pdf>). PDF页数348；SHA256：`12bc5690fc7b9e20696b5841a65edb9f7bceb69973491e2fb62eac67ff81bb11`。
- B03：[原书](<D:/Texastest/pdf/GTO Poker Simplified - Colour - Simplify Poker.pdf>). PDF页数254；SHA256：`4425b362581941f826c33b90631793c470a74ec6ffd792b70b053e9bfaeb9b1f`。
- B04：[原书](<D:/Texastest/pdf/GTO Poker Simplified - Simplify Poker.pdf>). PDF页数324；SHA256：`f15449d2ead0296e7d4c29220ae9240a4fc704fbab941b947efa11f7085fe08b`。
- B05：[原书](<D:/Texastest/pdf/Mystery Bounty Poker Strategy - Simplify Poker.pdf>). PDF页数242；SHA256：`1d9b192c941f0230e271fc3cfdf454a34b7fb8bb978bd88a88e7ec3446f2d616`。
- B06：[原书](<D:/Texastest/pdf/PKO Poker Strategy - Simplify Poker.pdf>). PDF页数174；SHA256：`879ed3b89ac48d7558d39dafdb44503e7a406a55c8c7729bb6e4dec025d30922`。
- B07：[原书](<D:/Texastest/pdf/Poker Satellite Strategy - Simplify Poker.pdf>). PDF页数215；SHA256：`4069a7ea9617e12c136f7200c995d443e16f3f0307084e1f524a3cfecb13f0fd`。

机读清单：[pdf-catalog.json](../experiments/project-charter-v2-preparation/pdf-catalog.json)。其他机器需要自行提供获准使用的原书，不能把此处的本机路径当成Git附带的PDF。
