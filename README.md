# eightzoom

**2026-12-11 正式训练版本**　[当前运行的 V7、构建校验与资源观测](docs/releases/v7-20261211/README.md)

八人桌 1/2/4 活 Straddle 现金局 AI 研究项目。每席独立 50–300 个原始 BB；默认抽水 5%、每手封顶 5BB、翻前结束不抽水。保留上游 MIT 许可证和版权声明。

当前项目方针见[Project Charter V2](docs/PROJECT_CHARTER_V2.md)，准备状态见[项目盘点与实施准备报告](docs/PROJECT_PREPARATION_REPORT_V2.md)，资料边界见[资料清单](docs/POKER_KNOWLEDGE_CATALOG_V1.md)。目标以普通常客为主；目前没有目标真人牌谱。研究入口确定为ChatGPT登录的Codex，额外API预算0美元；120分钟上限内的[NFSP无训练诊断](docs/NFSP_NO_TRAINING_DIAGNOSTIC_V1.md)已完成。没有启动新训练或正式盲测，Teacher和所有已发布权重保持原样；新架构及独立后台仍未实施。

随后完成[Poker Action Value Oracle V1](docs/POKER_ACTION_VALUE_ORACLE_V1.md)：独立2–8人终局数学、联合范围河牌参考及少量多人Flop/Turn配对诊断。确定值题确认当前NFSP的校准、部分排序和泛化错误；不晋级、不扩大训练。固定合成回应EV不作为真人或历史训练环境的唯一真值。

## Neural Multiway Learning V1（2026-11-23，独立实验分支）

本轮采用 NFSP：Double DQN 近似最佳回应、仅 BR 行为进入的均匀 reservoir，以及独立平均策略网络。固定八席100BB，使用原规则引擎；训练和纯网络推理不使用 Teacher 标签或回退。三个种子共完成3,000,007条决策样本、184,221手自我对弈；九个策略检查点与六个完整训练状态分别保留。

最终结论 **INCONCLUSIVE，不晋级**。唯一冻结盲测完整执行4,608个独立牌序簇、每版221,184手。三个种子在三类主要独立合成对手上的100k→1M增益均显著为正，但只有一个种子通过全部跨来源门槛，翻后牌面信息利用也未跨种子稳定复现。当前网络远落后于 Teacher 和简单弃牌对照。没有启动1000万样本、混合筹码或下一轮实验；现有练习桌与旧模型保持原样。所有数据限于合成对手，未验证真人牌力。

[完整结果](experiments/neural-multiway-v1/final-result.json)、[学习与资源曲线](experiments/neural-multiway-v1/learning-curves-final.png)、[原始结果压缩包索引](experiments/neural-multiway-v1/raw-evaluation-manifest.json)、[模型与完整状态 SHA256](experiments/neural-multiway-v1/model-checkpoint-manifest.json)。完整训练状态与固定采样程序保存在本地 `experiments/generated/neural-multiway-v1/`，不将大型回放数据冒充为 Git 内已发布文件。

Windows Release 与公开状态推理（动作金额明确区分 Chip、BB、整数 tick；`RAISE_TO` 为本街累计投入）：

```powershell
cargo build --release --locked --manifest-path candidate/Cargo.toml
./scripts/neural-multiway-v1.ps1 -Action infer -Checkpoint models/neural-multiway-v1/seed22-1000007.json -Observation experiments/neural-multiway-v1/sample-observation.jsonl -Seed 11
```

推理适配器只需 Python 标准库。训练需要独立 Python3.12 环境及 `requirements-neural-multiway-v1.txt`；训练/恢复/冻结评估入口见 `scripts/neural-multiway-v1.ps1`。未来复现必须显式选择新的预算上下文，不自动延长本轮72小时预算。多人抽水博弈没有从双人零和 NFSP/CFR 文献直接继承 Nash 收敛保证。

## 当前交付状态

| 部分 | 已实现和测试 | 策略质量 |
| --- | --- | --- |
| 原审计试打版 | 冻结模型、Windows/Linux 程序、河牌守卫与复算脚本 | 保留原有适用范围，未证明真人胜率 |
| 四街拟合自博弈 v1 | 同一策略覆盖八席独立混合筹码、配对收益训练、可复现续训和本地对局 | 通过最终合成留出；对三组独立机器人相对旧版 +23.46 BB/100，95% 置信区间 [+16.10, +30.82] |
| 画像驱动的四街规划 | 从公开动作学习玩家与玩家池倾向，有充分证据时启用四街推演，支持本地导入画像 | 整体验收对四组独立合成对手比 v1 高 19.05 BB/100，95% 置信区间 [+15.56, +22.54] |
| 连续学习练习桌 | 一键启动，结算后更新本桌公开行动画像，可保存与恢复 | 连续对局验收对四组独立合成对手比 v1 高 24.17 BB/100，95% 置信区间 [+20.28, +28.06] |
| Universal MCCFR | 混合筹码训练、稳定动作身份、版本化检查点、恢复、四街对局、资源上限 | **研究原型，校准未通过，尚未替换旧模型** |
| 独立评估 | 冻结筹码/牌序、配对轮换座位、每池/每位置区间、覆盖率和文件 SHA256 | 只有指定旧模型对照、足够样本及全部质量条件通过才有晋级资格 |
| 对手观察 | 不可变公开事实、按位置/街道/机会区分的个人与玩家池统计、不确定性 | 尚未证明策略适应增益 |
| 知识接口 | 来源、原理、原因、反例、可执行条件；候选概率调整可单独评估 | 全部标为假设；未导入扑克书正文，未自动启用 |

2026-11-20 的 75,001 次遍历候选在 2,400 个独立牌序、38,400 手配对校准中未通过：翻后学习覆盖仍不足，收益落后于原 mix 模型。扩大下注菜单的短实验同样未通过。原始诊断见 [experiments/reports](experiments/reports/)；这些报告不是晋级凭据。最终验收集留给通过校准的候选。

## Windows 研发入口

pluribus-universal.exe 是当前源码编译的独立命令行程序。Play-Zoom8-Audit.cmd 和原有程序继续运行冻结审计版；说明见 [README.txt](README.txt)。

### Fast Strategy V1

`zoom8-fit fast` 提供规划器耗时分解、公开状态采集、动作模仿模型 A、动作价值模型 B、学生轨迹补采、四版本配对评估和本地候选试玩。两名学生使用同一批数据。动作限制在 Teacher 的有限下注菜单内，每条样本另存引擎的完整合法加注区间。未知牌只进入模拟收益，样本仅导出决策时可见信息和估值。

当前交付的翻前重训版 B 已在 237,600 个新牌序上通过晋级，适用于隔离本地试玩和实时影子测试。整体比 Teacher 高 +35.06 BB/100，95% 区间 [+32.01, +38.11]。只替换翻前时为 +13.71 BB/100，95% 区间 [+9.41, +18.02]。同一批会触发规划的局面中，B 的 P99 为 24.1 微秒，Teacher 为 7.06 毫秒。双击 [Play-Zoom8-Fast.cmd](Play-Zoom8-Fast.cmd) 开始本地试打，按 Enter 采纳 B 的建议，也可以手动选动作。常规练习入口使用已验收的 Teacher。见 [独立留出](experiments/reports/fast-v1-replication.json)、[Windows 性能](experiments/reports/fast-v1-refinement-windows.json) 和 [重训记录与模型哈希](experiments/reports/fast-v1-refinement.json)。

原始 B 在首轮留出判为 `INCONCLUSIVE`，翻前收益的置信下界越过门槛。A 在两次独立留出均判为 `FAIL`。原始结果和训练配置见 [首轮留出](experiments/reports/fast-v1-final.json)、[Windows 延迟](experiments/reports/fast-v1-windows-profile.json) 和 [训练与诊断](experiments/reports/fast-v1-training.json)。

~~~powershell
New-Item -ItemType Directory -Force experiments/generated/fast-v1
$fast = @('zoom8-fit', '--anchor', 'zoom8-mix-trained.nrm', 'fast')
.\pluribus-universal.exe @fast collect --legacy-session-stream --positions 20000 --seed 831731 --save experiments/generated/fast-v1/train1.ckpt
.\pluribus-universal.exe @fast train --dataset experiments/generated/fast-v1/train1.ckpt --epochs 32 --save experiments/generated/fast-v1/model1.ckpt
.\pluribus-universal.exe @fast collect --legacy-session-stream --positions 16000 --seed 970132 --parent-dataset experiments/generated/fast-v1/train1.ckpt --behavior experiments/generated/fast-v1/model1.ckpt --save experiments/generated/fast-v1/train2.ckpt
.\pluribus-universal.exe @fast train --dataset experiments/generated/fast-v1/train2.ckpt --epochs 36 --save experiments/generated/fast-v1/model2.ckpt
.\pluribus-universal.exe @fast profile --hands 1800 --load models/zoom8-fast-v1.nrf | Set-Content -Encoding Ascii experiments/generated/fast-v1/local-perf.json
.\pluribus-universal.exe @fast compare --split final --deals 1800 --load models/zoom8-fast-v1.nrf --performance experiments/generated/fast-v1/local-perf.json | Set-Content -Encoding Ascii experiments/generated/fast-v1/local-final.json
.\pluribus-universal.exe @fast play --load models/zoom8-fast-v1-r3.nrf --student b --seat 0 --hands 20 --explain
python verification/fast_profile.py .\pluribus-universal.exe
python verification/fast_cli.py .\pluribus-universal.exe models/zoom8-fast-v1.nrf experiments/generated/fast-v1/train2.ckpt
~~~

原实验的采集命令保留了种子流兼容选项。新采集默认按不同会话组合派生种子，加载时检查重复决策、牌局和会话分区。独立对照报告包含六类对手、七个等深档和四组混合筹码、逐街开关收益、尾部损失及回退原因。测试环境为本地 Windows Release。出手计时覆盖内存中的决策入口，`--explain` 的额外诊断和控制台 I/O 单独看待。

#### 翻前重训

沿用上面的 `train2.ckpt`，从两名学生的牌局中补采 20,000 个符合规划条件的翻前状态，分布于 12 套独立合成对手配置。每个候选动作在两套后续模型下分别做 192 次离线配对推演。只重训 B 的翻前网络，A、B 的翻后网络、回退条件和决策阈值沿用原版。新留出每组 3,600 个独立牌序，由四套对手配置交替参与，每个牌序都进行逐街切换对照。

~~~powershell
New-Item -ItemType Directory -Force experiments/generated/fast-refine
.\pluribus-universal.exe @fast collect --positions 20000 --seed 1127311 --preflop-label-samples 192 --parent-dataset experiments/generated/fast-v1/train2.ckpt --behavior models/zoom8-fast-v1.nrf --save experiments/generated/fast-refine/train3.ckpt
.\pluribus-universal.exe @fast train --dataset experiments/generated/fast-refine/train3.ckpt --epochs 48 --refine-preflop models/zoom8-fast-v1.nrf --save experiments/generated/fast-refine/refit.nrf
.\pluribus-universal.exe @fast profile --hands 1800 --load experiments/generated/fast-refine/refit.nrf | Set-Content -Encoding Ascii experiments/generated/fast-refine/local-perf.json
.\pluribus-universal.exe @fast compare --split final --replication --deals 3600 --load experiments/generated/fast-refine/refit.nrf --performance experiments/generated/fast-refine/local-perf.json | Set-Content -Encoding Ascii experiments/generated/fast-refine/local-replication.json
python verification/fast_refinement.py .\pluribus-universal.exe experiments/generated/fast-refine/train3.ckpt models/zoom8-fast-v1-r3.nrf experiments/reports/fast-v1-refinement.json
~~~

### Teacher Strategy Reliability Audit V1

`pluribus-teacher-audit.exe` 是独立审计入口。审计由可枚举的数学参考、固定版 GTOpen 的双人河牌对照、以及七组独立行为对手组成。Teacher 和旧 Student B 作为冻结对照，审计重训模型单独使用 `NR8FSM02`。新模型仍按每街相同的小型 MLP 做本地推理。

最新结论为 `INCONCLUSIVE`，审计模型未晋级。独立合成对手上，Teacher 相对 v1 为 +7.93 BB/100，原 B 相对 Teacher 为 −1.94 BB/100。新候选相对 Teacher 的整体区间满足 −5 BB/100 非劣效门槛。松凶及 200BB、300BB 分组的下界仍越过 −15 BB/100 门槛，两版各有 39 个与 Teacher 共享的参考大幅退步局面。原一键入口继续加载已发布的模型。见 [完整审计和复现配置](experiments/reports/teacher-audit-v1.json)。

```text
12 万手脚本底层 → 36 万手配对价值拟合 v1 → 公开画像门槛
→ 可见牌与逐街最后动作加权抽样 → 两套续局 → 保守收益比较 → Teacher

Teacher/A/B 轨迹 → 公开快照 → 配对价值标签 → 按会话切分 → 原 Student B
独立对手轨迹 → 完整公开行动重放 → 独立回应估值 → 与原标签等量混合 → 审计候选
```

下列命令使用上一节生成的 `train3.ckpt`。最终留出包含按启动状态、热画像未启动和冷画像分层的决策快照，以及独立的四策略整手对照。

~~~powershell
New-Item -ItemType Directory -Force experiments/generated/teacher-audit
$base = @('zoom8-fit', '--anchor', 'zoom8-mix-trained.nrm', 'fast')
$old = 'models/zoom8-fast-v1-r3.nrf'
$work = 'experiments/generated/teacher-audit'
.\pluribus-teacher-audit.exe @base audit math --seed 1874631 --cases 3600
.\pluribus-teacher-audit.exe @base audit collect --load $old --positions 16000 --samples 96 --save "$work/local-labels.ckpt"
.\pluribus-teacher-audit.exe @base audit refit --load $old --dataset "$work/local-labels.ckpt" --prior-dataset experiments/generated/fast-refine/train3.ckpt --epochs 20 --seed 661091 --save "$work/local-candidate.nrf"
.\pluribus-teacher-audit.exe @base profile --load "$work/local-candidate.nrf" --hands 1800 | Set-Content -Encoding Ascii "$work/local-perf.json"
.\pluribus-teacher-audit.exe @base audit states --load $old --candidate "$work/local-candidate.nrf" --split final --positions 2400 --samples 256 --details "$work/local-states.jsonl" | Set-Content -Encoding Ascii "$work/local-states.json"
.\pluribus-teacher-audit.exe @base audit compare --load $old --candidate "$work/local-candidate.nrf" --split final --deals 1800 --performance "$work/local-perf.json" | Set-Content -Encoding Ascii "$work/local-matches.json"
~~~

外部对照从 [GTOpen 固定提交](https://github.com/MatthewPDingle/GTOpen/tree/eb5ccd671223293527f36d219cfe33baf0b0475c) 构建。将 [对照适配器](verification/gtopen_river_reference.rs) 放入上游 `crates/solver/examples/eightzoom_river_reference.rs`，在上游根目录运行 `cargo run --locked --release -p solver --example eightzoom_river_reference`。该对照固定河牌行动、底池、有效筹码、抽水和指定对手范围。NoRegrets 源码仅用于 2–6 人桌的架构对照。

#### 下注尺寸终验

`pluribus-sizing-study.exe` 中的 `audit widen` 保留原 B 的决策作为回退，并逐局面加入最小合法加注、三分之一底池、四分之三底池和全下。重复尺寸会被合并。新网络以两套独立回应下相对原 B 的配对收益为目标，预测收益必须同时覆盖预设优势和额外投入成本。最终独立留出与历史所有审计使用不同的牌序域。终验仍观测到相同的 49 个共同大幅落后局面，因此新模型未晋级，仅供复现。[下注尺寸终验](experiments/reports/zoom8-sizing-final.json)

~~~powershell
New-Item -ItemType Directory -Force experiments/generated/sizing-final
$base = @('zoom8-fit', '--anchor', 'zoom8-mix-trained.nrm', 'fast')
$old = 'models/zoom8-fast-v1-r3.nrf'
$wide = 'models/zoom8-sizing-study.nrf'
$work = 'experiments/generated/sizing-final'
.\pluribus-sizing-study.exe @base audit widen --load $old --save "$work/local-model.nrf" --positions 56000 --samples 128 --epochs 48 --seed 868291 --margin 0.22 --exposure-cost 0.08
.\pluribus-sizing-study.exe @base profile --load $wide --hands 1800 | Set-Content -Encoding Ascii "$work/local-perf.json"
.\pluribus-sizing-study.exe @base audit states --load $old --candidate $wide --split final --positions 3600 --samples 256 --details "$work/local-states.jsonl" | Set-Content -Encoding Ascii "$work/local-states.json"
.\pluribus-sizing-study.exe @base audit compare --load $old --candidate $wide --split final --deals 3600 --performance "$work/local-perf.json" | Set-Content -Encoding Ascii "$work/local-matches.json"
~~~

### Adaptive Decision Engine V1

`pluribus-adaptive-v1.exe` 使用冻结的 v1、Teacher 和原 Student B。调度器在分歧或高压局面追加搜索。三个假设分别使用不同的回应规律、完整公开行动和具体尺寸来加权重抽对手范围。各动作共享抽到的隐藏牌和后续随机条件。没有达到升级门槛时沿用基础建议，输出 `LOW_CONFIDENCE` 或 `MODEL_SENSITIVE`。预算是在 Windows 上检查的协作式截止时间。

最终判定为 `INCONCLUSIVE`，未晋级。20 毫秒、300 毫秒和 1 秒三个预算的整手结果相同。3 秒档比 1 秒档高 +0.67 BB/100，95% 配对区间 [+0.23, +1.10]，相对 Teacher 的总体及松凶分组仍无法通过门槛。每档使用同一批 11,088 个全新牌序。双击 [Play-Zoom8-Adaptive.cmd](Play-Zoom8-Adaptive.cmd) 可运行本地实验桌。见 [四档截图](experiments/reports/adaptive-v1-budget-results.png) 和 [EV 收敛图](experiments/reports/adaptive-v1-ev-convergence.png)。

配置在 [adaptive-v1.json](models/adaptive-v1.json)。预算上限为 20、300、1000、3000 毫秒，到证据足够、模型冲突或样本上限时可以提前返回。`decide` 接受手中的两张牌、当前公共牌、起始筹码和公开动作，筹码输入按 0.005BB 的整数计量。它会拒绝与行动序列不符的公共牌、错误座位和非法加注。

~~~powershell
New-Item -ItemType Directory -Force experiments/generated/adaptive-v1
$root = @('zoom8-fit', '--anchor', 'zoom8-mix-trained.nrm', 'fast', 'adaptive', '--config', 'models/adaptive-v1.json')
.\pluribus-adaptive-v1.exe @root decide --state experiments/fixtures/adaptive-v1-public-spot.json --tier 1
.\pluribus-adaptive-v1.exe @root play --hero 0 --pool 1 --tier 1 --hands 16 --trace
.\pluribus-adaptive-v1.exe @root profile --hands 180
.\pluribus-adaptive-v1.exe @root diagnose --cases experiments/fixtures/adaptive-v1-49.jsonl
foreach ($tier in 0..3) {
    .\pluribus-adaptive-v1.exe @root bench --split final --deals 144 --tier $tier
}
~~~

四档每档使用相同的新牌序。按街数据是 Teacher 到达该街的配对整手结果。历史 49 个局面只用于诊断。完整配置、逐档区间和 Windows 分解见 [Adaptive V1 终验](experiments/reports/adaptive-v1-final.json)。

### 一键离线练习

双击 [Play-Zoom8.cmd](Play-Zoom8.cmd) 后选择座位和机器人风格。程序先按所选风格模拟一批历史公开行动，随后轮到你决定下注。每手完成后，程序把对手公开行动纳入画像，后续牌局可按证据启用四街推演。一键入口每次启动新会话。使用下面的命令可保存或恢复会话画像、牌序进度和统计。

~~~powershell
New-Item -ItemType Directory -Force experiments/generated
.\pluribus-universal.exe zoom8-fit --anchor zoom8-mix-trained.nrm practice --hero 0 --pool pressure --warmup-hands 1500 --hands 50 --interactive --save experiments/generated/practice-1.ckpt
.\pluribus-universal.exe zoom8-fit --anchor zoom8-mix-trained.nrm practice --resume experiments/generated/practice-1.ckpt --hands 50 --interactive --save experiments/generated/practice-2.ckpt
.\pluribus-universal.exe zoom8-fit --anchor zoom8-mix-trained.nrm adapt --portfolio --base-control --practice-profiles --samples 32 --observation-hands 1500 --split final --deals 3600
~~~

[连续对局验收](experiments/reports/zoom8-practice-final.json) 每 25 手为一个统计单元，画像仅使用该单元内已经结算的手牌及之前的预热观察。默认只显示玩家自己的手牌、公开动作和最终公共牌。退出时会话只保存已结算的手牌。

### 画像规划版

默认试玩使用拟合自博弈 v1。可显式传入公开行动记录和按 BTN 到 CO 排序的八个玩家 ID，启用经过合成对照的画像规划。程序按位置统计该玩家尚无人加注时的翻前行动，并与同位置的其他玩家比较。只有在支持样本足够、仍在局中的高压对手达到门槛时才启用推演。推演保留自己的牌和公开信息，对未知牌重新抽样，比较合法动作直到整手结算。用 `--trace` 可观察标记为 `profile-lookahead` 的动作。

~~~powershell
.\pluribus-universal.exe zoom8-learning observe --store observations.json --input public-actions.jsonl
.\pluribus-universal.exe zoom8-fit --anchor zoom8-mix-trained.nrm play --load models/zoom8-fit-v1.nrf --hands 50 --seat 0 --profile-store observations.json --players p0,p1,p2,p3,p4,p5,p6,p7
.\pluribus-universal.exe zoom8-fit --anchor zoom8-mix-trained.nrm adapt --portfolio --base-control --integration --split final --samples 32 --observation-hands 1500 --deals 3600
~~~

`public-actions.jsonl` 沿用 `zoom8-learning` 的事件格式。画像规划使用已验证的 v1 模型和默认抽水。缺少对应位置的数据时回退到基础动作。去掉两个画像参数即可直接使用 v1。[画像留出验收](experiments/reports/zoom8-portfolio-holdout.json) 和 [整体验收](experiments/reports/zoom8-portfolio-integration.json) 各用 108,000 个独立牌序，报告按对手组和筹码组合列出收益区间。画像训练和策略验收使用合成对手。真人牌谱上的收益仍待验证。

### 候选训练与研究

拟合训练生成候选文件。`league` 将候选与固定 v1 模型对打，校准和最终留出使用不同牌序。仅最终留出通过且对照模型匹配时，报告才标记晋级。发布模型和试玩入口使用明确的模型文件。

~~~powershell
.\pluribus-universal.exe zoom8-fit --anchor zoom8-mix-trained.nrm league --candidate experiments/generated/fit-next.ckpt --split calibration --deals 2000
.\pluribus-universal.exe zoom8-fit --anchor zoom8-mix-trained.nrm cfr train --traversals 16000 --save experiments/generated/neural-cfr.ckpt
.\pluribus-universal.exe zoom8-fit --anchor zoom8-mix-trained.nrm cfr bench --load experiments/generated/neural-cfr.ckpt --deals 1200
.\pluribus-universal.exe zoom8-fit --anchor zoom8-mix-trained.nrm plan --samples 32 --deals 1200
~~~

函数近似 MCCFR 可以共享四街样本，保存及恢复训练状态。训练和输出都保留拟合先验，策略质量尚未通过对照。全局启用推演的候选也在松被动组退步，已交付入口使用有公开行动证据的选择性推演。[分阶段实验](experiments/reports/zoom8-delivery-study.json)

追加实验分别用自博弈和多风格机器人训练 MCCFR 动作提议。双模型同意才改动作的三个候选均未通过校准。只在有画像证据的高压对局中补充建议，也没有证明优于已交付的画像规划策略。试玩采用通过验收的策略。[MCCFR 动作提议对照](experiments/reports/zoom8-cfr-proposal-study.json)

### 拟合自博弈 v1

双击 [Play-Zoom8-Fitted.cmd](Play-Zoom8-Fitted.cmd) 进入四街拟合自博弈 v1 的本地练习。每席筹码独立从 50–300 BB 抽样，步长 0.005 BB。也可以使用固定筹码组合。

~~~powershell
.\pluribus-universal.exe zoom8-fit --anchor zoom8-mix-trained.nrm play --load models/zoom8-fit-v1.nrf --hands 50 --seat 0 --stacks-bb 50,75.005,100,150,200,250,299.5,300
~~~

v1 使用同副牌推演各合法候选动作到结算，分别拟合自博弈和多风格对手的收益差。两个训练人群都支持动作且预测收益超过门槛时才采用。其余决策由旧版策略或精确河牌守卫给出。该训练入口属于拟合策略迭代。混合筹码 MCCFR 在 `zoom8-universal`，其已测试策略仍未达到同等质量。

[校准结果](experiments/reports/zoom8-fit-v1-calibration.json) 与 [最终结果](experiments/reports/zoom8-fit-v1-final.json) 各使用 96,000 个独立牌序，每副牌让两个策略轮换八个位置，合计各 1,536,000 手。最终报告包含模型 SHA-256、各对手池、筹码组合和四街动作来源。样本包含合成对手和旧版自博弈。对真人的收益、书籍策略迁移和真实对手适应仍需独立数据验证。

训练与续训生成独立文件。第一代以 360,000 手、12 个训练周期和种子 723061 复现。第二代用相同预算续训，[校准退步](experiments/reports/zoom8-fit-round2-calibration.json)，试玩入口使用第一代。

~~~powershell
New-Item -ItemType Directory -Force experiments/generated
.\pluribus-universal.exe zoom8-fit --anchor zoom8-mix-trained.nrm train --deals 360000 --epochs 12 --seed 723061 --save experiments/generated/fit-first.ckpt
.\pluribus-universal.exe zoom8-fit --anchor zoom8-mix-trained.nrm train --resume experiments/generated/fit-first.ckpt --deals 360000 --epochs 12 --save experiments/generated/fit-next.ckpt
.\pluribus-universal.exe zoom8-fit --anchor zoom8-mix-trained.nrm bench --load models/zoom8-fit-v1.nrf --split final --deals 6000
~~~

小规模复现（PowerShell，从仓库根目录）：

~~~powershell
New-Item -ItemType Directory -Force experiments/generated/manual
.\pluribus-universal.exe zoom8-universal train --iters 10000 --threads 4 --max-nodes 1000000 --checkpoint experiments/generated/manual/train.ckpt --output experiments/generated/manual/policy.uni
.\pluribus-universal.exe zoom8-universal train --iters 10000 --threads 4 --max-nodes 1000000 --resume experiments/generated/manual/train.ckpt --checkpoint experiments/generated/manual/train.ckpt --output experiments/generated/manual/policy.uni
.\pluribus-universal.exe zoom8-universal play --model experiments/generated/manual/policy.uni --hands 100 --stacks-bb 50,75.005,100,150,200,250,299.5,300
.\pluribus-universal.exe zoom8-universal bench --model experiments/generated/manual/policy.uni --reference-mix zoom8-mix-trained.nrm --split calibration --deals 200 --report experiments/generated/manual/calibration.json
~~~

训练采用独立逐座筹码抽样。--iters 在恢复时表示追加遍历数；恢复必须使用一致的 seed、抽象及费用参数。--menu wide 可以研究更宽的动作树。节点上限触发后，本批部分更新禁止导出，先前完成的检查点保留。评估报告不覆盖已有文件。多线程更新是异步的；单线程才保证连续训练与分段恢复完全一致。

## 构建和验证

~~~powershell
cargo build --release --locked --manifest-path candidate/Cargo.toml
cargo test --release --locked --manifest-path candidate/Cargo.toml
cargo test --locked --manifest-path probe/Cargo.toml
python verification/universal_cli.py .\pluribus-universal.exe
python verification/fitted_cli.py .\pluribus-universal.exe .\zoom8-mix-trained.nrm
python verification/league_cli.py .\pluribus-universal.exe .\models\zoom8-fit-v1.nrf .\zoom8-mix-trained.nrm
python verification/delivery_cli.py .\pluribus-universal.exe .\models\zoom8-fit-v1.nrf .\zoom8-mix-trained.nrm
python verification/practice_cli.py .\pluribus-universal.exe .\models\zoom8-fit-v1.nrf .\zoom8-mix-trained.nrm
python probe/smoke.py .\zoom8probe.exe .\zoom8-mix-trained.nrm
python verification/confirm.py .\zoom8probe.exe .\zoom8-mix-trained.nrm
~~~

Linux 可以从相同源码构建；本次新增入口在 Windows 实测。旧推断模型保持兼容；没有完整规则元数据的旧训练检查点拒绝恢复。新 Universal 策略和训练检查点具有不同文件类型，不能互换。

## 观察与知识

zoom8-learning observe 从 JSONL 导入公开行动；profile 输出指定玩家、街道、位置和机会下的事实计数与后验。行动顺序为 fold/check/call/raise。街道编号 0–3，位置从 BTN=0 到 CO=7。

knowledge-import 导入结构化候选知识；knowledge-query 执行条件筛选。条件支持街道、位置、在局人数和 SPR。记录必须包含来源、原理、原因和反例。导入和查询不会修改实战策略。

zoom8-universal bench --candidate-knowledge 可以测试知识候选对概率的调整；这类实验始终不能自动晋级。源码接口与数据类型见 [learning.rs](candidate/src/learning.rs)。

当前抽象仍有损：金额分档、牌力分桶、弃牌者未投入筹码上下文归并和多人简单策略平均均有局限。能运行、单元测试通过和训练遍历数都不能替代策略质量证据。设计与后续验收约束见 [docs/universal-zoom8.md](docs/universal-zoom8.md)。

## 单挑河牌范围审计

新版探针的 --river-range-audit 输出三个假设范围下的跟注收益，以及单独标记的候选动作。适用范围为八人桌只剩两席、对手全下且跟注可以结算同一个底池。主动作仍由旧模型和可选的精确河牌守卫给出。本轮候选未通过独立合成对照，结果见 [河牌范围校准](experiments/reports/river-range-closing-calibration.json)。

~~~powershell
cargo build --release --locked --manifest-path probe/Cargo.toml
New-Item -ItemType Directory -Force experiments/generated
python river/range_bench.py --probe .\probe\target\release\zoom8probe.exe --model .\zoom8-mix-trained.nrm --output experiments/generated/river-range.json
~~~
