# River CFR+ 正确性与归因 V1

**正式结论为 STOP。** 修订后的固定回应 CFR+ 胜过 Teacher，强制深推演的整桌收益更高、尾部风险更低。保留 Teacher 作为默认练习策略，暂停扩展河牌 CFR+ 和转牌研发。下一项投入是把公开历史范围更新作为独立的 Adaptive 候选，优先验证跨行为来源的可迁移性。

实验基线为 `2f2a01c16fb3ef3bc854eeb515a66a538711125c`。正式对照沿用八人桌 1/2/4 固定 UTG 活 straddle、无 ante、50–300BB、0.005BB 精度及 5% 封顶 5BB 抽水。默认练习入口为仓库根目录的 `Play-Zoom8.cmd`。Teacher、Student B 和已发布 Adaptive 权重沿用原版本。

## 1. CFR+ 实现与抽水数学

独立 Python 参考枚举小型河牌正常形博弈的纯策略和兼容底牌组合，重算独立牌力、逐层结算、条件动作价值、对混合策略的最佳回应及 NashConv。可识别的常和博弈用有理数线性规划顶点，规模允许的一般和博弈单独枚举混合支持集。独立程序不更新遗憾值。

40 个用例覆盖 10 种局面、4 种花色置换、7 个迭代检查点。包含纯价值、诈唬与抓诈唬、过牌、多个尺寸、权重、阻断、平局零头、有效筹码、未跟注退还、不同底池和抽水封顶。矩阵微型用例用 100 芯片表示一个 BB，完整牌局回放用 200 个 tick 表示一个 BB。

| 核对项 | 实测 | 冻结门槛 |
| --- | ---: | ---: |
| 独立终端净结算 | 每个终端逐芯片一致 | 0 tick |
| 条件动作价值最大绝对差 | 1.994×10⁻¹¹ 个初始底池 | 1×10⁻⁸ |
| 最佳回应值最大绝对差 | 2.153×10⁻¹⁶ 个初始底池 | 1×10⁻⁸ |
| 96 次迭代最坏 NashConv | 0.44778% 底池 | 2% |
| 96 次迭代常和组最坏 exploitability | 0.06689% 底池 | 常和 NashConv 的一半 |
| 3,072 次迭代最坏 NashConv | 0.01465% 底池 | 常和／可变换组 ≤0.5% |
| 3,072 次迭代常和／可变换组最坏 NashConv | 0.00774% 底池 | 0.5% |

196 个首轮半步信息集的正遗憾截断、两席交替提交、累计平均策略和 CFV 未见残差。60 对花色置换保持参考一致。根动作抽样复播无缺失，支持的根策略最大标准化抽样残差为 2.11。收敛曲线、片段、每个信息集策略/价值和完整矩阵证书见[独立审计](correctness-gate.json)及[生产导出](production.json)。

原 CFR+ 的小博弈实现通过正确性门槛。封顶前抽水可以随双方动作变化，使净收益为一般和。独立反例中同一局面的抽水在 57 和 115 芯片之间变化，收益和矩阵的混合二阶差为 −58 芯片，无法通过只依赖对手策略的项恢复零和。所有结局均触及封顶的对照保持常和。因此在真实抽水下，双方都更新的 CFR+ 没有一般性的零和 Nash 收敛保证。用例中的 NashConv 是独立实测，固定回应版本可按给定模型求 Hero 的最佳回应。数学方法见 [CFR+ 原论文](https://arxiv.org/abs/1407.5042)。

## 2. 原 CFR+ 退步集中在哪里

14,784 手旧诊断完整复现了原 D−C 的 −128.84 BB/100。947 手触发中，403 手是强制深推演过牌而原 CFR+ 主动下注，贡献了全部牌局 **−91.66 BB/100**，约占退步的 71%。其中 120 手是原 CFR+ 全下而深推演过牌，贡献 −42.30 BB/100。这是按首次分歧分组的净收益分解。两种策略的后续行动也可能不同。

在新域的 29,568 手和 616 个独立簇上，同一个 CFR+、96 次迭代、三档合法尺寸、3 秒时限、公共牌序和结算规则下做范围与回应的 2×2 对照。原回应表示对手也运行 CFR+，独立回应表示冻结的合成行为模型。四组共用实际比赛对手及随机条件。

| 新诊断对照 | 整桌 BB/100 | 95% 配对区间 |
| --- | ---: | ---: |
| 只换范围，保持双方 CFR+ | +8.85 | [−4.02, +21.73] |
| 只换独立回应，保持原范围 | +123.73 | [+101.24, +146.21] |
| 有独立回应时再换范围 | +6.19 | [−1.30, +13.69] |
| 范围主效应 | +7.52 | [+0.03, +15.01] |
| 回应主效应 | +122.40 | [+101.22, +143.58] |
| 范围 × 回应交互 | −2.66 | [−17.47, +12.15] |
| 两项同时替换 | +129.92 | [+106.75, +153.09] |

对手回应错配是已隔离的最大退步来源。换范围的效应小得多，两种回应设置下单独换范围的区间都包含零。抽水反例限定了原方法的适用条件，实验没有单独量化抽水对整桌差距的贡献。

独立范围和独立回应从不同冻结的合成训练牌序估计，纳入弃牌、所有合法下注和模拟行动者的训练标签，避免只取摊牌样本。线上范围查询只读公开历史和假设组合。动作分类的验证数据来自不同的合成参数及牌序。河牌范围分类验证 5,449 条，交叉熵由池化频率的 0.7715 降到 0.5997；回应验证 2,030 条，由 0.8367 降到 0.6840。这些数据只提供同类合成市场的独立证据。见[四组原始结果](factor.json)。

## 3. Adaptive 强制深推演的增益来源

五组先重放 14,784 手旧诊断，再使用 59,136 手、1,232 个互相独立的新牌序簇。旧 C、B 在 308 个独立簇上的整手和触发净筹码均复现到 tick。

| 相对原 Adaptive | 旧诊断 BB/100（95% CI） | 新诊断 BB/100（95% CI） |
| --- | ---: | ---: |
| 只强制深推演 | +0.93 [−2.54, +4.41] | +3.26 [+1.39, +5.13] |
| 只换公开历史的双方范围 | +21.57 [+9.93, +33.22] | +25.49 [+18.85, +32.13] |
| 只换紧凑下注菜单 | −0.03 [−0.09, +0.03] | +0.00 [−0.00, +0.01] |
| 三项合并，复现原 C | +25.15 [+10.21, +40.10] | +24.61 [+17.39, +31.83] |
| 合并减去三项单独增益之和 | +2.68 [−6.00, +11.36] | −4.15 [−7.09, −1.21] |

原 C 的最大已隔离贡献来自公开历史范围，这里使用原实验的完整行动历史范围模型。第 2 节用另一套独立拟合的合成模型来检验 CFR+ 的敏感性。强制深推演在新诊断集有较小正贡献。在原调度下，紧凑推演菜单单独改变接近零。新诊断的合并效果低于单项效果之和，残差还包含历史合并路径的回退及截止时间细节。这五组不识别成对交互。见[旧牌序归因](pilot.json)和[新牌序归因](fresh.json)。

## 4. 正式验收

按[冻结协议](protocol.json)和[运行授权](promotion-freeze.json)，修订版事先指定为同时使用独立范围及独立固定回应。保留原 Teacher、正常 Adaptive 和强制深推演为对照。预检使用旧诊断，正式评估使用专用新域 `39cc12fa383444db`。这一次性评估预先冻结 23,023 个独立簇、138,138 个新牌序和 19 分钟运行上限，+3 BB/100 等晋级门槛沿用。

Windows Release 实际用时 626.72 秒，完成全部 **1,105,104 手**，触发 72,637 手，每百手 6.57 次。核对了 138,138 个唯一正式牌序键，与五个诊断回放及封存的 49 个历史局面均无重叠，合成校准也使用独立种子域。

| 四组 | 整桌净 BB/100 | 最差 10% 平均净收益（BB/手） | 最差单手（BB） |
| --- | ---: | ---: | ---: |
| A Teacher | +99.70 | −49.07 | −300 |
| B 正常 Adaptive | +99.37 | −49.05 | −300 |
| C 强制深推演 | +128.57 | −47.80 | −300 |
| D 修订 CFR+ | +124.13 | −50.11 | −300 |

| 正式配对收益差 | BB/100 | 95% 配对区间 |
| --- | ---: | ---: |
| D−A | +24.43 | [+22.11, +26.76] |
| D−C | −4.44 | [−6.24, −2.64] |
| C−A | +28.87 | [+27.19, +30.55] |
| C−B | +29.20 | [+27.53, +30.88] |
| 松凶 D−A | +9.33 | [+5.37, +13.28] |
| 松凶 D−C | +2.22 | [−1.05, +5.48] |
| 混合筹码 D−A | +19.10 | [+16.14, +22.06] |
| 混合筹码 D−C | −2.19 | [−4.50, +0.11] |
| 混合筹码 C−A | +21.29 | [+19.17, +23.42] |

D 的 CVaR10 比 C 多亏 **2.31 BB/手**，超过冻结的 2 BB 限额。D−C 的上界低于零。D 有 78,915 次触发决策，包含范围、建树和策略提取的 Windows P95/P99/最大耗时分别为 **75.53/91.06/176.33 ms**，超时回退 0。C 的 P99 为 155.59 ms。四组整手非法动作与结算守恒失败均为零，216 项 Release 测试通过。正式收益只衡量冻结的合成对手。见[正式全样本](promotion-final.json)和[冻结判定](promotion-verdict.json)。

## 复现诊断

从仓库根目录在 Windows PowerShell 执行。先确认新的诊断输出路径，以下命令只重放诊断。

```powershell
$out = 'experiments/generated/river-attribution-repro'
New-Item -ItemType Directory -Force $out
$env:EIGHTZOOM_RIVER_PROBE_OUT = (Join-Path (Resolve-Path $out).Path 'production.json')
cargo test --release --locked --manifest-path candidate/Cargo.toml --target-dir candidate/target river_correctness_fixture_export -- --nocapture
Remove-Item Env:EIGHTZOOM_RIVER_PROBE_OUT
py -3 verification/river_correctness.py --self-test
py -3 verification/river_correctness.py "$out/production.json" "$out/correctness.json"
cargo build --release --locked --manifest-path candidate/Cargo.toml --target-dir candidate/target
$exe = '.\candidate\target\release\pluribus.exe'
$base = @('zoom8-fit','--anchor','zoom8-mix-trained.nrm','fast')
& $exe @base attribution --sample pilot --output "$out/pilot.json"
& $exe @base attribution --sample fresh --output "$out/fresh.json"
& $exe @base river-trial --phase dev --deals 24 --budget-minutes 6 --output "$out/historical-opening.json"
& $exe @base river-trial --phase factor --deals 48 --budget-minutes 8 --correctness "$out/correctness.json" --output "$out/factor.json"
& $exe @base river-trial --phase promotion-pilot --deals 24 --budget-minutes 6 --correctness "$out/correctness.json" --output "$out/promotion-pilot.json"
py -3 verification/river_attribution_promotion.py experiments/reports/river-cfr-attribution/protocol.json "$out/correctness.json" "$out/factor.json" "$out/promotion-pilot.json" "$out/promotion-freeze.json"
py -3 verification/hu_river_trial.py score experiments/reports/river-cfr-attribution/promotion-freeze.json experiments/reports/river-cfr-attribution/promotion-final.json "$out/archived-verdict.json"
```
