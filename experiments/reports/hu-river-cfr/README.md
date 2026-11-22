# 双人河牌 CFR+ 实验

**INCONCLUSIVE，保留 Teacher。** 开发回放中 CFR+ 的整手收益明显低于两个主要对照。按冻结规则，本轮机时无法对 +3 BB/100 的实用提升提供足够辨别力，独立盲测未启动，当前配置不扩展到转牌。

## 开发扫描与四臂回放

| 项目 | 实测 |
| --- | ---: |
| Teacher 触发扫描 | 11,088 个牌序，88,704 手 |
| 至少一次符合条件的 Hero 河牌决策 | 5,574 手，每百手 6.28 手 |
| 四臂配对开发样本 | 308 个独立簇，1,848 个牌序，14,784 手 |
| 开发样本触发 | 947 手，每百手 6.41 手 |
| 四臂吞吐 | 23.81 簇/秒，142.88 牌序/秒，1,143.01 手/秒 |
| Windows 扫描与四臂回放 | 8.62 秒和 12.93 秒 |

所有结果为完整八人牌局净收益，已扣抽水。同一牌序的八次 Hero 座位轮换留在同一簇，每簇含六个牌序。覆盖七种等筹码基准及四种混合筹码组合，七组冻结合成对手。A、B、C、D 共用 Teacher 前缀、牌序、筹码、历史画像和对手随机条件。只有河牌仅余两位有底池权益、双方仍有筹码、Hero 可合法下注或加注时才切换策略。同一手触发多次，触发率计一次。

| 开发组 | 净收益 BB/100 | P95 / P99 / 最大决策耗时 | 回退 |
| --- | ---: | ---: | ---: |
| A 原 Teacher | +85.03 | 0.79 / 1.26 / 47.36 ms | 0/1,040 |
| B 原 Adaptive，正常调度 | +84.86 | 44.36 / 68.43 / 172.65 ms | 0/1,041 |
| C Adaptive 强制深推演 | +110.01 | 204.60 / 272.92 / 585.55 ms | 0/1,036 |
| D 双方范围 CFR+ | −18.82 | 166.46 / 206.49 / 253.07 ms | 0/1,033 |

| 开发配对差 | 全部筹码组合 BB/100（95% CI） | 仅混合筹码 BB/100（95% CI） |
| --- | ---: | ---: |
| D−A | −103.85 [−131.63, −76.07] | −65.04 [−99.30, −30.78] |
| D−C | −128.84 [−156.03, −101.65] | −78.65 [−110.21, −47.08] |
| C−B | +25.15 [+10.21, +40.10] | +15.95 [+0.47, +31.42] |

松凶组 D−A 为 −55.17 BB/100，95% 区间 [−112.23, +1.88]。D 的 CVaR10 为 −57.94 BB，A 为 −47.89 BB，C 为 −47.25 BB，三者最差单手均为 −300 BB。开发回放非法动作和引擎结算守恒错误均为 0。C、D 的空证据和均匀回退计数均为 0。耗时来自 Windows 11 Release 的配对回放，自收到局面计到动作返回。

C 与 D 共用公开行动、公共牌和冻结画像生成的双方范围，以及合法的半池、满池和全推尺寸。每次求解树最多新增两次加注。C 在同一对手范围内按已知 Hero 手牌做条件抽样，沿用三种后续回应假设和原稳健比较。D 在 96 次迭代内同时更新双方全范围，从混合策略抽取 Hero 动作。C、D 共用 3 秒总时限，预留 100 毫秒并预先算好 Teacher 回退。D 的终端调用八人桌引擎计算净结算，测试对账覆盖弃牌、胜负、平局、死钱、未跟注筹码、封顶抽水与零头分配。牌局范围和求解树仅由公开信息生成，D 的实际 Hero 手牌只查根节点策略。依行动变化的抽水使净收益和可随分支改变，实测收益用于本轮判断。

## 盲测门槛和成本

冻结整桌实用门槛为 +3 BB/100。以双侧 95% 簇配对区间、80% 边际检出力估算，D−A 的方差为 75,298.44，D−C 为 82,051.47，单位为簇均值 (BB/100)²。两项加上松凶保护门槛，最多需要 71,610 个独立簇，即 429,660 个牌序、约 343.7 万次 Hero 座位回放。预计至少 50.12 分钟，加入 25% 速率余量约 62.65 分钟。20 分钟预算内预计可完成 21,714 簇，按上述检出力可分辨的差约为 D−A 5.22、D−C 5.45 BB/100。盲测锁因此保持关闭。

开发证据支持暂停当前 CFR+ 配置投入。正式结论为样本预算不足，本轮只测量合成对手下的表现。旧 49 个局面保留为回归集，Adaptive V1 四档结果沿用[已发布终验](../adaptive-v1-final.json)。

## 复现

在仓库根目录运行 PowerShell。将每次复现写入新的目录。冻结脚本记录本机实际吞吐，机时估算会随机器负载变化。

```powershell
cargo build --release --locked --manifest-path candidate/Cargo.toml --target-dir candidate/target
$exe = '.\candidate\target\release\pluribus.exe'
$common = @('zoom8-fit','--anchor','zoom8-mix-trained.nrm','fast','river-trial')
$out = 'experiments/generated/hu-river-cfr-repro'
New-Item -ItemType Directory -Force $out
& $exe @common --phase scan --deals 144 --budget-minutes 2 --output "$out/scan.json"
& $exe @common --phase dev --deals 24 --budget-minutes 6 --output "$out/dev.json"
py -3 verification/hu_river_trial.py freeze "$out/scan.json" "$out/dev.json" $exe models/adaptive-v1.json models/zoom8-fast-v1-r3.nrf "$out/frozen.json"
cargo test --release --locked --manifest-path candidate/Cargo.toml --target-dir candidate/target
.\Play-Zoom8.cmd
```

[Teacher 扫描](scan.json) · [开发四臂原始结果](dev.json) · [冻结方案](frozen.json)
