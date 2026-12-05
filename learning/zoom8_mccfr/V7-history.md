# V7 下注顺序验证

V7 沿用 V6 的公开局面和手牌桶，每次行动前把街道、相对庄家的行动位置、合法菜单中的动作及其含义依次加入 64 位历史键。跨街继续累积。实际筹码金额仍由原下注菜单解释。这个键不能还原原始牌谱，也存在有限位数哈希的碰撞可能。

训练器与出牌评估器共用同一个动作编码。翻前补充记录的抽样随机序列继续使用 V6 原有的动作编号。V6 的旧表中没有分路线的独立统计，V7 使用独立存档格式。

## 本机复验

在当前分支根目录用 PowerShell 执行。把最后一行的输出目录设为尚不存在的目录。需要原有桶表和工作区已固定的 Sharingan 编译依赖。

```powershell
$env:CARGO_TARGET_DIR = 'E:/eightzoom/build/v7-full-history'
$env:CARGO_BUILD_JOBS = '3'
$env:CARGO_NET_OFFLINE = 'true'
$manifest = 'learning/zoom8_mccfr/Cargo.toml'
cargo test --release --locked --manifest-path $manifest --lib mixed::history_tests
cargo test --release --locked --manifest-path $manifest --bin zoom8_mccfr profile_tests::v7_
& 'E:/eightzoom/outputs/eightzoom-neural-runtime/Scripts/python.exe' learning/zoom8_mccfr/tests/v7_zero_step_e2e.py --release --buckets 'E:/eightzoom/releases/mixed-50-300bb-v6-fill/训练控制台/buckets' --out 'E:/eightzoom/outputs/v7-history-repeat-01'
```

最后一项将指定动作权重写入两条训练记录，累计一次平均策略，反转当前偏好，再导出平均策略并调用评估器实际出牌。复验读取同一手牌桶的两条记录，同时检查第三条未收录路线会报告缺失。测试用存档的迭代标签仅供导出器核验日程，实际执行的 V7 训练迭代数记录在 `zero-step-training.json`。

本分支的 `evaluate` 支持 V7 对既有合成对手的决策。原 V6 的冻结模型互打工具只接受 V6；跨版本互打时，每个出手座位必须按该模型的版本查询策略。
