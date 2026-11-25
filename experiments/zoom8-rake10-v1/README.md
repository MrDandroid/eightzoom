# 当前自我对弈规则：抽水封顶10BB

用户要求将后续抽水封顶从5BB改为10个原始BB。当前配置为configs/zoom8-selfplay-current.json：八人桌、每席200BB、SB100/BB200/UTG活Straddle400 ticks、无Ante、5%抽水、封顶2000 ticks（10BB＝20 Chip）、翻前结束免抽水。其他训练数学、动作菜单和采样频率保持不变。

新训练入口从该配置构造规则，使用独立zoom8-corrected-early-pilot-rake10-config-v1身份。继续或恢复旧5BB模型时，配置比较在读取权重或创建输出前拒绝；不能把原10万次模型、累计策略和收益报告换标签当成10BB结果。原生历史默认值、Teacher等冻结策略、旧配置、旧实验和原7c44/66ba程序不变。

实际验证：20项原生测试通过。四项新增规则测试修改前均失败，修改后通过，覆盖当前配置、全桌全下封顶2000ticks、小底池5%、翻前免抽水、主池/边池全局封顶、未匹配筹码全额退回，以及旧5BB父配置拒绝和父文件未改。第一次测试编译因调用私有结算辅助函数失败，改用真实公共牌/底牌与公开payoffs接口后再确认四项预期断言失败；原始日志保留。

Windows Release构建成功。新程序experiments/generated/zoom8-rake10-target/release/zoom8_average_v2.exe，SHA256为1ebee27be1c45e07c63817d9b3f928694ae6e2a7105725e29160edceb59bf8a9。使用真实5BB父目录执行新程序，实际返回“parent cap=5BB, requested cap=10BB; changed rules require a new run”，且未创建子输出目录。该检查只读取真实桶表与父配置，未加载或更改父权重。

本次仅修改规则和验证，没有开始10BB大规模训练，也没有新的10BB牌力或收益结论。此前+89.69BB/100改善仍属于旧5BB规则。

```powershell
cargo test --locked --offline --manifest-path learning/zoom8_average_v2/Cargo.toml --target-dir experiments/generated/zoom8-rake10-target -j 2
cargo build --release --locked --offline --manifest-path learning/zoom8_average_v2/Cargo.toml --target-dir experiments/generated/zoom8-rake10-target -j 2
```

新10BB训练必须使用新的运行目录；历史5BB研究需要使用原封存源码/程序。实际规则文件与源码哈希、测试/构建/真实拒绝日志保存在本目录，独立审查见review-report.md。
