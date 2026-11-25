# 三种子同轨迹续训：50000 → 100000

三个种子11、22、33均从原有50000次检查点正常续训到100000次，分别保存75000和100000两个新检查点。六次训练均正常退出，没有触发内存、磁盘或时间保护。原生配置与各自父版本逐字节相同，原MCCFR核心源码和原发布程序未改。训练不使用Teacher标签、估值或回退。

工程与恢复链路验证通过。新开发牌序支持早期学习改善，策略未晋级，真人牌力没有证据。

## 本轮实际改动

新增continue入口和独立子运行目录。父配置字节及其SHA继续作为平均策略的原始身份；新continuation-plan.json仅扩展保存点和运行上限。父模型只读加载，不跨盘复制或修改。子运行拥有自己的锁、原生训练状态、平均策略累计、快照和不可覆盖推理导出。原生训练算法、随机序列、每1000次修正累计和每10000次翻后快照均保持不变。75000保存点的翻后平均包含截至70000的七个快照，100000包含十个快照。

16项原生测试及8项控制器测试通过，包含两次恢复后与连续训练的六份检查点文件逐字节相同、父文件未改、跨快照保存点、超时恢复、损坏/错父目录/错配置拒绝、评测输入身份和异常中断预算保护。独立审查发现的三项控制器问题修复后再冻结、执行。未重新训练原有50000次。

## 实际训练与评测

每个种子新增50000次迭代，每次含八个玩家遍历，合计新增1200000次玩家遍历；修正轨迹累计2400000次玩家遍历。训练完整手数未单独计数，遍历和平均策略树节点均不能冒充手数。

评测沿用同一原生裁判、规则、抽水、三个冻结合成来源和八个Hero轮换。原512簇牌序评测50/75/100k共九个模型；新2048簇牌序仅评测50/100k共六个模型，均另含均匀与弃牌/免费过牌对照。共528384手完整评测。全部牌序选择在查看本轮结果前冻结。统计单位为独立牌序簇，座位、来源与种子在同一簇内合并，不能增加独立样本数。这两套均为开发评测，无正式盲测。

新2048簇开发牌序，100000相对50000的配对净收益差：

| 策略 | 原始BB/100变化 | 名义95%区间 |
| --- | ---: | ---: |
| 种子11 | +82.74 | [+16.30, +149.18] |
| 种子22 | +56.57 | [−4.06, +117.20] |
| 种子33 | +129.76 | [+65.66, +193.86] |
| 等权种子混合 | **+89.69** | **[+48.42, +130.96]** |

新牌序的混合策略绝对收益由−261.51变为−171.82BB/100，仍显著亏损。100k相对弃牌/免费过牌对照为−135.23BB/100，配对区间[−237.02, −33.43]，仍未达到可用强策略标准。三个来源的改善分别为rank_price_tree +125.69、categorical_spend_budget −38.56、synthetic_stochastic_lag +181.93BB/100；categorical组退步区间[−69.13, −7.99]。来源分歧不能由整体改善掩盖。

复用512簇牌序的混合收益依次为+2.45、−10.44、+30.23BB/100，50k→100k变化+27.78，区间[−55.80, +111.36]，证据不足。没有根据结果换牌序或增加某个模型的评测次数。

新牌序正导出权重查询占比：翻前29.17%→48.71%，Flop2.27%→6.31%，Turn0.51%→1.39%，River0.069%→0.324%。这是各自实际到达路径的查询统计，不是共同探针覆盖率或动作正确率。缺失或空权重仍显式均匀处理；均匀未访问原生遗憾值行的采样累计也可能产生正导出权重。

两套牌序各阶段的CVaR10、最差10%平均与最差单手仍为−200BB。非法动作、形状不一致及筹码守恒错误均0。全部九份父/子检查点文件SHA与原生记录结构通过独立检查；各评测模型的前后SHA一致。50k父模型和75k子模型均在实际续训恢复中完成完整见证加载；没有额外声称100k累计文件又做过一次真实恢复。独立统计复核见reviews/final-evidence-review.md。

## 资源与结论

本次受保护子进程累计约1668秒，其中六次训练约1443秒。连同上一轮任务和两次300秒开发预留，共3121秒，未超过原7200秒预算；预留不是开发耗时实测。新阶段峰值进程树RSS16.93GiB，最低可用RAM4.09GiB；归档前C盘空闲约70.35GiB，新阶段不同逻辑文件约63.03GB，硬链接只计一次，不等同物理磁盘分配。E盘及C盘保护线分别为500GiB、64GiB，均未触发。CPU/RSS为采样数据；未使用GPU训练、收费API或服务器。

本轮正常结束于预先声明的100000目标，并非资源故障。后续扩大已有正向学习依据，但必须先处理内存增长：实测可用RAM距4GiB保护线仅约0.09GiB。该结果不意味着无限增加训练必然成功。现有练习桌和已发布策略保持不变。

## 文件与复现

新模型：C:/Users/Administrator/.codex/outputs/eightzoom-average-continuation-v1/seed-{11,22,33}/checkpoint-{75000,100000}。父模型仍在E:/eightzoom-selfplay-200bb-v1-20261125/average-correction-v1/pilot。完整SHA256清单位于evidence/integrity-audit.json；未把多GB权重复制到Git。

Windows程序：experiments/generated/zoom8-average-continuation-target/release/zoom8_average_v2.exe，SHA256为66ba54d7712c652be4b109e42a8afa384b06f191c5b5e11a3b731444b1034b6e。原7c44程序保留。sources.zip绑定本轮冻结源码；原始查询与资源日志为单个gzip流分片，清单与解压校验记录在archive.json。首次独立核对脚本因Windows长路径前缀的字符串比较失败，改用同一文件身份核对后通过；两次日志均保留，未修改训练或模型。

本轮实际执行命令如下；已有目录、作业或结果拒绝覆盖：

```powershell
cargo test --locked --offline --manifest-path learning/zoom8_average_v2/Cargo.toml --target-dir experiments/generated/zoom8-average-continuation-target -j 2
cargo build --release --locked --offline --manifest-path learning/zoom8_average_v2/Cargo.toml --target-dir experiments/generated/zoom8-average-continuation-target -j 2
python -m unittest verification.zoom8_selfplay.test_average_continue
python -m verification.zoom8_selfplay.average_continue freeze
python -m verification.zoom8_selfplay.average_continue train
python -m verification.zoom8_selfplay.average_continue judge
python -m verification.zoom8_selfplay.average_correction verify-archive experiments/zoom8-average-continuation-v1
```

从父提交1546a9a准备固定上游依赖和真实桶表后，可用归档的冻结源代码与完整命令复现。受保护控制器依赖此前作业的完整预算记录；缺失历史结果或存在中断但没有计时记录时会拒绝启动，不能通过换输出目录重置预算。新路径需使用尚不存在的ZOOM8_CONTINUATION_ROOT，并在独立复现环境恢复预算日志；不应在原结果目录重复执行。原生continue也可用--parent-run、--out-dir、--seed、--buckets、--target和--seconds构造独立续训，但应沿用控制器的资源保护。
