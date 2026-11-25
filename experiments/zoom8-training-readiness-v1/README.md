# 八人桌训练扩大准入与资源标定 V1

工程结论：PASS，仅限已测范围；大规模资源需求：INCONCLUSIVE；策略收益/真人牌力：本轮未验收。
当前可进入下一档有保护线的训练，不能据此批准无上限一亿次、宣称与Pluribus完全等价或已经学出强策略。

## 已实现与验证

- 独立新程序zoom8_scale_v1，规则8席各200原始BB，SB100/BB200/固定UTG活Straddle400ticks，5%抽水封顶10BB，翻前结束免抽水。
- PLSA2/u64后续街快照：独立600次精确累计153000；旧PLSA1/u16会饱和到65535。旧格式/旧程序不变，新格式拒绝混用。
- 可选CAS遗憾增量：保留旧训练器默认false，候选配置固定true。密集同单元并发测试复现旧Hogwild增量覆盖，新1/2/4/8线程精确计数通过。串行舍入/上下界语义相同；并行策略读和轨迹仍异步。
- 工作线程、策略表容量、两个不可覆盖保存点可配置；内存分配前检查两份Store加4GiB余量。资源变化/原始父文件变化会拒绝错误恢复。
- 103项原生测试、30项候选/保留入口测试、5项控制器测试通过；真实训练模型查询另有1项独立检查。
- 真实200桶、当前10BB规则的279个状态/9条历史覆盖四街；1326种底牌属于169类。历史键/菜单/隐藏与未来牌泄漏的三个负控均确实失败。共用Hand/Waugh索引原语，非整个规则的独立形式化证明。
- 实际小型已知答案多人博弈通过；两次真实核心更新的Fold/Call价值0/-60对应遗憾值[30,-30]和[30,-90]。
- 原生phi并行测试的串行有限样本界不普适；此phi不用于候选最终翻前输出，最终使用冻结完整迭代后的完整对手分支Overlay。未证明八人一般和/抽水博弈收敛。

## 实际执行

预先冻结33作业，33成功：18次训练、15次实际恢复、18个不可覆盖检查点。42,000次实际迭代=336,000次玩家遍历，完整训练手数未独立计数。三个种子均从空状态到10000；15个早期保存点无翻后快照，三个10000保存点各有1份。
标定子作业累计202.059秒（不含开发和编译）；整体从记录建立至交付仍低于120分钟。标定时唯一逻辑文件约6.168GB，构建约1.575GB，合计7.21GiB；非独立物理分配测量。
实际采样最低可用RAM18.905GiB，最低E盘空闲156.911GiB，最高进程树工作集2.487GiB。未测承诺内存/页面文件归因，不能把RSS直接当总RAM需求。未使用GPU训练、API或服务器。

每档三个配对种子、1000次迭代，含加载/累计/保存的受保护作业墙钟：

| 工作线程 | 汇总迭代/秒 | 平均耗时秒 | 采样峰值GiB |
| --- | ---: | ---: | ---: |
| 1 | 291.80 | 3.427 | 0.667 |
| 2 | 272.38 | 3.671 | 0.691 |
| 4 | 300.96 | 3.323 | 0.669 |
| 8 | 298.63 | 3.349 | 0.701 |

这是短任务、固定线程顺序、未严格冷缓存控制的描述性结果，无有说服力的端到端多核加速。不能据此选定大模型的最优线程数。

串行1000→10000三个种子分别32.547/32.078/31.219秒，训练峰值2.232/2.211/2.139GiB；恢复最高2.487GiB。总阶段耗时约45.22%校正平均策略、35.02%检查点发布、2.86%原生遍历。发布包含序列化/读取/写出/哈希；尚未用设备IO归因独立分离CPU和磁盘瓶颈。

## 实际模型查询与限制

六份实际训练导出×279探针=1674次查询。252次翻前命中，其中24次有效非零权重，228次空权重均匀；另180次翻前缺失。1242次翻后全部缺失并显式均匀回退。独立二进制解码与原生查询一致，所有概率合法归一化，六个模型前后SHA相同。该诊断集不是牌力验收集，也不是完整覆盖率估计。
全部18检查点的原始状态、校正累计、宽快照、模型、侧文件哈希又经独立逐文件复核；实际错线程/错容量恢复均拒绝且原配置不变。原模型、Teacher/NFSP和现有练习桌保持冻结。

## 后续决策

当前电脑足够继续有保护的下一档，现无依据先租64物理核/512GB。建议下一轮先单种子50000次、1工作线程、slots=2^26、两个保存点10000/50000；最多30分钟、14GiB进程工作集、系统可用>=4GiB、E盘>=80GiB、新数据<=10GiB。它是建议的新实验，不属于本轮冻结33作业，尚未启动。
单种子通过后才决定三个种子及更高阶段；用同一批独立公开状态探针和完整牌局配对收益检查翻后复用和收益，不以条目数、训练次数或非均匀概率替代牌力。平均策略存储/累计和持久化是后续明确的工程优化对象，须保持数学定义并单独验证。
1亿次的CPU/RAM/磁盘/耗时仍无法可靠给定；信息集与校正表增长、抽象误差、后期缓存/IO和策略质量未被这次短测覆盖。

## 文件与复核

Windows程序：E:/eightzoom/outputs/zoom8-training-readiness-v1/release/zoom8_scale_v1.exe。SHA256：5d6d9b5f5be95274681732baa809ab2be3189627b1dce77e79cb1fa1347028d6。
完整原始作业/资源/阶段耗时/模型：E:/eightzoom/outputs/zoom8-training-readiness-v1。所有模型SHA见all-checkpoint-integrity.json，源码归档见sources.zip和manifest.json。
在现有完整E盘项目中复核（干净机器需先按learning/zoom8_mccfr/README.md恢复固定上游及真实桶表）：

```powershell
cd E:/eightzoom/worktrees/universal-zoom8
$env:ZOOM8_REAL_BUCKETS="E:/eightzoom/data/eightzoom-real-v1-20261124/buckets-200"
$env:ZOOM8_ACTUAL_QUERY_ROOT="E:/eightzoom/outputs/zoom8-training-readiness-v1"
cargo test --locked --offline --manifest-path learning/zoom8_mccfr/Cargo.toml --target-dir E:/eightzoom/build/training-readiness-v1 -j 2
cargo test --locked --offline --manifest-path learning/zoom8_average_v2/Cargo.toml --target-dir E:/eightzoom/build/training-readiness-v1 -j 2
E:/eightzoom/outputs/eightzoom-neural-runtime/Scripts/python.exe -m unittest verification.zoom8_selfplay.test_readiness_calibration
```

冻结/运行入口是python -m verification.zoom8_selfplay.readiness_calibration freeze和run。当前目录已完成并拒绝覆盖；不得删结果或换输出根来重置本轮预算。独立重跑须新批准预算并保存新的实验身份。
新候选原生命令示例（只在新批准的受保护任务内执行）：

```powershell
E:/eightzoom/outputs/zoom8-training-readiness-v1/release/zoom8_scale_v1.exe --seed 11 --threads 1 --slots 67108864 --checkpoints 10000,50000 --target 10000 --seconds 900 --buckets E:/eightzoom/data/eightzoom-real-v1-20261124/buckets-200 --out-dir E:/eightzoom/outputs/NEW-APPROVED-RUN
# 相同配置追加 --resume --target 50000 可从同一新任务的已验证保存点继续；外部控制器必须继续保护总时间/RAM/磁盘。
```
