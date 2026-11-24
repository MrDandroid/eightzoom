# SHARINGAN-2 Real Blueprint Inference V1 — PASS

**第一次真实策略运行和六人桌集成冒烟通过。** 六个座位全部使用公开 SHARINGAN-2 的真实 Blueprint，200/200 手完成，1,913 次决策全部找到真实策略，非法动作、结算错误、回退及中止均为 0。这里的 PASS 只指真实推理与集成，不是策略收益复现，也不是 eightzoom 八人桌晋级。

## 固定来源与规则

- 开发基点：`2aa905a585e43521c52493c4ef9afd7f3a88828b`；实验分支 `experiment/sharingan-real-blueprint-v1`。
- [上游源码](https://github.com/markokraemer/poker-sharingan/tree/6a11d9b4e44e4819ed5eacb53552118ed1374f1b)：422 个文件重新核对 Git blob SHA1；沿用 Windows 映射封装，没有修改查询、量化、扑克算法或正式 Teacher。
- [真实模型与桶表](https://huggingface.co/markokraemer/sharingan-2/tree/c97c4736260db5b34d5e6ebd0a1544fccb401cf1)：固定该 revision，HTTP Range 实际返回 206；每次成功读取的起止偏移、响应长度和分片总长度均核对。
- 六人桌，SB=50、BB=100，每席 10,000（100BB），整数单位为 0.01BB，无 ante/straddle/抽水；medium 菜单，翻前 169 类，翻后三街各 200 桶。SB/BB/UTG/HJ/CO/BTN 分别为座位 0/1/2/3/4/5。

真实模型由七个未压缩分片组成，共 **169,906,172,488 字节**。读取实际 PLCP1 文件头得到 14,497,099,617 个信息集、29 位目录、33,325,158,984 字节概率区。概率区前的元数据约 136.58GB，不能在本轮预算内全量下载，因此按需获取目录、候选键、计数块、基址和概率页。

## 实测结果

| 街道 | 纯 Blueprint 完整牌局决策 | 被动历史探针命中 | 被动历史探针真实缺失 | 原生查找+概率提取 P50/P95/P99，μs |
|---|---:|---:|---:|---|
| Preflop | 1,246 | 48 | 0 | 557.7 / 906.2 / 1,099.4 |
| Flop | 320 | 35 | 13 | 572.8 / 846.8 / 954.7 |
| Turn | 216 | 0 | 48 | 608.3 / 886.8 / 946.8 |
| River | 131 | 0 | 48 | 674.1 / 938.9 / 1,037.6 |
| 合计 | **1,913** | **83** | **109** | 详见 street-results.csv |

两组共 **1,996 次真实命中、1,716 个不同信息集键和记录索引**，不是合成数据，也未用重复查询凑足 100 条。原生查找计时排除了桶计算、网络、验证、映射和 IPC，不能当端到端延迟。

192 个探针来自合法但刻意被动的行动历史，部分历史的行动在该模型下概率为零。其缺失率为 109/192（56.77%），不能隐去，也不能外推为自然自我对弈缺失率。独立读取整个候选键区后证明确实没有这些键；不存在“未下载的稀疏洞被当成缺失”的情况。行动历史和键计算已对照训练器审查，没有发现差异。文件头 min_visits=0、dropped=0；缺失的具体训练原因仍未知，不能直接归因于导出筛选。**下载完整权重不会补出原文件不存在的键。**

200 手自我对弈的真实缺失率为 0/1,913，仅支持这批固定牌序、已到达历史。没有证明任意用户行动下都不缺失。

## 校验与重复性

真实桶 tar 下载 **276,817,920 字节**，完整 SHA256 与官方一致：

`72c46597e63c6a245037d65989e72e8d03e76078aa758f149a9b2c61694227bc`

三个真实 u16 表及 meta 文件分别完整校验，哈希见 bucket-files.json。原生 HandIndexer/BucketTables 给出 canonical index；独立解码对照全部 **811 条翻后记录的 u16 桶值**。翻前类别用独立 169 类算式核对。花色同构索引算法本身仍使用上游实现，没有宣称第二套独立复现。

所有真实命中均独立核对索引、偏移、记录边界、原始量化字节、float32 位模式及最终归一化概率。缺失记录独立核对不存在。Native 在调用未改动 Compact 前验证所有读取区间已取得真实数据；未下载的稀疏区域不能进入查询。请求仅含当前玩家底牌与已公开牌面/行动，其他玩家隐藏牌和未来牌不进入模型输入。

同一输入再次离线运行：192 个探针结果完全一致；同一 200 手的 1,913 个分布、抽样动作、200 次结算完全一致，新增网络下载 0。重跑不计为新增独立牌局。11 项 Python 独立审计测试及 5 项 Rust Release 测试通过；另经独立代码审查，无重大问题。

完整模型官方 SHA256 为 `0f57b29605cb0fc5f2ecf4c1fcb266df6321d8459784b1577a30d54bb94c5b8f`，**仅为官方公布值，本轮没有下载全文件，未重新验证该整文件或整分片哈希**。实际获取片段逐页保留 SHA256、HTTP 响应及版本来源，不能等同于全文件校验。

## 时间、内存与 I/O

- 两小时窗口：2026-11-24 18:34:36—20:34:36（中国标准时间）。网络及集成主流程约在 19:06:40 结束，未触及保护性停止；收尾审计与发布也在窗口内完成。精确时间见 session.json 和原始日志。
- 探针含按需网络：60.625 秒；200 手含按需网络：1,074.802 秒，65 个批次。主协调作业 CPU 时间观测值 72.641 秒，含其子进程；不是整轮所有工具总 CPU。
- 离线缓存重跑：探针 0.634 秒、同 200 手 20.837 秒。每结果自批次请求起的缓存响应 P50/P95/P99 为 **243.152/533.478/602.262ms**（200 手，最多 32 个活动牌局一批）。包含页校验、ACK、原生区间验证/映射/查询及 IPC；**不是单线程单决策或完整模型冷缓存延迟**。
- 原生进程 Windows 生命周期峰值工作集 **530,845,696 字节（506.25MiB）**；主流程采样最低可用 RAM **10,155,282,432 字节（约 9.46GiB）**。虚拟稀疏映射 169.906GB 不等于实际 RAM 或下载量。
- 最终 HTTP 响应体累计 **313,237,332 字节（313.237MB）**：真实桶 tar 276,817,920，真实模型片段 36,413,440，其他元数据 5,972。两次零响应体超时后恢复成功，未隐去失败尝试。TLS/HTTP 线路开销未计入该响应体口径。
- ETW 只覆盖集成测试后半段：对目标进程和最终文件对象关联，观测物理读取 **225,206,272 字节**、Hard Fault **6,089 次**。没有丢事件；文件对象重用仍有一般关联限制。不是整个实验总量。原始 whole-device 磁盘增量另存，不冒充进程归因。Hard Fault 字节不等于设备读取字节。没有精确测出缓存命中率或进程 pagefile I/O，不能以总 Page Fault 或 paging IRP 冒充。
- 数据、构建及缓存实际占用约 1.5GB，发布归档和独立复核副本合计仍低于 5GB；精确快照见 result.json。E 盘 sparse 文件保留的只是实际获取页，无合成概率填洞。真实桶表和原始下载保留在 `E:/eightzoom-real-v1-20261124`，供本机复核。

## 可复现命令（不联网、不训练）

在仓库根目录 PowerShell 运行；本机 Python 含 psutil。证据解包目录必须尚不存在。

```powershell
$py = 'C:/Users/Administrator/.codex/outputs/eightzoom-neural-runtime/Scripts/python.exe'
& $py -m unittest discover -s verification/sharingan_real -t . -v
cargo test --release --offline --manifest-path verification/sharingan_real/native/Cargo.toml --target-dir experiments/generated/sharingan-real-v1/target -j 2
& $py -m verification.sharingan_real.unpack_evidence --destination experiments/generated/sharingan-real-v1-recheck
& $py -m verification.sharingan_real.actual_validation --root experiments/generated/sharingan-real-v1-recheck --mode query --output experiments/generated/sharingan-real-v1-recheck/query-recheck.json
& $py -m verification.sharingan_real.actual_validation --root experiments/generated/sharingan-real-v1-recheck --mode drive --output experiments/generated/sharingan-real-v1-recheck/drive-recheck.json
```

上述复核使用保存的真实页和当前本机 E 盘真实桶表，不会下载数据或填充策略。完整原始 native 离线重跑命令 `python -m verification.sharingan_real.offline_replay` 已在批准时间窗实际执行并留档；该脚本故意保留本轮绝对截止时间及拒绝覆盖输出，不能在未来直接重复启动。数学/字节审计工具没有这一运行截止限制。

Release 文件为 `sharingan-real-native.exe`，SHA256：`9b49461496932f68d17b4f87f89d7384813c3c50af0426c919a70efeab967eb3`（以 SHA256.json 为精确依据）。它是 JSONL 批量查询接口，需要真实桶表、已验证片段和父协调程序；不是独立 GUI 或包含完整模型的软件包。构建命令和协议见 verification/sharingan_real/native/README.md。新机器须先准备固定提交的上游源码与既有 Windows shim；本轮没有安装软件。

## 交付与决定

evidence.tar.gz 保留真实页、HTTP 账本、全部查询及完整牌局、独立解码、桶索引、资源/ETW 和离线重复日志；evidence-manifest.json 逐文件校验。实际策略示例见 actual-examples.json，全部状态与概率见归档内 real-records-enriched.jsonl。源代码位于 verification/sharingan_real，完整来源审计在 source_audit.json。as-run-source.tar.gz 与对应 manifest 保存实际执行时源码的原始字节；提交中的可读文本只统一换行为 LF，runtime-source-sha256.json 记录提交文本校验。公开数据按上游许可保留 UPSTREAM-LICENSE。

1. **是否第一次真正运行训练出的策略？是。** 本轮真实权重与真实桶表均实际读取，四街均有真实输出。
2. **能否独立完成六人桌决策？在本批 200 手中可以。** 六个玩家全为真实 Blueprint，无 Teacher/NFSP/搜索/替代策略；没有覆盖任意偏离历史的保证。
3. **是否有大量缺失？自然自我对弈本批为零；被动探针 109/192 缺失。** 两种分布必须同时披露。
4. **Windows 是否足以支持真实推理？本轮真实按需片段链路已实证可运行。** 完整权重本地加载后的冷缓存和长期交互仍未验收。
5. **是否值得下载完整权重？值得作为下一项有条件的本地模型验证，但须先决定偏离模型支持历史时的处理要求。** 全量下载能减少远程按需读取依赖，不能修复已不存在的信息集，也不能证明八人桌或真人牌力。本轮未启动下载；等待用户决定和新预算。

未做收益复现、真人对战、八人桌迁移或训练。现有 eightzoom 正式练习版本保持原样。
