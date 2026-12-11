# V7 索引与行动路线离线实验

## 索引读写

本机 20 线程基准对 600 万条合成记录进行一次插入和五次查询更新，共 3,600 万次索引操作。初始规模参数为 22 位时，在线扩容原型每条约占 34.0 字节，分层原型约占 26.3 字节，追加溢出块原型约占 18.9 字节。三者最终校验值相同。追加方案的吞吐低于在线扩容方案。初始规模改成 18 位时，分层方案约占 34.8 字节，在线扩容约占 28.2 字节，省内存的排序出现逆转。字节数包含索引空位，分母是实际记录数。吞吐的单位是每秒索引操作，不能直接换算为完整训练迭代。[22 位日志](20261211-v7-append-buckets/unique-grow22.log) · [18 位日志](20261211-v7-append-buckets/unique-grow18.log) · [较少查询的日志](20261211-v7-append-buckets/frozen-6m.log)

复现需要 Rust、PowerShell 和与 V7 构建一致的 Sharingan `blueprint`、Rayon 以及其传递依赖。可使用已有的 `zoom8_mccfr` Release 构建目录；其中应各有一份对应的 `.rlib`。编译上游依赖的方法见本仓库 [训练器 Cargo 配置](../learning/zoom8_mccfr/Cargo.toml)。从仓库根目录执行下面命令，把路径替换成该机实际路径。程序运行时自行生成合成索引记录，输出校验值、吞吐和分配大小。未使用桶表或训练存档。

```powershell
$deps = 'D:/path/to/release/deps'
$program = Join-Path $env:TEMP 'eightzoom-index-bench.exe'
./experiments/20261211-v7-append-buckets/build.ps1 -Dependencies $deps -Output $program
$env:BENCH_BASE_BITS = '22'
$env:BENCH_REPEATS = '5'
& $program 6000000 online tiers append fixed
$env:BENCH_BASE_BITS = '18'
& $program 6000000 online tiers fixed
```

## 行动路线与局面合并

三个种子的历史遍历投影共计 62,091,747 条原始记录。要求完整抽象行动顺序、当前街、行动位置、手牌分组及有序动作角色一致后，样本中最多还有 5,133,521 条可省，约为 8.27%。这一上限尚未要求具体跟注价格、下注金额和收益一致。[结构检查](20261211-route-value-audit/structural.json)

同牌换座的三个留出评分中，符合条件且真正改变动作的牌序簇均为 0。结果无法确定共用打法是否能改善整手收益。另一个受限案例从两条真实平均策略记录重建合法状态，观察到不同的打法；其对手范围为实验指定分布。该案例能展示局面差异，不能估计这种差异在玩家群中的频率。[独立复算](20261211-route-value-audit/verified-115200.json) · [邻近局面对照](20261211-route-value-audit/verified-115200-neighbor.json) · [较大存档对照](20261211-route-value-audit/verified-2571670.json) · [具体案例](20261211-route-value-audit/witness/average-witness.json)

保留了原始 Rust、Python、PowerShell、冻结协议和紧凑输出。原实验脚本使用既有 Windows 工作区布局和已编译的 Rust 库。要从头重放，需要另外准备原版 V7 真实桶表、匹配的配置、种子 11 的 2,571,670 次检查点及只读索引、A11 的 115,200 次平均策略。原编译入口分别为 [capacity](20261211-route-value-audit/capacity/reproduce.ps1)、[witness](20261211-route-value-audit/witness/reproduce.ps1) 和 [paired](20261211-route-value-audit/paired/build.ps1)。在不同机器上需映射脚本里的 `E:/eightzoom` 路径，或替换为对应的依赖、数据和工作目录。邻近局面及其解释版本各有对应的冻结协议和构建入口。

已有原始分簇日志时，按 [文件哈希](20261211-route-value-audit/paired/evidence-sha256.json) 核对，将其放回 `paired/` 和 `paired/neighbor/` 对应目录，再运行下面的 Python 标准库命令。原始大日志、模型和预编译程序保存在实验数据目录，本源码归档只带紧凑结果。

```powershell
python ./experiments/20261211-route-value-audit/recheck.py 115200 2571670 115200-neighbor
```
