# SHARINGAN-2 Runtime Compatibility Pilot V1 — 实测交付

2026-11-24。分支`experiment/sharingan-runtime-compatibility-v1`，起点`9c17b47c0d73530138b455dddb3ab82c7872ae22`。

**最终结论：INCONCLUSIVE。Windows原生小文件兼容子项PASS；WSL2未安装，跨环境性能和策略一致性未完成。** 本轮停止，没有安装／下载完整权重／启动训练或搜索，不自动进入下一阶段。

## 1 直接回答

| 问题 | 回答 |
|---|---|
| Windows能否运行？ | 原样上游有Unix依赖；本轮在隔离副本加入OS封装后，已在Windows编译并运行真实上游Compact／桶查询和96个合成策略查询。不是完整SHARINGAN-2或完整HTTP服务认证。 |
| WSL2是否更合适？ | 它更贴近上游Linux接口，预计少移植代码；性能没有实测，不能说一定更快。当前机器未安装，禁止擅自安装。 |
| 是否必须Linux？ | **不是必须**：原生Windows库级兼容路径已有实测。若要求原样运行完整上游Linux工具链，WSL2是更直接的候选。 |
| 32GB是否值得尝试169.9GB mmap？ | 对64位只读映射，技术上值得继续受控验证；映射不要求同等大小RAM。本轮1GiB完全容得进缓存，没有证明169.9GB文件缺页后的性能。 |
| 现在是否下载完整权重？ | **不建议立即开始。**仍缺大于可用RAM的代表性访问验证、真实文件完整性验证和完整推理服务构建；WSL比较若要补齐还需批准安装。当前没有下载授权。 |

当前推荐先保留**Windows原生隔离推理验证路径**，因其已实测且不改系统；WSL2为保持上游Linux工具链的备选。这个推荐不代表性能胜出，不把实验封装并入正式软件。

## 2 执行边界与证据

固定上游`6a11d9b4e44e4819ed5eacb53552118ed1374f1b`。原缓存422个文件在准备和最终核对时均匹配GitHub blob；缓存及eightzoom正式源码／Teacher／原模型未修改。

对上游源文件的修改均位于`experiments/generated/sharingan-runtime-v1/upstream/`的实验副本。原始差异保存为`os-only.patch`，新增实验封装源码在`verification/sharingan_runtime/windows_compat.rs`。既有文件只改3个：

| 文件 | 变化 |
|---|---|
| blueprint/src/compact.rs | 条件编译Unix导入和原mmap封装；Windows使用新映射边界。 |
| blueprint/src/snapshot.rs | Windows导入等价的定位读写trait；其余逻辑未改。 |
| blueprint/src/lib.rs | Windows下注册新模块。 |
| 新windows_compat.rs | 99行（含测试）：只读映射、生命周期、独立文件游标的定位IO。 |

从原始`Quantise a distribution`注释开始至compact.rs末尾，量化、头解析、find／entry／lookup／probs和导出builder函数体逐字保持不变。牌力、同构、桶查询、菜单、信息集hash、遗憾更新及策略平均代码均未修改。

为避免引入无关网络适配器，实验runner使用一个最小facade，**原样复制**上游`arena/bench/src/bp.rs`、`policy.rs`和`compact.rs`；它不是另写一套扑克策略。构建全部使用`--offline`，没有安装依赖或软件。

## 3 Windows接口与维护范围

### 映射与随机IO

- Unix `mmap(PROT_READ,MAP_PRIVATE)`在Windows副本使用`CreateFileMappingW(PAGE_READONLY)`＋`MapViewOfFile(FILE_MAP_READ)`，映射长度取文件长度，未使用会为整个视图预留写入承诺的FILE_MAP_COPY。
- 保留文件和mapping句柄，drop时UnmapViewOfFile＋CloseHandle。映射期间拒绝写共享，适用于不可变策略文件；这比一般Unix open严格，不是通用文件描述符兼容层。
- Windows页基址满足4096对齐；PLCP内部section偏移仍为4096对齐，不改任何文件字节。
- `madvise`在此试验封装中明确为no-op，未实现随机预读、预取或巨大页性能优化；不能假设`warm()`在Windows具有Linux相同效果。
- Rust Windows `seek_read/seek_write`会改变游标，不能直接替代pread/pwrite。封装每次ReOpenFile取得独立file object，再循环定位读／写，处理短读、EOF、WriteZero和偏移溢出。**每次重新开关句柄的开销包含在随机读取实测中。**
- 标准Rust线程、Rayon、AtomicU64／AtomicI32在本机x86_64不需要替换。store里的巨大页建议原本已有Linux cfg。没有为迁就Windows改算法或浮点运算。

完整写入／检查点流程还涉及文件替换、rename、打开句柄和故障恢复语义；本轮只测定位写入与原游标隔离，没有验收整套训练持久化。

### 实际构建状态

原版上游Windows编译14个Unix相关错误已有阶段0实测记录。本轮实验副本的Blueprint、abstraction、同构、规则及最小policy facade和runner均离线Release编译成功。

完整`sharingan-serve`离线构建尝试退出101：本机缺缓存包`async-trait v0.1.92`，Cargo在offline模式拒绝下载。因此**完整HTTP服务未编译完成，未启动服务、未运行HTTP请求**。这不是新算法失败，也不能据此说所有完整服务的Windows依赖都已检查完。

## 4 小文件与策略格式

实验数据保留在`E:/eightzoom-runtime-compat-v1/`，合计1,350,572,612 bytes，约1.26GiB。没有预训练权重：

1. `stress-1g.plcp`：恰好1,073,741,824 bytes；67,108,864个索引行、每行3动作，原始概率[51,76,128]，完整PLCP1头／dir／keys／na／base／blob。索引键为等间距合成数值，不代表真实手牌分布。各区和padding顺序实际写入；Windows查询分配字节也为1GiB，sparse／compressed属性均为false。
2. `legal-contexts.plcp`：95个不同信息集，来自4副完整被动行动牌序的96个决策，四街各24个。真实六人100BB引擎、medium合法菜单、HistKey和infoset_key生成输入；策略概率人为构造，无训练、无策略质量含义。
3. `buckets-synthetic/`：flop／turn／river原始LE u16文件和`meta.txt`，与真实表长度相同；每行值=index%200。只是格式／查询用表，**不是实际权益聚类桶**。

### PLCP1审查

固定源码`compact.rs:12–28,214–244,299–338`：

- 4096-byte header，magic=`PLCP1\0\0\0`；小端u64。
- 字偏移8/16/24为n、dir_bits、blob_len；32–64为dir／keys／na／base／blob偏移；72–112为来源统计、flags、过滤数及file_len。
- dir有2^D+1个u64，keys为排序u64，na逐行u8，base为每64行一个u64，blob拼接逐行动作概率字节。
- 每行概率总和255，原函数按`u8 as f32 * (1.0/255.0)`解码；必须保持该f32计算顺序。
- 真实桶表为无头LE u16数组，meta声明每街桶数。当前同构路径[2,3]/[2,4]/[2,5]，翻前169类。

格式没有完整的规则／菜单／桶版本自描述，部署仍需外部SHA和manifest。上游reader也没有全面检查对齐、dir／base／na及概率等不可信输入；本轮先用独立安全字节解码检查自己的已知夹具，**没有把可能触发unsafe访问的错位文件送进上游lookup**，也没有声称完成文件解析加固。

### 查询正确性实测

- 96/96个查询成功，覆盖四街各24个，实际95个不同索引行，跨过63/64/65 base边界。
- 上游信息集hash与独立Python整数实现一致；翻前类别与独立公式一致；翻后表查询与已知合成index%200规则一致。
- 原`Compact::probs`结果与独立文件解码的**f32 bits逐位一致**。相对于q/255的最大绝对误差7.34e−8，最大归一化误差9.13e−8。
- 缺失key／动作数不匹配均返回false，输出缓冲不被污染。
- 这些是Windows对独立参考的校验，**不是Windows对WSL的输出一致性**。被动前缀不覆盖加注历史／off-menu翻译和真实模型桶的质量。

## 5 1GiB性能实测

三个独立进程重复**同一确定性访问序列**，每个进程先顺序读完整文件两遍，然后随机读、mmap、重复同页和索引查询。没有清理系统缓存、重启或施加内存压力。

因此第一遍仅为“新进程／新映射的首次访问”，**不是冷盘**。生成文件和顺序读都可能／已经把数据留在系统文件缓存。第二遍为重复同序列。以下是三个进程的分位数范围，不是置信区间；µs为微秒。

| 操作 | 遍次 | P50 µs | P95 µs | P99 µs | 所有进程最大 µs |
|---|---|---:|---:|---:|---:|
| 顺序1MiB读取＋checksum | 首遍 |161.3–162.9|196.7–204.3|275.0–295.9|606.0|
| 同上 | 重复 |157.3–162.9|192.5–242.6|264.3–362.8|609.5|
| 定位随机读取4KiB＋checksum | 首遍 |11.4–11.5|17.5–18.1|23.7–29.8|131.8|
| 同上 | 重复 |11.2–11.4|18.2–18.9|27.0–45.2|739.0|
| mmap随机页读取1 byte | 首遍 |1.1|1.5|1.7–1.9|174.2|
| 同上 | 重复 |0.1|0.3|0.4|99.9|
| mmap固定同页读取1 byte | 两遍 |计时器下限|0.1|0.1|6.3|
| 原Compact::find＋entry | 首遍 |2.3–2.4|4.6–4.8|5.4–5.7|96.4|
| 同上 | 重复 |0.6|0.8|0.9–1.0|89.0|

顺序各遍1024次；随机定位各遍8192次；随机页各遍131072次；同页各遍65536次；索引各遍20000次。每对重复遍次checksum一致。

不能把不同操作作等量比较：定位读包含ReOpenFile／CloseHandle、4KiB真实读取与checksum；mmap页探针只读取1 byte；Compact计时前选择key本身已经触碰一部分key页。记录的“名义页访问字节”含重复页，不是实际磁盘流量或不同驻留页总量。顺序缓存读取约5.7–6.1GiB/s也不是SSD实测速率。单页0.0µs仅说明计时粒度／开销下限，不是零耗时。

## 6 地址空间、驻留、文件缓存与缺页

第1进程示例，单位MiB；所有完整快照在result.json，其他进程结果保留：

| 时点 | 进程VA已使用 | 进程RSS／working set | Private commit | 总缺页计数 |
|---|---:|---:|---:|---:|
| 映射前 |4147.65|3.86|0.64|1035|
| 映射1GiB后、尚未触碰 |5171.65|3.89|2.64|1043|
| 首次mmap随机页后 |5173.68|408.90|4.81|105497|
| 重复mmap序列后 |5173.68|408.90|4.81|105755|
| 最后触碰后 |5173.68|409.36|5.31|105871|
| 解除此映射后 |4149.68|6.58|3.31|105877|

这直接证明本夹具“增加1GiB映射VA”不等于“立刻多用1GiB物理RAM”。并未证明169.9GB连续视图或其随机工作集性能，后者本轮未测试。

指标解释：

- VA是已保留／提交地址区域，不是RAM；RSS包含共享文件映射的驻留页，不能和系统文件缓存简单相加。
- PrivateUsage与API中的PagefileUsage是私有承诺／commit计账，**不是该进程实际写进pagefile的字节**。本轮未测逐进程实际Swap IO。
- GetPerformanceInfo的SystemCache为全系统缓存／standby等统计，约10GiB，不是此文件独占缓存。
- Windows PageFaultCount为总fault；不能拆成Linux major／minor，也不能从该计数断言SSD读取量。两项在结果中留null。
- 解除映射不清系统文件缓存；反复进程仍可能从缓存读取。文件命中率、真实冷盘、重大缺页延迟和超RAM工作集均未完成。

## 7 WSL2：研究结论、未运行部分与批准边界

本轮再次只读执行`wsl --list --quiet`，返回1并明确“未安装适用于Linux的Windows子系统”。**未安装Ubuntu／WSL、未启用Windows功能、未写.wslconfig、未重启。**

| 指标 | Windows原生 | WSL2 |
|---|---|---|
| 上游编译 | 原版失败；隔离OS封装的库／runner实测成功；完整HTTP服务离线依赖未齐 | 预计匹配原Unix接口，未实测 |
| mmap支持 | 1GiB只读映射实测 | x86_64 Linux原mmap预计支持，未实测 |
| 小文件随机读取 | 已实测，见表 | **未实测** |
| 策略文件接口 | 原Compact实际调用，96个合成查询 | **未实测** |
| 两环境策略一致性 | 无跨环境证据 | **未实测** |
| 内存／缺页 | VA／RSS／commit／总fault实测，major／minor不支持 | **未实测** |
| 运行维护 | 需维护3文件OS接缝＋新封装；本次仅本地不可变普通文件 | 更贴近Linux源码，但新增VM／发行版／磁盘／内存管理 |
| 对现有环境 | 本次仅生成实验文件与程序，不改系统 | 安装将启用系统功能、下载组件，可能重启，须批准 |

官方资料支持的可行性判断，不是本机性能数字：

- E盘默认经DrvFs挂在`/mnt/e`。Linux下访问该路径与在E盘承载的ext4.vhdx内访问`/home/...`是两种路径；微软建议Linux工作负载的数据放Linux文件系统，不能据此直接填“更快X倍”。
- WSL2的64位Linux可尝试同样的只读mmap；169.9GB主要先占VA，实际触页受guest缓存、host缓存和磁盘影响。
- 当前文档默认WSL内存上限为Windows RAM的50%（本机约16GB），Swap为25%（约8GB），默认swap.vhdx在Windows临时目录。必须记录未来实际WSL版本和配置，不能把它误当native可使用32GB的公平内存比较。
- autoMemoryReclaim当前文档默认dropCache，会影响跨遍次缓存；本轮没有修改。Swap不等于把显存／磁盘变成同速RAM，只读file-backed页也不必按匿名页方式写Swap。
- Linux major faults表示guest需要IO，这个IO仍可能命中Windows host缓存；不能等同物理SSD冷读。Minor为不需guest IO的fault，不能与Windows总fault直接对比。
- 纯Blueprint使用CPU／RAM／文件映射，无CUDA依赖。RTX4080不是此实验的必要条件，没有安装CUDA或改算法使用GPU。

如用户以后批准WSL对照，需要的具体操作是：检查虚拟化／Windows前置条件；管理员执行`wsl --install --no-distribution`并按提示重启；核对`wsl --version/--help/--list --online`；在支持location参数的版本中把批准的Ubuntu发行版安装到`E:\WSL\SharinganPilot`（例如`wsl --install -d Ubuntu-24.04 --location E:\WSL\SharinganPilot --no-launch`）；完成用户初始化；再准备编译器和依赖。**以上全未执行，不能视为已获批准。** 如需改内存／Swap还必须列出具体.wslconfig变化另行批准。

之后才可用相同数据SHA、偏移种子和负载分别测native、WSL `/mnt/e`、WSL ext4-on-E；保留guest／host内存限制与缓存状态，比较概率bits、bucket、key和合法动作。此处只交付待批准路径，没有自动启动。

## 8 完整模型需求与剩余证据

SHARINGAN-2公开权重169,906,172,488 bytes，约158.24GiB，加桶约264MiB。若保留分片再拼接，峰值磁盘约316.47GiB，另需桶、编译和日志；E盘约1.28TB空间具有容量余量。没有下载这些文件，也未实测169.9GB映射。

只读视图本身不要求169.9GB私有commit，但没有可保证的最低RAM：目录、key、action／base／blob页、桶表、其他程序、OS缓存共同决定缺页。当前约32GB主机且其他程序仍占内存；WSL默认约16GB guest上限更紧。不能凭本轮缓存内微秒结果承诺完整模型P99或3秒决策。

进入完整下载前尚缺：

1. 明确可用RAM、同时运行程序和稳定的资源停止条件；至少验证超出可用RAM的代表性元数据／payload访问，而非只扫一个缓存内文件。
2. 如决定以WSL为最终路径，先批准安装并补齐同文件两环境查询／IO对照。
3. 完整推理服务的依赖和构建验证；当前没有下载缺失依赖。实际真实文件还必须做分片／整文件／桶meta与版本SHA检查，这只能在另获下载授权后完成，不能现在假称已完成。
4. 不需要为这一轮购买服务器、GPU或API。任何下一步都等待用户确认，当前不自动扩大文件、装系统或下载模型。

## 9 交付与复现

源代码：`verification/sharingan_runtime/`；原始结果、14个计量任务日志、CSV、差异补丁、所有数据SHA：`experiments/sharingan-runtime-v1/`。E盘大合成文件保留本地，不上传Git。当前runner二进制为`experiments/generated/sharingan-runtime-v1/target/release/sharingan-runtime-pilot.exe`，SHA256 `b4d3903e2be8e46c6db46748b9c3cebc040b6858fa61c3bc4dfc7a08d6852b92`。

实际测试：2项Windows OS封装测试＋1项上游量化测试＋5项独立Python测试通过；有意不运行会调用训练的上游测试。完整服务构建的offline失败原样保留，没有买额度／下载包来掩盖。计量子进程累计23.999秒，CPU采样下界45.672秒，采样峰值约935MiB（构建）；源码研究／网络、准备副本及早期Python测试没有独立计CPU，不把它们算成这24秒，也不把24秒说成整项研发耗时。

复用当前只读夹具重放，不要覆盖原始日志或重置账本：

```powershell
$exe = 'experiments/generated/sharingan-runtime-v1/target/release/sharingan-runtime-pilot.exe'
$py = 'C:/Users/Administrator/.codex/outputs/eightzoom-neural-runtime/Scripts/python.exe'
& $exe query 'E:/eightzoom-runtime-compat-v1/legal-contexts.plcp' 'E:/eightzoom-runtime-compat-v1/buckets-synthetic'
& $exe bench 'E:/eightzoom-runtime-compat-v1/stress-1g.plcp'
& $py -m unittest verification.sharingan_runtime.test_fixture
& $py -m verification.sharingan_runtime.analyze verify
```

从源码重建runner前须已有本轮隔离副本；`prepare`在目标不存在时创建并核验源hash，拒绝覆盖既有实验。`generate`同样拒绝覆盖E盘目录。构建命令为`cargo build --release --offline --locked --manifest-path verification/sharingan_runtime/runner/Cargo.toml --target-dir experiments/generated/sharingan-runtime-v1/target`。没有完整权重、没有GPU需求。

资料：

- [固定上游Compact实现](https://github.com/markokraemer/poker-sharingan/blob/6a11d9b4e44e4819ed5eacb53552118ed1374f1b/sharingan-1/blueprint/src/compact.rs)
- [Windows文件映射](https://learn.microsoft.com/en-us/windows/win32/memory/creating-a-file-mapping-object)、[MapViewOfFile](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-mapviewoffile)
- [ReOpenFile](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-reopenfile)、[Rust Windows FileExt游标语义](https://doc.rust-lang.org/std/os/windows/fs/trait.FileExt.html)
- [Windows进程内存计数](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters)、[系统缓存计数](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-performance_information)
- [WSL文件系统建议](https://learn.microsoft.com/en-us/windows/wsl/filesystems)、[内存／Swap配置](https://learn.microsoft.com/en-us/windows/wsl/wsl-config)、[磁盘与VHDX](https://learn.microsoft.com/en-us/windows/wsl/disk-space)、[安装命令](https://learn.microsoft.com/en-us/windows/wsl/basic-commands)
- [Linux mmap](https://man7.org/linux/man-pages/man2/mmap.2.html)、[Linux major/minor定义](https://man7.org/linux/man-pages/man2/getrusage.2.html)
