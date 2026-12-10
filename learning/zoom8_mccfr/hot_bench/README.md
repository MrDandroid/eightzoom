# V7 常驻性能测试

此程序用于在同一份内存数据上比较已有记录的查询、数值更新和并发实现。启动时从已提交存档的主文件恢复表。每次装入模块、改变线程数或重做一轮测试，都沿用同一张表。正式训练可以继续使用原来的可执行文件。

## 构建

在有项目上游依赖的 `learning/zoom8_mccfr` 目录执行

```sh
cargo build --release --locked --features resident-bench,server-ram64 --bin v7_hot_bench
cmake -S hot_bench -B build-kernels -DCMAKE_BUILD_TYPE=Release
cmake --build build-kernels --config Release
```

模块实现和接口分别在 `kernel.c` 和 `v7_bench_abi.h`。准备基准版、候选版两个独立的本机构建产物。操作员可以在程序运行期间重新编译并替换模块文件。宿主为每次装入创建私有副本并记录 SHA256，只接受本机操作者提供的可信原生代码。

## Linux 服务器

创建仅自己可访问的目录，在一个终端启动宿主，在另一个终端发命令。参数 `CHECKPOINT` 是含有 `complete.json` 的完整存档目录。下面的示例使用 Linux Release 构建输出

```sh
install -d -m 700 "$HOME/.v7-bench"
target/release/v7_hot_bench "$CHECKPOINT" --seed 11 --samples 262144 --socket "$HOME/.v7-bench/control.sock"
```

```sh
sock="$HOME/.v7-bench/control.sock"
python3 hot_bench/control.py "$sock" status
python3 hot_bench/control.py "$sock" load build-kernels/v7_hot_reference.so
python3 hot_bench/control.py "$sock" run 112
python3 hot_bench/control.py "$sock" run 224
python3 hot_bench/control.py "$sock" load build-kernels/v7_hot_candidate.so
python3 hot_bench/control.py "$sock" run 112
python3 hot_bench/control.py "$sock" run 224
python3 hot_bench/control.py "$sock" quit
```

收到 `ready` 后即可测速。套接字只在本机使用。宿主等待命令时会继续占有表内存，`quit` 退出后释放。

## Windows 和自动验收

Windows 用 `target\release\v7_hot_bench.exe CHECKPOINT --samples 8192 --seed 11` 启动，逐行输入 JSON。例如

```jsonl
{"cmd":"load","path":"E:/build/v7_hot_reference.dll"}
{"cmd":"run","threads":20}
{"cmd":"status"}
{"cmd":"quit"}
```

两种系统均可用现有的小型真实存档运行端到端验收。测试脚本会复制并校验所给存档，推荐使用开发用小存档。

```sh
python hot_bench/test_hot_bench.py --host PATH_TO_HOST --checkpoint SMALL_CHECKPOINT --threads 4 --out QA_DIRECTORY
```

## 如何读结果

- `pid`、`loads` 和 `sha256` 标出进程、加载次数和当前模块。切换发生在上一轮所有工作线程结束之后。新模块先过接口和实际数据预检，失败会返回错误，原模块仍可工作。
- 两版使用相同的固定操作序列，宿主逐项校核命中、缺失、记录地址、动作数及修改后的数值，再恢复本轮改动。比较 `result_digest` 时使用相同的存档、取样数和种子。
- `switch_ms` 包含复制模块、动态加载和预检。每秒操作数描述这一批查询和更新的速度。要报告每秒训练迭代数，仍应运行完整训练代码的独立计时对照。
- 修改数据布局、增加表字段、更换训练算法或使用不同存档，需要兼容的宿主和相应验证。这里的示例模块覆盖已有行的查询和更新，尚未覆盖并发插入和扩容。
- 若错误只在完整回放时出现，宿主会还原已触及的数值并退回上一个完整验证过的模块。首次加载的模块出错时会等待重新装入。
- 两个示例调用宿主的次数不同，尤其是候选版的探测和原子重试。计时包含这些调用和地址检查，不能靠这一个数字判断生产代码中某个原子操作快了多少。
