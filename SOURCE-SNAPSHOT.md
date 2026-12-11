# eightzoom 源码快照

2026-12-11 的正式运行源码是 `9bd4fafb8d18ecf51626c63d8f020b5fd627bedc`。构建输入、可移植配置和训练现场记录见[最新发布说明](docs/releases/v7-20261211/README.md)。下文保留早期快照的来源。

本分支为 `codex/v7-linux-source`，原始本地提交为 `e4dad109fae43e36cbbfcab46324d5e1be5b5882`。

| 分支 | 内容 |
| --- | --- |
| codex/v6-source | 主开发目录的 V6 训练器、窗口、评测和未提交源码快照 |
| codex/v7-source | V7 增量存档版本、最新容量实验和单翻牌面对照 |
| codex/v7-linux-source | V7 磁盘训练版本及本地 Linux 兼容和恢复检查代码 |
| codex/v7-five-depths-source | 独立的 V7 筹码分组实验和该工作目录的两份附加诊断 |
| codex/v7-short-storage-pilot | V7 短程存储对照的原始提交 |

训练器入口位于 `learning/zoom8_mccfr`。在 V6 和 V7 的主快照里，`local-support/outputs` 与 `local-support/releases` 收录本机工作目录以外的源码、配置和部分验收结果，对应开发机项目根下的同名目录。原始脚本可能使用本机路径，迁移时请按原有目录布局还原。需要本地存档的实验从原存档读取。大型模型、底表和训练存档独立保存。

### 恢复构建依赖

在干净的 Windows 源码目录根下，安装 Python、Git 和 Rust 后运行下列命令。第一次准备依赖需要网络或已有的上游检出。校验依据为仓库中的固定源码记录。

```powershell
git -c core.autocrlf=false clone https://github.com/markokraemer/poker-sharingan.git ../sharingan-pinned
git -C ../sharingan-pinned -c core.autocrlf=false checkout --detach 6a11d9b4e44e4819ed5eacb53552118ed1374f1b
python -m verification.zoom8_selfplay.dependencies --source ../sharingan-pinned
cargo build --locked --release --manifest-path learning/zoom8_mccfr/Cargo.toml
```

部分跨版本诊断的 Cargo.toml 使用相邻工作目录 `../v7-disk-io`。从本仓库创建工作目录后，进入该目录也准备一次固定上游依赖。

```powershell
git worktree add --detach ../v7-disk-io origin/codex/v7-linux-source
```

`local-support/source-files.sha256` 记录本次快照补充文件的 SHA256。Git 历史同时保留原始提交。以上分支对应独立开发状态。
