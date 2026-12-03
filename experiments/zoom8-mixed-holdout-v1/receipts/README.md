# V1 独立验收记录

`confirm.scores.json` 保存一次盲测的全部汇总。原始逐手日志留在 `experiments/generated/zoom8-mixed-holdout-v1`，每个文件的 SHA256 可在 `archive.json` 核对。该目录中的六个模型、桶表及评估命令由 `freeze.json` 和 `version-lock.json` 标识。

`original-source.zip` 包含 V1 实测时的评估器源码、评分脚本和原生执行收据。附带的训练库依赖 `mixed.rs` 是整理归档时的副本，同时包含新增的 V2 函数。V1 评估器调用其中的 `history_key`。本次 Windows 可执行文件的实测哈希在 `version-lock.json`，原始 Windows 包保留可执行文件。
