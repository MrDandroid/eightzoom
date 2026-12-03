# 100 万次和 200.9 万次八人桌策略对照

两份模型都来自种子 11，使用各自检查点中已经累计的策略。每个模型在 17,408 组新牌序上轮换八席、分别对战三类合成对手，共 417,792 手。两边使用相同的发牌及行动抽样随机数。规则为八人桌 200BB、固定 1/2/4 活 straddle、5% 抽水封顶 10BB。

`freeze.json` 在生成新对局前写入。旧实验的 512 组配对收益用于估计所需样本数。判断依据是新牌序上的整手净收益，置信区间以独立牌序簇为单位。完整门槛见冻结文件。一个训练种子的结果最多支持独立种子复核。

100 万次模型直接使用原生程序。200.9 万次模型采用只读批量查询，按原顺序累计全部 2,009 个历史帧，并复用引擎的发牌、行动、抽样和结算。独立程序先对照之前保存的 12,288 手，逐席检查收益、抽水、各街命中及模型标识。通过后，评估程序才开始读取新牌序。

## Windows 复现

在仓库根目录运行。选择一个尚未使用的输出目录，沿用已冻结的样本量、牌序和门槛。模型及真实桶表的本机路径见 `freeze.json`。

```powershell
$py = 'E:/eightzoom/outputs/eightzoom-neural-runtime/Scripts/python.exe'
$exp = 'experiments/zoom8-late-paired-v1'
$env:EIGHTZOOM_LATE_EVAL_OUTPUT = 'E:/eightzoom/worktrees/universal-zoom8/experiments/generated/zoom8-late-paired-repeat-01'
& $py "$exp/adapter/build.py"
& $py "$exp/run.py" controls early
& $py "$exp/run_adapter.py"
& $py "$exp/score.py" "$exp/freeze.json" $env:EIGHTZOOM_LATE_EVAL_OUTPUT "$env:EIGHTZOOM_LATE_EVAL_OUTPUT/result.json"
```

原始输出默认位于 `experiments/generated/zoom8-late-paired-v1`，包括每个来源和位置的收益、抽水、输入文件哈希与程序回执。所有收益均按原始大盲计算，1 BB 为 2 筹码、200 ticks。

## 实测结果

种子 11 的 200.9 万次模型较 100 万次总体提升 52.88 BB/100，配对 95% 区间为 [35.50, 70.27]。三个来源等权。对 `rank_price_tree` 每百手少亏 148.72 BB，但后期模型仍亏 574.15 BB/100。对 `categorical_spend_budget` 每百手少赚 15.91 BB，区间为 [−28.74, −3.07]，触发预先冻结的分组退步门槛，晋级结论为 **FAIL**。松凶组变化 +25.84 BB/100，区间为 [−17.76, 69.45]。

后期模型输完整个 200BB 筹码的比例从 9.98% 降至 8.84%。翻牌、转牌、河牌的策略命中率从 38.96%、21.53%、12.90% 升至 44.47%、29.13%、21.68%。两个模型均完成全部对局，非法动作与结算守恒错误为零。所有数值和运行回执见 `result.json`，历史回放复核见 `historical-parity.json`。
