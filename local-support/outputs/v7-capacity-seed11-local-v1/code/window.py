"""Manual V7 training window for an iteration-matched comparison with stored V6 models."""
from pathlib import Path
import sys

if Path(__file__).with_name("window_shared.py").is_file():
    import window_shared as shared
    from controller import Campaign as Controller
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from equal_compute import window as shared
    from fixed_iterations.controller import Campaign as Controller


TITLE = "eightzoom · V7 三种子训练 · 每个 3 亿次"
Console = shared.Console


class Campaign(shared.Campaign):
    title = "V7 完整下注顺序训练 · 每个种子 3 亿次"

    def configure_plan(self):
        plan = self.plan
        self.seed11_only = plan.get("run_mode") == "seed11_capacity"
        expected_seeds = [11] if self.seed11_only else [11, 22, 33]
        if (plan.get("target_iterations") != 300_000_000 or plan.get("seeds") != expected_seeds
                or plan.get("threads") != 20 or plan.get("cpu_budget_seconds") is not None):
            raise ValueError("种子、线程或迭代上限与 V7 冻结方案不一致。")
        self.order = [f"v7-{seed}" for seed in plan["seeds"]]
        if self.seed11_only:
            if plan.get("order") != self.order or plan.get("jobs") != self.order:
                raise ValueError("容量运行队列只允许种子 11。")
            self.title = "V7 完整下注顺序训练 · 种子 11"
            self.window_title = "eightzoom · V7 种子 11 · 容量验证"
            self.result_button_text = "查看容量报告"
            self.complete_text = "种子 11 训练已完成"
            self.report = self.root / "capacity/结果.txt"
            self.result = self.root / "capacity/summary.json"
        self.target = plan["target_iterations"]
        self.reader = Controller(self.root)

    def status(self):
        return self.reader.status()

    def description(self):
        if self.seed11_only:
            return ("手动开始后，只运行种子 11，使用 20 线程。策略表接近容量保护线时，"
                    "完成当前批次并存档停止。迭代上限 300,000,000 次。")
        return ("三个 V7 种子各从零训练到 300,000,000 次，每次使用 20 线程。每个种子到达目标后自动保存并切换。"
                "三组跑完后，用相同新牌序与现有 V6 三个 3 亿次模型比较。")

    def progress(self, data):
        iteration = int(data.get("iteration") or 0)
        return iteration / self.target, f"本种子已训练    {iteration:,} / {self.target:,} 次"

    def can_start(self, data):
        return data["state"] == "idle" or (data["state"] == "stopped" and data.get("resumable") is True
                                          and data.get("phase") != "capacity")


if __name__ == "__main__":
    shared.main(Campaign, TITLE)
