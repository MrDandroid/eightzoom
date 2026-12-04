"""Run the desktop controller from copies of the three published mixed V3 checkpoints."""
import os

from . import fixed_campaign as desktop
from .mixed_continuation import MAX_SNAPSHOTS, prepare


SEEDS = (11, 22, 33)
BASELINE = 4_194_304
# This release's immutable averaging interval is 65,536 iterations.
HORIZON = MAX_SNAPSHOTS * 65_536
EXPERIMENT = "zoom8-mixed-local-migration-v1"
SOURCE = desktop.GENERATED / EXPERIMENT / "train"
RECEIPT = desktop.ROOT / "experiments" / EXPERIMENT / "training.json"


class Campaign(desktop.Campaign):
    module = "verification.zoom8_selfplay.mixed_campaign"
    profile_name = "v3"

    def __init__(self, root, planned=HORIZON, seeds=SEEDS, store_gb=6.0):
        super().__init__(root, planned, seeds, store_gb)
        if not BASELINE < planned <= HORIZON or any(seed not in SEEDS for seed in self.seeds):
            raise ValueError("目标迭代或种子超出这批 V3 存档的续训范围")
        if self.root.is_relative_to(SOURCE.parent.resolve()):
            raise ValueError("请用独立的工作目录续训，原始模型目录只用于读取")
        if os.environ.get("EIGHTZOOM_MIXED_ONLY") == "1":
            self.trainer = desktop.ROOT / "bin" / "zoom8_mccfr.exe"
            self.buckets = desktop.ROOT / "buckets"
        else:
            self.trainer = desktop.GENERATED / EXPERIMENT / "build/release/zoom8_mccfr.exe"

    def _inputs(self):
        inputs = desktop._json(RECEIPT)["identities"]
        return inputs["trainer_sha256"], inputs["buckets_sha256"]

    def _training_horizon(self):
        return HORIZON

    def _targets(self):
        return (self.planned,)

    def _saved(self, job, seed):
        if job.exists():
            return super()._saved(job, seed)
        # Display the real seed's published save even before a working copy exists.
        marker = SOURCE / f"seed-{seed}/checkpoints/checkpoint-{BASELINE}/complete.json"
        receipt = desktop._json(marker)
        if (receipt["rules"], receipt["seed"], receipt["iteration"]) != (
                "zoom8-mixed-depth-v3", seed, BASELINE):
            raise ValueError("随附存档与当前种子或 V3 版本不符")
        return receipt["iteration"]

    def _prepare_job(self, job, seed):
        stage = desktop._json(RECEIPT)["seeds"][str(seed)][str(BASELINE)]
        prepare(SOURCE / f"seed-{seed}", job, seed, expected_marker_sha256=stage["marker_sha256"])

    def status(self):
        data = super().status()
        if data["state"] == "idle":
            data["message"] = "已载入三个种子的起点，每个种子已保存 4,194,304 次。点击开始后从副本继续。"
        return data


DEFAULT = Campaign(desktop.GENERATED / "zoom8-mixed-v3-desktop")
status = DEFAULT.status
launch = DEFAULT.launch
request_stop = DEFAULT.request_stop


if __name__ == "__main__":
    desktop.run_worker(Campaign)
