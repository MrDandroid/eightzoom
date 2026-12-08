"""Delegate compressed-checkpoint integrity to the version-matched native reader."""
import json
import os
import subprocess


def verify_encoded_checkpoint(directory, marker, native):
    fields = ("checkpoint_encoding", "checkpoint_uncompressed_bytes",
              "checkpoint_storage_bytes", "checkpoint_storage_sha256")
    if not any(key in marker for key in fields) and not os.path.lexists(directory / "blueprint.bin.zst"):
        return False
    if native is None:
        raise ValueError("压缩存档需要能解码 zstd 的训练程序执行 verify-checkpoint；请指定该程序。")
    try:
        process = subprocess.run([native, "verify-checkpoint", directory],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as error:
        raise ValueError(f"无法运行存档校验程序 {native}。{error}") from error
    if process.returncode:
        detail = process.stderr.decode("utf8", errors="replace").strip()[-1000:]
        raise ValueError(f"压缩存档完整校验失败。请使用支持 zstd 的 Linux 训练程序。{detail}")
    try:
        receipt = json.loads(process.stdout)
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError("训练程序没有返回有效的存档校验回执。") from error
    if not isinstance(receipt, dict) or receipt.get("verified") is not True:
        raise ValueError("训练程序没有确认存档校验通过。")
    return True
