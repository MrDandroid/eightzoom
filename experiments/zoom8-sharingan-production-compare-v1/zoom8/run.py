"""Run the installed rolling Zoom8 trainer from the frozen seed-11 20k checkpoint."""
import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from verification.zoom8_selfplay import live_training as live
from verification.zoom8_selfplay.capacity import checkpoint_shape
from verification.zoom8_selfplay.checkpoint_cycle_bench import digest
from verification.zoom8_selfplay.profile_mature_batches import measure_continuation


SOURCE = (live.OUTPUTS / "zoom8-history-validation-1796221423564348500" /
          "deterministic-wide-disk" / "manifest-20000.json")
SOURCE_SHA = "a650ff754fe99e8c4174a38085a084c1693e7b4f80f1a12d9fbfad6317868570"
START, END = 20_000, 52_000


def run(output):
    if not output.resolve().is_relative_to((REPO / "experiments/generated").resolve()):
        raise ValueError("choose a new scratch directory under experiments/generated")
    if digest(live.RESIDENT_EXE) != live.read(live.INCREMENTAL_RELEASE)["train_growth.exe"]:
        raise ValueError("installed trainer differs from the verified binary")
    manifest = live.read(SOURCE)
    proof = manifest["raw_proofs"][str(START)]
    initial_infosets, initial_slots = checkpoint_shape(proof["path"])
    arena = manifest["runtime_allocation_slots"]
    index = manifest["runtime_index_max_infosets"]
    required = 12 * arena + 16 * max(16, index * 10 // 7) + 4 * live.GIB
    protocol = {
        "workers": 20,
        "capacity": {
            "allocation_slots": arena, "index_max_infosets": index,
            "planned_bytes": required, "source_infosets": initial_infosets,
        },
    }
    result = measure_continuation(live.RESIDENT_EXE, output, protocol, SOURCE, SOURCE_SHA, END-START)
    saved_path = output / f"manifest-{END}.json"
    saved = live.read(saved_path)
    if (saved["completed_boundary"] != END or saved["parent_raw_sha256"] != proof["sha256"]
            or saved["runtime_workers"] != protocol["workers"]
            or saved["storage_archive"].get("contains_incremental_frames") is not True
            or live.read(output / "manifest.json") != saved):
        raise ValueError("incomplete checkpoint or invalid parent")
    for row in [saved["raw_proofs"][str(END)], saved["post_sums"], saved["storage_archive"]]:
        if digest(Path(row["path"])) != row["sha256"]:
            raise ValueError("published payload checksum mismatch")
    events = [json.loads(line) for line in (output / "batches.jsonl").read_bytes().splitlines()]
    frames = [e for e in events if e.get("event") == "incremental-history-frame"]
    folds = [e["boundary"] for e in events if e.get("event") == "batch-profile" and e["average_fold_s"] > 0]
    if ([e["boundary"] for e in frames] != list(range(START+1_000, END+1, 1_000))
            or folds != [30_000, 40_000, 50_000] or len(saved["snapshots"]) != END//1_000):
        raise ValueError("native average/history schedule did not complete")
    final_infosets, final_slots = checkpoint_shape(saved["raw_proofs"][str(END)]["path"])
    result.update(source_path=str(SOURCE), seed=manifest["seed"], game=manifest["game"],
                  native_arena_slots=arena, native_index_max_infosets=index,
                  start_used_slots=initial_slots, end_used_slots=final_slots,
                  end_infosets=final_infosets, preflop_frames=len(frames),
                  full_anchors=sum(e["full"] for e in frames), postflop_fold_boundaries=folds,
                  new_player_traversals=(END-START)*8,
                  checkpoint_sha256=digest(saved_path), raw_sha256=saved["raw_proofs"][str(END)]["sha256"],
                  sums_sha256=saved["post_sums"]["sha256"], history_sha256=saved["storage_archive"]["sha256"])
    (output/"result.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8", newline="\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(json.dumps(run(parser.parse_args().output)))
