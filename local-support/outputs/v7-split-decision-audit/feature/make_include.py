from pathlib import Path

source = Path("E:/eightzoom/worktrees/v7-full-betting-history/learning/zoom8_mccfr/src")
out = Path(__file__).resolve().parent
pieces = []
for name, begin, end in [
    ("game.rs", "pub(crate) fn formal_actions(", "#[cfg(test)]"),
    ("mixed.rs", "fn coarse_features(", "/// Refine postflop paid decisions"),
]:
    text = (source / name).read_text(encoding="utf-8")
    start = text.index(begin)
    pieces.append(text[start:text.index(end, start)])
(out / "feature_extract.inc").write_text("\n".join(pieces), encoding="utf-8")
