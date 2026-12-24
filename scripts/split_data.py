import json
import os
from pathlib import Path

RAW = Path("all_transcript.txt")
OUT = Path("data")
OUT.mkdir(exist_ok=True)

# ── Read & clean ──────────────────────────────────────────────
# splitlines() handles \n, \r\n, \r uniformly (unlike .split("\n"))
lines = RAW.read_text(encoding="utf-8").splitlines()

# Remove whitespace-only lines and strip leading/trailing spaces
lines = [l.strip() for l in lines if l.strip()]

# Remove "[VIDEO xxxxxxxxxx]" markers — they're not language data,
# they'd just confuse the model with bracket tokens
lines = [l for l in lines if not l.startswith("[VIDEO")]

# ── Deduplicate ───────────────────────────────────────────────
# Subtitles often repeat the same line across consecutive cues.
# A set tracks seen lines; order is preserved for train/val split.
seen = set()
unique = []
for l in lines:
    if l not in seen:
        seen.add(l)
        unique.append(l)

# ── 90/10 split ───────────────────────────────────────────────
# 90% for training, 10% for validation.
# We split on LINES (not random shuffle) so val.txt contains
# "later" content the model hasn't seen — a more honest test.
split = int(len(unique) * 0.9)
train, val = unique[:split], unique[split:]

Path("data/train.txt").write_text("\n".join(train), encoding="utf-8")
Path("data/val.txt").write_text("\n".join(val), encoding="utf-8")

# ── Log stats for README ──────────────────────────────────────
# Useful to cite in your writeup: "trained on X bytes, Y lines"
stats = {
    "raw_bytes": RAW.stat().st_size,
    "raw_lines": len(lines),
    "unique_lines": len(unique),
    "train_lines": len(train),
    "val_lines": len(val),
}
stats["train_bytes"] = Path("data/train.txt").stat().st_size
stats["val_bytes"] = Path("data/val.txt").stat().st_size
print(json.dumps(stats, indent=2))
Path("data/stats.json").write_text(json.dumps(stats, indent=2))