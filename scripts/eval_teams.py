"""Score team labels on the three sample clips against labels made by eye.

Needs runs/<clip>/tracks_raw.parquet from the Colab notebook's extraction and
the clips in data/. The labels only fit those tracks: a new extraction gives
new track ids. Usage: python scripts/eval_teams.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pitchvision import teams, tracks  # noqa: E402

# team 0 ids, team 1 ids, officials, {id: (frame it jumps to another player, new team)}
LABELS = {
    "0bfacc_0": ([8, 11, 13, 14, 16, 17, 18, 19, 20, 22, 24, 26], [2, 3, 4, 6, 7, 9, 10, 12, 15, 23],
                 [1, 5, 21], {13: (690, 1)}),
    "2e57b9_0": ([1, 2, 4, 5, 6, 7, 8, 9, 12, 14, 26, 27, 30, 32], [10, 11, 13, 15, 16, 17, 18, 19, 20, 22, 23, 33],
                 [3, 21, 24, 29], {8: (284, 1), 22: (287, 0)}),
    "08fd33_0": ([1, 2, 4, 5, 6, 9, 13, 17, 18, 19, 21], [3, 8, 10, 11, 14, 15, 16, 20, 22, 24, 25],
                 [7, 12, 23, 27], {}),
}
UNCLEAR = {("2e57b9_0", 12): 726}  # box covers two players from this frame on
LOOP = {"0bfacc_0": (87, 287), "08fd33_0": (232, 432), "2e57b9_0": (500, 700)}  # frames in the portfolio video


def main():
    total = [0, 0, 0]
    for clip, (t0, t1, officials, jumps) in LABELS.items():
        raw = pd.read_parquet(ROOT / "runs" / clip / "tracks_raw.parquet")
        truth = {**dict.fromkeys(t0, 0), **dict.fromkeys(t1, 1), **dict.fromkeys(officials, -1)}
        y = raw["track_id"].map(truth).where(raw["role"] != "ball")
        for tid, (frame, team) in jumps.items():
            y[(raw["track_id"] == tid) & (raw["frame"] >= frame)] = team
        for (c, tid), frame in UNCLEAR.items():
            if c == clip:
                y[(raw["track_id"] == tid) & (raw["frame"] >= frame)] = float("nan")
        new = teams.correct(raw, teams.shirt_colors(ROOT / "data" / f"{clip}.mp4", raw), 25.0)
        d = pd.DataFrame({"y": y, "frame": raw["frame"], "old": tracks.majority_team(raw)["team"],
                          "new": new["team"]}).dropna(subset=["y"])
        before, after = d["old"] != d["y"], d["new"].notna() & (d["new"] != d["y"])
        loop = d["frame"].between(LOOP[clip][0], LOOP[clip][1] - 1)
        print(f"{clip}: {len(d)} labelled boxes, wrong before {before.sum()}, after {after.sum()}, "
              f"before in the portfolio video {(before & loop).sum()} of {loop.sum()}")
        for i, v in enumerate((len(d), before.sum(), after.sum())):
            total[i] += int(v)
    print(f"all: {total[0]} boxes, wrong before {total[1] / total[0]:.2%}, after {total[2] / total[0]:.2%}")


if __name__ == "__main__":
    main()
