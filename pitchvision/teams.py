"""Fix team labels that the tracker gets wrong.

ByteTrack can hand a player's id to an opponent when the two cross. A majority
vote over the whole track then labels one of them with the wrong team. This
step reads the shirt colour at every detection, cuts a track where the kit
changes for good, and gives each part back to the player it belongs to.
The per-frame team label has to agree with the colour before anything is cut.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import tracks

COLOR = ["shirt_l", "shirt_a", "shirt_b"]
PEOPLE = ["player", "goalkeeper"]
HOLD_S = 1.0          # a kit change must last this long on both sides to count
STITCH_M = 5.0        # how far a player may be from where their old track stopped
KEEPER_SHARE = 0.25   # keepers are often detected as players, so a minority is enough
MIN_SEPARATION = 0.95 # share of reference shirts the colour model must get right


def shirt_colors(video: str | Path, raw: pd.DataFrame) -> pd.DataFrame:
    """Median Lab colour of each person's torso, indexed like raw."""
    import cv2

    people = raw[raw["role"] != "ball"]
    out = pd.DataFrame(np.nan, index=raw.index, columns=COLOR)
    by_frame = {int(f): g for f, g in people.groupby("frame")}
    cap = cv2.VideoCapture(str(video))
    vals, idx = [], []
    for fi in range(max(by_frame, default=-1) + 1):
        ok, img = cap.read()
        if not ok:
            break
        g = by_frame.get(fi)
        if g is None:
            continue
        for i, x1, y1, x2, y2 in g[["bx1", "by1", "bx2", "by2"]].itertuples():
            w, h = x2 - x1, y2 - y1
            p = img[max(0, int(y1 + .2 * h)):int(y1 + .5 * h), max(0, int(x1 + .3 * w)):int(x1 + .7 * w)]
            if p.size:
                lab = cv2.cvtColor(p, cv2.COLOR_BGR2LAB).reshape(-1, 3)
                vals.append(np.median(lab, axis=0))
                idx.append(i)
    cap.release()
    if vals:
        out.loc[idx, COLOR] = np.array(vals, float)
    return out


def _kit_scores(people: pd.DataFrame, fps: float) -> np.ndarray | None:
    """Per detection, how much closer the shirt is to team 1's kit than team 0's.

    Kits are learnt from tracks whose per-frame team labels nearly all agree.
    Returns None when the two kits cannot be told apart by colour.
    """
    g = people[(people["role"] == "player") & (people["team"] >= 0)].groupby("track_id")["team"]
    share, n = g.mean(), g.size()
    ref = share[((share <= .05) | (share >= .95)) & (n >= 2 * fps)]
    sample = people[people["track_id"].isin(ref.index)].dropna(subset=COLOR)
    team = sample["track_id"].map(ref).round().to_numpy()
    if not (np.any(team == 0) and np.any(team == 1)):
        return None
    x = sample[COLOR].to_numpy()
    m = [np.median(x[team == k], axis=0) for k in (0, 1)]
    resid = np.vstack([x[team == k] - m[k] for k in (0, 1)])
    inv = np.linalg.inv(np.cov(resid.T) + 4 * np.eye(3))

    def score(c):
        d = [np.einsum("ij,jk,ik->i", c - mk, inv, c - mk) for mk in m]
        return d[0] - d[1]
    if np.mean((score(x) > 0) == (team == 1)) < MIN_SEPARATION:
        return None
    return score(people[COLOR].to_numpy())


def _segments(votes: np.ndarray, hold: int) -> list[tuple[int, int, int]]:
    """Split one track into (start, stop, team) runs, each backed by at least hold votes.

    votes holds -1 (team 0), 1 (team 1) or NaN (unsure) per detection.
    """
    s = pd.Series(votes).rolling(hold, center=True, min_periods=1).median().ffill().bfill()
    if s.isna().all():
        return [(0, len(s), -1)]
    lab = (s > 0).astype(int).to_numpy().copy()

    def runs():
        cuts = [0, *(np.flatnonzero(np.diff(lab)) + 1), len(lab)]
        return [(int(i), int(j), int(lab[i])) for i, j in zip(cuts[:-1], cuts[1:])]

    segs = runs()
    while len(segs) > 1:
        support = [int((votes[i:j] == 2 * t - 1).sum()) for i, j, t in segs]
        k = int(np.argmin(support))
        if support[k] >= hold:
            break
        i, j, t = segs[k]
        lab[i:j] = 1 - t
        segs = runs()
    return segs


def correct(raw: pd.DataFrame, colors: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Raw tracks with one role and one team per track, and swapped ids put back."""
    df = raw.copy()
    df[COLOR] = colors[COLOR]

    # One role per track. A referee is sometimes detected as a player for a few frames.
    human = df["role"] != "ball"
    share = (df[human].groupby("track_id")["role"].value_counts(normalize=True)
             .unstack(fill_value=0).reindex(columns=["referee", "goalkeeper", "player"], fill_value=0))
    role = pd.Series("player", index=share.index)
    role[share["goalkeeper"] >= KEEPER_SHARE] = "goalkeeper"
    role[share["referee"] > .5] = "referee"
    df.loc[human, "role"] = df.loc[human, "track_id"].map(role)
    df.loc[df["role"] == "referee", "team"] = -1

    players = df[df["role"] == "player"].sort_values(["track_id", "frame"])
    score = _kit_scores(players, fps)
    if score is not None:
        # Shirt colour fails on big white back numbers, and the per-frame team label
        # fails in front of ad boards. Only count a frame when the two agree.
        score = pd.Series(np.sign(score), index=players.index)
        score[score != players["team"] * 2 - 1] = np.nan
        parts = []  # dict(track, idx, team, first), in track order
        for tid, g in players.groupby("track_id"):
            for n, (a, b, team) in enumerate(_segments(score[g.index].to_numpy(), max(3, int(HOLD_S * fps)))):
                parts.append(dict(track=int(tid), idx=g.index[a:b], team=team, first=n == 0))
        for p in parts:
            p["f0"], p["f1"] = df.loc[p["idx"][[0, -1]], "frame"]
            p["id"] = p["track"]
        next_id = int(df["track_id"].max()) + 1
        used = set()
        for p in sorted((p for p in parts if not p["first"]), key=lambda p: p["f0"]):
            start = df.loc[p["idx"][:5], ["x", "y"]].mean().to_numpy()
            best = None
            for k, q in enumerate(parts):
                if q is p or q["track"] == p["track"] or q["team"] != p["team"] or k in used:
                    continue
                if abs(p["f0"] - q["f1"]) > HOLD_S * fps:
                    continue
                d = np.linalg.norm(df.loc[q["idx"][-5:], ["x", "y"]].mean().to_numpy() - start)
                if d <= STITCH_M and (best is None or d < best[0]):
                    best = (d, k)
            if best:
                used.add(best[1])
                p["id"] = parts[best[1]]["id"]
            else:
                p["id"], next_id = next_id, next_id + 1
        for p in parts:
            df.loc[p["idx"], "track_id"] = p["id"]
            vote = df.loc[p["idx"], "team"].mode().iloc[0]
            df.loc[p["idx"], "team"] = p["team"] if p["team"] >= 0 else vote
        # While one track ends and the other starts, the same player can be boxed twice.
        moved = df["role"] == "player"
        df = df[~(moved & df.duplicated(["frame", "track_id"], keep="last"))]
    else:
        df.loc[players.index, "team"] = tracks.majority_team(players)["team"]

    # A keeper wears neither kit, so use the goal they stand at.
    left = {d: t for t, d in tracks.attack_direction(df[df["role"] == "player"]).items()}
    for tid, g in df[df["role"] == "goalkeeper"].groupby("track_id"):
        if g["x"].notna().any():
            df.loc[g.index, "team"] = left[1] if g["x"].mean() < C.PITCH_LENGTH / 2 else left[-1]
    return df.drop(columns=COLOR).astype({"track_id": int, "team": int})
