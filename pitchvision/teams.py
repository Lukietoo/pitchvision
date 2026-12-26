"""Split players into two teams by kit, and fix labels that the tracker gets wrong.

Every shirt is described by its dark, middle and light tones, so striped kits
work, after correcting for the light on the grass next to the player, so half a
pitch in shade does too. The players are then split into two groups.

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
# Dark, middle and light tones of the shirt as Lab, corrected for sun and shade.
KIT = [f"kit_{q}_{c}" for q in (20, 50, 80) for c in "lab"]
KIT_WEIGHT = np.tile([0.5, 1.0, 1.0], 3)  # brightness still varies, so hue counts for more
PEOPLE = ["player", "goalkeeper"]
HOLD_S = 1.0          # a kit change must last this long on both sides to count
STITCH_M = 5.0        # how far a player may be from where their old track stopped
KEEPER_SHARE = 0.25   # keepers are often detected as players, so a minority is enough
MIN_SEPARATION = 0.95 # share of reference shirts the colour model must get right


def _linear(bgr: np.ndarray) -> np.ndarray:
    return (np.asarray(bgr, float) / 255) ** 2.2


def _is_grass(bgr: np.ndarray) -> np.ndarray:
    import cv2

    h, sat, _ = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3).T
    return (h > 30) & (h < 90) & (sat > 50)


def _lab(img: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)


def _patch(img, x1, y1, x2, y2):
    return img[max(0, int(y1)):max(0, int(y2)), max(0, int(x1)):max(0, int(x2))]


def _shirt(img: np.ndarray, grass: np.ndarray, box) -> tuple[np.ndarray, np.ndarray, float]:
    """Median torso Lab, linear BGR at three tones, and brightness of the grass around the player."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    core = _patch(img, x1 + .3 * w, y1 + .2 * h, x1 + .7 * w, y1 + .5 * h)
    middle = np.median(_lab(core), axis=0) if core.size else np.full(3, np.nan)
    torso = _patch(img, x1 + .15 * w, y1 + .15 * h, x1 + .85 * w, y1 + .5 * h)
    tones, light = np.full((3, 3), np.nan), np.nan
    if torso.size:
        px = torso.reshape(-1, 3)
        shirt = np.linalg.norm((_lab(torso) - grass) * [.5, 1, 1], axis=1) > 14
        tones = np.percentile(_linear(px[shirt] if shirt.sum() > 8 else px), [20, 50, 80], axis=0)
    around = _patch(img, x1 - w, y1 + .3 * h, x2 + w, y2 + .25 * h)
    if around.size:
        green = _is_grass(around)
        if green.sum() > 20:
            light = _linear(np.median(around.reshape(-1, 3)[green], axis=0)).mean()
    return middle, tones, light


def shirt_colors(video: str | Path, raw: pd.DataFrame) -> pd.DataFrame:
    """Shirt colours of each person (COLOR and KIT columns), indexed like raw."""
    import cv2

    people = raw[raw["role"] != "ball"]
    out = pd.DataFrame(np.nan, index=raw.index, columns=COLOR + KIT)
    by_frame = {int(f): g for f, g in people.groupby("frame")}
    cap = cv2.VideoCapture(str(video))
    idx, middles, tones, lights = [], [], [], []
    for fi in range(max(by_frame, default=-1) + 1):
        ok, img = cap.read()
        if not ok:
            break
        g = by_frame.get(fi)
        if g is None:
            continue
        small = img[::8, ::8]
        green = _is_grass(small)
        grass = np.median(_lab(small)[green], axis=0) if green.any() else np.zeros(3)
        for i, *box in g[C.BOX_COLUMNS].itertuples():
            m, t, light = _shirt(img, grass, box)
            idx.append(i), middles.append(m), tones.append(t), lights.append(light)
    cap.release()
    if idx:
        out.loc[idx, COLOR] = np.array(middles)
        light = np.array(lights)
        usual = np.nanmedian(light) if np.isfinite(light).any() else 1.0
        light = np.where(np.isfinite(light), light, usual) / usual
        t = np.array(tones) / light[:, None, None]
        known = np.isfinite(t).all(axis=(1, 2))
        srgb = (np.clip(t[known], 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        out.loc[np.array(idx)[known], KIT] = _lab(srgb).reshape(-1, 9)
    return out


def split(raw: pd.DataFrame, colors: pd.DataFrame) -> pd.Series:
    """Team 0 or 1 for every player detection, from the kit alone. Others keep their label."""
    from sklearn.cluster import KMeans

    team = raw["team"].copy()
    kit = colors.loc[raw["role"] == "player", KIT].dropna()
    if len(kit) < 2:
        return team
    new = pd.Series(KMeans(2, n_init=10, random_state=0).fit_predict(kit * KIT_WEIGHT), index=kit.index)
    old = team[kit.index]
    if (old[old >= 0] == new[old >= 0]).mean() < 0.5:  # keep the numbering an earlier run used
        new = 1 - new
    team[kit.index] = new
    return team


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
    if set(KIT) <= set(colors.columns):
        df["team"] = split(raw, colors)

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
