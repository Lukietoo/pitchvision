"""Stage 2: clean the raw tracks table.

- one team label per track (majority vote; SigLIP clustering flickers per frame)
- clip to the pitch, drop tracks seen for under half a second
- smooth positions per track (rolling median, then rolling mean)
- interpolate short ball gaps
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def majority_team(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    people = df["role"].isin(["player", "goalkeeper"]) & (df["team"] >= 0)
    votes = df[people].groupby("track_id")["team"].agg(lambda s: int(s.mode().iloc[0]))
    m = df["role"].isin(["player", "goalkeeper"])
    df.loc[m, "team"] = df.loc[m, "track_id"].map(votes).fillna(-1).astype(int)
    return df


def smooth_track(g: pd.DataFrame, window: int) -> pd.DataFrame:
    g = g.sort_values("frame").copy()
    for col in ("x", "y"):
        s = g[col].rolling(window, center=True, min_periods=1).median()
        g[col] = s.rolling(window, center=True, min_periods=1).mean()
    return g


def interpolate_ball(ball: pd.DataFrame, fps: float, max_gap: int = 10) -> pd.DataFrame:
    """Fill ball gaps of up to max_gap frames by linear interpolation."""
    if ball.empty:
        return ball
    ball = ball.sort_values("frame").drop_duplicates("frame").set_index("frame")
    full = ball.reindex(range(int(ball.index.min()), int(ball.index.max()) + 1))
    gap = full["x"].isna()
    # Length of each run of missing frames.
    run_id = (gap != gap.shift()).cumsum()
    run_len = gap.groupby(run_id).transform("sum")
    fill = gap & (run_len <= max_gap)
    interp = full[["x", "y"]].interpolate(limit_area="inside")
    full.loc[fill, ["x", "y"]] = interp.loc[fill, ["x", "y"]]
    full = full[full["x"].notna()].copy()
    full["t"] = full.index / fps
    full["track_id"] = -1
    full["role"] = "ball"
    full["team"] = -1
    return full.reset_index().rename(columns={"index": "frame"})[C.TRACK_COLUMNS]


def clean(raw: pd.DataFrame, fps: float, smooth_window: int = 7,
          min_track_seconds: float = 0.5) -> pd.DataFrame:
    df = raw.copy()
    df = df[df["x"].between(-5, C.PITCH_LENGTH + 5) & df["y"].between(-5, C.PITCH_WIDTH + 5)]
    df["x"] = df["x"].clip(0, C.PITCH_LENGTH)
    df["y"] = df["y"].clip(0, C.PITCH_WIDTH)

    ball = df[df["role"] == "ball"]
    people = df[df["role"] != "ball"]
    people = majority_team(people)
    counts = people.groupby("track_id")["frame"].transform("count")
    people = people[counts >= max(1, int(min_track_seconds * fps))]
    people = pd.concat([smooth_track(g, smooth_window) for _, g in people.groupby("track_id")],
                       ignore_index=True) if len(people) else people
    ball = interpolate_ball(ball, fps)
    out = pd.concat([people, ball], ignore_index=True)
    out = out.sort_values(["frame", "track_id"]).reset_index(drop=True)
    out["frame"] = out["frame"].astype(int)
    out["track_id"] = out["track_id"].astype(int)
    out["team"] = out["team"].astype(int)
    return out[C.TRACK_COLUMNS]


def boxes(raw: pd.DataFrame) -> pd.DataFrame:
    """Image-space boxes per detection with the voted team, for overlays."""
    if not set(C.BOX_COLUMNS) <= set(raw.columns):
        return pd.DataFrame(columns=["frame", "track_id", "role", "team"] + C.BOX_COLUMNS)
    b = raw[["frame", "track_id", "role", "team"] + C.BOX_COLUMNS].copy()
    people = b[b["role"] != "ball"]
    b.loc[people.index, "team"] = majority_team(people)["team"]
    return b.reset_index(drop=True)


def attack_direction(df: pd.DataFrame) -> dict[int, int]:
    """+1 if the team attacks toward x=PITCH_LENGTH, -1 toward x=0.

    Heuristic for a single clip: the team whose players sit deeper on the
    left (lower mean x) is assumed to defend the left goal.
    """
    people = df[df["role"].isin(["player", "goalkeeper"]) & (df["team"] >= 0)]
    means = people.groupby("team")["x"].mean().dropna()
    if len(means) < 2:
        return {0: 1, 1: -1}
    left = int(means.idxmin())
    return {left: 1, 1 - left: -1}
