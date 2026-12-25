"""Stage 3: stats from the clean tracks table."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

MAX_SPEED_KMH = 36.0  # anything faster is a tracker jump


def player_summary(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Distance (m), top speed (km/h) and time on screen per tracked person."""
    people = df[df["role"].isin(["player", "goalkeeper"])].sort_values(["track_id", "frame"])
    rows = []
    for tid, g in people.groupby("track_id"):
        dx = np.diff(g["x"].to_numpy())
        dy = np.diff(g["y"].to_numpy())
        df_ = np.diff(g["frame"].to_numpy())
        step = np.hypot(dx, dy)
        ok = df_ == 1  # only consecutive frames count
        speed = np.where(ok, step * fps * 3.6, 0.0)
        valid = ok & (speed <= MAX_SPEED_KMH)
        # Top speed over a 0.5 s rolling mean, so one noisy frame can't set it.
        sp = pd.Series(np.where(valid, speed, np.nan)).rolling(max(1, int(fps / 2)), min_periods=1).mean()
        rows.append({
            "track_id": int(tid),
            "team": int(g["team"].iloc[0]),
            "role": g["role"].iloc[0],
            "seconds": len(g) / fps,
            "distance_m": float(step[valid].sum()),
            "top_speed_kmh": float(np.nanmax(sp)) if sp.notna().any() else 0.0,
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["m_per_min"] = out["distance_m"] / (out["seconds"] / 60).clip(lower=1e-6)
        out = out.sort_values("distance_m", ascending=False).reset_index(drop=True)
    return out


def heatmap(df: pd.DataFrame, bins=(24, 14), team: int | None = None,
            track_id: int | None = None) -> np.ndarray:
    """2D histogram of positions on the pitch; shape (bins_x, bins_y)."""
    m = df["role"].isin(["player", "goalkeeper"])
    if team is not None:
        m &= df["team"] == team
    if track_id is not None:
        m &= df["track_id"] == track_id
    h, _, _ = np.histogram2d(df.loc[m, "x"], df.loc[m, "y"], bins=bins,
                             range=[[0, C.PITCH_LENGTH], [0, C.PITCH_WIDTH]])
    return h


def ball_owner(df: pd.DataFrame, radius_m: float = 2.0, min_hold: int = 3) -> pd.DataFrame:
    """Per-frame ball owner: nearest outfield player or keeper within radius.

    Frames with nobody close keep the previous owner's team for possession
    (the ball is in flight), but owner_track is -1. A new owner must hold the
    ball for min_hold frames to count, which filters fly-by touches.
    """
    ball = df[df["role"] == "ball"].set_index("frame")[["x", "y"]]
    people = df[df["role"].isin(["player", "goalkeeper"]) & (df["team"] >= 0)]
    rows = []
    for frame, g in people.groupby("frame"):
        if frame not in ball.index:
            rows.append((frame, -1, -1))
            continue
        bx, by = ball.loc[frame, ["x", "y"]]
        d = np.hypot(g["x"].to_numpy() - bx, g["y"].to_numpy() - by)
        i = int(np.argmin(d))
        if d[i] <= radius_m:
            rows.append((frame, int(g["track_id"].iloc[i]), int(g["team"].iloc[i])))
        else:
            rows.append((frame, -1, -1))
    own = pd.DataFrame(rows, columns=["frame", "raw_track", "raw_team"]).sort_values("frame")

    # Debounce: only runs of the same owner lasting min_hold frames count.
    run_id = (own["raw_track"] != own["raw_track"].shift()).cumsum()
    run_len = own.groupby(run_id)["raw_track"].transform("size")
    keep = (own["raw_track"] >= 0) & (run_len >= min_hold)
    own["owner_track"] = own["raw_track"].where(keep, -1)
    # Possession carries over loose-ball frames until someone else wins it.
    own["possession_team"] = (own["raw_team"].where(keep).ffill().fillna(-1).astype(int))
    return own[["frame", "owner_track", "possession_team"]].reset_index(drop=True)


def possession_pct(own: pd.DataFrame) -> dict[int, float]:
    known = own[own["possession_team"] >= 0]
    if known.empty:
        return {0: 0.0, 1: 0.0}
    share = known["possession_team"].value_counts(normalize=True)
    return {t: float(share.get(t, 0.0) * 100) for t in (0, 1)}


def passes(own: pd.DataFrame, df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Owner changes: same team = pass, other team = turnover."""
    team_of = (df[df["role"].isin(["player", "goalkeeper"])]
               .groupby("track_id")["team"].first().to_dict())
    held = own[own["owner_track"] >= 0]
    events = []
    prev_track, prev_frame = None, None
    for frame, tr in zip(held["frame"], held["owner_track"]):
        if prev_track is not None and tr != prev_track:
            same = team_of.get(tr) == team_of.get(prev_track)
            events.append({
                "frame": int(frame), "t": frame / fps,
                "type": "pass" if same else "turnover",
                "team": int(team_of.get(prev_track, -1)),
                "from_track": int(prev_track), "to_track": int(tr),
                "flight_s": (frame - prev_frame) / fps,
            })
        prev_track, prev_frame = tr, frame
    return pd.DataFrame(events, columns=["frame", "t", "type", "team", "from_track",
                                         "to_track", "flight_s"])


def team_shape(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Per second per team: centroid, length, width, line height (deepest outfielder)."""
    p = df[(df["role"] == "player") & (df["team"] >= 0)].copy()
    p["sec"] = (p["frame"] // max(1, int(round(fps)))).astype(int)
    g = p.groupby(["sec", "team"])
    out = g.agg(cx=("x", "mean"), cy=("y", "mean"), xmin=("x", "min"), xmax=("x", "max"),
                ymin=("y", "min"), ymax=("y", "max"), n=("x", "size")).reset_index()
    out["length_m"] = out["xmax"] - out["xmin"]
    out["width_m"] = out["ymax"] - out["ymin"]
    return out
