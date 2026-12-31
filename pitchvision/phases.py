"""Phase of play and block metrics per team.

Soccer has no fixed plays, so the closest thing to a playbook is a team's
shape (formation) plus its phase of play. The phase comes from who has
the ball and how high the team sits, measured from its own goal line:

  in possession       centroid < 39 m   build-up
                      39 to 61 m        progression
                      > 61 m            final third
  out of possession   centroid > 52 m   high press
                      37 to 52 m        mid block
                      < 37 m            low block

Unknown possession produces an unknown phase, not an inferred attack or block.
The thresholds are heuristics on a 105 m pitch, not a standard. Broadcast
footage only shows part of the pitch, so metrics use visible players and
need at least `min_players` of them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

IN_PHASES = [("build-up", 0, 39), ("progression", 39, 61), ("final third", 61, 200)]
OUT_PHASES = [("low block", 0, 37), ("mid block", 37, 52), ("high press", 52, 200)]
UNKNOWN_PHASE = "unknown"
PHASE_ORDER = ["build-up", "progression", "final third", "high press", "mid block", "low block", UNKNOWN_PHASE]

PHASE_COLUMNS = ["frame", "t", "team", "in_possession", "phase", "centroid_depth_m",
                 "line_height_m", "length_m", "width_m", "compactness_m", "n_players"]


def classify(in_possession: bool, centroid_depth: float) -> str:
    table = IN_PHASES if in_possession else OUT_PHASES
    for name, lo, hi in table:
        if lo <= centroid_depth < hi:
            return name
    return table[-1][0]


def detect(df: pd.DataFrame, own: pd.DataFrame, directions: dict[int, int], fps: float,
           every_s: float = 0.2, smooth_s: float = 2.0, min_players: int = 6) -> pd.DataFrame:
    step = max(1, int(round(fps * every_s)))
    p = df[(df["role"] == "player") & (df["team"] >= 0) & (df["frame"] % step == 0)].copy()
    if p.empty:
        return pd.DataFrame(columns=PHASE_COLUMNS)
    # Depth = metres from the team's own goal line.
    dirs = p["team"].map(lambda t: directions.get(int(t), 1))
    p["depth"] = np.where(dirs > 0, p["x"], C.PITCH_LENGTH - p["x"])
    poss = own.set_index("frame")["possession_team"].sort_index()
    # A turnover or a missing frame can fall between two sampled frames.
    runs = ((poss.diff() != 0) | (poss.index.to_series().diff() != 1)).cumsum()

    rows = []
    for (frame, team), g in p.groupby(["frame", "team"]):
        if len(g) < min_players:
            continue
        d, y = g["depth"].to_numpy(), g["y"].to_numpy()
        cd, cy = d.mean(), y.mean()
        pt = int(poss.get(frame, -1))
        rows.append({
            "frame": int(frame), "t": frame / fps, "team": int(team),
            "in_possession": pt == team, "possession_known": pt >= 0,
            "centroid_depth_m": cd,
            # 2nd-deepest visible outfielder: robust to one player dropping very deep.
            "line_height_m": float(np.sort(d)[min(1, len(d) - 1)]),
            "length_m": float(d.max() - d.min()), "width_m": float(y.max() - y.min()),
            "compactness_m": float(np.hypot(d - cd, y - cy).mean()), "n_players": len(g),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=PHASE_COLUMNS)

    # Smooth shape measurements, but do not invent a possession phase.
    # ball_owner has already bridged short, mapped flights; any remaining
    # unknown interval must stay unknown here.
    win = max(1, int(round(smooth_s / every_s)))
    parts = []
    for team, g in out.groupby("team"):
        g = g.sort_values("frame").copy()
        # Apply the same boundaries to geometry and labels. Otherwise a brief
        # low block can be classified using the height of the preceding attack.
        group = ((g["frame"].map(runs).diff() != 0) | (g["frame"].diff() != step)).cumsum()
        metrics = ["centroid_depth_m", "line_height_m", "length_m", "width_m", "compactness_m"]
        g[metrics] = (g.groupby(group)[metrics].rolling(win, center=True, min_periods=1)
                      .median().droplevel(0))
        state = g["in_possession"].astype("boolean").where(g["possession_known"])
        g["in_possession"] = state
        g["phase"] = [classify(ip, c) if pd.notna(ip) else UNKNOWN_PHASE
                      for ip, c in zip(state, g["centroid_depth_m"])]
        for _, segment in g[state.notna()].groupby(group):
            codes = segment["phase"].map(PHASE_ORDER.index)
            g.loc[segment.index, "phase"] = (codes.rolling(win, center=True, min_periods=1)
                                                .apply(lambda s: pd.Series(s).mode().iloc[0], raw=True)
                                                .astype(int).map(lambda i: PHASE_ORDER[i]))
        parts.append(g)
    return pd.concat(parts, ignore_index=True)[PHASE_COLUMNS]


def summary(ph: pd.DataFrame) -> dict:
    """Share of time in each phase per team, in percent."""
    out = {}
    for team, g in ph.groupby("team"):
        share = g["phase"].value_counts(normalize=True) * 100
        out[str(int(team))] = {k: round(float(v), 1) for k, v in share.items()}
    return out
