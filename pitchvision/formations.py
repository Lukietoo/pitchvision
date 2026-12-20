"""Formation detection by template matching.

For each team and time window, average every outfield player's position,
normalise the shape (attack left-to-right, centred, unit spread per axis),
then match it to each template with the Hungarian algorithm. Lowest total
distance wins. Works on a visible subset (>= min_players) by matching the
visible points to a subset of template slots.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

# Templates: (depth 0 = own goal .. 1 = opponent goal, width 0..1, role, line)
# line: D = defence, M = midfield, F = forward. Used to draw unit lines.
_T = {
    "4-4-2": [(.2, .15, "LB", "D"), (.2, .38, "LCB", "D"), (.2, .62, "RCB", "D"), (.2, .85, "RB", "D"),
              (.5, .15, "LM", "M"), (.5, .38, "LCM", "M"), (.5, .62, "RCM", "M"), (.5, .85, "RM", "M"),
              (.8, .38, "LS", "F"), (.8, .62, "RS", "F")],
    "4-3-3": [(.2, .15, "LB", "D"), (.2, .38, "LCB", "D"), (.2, .62, "RCB", "D"), (.2, .85, "RB", "D"),
              (.5, .3, "LCM", "M"), (.45, .5, "CM", "M"), (.5, .7, "RCM", "M"),
              (.8, .15, "LW", "F"), (.85, .5, "ST", "F"), (.8, .85, "RW", "F")],
    "4-2-3-1": [(.2, .15, "LB", "D"), (.2, .38, "LCB", "D"), (.2, .62, "RCB", "D"), (.2, .85, "RB", "D"),
                (.4, .38, "LDM", "M"), (.4, .62, "RDM", "M"),
                (.62, .18, "LAM", "M"), (.62, .5, "CAM", "M"), (.62, .82, "RAM", "M"),
                (.85, .5, "ST", "F")],
    "4-1-4-1": [(.2, .15, "LB", "D"), (.2, .38, "LCB", "D"), (.2, .62, "RCB", "D"), (.2, .85, "RB", "D"),
                (.38, .5, "DM", "M"),
                (.58, .15, "LM", "M"), (.58, .38, "LCM", "M"), (.58, .62, "RCM", "M"), (.58, .85, "RM", "M"),
                (.85, .5, "ST", "F")],
    "3-5-2": [(.2, .3, "LCB", "D"), (.18, .5, "CB", "D"), (.2, .7, "RCB", "D"),
              (.45, .08, "LWB", "M"), (.5, .32, "LCM", "M"), (.45, .5, "CM", "M"), (.5, .68, "RCM", "M"),
              (.45, .92, "RWB", "M"),
              (.8, .38, "LS", "F"), (.8, .62, "RS", "F")],
    "3-4-3": [(.2, .3, "LCB", "D"), (.18, .5, "CB", "D"), (.2, .7, "RCB", "D"),
              (.5, .12, "LM", "M"), (.5, .38, "LCM", "M"), (.5, .62, "RCM", "M"), (.5, .88, "RM", "M"),
              (.8, .18, "LW", "F"), (.85, .5, "ST", "F"), (.8, .82, "RW", "F")],
    "5-3-2": [(.25, .08, "LWB", "D"), (.2, .3, "LCB", "D"), (.18, .5, "CB", "D"), (.2, .7, "RCB", "D"),
              (.25, .92, "RWB", "D"),
              (.5, .3, "LCM", "M"), (.5, .5, "CM", "M"), (.5, .7, "RCM", "M"),
              (.8, .38, "LS", "F"), (.8, .62, "RS", "F")],
    "4-5-1": [(.2, .15, "LB", "D"), (.2, .38, "LCB", "D"), (.2, .62, "RCB", "D"), (.2, .85, "RB", "D"),
              (.48, .12, "LM", "M"), (.45, .32, "LCM", "M"), (.42, .5, "CM", "M"), (.45, .68, "RCM", "M"),
              (.48, .88, "RM", "M"),
              (.8, .5, "ST", "F")],
}

TEMPLATES = {k: np.array([(d, w) for d, w, _, _ in v]) for k, v in _T.items()}
ROLES = {k: [r for _, _, r, _ in v] for k, v in _T.items()}
LINES = {k: [l for _, _, _, l in v] for k, v in _T.items()}


def normalise(pts: np.ndarray) -> np.ndarray:
    """Centre and scale each axis to unit std so only shape counts."""
    pts = np.asarray(pts, dtype=float)
    c = pts - pts.mean(axis=0)
    s = c.std(axis=0)
    s[s < 1e-6] = 1.0
    return c / s


_NORM_T = {k: normalise(v) for k, v in TEMPLATES.items()}


def match(points: np.ndarray) -> dict:
    """Match (n, 2) points in (depth, width) space to the best template.

    Returns label, cost, confidence (0..1, gap to runner-up) and per-point
    role and line, in the order of the input points.
    """
    obs = normalise(points)
    results = []
    for name, tpl in _NORM_T.items():
        d = np.linalg.norm(obs[:, None, :] - tpl[None, :, :], axis=2)
        r, c = linear_sum_assignment(d)
        results.append((d[r, c].mean(), name, c))
    results.sort(key=lambda x: x[0])
    best_cost, best, cols = results[0]
    second = results[1][0] if len(results) > 1 else best_cost * 2
    conf = float(np.clip((second - best_cost) / max(second, 1e-6) * 4, 0, 1))
    return {
        "label": best,
        "cost": float(best_cost),
        "confidence": conf,
        "roles": [ROLES[best][j] for j in cols],
        "lines": [LINES[best][j] for j in cols],
        "ranking": [(n, float(c)) for c, n, _ in results],
    }


def to_team_frame(xy: np.ndarray, direction: int, length=120.0, width=70.0) -> np.ndarray:
    """Pitch metres -> (depth, width) in 0..1 with the team attacking +depth."""
    x, y = xy[:, 0] / length, xy[:, 1] / width
    if direction < 0:
        x, y = 1 - x, 1 - y
    return np.column_stack([x, y])


def detect(df: pd.DataFrame, own: pd.DataFrame, directions: dict[int, int], fps: float,
           window_s: float = 30.0, min_players: int = 8, min_presence: float = 0.5) -> pd.DataFrame:
    """Formation per team, per window, per phase (in / out of possession).

    Returns one row per labelled (window, team, phase) with roles per track.
    """
    p = df[(df["role"] == "player") & (df["team"] >= 0)].merge(own, on="frame", how="left")
    p["possession_team"] = p["possession_team"].fillna(-1).astype(int)
    p["window"] = (p["t"] // window_s).astype(int)
    p["phase"] = np.where(p["possession_team"] == p["team"], "in",
                          np.where(p["possession_team"] >= 0, "out", "any"))
    rows = []
    for (w, team), g in p.groupby(["window", "team"]):
        phases = [("in", g[g["phase"] == "in"]), ("out", g[g["phase"] == "out"]), ("all", g)]
        for phase, gp in phases:
            n_frames = gp["frame"].nunique()
            if n_frames < fps * 2:  # need 2 s of data in this phase
                continue
            pres = gp.groupby("track_id")["frame"].nunique() / n_frames
            tracks = pres[pres >= min_presence].index
            if len(tracks) < min_players:
                continue
            mean = gp[gp["track_id"].isin(tracks)].groupby("track_id")[["x", "y"]].mean()
            # Keep the 10 most-present outfielders at most.
            mean = mean.loc[pres.loc[mean.index].sort_values(ascending=False).index[:10]]
            pts = to_team_frame(mean.to_numpy(), directions.get(int(team), 1))
            m = match(pts)
            rows.append({
                "window": int(w), "t0": w * window_s, "t1": (w + 1) * window_s,
                "team": int(team), "phase": phase, "label": m["label"],
                "confidence": m["confidence"], "cost": m["cost"], "n_players": len(mean),
                "track_ids": [int(t) for t in mean.index], "roles": m["roles"],
                "lines": m["lines"],
            })
    return pd.DataFrame(rows)


def transitions(forms: pd.DataFrame) -> pd.DataFrame:
    """Count in-possession -> out-of-possession shape pairs per team and window."""
    if forms.empty:
        return pd.DataFrame(columns=["team", "in_shape", "out_shape", "count"])
    a = forms[forms["phase"] == "in"][["window", "team", "label"]].rename(columns={"label": "in_shape"})
    b = forms[forms["phase"] == "out"][["window", "team", "label"]].rename(columns={"label": "out_shape"})
    j = a.merge(b, on=["window", "team"])
    return (j.groupby(["team", "in_shape", "out_shape"]).size().rename("count")
            .reset_index().sort_values("count", ascending=False))
