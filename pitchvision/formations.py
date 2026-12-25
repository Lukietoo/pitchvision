"""Formation detection by template matching.

Every 0.2 s, take a team's visible outfield players, normalise the shape
(attack left-to-right, centred, unit spread per axis) and match it to each
template with the Hungarian algorithm; lowest mean distance wins. Each
window's label is the most common per-frame label. Works on a visible subset
(>= min_players) by matching visible points to a subset of template slots.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from . import config as C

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


def _per_point(n: int, rc, values: list[str]) -> list[str]:
    """Map Hungarian (row, col) pairs back to one value per input point;
    points left unmatched (more than 10 given) get '?'."""
    out = ["?"] * n
    for i, j in zip(*rc):
        out[int(i)] = values[int(j)]
    return out


def trim(points: np.ndarray, k: int = 10) -> np.ndarray:
    """Keep the k points nearest the median (drops stray mislabelled players)."""
    if len(points) <= k:
        return points
    d = np.linalg.norm(points - np.median(points, axis=0), axis=1)
    return points[np.argsort(d)[:k]]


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
        results.append((d[r, c].mean(), name, (r, c)))
    results.sort(key=lambda x: x[0])
    best_cost, best, _ = results[0]
    second = results[1][0] if len(results) > 1 else best_cost * 2
    conf = float(np.clip(1 - best_cost / max(second, 1e-6), 0, 1))  # 0 = tie with runner-up
    return {
        "label": best,
        "cost": float(best_cost),
        "confidence": conf,
        "roles": _per_point(len(obs), results[0][2], ROLES[best]),
        "lines": _per_point(len(obs), results[0][2], LINES[best]),
        "ranking": [(n, float(c)) for c, n, _ in results],
    }


def to_team_frame(xy: np.ndarray, direction: int, length=C.PITCH_LENGTH, width=C.PITCH_WIDTH) -> np.ndarray:
    """Pitch metres -> (depth, width) in 0..1 with the team attacking +depth."""
    x, y = xy[:, 0] / length, xy[:, 1] / width
    if direction < 0:
        x, y = 1 - x, 1 - y
    return np.column_stack([x, y])


FORM_COLUMNS = ["window", "t0", "t1", "team", "phase", "label", "confidence", "share",
                "n_frames", "n_players"]


def assign(points: np.ndarray, label: str) -> list[str]:
    """Unit (D/M/F) for each point when matched to one named template."""
    obs = normalise(points)
    d = np.linalg.norm(obs[:, None, :] - _NORM_T[label][None, :, :], axis=2)
    return _per_point(len(obs), linear_sum_assignment(d), LINES[label])


def frame_labels(df: pd.DataFrame, directions: dict[int, int], fps: float,
                 min_players: int = 8, every_s: float = 0.2) -> pd.DataFrame:
    """Template match on single frames (sampled every `every_s` seconds).

    Per-frame snapshots are robust to tracker ID swaps, which break any
    approach that averages positions per track over a long window.
    """
    step = max(1, int(round(fps * every_s)))
    p = df[(df["role"] == "player") & (df["team"] >= 0) & (df["frame"] % step == 0)]
    rows = []
    for (frame, team), g in p.groupby(["frame", "team"]):
        if len(g) < min_players:
            continue
        pts = trim(to_team_frame(g[["x", "y"]].to_numpy(), directions.get(int(team), 1)))
        m = match(pts)
        rows.append((int(frame), int(team), m["label"], m["confidence"], len(pts)))
    return pd.DataFrame(rows, columns=["frame", "team", "label", "confidence", "n_players"])


def detect(df: pd.DataFrame, own: pd.DataFrame, directions: dict[int, int], fps: float,
           window_s: float = 10.0, min_players: int = 8) -> pd.DataFrame:
    """Formation per team, per window, per phase (in / out of possession / all).

    The label is the most common per-frame label in the window; `share` is
    how often it won and `confidence` the mean match margin of those frames.
    """
    fl = frame_labels(df, directions, fps, min_players)
    if fl.empty:
        return pd.DataFrame(columns=FORM_COLUMNS)
    fl = fl.merge(own[["frame", "possession_team"]], on="frame", how="left")
    fl["possession_team"] = fl["possession_team"].fillna(-1).astype(int)
    fl["window"] = (fl["frame"] / fps // window_s).astype(int)
    fl["phase"] = np.where(fl["possession_team"] == fl["team"], "in",
                           np.where(fl["possession_team"] >= 0, "out", "loose"))
    rows = []
    for (w, team), g in fl.groupby(["window", "team"]):
        for phase, gp in (("in", g[g["phase"] == "in"]), ("out", g[g["phase"] == "out"]), ("all", g)):
            if len(gp) < 5:  # need at least 5 sampled frames (1 s)
                continue
            counts = gp["label"].value_counts()
            label = counts.index[0]
            rows.append({
                "window": int(w), "t0": w * window_s, "t1": (w + 1) * window_s,
                "team": int(team), "phase": phase, "label": label,
                "confidence": float(gp.loc[gp["label"] == label, "confidence"].mean()),
                "share": float(counts.iloc[0] / len(gp)), "n_frames": int(len(gp)),
                "n_players": int(gp["n_players"].median()),
            })
    return pd.DataFrame(rows, columns=FORM_COLUMNS)


def overall(forms: pd.DataFrame, team: int) -> str | None:
    f = forms[(forms["team"] == team) & (forms["phase"] == "all")] if len(forms) else forms
    if f is None or f.empty:
        return None
    return str(f.groupby("label")["n_frames"].sum().idxmax())


def transitions(forms: pd.DataFrame) -> pd.DataFrame:
    """Count in-possession -> out-of-possession shape pairs per team and window."""
    if forms.empty:
        return pd.DataFrame(columns=["team", "in_shape", "out_shape", "count"])
    a = forms[forms["phase"] == "in"][["window", "team", "label"]].rename(columns={"label": "in_shape"})
    b = forms[forms["phase"] == "out"][["window", "team", "label"]].rename(columns={"label": "out_shape"})
    j = a.merge(b, on=["window", "team"])
    return (j.groupby(["team", "in_shape", "out_shape"]).size().rename("count")
            .reset_index().sort_values("count", ascending=False))


def align_template(points: np.ndarray, label: str):
    """Textbook positions of `label` laid over the observed shape.

    The template is scaled and centred to the observed points' own spread,
    so the difference between the two is the team's deviation from the
    textbook shape. Returns (template_points, roles, pairs) where pairs are
    (observed_index, template_index) from the Hungarian matching.
    """
    pts = np.asarray(points, dtype=float)
    mean, std = pts.mean(axis=0), pts.std(axis=0)
    std[std < 1e-6] = 1.0
    tpl = _NORM_T[label] * std + mean
    d = np.linalg.norm(normalise(pts)[:, None, :] - _NORM_T[label][None, :, :], axis=2)
    r, c = linear_sum_assignment(d)
    return tpl, ROLES[label], list(zip(r.tolist(), c.tolist()))
