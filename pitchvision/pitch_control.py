"""Pitch control: which team would win the ball at each point of the pitch.

Simplified time-to-intercept model after Spearman (2018): each player reaches
a point after a reaction time plus straight-line running at max speed, from
where their current velocity carries them. A team's arrival time is its
fastest player; control is a logistic of the arrival-time gap.
"""
from __future__ import annotations

import numpy as np

from . import config as C

REACTION_S = 0.7
MAX_SPEED = 5.0      # m/s
SIGMA = 0.45         # arrival time uncertainty, s


def grid(nx: int = 48, ny: int = 28, length=C.PITCH_LENGTH, width=C.PITCH_WIDTH):
    xs = (np.arange(nx) + 0.5) * length / nx
    ys = (np.arange(ny) + 0.5) * width / ny
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return gx, gy


def arrival_times(pos: np.ndarray, vel: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """(n_players, nx, ny) seconds for each player to reach each cell."""
    if len(pos) == 0:
        return np.full((1,) + gx.shape, np.inf)
    p = pos + vel * REACTION_S
    d = np.hypot(gx[None] - p[:, 0, None, None], gy[None] - p[:, 1, None, None])
    return REACTION_S + d / MAX_SPEED


def control(pos0, vel0, pos1, vel1, nx=48, ny=28) -> np.ndarray:
    """Probability team 0 controls each cell, shape (nx, ny)."""
    gx, gy = grid(nx, ny)
    t0 = arrival_times(np.asarray(pos0, float), np.asarray(vel0, float), gx, gy).min(axis=0)
    t1 = arrival_times(np.asarray(pos1, float), np.asarray(vel1, float), gx, gy).min(axis=0)
    # A team with nobody visible has infinite arrival times; cap them so a
    # frame with one empty team reads as "the other team controls it" and
    # inf - inf never produces NaN.
    t0, t1 = np.minimum(t0, 60.0), np.minimum(t1, 60.0)
    k = np.pi / (np.sqrt(3) * SIGMA)
    z = np.clip(k * (t1 - t0), -50, 50)
    return 1 / (1 + np.exp(-z))


def frame_control(df, frame: int, fps: float, nx=48, ny=28):
    """Pitch control for one frame of the tracks table. Velocity from 5 frames back."""
    lag = 5
    cur = df[(df["frame"] == frame) & df["role"].isin(["player", "goalkeeper"]) & (df["team"] >= 0)]
    prev = df[(df["frame"] == frame - lag) & df["role"].isin(["player", "goalkeeper"])]
    prev = prev.set_index("track_id")[["x", "y"]]
    out = {}
    for team in (0, 1):
        g = cur[cur["team"] == team]
        pos = g[["x", "y"]].to_numpy()
        vel = np.zeros_like(pos)
        for i, tid in enumerate(g["track_id"]):
            if tid in prev.index:
                vel[i] = (pos[i] - prev.loc[tid].to_numpy()) * fps / lag
        vel = np.clip(vel, -MAX_SPEED * 2, MAX_SPEED * 2)
        out[team] = (pos, vel)
    return control(out[0][0], out[0][1], out[1][0], out[1][1], nx, ny)
