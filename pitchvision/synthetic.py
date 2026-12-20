"""Synthetic match generator.

Makes a believable tracks_raw.parquet (two teams in known formations, a
ball passed between teammates, occasional turnovers) so the analysis,
renderer and dashboard can be developed and tested without a GPU.
Output is clearly fake: meta.json has "synthetic": true.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .formations import TEMPLATES


def _place(template: str, direction: int, shift: float) -> np.ndarray:
    """Template (depth, width) -> pitch metres for a team attacking `direction`."""
    t = TEMPLATES[template]
    x = 18 + t[:, 0] * 60 + shift
    y = 6 + t[:, 1] * 58
    if direction < 0:
        x, y = C.PITCH_LENGTH - x, C.PITCH_WIDTH - y
    return np.column_stack([x, y])


def generate(out_dir: str | Path, seconds: float = 60, fps: float = 25, seed: int = 7,
             shapes=("4-4-2", "4-3-3"), noise_m: float = 0.25) -> Path:
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = int(seconds * fps)

    # Per-player individual wander (slow random walk), per team.
    wander = {t: np.zeros((10, 2)) for t in (0, 1)}
    holder_team, holder = 0, int(rng.integers(4, 10))
    ball = None
    hold_left, flight = int(1.5 * fps), None
    passes_since = 0
    rows = []
    block = {0: 0.0, 1: 0.0}
    for f in range(n):
        t = f / fps
        # Team blocks slide with the ball's x (possession pushes up).
        bx = ball[0] if ball is not None else 60.0
        for team, direction in ((0, 1), (1, -1)):
            target = (bx - 60) * 0.35 + (6 if team == holder_team else -6) * direction
            block[team] += (target - block[team]) * 0.02
            wander[team] += rng.normal(0, 0.05, (10, 2))
            wander[team] *= 0.98
        pos = {}
        for team, direction in ((0, 1), (1, -1)):
            base = _place(shapes[team], direction, block[team] * direction)
            pos[team] = base + wander[team] * 3
        # Ball logic: hold at feet, then fly to a teammate (or get intercepted).
        if flight is None:
            ball = pos[holder_team][holder] + np.array([0.6, 0.0])
            hold_left -= 1
            if hold_left <= 0:
                passes_since += 1
                turnover = passes_since >= rng.integers(4, 8)
                to_team = 1 - holder_team if turnover else holder_team
                to = int(rng.integers(0, 10))
                if to_team == holder_team and to == holder:
                    to = (to + 3) % 10
                dur = int(fps * rng.uniform(0.6, 1.2))
                flight = (ball.copy(), to_team, to, dur, 0)
                if turnover:
                    passes_since = 0
        else:
            start, to_team, to, dur, k = flight
            k += 1
            end = pos[to_team][to]
            ball = start + (end - start) * (k / dur)
            flight = (start, to_team, to, dur, k)
            if k >= dur:
                holder_team, holder, flight = to_team, to, None
                hold_left = int(fps * rng.uniform(1.0, 2.0))

        for team in (0, 1):
            for i, (x, y) in enumerate(pos[team] + rng.normal(0, noise_m, (10, 2))):
                # Simulate broadcast cut-off: players far from the ball drop out.
                if abs(x - ball[0]) > 45 and rng.random() < 0.6:
                    continue
                # Team label noise like the real classifier.
                lab = team if rng.random() > 0.05 else 1 - team
                rows.append((f, t, 1 + team * 20 + i, "player", lab, x, y))
        for team, gx in ((0, 4.0), (1, C.PITCH_LENGTH - 4.0)):
            if abs(gx - ball[0]) < 50:
                rows.append((f, t, 11 + team * 20, "goalkeeper", team, gx + rng.normal(0, .3),
                             35 + (ball[1] - 35) * 0.15))
        rows.append((f, t, 99, "referee", -1, ball[0] - 8, ball[1] + 6))
        if rng.random() > 0.08:  # ball detector misses ~8% of frames
            rows.append((f, t, -1, "ball", -1, ball[0] + rng.normal(0, .2), ball[1] + rng.normal(0, .2)))

    df = pd.DataFrame(rows, columns=C.TRACK_COLUMNS)
    df.to_parquet(out / "tracks_raw.parquet", index=False)
    meta = {"source": "synthetic", "synthetic": True, "fps": fps, "n_frames": n,
            "width": 1280, "height": 720, "true_shapes": list(shapes)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out
