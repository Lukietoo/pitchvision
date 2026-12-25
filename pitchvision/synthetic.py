"""Synthetic match generator.

Makes a believable tracks_raw.parquet (two teams in known formations, a
ball passed between teammates, occasional turnovers) so the analysis,
renderer and dashboard can be developed and tested without a GPU.
It also renders a matching fake broadcast video (a panning perspective
camera over a flat pitch) with image boxes, so the overlay renderer runs
on the same inputs a real clip gives it. Output is clearly fake:
meta.json has "synthetic": true.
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
    x = L * (0.15 + t[:, 0] * 0.5) + shift
    y = W * (0.086 + t[:, 1] * 0.829)
    if direction < 0:
        x, y = C.PITCH_LENGTH - x, C.PITCH_WIDTH - y
    return np.column_stack([x, y])


IMG_W, IMG_H = 1280, 720
L, W = C.PITCH_LENGTH, C.PITCH_WIDTH


def camera(center_x: float) -> np.ndarray:
    """Pitch metres -> image pixels for a broadcast-like view centred on x."""
    import cv2

    x0, x1 = center_x - 30, center_x + 30
    src = np.float32([[x0, 0], [x1, 0], [x1, W], [x0, W]])
    dst = np.float32([[230, 110], [1050, 110], [1480, 760], [-200, 760]])
    return cv2.getPerspectiveTransform(src, dst)


def _proj(Hc: np.ndarray, xy) -> np.ndarray:
    import cv2

    xy = np.asarray(xy, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(xy, Hc).reshape(-1, 2)


def _box(Hc, x, y, height_m=1.85, width_ratio=0.42):
    """Image box for a person standing at pitch (x, y)."""
    u, v = _proj(Hc, [[x, y]])[0]
    # Pixel height scales with how far down the image the feet are (perspective).
    h = 34 + (v - 110) / 650 * 80
    w = h * width_ratio
    return (u - w / 2, v - h, u + w / 2, v)


def _draw_frame(Hc, people, ball_xy) -> np.ndarray:
    import cv2

    img = np.full((IMG_H, IMG_W, 3), (60, 130, 70), np.uint8)
    # Mowing stripes and pitch lines, projected through the camera.
    for i in range(0, int(L), 10):
        quad = _proj(Hc, [[i, 0], [i + 5, 0], [i + 5, W], [i, W]]).astype(np.int32)
        cv2.fillPoly(img, [quad], (66, 140, 76))
    bx, y0, y1 = C.PENALTY_BOX_LENGTH, W / 2 - C.PENALTY_BOX_WIDTH / 2, W / 2 + C.PENALTY_BOX_WIDTH / 2
    lines = [[(0, 0), (L, 0)], [(0, W), (L, W)], [(0, 0), (0, W)], [(L, 0), (L, W)],
             [(L / 2, 0), (L / 2, W)],
             [(0, y0), (bx, y0)], [(bx, y0), (bx, y1)], [(0, y1), (bx, y1)],
             [(L, y0), (L - bx, y0)], [(L - bx, y0), (L - bx, y1)], [(L, y1), (L - bx, y1)]]
    for a, b in lines:
        pts = np.linspace(a, b, 40)
        cv2.polylines(img, [_proj(Hc, pts).astype(np.int32)], False, (235, 235, 235), 2, cv2.LINE_AA)
    circle = np.column_stack([L / 2 + 9.15 * np.cos(np.linspace(0, 2 * np.pi, 80)),
                              W / 2 + 9.15 * np.sin(np.linspace(0, 2 * np.pi, 80))])
    cv2.polylines(img, [_proj(Hc, circle).astype(np.int32)], True, (235, 235, 235), 2, cv2.LINE_AA)
    # People, far to near so nearer players draw on top.
    for (x1, y1, x2, y2), color in sorted(people, key=lambda p: p[0][3]):
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        h = y2 - y1
        cv2.rectangle(img, (x1, y1 + int(h * 0.18)), (x2, y1 + int(h * 0.6)), color, -1)
        cv2.rectangle(img, (x1 + 2, y1 + int(h * 0.6)), (x2 - 2, y2), (30, 30, 30), -1)
        cv2.circle(img, ((x1 + x2) // 2, y1 + int(h * 0.09)), max(2, int(h * 0.09)), (120, 160, 200), -1)
    if ball_xy is not None:
        u, v = _proj(Hc, [ball_xy])[0]
        cv2.circle(img, (int(u), int(v) - 4), 5, (250, 250, 250), -1, cv2.LINE_AA)
    return img


def generate(out_dir: str | Path, seconds: float = 60, fps: float = 25, seed: int = 7,
             shapes=("4-4-2", "4-3-3"), noise_m: float = 0.25, video: bool = True) -> Path:
    import cv2

    from .config import TEAM_BGR

    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cam_x = L / 2
    writer = None
    if video:
        writer = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (IMG_W, IMG_H))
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
        bx = ball[0] if ball is not None else L / 2
        for team, direction in ((0, 1), (1, -1)):
            target = (bx - L / 2) * 0.35 + (6 if team == holder_team else -6) * direction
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

        # Camera pans smoothly after the ball.
        cam_x += (np.clip(ball[0], 30, L - 30) - cam_x) * 0.05
        Hc = camera(cam_x)
        drawn = []

        def emit(tid, role, team_lab, x, y, color):
            box = _box(Hc, x, y)
            if box[2] < 0 or box[0] > IMG_W or box[3] < 60 or box[1] > IMG_H:
                return  # off camera: a real broadcast would not see this player
            rows.append((f, t, tid, role, team_lab, x, y, *box))
            drawn.append((box, color))

        for team in (0, 1):
            for i, (x, y) in enumerate(pos[team] + rng.normal(0, noise_m, (10, 2))):
                lab = team if rng.random() > 0.05 else 1 - team  # classifier noise
                emit(1 + team * 20 + i, "player", lab, x, y, TEAM_BGR[team])
        for team, gx in ((0, 4.0), (1, C.PITCH_LENGTH - 4.0)):
            emit(11 + team * 20, "goalkeeper", team, gx + rng.normal(0, .3),
                 W / 2 + (ball[1] - W / 2) * 0.15, (40, 200, 40))
        emit(99, "referee", -1, ball[0] - 8, ball[1] + 6, (20, 20, 20))
        bu, bv = _proj(Hc, [ball])[0]
        if rng.random() > 0.08 and 0 <= bu < IMG_W and 0 <= bv < IMG_H:  # detector misses ~8%
            rows.append((f, t, -1, "ball", -1, ball[0] + rng.normal(0, .2), ball[1] + rng.normal(0, .2),
                         bu - 6, bv - 12, bu + 6, bv))
        if writer is not None:
            writer.write(_draw_frame(Hc, drawn, ball))

    if writer is not None:
        writer.release()
    df = pd.DataFrame(rows, columns=C.TRACK_COLUMNS + C.BOX_COLUMNS)
    df.to_parquet(out / "tracks_raw.parquet", index=False)
    meta = {"source": "synthetic", "synthetic": True, "fps": fps, "n_frames": n,
            "width": IMG_W, "height": IMG_H, "true_shapes": list(shapes),
            "pitch_m": [C.PITCH_LENGTH, C.PITCH_WIDTH],
            "video": str((out / "video.mp4").resolve()) if video else None}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out
