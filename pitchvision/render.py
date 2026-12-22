"""Showcase renderer.

Two styles, both drawn from the source video plus the analysis tables:

  overlay    (default) the broadcast at native size with on-player overlays:
             team ellipses, track ids, live speed and distance, a marker on
             the ball and on the player who has it, a ball-control box, a
             formation tag per team, and a radar minimap (formation lines +
             pitch control) in the bottom-left corner.
  dashboard  1920x1080: overlaid broadcast, full minimap, live stats panel,
             formations and event feed.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config as C
from . import formations as F
from . import pitch_control

W, H = 1920, 1080
BG = (18, 18, 22)
PANEL = (32, 32, 38)
TEXT = (235, 235, 235)
MUTED = (150, 150, 160)
LINE = (220, 220, 220)
GRASS = (46, 92, 52)
HOLDER = (40, 40, 230)  # red (BGR) marker over the player with the ball
FONT = cv2.FONT_HERSHEY_DUPLEX

BROADCAST_RECT = (24, 24, 1088, 612)        # dashboard: x, y, w, h
MINIMAP_ORIGIN = (1120, 24)
SCALE = 6.3                                 # dashboard minimap px per metre
PAD = 10


# ---------- pitch ----------

def to_px(x, y, scale=SCALE, pad=PAD):
    return int(round(pad + x * scale)), int(round(pad + y * scale))


def draw_pitch(scale=SCALE, pad=PAD) -> np.ndarray:
    w = int(C.PITCH_LENGTH * scale + 2 * pad)
    h = int(C.PITCH_WIDTH * scale + 2 * pad)
    img = np.full((h, w, 3), GRASS, np.uint8)
    for i in range(12):  # mowing stripes
        if i % 2:
            x0, _ = to_px(i * 10, 0, scale, pad)
            x1, _ = to_px((i + 1) * 10, 0, scale, pad)
            img[pad:h - pad, x0:x1] = (52, 100, 58)
    L, Wd = C.PITCH_LENGTH, C.PITCH_WIDTH
    p = lambda x, y: to_px(x, y, scale, pad)  # noqa: E731
    t = max(1, int(round(scale / 3)))
    cv2.rectangle(img, p(0, 0), p(L, Wd), LINE, t)
    cv2.line(img, p(L / 2, 0), p(L / 2, Wd), LINE, t)
    cv2.circle(img, p(L / 2, Wd / 2), int(9.15 * scale), LINE, t)
    cv2.circle(img, p(L / 2, Wd / 2), t + 1, LINE, -1)
    for side in (0, 1):
        x0 = 0 if side == 0 else L
        sgn = 1 if side == 0 else -1
        cv2.rectangle(img, p(x0, (Wd - C.PENALTY_BOX_WIDTH) / 2),
                      p(x0 + sgn * C.PENALTY_BOX_LENGTH, (Wd + C.PENALTY_BOX_WIDTH) / 2), LINE, t)
        cv2.rectangle(img, p(x0, (Wd - 18.32) / 2), p(x0 + sgn * 5.5, (Wd + 18.32) / 2), LINE, t)
        cv2.circle(img, p(x0 + sgn * 11, Wd / 2), t + 1, LINE, -1)
        cv2.rectangle(img, p(x0 - sgn * 1.5, (Wd - 7.32) / 2), p(x0, (Wd + 7.32) / 2), LINE, t)
    return img


def overlay_control(img: np.ndarray, pc: np.ndarray, alpha=0.3, scale=SCALE, pad=PAD) -> np.ndarray:
    """Blend a (nx, ny) team-0 control grid over the pitch in team colours."""
    pw, ph = int(C.PITCH_LENGTH * scale), int(C.PITCH_WIDTH * scale)
    pcu = cv2.resize(pc.T.astype(np.float32), (pw, ph), interpolation=cv2.INTER_CUBIC)
    pcu = np.clip(pcu, 0, 1)[..., None]
    color = pcu * np.array(C.TEAM_BGR[0], np.float32) + (1 - pcu) * np.array(C.TEAM_BGR[1], np.float32)
    strength = (np.abs(pcu - 0.5) * 2) ** 0.7 * alpha  # contested cells stay close to grass
    roi = img[pad:pad + ph, pad:pad + pw].astype(np.float32)
    img[pad:pad + ph, pad:pad + pw] = (roi * (1 - strength) + color * strength).astype(np.uint8)
    return img


def draw_formation_lines(img, rows: pd.DataFrame, label: str | None, team: int, direction: int,
                         scale=SCALE, pad=PAD, min_players: int = 6):
    """Match the visible players to the team's current formation, then
    connect each unit (defence, midfield, attack) across the pitch."""
    if not label or len(rows) < min_players:
        return
    xy = rows[["x", "y"]].to_numpy()
    units = F.assign(F.to_team_frame(xy, direction), label)
    color = C.TEAM_BGR[team]
    th = max(1, int(round(scale / 3)))
    for unit in ("D", "M", "F"):
        pts = xy[[u == unit for u in units]]
        if len(pts) < 2:
            continue
        pts = pts[np.argsort(pts[:, 1])]
        poly = np.array([to_px(x, y, scale, pad) for x, y in pts], np.int32)
        cv2.polylines(img, [poly], False, (255, 255, 255), th + 2, cv2.LINE_AA)
        cv2.polylines(img, [poly], False, color, th, cv2.LINE_AA)


def draw_minimap(base: np.ndarray, rows: pd.DataFrame, pc=None, labels=None, directions=None,
                 ball_trail=None, scale=SCALE, pad=PAD) -> np.ndarray:
    img = base.copy()
    if pc is not None:
        img = overlay_control(img, pc, scale=scale, pad=pad)
    labels, directions = labels or {}, directions or {0: 1, 1: -1}
    for team in (0, 1):
        g = rows[(rows["team"] == team) & (rows["role"] == "player")]
        draw_formation_lines(img, g, labels.get(team), team, directions.get(team, 1), scale, pad)
    r = max(3, int(round(scale * 1.25)))
    for row in rows.itertuples():
        if row.role == "ball":
            continue
        col = C.REFEREE_BGR if row.role == "referee" else C.TEAM_BGR.get(int(row.team), (200, 200, 200))
        cx, cy = to_px(row.x, row.y, scale, pad)
        cv2.circle(img, (cx, cy), r + 2, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r, col, -1, cv2.LINE_AA)
    if ball_trail is not None and len(ball_trail):
        for i, (x, y) in enumerate(ball_trail):
            a = (i + 1) / len(ball_trail)
            cv2.circle(img, to_px(x, y, scale, pad), max(1, int(r * 0.5 * a)), (255, 255, 255), -1, cv2.LINE_AA)
        bx, by = ball_trail[-1]
        cv2.circle(img, to_px(bx, by, scale, pad), int(r * 0.9), (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(img, to_px(bx, by, scale, pad), int(r * 0.65), (255, 255, 255), -1, cv2.LINE_AA)
    return img


# ---------- text helpers ----------

def put(img, text, org, size=0.6, color=TEXT, thick=1):
    cv2.putText(img, text, org, FONT, size, color, thick, cv2.LINE_AA)


def pill(img, text, center, color, size=0.45, text_color=(0, 0, 0)):
    (tw, th), _ = cv2.getTextSize(text, FONT, size, 1)
    x, y = center
    cv2.rectangle(img, (x - tw // 2 - 5, y - th - 4), (x + tw // 2 + 5, y + 4), color, -1)
    put(img, text, (x - tw // 2, y), size, text_color)


def translucent_box(img, x0, y0, x1, y1, alpha=0.65, color=(15, 15, 18)):
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
    roi = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = (roi * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


def panel(img, x, y, w, h, title):
    cv2.rectangle(img, (x, y), (x + w, y + h), PANEL, -1)
    put(img, title.upper(), (x + 20, y + 34), 0.55, MUTED)


def bar(img, x, y, w, h, frac):
    split = int(w * np.clip(frac, 0, 1))
    cv2.rectangle(img, (x, y), (x + split, y + h), C.TEAM_BGR[0], -1)
    cv2.rectangle(img, (x + split, y), (x + w, y + h), C.TEAM_BGR[1], -1)


# ---------- team colours from the video ----------

def jersey_colors(video: Path, boxes: pd.DataFrame, n_frames: int = 40) -> dict[int, tuple[int, int, int]]:
    """Median shirt colour per team, sampled from torso patches in the video.

    Team ids from clustering are arbitrary, so drawing team 0 in blue can
    clash with a red kit. This reads the real kit colours instead.
    """
    people = boxes[boxes["role"] == "player"]
    frames = sorted(people["frame"].unique())
    if not frames:
        return {}
    pick = set(frames[:: max(1, len(frames) // n_frames)])
    cap = cv2.VideoCapture(str(video))
    samples: dict[int, list] = {0: [], 1: []}
    fi = 0
    while pick:
        ok, img = cap.read()
        if not ok:
            break
        if fi in pick:
            pick.discard(fi)
            for r in people[people["frame"] == fi].itertuples():
                if r.team not in samples:
                    continue
                x1, y1, x2, y2 = r.bx1, r.by1, r.bx2, r.by2
                w, h = x2 - x1, y2 - y1
                patch = img[int(y1 + .2 * h):int(y1 + .5 * h), int(x1 + .3 * w):int(x1 + .7 * w)]
                if patch.size:
                    samples[int(r.team)].append(np.median(patch.reshape(-1, 3), axis=0))
        fi += 1
    cap.release()
    out = {}
    for team, ss in samples.items():
        if not ss:
            continue
        bgr = np.median(np.array(ss), axis=0).astype(np.uint8)
        hsv = cv2.cvtColor(bgr.reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0].astype(int)
        # Broadcast footage is dull: push saturation and brightness so the
        # overlay pops, without changing the hue.
        if hsv[2] < 120 and hsv[1] > 15:
            # Dark kit (navy, maroon): lifting brightness alone washes it out to
            # grey-white, so keep the hue and make it strongly saturated.
            hsv[1] = max(170, min(255, int(hsv[1] * 2)))
            hsv[2] = max(170, min(235, int(hsv[2] * 2.4)))
        else:
            hsv[1] = min(255, int(hsv[1] * 1.6)) if hsv[1] > 40 else hsv[1]
            hsv[2] = max(210, hsv[2])
        vivid = cv2.cvtColor(np.uint8(hsv).reshape(1, 1, 3), cv2.COLOR_HSV2BGR)[0, 0]
        out[team] = tuple(int(v) for v in vivid)
    if len(out) == 2 and np.linalg.norm(np.subtract(out[0], out[1])) < 60:
        return {}  # kits too similar to tell apart: keep the default palette
    return out


# ---------- showcase ----------

class Showcase:
    def __init__(self, run_dir: str | Path, team_names=("Team A", "Team B"), title="PITCHVISION",
                 kit_colors: bool = True):
        self.run = Path(run_dir)
        self.meta = json.loads((self.run / "meta.json").read_text())
        self.summary = json.loads((self.run / "summary.json").read_text())
        self.fps = float(self.meta["fps"])
        self.df = pd.read_parquet(self.run / "tracks.parquet")
        self.own = pd.read_parquet(self.run / "possession.parquet").set_index("frame")
        self.events = pd.read_parquet(self.run / "events.parquet")
        self.forms = pd.read_parquet(self.run / "formations.parquet")
        bpath = self.run / "boxes.parquet"
        self.boxes = pd.read_parquet(bpath) if bpath.exists() else None
        src = self._video_path()
        if kit_colors and src is not None and self.boxes is not None and len(self.boxes):
            # Module-wide on purpose: every drawing helper reads C.TEAM_BGR.
            C.TEAM_BGR.update(jersey_colors(src, self.boxes))
        self.directions = {int(k): v for k, v in self.summary.get("attack_direction", {"0": 1, "1": -1}).items()}
        self.names = team_names
        self.title = title
        self.base = draw_pitch()
        self.by_frame = dict(tuple(self.df.groupby("frame")))
        self.boxes_by_frame = dict(tuple(self.boxes.groupby("frame"))) if self.boxes is not None else {}
        self.ball = self.df[self.df["role"] == "ball"].set_index("frame")[["x", "y"]]
        self._motion()

    def _motion(self):
        """Per (frame, track): speed over the last 0.4 s and distance so far."""
        p = self.df[self.df["role"].isin(["player", "goalkeeper"])].sort_values(["track_id", "frame"]).copy()
        g = p.groupby("track_id")
        step = np.hypot(g["x"].diff(), g["y"].diff())
        consecutive = g["frame"].diff() == 1
        p["step"] = np.where(consecutive & (step * self.fps * 3.6 <= 36), step, 0.0)
        p["cum"] = p.groupby("track_id")["step"].cumsum()
        lag = max(1, int(round(self.fps * 0.4)))
        dist = p.groupby("track_id")["step"].transform(lambda s: s.rolling(lag, min_periods=1).sum())
        span = p.groupby("track_id")["frame"].transform(lambda s: s.diff().fillna(1).rolling(lag, min_periods=1).sum())
        p["kmh"] = (dist / (span / self.fps)).clip(upper=36) * 3.6
        self.cum = p[["frame", "track_id", "team", "cum"]]
        self.motion = p.set_index(["frame", "track_id"])[["kmh", "cum"]]

    def labels_at(self, t: float) -> dict[int, tuple[str, float]]:
        out = {}
        f = self.forms[self.forms["phase"] == "all"] if len(self.forms) else self.forms
        for team in (0, 1):
            ft = f[f["team"] == team] if len(f) else f
            if ft is None or ft.empty:
                continue
            cur = ft[(ft["t0"] <= t) & (t < ft["t1"])]
            row = cur.iloc[0] if not cur.empty else ft.iloc[int(np.argmin(np.abs(ft["t0"].to_numpy() - t)))]
            out[team] = (str(row["label"]), float(row["share"]))
        return out

    def possession_upto(self, fi: int) -> float | None:
        known = self.own.loc[:fi]
        known = known[known["possession_team"] >= 0]["possession_team"]
        return float((known == 0).mean()) if len(known) else None

    # --- drawing on the broadcast frame ---

    def overlay_players(self, img: np.ndarray, fi: int, motion: bool = True) -> np.ndarray:
        b = self.boxes_by_frame.get(fi)
        if b is None:
            return img
        holder = int(self.own.loc[fi, "owner_track"]) if fi in self.own.index else -1
        sx = img.shape[1] / float(self.meta["width"])
        sy = img.shape[0] / float(self.meta["height"])
        for r in b.itertuples():
            x1, y1, x2, y2 = r.bx1 * sx, r.by1 * sy, r.bx2 * sx, r.by2 * sy
            cx, w = int((x1 + x2) / 2), max(8.0, x2 - x1)
            if r.role == "ball":
                # Green triangle pointing at the ball.
                top = int(y1) - 6
                tri = np.array([[cx, top], [cx - 9, top - 16], [cx + 9, top - 16]], np.int32)
                cv2.fillPoly(img, [tri], (60, 220, 60), cv2.LINE_AA)
                cv2.polylines(img, [tri], True, (0, 0, 0), 1, cv2.LINE_AA)
                continue
            color = C.REFEREE_BGR if r.role == "referee" else C.TEAM_BGR.get(int(r.team), (200, 200, 200))
            foot = int(y2)
            cv2.ellipse(img, (cx, foot), (int(w * 0.6), max(4, int(w * 0.2))), 0, -45, 235, color, 2, cv2.LINE_AA)
            if r.role == "referee":
                continue
            pill(img, str(r.track_id), (cx, foot + int(w * 0.2) + 14), color)
            if r.track_id == holder:
                top = int(y1) - 6
                tri = np.array([[cx, top], [cx - 9, top - 16], [cx + 9, top - 16]], np.int32)
                cv2.fillPoly(img, [tri], HOLDER, cv2.LINE_AA)
                cv2.polylines(img, [tri], True, (0, 0, 0), 1, cv2.LINE_AA)
            key = (fi, int(r.track_id))
            if motion and key in self.motion.index:
                kmh, cum = self.motion.loc[key]
                y = foot + int(w * 0.2) + 34
                put(img, f"{kmh:4.1f} km/h", (cx - 34, y), 0.42, (0, 0, 0), 3)
                put(img, f"{kmh:4.1f} km/h", (cx - 34, y), 0.42, (255, 255, 255), 1)
                put(img, f"{cum:4.0f} m", (cx - 22, y + 16), 0.42, (0, 0, 0), 3)
                put(img, f"{cum:4.0f} m", (cx - 22, y + 16), 0.42, (255, 255, 255), 1)
        return img

    def minimap(self, fi: int, scale=SCALE, pad=PAD) -> tuple[np.ndarray, np.ndarray | None]:
        rows = self.by_frame.get(fi, self.df.iloc[0:0])
        pc = pitch_control.frame_control(self.df, fi, self.fps) if len(rows) else None
        labels = {k: v[0] for k, v in self.labels_at(fi / self.fps).items()}
        trail_frames = [f for f in range(fi - 12, fi + 1) if f in self.ball.index]
        trail = self.ball.loc[trail_frames].to_numpy() if trail_frames else None
        base = self.base if scale == SCALE else draw_pitch(scale, pad)
        return draw_minimap(base, rows, pc, labels, self.directions, trail, scale, pad), pc

    # --- styles ---

    def frame_overlay(self, fi: int, bc: np.ndarray) -> np.ndarray:
        img = self.overlay_players(bc.copy(), fi)
        h, w = img.shape[:2]
        u = w / 1920.0  # layout unit so it scales with the source resolution

        # Formation tags, top-left.
        translucent_box(img, int(20 * u), int(20 * u), int(430 * u), int(112 * u))
        put(img, self.title, (int(36 * u), int(52 * u)), 0.75 * u, (255, 255, 255), 2)
        labels = self.labels_at(fi / self.fps)
        for k, team in enumerate((0, 1)):
            lab = labels.get(team, ("--", 0))[0]
            put(img, f"{self.names[team]} {lab}", (int((36 + k * 200) * u), int(94 * u)),
                0.7 * u, C.TEAM_BGR[team], 2)

        # Ball control, bottom-right (the reference style).
        x0, y0, x1, y1 = int(w - 560 * u), int(h - 150 * u), int(w - 20 * u), int(h - 20 * u)
        translucent_box(img, x0, y0, x1, y1)
        p0 = self.possession_upto(fi)
        put(img, "Team ball control", (x0 + int(20 * u), y0 + int(38 * u)), 0.7 * u, (255, 255, 255), 1)
        if p0 is not None:
            put(img, f"{self.names[0]}: {p0 * 100:.0f}%", (x0 + int(20 * u), y0 + int(80 * u)), 0.75 * u, C.TEAM_BGR[0], 2)
            put(img, f"{self.names[1]}: {(1 - p0) * 100:.0f}%", (x0 + int(280 * u), y0 + int(80 * u)), 0.75 * u, C.TEAM_BGR[1], 2)
            bar(img, x0 + int(20 * u), y0 + int(96 * u), int(500 * u), max(4, int(10 * u)), p0)

        # Radar, bottom-left.
        mm, _ = self.minimap(fi, scale=4.0 * u, pad=int(8 * u))
        mh, mw = mm.shape[:2]
        mx, my = int(20 * u), h - mh - int(20 * u)
        roi = img[my:my + mh, mx:mx + mw]
        img[my:my + mh, mx:mx + mw] = (roi * 0.15 + mm * 0.85).astype(np.uint8)
        return img

    def frame_dashboard(self, fi: int, broadcast: np.ndarray | None) -> np.ndarray:
        t = fi / self.fps
        canvas = np.full((H, W, 3), BG, np.uint8)
        bx, by, bw, bh = BROADCAST_RECT
        if broadcast is not None:
            canvas[by:by + bh, bx:bx + bw] = cv2.resize(self.overlay_players(broadcast.copy(), fi), (bw, bh))
        else:
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), PANEL, -1)
            put(canvas, "no source video", (bx + 440, by + bh // 2), 0.8, MUTED)
        put(canvas, self.title, (bx + 18, by + 40), 0.9, (255, 255, 255), 2)
        put(canvas, f"{int(t // 60):02d}:{t % 60:04.1f}", (bx + bw - 130, by + 40), 0.8, (255, 255, 255), 1)

        mm, pc = self.minimap(fi)
        mx, my = MINIMAP_ORIGIN
        canvas[my:my + mm.shape[0], mx:mx + mm.shape[1]] = mm

        sx, sy, sw, sh = 24, 660, 1088, 396
        panel(canvas, sx, sy, sw, sh, "Live match stats")
        p0 = self.possession_upto(fi)
        p0 = 0.5 if p0 is None else p0
        put(canvas, f"{self.names[0]}  {p0 * 100:4.1f}%", (sx + 20, sy + 80), 0.8, C.TEAM_BGR[0], 2)
        put(canvas, f"{(1 - p0) * 100:4.1f}%  {self.names[1]}", (sx + sw - 250, sy + 80), 0.8, C.TEAM_BGR[1], 2)
        bar(canvas, sx + 20, sy + 95, sw - 40, 14, p0)
        put(canvas, "POSSESSION", (sx + sw // 2 - 60, sy + 80), 0.55, MUTED)

        ev = self.events[self.events["frame"] <= fi]
        n_pass = [int(((ev["type"] == "pass") & (ev["team"] == k)).sum()) for k in (0, 1)]
        n_turn = [int(((ev["type"] == "turnover") & (ev["team"] == k)).sum()) for k in (0, 1)]
        y = sy + 160
        for label_, a, b in (("PASSES", n_pass[0], n_pass[1]), ("BALL LOST", n_turn[0], n_turn[1])):
            put(canvas, str(a), (sx + 40, y), 1.1, C.TEAM_BGR[0], 2)
            put(canvas, label_, (sx + sw // 2 - 50, y), 0.6, MUTED)
            put(canvas, str(b), (sx + sw - 80, y), 1.1, C.TEAM_BGR[1], 2)
            y += 52

        cum = self.cum[self.cum["frame"] <= fi].groupby(["track_id", "team"])["cum"].max()
        lead = cum.sort_values(ascending=False).head(3)
        put(canvas, "DISTANCE LEADERS", (sx + 20, y + 10), 0.55, MUTED)
        y += 48
        for (tid, team), d in lead.items():
            cv2.circle(canvas, (sx + 30, y - 6), 8, C.TEAM_BGR.get(int(team), TEXT), -1, cv2.LINE_AA)
            put(canvas, f"#{tid}", (sx + 50, y), 0.65)
            wbar = int((sw - 260) * (d / max(lead.iloc[0], 1)))
            cv2.rectangle(canvas, (sx + 130, y - 14), (sx + 130 + wbar, y - 2), C.TEAM_BGR.get(int(team), TEXT), -1)
            put(canvas, f"{d:5.0f} m", (sx + sw - 120, y), 0.65)
            y += 34

        fx, fy, fw, fh = 1120, 509, 776, 547
        panel(canvas, fx, fy, fw, fh, "Shape and events")
        labels = self.labels_at(t)
        for k, team in enumerate((0, 1)):
            cx = fx + 20 + k * (fw // 2)
            lab = labels.get(team)
            put(canvas, self.names[team].upper(), (cx, fy + 78), 0.6, C.TEAM_BGR[team], 1)
            put(canvas, lab[0] if lab else "--", (cx, fy + 130), 1.6, TEXT, 2)
            if lab:
                put(canvas, f"held {lab[1] * 100:.0f}% of this window", (cx, fy + 162), 0.5, MUTED)
        put(canvas, "PITCH CONTROL", (fx + 20, fy + 210), 0.55, MUTED)
        if pc is not None:
            c0 = float((pc > 0.5).mean())
            bar(canvas, fx + 20, fy + 222, fw - 40, 12, c0)
            put(canvas, f"{c0 * 100:.0f}% of the pitch", (fx + 20, fy + 258), 0.55, C.TEAM_BGR[0])
            put(canvas, f"{(1 - c0) * 100:.0f}%", (fx + fw - 80, fy + 258), 0.55, C.TEAM_BGR[1])
        put(canvas, "EVENTS", (fx + 20, fy + 306), 0.55, MUTED)
        y = fy + 342
        for e in ev.tail(6).iloc[::-1].itertuples():
            ts = f"{int(e.t // 60):02d}:{e.t % 60:04.1f}"
            if e.type == "pass":
                txt, col = f"{ts}  pass  #{e.from_track} > #{e.to_track}", C.TEAM_BGR.get(int(e.team), TEXT)
            else:
                txt, col = f"{ts}  ball won from #{e.from_track}", C.TEAM_BGR.get(1 - int(e.team), TEXT)
            put(canvas, txt, (fx + 20, y), 0.6, col)
            y += 32
        return canvas

    def _video_path(self) -> Path | None:
        v = self.meta.get("video")
        if v and Path(v).exists():
            return Path(v)
        for name in ("video.mp4", self.meta.get("source", "")):
            if name and (self.run / name).exists():
                return self.run / name
        return None

    def render(self, out_path: str | Path, start: int = 0, end: int | None = None,
               style: str = "overlay") -> Path:
        out_path = Path(out_path)
        n = int(self.meta["n_frames"])
        end = n if end is None else min(end, n)
        src = self._video_path()
        if style == "overlay" and src is None:
            raise FileNotFoundError("overlay style needs the source video; set meta.json 'video' "
                                    "or use --style dashboard")
        cap = cv2.VideoCapture(str(src)) if src else None
        if cap is not None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        writer = None
        for fi in range(start, end):
            bc = None
            if cap is not None:
                ok, bc = cap.read()
                if not ok:
                    break
            img = self.frame_overlay(fi, bc) if style == "overlay" else self.frame_dashboard(fi, bc)
            if writer is None:
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
                                         (img.shape[1], img.shape[0]))
            writer.write(img)
        if writer is not None:
            writer.release()
        if cap is not None:
            cap.release()
        _to_h264(out_path)
        return out_path


def _to_h264(path: Path) -> None:
    """Re-encode to H.264 so browsers and Streamlit can play it (needs ffmpeg)."""
    import shutil
    import subprocess

    if not shutil.which("ffmpeg") or not path.exists():
        return
    tmp = path.with_suffix(".h264.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "veryfast", str(tmp)])
    if r.returncode == 0:
        tmp.replace(path)
