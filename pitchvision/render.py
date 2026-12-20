"""Showcase renderer: broadcast + minimap (formations, pitch control) + stats.

Output is a 1920x1080 mp4. Layout:

  +---------------------------+------------------+
  | broadcast (annotated)     | minimap          |
  | 1088 x 612                | 776 x 461        |
  +---------------------------+------------------+
  | possession, passes,       | formations,      |
  | distance leaders          | event feed       |
  +---------------------------+------------------+
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config as C
from . import pitch_control

W, H = 1920, 1080
BG = (18, 18, 22)
PANEL = (32, 32, 38)
TEXT = (235, 235, 235)
MUTED = (150, 150, 160)
LINE = (220, 220, 220)
GRASS = (46, 92, 52)
FONT = cv2.FONT_HERSHEY_DUPLEX

BROADCAST_RECT = (24, 24, 1088, 612)        # x, y, w, h
MINIMAP_ORIGIN = (1120, 24)
SCALE = 6.3                                 # px per metre
PAD = 10


# ---------- pitch ----------

def to_px(x, y, scale=SCALE, pad=PAD):
    return int(round(pad + x * scale)), int(round(pad + y * scale))


def draw_pitch(scale=SCALE, pad=PAD) -> np.ndarray:
    w = int(C.PITCH_LENGTH * scale + 2 * pad)
    h = int(C.PITCH_WIDTH * scale + 2 * pad)
    img = np.full((h, w, 3), GRASS, np.uint8)
    # Mowing stripes.
    for i in range(12):
        if i % 2:
            x0, _ = to_px(i * 10, 0, scale, pad)
            x1, _ = to_px((i + 1) * 10, 0, scale, pad)
            img[pad:h - pad, x0:x1] = (52, 100, 58)
    L, Wd = C.PITCH_LENGTH, C.PITCH_WIDTH
    p = lambda x, y: to_px(x, y, scale, pad)  # noqa: E731
    t = 2
    cv2.rectangle(img, p(0, 0), p(L, Wd), LINE, t)
    cv2.line(img, p(L / 2, 0), p(L / 2, Wd), LINE, t)
    cv2.circle(img, p(L / 2, Wd / 2), int(9.15 * scale), LINE, t)
    cv2.circle(img, p(L / 2, Wd / 2), 3, LINE, -1)
    for side in (0, 1):
        x0 = 0 if side == 0 else L
        sgn = 1 if side == 0 else -1
        cv2.rectangle(img, p(x0, (Wd - 41) / 2), p(x0 + sgn * 20.15, (Wd + 41) / 2), LINE, t)
        cv2.rectangle(img, p(x0, (Wd - 18.32) / 2), p(x0 + sgn * 5.5, (Wd + 18.32) / 2), LINE, t)
        cv2.circle(img, p(x0 + sgn * 11, Wd / 2), 3, LINE, -1)
        cv2.rectangle(img, p(x0 - sgn * 1.5, (Wd - 7.32) / 2), p(x0, (Wd + 7.32) / 2), LINE, t)
    return img


def overlay_control(img: np.ndarray, pc: np.ndarray, alpha=0.3, scale=SCALE, pad=PAD) -> np.ndarray:
    """Blend a (nx, ny) team-0 control grid over the pitch in team colours."""
    pw, ph = int(C.PITCH_LENGTH * scale), int(C.PITCH_WIDTH * scale)
    pcu = cv2.resize(pc.T.astype(np.float32), (pw, ph), interpolation=cv2.INTER_CUBIC)
    pcu = np.clip(pcu, 0, 1)[..., None]
    c0 = np.array(C.TEAM_BGR[0], np.float32)
    c1 = np.array(C.TEAM_BGR[1], np.float32)
    color = pcu * c0 + (1 - pcu) * c1
    # Contested cells (near 0.5) stay closer to the grass.
    strength = (np.abs(pcu - 0.5) * 2) ** 0.7 * alpha
    roi = img[pad:pad + ph, pad:pad + pw].astype(np.float32)
    img[pad:pad + ph, pad:pad + pw] = (roi * (1 - strength) + color * strength).astype(np.uint8)
    return img


def draw_formation_lines(img, rows: pd.DataFrame, form: dict | None, team: int, scale=SCALE, pad=PAD):
    """Connect players in the same unit (D, M, F), sorted across the pitch."""
    if not form:
        return
    pos = rows.set_index("track_id")[["x", "y"]]
    color = C.TEAM_BGR[team]
    for unit in ("D", "M", "F"):
        tids = [t for t, ln in zip(form["track_ids"], form["lines"]) if ln == unit and t in pos.index]
        if len(tids) < 2:
            continue
        pts = pos.loc[tids].sort_values("y").to_numpy()
        poly = np.array([to_px(x, y, scale, pad) for x, y in pts], np.int32)
        cv2.polylines(img, [poly], False, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.polylines(img, [poly], False, color, 2, cv2.LINE_AA)


def draw_minimap(base: np.ndarray, rows: pd.DataFrame, pc=None, forms=None,
                 ball_trail=None, scale=SCALE, pad=PAD) -> np.ndarray:
    img = base.copy()
    if pc is not None:
        img = overlay_control(img, pc, scale=scale, pad=pad)
    for team in (0, 1):
        g = rows[(rows["team"] == team) & (rows["role"] == "player")]
        draw_formation_lines(img, g, (forms or {}).get(team), team, scale, pad)
    for _, r in rows.iterrows():
        cx, cy = to_px(r.x, r.y, scale, pad)
        if r.role == "ball":
            continue
        if r.role == "referee":
            col = C.REFEREE_BGR
        else:
            col = C.TEAM_BGR.get(int(r.team), (200, 200, 200))
        rad = 9 if r.role == "goalkeeper" else 8
        cv2.circle(img, (cx, cy), rad + 2, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), rad, col, -1, cv2.LINE_AA)
    if ball_trail is not None and len(ball_trail):
        for i, (x, y) in enumerate(ball_trail):
            a = (i + 1) / len(ball_trail)
            cv2.circle(img, to_px(x, y, scale, pad), max(1, int(4 * a)), (255, 255, 255), -1, cv2.LINE_AA)
        bx, by = ball_trail[-1]
        cv2.circle(img, to_px(bx, by, scale, pad), 7, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(img, to_px(bx, by, scale, pad), 5, (255, 255, 255), -1, cv2.LINE_AA)
    return img


# ---------- panels ----------

def put(img, text, org, size=0.6, color=TEXT, thick=1):
    cv2.putText(img, text, org, FONT, size, color, thick, cv2.LINE_AA)


def panel(img, x, y, w, h, title):
    cv2.rectangle(img, (x, y), (x + w, y + h), PANEL, -1)
    put(img, title.upper(), (x + 20, y + 34), 0.55, MUTED)


def bar(img, x, y, w, h, frac):
    split = int(w * np.clip(frac, 0, 1))
    cv2.rectangle(img, (x, y), (x + split, y + h), C.TEAM_BGR[0], -1)
    cv2.rectangle(img, (x + split, y), (x + w, y + h), C.TEAM_BGR[1], -1)


class Showcase:
    def __init__(self, run_dir: str | Path, team_names=("Blue", "Pink"), title="PITCHVISION"):
        self.run = Path(run_dir)
        self.meta = json.loads((self.run / "meta.json").read_text())
        self.fps = float(self.meta["fps"])
        self.df = pd.read_parquet(self.run / "tracks.parquet")
        self.own = pd.read_parquet(self.run / "possession.parquet").set_index("frame")
        self.events = pd.read_parquet(self.run / "events.parquet")
        self.forms = pd.read_parquet(self.run / "formations.parquet")
        self.names = team_names
        self.title = title
        self.base = draw_pitch()
        self.by_frame = dict(tuple(self.df.groupby("frame")))
        self.ball = self.df[self.df["role"] == "ball"].set_index("frame")[["x", "y"]]
        self._cum_distance()

    def _cum_distance(self):
        p = self.df[self.df["role"] == "player"].sort_values(["track_id", "frame"]).copy()
        step = np.hypot(p.groupby("track_id")["x"].diff(), p.groupby("track_id")["y"].diff())
        consecutive = p.groupby("track_id")["frame"].diff() == 1
        p["step"] = np.where(consecutive & (step * self.fps * 3.6 <= 36), step, 0.0)
        p["cum"] = p.groupby("track_id")["step"].cumsum()
        self.cum = p[["frame", "track_id", "team", "cum"]]

    def formation_at(self, t: float) -> dict[int, dict]:
        out = {}
        for team in (0, 1):
            f = self.forms[(self.forms["team"] == team) & (self.forms["phase"] == "all")]
            if f.empty:
                continue
            cur = f[(f["t0"] <= t) & (t < f["t1"])]
            row = (cur if not cur.empty else f.iloc[[np.argmin(np.abs(f["t0"].to_numpy() - t))]]).iloc[0]
            out[team] = {"label": row["label"], "confidence": float(row["confidence"]),
                         "track_ids": list(row["track_ids"]), "lines": list(row["lines"])}
        return out

    def frame(self, fi: int, broadcast: np.ndarray | None) -> np.ndarray:
        t = fi / self.fps
        canvas = np.full((H, W, 3), BG, np.uint8)

        # Broadcast.
        bx, by, bw, bh = BROADCAST_RECT
        if broadcast is not None:
            canvas[by:by + bh, bx:bx + bw] = cv2.resize(broadcast, (bw, bh))
        else:
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), PANEL, -1)
            put(canvas, "broadcast feed (synthetic run)", (bx + 380, by + bh // 2), 0.8, MUTED)
        put(canvas, self.title, (bx + 18, by + 40), 0.9, (255, 255, 255), 2)
        put(canvas, f"{int(t // 60):02d}:{t % 60:04.1f}", (bx + bw - 130, by + 40), 0.8, (255, 255, 255), 1)

        # Minimap with pitch control and formation lines.
        rows = self.by_frame.get(fi, self.df.iloc[0:0])
        pc = pitch_control.frame_control(self.df, fi, self.fps) if len(rows) else None
        forms = self.formation_at(t)
        trail_frames = [f for f in range(fi - 12, fi + 1) if f in self.ball.index]
        trail = self.ball.loc[trail_frames].to_numpy() if trail_frames else None
        mm = draw_minimap(self.base, rows, pc, forms, trail)
        mx, my = MINIMAP_ORIGIN
        canvas[my:my + mm.shape[0], mx:mx + mm.shape[1]] = mm

        # Stats panel under the broadcast.
        sx, sy, sw, sh = 24, 660, 1088, 396
        panel(canvas, sx, sy, sw, sh, "Live match stats")
        own = self.own.loc[:fi]
        known = own[own["possession_team"] >= 0]["possession_team"]
        p0 = float((known == 0).mean()) if len(known) else 0.5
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
            cv2.circle(canvas, (sx + 30, y - 6), 8, C.TEAM_BGR[int(team)], -1, cv2.LINE_AA)
            put(canvas, f"#{tid}", (sx + 50, y), 0.65)
            w = int((sw - 260) * (d / max(lead.iloc[0], 1)))
            cv2.rectangle(canvas, (sx + 130, y - 14), (sx + 130 + w, y - 2), C.TEAM_BGR[int(team)], -1)
            put(canvas, f"{d:5.0f} m", (sx + sw - 120, y), 0.65)
            y += 34

        # Formations + event feed under the minimap.
        fx, fy, fw, fh = 1120, 509, 776, 547
        panel(canvas, fx, fy, fw, fh, "Shape and events")
        for k, team in enumerate((0, 1)):
            cx = fx + 20 + k * (fw // 2)
            f = forms.get(team)
            put(canvas, self.names[team].upper(), (cx, fy + 78), 0.6, C.TEAM_BGR[team], 1)
            put(canvas, f["label"] if f else "--", (cx, fy + 130), 1.6, TEXT, 2)
            if f:
                put(canvas, f"confidence {f['confidence'] * 100:.0f}%", (cx, fy + 162), 0.5, MUTED)
        put(canvas, "PITCH CONTROL", (fx + 20, fy + 210), 0.55, MUTED)
        if pc is not None:
            c0 = float((pc > 0.5).mean())
            bar(canvas, fx + 20, fy + 222, fw - 40, 12, c0)
            put(canvas, f"{c0 * 100:.0f}% of the pitch", (fx + 20, fy + 258), 0.55, C.TEAM_BGR[0])
            put(canvas, f"{(1 - c0) * 100:.0f}%", (fx + fw - 80, fy + 258), 0.55, C.TEAM_BGR[1])
        put(canvas, "EVENTS", (fx + 20, fy + 306), 0.55, MUTED)
        y = fy + 342
        for _, e in ev.tail(6).iloc[::-1].iterrows():
            ts = f"{int(e.t // 60):02d}:{e.t % 60:04.1f}"
            txt = (f"{ts}  pass  #{e.from_track} > #{e.to_track}" if e.type == "pass"
                   else f"{ts}  ball won from #{e.from_track}")
            col = C.TEAM_BGR.get(int(e.team), TEXT) if e.type == "pass" else C.TEAM_BGR.get(1 - int(e.team), TEXT)
            put(canvas, txt, (fx + 20, y), 0.6, col)
            y += 32
        return canvas

    def render(self, out_path: str | Path, start: int = 0, end: int | None = None,
               preview_every: int = 0) -> Path:
        out_path = Path(out_path)
        n = int(self.meta["n_frames"])
        end = n if end is None else min(end, n)
        cap = None
        ann = self.run / "annotated.mp4"
        if ann.exists():
            cap = cv2.VideoCapture(str(ann))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (W, H))
        for fi in range(start, end):
            bc = None
            if cap is not None:
                ok, bc = cap.read()
                bc = bc if ok else None
            img = self.frame(fi, bc)
            writer.write(img)
            if preview_every and fi % preview_every == 0:
                cv2.imwrite(str(out_path.with_name(f"preview_{fi:05d}.jpg")), img)
        writer.release()
        if cap is not None:
            cap.release()
        _to_h264(out_path)
        return out_path


def _to_h264(path: Path) -> None:
    """Re-encode to H.264 so browsers and Streamlit can play it (needs ffmpeg)."""
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        return
    tmp = path.with_suffix(".h264.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "veryfast", str(tmp)])
    if r.returncode == 0:
        tmp.replace(path)
