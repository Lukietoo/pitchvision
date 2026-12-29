"""Playbook view: broadcast + one formation card per team + phase timeline.

  +----------------------------------------+--------------+
  |                                        | Team A card  |
  |  broadcast with player overlays        |  shape vs    |
  |  1424 x 801                            |  textbook,   |
  |                                        |  phase, block|
  +----------------------------------------+--------------+
  |  phase timeline (both teams) + playhead| Team B card  |
  +----------------------------------------+--------------+
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config as C
from . import formations as F
from .phases import PHASE_ORDER, UNKNOWN_PHASE
from .render import (BG, FONT, LINE, MUTED, PANEL, TEXT, Showcase, _to_h264, draw_pitch, put,
                     to_px)

W, H = 1920, 1080
BROADCAST = (16, 16, 1424, 801)       # x, y, w, h
CARD_X, CARD_W, CARD_H = 1456, 448, 516
STRIP = (16, 833, 1424, 231)
MINI_SCALE, MINI_PAD = 3.55, 6

# BGR. Warm = with the ball, cool = without it.
PHASE_BGR = {
    "build-up": (180, 200, 90),     # teal
    "progression": (90, 200, 110),  # green
    "final third": (60, 210, 230),  # yellow
    "high press": (70, 70, 235),    # red
    "mid block": (60, 150, 245),    # orange
    "low block": (200, 110, 150),   # violet
    "unknown": (160, 160, 160),    # missing possession evidence
}


def _text_size(text, size, thick=1):
    return cv2.getTextSize(text, FONT, size, thick)[0]


def chip(img, text, x, y, color, size=0.55):
    tw, th = _text_size(text.upper(), size)
    cv2.rectangle(img, (x, y - th - 10), (x + tw + 20, y + 8), color, -1)
    put(img, text.upper(), (x + 10, y), size, (20, 20, 20), 1)
    return x + tw + 20


class Playbook(Showcase):
    def __init__(self, run_dir, team_names=("Team A", "Team B"), title="PITCHVISION  |  PLAYBOOK"):
        super().__init__(run_dir, team_names, title)
        ppath = self.run / "phases.parquet"
        self.phases = pd.read_parquet(ppath) if ppath.exists() else pd.DataFrame()
        self.mini_base = draw_pitch(MINI_SCALE, MINI_PAD)

    # --- data at a frame ---

    def phase_at(self, fi: int, team: int):
        if self.phases.empty:
            return None
        p = self.phases[self.phases["team"] == team]
        if p.empty:
            return None
        i = int(np.argmin(np.abs(p["frame"].to_numpy() - fi)))
        row = p.iloc[i]
        if abs(int(row["frame"]) - fi) > self.fps * 1.5:
            return None
        # Nearest phase samples may sit on the opposite side of a gap or
        # turnover. Never display them as the current phase when the exact
        # frame lacks matching possession evidence.
        pos = int(self.own.loc[fi, "possession_team"]) if fi in self.own.index else -1
        if pos < 0 or pd.isna(row["in_possession"]) or bool(row["in_possession"]) != (pos == team):
            row = row.copy()
            row["in_possession"], row["phase"] = pd.NA, UNKNOWN_PHASE
        return row

    def team_points(self, fi: int, team: int) -> np.ndarray:
        rows = self.by_frame.get(fi)
        if rows is None:
            return np.zeros((0, 2))
        g = rows[(rows["team"] == team) & (rows["role"] == "player")]
        xy = g[["x", "y"]].to_numpy()
        if self.directions.get(team, 1) < 0:  # rotate so every card attacks to the right
            xy = np.column_stack([C.PITCH_LENGTH - xy[:, 0], C.PITCH_WIDTH - xy[:, 1]])
        return F.trim(xy)

    # --- drawing ---

    def card(self, fi: int, team: int) -> np.ndarray:
        img = np.full((CARD_H, CARD_W, 3), PANEL, np.uint8)
        kit = C.TEAM_BGR[team]
        cv2.rectangle(img, (0, 0), (CARD_W, 6), kit, -1)
        put(img, self.names[team].upper(), (16, 40), 0.65, kit, 2)
        lab = self.labels_at(fi / self.fps).get(team)
        label = lab[0] if lab else None
        put(img, label or "--", (16, 96), 1.5, TEXT, 2)
        ph = self.phase_at(fi, team)
        if ph is not None:
            tag = ("POSSESSION UNKNOWN" if pd.isna(ph["in_possession"])
                   else "IN POSSESSION" if ph["in_possession"] else "OUT OF POSSESSION")
            put(img, tag, (220, 62), 0.45, MUTED)
            chip(img, ph["phase"], 220, 96, PHASE_BGR.get(ph["phase"], LINE))

        # Mini pitch: textbook shape (hollow) vs live shape (filled).
        mini = self.mini_base.copy()
        pts = self.team_points(fi, team)
        if label and len(pts) >= 6:
            tpl, roles, pairs = F.align_template(pts, label)
            for i, j in pairs:  # deviation from the textbook spot
                cv2.line(mini, to_px(*pts[i], MINI_SCALE, MINI_PAD), to_px(*tpl[j], MINI_SCALE, MINI_PAD),
                         (200, 200, 200), 1, cv2.LINE_AA)
            for j, (x, y) in enumerate(tpl):
                c = to_px(x, y, MINI_SCALE, MINI_PAD)
                cv2.circle(mini, c, 8, (235, 235, 235), 1, cv2.LINE_AA)
            units = F.assign(pts, label)
            for unit in ("D", "M", "F"):
                sel = pts[[u == unit for u in units]]
                if len(sel) >= 2:
                    sel = sel[np.argsort(sel[:, 1])]
                    poly = np.array([to_px(x, y, MINI_SCALE, MINI_PAD) for x, y in sel], np.int32)
                    cv2.polylines(mini, [poly], False, kit, 2, cv2.LINE_AA)
        for x, y in pts:
            c = to_px(x, y, MINI_SCALE, MINI_PAD)
            cv2.circle(mini, c, 7, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(mini, c, 5, kit, -1, cv2.LINE_AA)
        # Attack direction arrow.
        cv2.arrowedLine(mini, (mini.shape[1] - 70, 16), (mini.shape[1] - 18, 16), (255, 255, 255), 2,
                        cv2.LINE_AA, tipLength=0.35)
        my = 112
        img[my:my + mini.shape[0], 0:mini.shape[1]] = mini[:, :CARD_W]
        ly = my + mini.shape[0] + 22
        cv2.circle(img, (22, ly - 5), 6, (235, 235, 235), 1, cv2.LINE_AA)
        put(img, "textbook spot", (34, ly), 0.45, MUTED)
        cv2.circle(img, (160, ly - 5), 5, kit, -1, cv2.LINE_AA)
        put(img, "live position", (172, ly), 0.45, MUTED)

        # Block metrics.
        y = ly + 34
        if ph is not None:
            metrics = [("Defensive line", ph["line_height_m"], 60), ("Team length", ph["length_m"], 60),
                       ("Team width", ph["width_m"], 70), ("Avg spacing", ph["compactness_m"], 25)]
            for name, v, vmax in metrics:
                put(img, name, (16, y), 0.5, MUTED)
                put(img, f"{v:4.0f} m", (CARD_W - 86, y), 0.55, TEXT)
                x0, x1 = 170, CARD_W - 100
                cv2.rectangle(img, (x0, y - 10), (x1, y - 2), (60, 60, 68), -1)
                cv2.rectangle(img, (x0, y - 10), (x0 + int((x1 - x0) * min(v / vmax, 1)), y - 2), kit, -1)
                y += 27
        else:
            put(img, "not enough players in view", (16, y), 0.5, MUTED)
        return img

    def timeline(self, fi: int) -> np.ndarray:
        x, y, w, h = STRIP
        img = np.full((h, w, 3), PANEL, np.uint8)
        put(img, "PHASE OF PLAY", (20, 34), 0.55, MUTED)
        n = int(self.meta["n_frames"])
        lx0, lx1 = 150, w - 20
        X = lambda f: int(lx0 + (lx1 - lx0) * f / max(n - 1, 1))  # noqa: E731
        for k, team in enumerate((0, 1)):
            ly = 64 + k * 54
            put(img, self.names[team], (20, ly + 24), 0.55, C.TEAM_BGR[team], 1)
            cv2.rectangle(img, (lx0, ly), (lx1, ly + 34), (50, 50, 58), -1)
            p = self.phases[self.phases["team"] == team] if not self.phases.empty else self.phases
            if p is not None and not p.empty:
                frames = p["frame"].to_numpy()
                for i, (f0, phase) in enumerate(zip(frames, p["phase"])):
                    f1 = frames[i + 1] if i + 1 < len(frames) else f0 + 5
                    if f1 - f0 > self.fps:  # gap: team not in view
                        f1 = f0 + 5
                    cv2.rectangle(img, (X(f0), ly), (X(f1), ly + 34), PHASE_BGR.get(phase, LINE), -1)
        # Playhead.
        cv2.line(img, (X(fi), 56), (X(fi), 64 + 54 + 42), (255, 255, 255), 2)
        # Legend.
        lx = 150
        for phase in PHASE_ORDER:
            cv2.rectangle(img, (lx, 190), (lx + 16, 206), PHASE_BGR[phase], -1)
            put(img, phase, (lx + 24, 204), 0.5, TEXT)
            lx += 34 + _text_size(phase, 0.5)[0] + 24
        t = fi / self.fps
        put(img, f"{int(t // 60):02d}:{t % 60:04.1f}", (w - 110, 34), 0.6, TEXT)
        return img

    def frame_playbook(self, fi: int, bc: np.ndarray) -> np.ndarray:
        canvas = np.full((H, W, 3), BG, np.uint8)
        bx, by, bw, bh = BROADCAST
        ov = self.overlay_players(bc.copy(), fi)
        canvas[by:by + bh, bx:bx + bw] = cv2.resize(ov, (bw, bh), interpolation=cv2.INTER_AREA)
        put(canvas, self.title, (bx + 20, by + 44), 0.85, (255, 255, 255), 2)
        p0 = self.possession_upto(fi)
        if p0 is not None:
            txt = f"Ball control  {self.names[0]} {p0 * 100:.0f}%  |  {self.names[1]} {(1 - p0) * 100:.0f}%"
            tw, _ = _text_size(txt, 0.6)
            put(canvas, txt, (bx + bw - tw - 24, by + 44), 0.6, (255, 255, 255), 1)
        for k, team in enumerate((0, 1)):
            cy = 16 + k * (CARD_H + 16)
            canvas[cy:cy + CARD_H, CARD_X:CARD_X + CARD_W] = self.card(fi, team)
        x, y, w, h = STRIP
        canvas[y:y + h, x:x + w] = self.timeline(fi)
        return canvas

    def render(self, out_path, start: int = 0, end: int | None = None, style: str = "playbook") -> Path:
        if style != "playbook":
            return super().render(out_path, start, end, style)
        out_path = Path(out_path)
        n = int(self.meta["n_frames"])
        end = n if end is None else min(end, n)
        src = self._video_path()
        if src is None:
            raise FileNotFoundError("playbook style needs the source video (meta.json 'video')")
        cap = cv2.VideoCapture(str(src))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (W, H))
        for fi in range(start, end):
            ok, bc = cap.read()
            if not ok:
                break
            writer.write(self.frame_playbook(fi, bc))
        writer.release()
        cap.release()
        _to_h264(out_path)
        return out_path
