"""On-field analysis: draw the tactics onto the broadcast grass itself.

Every overlay is computed in pitch metres and projected into the image
with that frame's camera homography (pitch -> image):

  pitch control   which team gets to each patch of grass first, painted
                  under the players in kit colours
  defensive shape the defending team's back and midfield lines joined at
                  the players' feet, plus its last line (2nd deepest player)
  open gaps       holes wider than GAP_M inside the defending lines, and
                  the space between its defence and midfield
  passing lanes   from the ball carrier to each teammate in range: open
                  (no opponent within LANE_M of the line) or blocked; the
                  most forward open lane is marked as the best option

The homography is read from homography.npz when extract.py saved it, or
recovered exactly from the tracks (each detection's image foot point and
its pitch position are a correspondence).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config as C
from . import formations as F
from .phases import PHASE_ORDER  # noqa: F401  (re-exported for callers)
from .playbook import PHASE_BGR, Playbook, chip
from .render import FONT, put, translucent_box, _to_h264
from . import pitch_control

GAP_M = 10.0        # a hole in a line wider than this is "open"
LINE_GAP_M = 14.0   # defence-to-midfield distance worth flagging
LANE_M = 2.0        # opponent this close to a pass line blocks it
LANE_RANGE_M = 35.0
OPEN = (90, 230, 90)
BLOCKED = (175, 175, 175)  # grey, so it never reads as a team colour
GAP_COLOR = (40, 220, 255)  # amber
UNIT_DEPTH_M = 12.0  # max depth spread for a unit to count as a line
LEVEL_M = 6.0        # neighbours must be this level for the space between them to be a gap
GAP_MAX_M = 25.0     # wider than this is two players far apart, not a gap
MAX_GAPS = 2


def recover_homographies(raw: pd.DataFrame) -> dict[int, np.ndarray]:
    """Pitch -> image homography per frame from (x, y) <-> foot point pairs."""
    r = raw[(raw["role"] != "ball") & raw["x"].notna()]
    out = {}
    for f, g in r.groupby("frame"):
        if len(g) < 4:
            continue
        src = g[["x", "y"]].to_numpy(np.float32)
        dst = np.column_stack([(g["bx1"] + g["bx2"]) / 2, g["by2"]]).astype(np.float32)
        Hm, _ = cv2.findHomography(src, dst, 0)
        if Hm is not None:
            out[int(f)] = Hm
    return out


def seg_point_dist(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Distance from points p (n, 2) to segment a-b."""
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


class Field(Playbook):
    def __init__(self, run_dir, team_names=("Team A", "Team B"), title="PITCHVISION"):
        super().__init__(run_dir, team_names, title)
        hpath = self.run / "homography.npz"
        if hpath.exists():
            z = np.load(hpath)
            self.H = {int(f): m for f, m in zip(z["frames"], z["H"])}
        else:
            self.H = recover_homographies(pd.read_parquet(self.run / "tracks_raw.parquet"))
        self.H_frames = np.array(sorted(self.H))

    def H_at(self, fi: int) -> np.ndarray | None:
        if fi in self.H:
            return self.H[fi]
        if len(self.H_frames) == 0:
            return None
        j = int(self.H_frames[np.argmin(np.abs(self.H_frames - fi))])
        return self.H[j] if abs(j - fi) <= 5 else None

    # --- geometry ---

    @staticmethod
    def proj(Hm, pts) -> np.ndarray:
        pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, Hm).reshape(-1, 2)

    def poly_on_field(self, img, Hm, pts_m, color, alpha=0.35):
        poly = self.proj(Hm, pts_m).astype(np.int32)
        layer = img.copy()
        cv2.fillPoly(layer, [poly], color, cv2.LINE_AA)
        cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, img)
        cv2.polylines(img, [poly], True, color, 2, cv2.LINE_AA)

    def line_on_field(self, img, Hm, a, b, color, thick=3, dashed=False, n=40):
        pts = self.proj(Hm, np.linspace(a, b, n)).astype(np.int32)
        for i in range(len(pts) - 1):
            if dashed and i % 2:
                continue
            cv2.line(img, tuple(pts[i]), tuple(pts[i + 1]), color, thick, cv2.LINE_AA)

    def label_on_field(self, img, Hm, xy, text, color, size=0.6, dy=0):
        u, v = self.proj(Hm, [xy])[0].astype(int)
        v += dy
        (tw, th), _ = cv2.getTextSize(text, FONT, size, 1)
        # Nudge down until it clears labels already drawn this frame.
        placed = getattr(self, "_placed", [])
        for _ in range(6):
            r = (u - tw // 2 - 8, v - th - 10, u + tw // 2 + 8, v + 6)
            if not any(r[0] < q[2] and q[0] < r[2] and r[1] < q[3] and q[1] < r[3] for q in placed):
                break
            v += th + 20
        placed.append((u - tw // 2 - 8, v - th - 10, u + tw // 2 + 8, v + 6))
        self._placed = placed
        translucent_box(img, u - tw // 2 - 8, v - th - 10, u + tw // 2 + 8, v + 6, 0.7)
        put(img, text, (u - tw // 2, v), size, color, 1)

    # --- layers ---

    def paint_control(self, img, Hm, fi, boxes):
        pc = pitch_control.frame_control(self.df, fi, self.fps, nx=int(C.PITCH_LENGTH), ny=int(C.PITCH_WIDTH))  # 1 m cells
        c0 = np.array(C.TEAM_BGR[0], np.float32)
        c1 = np.array(C.TEAM_BGR[1], np.float32)
        p = pc.T[..., None].astype(np.float32)  # (width, length, 1)
        color = (p * c0 + (1 - p) * c1).astype(np.uint8)
        alpha = ((np.abs(p - 0.5) * 2) ** 0.8 * 0.32).astype(np.float32)
        # Grid cell (i, j) covers pitch metres [i, i+1) x [j, j+1): sample at centres.
        S = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]], np.float64)
        M = Hm @ S
        h, w = img.shape[:2]
        col_w = cv2.warpPerspective(color, M, (w, h), flags=cv2.INTER_LINEAR)
        a_w = cv2.warpPerspective(alpha, M, (w, h), flags=cv2.INTER_LINEAR)
        if boxes is not None:  # keep players' bodies untinted
            for r in boxes.itertuples():
                cv2.rectangle(a_w, (int(r.bx1), int(r.by1)), (int(r.bx2), int(r.by2) - 4), 0, -1)
        a_w = cv2.GaussianBlur(a_w, (0, 0), 1.5)[..., None]
        img[:] = (img * (1 - a_w) + col_w * a_w).astype(np.uint8)
        return pc

    def defending_shape(self, img, Hm, fi, team, direction):
        rows = self.by_frame.get(fi)
        if rows is None:
            return
        g = rows[(rows["team"] == team) & (rows["role"] == "player")]
        if len(g) < 6:
            return
        xy = g[["x", "y"]].to_numpy()
        label = self.labels_at(fi / self.fps).get(team, (None,))[0]
        if not label:
            return
        tf = F.to_team_frame(xy, direction)
        keep = F.trim(tf)
        idx = [int(np.argmin(np.linalg.norm(tf - k, axis=1))) for k in keep]
        xy = xy[idx]
        units = F.assign(F.to_team_frame(xy, direction), label)
        kit = C.TEAM_BGR[team]
        lines = {}
        for unit in ("D", "M"):
            sel = xy[[u == unit for u in units]]
            if len(sel) < 2:
                continue
            # A unit only reads as a line when its players are roughly level.
            if np.ptp(sel[:, 0]) > UNIT_DEPTH_M:
                continue
            lines[unit] = sel[np.argsort(sel[:, 1])]
        if "D" in lines:
            sel = lines["D"]
            gaps = []
            for a, b in zip(sel[:-1], sel[1:]):
                gap = float(np.linalg.norm(b - a))
                if GAP_M < gap < GAP_MAX_M and abs(a[0] - b[0]) < LEVEL_M:
                    gaps.append((gap, a, b))
                else:
                    self.line_on_field(img, Hm, a, b, kit, 3)
            gaps.sort(key=lambda g: -g[0])
            for k, (gap, a, b) in enumerate(gaps):
                if k >= MAX_GAPS:
                    self.line_on_field(img, Hm, a, b, kit, 3)
                    continue
                # Open channel between two defenders, 4 m deep either side.
                n = np.array([1.0, 0.0])
                quad = [a - 4 * n, b - 4 * n, b + 4 * n, a + 4 * n]
                self.poly_on_field(img, Hm, quad, GAP_COLOR, 0.28)
                self.label_on_field(img, Hm, (a + b) / 2, f"GAP {gap:.0f} m", GAP_COLOR, 0.55)
        if "M" in lines:
            for a, b in zip(lines["M"][:-1], lines["M"][1:]):
                self.line_on_field(img, Hm, a, b, kit, 2)
        # Last line: 2nd deepest outfielder, across the pitch.
        depth = xy[:, 0] if direction > 0 else C.PITCH_LENGTH - xy[:, 0]
        if len(depth) >= 2:
            lx = float(np.sort(xy[:, 0])[1] if direction > 0 else np.sort(xy[:, 0])[-2])
            self.line_on_field(img, Hm, (lx, 0.5), (lx, C.PITCH_WIDTH - 0.5), (255, 255, 255), 2, dashed=True)
            self.label_on_field(img, Hm, (lx, 3.5), f"LAST LINE {float(np.sort(depth)[1]):.0f} m", (255, 255, 255), 0.5)
        # Space between defence and midfield.
        if "D" in lines and "M" in lines:
            dd, md = lines["D"][:, 0].mean(), lines["M"][:, 0].mean()
            if abs(md - dd) > LINE_GAP_M:
                y0 = max(lines["D"][:, 1].min(), lines["M"][:, 1].min())
                y1 = min(lines["D"][:, 1].max(), lines["M"][:, 1].max())
                if y1 - y0 > 6:
                    lo, hi = sorted((dd, md))
                    quad = [(lo + 2, y0), (hi - 2, y0), (hi - 2, y1), (lo + 2, y1)]
                    self.poly_on_field(img, Hm, quad, GAP_COLOR, 0.16)
                    self.label_on_field(img, Hm, ((lo + hi) / 2, (y0 + y1) / 2),
                                        f"SPACE BETWEEN LINES {hi - lo:.0f} m", GAP_COLOR, 0.55)

    def passing_lanes(self, img, Hm, fi):
        if fi not in self.own.index:
            return
        recent = self.own.loc[max(0, fi - int(self.fps)):fi]
        held = recent[recent["owner_track"] >= 0]
        if held.empty:
            return
        carrier = int(held["owner_track"].iloc[-1])
        rows = self.by_frame.get(fi)
        if rows is None or carrier not in set(rows["track_id"]):
            return
        me = rows[rows["track_id"] == carrier].iloc[0]
        team = int(me["team"])
        a = np.array([me["x"], me["y"]])
        mates = rows[(rows["team"] == team) & rows["role"].isin(["player", "goalkeeper"]) &
                     (rows["track_id"] != carrier)]
        opp = rows[(rows["team"] == 1 - team) & rows["role"].isin(["player", "goalkeeper"])][["x", "y"]].to_numpy()
        direction = self.directions.get(team, 1)
        best, best_gain, best_id = None, -1e9, None
        lanes = []
        for r in mates.itertuples():
            b = np.array([r.x, r.y])
            if np.linalg.norm(b - a) > LANE_RANGE_M:
                continue
            blocked = len(opp) and seg_point_dist(a, b, opp).min() < LANE_M
            lanes.append((b, bool(blocked)))
            gain = (b[0] - a[0]) * direction
            if not blocked and gain > best_gain:
                best, best_gain, best_id = b, gain, int(r.track_id)
        for b, blocked in lanes:
            if blocked:
                self.line_on_field(img, Hm, a, b, BLOCKED, 2, dashed=True)
        for b, blocked in lanes:
            if not blocked:
                strong = best is not None and np.allclose(b, best)
                self.line_on_field(img, Hm, a, b, OPEN, 5 if strong else 2)
                tip = self.proj(Hm, [b - (b - a) / max(np.linalg.norm(b - a), 1e-6) * 1.2])[0].astype(int)
                cv2.circle(img, tuple(tip), 6 if strong else 4, OPEN, -1, cv2.LINE_AA)
        if best is not None and best_gain > 0:
            boxes = self.boxes_by_frame.get(fi)
            dy = -40
            if boxes is not None:
                bb = boxes[boxes["track_id"] == best_id]
                if len(bb):
                    dy = -int(bb["by2"].iloc[0] - bb["by1"].iloc[0]) - 30
            self.label_on_field(img, Hm, best, "BEST OPTION", OPEN, 0.55, dy=dy)

    # --- frame ---

    def frame_field(self, fi: int, bc: np.ndarray) -> np.ndarray:
        img = bc.copy()
        self._placed = []
        Hm = self.H_at(fi)
        boxes = self.boxes_by_frame.get(fi)
        poss = int(self.own.loc[fi, "possession_team"]) if fi in self.own.index else -1
        if Hm is not None:
            self.paint_control(img, Hm, fi, boxes)
            if poss in (0, 1):
                defend = 1 - poss
                self.defending_shape(img, Hm, fi, defend, self.directions.get(defend, 1))
                self.passing_lanes(img, Hm, fi)
        img = self.overlay_players(img, fi, motion=False)

        # HUD, top right. Broadcast sample clips mask the scoreboard with a black
        # box at x 1200-1849, y 66-149, so the panel sits over it.
        h, w = img.shape[:2]
        u = w / 1920.0
        x0, y0, x1, y1 = int(1180 * u), int(40 * u), int(1900 * u), int(176 * u)
        translucent_box(img, x0, y0, x1, y1, 0.9)
        put(img, self.title, (x0 + int(18 * u), y0 + int(34 * u)), 0.7 * u, (255, 255, 255), 2)
        labels = self.labels_at(fi / self.fps)
        p0 = self.possession_upto(fi)
        for k, team in enumerate((0, 1)):
            y = y0 + int((74 + k * 40) * u)
            lab = labels.get(team, ("--",))[0]
            put(img, f"{self.names[team]}  {lab}", (x0 + int(18 * u), y), 0.62 * u, C.TEAM_BGR[team], 2)
            ph = self.phase_at(fi, team)
            if ph is not None:
                chip(img, ph["phase"], x0 + int(270 * u), y, PHASE_BGR.get(ph["phase"], (200, 200, 200)), 0.48 * u)
            if p0 is not None:
                share = p0 if team == 0 else 1 - p0
                put(img, f"{share * 100:.0f}% ball", (x1 - int(150 * u), y), 0.6 * u, (255, 255, 255), 1)

        # Legend.
        lx, ly = int(20 * u), int(h - 120 * u)
        translucent_box(img, lx, ly, lx + int(620 * u), int(h - 20 * u))
        items = [(OPEN, "open pass"), (BLOCKED, "blocked pass"), (GAP_COLOR, "gap in the line"),
                 ((255, 255, 255), "last line")]
        for i, (col, txt) in enumerate(items):
            cx = lx + int((20 + (i % 2) * 300) * u)
            cy = ly + int((36 + (i // 2) * 40) * u)
            cv2.line(img, (cx, cy - 6), (cx + int(36 * u), cy - 6), col, 4, cv2.LINE_AA)
            put(img, txt, (cx + int(48 * u), cy), 0.55 * u, (255, 255, 255))
        return img

    def render(self, out_path, start: int = 0, end: int | None = None, style: str = "field") -> Path:
        if style != "field":
            return super().render(out_path, start, end, style)
        out_path = Path(out_path)
        n = int(self.meta["n_frames"])
        end = n if end is None else min(end, n)
        src = self._video_path()
        if src is None:
            raise FileNotFoundError("field style needs the source video (meta.json 'video')")
        cap = cv2.VideoCapture(str(src))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        writer = None
        for fi in range(start, end):
            ok, bc = cap.read()
            if not ok:
                break
            img = self.frame_field(fi, bc)
            if writer is None:
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
                                         (img.shape[1], img.shape[0]))
            writer.write(img)
        if writer is not None:
            writer.release()
        cap.release()
        _to_h264(out_path)
        return out_path
