"""Map the pitch by lining up a TV camera with the painted lines.

The keypoint model in extract.py is often metres off on stadiums it was not
trained on. This stage uses its homography only as a first guess and looks for
the camera (pan, tilt, roll, zoom, position) that explains the picture best:

  - every painted line in the image should lie on a pitch marking, and every
    visible marking should have paint under it
  - players should come out about 1.77 m tall
  - the camera stands beside the near touchline and does not move in a clip

It needs the video and the person boxes, not a GPU.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from . import config as C

L, W = C.PITCH_LENGTH, C.PITCH_WIDTH
WORK_W = 960          # paint is searched at this image width
PERSON_M = 1.77
# Camera parameters: log(focal / image width), pan, tilt, roll (radians),
# then position in pitch metres: along the touchline, across, and height.
MEAN = np.array([0.5, 0.0, 0.2, 0.0, L / 2, W + 20.0, 12.0])
SPREAD = np.array([0.35, 0.5, 0.07, 0.015, 3.0, 8.0, 3.5])
# Big stadiums put the camera further back and higher, so those are tried as well.
FAR_MEAN = np.r_[MEAN[:5], W + 40.0, 18.0]
FAR_SPREAD = np.r_[SPREAD[:5], 14.0, 5.0]
FIXED = np.array([0.005, 0.5, 1.0, 0.5])
LOOSE = np.array([0.008, 1.5, 4.0, 1.5])  # allowed drift of roll and position in a clip
MAX_MISS = 0.9        # metres: frames whose lines are further off than this get no positions


# --- pitch markings -------------------------------------------------------

def _markings(step: float = 0.5) -> list[np.ndarray]:
    def seg(a, b):
        a, b = np.array(a, float), np.array(b, float)
        return np.linspace(a, b, int(np.hypot(*(b - a)) / step) + 2)

    def arc(cx, r, a0, a1):
        t = np.radians(np.arange(a0, a1 + 1e-6, np.degrees(step / r)))
        return np.column_stack([cx + r * np.cos(t), W / 2 + r * np.sin(t)])

    out = [seg((0, 0), (L, 0)), seg((0, W), (L, W)), seg((0, 0), (0, W)), seg((L, 0), (L, W)),
           seg((L / 2, 0), (L / 2, W)), arc(L / 2, 9.15, 0, 360)]
    reach = np.degrees(np.arccos((C.PENALTY_BOX_LENGTH - 11) / 9.15))
    for x0, sgn in ((0.0, 1), (L, -1)):
        for depth, width in ((C.PENALTY_BOX_LENGTH, C.PENALTY_BOX_WIDTH), (5.5, 18.32)):
            a, b, x1 = (W - width) / 2, (W + width) / 2, x0 + sgn * depth
            out += [seg((x0, a), (x1, a)), seg((x1, a), (x1, b)), seg((x0, b), (x1, b))]
        turn = 0 if sgn > 0 else 180
        out.append(arc(x0 + sgn * 11, 9.15, turn - reach, turn + reach))
    return out


MARKINGS = np.concatenate(_markings())
_P3 = np.column_stack([MARKINGS[::2], np.zeros(len(MARKINGS[::2]))])
_CELL, _PAD = 0.1, 10.0


def _distance_field() -> np.ndarray:
    img = np.full((int((W + 2 * _PAD) / _CELL), int((L + 2 * _PAD) / _CELL)), 255, np.uint8)
    for line in _markings():
        cv2.polylines(img, [((line + _PAD) / _CELL).round().astype(np.int32)], False, 0, 1)
    return (cv2.distanceTransform(img, cv2.DIST_L2, 5) * _CELL).astype(np.float32)


_FIELD = _distance_field()


def _sample_field(field: np.ndarray, xy: np.ndarray, outside: float) -> np.ndarray:
    """Bilinear samples for refinement, without quantizing coordinates or distances.

    The least-squares solver probes tiny camera changes. OpenCV 4 remap rounds
    interpolation weights to 1/32 of a pixel; uint8 outputs also round distances,
    which can give the solver a zero derivative on a sloping distance field.
    """
    return map_coordinates(field, (xy[:, 1], xy[:, 0]), order=1, mode="grid-constant",
                           cval=outside, prefilter=False, output=np.float64)


def distance_to_marking(xy: np.ndarray) -> np.ndarray:
    """Metres from pitch positions to the nearest painted marking."""
    q = (np.asarray(xy) + _PAD) / _CELL
    return _sample_field(_FIELD, q, 12.0)


def paint_mask(frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """White lines on grass, at WORK_W pixels wide, with people removed."""
    scale = WORK_W / frame.shape[1]
    s = cv2.resize(frame, (WORK_W, round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    h, w = s.shape[:2]
    hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (28, 40, 30), (95, 255, 255))

    def disc(n):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))

    # The pitch is the biggest green area.
    area = cv2.morphologyEx(cv2.morphologyEx(green, cv2.MORPH_CLOSE, disc(15)), cv2.MORPH_OPEN, disc(31))
    n, lab, st, _ = cv2.connectedComponentsWithStats(area)
    if n < 2:
        return np.zeros((h, w), np.uint8)
    pitch = np.zeros((h, w), np.uint8)
    biggest = (lab == 1 + st[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)
    cv2.fillConvexPoly(pitch, cv2.convexHull(cv2.findNonZero(biggest)), 255)
    pitch = cv2.erode(pitch, disc(5))

    tophat = cv2.morphologyEx(s.min(axis=2), cv2.MORPH_TOPHAT, disc(13))
    white = (tophat > 18) & (pitch > 0) & (hsv[..., 1] < 130)
    # Paint has grass on both sides; ad boards, kits and goal nets do not.
    pad = 14
    grass = np.pad(cv2.erode(green, np.ones((2, 2), np.uint8)) > 0, pad)
    both = np.zeros((h, w), bool)
    for r in (4, 7, 11):
        for dx, dy in ((0, 1), (1, 0), (.7, .7), (.7, -.7)):
            x, y = round(dx * r), round(dy * r)
            both |= (grass[pad + y:pad + y + h, pad + x:pad + x + w]
                     & grass[pad - y:pad - y + h, pad - x:pad - x + w])
    mask = (white & both).astype(np.uint8) * 255
    for x1, y1, x2, y2 in np.asarray(boxes, float).reshape(-1, 4) * scale:
        cv2.rectangle(mask, (int(x1 - 4), int(y1 - 4)), (int(x2 + 4), int(y2 + 4)), 0, -1)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = (st[:, 2:4].max(axis=1) > 16) & (st[:, cv2.CC_STAT_AREA] > 18)
    keep[0] = False
    return keep[lab].astype(np.uint8) * 255


# --- camera ---------------------------------------------------------------

def projection(q: np.ndarray, w: int, h: int) -> np.ndarray:
    """3 x 4 matrix from pitch metres (x, y, height) to image pixels."""
    f = np.exp(q[0]) * w
    pan, tilt, roll = q[1:4]
    # y grows toward the camera, so these axes are left-handed.
    forward = np.array([np.sin(pan) * np.cos(tilt), -np.cos(pan) * np.cos(tilt), -np.sin(tilt)])
    right = np.array([np.cos(pan), np.sin(pan), 0.0])
    down = -np.cross(forward, right)
    R = np.stack([np.cos(roll) * right + np.sin(roll) * down,
                  -np.sin(roll) * right + np.cos(roll) * down, forward])
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    return K @ np.column_stack([R, -R @ q[4:7]])


def _projections(Q: np.ndarray, w: int, h: int) -> np.ndarray:
    """`projection` for many cameras at once: (n, 7) -> (n, 3, 4)."""
    f = np.exp(Q[:, 0]) * w
    (sp, st, sr), (cp, ct, cr) = np.sin(Q[:, 1:4]).T, np.cos(Q[:, 1:4]).T
    zero = np.zeros(len(Q))
    forward = np.stack([sp * ct, -cp * ct, -st], 1)
    right = np.stack([cp, sp, zero], 1)
    down = -np.cross(forward, right)
    x = cr[:, None] * right + sr[:, None] * down
    y = -sr[:, None] * right + cr[:, None] * down
    R = np.stack([f[:, None] * x + w / 2 * forward, f[:, None] * y + h / 2 * forward, forward], 1)
    return np.concatenate([R, -np.einsum("nij,nj->ni", R, Q[:, 4:])[:, :, None]], 2)


def ground(P: np.ndarray) -> np.ndarray:
    """Pitch -> image homography of a projection matrix."""
    return P[:, [0, 1, 3]]


def _to_image(P, xyz):
    u = xyz @ P[:, :3].T + P[:, 3]
    z = u[:, 2]
    return u[:, :2] / np.maximum(z, 0.5)[:, None], z > 0.5


def _to_pitch(P, uv, lo=-50.0, hi=160.0):
    try:
        H = np.linalg.inv(ground(P))
    except np.linalg.LinAlgError:
        return np.zeros((len(uv), 2))
    u = uv @ H[:, :2].T + H[:, 2]
    with np.errstate(all="ignore"):
        return np.clip(np.nan_to_num(u[:, :2] / u[:, 2:]), lo, hi)


def from_homography(H: np.ndarray, w: int, h: int) -> np.ndarray | None:
    """Closest plausible camera to an image -> pitch homography."""
    gx, gy = np.meshgrid(np.linspace(0.05, 0.95, 7) * w, np.linspace(0.35, 0.95, 5) * h)
    uv = np.column_stack([gx.ravel(), gy.ravel()])
    xy = cv2.perspectiveTransform(uv[:, None].astype(np.float64), np.asarray(H, np.float64))[:, 0]
    ok = np.isfinite(xy).all(axis=1) & (xy > [-10, -10]).all(axis=1) & (xy < [L + 10, W + 10]).all(axis=1)
    if ok.sum() < 6:
        return None
    pts, uv = np.column_stack([xy[ok], np.zeros(ok.sum())]), uv[ok] / w

    def residuals(q):
        e = (_to_image(projection(q, w, h), pts)[0] / w - uv) * 100
        return np.concatenate([np.clip(e, -300, 300).ravel(), (q - MEAN) / SPREAD])

    fits = []
    for zoom in (0.2, 0.9):
        for pan in (-0.5, 0.0, 0.5):
            q0 = MEAN.copy()
            q0[:2] = zoom, pan
            fits.append(least_squares(residuals, q0, loss="cauchy", x_scale=SPREAD, max_nfev=40))
    return min(fits, key=lambda f: f.cost).x


class FrameFit:
    """How well a camera explains one frame, and the search for the best one."""

    def __init__(self, frame, boxes, mean=MEAN, spread=SPREAD, seed=0):
        self.h, self.w = frame.shape[:2]
        self.mean, self.spread = mean, spread
        self.rng = np.random.default_rng(seed)
        self.unit = self.w / 1920  # thresholds below are in 1080p pixels
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        mask = paint_mask(frame, boxes)
        self.scale = self.w / WORK_W
        self.dt = (np.minimum(cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5), 100) * 2).astype(np.uint8)
        ys, xs = np.nonzero(mask)
        pick = self.rng.permutation(len(ys))[:500]
        self.paint = np.column_stack([xs[pick], ys[pick]]) * self.scale
        whole = boxes[boxes[:, 3] < self.h - 5]  # feet in view
        self.feet = np.column_stack([(whole[:, 0] + whole[:, 2]) / 2, whole[:, 3]])
        self.log_h = np.log(np.maximum(whole[:, 3] - whole[:, 1], 1))

    def errors(self, q):
        """Marking-to-paint and paint-to-marking distance (1080p px), log height error."""
        P = projection(q, self.w, self.h)
        uv, front = _to_image(P, _P3)
        seen = front & (uv >= 0).all(axis=1) & (uv < [self.w - 2, self.h - 2]).all(axis=1)
        marking = np.full(len(_P3), np.nan)
        if seen.any():
            marking[seen] = _sample_field(self.dt, uv[seen] / self.scale, 200.0)
        paint = np.zeros(0)
        if len(self.paint):
            d = 2.0 * self.unit
            a, bx, by = (_to_pitch(P, self.paint + o, -9, L + 9) for o in ([0, 0], [d, 0], [0, d]))
            bx, by = bx - a, by - a
            m_per_px = np.sqrt(np.abs(bx[:, 0] * by[:, 1] - bx[:, 1] * by[:, 0])) / 2
            paint = np.minimum(distance_to_marking(a) * np.minimum(1 / np.maximum(m_per_px, 1e-3), 80), 200)
        height = np.zeros(0)
        if len(self.feet):
            xy = _to_pitch(P, self.feet)
            top = _to_image(P, np.column_stack([xy, np.full(len(xy), PERSON_M)]))[0][:, 1]
            foot = _to_image(P, np.column_stack([xy, np.zeros(len(xy))]))[0][:, 1]
            height = np.log(np.maximum(foot - top, 1)) - self.log_h
        return marking, paint, height

    def score(self, q, reach=20.0) -> float:
        """0 is a perfect fit. Each kind of error is cut off, so outliers cost a fixed amount."""
        marking, paint, height = self.errors(q)
        seen = marking[~np.isnan(marking)]
        a = np.minimum(seen, reach).mean() / reach if len(seen) > 10 else 1.0
        b = np.minimum(paint, reach).mean() / reach if len(paint) else 1.0
        c = np.minimum(np.abs(height) / 0.3, 1).mean() if len(height) else 0.5
        prior = np.minimum(((q - self.mean) / self.spread) ** 2, 25).sum()
        return float(0.8 * a + b + 0.5 * c + 0.02 * prior)

    def miss(self, q, reach=2.0) -> float:
        """Typical distance in metres between the markings and the paint, at most `reach`.

        This decides if a frame can be trusted, so it takes the worse of two checks:
        visible markings need paint nearby, and paint on the pitch needs a marking
        nearby. The second catches a camera zoomed in on a single line. Paint that
        lands off the pitch is left out, because dugouts and boards are white too.
        """
        P = projection(q, self.w, self.h)
        marking = self.errors(q)[0]
        seen = ~np.isnan(marking)
        paint = _to_pitch(P, self.paint) if len(self.paint) else np.zeros((0, 2))
        paint = paint[((paint > -1) & (paint < [L + 1, W + 1])).all(axis=1)]
        if seen.sum() <= 10 or len(paint) <= 10:
            return reach
        uv = _to_image(P, _P3[seen])[0]
        at = _to_pitch(P, uv)
        dx, dy = _to_pitch(P, uv + [1, 0]) - at, _to_pitch(P, uv + [0, 1]) - at
        m_per_px = np.sqrt(np.abs(dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0])) * self.unit
        return float(max(np.minimum(marking[seen] * m_per_px, reach).mean(),
                         np.minimum(distance_to_marking(paint), reach).mean()))

    def rough_scores(self, Q, reach=60.0, size=2000):
        """A quick version of `score` for many cameras, on fewer points."""
        return np.concatenate([self._rough(Q[i:i + size], reach) for i in range(0, len(Q), size)])

    def _rough(self, Q, reach):
        P = _projections(Q, self.w, self.h)
        u = np.einsum("nij,mj->nmi", P[:, :, [0, 1, 3]], np.column_stack([_P3[::4, :2], np.ones(len(_P3[::4]))]))
        z = np.maximum(u[..., 2], 0.5)
        x, y = u[..., 0] / z, u[..., 1] / z
        seen = (u[..., 2] > 0.5) & (x >= 0) & (y >= 0) & (x < self.w - 2) & (y < self.h - 2)
        xi = np.where(seen, x / self.scale, 0).astype(int).clip(0, self.dt.shape[1] - 1)
        yi = np.where(seen, y / self.scale, 0).astype(int).clip(0, self.dt.shape[0] - 1)
        n = seen.sum(1)
        marking = np.where(n > 4, (np.minimum(self.dt[yi, xi], reach) * seen).sum(1) / np.maximum(n, 1) / reach, 1.0)
        total = 0.8 * marking + 0.02 * np.minimum(((Q - self.mean) / self.spread) ** 2, 25).sum(1)
        H = np.linalg.inv(P[:, :, [0, 1, 3]])

        def pitch(uv):
            v = np.einsum("nij,mj->nmi", H, np.column_stack([uv, np.ones(len(uv))]))
            with np.errstate(all="ignore"):
                return np.nan_to_num(v[..., :2] / v[..., 2:], nan=1e3, posinf=1e3, neginf=-1e3)

        if len(self.paint):
            pts, d = self.paint[:120], 2.0 * self.unit
            a = pitch(pts)
            bx, by = pitch(pts + [d, 0]) - a, pitch(pts + [0, d]) - a
            m_per_px = np.sqrt(np.abs(bx[..., 0] * by[..., 1] - bx[..., 1] * by[..., 0])) / 2
            c = ((a + _PAD) / _CELL).round().clip(-1, 1e6).astype(int)
            inside = (c >= 0).all(2) & (c[..., 0] < _FIELD.shape[1]) & (c[..., 1] < _FIELD.shape[0])
            m = np.where(inside, _FIELD[np.where(inside, c[..., 1], 0), np.where(inside, c[..., 0], 0)], 12.0)
            total += np.minimum(m * np.minimum(1 / np.maximum(m_per_px, 1e-3), 80), reach).mean(1) / reach
        if len(self.feet):
            xy = pitch(self.feet).clip(-50, 160)
            top = np.einsum("nij,nmj->nmi", P, np.concatenate(
                [xy, np.full(xy.shape[:2] + (1,), PERSON_M), np.ones(xy.shape[:2] + (1,))], 2))
            tall = np.maximum(self.feet[:, 1] - top[..., 1] / np.maximum(top[..., 2], 0.5), 1)
            total += 0.5 * np.minimum(np.abs(np.log(tall) - self.log_h) / 0.3, 1).mean(1)
        return total

    def refine(self, q, reaches=(80, 25, 8), steps=8):
        for reach in reaches:
            def soft(x):
                return x / np.sqrt(1 + (x / reach) ** 2) / reach

            def residuals(q):
                marking, paint, height = self.errors(q)
                n = max(np.sum(~np.isnan(marking)), 20)
                return np.concatenate([
                    3.0 * soft(np.nan_to_num(marking)) / np.sqrt(n),
                    3.5 * soft(paint) / np.sqrt(max(len(paint), 1)),
                    np.clip(height / 0.25, -2, 2) / np.sqrt(max(len(height), 1)),
                    0.12 * (q - self.mean) / self.spread])

            q = least_squares(residuals, q, x_scale=self.spread, max_nfev=steps, diff_step=1e-4).x
        return q

    def solve(self, starts=(), n=6000, keep=10):
        """Search from the given cameras plus random ones. Returns (score, camera)."""
        starts = [np.asarray(s, float) for s in starts]
        near = np.r_[.15, .08, .03, .01, np.minimum(self.spread[4:], [1.5, 5, 2.5])]
        wide = np.r_[.35, .45, .07, .01, np.minimum(self.spread[4:], [1.5, 5, 3])]
        cands = np.concatenate([np.reshape(starts, (-1, 7))]
                               + [s + self.rng.normal(size=(n // 8, 7)) * near for s in starts]
                               + [self.mean + self.rng.normal(size=(n, 7)) * wide])
        picked = []
        for i in np.argsort(self.rough_scores(cands)):
            if all((np.abs(cands[i] - p)[:3] > [.1, .06, .02]).any() for p in picked):
                picked.append(cands[i])
            if len(picked) == keep:
                break
        fits = [self.refine(q) for q in starts + picked]
        scores = [self.score(q) for q in fits]
        best = int(np.argmin(scores))
        return scores[best], fits[best]


def _spread(drift: np.ndarray) -> np.ndarray:
    return np.r_[SPREAD[:3], drift]


def shared_position(fits: list[tuple[float, np.ndarray]], drift: np.ndarray = FIXED) -> tuple[np.ndarray, np.ndarray]:
    """Mean and spread for a clip, from its best fits: the camera turns and zooms but stays put."""
    order = np.argsort([s for s, _ in fits])[:max(3, len(fits) // 2)]
    mean = MEAN.copy()
    mean[3:] = np.median([fits[i][1][3:] for i in order], axis=0)
    return mean, _spread(drift)


def _start(job):
    fit, H = job
    return None if H is None else from_homography(H, fit.w, fit.h)


def _solve(job):
    fit, starts, mean, spread = job
    fit.mean, fit.spread = mean, spread
    return fit.solve([np.r_[q[:3], mean[3:]] if spread[5] < SPREAD[5] else q for q in starts if q is not None])


def solve_keyframes(fits: list[FrameFit], guesses: list, run=map) -> list[tuple[float, np.ndarray]]:
    """Fit some frames of one clip. `guesses` holds an image -> pitch homography or None for each."""
    starts = list(run(_start, zip(fits, guesses)))
    n = len(fits)
    first = list(run(_solve, [(f, [s], m, d) for m, d in ((MEAN, SPREAD), (FAR_MEAN, FAR_SPREAD))
                              for f, s in zip(fits, starts)]))
    near, far = first[:n], first[n:]

    # One frame can look right from several distances. Only one distance suits the whole
    # clip, so try the ones found on a few frames and keep the best.
    places = [shared_position(near)[0], shared_position(far)[0]]
    for _, q in sorted(first, key=lambda x: x[0]):
        if all((np.abs(q - p)[5:] > [3.0, 1.5]).any() for p in places):
            places.append(np.r_[MEAN[:3], q[3:]])
        if len(places) == 6:
            break
    some = np.unique(np.linspace(0, n - 1, 6).round().astype(int))
    tried = list(run(_solve, [(fits[i], [starts[i], near[i][1], far[i][1]], p, _spread(LOOSE))
                              for p in places for i in some]))
    totals = np.reshape([s for s, _ in tried], (len(places), len(some))).sum(1)
    k = int(np.argmin(totals)) * len(some)
    mean, spread = shared_position(tried[k:k + len(some)], LOOSE)
    fitted = [min(a, b, key=lambda x: x[0]) for a, b in zip(near, far)]
    for drift in (LOOSE, FIXED):
        if drift is FIXED:
            mean, spread = shared_position(fitted, drift)
        fitted = list(run(_solve, [(f, [q, s], mean, spread) for f, s, (_, q) in zip(fits, starts, fitted)]))
    return fitted


def _follow(job):
    """Track the camera through the frames between two keyframes, from both ends."""
    fits, (s0, q0), (s1, q1), mean, spread = job
    n = len(fits)
    best = [(np.inf, mean)] * n
    for order, q in ((range(n), q0), (range(n - 1, -1, -1), q1)):
        for i in order:
            fit = fits[i]
            fit.mean, fit.spread = mean, spread
            between = q0 + (q1 - q0) * (i + 1) / (n + 1)
            q = fit.refine(min((q, between), key=fit.score), reaches=(25, 8), steps=4)
            score = fit.score(q)
            if score < best[i][0]:
                best[i] = (score, q)
    return [(q, fit.miss(q)) for fit, (_, q) in zip(fits, best)]


def fit_video(video: str | Path, raw: pd.DataFrame, guesses: dict[int, np.ndarray], fps: float,
              workers: int | None = None) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Camera and `miss` for every frame. `guesses` maps frame -> image -> pitch homography."""
    from tqdm import tqdm

    people = raw[raw["role"] != "ball"]
    boxes = {int(f): g[C.BOX_COLUMNS].to_numpy() for f, g in people.groupby("frame")}
    n = int(raw["frame"].max()) + 1
    step = max(1, int(round(fps)))
    keys = sorted({*range(0, n, step), n - 1})

    def read(wanted=None):
        cap = cv2.VideoCapture(str(video))
        for i in range(n):
            if not cap.grab():
                break
            if wanted is None or i in wanted:
                frame = cap.retrieve()[1]
                yield i, FrameFit(frame, boxes.get(i, np.zeros((0, 4))), seed=i)
        cap.release()

    # A fresh start for each worker: forking can hang once torch has threads running.
    with ProcessPoolExecutor(workers or os.cpu_count(), get_context("spawn"), cv2.setNumThreads, (1,)) as pool:
        fits = dict(read(set(keys)))
        keys = [k for k in keys if k in fits]
        if not keys:
            raise RuntimeError(f"Could not read any frames from {video}")
        solved = solve_keyframes([fits[k] for k in keys], [guesses.get(k) for k in keys], pool.map)
        mean, spread = shared_position(solved)
        # Neighbours a second away are often a good start for a frame that failed.
        near = [[solved[j][1] for j in (i - 1, i, i + 1) if 0 <= j < len(keys)] for i in range(len(keys))]
        again = pool.map(_solve, [(fits[k], q, mean, spread) for k, q in zip(keys, near)])
        solved = dict(zip(keys, (min(a, b, key=lambda x: x[0]) for a, b in zip(solved, again))))
        size = (fits[keys[0]].w, fits[keys[0]].h)
        done = {k: (q, fits[k].miss(q)) for k, (_, q) in solved.items()}
        del fits

        left, chunk, waiting = keys[0], [], []
        for i, fit in tqdm(read(), total=n, desc="camera"):
            if i in solved:
                if chunk:
                    waiting.append((left + 1, pool.submit(_follow, (chunk, solved[left], solved[i], mean, spread))))
                left, chunk = i, []
            else:
                chunk.append(fit)
        for first, job in waiting:
            done.update(enumerate(job.result(), first))
    order = sorted(done)
    cams, missed = np.full((n, 7), np.nan), np.ones(n)
    cams[order] = [done[i][0] for i in order]
    missed[order] = [done[i][1] for i in order]
    return cams, missed, size


def remap(run_dir: str | Path, video: str | Path | None = None, max_miss: float = MAX_MISS,
          workers: int | None = None) -> dict:
    """Refit the camera of an extracted run and rewrite its pitch positions."""
    run = Path(run_dir)
    meta = json.loads((run / "meta.json").read_text())
    video = video or meta.get("video")
    if not video or not Path(video).is_file():
        raise FileNotFoundError(f"{video or 'The source video'} is needed to see the pitch lines. "
                                "Pass its place with --video.")
    video = Path(video)
    raw = pd.read_parquet(run / "tracks_raw.parquet")
    guesses = {}
    if (run / "homography.npz").exists():
        old = np.load(run / "homography.npz")
        # Older runs used another pitch size, so stretch their guess to this one.
        l0, w0 = meta.get("pitch_m", (120.0, 70.0))
        S = np.diag([L / l0, W / w0, 1.0])
        guesses = {int(f): S @ np.linalg.inv(H) for f, H in zip(old["frames"], old["H"])}
    cams, missed, (w, h) = fit_video(video, raw, guesses, float(meta["fps"]), workers)

    good = np.flatnonzero(missed < max_miss)
    mats = [ground(projection(cams[i], w, h)) for i in good]
    raw[["x", "y"]] = np.nan
    feet = np.column_stack([(raw["bx1"] + raw["bx2"]) / 2, raw["by2"]])
    rows = raw.groupby("frame").indices
    xy = np.full((len(raw), 2), np.nan)
    for i, H in zip(good, mats):
        if i in rows:
            u = np.column_stack([feet[rows[i]], np.ones(len(rows[i]))]) @ np.linalg.inv(H).T
            xy[rows[i]] = u[:, :2] / u[:, 2:]
    raw["x"], raw["y"] = xy[:, 0], xy[:, 1]
    raw.to_parquet(run / "tracks_raw.parquet", index=False)
    np.savez_compressed(run / "homography.npz", frames=good, H=np.array(mats).reshape(-1, 3, 3))
    np.savez_compressed(run / "camera.npz", camera=cams, miss=missed)
    meta |= {"pitch_m": [L, W], "frames_with_homography": len(good), "mapping": "lines"}
    (run / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta
