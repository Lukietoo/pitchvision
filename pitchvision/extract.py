"""Stage 1: video -> raw tracks table.

Runs the pretrained roboflow/sports models (players, ball, pitch keypoints),
ByteTrack, a team split by kit and a per-frame homography, then writes:

  <out>/tracks_raw.parquet   one row per detection per frame: image box and
                             pitch metres (NaN when the frame has no homography)
  <out>/meta.json            source video path, fps, frame count, resolution

Overlays are drawn later by render.py from the source video, so the GPU
pass never has to be rerun to change the look.

Needs a GPU for reasonable speed (use notebooks/colab_pipeline.ipynb).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import teams

PITCH_VERTICES_M = None  # filled lazily from sports config (cm -> m)


def _pitch_vertices_m() -> np.ndarray:
    global PITCH_VERTICES_M
    if PITCH_VERTICES_M is None:
        from sports.configs.soccer import SoccerPitchConfiguration

        # Set explicitly: sports defaults to a 120 x 70 m pitch and a 41.00 x 20.15 m box.
        pitch = SoccerPitchConfiguration(
            length=round(C.PITCH_LENGTH * 100),
            width=round(C.PITCH_WIDTH * 100),
            penalty_box_width=round(C.PENALTY_BOX_WIDTH * 100),
            penalty_box_length=round(C.PENALTY_BOX_LENGTH * 100),
        )
        PITCH_VERTICES_M = np.array(pitch.vertices, dtype=np.float32) / 100.0
    return PITCH_VERTICES_M


def fit_homography(kp_xy: np.ndarray, kp_conf: np.ndarray | None, min_conf: float = 0.5,
                   min_points: int = 4) -> np.ndarray | None:
    """Fit image->pitch homography from detected keypoints. None if too few."""
    import cv2

    xy = np.asarray(kp_xy, dtype=np.float32)
    mask = (xy[:, 0] > 1) & (xy[:, 1] > 1)
    if kp_conf is not None:
        mask &= np.asarray(kp_conf) > min_conf
    if mask.sum() < min_points:
        return None
    src = xy[mask]
    dst = _pitch_vertices_m()[: len(xy)][mask]
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
    return H


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    import cv2

    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)


def _resolve_goalkeepers(df: pd.DataFrame) -> None:
    """Give each keeper the team whose players are closer in the picture, in place."""
    feet = pd.DataFrame({"x": (df["bx1"] + df["bx2"]) / 2, "y": df["by2"], "frame": df["frame"]})
    for i in df.index[df["role"] == "goalkeeper"]:
        same = df["frame"].eq(df.at[i, "frame"]) & df["role"].eq("player")
        gaps = [np.linalg.norm(feet.loc[same & (df["team"] == t), ["x", "y"]].mean() - feet.loc[i, ["x", "y"]])
                for t in (0, 1)]
        if not np.isnan(gaps).any():
            df.at[i, "team"] = int(gaps[1] < gaps[0])


def extract(video: str | Path, out_dir: str | Path, models_dir: str | Path = "models",
            device: str = "cuda", max_frames: int | None = None,
            hold_homography: int = 15) -> Path:
    import cv2
    import supervision as sv
    from sports.common.ball import BallTracker
    from tqdm import tqdm
    from ultralytics import YOLO

    video, out_dir, models_dir = Path(video), Path(out_dir), Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    player_model = YOLO(str(models_dir / "football-player-detection.pt")).to(device)
    ball_model = YOLO(str(models_dir / "football-ball-detection.pt")).to(device)
    pitch_model = YOLO(str(models_dir / "football-pitch-detection.pt")).to(device)

    info = sv.VideoInfo.from_video_path(str(video))
    fps = float(info.fps)
    n_total = info.total_frames if max_frames is None else min(info.total_frames, max_frames)

    def detect_people(frame):
        r = player_model(frame, imgsz=1280, verbose=False)[0]
        return sv.Detections.from_ultralytics(r)

    def ball_callback(tile):
        r = ball_model(tile, imgsz=640, verbose=False)[0]
        return sv.Detections.from_ultralytics(r)

    slicer = sv.InferenceSlicer(callback=ball_callback, overlap_filter=sv.OverlapFilter.NONE,
                                slice_wh=(640, 640))
    tracker = sv.ByteTrack(minimum_consecutive_frames=3, frame_rate=int(round(fps)))
    ball_tracker = BallTracker(buffer_size=20)

    rows = []
    H, H_age = None, 10**9
    n_with_h = 0
    h_frames, h_mats = [], []  # pitch->image, for drawing on the grass later
    gen = sv.get_video_frames_generator(str(video), end=n_total)
    for fi, frame in enumerate(tqdm(gen, total=n_total, desc="tracking")):
        # Homography from pitch keypoints; hold the last good one briefly.
        kp = sv.KeyPoints.from_ultralytics(pitch_model(frame, verbose=False)[0])
        newH = None
        if len(kp.xy):
            conf = kp.confidence[0] if kp.confidence is not None else None
            newH = fit_homography(kp.xy[0], conf)
        if newH is not None:
            H, H_age = newH, 0
        else:
            H_age += 1
        H_ok = H is not None and H_age <= hold_homography
        n_with_h += int(H_ok)
        if H_ok:
            h_frames.append(fi)
            h_mats.append(np.linalg.inv(H))

        people = detect_people(frame)
        people = people[people.class_id != C.BALL_CLASS_ID]
        people = tracker.update_with_detections(people)

        players = people[people.class_id == C.PLAYER_CLASS_ID]
        gks = people[people.class_id == C.GOALKEEPER_CLASS_ID]
        refs = people[people.class_id == C.REFEREE_CLASS_ID]

        ball = ball_tracker.update(slicer(frame).with_nms(threshold=0.1))

        # Every detection gets a row with its image box; pitch x, y are NaN
        # when this frame has no usable homography (the overlay still draws it).
        for det, role in ((players, "player"), (gks, "goalkeeper"), (refs, "referee")):
            if len(det) == 0:
                continue
            anchors = det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            xy = project(H, anchors) if H_ok else np.full((len(det), 2), np.nan)
            for tid, (x, y), box in zip(det.tracker_id, xy, det.xyxy):
                rows.append((fi, fi / fps, int(tid), role, -1, float(x), float(y), *map(float, box)))
        if len(ball):
            anchors = ball.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            bxy = project(H, anchors)[0] if H_ok else (np.nan, np.nan)
            rows.append((fi, fi / fps, -1, "ball", -1, float(bxy[0]), float(bxy[1]),
                         *map(float, ball.xyxy[0])))

    df = pd.DataFrame(rows, columns=C.TRACK_COLUMNS + C.BOX_COLUMNS)
    df["team"] = teams.split(df, teams.shirt_colors(video, df))
    _resolve_goalkeepers(df)
    df.to_parquet(out_dir / "tracks_raw.parquet", index=False)
    if h_frames:
        np.savez_compressed(out_dir / "homography.npz", frames=np.array(h_frames), H=np.stack(h_mats))
    meta = {"source": video.name, "video": str(video.resolve()), "fps": fps, "n_frames": n_total,
            "width": info.width, "height": info.height,
            "pitch_m": [C.PITCH_LENGTH, C.PITCH_WIDTH],
            "frames_with_homography": n_with_h}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return out_dir
