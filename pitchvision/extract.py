"""Stage 1: video -> raw tracks table.

Runs the pretrained roboflow/sports models (players, ball, pitch keypoints),
ByteTrack, SigLIP team clustering and a per-frame homography, then writes:

  <out>/tracks_raw.parquet   one row per detection per frame, in pitch metres
  <out>/annotated.mp4        broadcast frames with team ellipses, ids and ball
  <out>/meta.json            fps, frame count, resolution

Needs a GPU for reasonable speed (use notebooks/colab_pipeline.ipynb).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

PITCH_VERTICES_M = None  # filled lazily from sports config (cm -> m)


def _pitch_vertices_m() -> np.ndarray:
    global PITCH_VERTICES_M
    if PITCH_VERTICES_M is None:
        from sports.configs.soccer import SoccerPitchConfiguration

        PITCH_VERTICES_M = np.array(SoccerPitchConfiguration().vertices, dtype=np.float32) / 100.0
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


def _resolve_goalkeepers(players_xy, players_team, gk_xy) -> np.ndarray:
    """Assign each goalkeeper to the team whose player centroid is closer."""
    if len(gk_xy) == 0 or not (np.any(players_team == 0) and np.any(players_team == 1)):
        return np.full(len(gk_xy), -1, dtype=int)
    c0 = players_xy[players_team == 0].mean(axis=0)
    c1 = players_xy[players_team == 1].mean(axis=0)
    d0 = np.linalg.norm(gk_xy - c0, axis=1)
    d1 = np.linalg.norm(gk_xy - c1, axis=1)
    return np.where(d0 < d1, 0, 1)


def extract(video: str | Path, out_dir: str | Path, models_dir: str | Path = "models",
            device: str = "cuda", fit_stride: int = 30, max_frames: int | None = None,
            write_video: bool = True, hold_homography: int = 15) -> Path:
    import cv2
    import supervision as sv
    from sports.common.ball import BallTracker
    from sports.common.team import TeamClassifier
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

    # 1) Fit the team classifier on player crops from a strided pass.
    crops = []
    gen = sv.get_video_frames_generator(str(video), stride=fit_stride, end=n_total)
    for frame in tqdm(gen, desc="team crops"):
        d = detect_people(frame)
        d = d[d.class_id == C.PLAYER_CLASS_ID]
        crops += [c for c in (sv.crop_image(frame, xyxy) for xyxy in d.xyxy) if c.size]
    teams = TeamClassifier(device=device)
    teams.fit(crops)

    # 2) Full pass: detect, track, classify, project.
    def ball_callback(tile):
        r = ball_model(tile, imgsz=640, verbose=False)[0]
        return sv.Detections.from_ultralytics(r)

    slicer = sv.InferenceSlicer(callback=ball_callback, overlap_filter=sv.OverlapFilter.NONE,
                                slice_wh=(640, 640))
    tracker = sv.ByteTrack(minimum_consecutive_frames=3)
    ball_tracker = BallTracker(buffer_size=20)

    palette = sv.ColorPalette.from_hex([C.TEAM_HEX[0], C.TEAM_HEX[1], C.REFEREE_HEX])
    ellipse = sv.EllipseAnnotator(color=palette, thickness=2)
    label = sv.LabelAnnotator(color=palette, text_color=sv.Color.from_hex("#000000"),
                              text_position=sv.Position.BOTTOM_CENTER, text_scale=0.45,
                              text_padding=4)
    triangle = sv.TriangleAnnotator(color=sv.Color.from_hex(C.BALL_HEX), base=18, height=15,
                                    outline_thickness=1)

    writer = None
    if write_video:
        writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (info.width, info.height))

    rows = []
    H, H_age = None, 10**9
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

        people = detect_people(frame)
        people = people[people.class_id != C.BALL_CLASS_ID]
        people = tracker.update_with_detections(people)

        players = people[people.class_id == C.PLAYER_CLASS_ID]
        pcrops = [sv.crop_image(frame, xyxy) for xyxy in players.xyxy]
        valid = np.array([c.size > 0 for c in pcrops], dtype=bool)
        players = players[valid] if len(players) else players
        pcrops = [c for c in pcrops if c.size > 0]
        p_team = teams.predict(pcrops).astype(int) if pcrops else np.zeros(0, int)

        gks = people[people.class_id == C.GOALKEEPER_CLASS_ID]
        refs = people[people.class_id == C.REFEREE_CLASS_ID]
        p_img = players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        g_img = gks.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        g_team = _resolve_goalkeepers(p_img, p_team, g_img)

        ball = ball_tracker.update(slicer(frame).with_nms(threshold=0.1))

        if H_ok:
            groups = [
                (players, p_team, "player"),
                (gks, g_team, "goalkeeper"),
                (refs, np.full(len(refs), -1), "referee"),
            ]
            for det, team, role in groups:
                if len(det) == 0:
                    continue
                xy = project(H, det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
                for tid, tm, (x, y) in zip(det.tracker_id, team, xy):
                    rows.append((fi, fi / fps, int(tid), role, int(tm), float(x), float(y)))
            if len(ball):
                bxy = project(H, ball.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))[0]
                rows.append((fi, fi / fps, -1, "ball", -1, float(bxy[0]), float(bxy[1])))

        if writer is not None:
            merged = sv.Detections.merge([players, gks, refs])
            lookup = np.array(p_team.tolist() + [max(t, 0) for t in g_team] + [2] * len(refs), dtype=int)
            ann = frame.copy()
            if len(merged):
                ann = ellipse.annotate(ann, merged, custom_color_lookup=lookup)
                ann = label.annotate(ann, merged, labels=[str(t) for t in merged.tracker_id],
                                     custom_color_lookup=lookup)
            if len(ball):
                ann = triangle.annotate(ann, ball)
            writer.write(ann)

    if writer is not None:
        writer.release()

    df = pd.DataFrame(rows, columns=C.TRACK_COLUMNS)
    df.to_parquet(out_dir / "tracks_raw.parquet", index=False)
    meta = {"source": video.name, "fps": fps, "n_frames": n_total,
            "width": info.width, "height": info.height}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return out_dir
