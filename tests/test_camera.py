"""The camera fit, on drawn frames where the true camera is known."""
import json

import cv2
import numpy as np
import pandas as pd
import pytest

from pitchvision import camera as K
from pitchvision import config as C

SIZE = 1280, 720
TRUE = np.array([0.45, 0.35, 0.19, 0.004, 52.0, 90.0, 12.0])
PEOPLE = np.random.default_rng(1).uniform([55, 8], [100, 60], (14, 2))


def to_image(q, xy, z=0.0):
    u = np.column_stack([xy, np.full(len(xy), z), np.ones(len(xy))]) @ K.projection(q, *SIZE).T
    return u[:, :2] / u[:, 2:], u[:, 2]


def draw(q, people=PEOPLE):
    """A green frame with painted lines, and boxes around people of average height."""
    img = np.full((SIZE[1], SIZE[0], 3), (60, 130, 50), np.uint8)
    for line in K._markings():
        uv, depth = to_image(q, line)
        for a, b, za, zb in zip(uv[:-1], uv[1:], depth[:-1], depth[1:]):
            if min(za, zb) > 1 and np.abs([a, b]).max() < 5000:
                cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (235, 235, 235), 3, cv2.LINE_AA)
    feet, _ = to_image(q, people)
    head, _ = to_image(q, people, K.PERSON_M)
    tall = feet[:, 1] - head[:, 1]
    boxes = np.column_stack([feet[:, 0] - tall / 5, head[:, 1], feet[:, 0] + tall / 5, feet[:, 1]])
    seen = (feet > 0).all(1) & (feet < SIZE).all(1)
    return img, boxes[seen], people[seen]


def miss(q, boxes, people):
    """Median distance in metres between where the fit puts people and where they are."""
    feet = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3], np.ones(len(boxes))])
    u = feet @ np.linalg.inv(K.ground(K.projection(q, *SIZE))).T
    return np.median(np.hypot(*(u[:, :2] / u[:, 2:] - people).T))


def test_paint_distance_changes_with_subpixel_motion():
    # A point beside the far touchline: a tenth of a millimetre farther from
    # the line must change the residual even within one interpolation bin.
    xy = np.array([[35.0, 0.3121], [35.0, 0.3122]])
    np.testing.assert_allclose(np.diff(K.distance_to_marking(xy)), [0.0001], atol=1e-6)


def test_fits_an_offset_camera_without_a_first_guess():
    q = TRUE + [-0.12, 0.13, 0.03, 0.005, 2, 5, -1]
    img, boxes, people = draw(q)
    _, fitted = K.FrameFit(img, boxes).solve()
    assert miss(fitted, boxes, people) < 0.5


def test_batched_projection_matches_the_single_one():
    Q = K.MEAN + np.random.default_rng(0).normal(size=(20, 7)) * K.SPREAD
    for P, q in zip(K._projections(Q, *SIZE), Q):
        np.testing.assert_allclose(P, K.projection(q, *SIZE), atol=1e-8)


def test_camera_survives_a_trip_through_a_homography():
    H = K.ground(K.projection(TRUE, *SIZE))
    q = K.from_homography(np.linalg.inv(H), *SIZE)
    _, boxes, people = draw(TRUE)
    assert miss(q, boxes, people) < 0.5


def test_finds_the_camera_without_a_first_guess():
    img, boxes, people = draw(TRUE)
    fit = K.FrameFit(img, boxes)
    _, q = fit.solve()
    assert miss(q, boxes, people) < 0.5
    assert fit.miss(q) < K.MAX_MISS


def test_white_things_beside_the_pitch_do_not_reject_a_good_frame():
    img, boxes, people = draw(TRUE)
    edge = int(to_image(TRUE, np.array([[60.0, C.PITCH_WIDTH + 3]]))[0][0, 1])
    for y in range(edge, SIZE[1], 12):  # a striped dugout below the touchline
        cv2.line(img, (0, y), (SIZE[0], y), (235, 235, 235), 3)
    fit = K.FrameFit(img, boxes)
    _, q = fit.solve()
    assert miss(q, boxes, people) < 0.5
    assert fit.miss(q) < K.MAX_MISS


def test_a_clip_shot_from_far_back_is_not_pulled_closer():
    far = np.array([0.5, 0.0, 0.27, 0.0, 51.0, 112.0, 19.5])
    frames = [draw(far + [0, pan, 0, 0, 0, 0, 0]) for pan in (0.0, 0.1, 0.2)]
    fits = [K.FrameFit(img, boxes) for img, boxes, _ in frames]
    for (_, boxes, people), (_, q) in zip(frames, K.solve_keyframes(fits, [None] * 3)):
        assert miss(q, boxes, people) < 0.5
        assert q[5] == pytest.approx(112, abs=4)


def test_a_camera_zoomed_in_on_one_line_is_rejected():
    """Everything it shows sits on paint, but most of the paint is left unexplained."""
    img, boxes, _ = draw(TRUE)
    fit = K.FrameFit(img, boxes)
    assert fit.miss(TRUE) < K.MAX_MISS / 2
    zoomed = TRUE + [1.5, 0, -0.05, 0, 0, 0, 0]
    assert fit.miss(zoomed) >= K.MAX_MISS


def test_a_frame_without_lines_is_rejected():
    img, boxes, _ = draw(TRUE)
    img[:] = (60, 130, 50)
    fit = K.FrameFit(img, boxes)
    assert fit.miss(fit.solve()[1]) >= K.MAX_MISS


@pytest.mark.parametrize("pitch", [(105.0, 68.0), (120.0, 70.0)])
def test_remap_corrects_a_run(tmp_path, pitch):
    """A panning clip whose stored mapping is metres off, from this and the older pitch size."""
    video, n = tmp_path / "clip.mp4", 11
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5, SIZE)
    rows, mats, truth = [], [], []
    for i in range(n):
        q = TRUE + [0, 0.01 * i, 0, 0, 0, 0, 0]
        img, boxes, people = draw(q)
        out.write(img)
        S = np.diag([pitch[0] / C.PITCH_LENGTH, pitch[1] / C.PITCH_WIDTH, 1.0])
        mats.append(K.ground(K.projection(q + [0.05, 0.02, 0.01, 0, 0, 0, 0], *SIZE)) @ np.linalg.inv(S))
        for j, (box, xy) in enumerate(zip(boxes, people)):
            rows.append((i, i / 5, j, "player", 0, 0.0, 0.0, *box))
            truth.append(xy)
    out.release()
    pd.DataFrame(rows, columns=C.TRACK_COLUMNS + C.BOX_COLUMNS).to_parquet(tmp_path / "tracks_raw.parquet")
    np.savez(tmp_path / "homography.npz", frames=np.arange(n), H=np.array(mats))
    (tmp_path / "meta.json").write_text(json.dumps(
        {"video": "moved.mp4", "fps": 5, "n_frames": n, "pitch_m": pitch}))

    with pytest.raises(FileNotFoundError, match="--video"):
        K.remap(tmp_path)
    meta = K.remap(tmp_path, video, workers=2)

    assert meta["frames_with_homography"] == n
    assert meta["pitch_m"] == [C.PITCH_LENGTH, C.PITCH_WIDTH]
    got = pd.read_parquet(tmp_path / "tracks_raw.parquet")[["x", "y"]].to_numpy()
    assert np.median(np.hypot(*(got - np.array(truth)).T)) < 0.5
