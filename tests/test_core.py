import json

import numpy as np
import pandas as pd
import pytest

from pitchvision import config as C
from pitchvision import analyze, formations, pitch_control, stats, synthetic, tracks
from pitchvision.formations import TEMPLATES


@pytest.mark.parametrize("name", list(TEMPLATES))
def test_template_matches_itself_with_noise(name):
    rng = np.random.default_rng(0)
    pts = TEMPLATES[name] + rng.normal(0, 0.01, TEMPLATES[name].shape)
    assert formations.match(pts)["label"] == name


def test_match_on_visible_subset():
    pts = TEMPLATES["4-3-3"][[0, 1, 2, 3, 4, 5, 6, 8]]  # 8 of 10 visible
    assert formations.match(pts)["label"] in {"4-3-3", "4-5-1", "4-1-4-1"}


def test_team_frame_flip():
    xy = np.array([[0.0, 0.0], [C.PITCH_LENGTH, C.PITCH_WIDTH]])
    assert np.allclose(formations.to_team_frame(xy, -1), [[1, 1], [0, 0]])


def test_pitch_control_symmetry_and_range():
    pc = pitch_control.control([[30, 35]], [[0, 0]], [[90, 35]], [[0, 0]])
    assert pc.min() >= 0 and pc.max() <= 1
    gx, _ = pitch_control.grid()
    assert pc[gx < 50].mean() > 0.9 and pc[gx > 70].mean() < 0.1


def test_distance_and_speed():
    fps = 25
    n = 100  # 4 s running at 5 m/s along x
    df = pd.DataFrame({"frame": range(n), "t": np.arange(n) / fps, "track_id": 1, "role": "player",
                       "team": 0, "x": 10 + np.arange(n) * 5 / fps, "y": 30.0})
    s = stats.player_summary(df, fps).iloc[0]
    assert s.distance_m == pytest.approx(5 * (n - 1) / fps, rel=1e-6)
    assert s.top_speed_kmh == pytest.approx(18.0, rel=1e-3)


def test_ball_interpolation_fills_short_gaps_only():
    ball = pd.DataFrame({"frame": [0, 5, 40], "t": 0.0, "track_id": -1, "role": "ball", "team": -1,
                         "x": [0.0, 5.0, 40.0], "y": 0.0})
    out = tracks.interpolate_ball(ball, 25, max_gap=10)
    assert set(range(0, 6)) <= set(out["frame"])
    assert 20 not in set(out["frame"])
    assert out.set_index("frame").loc[3, "x"] == pytest.approx(3.0)


def test_end_to_end_synthetic(tmp_path):
    run = synthetic.generate(tmp_path / "run", seconds=40)
    summary = analyze.analyze(run)
    assert summary["formations"] == {"0": "4-4-2", "1": "4-3-3"}
    assert (run / "boxes.parquet").exists()
    assert summary["passes"]["0"] + summary["passes"]["1"] > 5
    assert 99 < sum(summary["possession_pct"].values()) < 101
    assert json.loads((run / "summary.json").read_text())["fps"] == 25


def test_render_both_styles(tmp_path):
    import cv2
    from pitchvision.render import H, W, Showcase
    run = synthetic.generate(tmp_path / "run", seconds=6)
    analyze.analyze(run, window_s=5)
    s = Showcase(run)
    assert s.frame_dashboard(100, None).shape == (H, W, 3)
    cap = cv2.VideoCapture(str(run / "video.mp4"))
    ok, frame = cap.read()
    assert ok
    assert s.frame_overlay(0, frame).shape == frame.shape
    out = s.render(tmp_path / "clip.mp4", 0, 10, style="overlay")
    assert out.exists() and out.stat().st_size > 0


def test_boxes_keep_frames_without_homography():
    raw = pd.DataFrame({"frame": [0, 0, 1], "t": [0, 0, .04], "track_id": [1, 1, 1], "role": "player",
                        "team": [0, 0, 1], "x": [10.0, 10.0, np.nan], "y": [5.0, 5.0, np.nan],
                        "bx1": 1.0, "by1": 1.0, "bx2": 2.0, "by2": 2.0})
    b = tracks.boxes(raw)
    assert len(b) == 3 and set(b["team"]) == {0}  # majority vote applied
    assert len(tracks.clean(raw, 25, min_track_seconds=0)) == 2  # NaN pitch rows dropped


def test_homography_recovers_known_camera():
    pytest.importorskip("sports")
    import cv2
    from pitchvision.extract import _pitch_vertices_m, fit_homography, project
    V = _pitch_vertices_m()
    cam = np.array([[8, 2, 100], [0.5, 6, 50], [0.001, 0.002, 1]], float)
    img = cv2.perspectiveTransform(V.reshape(-1, 1, 2), cam).reshape(-1, 2)
    conf = np.ones(len(V))
    conf[:20] = 0.1  # low-confidence keypoints are ignored
    H = fit_homography(img, conf)
    assert np.abs(project(H, img) - V).max() < 1e-3


def test_homography_needs_four_points():
    pytest.importorskip("sports")
    from pitchvision.extract import fit_homography
    xy = np.zeros((32, 2))
    xy[:3] = [[10, 10], [200, 20], [50, 300]]
    assert fit_homography(xy, np.ones(32)) is None


def test_roles_align_with_input_points_even_with_extras():
    pts = np.vstack([TEMPLATES["4-4-2"], [[0.5, 0.5]]])  # 11 points
    m = formations.match(pts)
    assert len(m["lines"]) == 11 and m["lines"].count("?") == 1
    rng = np.random.default_rng(1)
    perm = rng.permutation(10)
    lines = formations.assign(TEMPLATES["4-4-2"][perm], "4-4-2")
    assert lines == [formations.LINES["4-4-2"][i] for i in perm]
    assert len(formations.trim(pts)) == 10


def test_pitch_control_with_an_empty_team():
    pc = pitch_control.control([[30, 35]], [[0, 0]], np.zeros((0, 2)), np.zeros((0, 2)))
    assert np.isfinite(pc).all() and pc.min() > 0.99
    both_empty = pitch_control.control(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2)))
    assert np.allclose(both_empty, 0.5)


def test_phase_classification():
    from pitchvision import phases
    assert phases.classify(True, 30) == "build-up"
    assert phases.classify(True, 80) == "final third"
    assert phases.classify(False, 65) == "high press"
    assert phases.classify(False, 30) == "low block"


def test_phases_and_playbook_on_synthetic(tmp_path):
    from pitchvision.playbook import H, W, Playbook
    run = synthetic.generate(tmp_path / "run", seconds=8)
    summary = analyze.analyze(run, window_s=4)
    ph = pd.read_parquet(run / "phases.parquet")
    assert not ph.empty and set(ph["phase"]) <= set(__import__("pitchvision.phases").phases.PHASE_ORDER)
    assert summary["phase_share_pct"]
    pb = Playbook(run)
    import cv2
    ok, frame = cv2.VideoCapture(str(run / "video.mp4")).read()
    assert ok and pb.frame_playbook(0, frame).shape == (H, W, 3)


def test_align_template_matches_its_own_shape():
    tpl, roles, pairs = formations.align_template(TEMPLATES["4-3-3"] * [60, 50] + [20, 10], "4-3-3")
    assert len(pairs) == 10 and len(roles) == 10
    obs = TEMPLATES["4-3-3"] * [60, 50] + [20, 10]
    assert max(np.linalg.norm(obs[i] - tpl[j]) for i, j in pairs) < 1e-6


def test_recovered_homography_reprojects_feet(tmp_path):
    import cv2
    from pitchvision.fieldviz import recover_homographies
    run = synthetic.generate(tmp_path / "run", seconds=2)
    raw = pd.read_parquet(run / "tracks_raw.parquet")
    Hs = recover_homographies(raw)
    assert len(Hs) > 0
    r = raw[(raw.frame == min(Hs)) & (raw.role != "ball") & raw.x.notna()]
    proj = cv2.perspectiveTransform(r[["x", "y"]].to_numpy(np.float32).reshape(-1, 1, 2), Hs[min(Hs)]).reshape(-1, 2)
    feet = np.column_stack([(r.bx1 + r.bx2) / 2, r.by2])
    assert np.abs(proj - feet).max() < 2.0  # pixels


def test_field_style_renders(tmp_path):
    from pitchvision.fieldviz import Field
    run = synthetic.generate(tmp_path / "run", seconds=8)
    analyze.analyze(run, window_s=4)
    out = Field(run).render(tmp_path / "field.mp4", 100, 110)
    assert out.exists() and out.stat().st_size > 0


def test_homography_targets_use_real_pitch_size():
    pytest.importorskip("sports")
    from pitchvision.extract import _pitch_vertices_m

    near_corner = _pitch_vertices_m()[12]  # keypoint 13: left box, near side
    assert _pitch_vertices_m().max(axis=0) == pytest.approx([105, 68])
    assert near_corner == pytest.approx([16.5, 34 + 40.32 / 2], abs=1e-3)


def test_analyze_rejects_tracks_from_another_pitch_size(tmp_path):
    run = synthetic.generate(tmp_path / "run", seconds=2, video=False)
    meta = json.loads((run / "meta.json").read_text())
    del meta["pitch_m"]  # runs made before the pitch was 105 x 68
    (run / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match="pitchvision map"):
        analyze.analyze(run)


def test_analyze_a_run_made_without_a_video(tmp_path, capsys):
    run = synthetic.generate(tmp_path / "run", seconds=2, video=False)
    assert json.loads((run / "meta.json").read_text())["video"] is None
    summary = analyze.analyze(run, window_s=1)
    assert set(summary["possession_pct"]) == {"0", "1"}
    assert "Source video not found" in capsys.readouterr().err


def test_map_without_a_video_says_what_is_missing(tmp_path):
    from pitchvision.camera import remap
    run = synthetic.generate(tmp_path / "run", seconds=1, video=False)
    with pytest.raises(FileNotFoundError, match="--video"):
        remap(run)
