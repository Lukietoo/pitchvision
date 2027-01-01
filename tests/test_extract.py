"""extract() end to end on the synthetic clip, with stand-ins for the three YOLO models.

The stand-ins answer from the synthetic ground truth: the player model returns
each drawn player's box and the pitch model returns the 32 pitch keypoints as
the synthetic camera sees them. Everything else is the real pipeline (ultralytics
results, supervision, ByteTrack, the homography fit, kit colours), so this
catches breakage in extract without a GPU or model downloads. It needs the
[extract] extra and is skipped without it.
"""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sports")
pytest.importorskip("supervision")
ultralytics = pytest.importorskip("ultralytics")
torch = pytest.importorskip("torch")

from ultralytics.engine.results import Results  # noqa: E402

from pitchvision import config as C  # noqa: E402
from pitchvision import extract as X  # noqa: E402
from pitchvision import synthetic  # noqa: E402
from pitchvision.fieldviz import recover_homographies  # noqa: E402

CLASS = {"player": C.PLAYER_CLASS_ID, "goalkeeper": C.GOALKEEPER_CLASS_ID, "referee": C.REFEREE_CLASS_ID}
N_FRAMES = 40


def fake_models(truth: pd.DataFrame):
    Hs = recover_homographies(truth)
    frame_no = {"i": -1}

    class FakeYOLO:
        def __init__(self, path):
            name = path.rsplit("/", 1)[-1]  # football-{player,ball,pitch}-detection.pt
            self.kind = name.split("-")[1]

        def to(self, device):
            return self

        def __call__(self, img, **kw):
            names = {v: k for k, v in CLASS.items()} | {C.BALL_CLASS_ID: "ball"}
            if self.kind == "pitch":  # called first for every frame
                frame_no["i"] += 1
                V = X._pitch_vertices_m()
                H = Hs.get(frame_no["i"])
                kp = np.zeros((1, len(V), 3), np.float32)
                if H is not None:
                    import cv2
                    xy = cv2.perspectiveTransform(V.reshape(-1, 1, 2), H).reshape(-1, 2)
                    inside = (xy[:, 0] > 1) & (xy[:, 0] < img.shape[1]) & (xy[:, 1] > 1) & (xy[:, 1] < img.shape[0])
                    kp[0, inside, :2] = xy[inside]
                    kp[0, inside, 2] = 0.9
                pitch_box = torch.tensor([[0, 0, img.shape[1], img.shape[0], 0.9, 0]], dtype=torch.float32)
                return [Results(img, "", {0: "pitch"}, boxes=pitch_box, keypoints=torch.from_numpy(kp))]
            if self.kind == "ball":
                return [Results(img, "", names, boxes=torch.zeros((0, 6)))]
            g = truth[(truth["frame"] == frame_no["i"]) & truth["role"].isin(list(CLASS))]
            boxes = np.column_stack([g[C.BOX_COLUMNS].to_numpy(), np.full(len(g), 0.9),
                                     g["role"].map(CLASS).to_numpy()]).astype(np.float32)
            return [Results(img, "", names, boxes=torch.from_numpy(boxes))]

    return FakeYOLO


@pytest.fixture(scope="module")
def extracted(tmp_path_factory):
    run = synthetic.generate(tmp_path_factory.mktemp("synth") / "run", seconds=2)
    truth = pd.read_parquet(run / "tracks_raw.parquet")
    mp = pytest.MonkeyPatch()
    mp.setattr(ultralytics, "YOLO", fake_models(truth))
    out = X.extract(run / "video.mp4", tmp_path_factory.mktemp("out") / "run", "models", device="cpu",
                    max_frames=N_FRAMES)
    mp.undo()
    return truth, out


def test_extract_writes_a_run_that_analyze_can_read(extracted):
    import json
    _, out = extracted
    meta = json.loads((out / "meta.json").read_text())
    assert meta["n_frames"] == N_FRAMES and meta["pitch_m"] == [C.PITCH_LENGTH, C.PITCH_WIDTH]
    assert meta["frames_with_homography"] == N_FRAMES
    raw = pd.read_parquet(out / "tracks_raw.parquet")
    assert list(raw.columns) == C.TRACK_COLUMNS + C.BOX_COLUMNS
    assert set(raw["role"]) <= {"player", "goalkeeper", "referee", "ball"}
    assert (out / "homography.npz").exists()


def test_extract_puts_players_where_they_are(extracted):
    truth, out = extracted
    raw = pd.read_parquet(out / "tracks_raw.parquet")
    players = raw[raw["role"] == "player"]
    assert len(players) > 0.5 * len(truth[(truth["role"] == "player") & (truth["frame"] < N_FRAMES)])
    key = ["frame", "bx1", "by1", "bx2", "by2"]
    def boxes_to_tenths(df):
        return df.astype({c: float for c in C.BOX_COLUMNS}).round({c: 1 for c in C.BOX_COLUMNS})
    true = boxes_to_tenths(truth[truth["role"] == "player"])
    merged = boxes_to_tenths(players).merge(true, on=key, suffixes=("", "_true"))
    assert len(merged) == len(players)  # every box came from the stand-in model
    err = np.hypot(merged["x"] - merged["x_true"], merged["y"] - merged["y_true"])
    assert err.median() < 0.1 and err.max() < 0.5  # metres

    # Kit colours split the players into the same two teams as the truth (labels may swap).
    # synthetic.py numbers team 0 from 1 and team 1 from 21; its "team" column has label noise.
    agree = (merged["team"] == (merged["track_id_true"] > 20)).mean()
    assert max(agree, 1 - agree) > 0.9
