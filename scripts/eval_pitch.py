"""Score the pitch mapping on SoccerNet clips, where every player's true position is known.

Get a split of SN-GSR-2025 (https://huggingface.co/datasets/SoccerNet/SN-GSR-2025), unzip it, then:
    python scripts/eval_pitch.py path/to/test
Runs the person and pitch models on 10 frames per clip, which is slow without a GPU.
Settings were chosen on `valid`, so only `test` gives a fair score.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pitchvision import camera, config as C  # noqa: E402
from pitchvision.extract import fit_homography, project  # noqa: E402

PEOPLE = (1, 2, 3)  # player, goalkeeper, referee


def read_clip(folder: Path, per_clip: int):
    """(game, [(frame number, image path, foot points, true positions)])"""
    label = json.loads((folder / "Labels-GameState.json").read_text())
    number = {im["image_id"]: int(im["file_name"][:6]) for im in label["images"]}
    wanted = {int(f): [] for f in np.linspace(1, len(number), per_clip + 2)[1:-1]}
    for a in label["annotations"]:
        f = number[a["image_id"]]
        if f in wanted and a["category_id"] in PEOPLE and a.get("bbox_pitch"):
            box, spot = a["bbox_image"], a["bbox_pitch"]
            wanted[f].append((box["x"] + box["w"] / 2, box["y"] + box["h"],
                              spot["x_bottom_middle"] + C.PITCH_LENGTH / 2,
                              spot["y_bottom_middle"] + C.PITCH_WIDTH / 2))
    frames = [(f, folder / "img1" / f"{f:06d}.jpg", np.array(p)[:, :2], np.array(p)[:, 2:])
              for f, p in wanted.items() if p]
    return label["info"]["game_id"], frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("split", type=Path)
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--per-clip", type=int, default=10)
    args = ap.parse_args()

    import supervision as sv
    from ultralytics import YOLO

    people_model = YOLO(str(args.models / "football-player-detection.pt")).to(args.device)
    pitch_model = YOLO(str(args.models / "football-pitch-detection.pt")).to(args.device)
    rows = []
    with ProcessPoolExecutor() as pool:
        for folder in sorted(p.parent for p in args.split.rglob("Labels-GameState.json")):
            game, frames = read_clip(folder, args.per_clip)
            fits, guesses = [], []
            for _, path, _, _ in frames:
                img = cv2.imread(str(path))
                found = sv.Detections.from_ultralytics(people_model(img, imgsz=1280, verbose=False)[0])
                kp = sv.KeyPoints.from_ultralytics(pitch_model(img, verbose=False)[0])
                fits.append(camera.FrameFit(img, found.xyxy[found.class_id != C.BALL_CLASS_ID]))
                guesses.append(fit_homography(kp.xy[0], kp.confidence[0]) if len(kp.xy) else None)
            solved = camera.solve_keyframes(fits, guesses, pool.map)
            for (f, _, feet, true), fit, guess, (_, q) in zip(frames, fits, guesses, solved):
                H = np.linalg.inv(camera.ground(camera.projection(q, fit.w, fit.h)))
                off = [np.nan if M is None else np.median(np.hypot(*(project(M, feet) - true).T))
                       for M in (guess, H)]
                rows.append((folder.name, game, f, *off, fit.miss(q)))
            print(folder.name, "typical miss", round(np.median([r[4] for r in rows[-len(frames):]]), 2), "m", flush=True)

    d = pd.DataFrame(rows, columns=["clip", "game", "frame", "keypoints", "camera", "miss"])
    kept = d["camera"].where(d["miss"] < camera.MAX_MISS)
    print(f"\n{d['clip'].nunique()} clips, {d['game'].nunique()} matches, {len(d)} frames")
    for name, off in (("keypoints only", d["keypoints"]), ("camera fit, all", d["camera"]), ("camera fit, kept", kept)):
        got = off.dropna()
        print(f"{name:18s} mapped {len(got) / len(d):5.1%}  median {got.median():5.2f} m  "
              + "  ".join(f"within {m} m {(got < m).mean():.1%}" for m in (1, 2, 5)))


if __name__ == "__main__":
    main()
