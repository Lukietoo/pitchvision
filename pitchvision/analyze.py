"""Run cleaning, stats and formations on a run folder.

Reads  <run>/tracks_raw.parquet + meta.json
Writes <run>/tracks.parquet, possession.parquet, events.parquet,
       players.csv, shape.parquet, formations.parquet, transitions.csv,
       summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from . import config as C
from . import formations, phases, stats, teams, tracks


def analyze(run_dir: str | Path, window_s: float = 10.0, min_players: int = 8) -> dict:
    run = Path(run_dir)
    meta = json.loads((run / "meta.json").read_text())
    fps = float(meta["fps"])
    if meta.get("pitch_m") != [C.PITCH_LENGTH, C.PITCH_WIDTH]:
        raise RuntimeError(f"These tracks were not mapped onto a {C.PITCH_LENGTH:g} x {C.PITCH_WIDTH:g} m pitch, "
                           f"so their positions would be wrong. Run `python -m pitchvision map {run_dir}` first.")

    raw = pd.read_parquet(run / "tracks_raw.parquet")
    # meta.json has "video": null when a run was made without one.
    places = (Path(meta.get("video") or ""), run / "video.mp4", run / (meta.get("source") or ""))
    video = next((p for p in places if p.is_file()), None)
    if video and set(C.BOX_COLUMNS) <= set(raw.columns):
        raw = teams.correct(raw, teams.shirt_colors(video, raw), fps)
    else:
        print("Source video not found: skipping the shirt colour check, so team labels may be less accurate.",
              file=sys.stderr)
    df = tracks.clean(raw, fps)
    if df.empty:
        raise RuntimeError("No detections had a pitch position. Check that the clip is a wide "
                           "broadcast view with field lines visible (meta.json: frames_with_homography).")
    df.to_parquet(run / "tracks.parquet", index=False)
    tracks.boxes(raw).to_parquet(run / "boxes.parquet", index=False)

    own = stats.ball_owner(df, fps=fps)
    own.to_parquet(run / "possession.parquet", index=False)
    events = stats.passes(own, df, fps)
    events.to_parquet(run / "events.parquet", index=False)
    players = stats.player_summary(df, fps)
    players.to_csv(run / "players.csv", index=False)
    stats.team_shape(df, fps).to_parquet(run / "shape.parquet", index=False)

    dirs = tracks.attack_direction(df)
    forms = formations.detect(df, own, dirs, fps, window_s=window_s, min_players=min_players)
    forms.to_parquet(run / "formations.parquet", index=False)
    formations.transitions(forms).to_csv(run / "transitions.csv", index=False)
    ph = phases.detect(df, own, dirs, fps)
    ph.to_parquet(run / "phases.parquet", index=False)

    poss = stats.possession_pct(own)
    summary = {
        "fps": fps,
        "seconds": meta["n_frames"] / fps,
        "attack_direction": {str(k): v for k, v in dirs.items()},
        "possession_pct": {str(k): round(v, 1) for k, v in poss.items()},
        "possession_coverage_pct": round(100 * int((own["possession_team"] >= 0).sum()) / max(1, meta["n_frames"]), 1),
        "passes": {str(t): int(((events["type"] == "pass") & (events["team"] == t)).sum()) for t in (0, 1)},
        "turnovers": int((events["type"] == "turnover").sum()),
        "formations": {str(t): formations.overall(forms, t) for t in (0, 1)},
        "phase_share_pct": phases.summary(ph),
        "top_distance": players.head(3)[["track_id", "team", "distance_m"]].round(1).to_dict("records")
        if not players.empty else [],
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
