# PitchVision

Turn a soccer broadcast clip into a tactical breakdown: every player tracked and mapped onto a top-down pitch, live possession and passes, each team's formation, and a pitch control map showing who owns the space.

![Field-style analysis on a real broadcast clip](docs/demo_field.gif)

*Real broadcast footage, `field` style. Each team's shape and phase of play, gaps in the back line (amber), the last line (white dashes), and passing lanes from the ball carrier (green = open, grey = blocked by an opponent within 2 m). Pitch control is tinted onto the grass in each team's kit colour.*

## Results on real footage

Run on the first 30 s of the three [roboflow/sports](https://github.com/roboflow/sports) sample clips (2,250 frames at 1080p) on a Colab T4:

| | |
| --- | --- |
| Frames with a pitch mapping | 2,250 / 2,250 |
| GPU extraction speed | about 1.2 s per frame (15 min per 30 s clip) |
| Analysis + rendering on a laptop CPU | about 1.5 min per clip |

| Clip | Possession (A / B) | Formations (A / B) | Passes (A / B) | Turnovers |
| --- | --- | --- | --- | --- |
| `0bfacc_0` | 0% / 100% | 4-4-2 / 3-4-3 | 0 / 10 | 1 |
| `2e57b9_0` | 76% / 24% | 4-2-3-1 / 5-3-2 | 3 / 1 | 3 |
| `08fd33_0` | 38% / 62% | 5-3-2 / 3-4-3 | 4 / 5 | 3 |

These are raw pipeline outputs with no hand labels to score them against, so treat them as plausible rather than verified. The formation labels are the shakiest part (see Limitations).

![Still frame, field style](docs/field_still.jpg)

## Season scouting

The video pipeline covers seconds of a match. `scout` asks similar tactical questions over a season, using StatsBomb open data (not video): [the report](https://luketo.dev/pitchvision-report) covers Bayer Leverkusen's unbeaten 2023/24 Bundesliga season.

```bash
python -m pitchvision scout    # downloads about 390 MB once, then writes runs/scout/leverkusen.html
```

- **Data:** 34 matches and 71,583 passes and carries. Player positions can be used in 31 matches; in the other three, the published position file does not match the events.
- **Past the back line:** Leverkusen did it 1,632 times to their opponents' 847. A quarter of theirs led to a shot within 15 s, and almost half of those through the centre did.
- **Wide gaps did not predict shots.** Moments with a 10 to 25 m gap between neighbouring defenders led to a shot slightly less often (8.5% against 10.6%, matched on ball position). The `field` video style draws those gaps, so treat them as a description of the shape, not a sign of danger.
- **Limits:** only players in camera view are recorded, the results are patterns and not causes, and a single opponent means at most two matches.

Data source: StatsBomb. Raw data is not included here because its user agreement does not allow redistribution.

<img src="pitchvision/assets/statsbomb.png" alt="StatsBomb" width="240">

## What it does

| Output | How |
| --- | --- |
| Player, keeper, referee and ball tracks | Pretrained YOLO models from [roboflow/sports](https://github.com/roboflow/sports), ByteTrack via [supervision](https://github.com/roboflow/supervision), ball detection on 640 px tiles |
| Team assignment | SigLIP embeddings of jersey crops, UMAP, KMeans (2 clusters), then a majority vote per track |
| Pitch coordinates in metres | 32 pitch keypoints per frame, RANSAC homography, bottom-center of each box projected onto a 120 x 70 m pitch |
| Distance, top speed, heatmaps | Smoothed tracks; speeds over 36 km/h are treated as tracker jumps |
| Possession, passes, turnovers | Ball owner = nearest player within 2 m, held for at least 3 frames; owner changes inside a team are passes |
| Formations | Every 0.2 s, the visible outfielders' shape is normalised and matched with the Hungarian algorithm against 8 templates (4-4-2, 4-3-3, 4-2-3-1, 4-1-4-1, 3-5-2, 3-4-3, 5-3-2, 4-5-1); each 10 s window takes the most common label, split into in and out of possession |
| Pitch control | Time-to-intercept model (reaction time + max speed, after Spearman 2018), logistic in the arrival-time gap |
| Showcase video, `overlay` style (default) | The broadcast at native size with team ellipses, track ids, live speed (km/h) and distance (m) under each player, a marker on the ball and on the player who has it, a team ball control box, formation tags and a radar with formation lines and pitch control |
| Showcase video, `dashboard` style | 1920 x 1080: overlaid broadcast, full minimap, live stats panel, formations and event feed (`--style dashboard`) |
| Showcase video, `playbook` style | Broadcast beside a card per team: detected formation, live positions over the textbook template, phase of play (build-up, progression, final third, high press, mid block, low block) and block metrics (`--style playbook`) |
| Showcase video, `field` style | Analysis drawn on the grass itself through the per-frame homography: pitch control tint, the defending team's unit lines, gaps over 10 m between neighbouring defenders, space between the lines, the last line, and passing lanes from the ball carrier (open, blocked by an opponent within 2 m, and the most forward open one) (`--style field`) |
| Dashboard | Streamlit: video, pitch control scrubber, formation tables, player heatmaps, events |

## Quick start

**On Colab (GPU).** [Open the notebook in Colab](https://colab.research.google.com/github/Lukietoo/pitchvision/blob/main/notebooks/colab_pipeline.ipynb), pick a T4 runtime, and run cells 1 to 5. It downloads the pretrained models and sample clips, tracks 30 s of each clip and downloads `tracks.zip` (a few MB). Unzip it into `runs/` locally to analyse and render.

**Locally (no GPU needed for analysis, rendering and the dashboard).**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Try everything on synthetic data first
python -m pitchvision synthetic runs/demo
python -m pitchvision analyze runs/demo
python -m pitchvision render runs/demo
streamlit run app/streamlit_app.py
```

**Real footage.**

```bash
bash scripts/setup_models.sh                      # models + 3 sample clips
python -m pitchvision all data/0bfacc_0.mp4 --out runs/0bfacc --max-frames 750
python -m pitchvision render runs/0bfacc --style field --out runs/0bfacc/field.mp4
```

`extract` works on a CPU (`--device cpu`), just slowly. On Apple Silicon try `--device mps`.

## Pipeline

```
video ──> detect (YOLO) ──> track (ByteTrack) ──> teams (SigLIP + KMeans) ──> pitch homography
                                                                                    │
showcase.mp4 <── render <── formations, pitch control, stats <── tracks.parquet <───┘
```

Every stage after `extract` reads one table, `tracks.parquet`, with columns `frame, t, track_id, role, team, x, y` (metres). That split is deliberate: the GPU part runs once, and everything else reruns in seconds.

| Module | Role |
| --- | --- |
| `pitchvision/extract.py` | Video to raw tracks with image boxes and pitch positions (GPU) |
| `pitchvision/tracks.py` | Team vote, smoothing, ball gap interpolation |
| `pitchvision/stats.py` | Distance, speed, heatmaps, possession, passes, team shape |
| `pitchvision/formations.py` | Template matching, roles, shape transitions |
| `pitchvision/pitch_control.py` | Vectorised pitch control on a 48 x 28 grid |
| `pitchvision/render.py` | Showcase video, overlay and dashboard styles |
| `pitchvision/playbook.py` | Playbook style |
| `pitchvision/fieldviz.py` | Field style (on-pitch analysis) |
| `pitchvision/phases.py` | Phase of play per team |
| `pitchvision/season.py` | Season data: back line, breaks, open passes, gap test |
| `pitchvision/scout.py` | One-page scouting report |
| `app/streamlit_app.py` | Dashboard |

## Limitations

- Broadcast cameras rarely show all 20 outfield players. A frame only counts toward a team's formation when at least 8 of its outfielders are visible, so tight camera shots give no label.
- Track IDs are tracker IDs, not jersey numbers, and they can swap when players cross.
- Attack direction is inferred per clip (the deeper team defends the left goal), so a clip that spans half time will be wrong.
- Pitch control ignores player velocity limits beyond a simple max speed and treats every player the same.
- Formation labels on a 30 s broadcast clip are noisy. The camera shows part of the pitch, so the matcher often sees 8 or 9 outfielders, and neighbouring templates (5-3-2 vs 3-4-3, for example) can swap between windows.
- Gaps and passing lanes are geometry only: a gap is two level defenders 10 to 25 m apart, and a lane is blocked if an opponent is within 2 m of the straight line. Neither knows about body orientation or pressure.

## Tests

```bash
pytest -q
```

33 tests cover template matching, pitch control, distance and speed, ball interpolation, the homography (including recovering the camera from tracks), phases, every render style, and an end-to-end synthetic run whose known formations (4-4-2 vs 4-3-3) must come back out. `python -m pitchvision synthetic runs/demo` makes a fake match with a moving broadcast camera, so everything after extraction can be tried without a GPU.

## Credits

Pretrained models and sample clips are from [roboflow/sports](https://github.com/roboflow/sports) (MIT). The formation approach follows Shaw and Glickman, *Dynamic analysis of team strategy in professional football* (2019). Pitch control follows Spearman, *Beyond Expected Goals* (2018). The Colab notebook can optionally pull a clip from [SoccerNet Game State Reconstruction](https://github.com/SoccerNet/sn-gamestate).
