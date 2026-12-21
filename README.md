# PitchVision

Turn a soccer broadcast clip into a tactical breakdown: every player tracked and mapped onto a top-down pitch, live possession and passes, each team's formation, and a pitch control map showing who owns the space.

![Showcase render](docs/demo_synthetic.gif)

*This GIF is the built-in synthetic match (`python -m pitchvision synthetic`), which fakes a broadcast camera so the renderer can be tested without a GPU. Real runs draw the same overlays on the real broadcast.*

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

**On Colab (GPU).** Open [`notebooks/colab_pipeline.ipynb`](notebooks/colab_pipeline.ipynb) in Colab, pick a T4 runtime, and run every cell. It downloads the pretrained models and sample clips, then runs the whole pipeline.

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
| `app/streamlit_app.py` | Dashboard |

## Limitations

- Broadcast cameras rarely show all 20 outfield players. A frame only counts toward a team's formation when at least 8 of its outfielders are visible, so tight camera shots give no label.
- Track IDs are tracker IDs, not jersey numbers, and they can swap when players cross.
- Attack direction is inferred per clip (the deeper team defends the left goal), so a clip that spans half time will be wrong.
- Pitch control ignores player velocity limits beyond a simple max speed and treats every player the same.

## Tests

```bash
pytest -q
```

The tests cover template matching, pitch control, distance and speed, ball interpolation, the homography, and an end-to-end synthetic run whose known formations (4-4-2 vs 4-3-3) must come back out.

## Credits

Pretrained models and sample clips are from [roboflow/sports](https://github.com/roboflow/sports) (MIT). The formation approach follows [Shaw and Glickman](https://sportperformanceanalysis.com/article/a-new-way-of-classifying-team-formations-in-football). Test data is from [SoccerNet Game State Reconstruction](https://github.com/SoccerNet/sn-gamestate).
