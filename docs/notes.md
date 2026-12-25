# PitchVision notes

Methods, numbers and limits. Start with the [README](../README.md).

## Results on real footage

Run on the first 30 s of the three [roboflow/sports](https://github.com/roboflow/sports) sample clips (2,250 frames at 1080p) on a Colab T4:

| | |
| --- | --- |
| Frames with a pitch mapping | 2,250 / 2,250 |
| GPU extraction speed | about 1.2 s per frame (15 min per 30 s clip) |
| Analysis + rendering on a laptop CPU | about 1.5 min per clip |

| Clip | Possession (A / B) | Formations (A / B) | Passes (A / B) | Turnovers |
| --- | --- | --- | --- | --- |
| `0bfacc_0` | 0% / 100% | 5-3-2 / 3-4-3 | 0 / 10 | 1 |
| `2e57b9_0` | 84% / 16% | 4-2-3-1 / 4-1-4-1 | 4 / 0 | 3 |
| `08fd33_0` | 38% / 62% | 3-4-3 / 3-4-3 | 4 / 5 | 3 |

These are raw pipeline outputs with no hand labels to score them against, so treat them as plausible rather than verified. The formation labels are the shakiest part (see Limitations).

Team labels are the one part checked by hand, on 51,260 player boxes from these clips (`python scripts/eval_teams.py`). The wrong team dropped from 1.41% of boxes to 0.08% once `analyze` started checking shirt colours. The rules were tuned on the same clips, so this is not a held-out score.

**Pitch size matters.** The keypoints are mapped onto a 105 x 68 m pitch. Hiding one visible pitch keypoint at a time and predicting it from the others, on every tenth frame, gives this typical (median) miss:

| Clip | 120 x 70 m, 20.15 m box (sports default) | 120 x 70 m, 16.5 m box | 105 x 68 m, 16.5 m box |
| --- | --- | --- | --- |
| `0bfacc_0` | 1.20 m | 2.39 m | 0.69 m |
| `2e57b9_0` | 1.28 m | 1.97 m | 0.60 m |
| `08fd33_0` | 1.58 m | 2.14 m | 0.90 m |

Correcting only the box made it worse, because the box no longer matched the oversized pitch. 105 x 68 m is the common professional size, not a measurement of these stadiums.

![Still frame, field style](field_still.jpg)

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

<img src="../pitchvision/assets/statsbomb.png" alt="StatsBomb" width="240">

## What it does

| Output | How |
| --- | --- |
| Player, keeper, referee and ball tracks | Pretrained YOLO models from [roboflow/sports](https://github.com/roboflow/sports), ByteTrack via [supervision](https://github.com/roboflow/supervision), ball detection on 640 px tiles |
| Team assignment | SigLIP embeddings of jersey crops, UMAP, KMeans (2 clusters), then a vote per track. A track is cut where shirt colour and team label both change for good, which happens when two players swap IDs |
| Pitch coordinates in metres | 32 pitch keypoints per frame, RANSAC homography, bottom-center of each box projected onto a 105 x 68 m pitch |
| Distance, top speed, heatmaps | Smoothed tracks; speeds over 36 km/h are treated as tracker jumps |
| Possession, passes, turnovers | Ball owner = nearest player within 2 m, held for at least 3 frames; owner changes inside a team are passes |
| Formations | Every 0.2 s, the visible outfielders' shape is normalised and matched with the Hungarian algorithm against 8 templates (4-4-2, 4-3-3, 4-2-3-1, 4-1-4-1, 3-5-2, 3-4-3, 5-3-2, 4-5-1); each 10 s window takes the most common label, split into in and out of possession |
| Pitch control | Time-to-intercept model (reaction time + max speed, after Spearman 2018), logistic in the arrival-time gap |
| Showcase video, `overlay` style (default) | The broadcast at native size with team ellipses, track ids, live speed (km/h) and distance (m) under each player, a marker on the ball and on the player who has it, a team ball control box, formation tags and a radar with formation lines and pitch control |
| Showcase video, `dashboard` style | 1920 x 1080: overlaid broadcast, full minimap, live stats panel, formations and event feed (`--style dashboard`) |
| Showcase video, `playbook` style | Broadcast beside a card per team: detected formation, live positions over the textbook template, phase of play (build-up, progression, final third, high press, mid block, low block) and block metrics (`--style playbook`) |
| Showcase video, `field` style | Analysis drawn on the grass itself through the per-frame homography: pitch control tint, the defending team's unit lines, gaps over 10 m between neighbouring defenders, space between the lines, the last line, and passing lanes from the ball carrier (open, blocked by an opponent within 2 m, and the most forward open one) (`--style field`) |
| Dashboard | Streamlit: video, pitch control scrubber, formation tables, player heatmaps, events |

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
| `pitchvision/teams.py` | Shirt colours, fixing teams after ID swaps |
| `pitchvision/tracks.py` | Smoothing, ball gap interpolation |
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
- Track IDs are tracker IDs, not jersey numbers, and they can swap when players cross. The team is corrected afterwards only if the source video is there and the kits differ clearly in colour.
- Attack direction is inferred per clip (the deeper team defends the left goal), so a clip that spans half time will be wrong.
- Pitch control ignores player velocity limits beyond a simple max speed and treats every player the same.
- Formation labels on a 30 s broadcast clip are noisy. The camera shows part of the pitch, so the matcher often sees 8 or 9 outfielders, and neighbouring templates (5-3-2 vs 3-4-3, for example) can swap between windows.
- Gaps and passing lanes are geometry only: a gap is two level defenders 10 to 25 m apart, and a lane is blocked if an opponent is within 2 m of the straight line. Neither knows about body orientation or pressure.
