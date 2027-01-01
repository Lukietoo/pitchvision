# PitchVision

PitchVision takes a soccer broadcast clip, tracks the players and the ball, and draws the tactics on the pitch: formations, gaps in the back line, and which passes are open.

![Tactics drawn on a real broadcast clip](docs/demo_field.gif)

Amber boxes are gaps in the back line, white dashes are the last line, green lines are open passes and grey ones are blocked. The tint shows which team would reach that grass first.

There is also a [season report](https://luketo.dev/pitchvision-report) on Bayer Leverkusen's unbeaten 2023/24 league season. It uses StatsBomb event data, not video.

## Run it

Needs Python 3.11 or newer. Install from a clone, with the dashboard extra:

```bash
git clone https://github.com/Lukietoo/pitchvision.git && cd pitchvision
python -m venv .venv && source .venv/bin/activate
pip install ".[app]"
```

This makes a fake 60 s match, so it needs no GPU or model downloads (about 3 minutes on a 4-core CPU):

```bash
pitchvision synthetic runs/demo               # fake tracks + a broadcast-style video
pitchvision analyze runs/demo                 # possession, passes, formations, phases
pitchvision render runs/demo --style field    # writes runs/demo/showcase.mp4
streamlit run app/streamlit_app.py            # dashboard over every run in runs/
```

`python -m pitchvision ...` works the same as `pitchvision ...`. Each command has `--help`.

A run folder ends up with:

- `summary.json`: the headline numbers (also printed by `analyze`)
- `tracks.parquet`: one row per player per frame, in metres on a 105 x 68 m pitch
- `events.parquet`, `possession.parquet`, `formations.parquet`, `phases.parquet`, `shape.parquet`, `players.csv`
- `showcase.mp4`: the rendered clip. `--style` picks `overlay` (default), `dashboard`, `playbook` or `field`; `--start` and `--end` take frame numbers.

For real footage, add the detection extra (it pulls PyTorch and ultralytics):

```bash
pip install ".[extract]"
bash scripts/setup_models.sh    # models and 3 sample clips
pitchvision all data/0bfacc_0.mp4 --out runs/0bfacc --max-frames 750 --device cpu
pitchvision render runs/0bfacc --style field --out runs/0bfacc/field.mp4
```

`--device` defaults to `cuda`; use `cpu` on a machine without an NVIDIA GPU.
Tracking 30 seconds takes about 15 minutes on a Colab T4 and much longer on a CPU. The [Colab notebook](https://colab.research.google.com/github/Lukietoo/pitchvision/blob/main/notebooks/colab_pipeline.ipynb) does that part and gives you a `tracks.zip` to unzip into `runs/`.

`pitchvision scout` rebuilds the season report (about 390 MB of downloads). If you tracked a clip with an older version, `pitchvision map runs/<clip>` fixes its positions without a GPU.

## Tests

```bash
pip install ".[test]"
pytest -q
```

The suite runs on a CPU in about 3 minutes and downloads nothing. Three homography tests need `sports` and are skipped without it; `pip install --no-deps "sports @ git+https://github.com/roboflow/sports.git"` adds it without PyTorch. `pip install ".[all]"` installs everything, the same set as `requirements.txt`.

## What doesn't work well

- Player positions are typically about half a metre off, checked on 49 [SoccerNet](https://github.com/SoccerNet/sn-gamestate) clips from three matches. About a quarter of those frames got no positions, because the pitch lines couldn't be matched well enough. The hardest match lost almost half.
- Teams are told apart by shirt colour. That was right for 98% of players on the same clips, but two similar kits would confuse it.
- Formation labels are the weakest part. The camera rarely shows everyone, so 5-3-2 and 3-4-3 get mixed up.
- Track IDs can swap when players cross. `analyze` corrects the team when that happens, but it needs the source video and two kits with clearly different colours.
- A clip that spans half time will get the attack direction wrong.

How each step works, and the numbers from each clip, are in [docs/notes.md](docs/notes.md).

## Credits

Models and sample clips are from [roboflow/sports](https://github.com/roboflow/sports) (MIT). Formations follow Shaw and Glickman (2019) and pitch control follows Spearman (2018). Player positions are checked against [SoccerNet](https://github.com/SoccerNet/sn-gamestate) labels, and the notebook can pull a clip from it.

Season data source: StatsBomb. Its terms don't allow sharing the raw data, so it isn't in this repo.

<img src="pitchvision/assets/statsbomb.png" alt="StatsBomb" width="200">
