# PitchVision

PitchVision takes a soccer broadcast clip, tracks the players and the ball, and draws the tactics on the pitch: formations, gaps in the back line, and which passes are open.

![Tactics drawn on a real broadcast clip](docs/demo_field.gif)

Amber boxes are gaps in the back line, white dashes are the last line, green lines are open passes and grey ones are blocked. The tint shows which team would reach that grass first.

There is also a [season report](https://luketo.dev/pitchvision-report) on Bayer Leverkusen's unbeaten 2023/24 league season. It uses StatsBomb event data, not video.

## Run it

This makes a fake match, so it needs no GPU or model downloads:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pitchvision synthetic runs/demo
python -m pitchvision analyze runs/demo
python -m pitchvision render runs/demo
streamlit run app/streamlit_app.py
```

For real footage:

```bash
bash scripts/setup_models.sh    # models and 3 sample clips
python -m pitchvision all data/0bfacc_0.mp4 --out runs/0bfacc --max-frames 750
python -m pitchvision render runs/0bfacc --style field --out runs/0bfacc/field.mp4
```

Tracking 30 seconds takes about 15 minutes on a Colab T4 and much longer on a CPU. The [Colab notebook](https://colab.research.google.com/github/Lukietoo/pitchvision/blob/main/notebooks/colab_pipeline.ipynb) does that part and gives you a `tracks.zip` to unzip into `runs/`.

`python -m pitchvision scout` rebuilds the season report (about 390 MB of downloads). If you tracked a clip with an older version, `python -m pitchvision map runs/<clip>` fixes its positions without a GPU. Tests run with `pytest -q`.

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
