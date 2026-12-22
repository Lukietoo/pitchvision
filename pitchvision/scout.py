"""One-page scouting report over a season, as a self-contained HTML file.

Only aggregates per match go into the page, never raw events or freeze frames,
because the StatsBomb user agreement does not allow redistributing the data.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import pandas as pd

from . import season as S

HERE = Path(__file__).parent


def _side(actions: pd.DataFrame, shots: pd.DataFrame) -> dict:
    b = S.line_breaks(actions)
    passes = actions[(actions.kind == "Pass") & actions.open_play & actions.has_frame]
    chances = passes[passes.n_options > 0]
    lanes = b.groupby("lane").shot_soon.agg(["size", "sum"]).reindex(range(5), fill_value=0)
    return dict(xg=round(float(shots.xg.sum()), 3), shots=len(shots),
                breaks=lanes["size"].astype(int).tolist(), led=lanes["sum"].astype(int).tolist(),
                chances=len(chances), taken=int(chances.took_option.sum()))


def summarise(t: dict[str, pd.DataFrame], team: str) -> dict:
    A, sh, F = t["actions"], t["shots"], t["formations"]
    rows = []
    for m in t["matches"].sort_values("date").itertuples():
        if team not in (m.home, m.away):
            continue
        home = m.home == team
        a, s = A[A.match_id == m.match_id], sh[sh.match_id == m.match_id]
        # A few published 360 files carry ids that match no event, so positions can't be joined.
        tracked = bool(a.has_frame.any())
        f = F[(F.match_id == m.match_id) & (F.team != team)].groupby("formation").minutes.sum()
        rows.append(dict(
            date=m.date, week=int(m.week), opp=m.away if home else m.home, home=home, tracked=tracked,
            gf=int(m.home_score if home else m.away_score), ga=int(m.away_score if home else m.home_score),
            shape=f.idxmax(), us=_side(a[a.team == team], s[s.team == team]),
            them=_side(a[a.team != team], s[s.team != team])))
    f = F[F.team == team].groupby("formation").minutes.sum().sort_values(ascending=False)
    return dict(team=team, matches=rows,
                formations=[[k, round(v / f.sum(), 4)] for k, v in f.items()],
                passers=[[r.player, int(r.chances), int(r.taken)] for r in S.passers(A[A.team == team]).itertuples()],
                gap={k: S.gap_effect(S.gap_situations(A[sel])) for k, sel in
                     (("us", A.team == team), ("them", A.team != team))})


def write_report(folder: Path, team: str, out: Path) -> dict:
    d = summarise(S.load(folder), team)
    if not d["matches"]:
        raise SystemExit(f"No matches for {team!r} in {folder}")
    logo = base64.b64encode((HERE / "assets" / "statsbomb.png").read_bytes()).decode()
    page = (HERE / "assets" / "scout.html").read_text()
    data = json.dumps(d, ensure_ascii=False).replace("</", "<\\/")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page.replace("__LOGO__", logo).replace("__DATA__", data))
    return d
