"""Season scouting from StatsBomb open data (events + 360 freeze frames).

The video pipeline sees a few seconds of one match. This module runs the same
ideas (back-line gaps, open passing lanes) over a whole season of event data,
where a freeze frame lists the players in camera view at each event.

Coordinates are metres on a 105 x 68 pitch. StatsBomb flips every event so the
acting team attacks towards +x, and y runs from the attacker's left touchline
(0) to their right (68).

The raw data may not be redistributed (see the StatsBomb user agreement), so it
stays in the git-ignored data/ folder and only aggregates are published.
"""
from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
L, W = 105.0, 68.0
SX, SY = L / 120.0, W / 80.0

LINE_DEPTH_M = 8.0    # defenders this close to the second-deepest one form the back line
GAP_MIN_M, GAP_MAX_M = 10.0, 25.0
LANE_M = 2.0          # an opponent this close to a pass line blocks it
LANE_MIN_M, LANE_MAX_M = 5.0, 35.0
BYPASS_MIN = 3        # a progressive option leaves at least this many opponents behind
TAKEN_M = 5.0         # a pass ending this close to an option counts as taking it
SHOT_WINDOW_S = 15.0
SET_PIECES = {"Corner", "Free Kick", "Throw-in", "Goal Kick", "Kick Off"}
LANES = ["left wing", "left half-space", "centre", "right half-space", "right wing"]


# ---------- data ----------

def download(out: Path, competition: int = 9, season: int = 281) -> Path:
    """Fetch every match with 360 data. Files already on disk are kept."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def get(url: str, dst: Path):
        if dst.exists():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dst)

    get(f"{BASE}/matches/{competition}/{season}.json", out / "matches.json")
    ids = [m["match_id"] for m in json.loads((out / "matches.json").read_text())
           if m.get("match_status_360") == "available"]
    jobs = [(f"{BASE}/{k}/{i}.json", out / k / f"{i}.json") for i in ids for k in ("events", "three-sixty")]
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda j: get(*j), jobs))
    return out


def lane_of(y) -> np.ndarray:
    """Vertical fifth of the pitch, 0 = attacker's left wing."""
    return np.clip((np.asarray(y, float) / W * 5).astype(int), 0, 4)


def _seconds(e: dict) -> float:
    h, m, s = e["timestamp"].split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def _xy(loc) -> np.ndarray:
    return np.array([loc[0] * SX, loc[1] * SY])


# ---------- geometry ----------

def back_line(opp: np.ndarray) -> np.ndarray:
    """Defenders in the last line, sorted left to right. opp is (n, 2), outfield only."""
    if len(opp) < 3:
        return np.empty((0, 2))
    second = np.sort(opp[:, 0])[-2]
    line = opp[opp[:, 0] >= second - LINE_DEPTH_M]
    return line[np.argsort(line[:, 1])] if len(line) >= 3 else np.empty((0, 2))


def widest_gap(opp: np.ndarray) -> tuple[float, float] | None:
    """(width in metres, y of its middle) of the widest space between neighbours."""
    line = back_line(opp)
    if len(line) < 3:
        return None
    d = np.diff(line[:, 1])
    i = int(np.argmax(d))
    return float(d[i]), float(line[i:i + 2, 1].mean())


def lane_blocked(a: np.ndarray, b: np.ndarray, opp: np.ndarray) -> bool:
    if len(opp) == 0:
        return False
    ab = b - a
    t = np.clip((opp - a) @ ab / max(ab @ ab, 1e-9), 0, 1)
    return bool(np.linalg.norm(opp - (a + t[:, None] * ab), axis=1).min() < LANE_M)


def progressive_options(ball: np.ndarray, mates: np.ndarray, opp: np.ndarray) -> np.ndarray:
    """Team-mates reachable by an open lane that takes BYPASS_MIN+ opponents out of the game."""
    keep = []
    offside = max(np.sort(opp[:, 0])[-1] if len(opp) else L, ball[0], L / 2)
    for m in mates:
        d = np.linalg.norm(m - ball)
        if not LANE_MIN_M <= d <= LANE_MAX_M or m[0] > offside:
            continue
        bypassed = int(((opp[:, 0] > ball[0]) & (opp[:, 0] < m[0])).sum())
        if bypassed >= BYPASS_MIN and not lane_blocked(ball, m, opp):
            keep.append(m)
    return np.array(keep).reshape(-1, 2)


# ---------- tables ----------

def parse_match(m: dict, folder: Path) -> dict[str, list[dict]]:
    mid = m["match_id"]
    events = json.loads((folder / "events" / f"{mid}.json").read_text())
    frames = {f["event_uuid"]: f for f in json.loads((folder / "three-sixty" / f"{mid}.json").read_text())}
    out: dict[str, list[dict]] = {"actions": [], "shots": [], "formations": []}
    shots = [(e["period"], e["possession"], e["team"]["name"], _seconds(e)) for e in events
             if e["type"]["name"] == "Shot"]
    end = {p: max(_seconds(e) for e in events if e["period"] == p) for p in {e["period"] for e in events}}
    current: dict[str, tuple] = {}

    def close(team, period, t):
        if team in current:
            form, p0, t0 = current[team]
            mins = (t - t0) if p0 == period else (end[p0] - t0) + sum(end[p] for p in range(p0 + 1, period)) + t
            out["formations"].append(dict(match_id=mid, team=team, formation=form, minutes=mins / 60))

    for e in events:
        kind, team = e["type"]["name"], e["team"]["name"]
        base = dict(match_id=mid, event_id=e["id"], team=team, period=e["period"], minute=e["minute"],
                    second=e["second"], possession=e["possession"], pattern=e["play_pattern"]["name"],
                    player=e.get("player", {}).get("name"))
        if kind in ("Starting XI", "Tactical Shift"):
            t = _seconds(e)
            close(team, e["period"], t)
            current[team] = (str(e["tactics"]["formation"]), e["period"], t)
        elif kind == "Shot":
            x, y = _xy(e["location"])
            s = e["shot"]
            out["shots"].append(base | dict(x=x, y=y, xg=s["statsbomb_xg"], goal=s["outcome"]["name"] == "Goal",
                                            penalty=s["type"]["name"] == "Penalty"))
        elif kind in ("Pass", "Carry"):
            a = _xy(e["location"])
            b = _xy(e[kind.lower()]["end_location"])
            sub = e.get("pass", {})
            t = _seconds(e)
            row = base | dict(
                kind=kind, x=a[0], y=a[1], ex=b[0], ey=b[1],
                complete=kind == "Carry" or "outcome" not in sub,
                open_play=sub.get("type", {}).get("name") not in SET_PIECES,
                shot_soon=any(p == e["period"] and q == e["possession"] and tm == team and 0 <= ts - t <= SHOT_WINDOW_S
                              for p, q, tm, ts in shots),
                has_frame=False, line_x=np.nan, gap=np.nan, gap_y=np.nan, n_options=0, took_option=False)
            f = frames.get(e["id"])
            if f:
                ff = f["freeze_frame"]
                opp = np.array([_xy(p["location"]) for p in ff if not p["teammate"] and not p["keeper"]]).reshape(-1, 2)
                mates = np.array([_xy(p["location"]) for p in ff if p["teammate"] and not p["actor"]
                                  and not p["keeper"]]).reshape(-1, 2)
                row["has_frame"] = True
                line = back_line(opp)
                if len(line) and a[0] < np.sort(opp[:, 0])[-2]:  # the line is still between ball and goal
                    row["line_x"] = float(np.sort(opp[:, 0])[-2])
                    row["gap"], row["gap_y"] = widest_gap(opp)
                if kind == "Pass":
                    opts = progressive_options(a, mates, opp)
                    row["n_options"] = len(opts)
                    row["took_option"] = bool(len(opts) and np.linalg.norm(opts - b, axis=1).min() < TAKEN_M)
            out["actions"].append(row)
    last = max(end)
    for team in list(current):
        close(team, last, end[last])
    return out


def build(folder: Path) -> dict[str, pd.DataFrame]:
    folder = Path(folder)
    matches = json.loads((folder / "matches.json").read_text())
    acc: dict[str, list] = {"actions": [], "shots": [], "formations": []}
    with ProcessPoolExecutor() as ex:
        for part in ex.map(parse_match, matches, [folder] * len(matches)):
            for k, v in part.items():
                acc[k] += v
    t = {k: pd.DataFrame(v) for k, v in acc.items()}
    t["matches"] = pd.DataFrame([dict(
        match_id=m["match_id"], date=m["match_date"], week=m["match_week"],
        home=m["home_team"]["home_team_name"], away=m["away_team"]["away_team_name"],
        home_score=m["home_score"], away_score=m["away_score"]) for m in matches]).sort_values("date")
    for k, df in t.items():
        df.to_parquet(folder / f"{k}.parquet", index=False)
    return t


def load(folder: Path) -> dict[str, pd.DataFrame]:
    return {k: pd.read_parquet(Path(folder) / f"{k}.parquet") for k in ("matches", "actions", "shots", "formations")}


# ---------- questions ----------

def gap_situations(actions: pd.DataFrame) -> pd.DataFrame:
    """Open-play moments with the ball in midfield or the attacking third and a readable back line."""
    a = actions[actions.open_play & actions.gap.notna() & actions.x.between(45, 90)].copy()
    a["open_gap"] = a.gap.between(GAP_MIN_M, GAP_MAX_M)
    a["zone"] = pd.cut(a.x, [45, 60, 75, 90], labels=["45-60", "60-75", "75-90"], include_lowest=True)
    a["lane"] = lane_of(a.gap_y)
    return a


def gap_effect(g: pd.DataFrame, n_boot: int = 500, seed: int = 0) -> dict:
    """Shot-within-15 s rate with and without an open gap, weighted to the same ball zones.

    Actions in one possession are not independent, so the interval resamples matches.
    """
    c = g.groupby(["match_id", "zone", "open_gap"], observed=False).shot_soon.agg(["sum", "count"])
    ids = g.match_id.unique()
    idx = pd.MultiIndex.from_product([ids, g.zone.cat.categories, [False, True]])
    cube = c.reindex(idx, fill_value=0).to_numpy(float).reshape(len(ids), -1, 2, 2)

    def rates(k):
        s = cube[k].sum(axis=0)
        n = s[:, :, 1]
        w = n.sum(axis=1) / n.sum()
        r = np.divide(s[:, :, 0], n, out=np.zeros_like(n), where=n > 0)
        return w @ r
    no, yes = rates(np.arange(len(ids)))
    rng = np.random.default_rng(seed)
    boot = [np.subtract(*rates(rng.integers(0, len(ids), len(ids)))[::-1]) for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(n=len(g), share_open=float(g.open_gap.mean()), rate_open=float(yes), rate_closed=float(no),
                diff=float(yes - no), lo=float(lo), hi=float(hi))


def passers(actions: pd.DataFrame, min_chances: int = 50) -> pd.DataFrame:
    p = actions[(actions.kind == "Pass") & actions.open_play & actions.has_frame & (actions.n_options > 0)]
    t = p.groupby("player").agg(chances=("took_option", "size"), taken=("took_option", "sum"),
                                backward=("ex", lambda s: (s < p.loc[s.index, "x"]).mean()))
    t["taken_pct"] = t.taken / t.chances
    return t[t.chances >= min_chances].sort_values("taken_pct", ascending=False).reset_index()


def entries(actions: pd.DataFrame) -> pd.Series:
    """Share of completed open-play moves into the final third, by the lane they enter."""
    e = actions[actions.open_play & actions.complete & (actions.x < 70) & (actions.ex >= 70)]
    return pd.Series(lane_of(e.ey)).value_counts(normalize=True).reindex(range(5), fill_value=0)


def line_breaks(actions: pd.DataFrame) -> pd.DataFrame:
    """Completed open-play moves that end beyond the second-deepest visible defender."""
    b = actions[actions.open_play & actions.complete & actions.x.between(45, 90) & (actions.ex > actions.line_x)].copy()
    b["lane"] = lane_of(b.ey)
    return b
