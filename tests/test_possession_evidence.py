"""Ownership does not cross missing or unobserved footage."""
import numpy as np
import pandas as pd
import pytest

from pitchvision import stats, tracks


def clip(frames, ball_x, *, no_players=()):
    rows = []
    for f in frames:
        if f not in no_players:
            for tid, team, x in [(1, 0, 10), (2, 1, 50), (3, 0, 30)]:
                rows.append(dict(frame=f, track_id=tid, team=team, role="player", x=float(x), y=30.0))
        x = ball_x.get(f)
        if x is not None:
            rows.append(dict(frame=f, track_id=-1, team=-1, role="ball", x=float(x), y=30.0))
    return pd.DataFrame(rows)


def test_missing_ball_does_not_create_possession_or_turnover():
    ball = {**{f: 10 for f in range(5)}, **{f: 50 for f in range(495, 500)}}
    df = clip(range(500), ball)
    own = stats.ball_owner(df, fps=25)
    assert (own.loc[5:494, "possession_team"] == -1).all()
    assert stats.possession_pct(own) == {0: 50.0, 1: 50.0}
    assert stats.passes(own, df, 25).empty


def test_short_mapped_flight_is_counted_as_pass():
    df = clip(range(12), {**{f: 10 for f in range(4)}, 4: 20, 5: 20, **{f: 30 for f in range(6, 12)}})
    own = stats.ball_owner(df, fps=25)
    assert own["possession_team"].tolist() == [0] * 12
    events = stats.passes(own, df, 25)
    assert events["type"].tolist() == ["pass"]
    assert events.iloc[0]["flight_s"] == pytest.approx(3 / 25)


def test_distant_loose_ball_expires_at_configured_fps():
    df = clip(range(35), {**{f: 10 for f in range(3)}, **{f: 20 for f in range(3, 30)}, **{f: 50 for f in range(30, 35)}})
    own = stats.ball_owner(df, fps=10)
    assert own.loc[22, "possession_team"] == 0
    assert own.loc[23, "possession_team"] == -1
    assert stats.passes(own, df, 10).empty


def test_missing_frames_break_hold():
    df = clip([0, 1, 8, 9], {0: 10, 1: 10, 8: 10, 9: 10})
    own = stats.ball_owner(df, fps=25)
    assert (own["owner_track"] == -1).all()


def test_no_eligible_players_breaks_evidence():
    df = clip(range(12), {**{f: 10 for f in range(5)}, 5: 20, **{f: 50 for f in range(6, 12)}}, no_players={5})
    own = stats.ball_owner(df, fps=25)
    assert own.loc[5, "possession_team"] == -1
    assert stats.passes(own, df, 25).empty


def test_unmapped_attacking_direction_falls_back():
    df = pd.DataFrame(dict(role=["player", "player"], team=[0, 1], x=[np.nan, np.nan]))
    assert tracks.attack_direction(df) == {0: 1, 1: -1}
