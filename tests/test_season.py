import numpy as np
import pandas as pd
import pytest

from pitchvision import season as S


def test_widest_gap_ignores_midfielders():
    back = [[85, 10], [84, 22], [85, 42], [83, 55]]
    assert S.widest_gap(np.array(back + [[60, 32], [58, 20]], float)) == (20.0, 32.0)


def test_gap_is_filled_by_a_slightly_higher_defender():
    pts = np.array([[85, 10], [84, 22], [85, 42], [83, 55], [79, 32]], float)
    assert S.widest_gap(pts)[0] == 13.0


def test_back_line_needs_three_defenders():
    assert S.widest_gap(np.array([[85, 10], [84, 30], [60, 40]], float)) is None


def test_progressive_option_open_blocked_and_offside():
    ball = np.array([50.0, 34.0])
    opp = np.array([[58, 10], [60, 60], [62, 50], [80, 34]], float)
    open_man, offside = np.array([70.0, 34.0]), np.array([84.0, 30.0])
    assert S.progressive_options(ball, np.array([open_man, offside]), opp).tolist() == [open_man.tolist()]
    blocked = np.vstack([opp, [60, 35]])
    assert len(S.progressive_options(ball, open_man[None], blocked)) == 0


def test_lanes_run_left_to_right():
    assert S.lane_of([0, 20, 34, 45, 68]).tolist() == [0, 1, 2, 3, 4]


def test_line_breaks_need_completion_and_depth():
    row = dict(open_play=True, complete=True, x=60.0, ex=86.0, ey=34.0, line_x=80.0)
    a = pd.DataFrame([row, row | dict(complete=False), row | dict(ex=79.0), row | dict(line_x=np.nan),
                      row | dict(open_play=False)])
    assert S.line_breaks(a).index.tolist() == [0]


def test_gap_effect_removes_ball_zone_confounding():
    # Shots depend on the zone only; open gaps are common in the safe zone.
    rng = np.random.default_rng(1)
    n = 40000
    near = rng.random(n) < 0.5
    open_gap = rng.random(n) < np.where(near, 0.2, 0.8)
    g = pd.DataFrame(dict(match_id=rng.integers(0, 20, n), open_gap=open_gap,
                          shot_soon=rng.random(n) < np.where(near, 0.3, 0.05),
                          zone=pd.Categorical(np.where(near, "75-90", "45-60"), ["45-60", "60-75", "75-90"])))
    raw = g[g.open_gap].shot_soon.mean() - g[~g.open_gap].shot_soon.mean()
    assert raw < -0.1
    assert S.gap_effect(g, 50)["diff"] == pytest.approx(0, abs=0.015)
