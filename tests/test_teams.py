import numpy as np
import pandas as pd

from pitchvision import teams

FPS = 25.0
RED, WHITE, BLACK, GREEN = (100, 180, 160), (230, 128, 128), (30, 128, 128), (150, 80, 180)


def track(tid, team, color, x, frames=range(200), role="player"):
    f = np.array(frames)
    n = len(f)
    return pd.DataFrame(dict(frame=f, t=f / FPS, track_id=tid, role=role, team=team, x=np.broadcast_to(x, n).astype(float),
                             y=30.0, shirt_l=color[0], shirt_a=color[1], shirt_b=color[2]))


def run(*parts):
    raw = pd.concat(parts, ignore_index=True)
    rng = np.random.default_rng(0)
    raw[teams.COLOR] = raw[teams.COLOR] + rng.normal(0, 4, (len(raw), 3))
    return teams.correct(raw.drop(columns=teams.COLOR), raw[teams.COLOR], FPS)


def squad():
    return [track(i, 0, RED, 40 + i) for i in range(1, 5)] + [track(i, 1, WHITE, 60 + i) for i in range(5, 9)]


def swapped_pair():
    """Two opponents cross at frame 80 and the tracker trades their ids."""
    a, b = range(80), range(80, 200)
    return [track(20, 0, RED, 50, a), track(20, 1, WHITE, 50, b), track(21, 1, WHITE, 50, a), track(21, 0, RED, 50, b)]


def test_swapped_ids_go_back_to_their_players():
    out = run(*squad(), *swapped_pair())
    for tid, team in ((20, 0), (21, 1)):
        g = out[out.track_id == tid]
        assert len(g) == 200 and set(g.team) == {team}


def test_track_that_jumps_onto_another_player_joins_the_old_track():
    out = run(*squad(), track(20, 0, RED, 50, range(100)), track(20, 1, WHITE, 51, range(100, 200)),
              track(21, 1, WHITE, 51, range(100)))
    assert set(out[(out.frame < 100) & (out.track_id == 20)].team) == {0}
    assert (out.track_id == 21).sum() == 200


def test_colour_alone_does_not_cut_a_track():
    # A big white back number: the shirt patch reads white while the team label stays right.
    out = run(*squad(), track(20, 0, RED, 50, range(80)), track(20, 0, WHITE, 50, range(80, 200)))
    g = out[out.frame.notna() & (out.track_id == 20)]
    assert len(g) == 200 and set(g.team) == {0}


def test_team_label_alone_does_not_cut_a_track():
    # Ad boards behind the player: the team label flips while the shirt stays red.
    out = run(*squad(), track(20, 0, RED, 50, range(120)), track(20, 1, RED, 50, range(120, 200)))
    assert set(out[out.track_id == 20].team) == {0}


def test_referee_detected_as_player_for_a_moment_has_no_team():
    out = run(*squad(), track(20, -1, BLACK, 50, range(180), "referee"), track(20, 1, BLACK, 50, range(180, 200)))
    g = out[out.track_id == 20]
    assert set(g.role) == {"referee"} and set(g.team) == {-1}


def test_keeper_takes_the_team_that_defends_that_goal():
    out = run(*squad(), track(20, 1, GREEN, 8, range(120)), track(20, 1, GREEN, 8, range(120, 200), "goalkeeper"))
    g = out[out.track_id == 20]
    assert set(g.role) == {"goalkeeper"} and set(g.team) == {0}


def test_similar_kits_fall_back_to_the_majority_vote():
    same = [track(i, 0, WHITE, 40 + i) for i in range(1, 5)] + [track(i, 1, WHITE, 60 + i) for i in range(5, 9)]
    out = run(*same, track(20, 0, WHITE, 50, range(120)), track(20, 1, WHITE, 50, range(120, 200)))
    assert set(out[out.track_id == 20].team) == {0} and out.track_id.nunique() == 9
