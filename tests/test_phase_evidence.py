"""Tactical phase labels must not invent possession during missing footage."""
import pandas as pd

from pitchvision import phases


def sample(owners):
    rows = []
    for frame, _ in enumerate(owners):
        for team in (0, 1):
            for player in range(6):
                rows.append(dict(frame=frame, team=team, role="player",
                                 x=45.0 if team == 0 else 60.0, y=10.0+player))
    own = pd.DataFrame({"frame": list(range(len(owners))), "possession_team": owners})
    return phases.detect(pd.DataFrame(rows), own, {0: 1, 1: -1}, 5.0,
                         every_s=0.2, smooth_s=2.0)


def test_unknown_phases_remain_unknown_and_count_in_summary():
    labels = sample([0, 0, -1, -1, -1, 1, 1])
    unknown = labels[labels.frame.between(2, 4)]
    assert len(unknown) == 6
    assert unknown.in_possession.isna().all()
    assert (unknown.phase == "unknown").all()
    assert phases.summary(labels)["0"]["unknown"] == 42.9
    assert phases.summary(labels)["1"]["unknown"] == 42.9


def test_no_possession_evidence_does_not_imply_two_defending_teams():
    labels = sample([-1, -1, -1])
    assert labels.in_possession.isna().all()
    assert (labels.phase == "unknown").all()
    assert phases.summary(labels) == {"0": {"unknown": 100.0}, "1": {"unknown": 100.0}}


def test_majority_smoothing_never_crosses_a_change_of_possession():
    labels = sample([0, 0, 1, 0, 0])
    middle = labels[labels.frame == 2].set_index("team")
    assert middle.loc[0, "phase"] in [name for name, *_ in phases.OUT_PHASES]
    assert middle.loc[1, "phase"] in [name for name, *_ in phases.IN_PHASES]


def test_playbook_nearest_sample_cannot_label_unknown_frame():
    from pitchvision.playbook import Playbook

    pb = Playbook.__new__(Playbook)
    pb.fps = 25
    pb.phases = pd.DataFrame([dict(frame=0, team=0, in_possession=True, phase="build-up")])
    pb.own = pd.DataFrame({"possession_team": [0, -1, 1]}, index=[0, 1, 2])
    assert pb.phase_at(0, 0).phase == "build-up"
    assert pb.phase_at(1, 0).phase == "unknown"
    assert pb.phase_at(2, 0).phase == "unknown"
