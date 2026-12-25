"""Shared constants: class ids, pitch geometry, colors."""
from __future__ import annotations

# Class ids of the roboflow/sports player detection model.
BALL_CLASS_ID = 0
GOALKEEPER_CLASS_ID = 1
PLAYER_CLASS_ID = 2
REFEREE_CLASS_ID = 3

ROLE_NAMES = {
    BALL_CLASS_ID: "ball",
    GOALKEEPER_CLASS_ID: "goalkeeper",
    PLAYER_CLASS_ID: "player",
    REFEREE_CLASS_ID: "referee",
}

# Pitch size in metres: the 105 x 68 m most professional pitches use. The boxes
# and circle below have fixed sizes in Law 1, so the pitch must be realistic too
# or the homography targets contradict each other. (sports defaults to 120 x 70.)
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
# Penalty area from Law 1: 16.5 m past each post (7.32 m goal) and into the field.
PENALTY_BOX_LENGTH = 16.5
PENALTY_BOX_WIDTH = 40.32

# Team colors as BGR for OpenCV, plus hex for the web app.
TEAM_HEX = {0: "#00BFFF", 1: "#FF1493"}
REFEREE_HEX = "#FFD700"
BALL_HEX = "#FFFFFF"


def hex_to_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


TEAM_BGR = {k: hex_to_bgr(v) for k, v in TEAM_HEX.items()}
REFEREE_BGR = hex_to_bgr(REFEREE_HEX)
BALL_BGR = hex_to_bgr(BALL_HEX)

# Tracks table columns written by extract.py and read by everything else.
TRACK_COLUMNS = [
    "frame",     # int, frame index
    "t",         # float, seconds
    "track_id",  # int, tracker id (-1 for the ball)
    "role",      # str: player | goalkeeper | referee | ball
    "team",      # int: 0 or 1, -1 for referee and ball
    "x",         # float, metres along the pitch length (0..105)
    "y",         # float, metres across the pitch width (0..68)
]

# Image-space box per detection (pixels in the source video), kept so the
# renderer can draw broadcast overlays without rerunning detection.
BOX_COLUMNS = ["bx1", "by1", "bx2", "by2"]
