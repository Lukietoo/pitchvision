"""PitchVision dashboard.  Run: streamlit run app/streamlit_app.py"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pitchvision import config as C  # noqa: E402
from pitchvision import pitch_control, stats  # noqa: E402

# Run folders to list; PITCHVISION_RUNS points it somewhere other than <repo>/runs.
RUNS = Path(os.environ.get("PITCHVISION_RUNS", ROOT / "runs"))
st.set_page_config(page_title="PitchVision", layout="wide")


def pitch_shapes():
    L, W = C.PITCH_LENGTH, C.PITCH_WIDTH
    line = dict(color="white", width=2)
    s = [dict(type="rect", x0=0, y0=0, x1=L, y1=W, line=line),
         dict(type="line", x0=L / 2, y0=0, x1=L / 2, y1=W, line=line),
         dict(type="circle", x0=L / 2 - 9.15, y0=W / 2 - 9.15, x1=L / 2 + 9.15, y1=W / 2 + 9.15, line=line)]
    for x0, sgn in ((0, 1), (L, -1)):
        s.append(dict(type="rect", x0=x0, y0=(W - C.PENALTY_BOX_WIDTH) / 2,
                      x1=x0 + sgn * C.PENALTY_BOX_LENGTH, y1=(W + C.PENALTY_BOX_WIDTH) / 2, line=line))
        s.append(dict(type="rect", x0=x0, y0=(W - 18.32) / 2, x1=x0 + sgn * 5.5, y1=(W + 18.32) / 2, line=line))
    return s


def pitch_fig(height=420):
    fig = go.Figure()
    fig.update_layout(shapes=pitch_shapes(), plot_bgcolor="#2e5c34", paper_bgcolor="rgba(0,0,0,0)",
                      height=height, margin=dict(l=0, r=0, t=10, b=0), showlegend=False,
                      xaxis=dict(range=[-2, C.PITCH_LENGTH + 2], visible=False),
                      yaxis=dict(range=[C.PITCH_WIDTH + 2, -2], visible=False, scaleanchor="x"))
    return fig


@st.cache_data
def load(run: str):
    p = RUNS / run
    d = {"meta": json.loads((p / "meta.json").read_text()),
         "summary": json.loads((p / "summary.json").read_text()),
         "tracks": pd.read_parquet(p / "tracks.parquet"),
         "own": pd.read_parquet(p / "possession.parquet"),
         "events": pd.read_parquet(p / "events.parquet"),
         "players": pd.read_csv(p / "players.csv"),
         "forms": pd.read_parquet(p / "formations.parquet"),
         "shape": pd.read_parquet(p / "shape.parquet")}
    return d


runs = sorted(p.name for p in RUNS.glob("*") if (p / "summary.json").exists()) if RUNS.exists() else []
st.title("PitchVision")
if not runs:
    st.info("No runs yet. Try: `python -m pitchvision synthetic runs/demo && python -m pitchvision analyze runs/demo`")
    st.stop()

run = st.sidebar.selectbox("Run", runs)
names = (st.sidebar.text_input("Team 0", "Team A"), st.sidebar.text_input("Team 1", "Team B"))
d = load(run)
fps, S = d["meta"]["fps"], d["summary"]
if d["meta"].get("synthetic"):
    st.sidebar.warning("Synthetic run: fake data for testing")

video = RUNS / run / "showcase.mp4"
if video.exists():
    st.video(str(video))

c = st.columns(5)
c[0].metric(f"{names[0]} possession", f"{S['possession_pct']['0']}%")
c[1].metric(f"{names[1]} possession", f"{S['possession_pct']['1']}%")
c[2].metric(f"{names[0]} passes", S["passes"]["0"])
c[3].metric(f"{names[1]} passes", S["passes"]["1"])
c[4].metric("Turnovers", S["turnovers"])
if "possession_coverage_pct" in S:
    st.caption(f"Possession share uses {S['possession_coverage_pct']}% of clip frames with possession evidence. Passes and turnovers are estimates within continuous evidence.")

tab_pc, tab_form, tab_players, tab_events = st.tabs(["Pitch control", "Formations", "Players", "Events"])

with tab_pc:
    df = d["tracks"]
    frames = sorted(df["frame"].unique())
    fi = st.slider("Frame", int(frames[0]), int(frames[-1]), int(frames[len(frames) // 2]))
    pc = pitch_control.frame_control(df, fi, fps, nx=96, ny=56)
    gx, gy = pitch_control.grid(96, 56)
    fig = pitch_fig(480)
    fig.add_trace(go.Heatmap(x=gx[:, 0], y=gy[0], z=pc.T, zmin=0, zmax=1, opacity=0.55, showscale=False,
                             colorscale=[[0, C.TEAM_HEX[1]], [0.5, "#2e5c34"], [1, C.TEAM_HEX[0]]]))
    rows = df[df["frame"] == fi]
    for team in (0, 1):
        g = rows[(rows["team"] == team)]
        fig.add_trace(go.Scatter(x=g["x"], y=g["y"], mode="markers+text", text=g["track_id"],
                                 textposition="top center", textfont=dict(color="white", size=10),
                                 marker=dict(size=13, color=C.TEAM_HEX[team], line=dict(color="black", width=1))))
    b = rows[rows["role"] == "ball"]
    fig.add_trace(go.Scatter(x=b["x"], y=b["y"], mode="markers", marker=dict(size=9, color="white")))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"{names[0]} controls {(pc > 0.5).mean() * 100:.0f}% of the pitch at t = {fi / fps:.1f} s")

with tab_form:
    forms = d["forms"]
    if forms.empty:
        st.info("Not enough visible players to label any window.")
    else:
        phase = st.radio("Phase", ["all", "in", "out"], horizontal=True,
                         format_func={"all": "All play", "in": "In possession", "out": "Out of possession"}.get)
        f = forms[forms["phase"] == phase]
        cols = st.columns(2)
        for team in (0, 1):
            ft = f[f["team"] == team]
            with cols[team]:
                st.subheader(f"{names[team]}: {ft['label'].mode().iloc[0] if len(ft) else '--'}")
                st.dataframe(ft[["t0", "t1", "label", "share", "confidence", "n_players"]], hide_index=True,
                             width="stretch")
        tr = RUNS / run / "transitions.csv"
        if tr.exists():
            st.markdown("**Shape after losing the ball** (in-possession shape to out-of-possession shape)")
            st.dataframe(pd.read_csv(tr), hide_index=True)

with tab_players:
    p = d["players"].copy()
    p["team"] = p["team"].map({0: names[0], 1: names[1]}).fillna("?")
    st.dataframe(p.round(1), hide_index=True, width="stretch")
    team_options = {(f"Team {i}: {name}" if names[0] == names[1] else f"Team: {name}"): i
                    for i, name in enumerate(names)}
    pick = st.selectbox("Heatmap for", list(team_options) +
                        [f"#{t}" for t in d["players"]["track_id"]])
    if pick in team_options:
        h = stats.heatmap(d["tracks"], team=team_options[pick])
    else:
        h = stats.heatmap(d["tracks"], track_id=int(pick[1:]))
    fig = pitch_fig()
    hx, hy = pitch_control.grid(*h.shape)  # centres of the heatmap's bins
    fig.add_trace(go.Heatmap(x=hx[:, 0], y=hy[0],
                             z=h.T, colorscale="Hot", opacity=0.7, showscale=False))
    st.plotly_chart(fig, width="stretch")
    sh = d["shape"]
    fig2 = go.Figure()
    for team in (0, 1):
        s = sh[sh["team"] == team]
        fig2.add_trace(go.Scatter(x=s["sec"], y=s["xmin"], name=f"{names[team]} deepest player x",
                                  line=dict(color=C.TEAM_HEX[team])))
    fig2.update_layout(height=280, margin=dict(l=0, r=0, t=30, b=0), title="Defensive line (m from left goal)")
    st.plotly_chart(fig2, width="stretch")

with tab_events:
    ev = d["events"].copy()
    ev["team"] = ev["team"].map({0: names[0], 1: names[1]})
    st.dataframe(ev.round(2), hide_index=True, width="stretch")
