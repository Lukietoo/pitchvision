import base64
import json

import numpy as np
import pytest

from pitchvision import analyze, synthetic
from pitchvision import config as C

pytest.importorskip("plotly")
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = __import__("pathlib").Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def _array(v):
    """Plotly sends numpy arrays as base64 typed arrays."""
    if isinstance(v, dict) and "bdata" in v:
        return np.frombuffer(base64.b64decode(v["bdata"]), dtype=v["dtype"])
    return np.asarray(v, dtype=float)


@pytest.fixture(scope="module")
def app(tmp_path_factory, monkeypatch_module):
    runs = tmp_path_factory.mktemp("runs")
    run = synthetic.generate(runs / "demo", seconds=4)
    analyze.analyze(run, window_s=2)
    monkeypatch_module.setenv("PITCHVISION_RUNS", str(runs))
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def _pitch_charts(at):
    specs = [json.loads(c.proto.spec) for c in at.get("plotly_chart")]
    return [s for s in specs if any(t["type"] == "heatmap" for t in s["data"])]


def test_dashboard_loads_a_run_from_the_runs_folder(app):
    assert [s.options for s in app.selectbox if s.label == "Run"] == [["demo"]]
    assert len(_pitch_charts(app)) == 2  # pitch control and the player heatmap


def test_pitch_charts_fit_a_105_by_68_pitch(app):
    charts = _pitch_charts(app)
    assert charts
    for spec in charts:
        x0, x1 = spec["layout"]["xaxis"]["range"]
        y1, y0 = spec["layout"]["yaxis"]["range"]
        assert x0 < 0 < C.PITCH_LENGTH < x1 <= C.PITCH_LENGTH + 5
        assert y0 < 0 < C.PITCH_WIDTH < y1 <= C.PITCH_WIDTH + 5
        heat = next(t for t in spec["data"] if t["type"] == "heatmap")
        x, y = _array(heat["x"]), _array(heat["y"])
        # Cell centres sit inside the pitch, half a cell from each line.
        assert x.min() > 0 and x.max() < C.PITCH_LENGTH
        assert np.isclose(x.min() + x.max(), C.PITCH_LENGTH)
        assert y.min() > 0 and y.max() < C.PITCH_WIDTH
        assert np.isclose(y.min() + y.max(), C.PITCH_WIDTH)
