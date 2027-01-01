import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from pitchvision import __version__
from pitchvision.__main__ import main


def test_help_lists_every_command(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for cmd in ("extract", "map", "analyze", "scout", "render", "synthetic", "all"):
        assert cmd in out


def test_version(capsys):
    with pytest.raises(SystemExit):
        main(["--version"])
    assert capsys.readouterr().out.strip() == f"pitchvision {__version__}"


def test_synthetic_then_analyze_from_the_cli(tmp_path, capsys):
    run = tmp_path / "demo"
    main(["synthetic", str(run), "--seconds", "4"])
    main(["analyze", str(run), "--window", "2"])
    summary = json.loads(capsys.readouterr().out.split("\n", 1)[1])
    assert summary == json.loads((run / "summary.json").read_text())
    assert set(summary["possession_pct"]) == {"0", "1"}


SCRIPT = shutil.which("pitchvision", path=str(Path(sys.executable).parent)) or shutil.which("pitchvision")


@pytest.mark.skipif(SCRIPT is None, reason="package not installed with pip")
def test_console_script_runs():
    r = subprocess.run([SCRIPT, "--version"], capture_output=True, text=True, check=True)
    assert r.stdout.strip() == f"pitchvision {__version__}"
