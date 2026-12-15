"""
Shared test setup.

Run all tests:            uv run python -m pytest
Skip the slow ones:       uv run python -m pytest -m "not slow"

The slow tests run the detectors and need the trained weights
(uv run python -m sscd_libs.fetch weights); without them they are skipped.
"""

import os
import sys
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))  # sscd.py, sscd_app.py etc. live at the repository root

# keep test runs quiet and independent of the user's settings / output root
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
os.environ["SSCD_SETTINGS"] = str(REPO_DIR / "tests" / "no_such_settings.toml")

from sscd_libs.fetch import WEIGHTS_SENTINELS  # after REPO_DIR is on sys.path

WEIGHTS_PRESENT = all(p.exists() for p in WEIGHTS_SENTINELS)
needs_weights = pytest.mark.skipif(not WEIGHTS_PRESENT, reason="trained weights not downloaded")
# CI sets SSCD_REQUIRE_WEIGHTS=1: there, missing weights are an error, not a reason to skip
if os.environ.get("SSCD_REQUIRE_WEIGHTS") == "1" and not WEIGHTS_PRESENT:
    raise RuntimeError("SSCD_REQUIRE_WEIGHTS=1 but the trained weights are missing")


@pytest.fixture
def output_root(tmp_path, monkeypatch):
    """A fresh output root for the test, set as SSCD_OUTPUT_ROOT."""
    root = tmp_path / "sscd_outputs"
    monkeypatch.setenv("SSCD_OUTPUT_ROOT", str(root))
    return root


@pytest.fixture
def example_scales():
    return REPO_DIR / "data" / "example_scales"


@pytest.fixture(scope="session")
def example_run(tmp_path_factory):
    """One full sscd.py run on the example scales, shared by the slow tests (read only:
    copy it to change it)."""
    import subprocess

    root = tmp_path_factory.mktemp("example")
    run_dir = root / "runs" / "example"
    result = subprocess.run(  # noqa: S603 - our own script
        [sys.executable, str(REPO_DIR / "sscd.py"), "--img_dir", str(REPO_DIR / "data" / "example_scales"),
         "--run_dir", str(run_dir), "--output_root", str(root), "--plot_dets", "False", "--overlays", "True"],
        cwd=REPO_DIR, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    return run_dir
