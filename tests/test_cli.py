"""Every command-line script starts and explains its options."""

import subprocess
import sys

import pytest

from conftest import REPO_DIR


@pytest.mark.parametrize("script", [["sscd.py"], ["eval_detector.py"], ["overlay_detections.py"],
                                    ["manual_focus.py"], ["run_example.py"], ["-m", "sscd_libs.fetch"]])
def test_help(script):
    result = subprocess.run([sys.executable, *script, "--help"], cwd=REPO_DIR,  # noqa: S603 - our scripts
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "usage:" in result.stdout


def test_invalid_options_give_a_usage_message(tmp_path):
    result = subprocess.run([sys.executable, "eval_detector.py", "--img_dir", str(tmp_path), "--anns_dir",  # noqa: S603
                             str(tmp_path), "--dets_csv", "x.csv", "--missing_anns", "maybe"],
                            cwd=REPO_DIR, capture_output=True, text=True, timeout=300)
    assert result.returncode == 2 and "invalid choice" in result.stderr and "Traceback" not in result.stderr
