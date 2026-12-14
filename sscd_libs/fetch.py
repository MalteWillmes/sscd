"""
Download the trained detector weights (run as a module: `python -m sscd_libs.fetch`).

Usage:
    uv run python -m sscd_libs.fetch weights          # trained YOLO checkpoints (~790 MB)
"""

import argparse
import shutil
import sys
import time
import zipfile

from sscd_libs.helpers import REPO_DIR, download_url

# assets live in the repository's data/ folder, wherever this is run from
DATA_DIR = REPO_DIR / "data"

# Trained YOLO checkpoints for both detectors (Hanson et al. 2024).
# URL must be a direct download link (Dropbox: use ?dl=1, not ?dl=0).
WEIGHTS_URL = (
    "https://www.dropbox.com/sh/xm2zmoz7h9g5nqi/AACfwx7_JQmUkcNK8ePXetkta?dl=1"
)
WEIGHTS_ZIP = DATA_DIR / "yoloV3_checkpoints.zip"
WEIGHTS_DIR = DATA_DIR / "yoloV3_checkpoints"
# checkpoint prefix of each detector (TF checkpoint: <prefix>.index, <prefix>.data-*)
WEIGHTS = {
    "focus": WEIGHTS_DIR / "focus_detector" / "yolov3_train_190.tf",
    "circuli": WEIGHTS_DIR / "circuli_detector" / "yolov3_train_22.tf",
}
# files that confirm a successful extraction
WEIGHTS_SENTINELS = [prefix.with_name(prefix.name + ".index") for prefix in WEIGHTS.values()]


def fetch_weights():
    """Download and extract the trained YOLO checkpoints (once, also when started from
    several places at the same time - e.g. two browser tabs)."""
    from sscd_libs.runcontrol import RunLock

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    lock = RunLock(DATA_DIR, "weights_download")
    while not lock.acquire():
        time.sleep(2)   # another download is in progress: wait for it
    if all(s.exists() for s in WEIGHTS_SENTINELS):
        print("Trained YOLO weights already present - skipping download.")
        return

    print("Downloading trained YOLO checkpoints (~790 MB)...")
    partial = WEIGHTS_DIR.with_name(WEIGHTS_DIR.name + ".partial")
    try:
        download_url(WEIGHTS_URL, str(WEIGHTS_ZIP))
        print("Extracting...")
        # into a separate folder first, moved into place only when complete: an interrupted
        # extraction must not leave files that look like a complete download
        shutil.rmtree(partial, ignore_errors=True)
        with zipfile.ZipFile(WEIGHTS_ZIP, "r") as zf:
            zf.extractall(partial)
        missing = [str(s.relative_to(WEIGHTS_DIR)) for s in WEIGHTS_SENTINELS
                   if not (partial / s.relative_to(WEIGHTS_DIR)).exists()]
        if missing:
            raise RuntimeError("The downloaded weights are incomplete - missing: " + ", ".join(missing))
        shutil.rmtree(WEIGHTS_DIR, ignore_errors=True)
        partial.rename(WEIGHTS_DIR)
    finally:
        WEIGHTS_ZIP.unlink(missing_ok=True)
        shutil.rmtree(partial, ignore_errors=True)
    print("Trained YOLO weights ready.")


def main():
    parser = argparse.ArgumentParser(
        prog="python -m sscd_libs.fetch",
        description="Download the trained detector weights of SSCD.",
    )
    parser.add_argument("asset", choices=["weights"],
                        help="'weights': the trained YOLO checkpoints of both detectors (~790 MB)")
    parser.parse_args()
    try:
        fetch_weights()
    except Exception as err:  # a clear message and a non-zero exit (e.g. for CI)
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
