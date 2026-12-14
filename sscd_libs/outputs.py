"""
Where SSCD writes its results, and how an output folder is organised.

All runs live under one output root (see output_root(): --output_root, else
$SSCD_OUTPUT_ROOT, else the settings file, else C:\\sscd_outputs on Windows /
~/sscd_outputs elsewhere):

    <output root>/
        runs/<YYYY-MM-DD_HHMM>[_<name>]/          one folder per sscd.py run
            run_info.json                          inputs, parameters, versions, status, counts
            sscd.log, progress.json                log; live progress (read by the GUI)
            console.log, STOP                      runs started from the GUI; a stop request
            results/   circuli.csv, focus.csv, scales_summary.csv, outlines.csv,
                       focus_corrections.csv (manual focus), per_image/
            overlays/  <scale>_overlay.jpg         (--overlays True / overlay_detections.py)
            annotations/focus/                     manual foci exported as Pascal VOC
            work/                                  images of each step (deletable once checked;
                                                   overlays then use the original input images)
                scales/                            jpeg copies of the input scales
                focus/                             focus drawn on each scale; no_focus/, second_pass/
                outline/                           outline and radii drawn on each scale
                transects/                         the transect images
                circuli/                           circuli drawn on each transect; no_circuli/
        evaluations/<YYYY-MM-DD_HHMM>[_<name>]/   one folder per eval_detector.py run
            eval_info.json, eval.log, results/, plots/
        .run_slots/                                locks limiting the runs at a time

Every run gets a new folder. Applying manual focus corrections adds to a run's
results tables; nothing else is changed afterwards.
"""

import json
import logging
import os
import platform
import re
import subprocess  # noqa: S404 - only runs git to record the code version
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from sscd_libs.helpers import REPO_DIR, write_json_atomic

HOME_OUTPUT_ROOT = Path.home() / "sscd_outputs"


def default_output_root():
    """C:\\sscd_outputs on Windows - a short path, as output file names can be long and
    Windows limits paths to 260 characters - unless it cannot be created there (locked-down
    computers); then, and on Linux/macOS, ~/sscd_outputs."""
    if os.name != "nt":
        return HOME_OUTPUT_ROOT
    short = Path(os.environ.get("SystemDrive", "C:") + "\\") / "sscd_outputs"
    try:
        short.mkdir(exist_ok=True)
        return short
    except OSError:
        return HOME_OUTPUT_ROOT


logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
def output_root(override=None):
    """The output root: `override` if given, else $SSCD_OUTPUT_ROOT, else output_root from
    the settings file (sscd_libs/settings.py), else C:\\sscd_outputs (Windows) or ~/sscd_outputs."""
    from sscd_libs.settings import load_settings

    root = (override or os.environ.get("SSCD_OUTPUT_ROOT") or load_settings()["output_root"]
            or default_output_root())
    # absolute, not resolved: a mapped drive or DFS path stays as written
    return Path(os.path.abspath(Path(root).expanduser()))


def _check_outside_repo(path):
    path = Path(path).resolve()
    if path == REPO_DIR or REPO_DIR in path.parents:
        raise ValueError(
            f"'{path}' is inside the SSCD code folder ({REPO_DIR}). Keep outputs separate from the "
            f"code: use the default output root ({default_output_root()}), set SSCD_OUTPUT_ROOT, or "
            "pass another --output_root."
        )


def _new_dir(parent, name=None):
    """Create parent/<YYYY-MM-DD_HHMM>[_<name>], adding -2, -3 ... if it already exists."""
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    if name:
        # keep names file-system friendly and readable: letters, digits, - and _
        clean = re.sub(r"[^\w\-]+", "-", name.strip()).strip("-_")
        if clean:
            stamp = f"{stamp}_{clean}"
    parent.mkdir(parents=True, exist_ok=True)
    for i in range(1, 1000):
        candidate = parent / (stamp if i == 1 else f"{stamp}-{i}")
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError(f"Could not create a new folder in {parent}")


# files a launcher (the GUI) may already have put in a reserved run folder: its log, and a
# stop request made while the run was still starting
LAUNCHER_FILES = {"console.log", "STOP"}


def _use_dir(path):
    """Use an explicitly given folder: it must be new or empty (nothing is ever overwritten)."""
    path = Path(path).resolve()
    if path.exists() and (not path.is_dir() or any(p.name not in LAUNCHER_FILES for p in path.iterdir())):
        raise ValueError(f"'{path}' already exists and is not empty - SSCD never overwrites results. "
                         "Choose a new folder.")
    path.mkdir(parents=True, exist_ok=True)
    return path


# ------------------------------------------------------------------------------
@dataclass(frozen=True)
class RunPaths:
    """Paths inside one run folder."""

    root: Path

    @property
    def info(self):
        return self.root / "run_info.json"

    @property
    def log(self):
        return self.root / "sscd.log"

    @property
    def results(self):
        return self.root / "results"

    @property
    def circuli_csv(self):
        return self.results / "circuli.csv"

    @property
    def focus_csv(self):
        return self.results / "focus.csv"

    @property
    def summary_csv(self):
        return self.results / "scales_summary.csv"

    @property
    def outlines_csv(self):
        return self.results / "outlines.csv"

    @property
    def focus_corrections(self):
        return self.results / "focus_corrections.csv"

    @property
    def per_image(self):
        return self.results / "per_image"

    @property
    def overlays(self):
        return self.root / "overlays"

    # work/: the images of each step, in the order of the pipeline
    @property
    def work(self):
        return self.root / "work"

    @property
    def scales(self):
        return self.work / "scales"

    @property
    def focus_plots(self):
        return self.work / "focus"

    @property
    def no_focus(self):
        return self.focus_plots / "no_focus"

    @property
    def focus_retry(self):
        return self.focus_plots / "second_pass"

    @property
    def outline_plots(self):
        return self.work / "outline"

    @property
    def transects(self):
        return self.work / "transects"

    @property
    def circuli_plots(self):
        return self.work / "circuli"

    @property
    def no_circuli(self):
        return self.circuli_plots / "no_circuli"

    def make_dirs(self):
        for d in (self.results, self.scales, self.transects):
            d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class EvalPaths:
    """Paths inside one evaluation folder."""

    root: Path

    @property
    def info(self):
        return self.root / "eval_info.json"

    @property
    def log(self):
        return self.root / "eval.log"

    @property
    def results(self):
        return self.root / "results"

    @property
    def plots(self):
        return self.root / "plots"

    @property
    def temp(self):
        return self.root / "temp"

    def make_dirs(self):
        for d in (self.results, self.temp):
            d.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------------------
def new_run(root=None, name=None, run_dir=None):
    """Create the folder for a new sscd.py run (or use `run_dir`, which must be new/empty)."""
    _check_outside_repo(run_dir or output_root(root))  # before creating anything
    path = _use_dir(run_dir) if run_dir else _new_dir(output_root(root) / "runs", name)
    paths = RunPaths(path)
    paths.make_dirs()
    return paths


def new_evaluation(root=None, name=None, eval_dir=None):
    """Create the folder for a new eval_detector.py run (or use `eval_dir`, new/empty)."""
    _check_outside_repo(eval_dir or output_root(root))  # before creating anything
    path = _use_dir(eval_dir) if eval_dir else _new_dir(output_root(root) / "evaluations", name)
    paths = EvalPaths(path)
    paths.make_dirs()
    return paths


def reserve_run_dir(root=None, name=None):
    """Create a new, empty dated run folder (for a caller that passes it to sscd.py --run_dir)."""
    _check_outside_repo(output_root(root))
    return _new_dir(output_root(root) / "runs", name)


def reserve_eval_dir(root=None, name=None):
    """Create a new, empty dated evaluation folder (for eval_detector.py --eval_dir)."""
    _check_outside_repo(output_root(root))
    return _new_dir(output_root(root) / "evaluations", name)


def open_run(run_dir):
    """An existing run folder (as written by sscd.py)."""
    paths = RunPaths(Path(run_dir).resolve())
    if not paths.info.exists():
        raise FileNotFoundError(f"'{paths.root}' is not an SSCD run folder (no run_info.json).")
    return paths


def latest_run(root=None):
    """
    The most recently started run under the output root that completed.

    Ordered by the start time recorded in run_info.json (file-system times change
    when files are added or folders copied). Newer runs that failed or are still
    running are skipped, with a warning.
    """
    runs_dir = output_root(root) / "runs"
    runs = []
    for p in runs_dir.glob("*"):
        try:
            info = json.loads((p / "run_info.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # not a run folder, or run_info.json unreadable
        runs.append((info.get("started", ""), p.name, info.get("status"), p))
    completed = [r for r in runs if r[2] == "completed"]
    if not completed:
        raise FileNotFoundError(f"No completed runs found in {runs_dir}")
    latest = max(completed)
    for started, name, status, _ in sorted(runs):
        if (started, name) > latest[:2]:
            logger.warning("Skipping newer run %s (status: %s)", name, status)
    return RunPaths(latest[3])


# ------------------------------------------------------------------------------
def code_version():
    """SSCD version and git commit of the code producing the results."""
    version = {"sscd": "unknown", "git_commit": None, "git_dirty": None}
    try:
        import tomllib

        with open(REPO_DIR / "pyproject.toml", "rb") as f:
            version["sscd"] = tomllib.load(f)["project"]["version"]
    except (ImportError, OSError, KeyError):
        pass
    try:
        git = ["git", "-C", str(REPO_DIR)]
        version["git_commit"] = subprocess.run(  # noqa: S603 - fixed git command
            [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
        status = subprocess.run(  # noqa: S603 - fixed git command
            [*git, "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout
        version["git_dirty"] = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        pass  # not a git checkout, or git not installed
    return version


def environment():
    import tensorflow as tf

    return {"python": platform.python_version(), "tensorflow": tf.__version__,
            "platform": platform.platform(), "command": sys.argv}


def write_info(path, info):
    """Write (or rewrite) an info JSON file (atomically: the GUI reads it while runs write it)."""
    write_json_atomic(path, info)
