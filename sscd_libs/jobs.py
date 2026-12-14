"""
Starting, watching and stopping sscd.py runs - the logic behind the GUI
(sscd_app.py), kept free of Streamlit so it can be tested directly.

A run is a separate sscd.py process writing into its own run folder; its state
is read from the folder (run_info.json, progress.json, logs), so the GUI can be
closed, reloaded or used by several people without affecting the run.
"""

import collections
import os
import re
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from sscd_libs.data_processing import find_duplicate_images, list_input_images
from sscd_libs.helpers import REPO_DIR, write_json_atomic
from sscd_libs.outputs import output_root, reserve_run_dir, write_info
from sscd_libs.runcontrol import (
    OPTIONAL_STAGES,
    PROGRESS_FILE,
    STAGES,
    STOP_FILE,
    RunLock,
    read_json,
    request_stop,
    run_is_alive,
    slot_owner_pid,
)
from sscd_libs.settings import input_dir_allowed

# a queued run refreshes progress.json every few seconds; older means it died
QUEUED_HEARTBEAT_S = 60
# a starting run has written nothing yet (Python and TensorFlow are loading, which can
# take minutes on a busy or virus-scanned machine); after this long it has failed
STARTING_TIMEOUT_S = 180
# after a stop request, a run normally ends within seconds (between two images);
# if it is still alive after this long, it is terminated
STOP_GRACE_S = 60
FINISHED = ("completed", "failed", "stopped")


# ------------------------------------------------------------------------------
def check_input_dir(path, settings):
    """
    Validate a scale-image folder. Returns a dict with ok (bool), message and,
    if ok, n_images and a count per file extension.
    """
    path = (path or "").strip().strip('"')
    if not path:
        return {"ok": False, "message": "Enter the folder containing the scale images."}
    p = Path(path).expanduser()
    if not input_dir_allowed(p, settings):
        roots = ", ".join(settings["allowed_input_roots"])
        return {"ok": False, "message": f"Only folders inside {roots} can be used on this server."}
    if not p.is_dir():
        return {"ok": False, "message": f"Folder not found: {p}"}
    try:
        images = list_input_images(p)
    except (FileNotFoundError, ValueError) as err:
        return {"ok": False, "message": str(err)}
    except OSError as err:
        return {"ok": False, "message": f"Cannot read folder: {err}"}
    by_ext = collections.Counter(Path(f).suffix.lower() for f in images)
    try:
        duplicates = [[Path(f).name for f in group] for group in find_duplicate_images(images)]
    except OSError:
        duplicates = []
    # absolute, not resolved: a mapped drive or DFS path stays as the user knows it
    return {"ok": True, "path": os.path.abspath(p), "n_images": len(images), "by_ext": dict(by_ext),
            "duplicates": duplicates,
            "message": f"{len(images)} images (" + ", ".join(f"{n} {e}" for e, n in sorted(by_ext.items())) + ")"}


def parse_angles(text):
    """'0, 45 90' -> [0, 45, 90]; raises ValueError with a readable message."""
    parts = [p for p in text.replace(",", " ").split() if p]
    if not parts:
        raise ValueError("Enter at least one transect angle.")
    try:
        angles = [int(p) for p in parts]
    except ValueError:
        raise ValueError("Transect angles must be whole numbers of degrees, e.g. 0, 45, 90.") from None
    if any(not 0 <= a < 360 for a in angles):
        raise ValueError("Transect angles must be between 0 and 359 degrees.")
    if len(set(angles)) != len(angles):
        raise ValueError("Each transect angle can only be used once.")
    return angles


# ------------------------------------------------------------------------------
def start_run(input_dir, run_name, angles, overlays=True, plot_dets=True,
              per_image_files=False, max_circuli=500, focus_retry=True, focus_low_threshold=0.1):
    """Start sscd.py in a new run folder as an independent process. Returns the run folder.
    (The output root comes from output_root(), which reads the settings file too.)"""
    root = output_root()
    run_dir = reserve_run_dir(root, run_name or None)
    cmd = [
        sys.executable, str(REPO_DIR / "sscd.py"),
        "--img_dir", str(input_dir),
        "--run_dir", str(run_dir),
        "--output_root", str(root),
        "--transect_angles", *[str(a) for a in angles],
        "--overlays", str(bool(overlays)),
        "--plot_dets", str(bool(plot_dets)),
        "--dets_separate_files", str(bool(per_image_files)),
        "--transect_max_boxes", str(int(max_circuli)),
        "--focus_retry", str(bool(focus_retry)),
        "--focus_low_threshold", str(float(focus_low_threshold)),
    ]
    _spawn(cmd, run_dir, log_mode="w")
    return run_dir


MANUAL_FOCUS_LOCK = "manual_focus"   # sscd_libs.runcontrol.RunLock name, held while applying


def start_manual_focus(run_dir):
    """Apply a run's focus corrections (manual_focus.py apply) as an independent process,
    queued like a run; its progress shows in the run's progress.json. Returns False (and
    starts nothing) if corrections are already being applied to this run."""
    run_dir = Path(run_dir)
    if manual_focus_state(run_dir)["state"] in ("starting", "running"):
        return False
    info = read_json(run_dir / "run_info.json") or {}
    info["manual_focus_job"] = {"status": "starting", "requested": datetime.now().isoformat(timespec="seconds")}
    write_info(run_dir / "run_info.json", info)
    cmd = [sys.executable, str(REPO_DIR / "manual_focus.py"), "apply", "--run_dir", str(run_dir)]
    _spawn(cmd, run_dir, log_mode="a")
    return True


def manual_focus_state(run_dir):
    """
    State of applying focus corrections to a run: {"state": None | "starting" |
    "running" | "failed", "error": ...}. The applying process holds a lock on the run
    folder for its whole life, so one that died is detected (and recorded as failed).
    """
    run_dir = Path(run_dir)
    info = read_json(run_dir / "run_info.json") or {}
    job = info.get("manual_focus_job")
    if not job:
        return {"state": None, "error": None}
    if RunLock(run_dir, MANUAL_FOCUS_LOCK).held_elsewhere():   # first: a late start is running after all
        return {"state": "running", "error": None}
    if job.get("status") == "failed":
        return {"state": "failed", "error": job.get("error")}
    requested = job.get("requested") or job.get("started")
    age = (datetime.now() - datetime.fromisoformat(requested)).total_seconds() if requested else None
    if job.get("status") == "starting" and age is not None and age < STARTING_TIMEOUT_S:
        return {"state": "starting", "error": None}
    # the process is gone without recording its end
    error = "Applying the corrections stopped unexpectedly (the process crashed or was killed) - see the log."
    info["manual_focus_job"] = {"status": "failed", "error": error}
    write_info(run_dir / "run_info.json", info)
    return {"state": "failed", "error": error}


def _spawn(cmd, run_dir, log_mode):
    # detached from the GUI process: the run continues if the GUI is closed or restarted.
    # Windows: its own hidden console (CREATE_NO_WINDOW). DETACHED_PROCESS (no console) made
    # the venv's python.exe launcher and git open a new, visible console window instead.
    kwargs = {"start_new_session": True} if os.name != "nt" else {
        "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    # UTF-8 output: file names like "Florø" would otherwise be garbled (or fail) on Windows
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    console = open(run_dir / "console.log", log_mode, encoding="utf-8")  # noqa: SIM115 - handed to the child
    try:
        subprocess.Popen(cmd, cwd=REPO_DIR, stdout=console, stderr=subprocess.STDOUT,  # noqa: S603
                         stdin=subprocess.DEVNULL, env=env, **kwargs)
    finally:
        console.close()


def stop_run(run_dir):
    """Ask a run to stop (it finishes the current image, then stops and keeps its results)."""
    request_stop(run_dir)


# ------------------------------------------------------------------------------
def _tail(path, n=200):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return "".join(collections.deque(f, maxlen=n))
    except OSError:
        return ""


# "INFO (2026-10-07 14:02:11) [focus]: ..." (lines without a stage tag continue the previous one)
_LOG_LINE = re.compile(r"^[A-Z]+ \([^)]*\) \[([^\]]*)\]: ")


def _read_lines(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.readlines()
    except OSError:
        return []


def split_stage_logs(lines, n=300):
    """Log lines split by stage: {stage name or "-": its last `n` lines as text, without the
    stage tag}."""
    logs = collections.defaultdict(lambda: collections.deque(maxlen=n))
    stage = "-"
    for line in lines:
        m = _LOG_LINE.match(line)
        if m:
            stage = m.group(1)
            line = line.replace(f" [{stage}]: ", ": ", 1)
        logs[stage].append(line)
    return {k: "".join(v) for k, v in logs.items()}


def stage_logs(path, n=300):
    """A run's sscd.log split by stage (see split_stage_logs)."""
    return split_stage_logs(_read_lines(path), n)


def _warnings(raw):
    """Warnings as {stage, message}; runs from before stages were recorded give plain text."""
    return [w if isinstance(w, dict) else {"stage": None, "message": w} for w in raw or []]


def _mark_ended(run_dir, info, progress, status, error):
    """Record a run whose process ended without recording it itself (crash, kill) -
    unless it recorded its end in the meantime (re-read, so a final record is never
    overwritten by the copy read before the process ended)."""
    current = read_json(Path(run_dir) / "run_info.json")
    if current is not None and current.get("status") in FINISHED:
        return
    info = current if current is not None else info
    now = datetime.now().isoformat(timespec="seconds")
    if info is not None:
        info.update(status=status, finished=now, error=error)
        write_info(Path(run_dir) / "run_info.json", info)
    if progress is not None:
        progress.update(status=status, updated=now)
        write_json_atomic(Path(run_dir) / PROGRESS_FILE, progress)


def _age_s(iso_time):
    return (datetime.now() - datetime.fromisoformat(iso_time)).total_seconds()


def run_status(run_dir, root):
    """
    The status of a run, read from its folder - starting, queued, running, completed,
    failed or stopped. A run whose process died without recording its end (status still
    running / queued / starting) is recorded as failed (or stopped, if a stop was
    requested), so the GUI never shows a dead run as running.
    """
    run_dir = Path(run_dir)
    info = read_json(run_dir / "run_info.json")
    progress = read_json(run_dir / PROGRESS_FILE)
    # run_info.json is written first when a run ends, so a finished status there wins
    # over a progress.json that could not be updated in time
    status = (info or {}).get("status")
    if status in FINISHED:
        return status
    status = (progress or {}).get("status") or status or "starting"
    stop_requested = (run_dir / STOP_FILE).exists()

    if status == "running" and not run_is_alive(root, run_dir):
        status = "stopped" if stop_requested else "failed"
        _mark_ended(run_dir, info, progress, status,
                    None if stop_requested else "The run's process ended unexpectedly (crashed or killed).")
    elif status == "starting" and "Traceback" in _tail(run_dir / "console.log", 60):
        status = "failed"  # sscd.py failed before it could record anything
        _mark_ended(run_dir, info, progress, status, "The run failed to start - see the console output.")
    elif status == "queued":
        updated = (progress or {}).get("updated") or (info or {}).get("created")
        if updated and _age_s(updated) > QUEUED_HEARTBEAT_S and not run_is_alive(root, run_dir):
            status = "failed"
            _mark_ended(run_dir, info, progress, status, "The run's process ended while waiting in the queue.")
    elif status == "starting":
        try:
            age = datetime.now().timestamp() - run_dir.stat().st_ctime
        except OSError:
            age = 0   # folder gone: nothing to record
        if age > STARTING_TIMEOUT_S:
            status = "failed"
            _mark_ended(run_dir, info, progress, status, "The run did not start - see the console output.")
    return status


def run_state(run_dir, root):
    """
    Everything the GUI shows about a run, read from its folder (see run_status), and
    terminates runs that ignore a stop request for longer than STOP_GRACE_S.
    """
    run_dir = Path(run_dir)
    status = run_status(run_dir, root)
    stop_file = run_dir / STOP_FILE
    stop_requested = stop_file.exists()

    # stop fallback: still running long after the stop request (or after it started, for
    # a stop requested while it was starting) -> terminate the process
    if stop_requested and status == "running":
        started = (read_json(run_dir / "run_info.json") or {}).get("started")
        try:
            asked_s = datetime.now().timestamp() - stop_file.stat().st_mtime
        except OSError:
            asked_s = 0
        if started:
            asked_s = min(asked_s, _age_s(started))
        pid = slot_owner_pid(root, run_dir)
        if asked_s > STOP_GRACE_S and pid:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass

    info = read_json(run_dir / "run_info.json") or {}
    progress = read_json(run_dir / PROGRESS_FILE) or {}
    stages = [
        {"name": name, "label": label, **progress.get("stages", {}).get(name, {"done": 0, "total": 0})}
        for name, label in STAGES.items()
        if (name != "overlays" or info.get("parameters", {}).get("overlays"))
        and (name not in OPTIONAL_STAGES or name in progress.get("stages", {}))  # only when it ran
    ]
    log = _read_lines(run_dir / "sscd.log")
    return {
        "run_dir": str(run_dir),
        "name": run_dir.name,
        "status": status,
        "stop_requested": stop_requested and status not in FINISHED,
        "stage": progress.get("stage"),
        "stages": stages,
        "counts": progress.get("counts") or info.get("counts") or {},
        "warnings": _warnings(progress.get("warnings") or info.get("warnings")),
        "error": info.get("error"),
        "input_dir": info.get("input_dir"),
        "created": info.get("created"),
        "runtime_min": info.get("runtime_min"),
        "log": "".join(log[-200:]),
        "stage_logs": split_stage_logs(log),
        "console": _tail(run_dir / "console.log", 60),
    }


def recent_runs(root, n=10):
    """The `n` most recent run folders under the output root, newest first (by folder
    name, which starts with the date and time), with status and counts."""
    runs_dir = Path(root) / "runs"
    if not runs_dir.is_dir():
        return []
    rows = []
    for d in sorted((d for d in runs_dir.iterdir() if d.is_dir()), key=lambda d: d.name, reverse=True)[:n]:
        status = run_status(d, root)
        info = read_json(d / "run_info.json") or {}
        progress = read_json(d / PROGRESS_FILE) or {}
        counts = progress.get("counts") or info.get("counts") or {}
        rows.append({
            "run": d.name,
            "status": status,
            # runs made before the GUI existed only record 'started'
            "created": (info.get("created") or info.get("started") or "").replace("T", " "),
            "images": counts.get("scales"),
            "focus found": counts.get("focus_found"),
            "circuli": counts.get("circuli"),
            "run_dir": str(d),
        })
    return rows
