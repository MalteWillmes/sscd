"""
Optional machine-wide settings, e.g. for a shared server.

Read from the TOML file named by $SSCD_SETTINGS, else ~/.sscd/settings.toml.
Without a settings file the defaults below apply (single-user laptop use).

Example settings.toml:

    # where all runs and evaluations are saved
    output_root = "/data/sscd_outputs"
    # the GUI only accepts scale folders inside these folders (empty: any folder)
    allowed_input_roots = ["/mnt/scale_archive"]
    # how many runs may execute at the same time; further runs wait in a queue
    max_concurrent_runs = 1
"""

import os
import tomllib
from pathlib import Path

DEFAULTS = {
    "output_root": None,          # None: C:\sscd_outputs on Windows, ~/sscd_outputs elsewhere
    "allowed_input_roots": [],    # empty: any folder
    "max_concurrent_runs": 1,
}


def settings_path():
    return Path(os.environ.get("SSCD_SETTINGS") or Path.home() / ".sscd" / "settings.toml").expanduser()


def load_settings():
    """The settings, with defaults for anything not set. Raises on an invalid file."""
    settings = dict(DEFAULTS)
    path = settings_path()
    if path.is_file():
        with open(path, "rb") as f:
            user = tomllib.load(f)
        unknown = set(user) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown setting(s) in {path}: {', '.join(sorted(unknown))}")
        settings.update(user)
        _check_types(settings, path)
    # as written (absolute) - not resolved: a mapped drive or DFS root (P:\, \\domain\share)
    # resolves to one particular server, which the paths users type don't match
    roots = [os.path.abspath(os.path.expanduser(p)) for p in settings["allowed_input_roots"]]
    settings["allowed_input_roots"] = list(dict.fromkeys(roots))   # each once
    return settings


def _check_types(settings, path):
    # e.g. allowed_input_roots = "/mnt/x" (a string, not a list) would otherwise be read
    # character by character - "/" allowing every folder
    roots = settings["allowed_input_roots"]
    if not isinstance(roots, list) or not all(isinstance(r, str) and r.strip() for r in roots):
        raise ValueError(f'{path}: allowed_input_roots must be a list of folders, e.g. ["/mnt/scale_archive"]')
    if settings["output_root"] is not None and not (isinstance(settings["output_root"], str)
                                                    and settings["output_root"].strip()):
        raise ValueError(f"{path}: output_root must be a folder, e.g. \"/data/sscd_outputs\"")
    n = settings["max_concurrent_runs"]
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"{path}: max_concurrent_runs must be a whole number of at least 1")


def _inside(path, roots):
    return any(path == Path(r) or Path(r) in path.parents for r in roots)


def input_dir_allowed(path, settings):
    """
    True if `path` is inside one of the allowed input roots (or none are configured).

    First checked on the path as written, without touching the file system - so a path
    elsewhere (e.g. \\\\other-server\\share on a Windows server) is refused without being
    opened - then on the resolved path, so links cannot lead outside the roots.
    """
    roots = settings["allowed_input_roots"]
    if not roots:
        return True
    written = Path(os.path.normcase(os.path.abspath(os.path.expanduser(path))))
    if not _inside(written, [os.path.normcase(r) for r in roots]):
        return False
    resolved = Path(os.path.normcase(Path(path).expanduser().resolve()))
    return _inside(resolved, [os.path.normcase(Path(r).resolve()) for r in roots])
