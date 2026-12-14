# -*- coding: utf-8 -*-
"""
Created on Fri Feb 26 18:13:27 2021


Module for miscellaneous utility functions

@author: Bruno Caneco
"""

import argparse
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

import requests
from tqdm import tqdm

REPO_DIR = Path(__file__).resolve().parent.parent

logger = logging.getLogger(__name__)



# ------------------------------------------------------------------------------
def _strtobool(val):
    """Convert a string representation of truth to True or False."""
    val = val.lower()
    if val in ("y", "yes", "t", "true", "on", "1"):
        return True
    elif val in ("n", "no", "f", "false", "off", "0"):
        return False
    else:
        raise ValueError(f"Invalid truth value {val!r}")


# ------------------------------------------------------------------------------
def boolean_string(s):
    """Command-line boolean: True/False (also true/false, yes/no, 1/0)."""
    try:
        return _strtobool(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected True or False, got {s!r}") from None


# ------------------------------------------------------------------------------
def clean_output_dir(dir_path):
    if os.path.exists(dir_path):
        try:
            shutil.rmtree(dir_path)
        except OSError as e:
            logger.warning("Could not delete %s: %s", dir_path, e.strerror)


# ------------------------------------------------------------------------------
def replace_file(src, dst, attempts=40):
    """os.replace with retries: on Windows it fails while another process (e.g. the GUI)
    has `dst` open for reading, which only lasts milliseconds."""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05)


def write_text_atomic(path, text):
    """Write a text file so that readers never see it half-written (a temporary file
    next to it, then replaced), also when several processes write the same file."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        replace_file(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_json_atomic(path, data):
    write_text_atomic(path, json.dumps(data, indent=2, default=str))


# ------------------------------------------------------------------------------
def unpack_for_string(s, sep="\n\t"):
    """
    Little utility function to unpack list elements for use in logging messages
    """
    return sep.join(str(x) for x in s)


# ------------------------------------------------------------------------------
def download_url(url, save_filepath, chunk_size=8192):
    """
    Download a file from a URL to a local path, with a progress bar.

    Parameters
    ----------
    url : str
        URL of the file to download.
    save_filepath : str
        Local path where the downloaded file will be saved.
    chunk_size : int, optional
        Size in bytes of each streamed chunk. Default is 8192.

    Raises
    ------
    ValueError
        If the server returns an HTML response instead of binary data,
        which typically indicates an error page or redirect rather than
        the expected file.
    requests.HTTPError
        If the server returns a non-2xx HTTP status code.
    """
    # timeout (seconds) applies to connecting and to each read, not the whole download
    with requests.get(url, stream=True, timeout=60) as r:
        _save_response(r, url, save_filepath, chunk_size)


def _save_response(r, url, save_filepath, chunk_size):
    r.raise_for_status()

    content_type = r.headers.get("content-type", "")
    if "text/html" in content_type:
        raise ValueError(
            f"Expected a binary file but got an HTML response from {url!r}. "
            "The URL may be incorrect, require authentication, or be a "
            "folder/preview link rather than a direct download link."
        )

    file_size_bytes = int(r.headers.get("content-length", 0))

    pbar = tqdm(
        total=file_size_bytes,
        position=0,
        leave=True,
        ascii=True,
        desc="Downloading",
        unit="iB",
        unit_scale=True,
    )

    with open(save_filepath, "wb") as file:
        for chunk in r.iter_content(chunk_size=chunk_size):
            pbar.update(len(chunk))
            file.write(chunk)

    pbar.close()
