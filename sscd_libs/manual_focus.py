"""
Manual focus for the scales of a run where SSCD found no focus.

The user marks the focus centre of each such scale (in the web app, or by writing the
corrections file) or marks it as having no usable focus. manual_focus.py then cuts
the transects and detects the circuli for those scales and adds them to the run's
results, flagged as focus_method = manual.

    results/focus_corrections.csv   one row per reviewed scale:
        scale_id, decision (focus | no_focus), x_px, y_px (focus centre, pixels of the
        scale image), note, decided, applied (time, empty until applied)

The focus box of a manual focus - which sets the transect width (half its shorter
side) - has the median size of the boxes the detector found in the same run.

For training data, every focus of a run can be checked (confirmed, adjusted or set),
which never changes the run's results:

    annotations/focus_annotations.csv   one row per checked scale:
        scale_id, decision (focus | no_focus), xmin, ymin, xmax, ymax, source, note, decided

Checked and manual foci can be exported as Pascal VOC annotations (training data for
the focus detector, and ground truth for eval_detector.py).
"""

import shutil
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from sscd_libs.data_processing import list_input_images, tiff_to_jpg
from sscd_libs.helpers import write_text_atomic
from sscd_libs.runcontrol import read_json

COLUMNS = ["scale_id", "decision", "x_px", "y_px", "note", "decided", "applied"]
DECISIONS = ("focus", "no_focus")
BOX = ["xmin", "ymin", "xmax", "ymax"]
ANNOTATION_COLUMNS = ["scale_id", "decision", *BOX, "source", "note", "decided"]
MANUAL = "manual"
# focus box side / image width if the run detected no focus (example scales: ~50 px / 3840)
FALLBACK_BOX_FRACTION = 0.014


def _now():
    return datetime.now().isoformat(timespec="seconds")


def read_corrections(paths):
    """The run's focus corrections (empty table if there are none yet)."""
    if not paths.focus_corrections.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(paths.focus_corrections, dtype={"scale_id": str, "decision": str, "note": str,
                                                      "decided": str, "applied": str})
    return df.reindex(columns=COLUMNS)


def _write_corrections(paths, df):
    paths.focus_corrections.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(paths.focus_corrections, df.reindex(columns=COLUMNS).to_csv(index=False))


def _applied(row):
    return isinstance(row.get("applied"), str) and row["applied"] != ""


def save_decision(paths, scale_id, decision, x_px=None, y_px=None, note=""):
    """Record (or change) the decision for one scale. Applied decisions are final."""
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}")
    if decision == "focus" and (x_px is None or y_px is None):
        raise ValueError("a focus needs its position (x_px, y_px)")
    df = read_corrections(paths)
    old = df[df["scale_id"] == scale_id]
    if len(old) and _applied(old.iloc[0].to_dict()):
        raise ValueError(f"The correction for '{scale_id}' has already been applied.")
    row = {"scale_id": scale_id, "decision": decision,
           "x_px": int(round(x_px)) if decision == "focus" else None,
           "y_px": int(round(y_px)) if decision == "focus" else None,
           "note": note or "", "decided": _now(), "applied": ""}
    df = pd.concat([df[df["scale_id"] != scale_id], pd.DataFrame([row])], ignore_index=True)
    _write_corrections(paths, df)


def remove_decision(paths, scale_id):
    """Undo a decision that has not been applied yet."""
    df = read_corrections(paths)
    old = df[df["scale_id"] == scale_id]
    if len(old) and _applied(old.iloc[0].to_dict()):
        raise ValueError(f"The correction for '{scale_id}' has already been applied.")
    _write_corrections(paths, df[df["scale_id"] != scale_id])


def mark_applied(paths, applied):
    """Mark the decisions in `applied` (rows of the corrections file) as applied - only if
    unchanged since: a decision changed in the meantime stays pending, for the next apply."""
    df = read_corrections(paths)
    key = ["scale_id", "decision", "x_px", "y_px", "decided"]
    done = set(map(tuple, applied[key].astype(str).to_numpy()))
    is_done = df[key].astype(str).apply(tuple, axis=1).isin(done)
    df.loc[is_done, "applied"] = _now()
    _write_corrections(paths, df)


def pending(paths):
    """Decisions not applied yet."""
    df = read_corrections(paths)
    return df[~df.apply(lambda r: _applied(r.to_dict()), axis=1)] if len(df) else df


def review_queue(paths):
    """
    The scales of the run where SSCD found no focus, in the order of the run, each with
    its review state: pending (no decision yet), focus / no_focus (decided, not applied),
    or applied.
    """
    if not paths.summary_csv.exists():
        return []
    summary = pd.read_csv(paths.summary_csv, dtype={"scale_id": str, "focus_method": str})
    # (no focus_method in runs made before the second focus pass)
    summary = summary.reindex(columns=[*summary.columns.drop("focus_method", errors="ignore"), "focus_method"])
    missed = summary[(~summary["focus_found"].astype(bool)) | (summary["focus_method"] == MANUAL)]
    decisions = {r["scale_id"]: r for r in read_corrections(paths).to_dict("records")}
    queue = []
    for scale_id in missed["scale_id"]:
        d = decisions.get(scale_id)
        state = "pending" if d is None else ("applied" if _applied(d) else d["decision"])
        queue.append({"scale_id": scale_id, "state": state, "decision": None if d is None else d["decision"],
                      "x_px": None if d is None else d["x_px"], "y_px": None if d is None else d["y_px"],
                      "note": "" if d is None or pd.isna(d["note"]) else d["note"]})
    return queue


def focus_box_size(paths, image_width=None):
    """
    (width, height) of a manual focus box: the median size of the focus boxes the
    detector found in this run (same microscope and magnification), else a fixed
    fraction of the image width.
    """
    if paths.focus_csv.exists():
        focus = pd.read_csv(paths.focus_csv, dtype={"scale_id": str, "focus_method": str})
        detected = focus[(focus.get("focus_method") != MANUAL) & focus["xmin"].notna()]
        if len(detected):
            return (int(round((detected["xmax"] - detected["xmin"]).median())),
                    int(round((detected["ymax"] - detected["ymin"]).median())))
    side = int(round(FALLBACK_BOX_FRACTION * (image_width or 3840)))
    return side, side


def manual_focus_rows(decisions, box_size):
    """Focus rows (as in results/focus.csv) for decisions with a focus position. The box
    is centred exactly on the clicked point (it may extend past the image border)."""
    w, h = box_size
    hw, hh = max(w // 2, 1), max(h // 2, 1)
    rows = []
    for d in decisions.to_dict("records"):
        if d["decision"] != "focus":
            continue
        x, y = int(d["x_px"]), int(d["y_px"])
        rows.append({"scale_id": d["scale_id"], "class_name": "focus", "score": np.nan,
                     "focus_method": MANUAL, "n_focus_boxes": 0,
                     "xmin": x - hw, "ymin": y - hh, "xmax": x + hw, "ymax": y + hh,
                     "x_px": float(x), "y_px": float(y)})
    return pd.DataFrame(rows)


def read_annotations(paths):
    """The run's foci checked for training data (empty table if there are none yet)."""
    if not paths.focus_annotations.exists():
        return pd.DataFrame(columns=ANNOTATION_COLUMNS)
    df = pd.read_csv(paths.focus_annotations, dtype={"scale_id": str, "decision": str, "source": str,
                                                      "note": str, "decided": str})
    return df.reindex(columns=ANNOTATION_COLUMNS)


def save_annotation(paths, scale_id, box=None, source="", note=""):
    """Record (or change) the checked focus box of a scale; box None: no usable focus."""
    if box is not None and not (box[0] < box[2] and box[1] < box[3]):
        raise ValueError("the focus box is empty")
    row = {"scale_id": scale_id, "decision": "no_focus" if box is None else "focus",
           **dict(zip(BOX, [None] * 4 if box is None else (int(round(v)) for v in box), strict=True)),
           "source": source, "note": note or "", "decided": _now()}
    df = read_annotations(paths)
    df = pd.concat([df[df["scale_id"] != scale_id], pd.DataFrame([row])], ignore_index=True)
    paths.focus_annotations.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(paths.focus_annotations, df.to_csv(index=False))


def annotation_queue(paths):
    """All scales of the run, each with the focus box in the results (`found`, None if there is
    none) and its checked annotation (`checked`: None, or decision, box and note)."""
    if not paths.summary_csv.exists():
        return []
    ids = pd.read_csv(paths.summary_csv, dtype={"scale_id": str})["scale_id"]
    found = {}
    if paths.focus_csv.exists():
        focus = pd.read_csv(paths.focus_csv, dtype={"scale_id": str}).dropna(subset=["xmin"])
        found = {r["scale_id"]: tuple(int(r[k]) for k in BOX) for r in focus.to_dict("records")}
    checked = {r["scale_id"]: {"decision": r["decision"], "note": "" if pd.isna(r["note"]) else r["note"],
                               "box": tuple(int(r[k]) for k in BOX) if r["decision"] == "focus" else None}
               for r in read_annotations(paths).to_dict("records")}
    return [{"scale_id": s, "found": found.get(s), "checked": checked.get(s)} for s in ids]


def scale_jpg(paths, input_dir, scale_id):
    """The run's 8-bit jpeg copy of a scale (work/scales), recreated from the original
    input image if work/ was deleted."""
    jpg = paths.scales / f"{scale_id}.jpg"
    if not jpg.exists():
        originals = {Path(p).stem: p for p in list_input_images(input_dir)}
        if scale_id not in originals:
            raise FileNotFoundError(f"Scale image '{scale_id}' not found in {jpg.parent} or {input_dir}")
        jpg.parent.mkdir(parents=True, exist_ok=True)
        bits = (read_json(paths.info) or {}).get("input_bit_depth")   # as the run scaled 16-bit images
        tiff_to_jpg(originals[scale_id], str(jpg), bits)
    return jpg


def _voc_xml(filename, size, box, label="focus"):
    w, h = size
    ann = ET.Element("annotation")
    ET.SubElement(ann, "folder").text = "images"
    ET.SubElement(ann, "filename").text = filename
    ET.SubElement(ET.SubElement(ann, "source"), "database").text = "SSCD manual focus"
    s = ET.SubElement(ann, "size")
    for k, v in (("width", w), ("height", h), ("depth", 3)):
        ET.SubElement(s, k).text = str(v)
    ET.SubElement(ann, "segmented").text = "0"
    obj = ET.SubElement(ann, "object")
    for k, v in (("name", label), ("pose", "Unspecified"), ("truncated", "0"), ("difficult", "0")):
        ET.SubElement(obj, k).text = v
    bb = ET.SubElement(obj, "bndbox")
    # clipped to the image, as annotation tools do
    for k, v, hi in (("xmin", box[0], w), ("ymin", box[1], h), ("xmax", box[2], w), ("ymax", box[3], h)):
        ET.SubElement(bb, k).text = str(int(min(max(v, 0), hi)))
    ET.indent(ann)
    return ET.ElementTree(ann)


def export_annotations(paths, input_dir, include_detected=False):
    """
    Write the run's checked and manual foci as Pascal VOC annotations, with the scale
    images, to <run>/annotations/focus/{images,xml}/ plus a manifest.csv. A checked focus
    replaces a manual one; scales checked as having no usable focus are left out. With
    include_detected, the foci found by the detector but not checked are added too, marked
    'detected (unverified)' in the manifest. An earlier export is replaced.

    Returns (export folder, number of annotations).
    """
    final = paths.root / "annotations" / "focus"
    final.parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=final.parent, prefix=".focus-"))
    (out / "images").mkdir()
    (out / "xml").mkdir()

    decisions = read_corrections(paths)
    focus = (pd.read_csv(paths.focus_csv, dtype={"scale_id": str, "focus_method": str})
             if paths.focus_csv.exists() else pd.DataFrame(columns=["scale_id", "focus_method"]))
    rows = manual_focus_rows(decisions, focus_box_size(paths))
    rows = rows.assign(source="manual")
    checked = read_annotations(paths)
    if len(checked):
        if len(rows):
            rows = rows[~rows["scale_id"].isin(checked["scale_id"])]
        rows = pd.concat([rows, checked[checked["decision"] == "focus"]
                          .assign(source=lambda d: "checked (" + d["source"] + ")")], ignore_index=True)
    if include_detected:
        detected = focus[(focus.get("focus_method") != MANUAL) & focus["xmin"].notna()]
        done = set(checked["scale_id"]) | set(rows["scale_id"] if len(rows) else [])
        detected = detected[~detected["scale_id"].isin(done)]
        rows = pd.concat([rows, detected.assign(source="detected (unverified)")], ignore_index=True)

    manifest = []
    for r in rows.to_dict("records"):
        jpg = scale_jpg(paths, input_dir, r["scale_id"])
        with Image.open(jpg) as im:
            size = im.size
        name = f"{r['scale_id']}.jpg"
        shutil.copyfile(jpg, out / "images" / name)
        box = (r["xmin"], r["ymin"], r["xmax"], r["ymax"])
        _voc_xml(name, size, box).write(out / "xml" / f"{r['scale_id']}.xml", encoding="utf-8")
        manifest.append({"scale_id": r["scale_id"], "source": r["source"],
                         "focus_method": r.get("focus_method"),
                         "xmin": int(box[0]), "ymin": int(box[1]), "xmax": int(box[2]), "ymax": int(box[3])})
    pd.DataFrame(manifest, columns=["scale_id", "source", "focus_method", "xmin", "ymin", "xmax", "ymax"]
                 ).to_csv(out / "manifest.csv", index=False)
    # renaming the old export first fails as a whole if one of its files is open
    old = final.with_name(f".focus-old-{out.name}")
    try:
        if final.exists():
            final.rename(old)
        out.rename(final)
    except OSError:
        if old.exists() and not final.exists():
            old.rename(final)
        shutil.rmtree(out, ignore_errors=True)
        raise
    shutil.rmtree(old, ignore_errors=True)
    return final, len(manifest)
