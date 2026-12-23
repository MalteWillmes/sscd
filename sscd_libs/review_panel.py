"""
The web app's focus review (sscd_app.py): set the focus by hand on the scales of a
completed run where SSCD found no focus, apply the corrections, and export them as
training annotations. The logic lives in sscd_libs/manual_focus.py and manual_focus.py.
"""

from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates

from sscd_libs import manual_focus as mf
from sscd_libs.jobs import manual_focus_state, start_manual_focus
from sscd_libs.outputs import open_run
from sscd_libs.runcontrol import read_json

OVERVIEW_WIDTH = 900   # px the whole scale is shown at
ZOOM_SIDE = 320        # px of the scale image shown in the enlarged view
ZOOM_WIDTH = 640       # px the enlarged view is shown at (2x)
MARK = (230, 30, 30)

STATE_LABELS = {
    "pending": "to review",
    "focus": "focus set",
    "no_focus": "no usable focus",
    "applied": "applied",
}


@st.cache_resource(max_entries=2, show_spinner=False)
def _load_scale(path, mtime):
    with Image.open(path) as im:
        full = im.convert("RGB")
    overview = full.copy()
    overview.thumbnail((OVERVIEW_WIDTH, OVERVIEW_WIDTH * 2))
    return full, overview


def _marked(im, point, box, scale, offset=(0, 0)):
    """A copy of `im` with the focus point and its box drawn (point/box in scale-image pixels)."""
    im = im.copy()
    if point is None:
        return im
    d = ImageDraw.Draw(im)
    x, y = (point[0] - offset[0]) * scale, (point[1] - offset[1]) * scale
    hw, hh = box[0] / 2 * scale, box[1] / 2 * scale
    d.rectangle([x - hw, y - hh, x + hw, y + hh], outline=MARK, width=2)
    r = max(6, hw)
    d.line([x - r * 1.6, y, x - r * 0.6, y], fill=MARK, width=2)
    d.line([x + r * 0.6, y, x + r * 1.6, y], fill=MARK, width=2)
    d.line([x, y - r * 1.6, x, y - r * 0.6], fill=MARK, width=2)
    d.line([x, y + r * 0.6, x, y + r * 1.6], fill=MARK, width=2)
    return im


def _new_click(key, click):
    """True once per click of an image (the component keeps returning its last click)."""
    if not click:
        return False
    stamp = click.get("unix_time")
    if st.session_state.get(f"{key}_seen") == stamp:
        return False
    st.session_state[f"{key}_seen"] = stamp
    return True


def _points(run):
    """Focus points clicked but not yet saved, per run and scale."""
    return st.session_state.setdefault("mf_points", {}).setdefault(run, {})


def _scale_key(run):
    return f"mf_scale:{run}"


def _next_pending(queue, after):
    ids = [q["scale_id"] for q in queue if q["state"] == "pending"]
    later = [s for s in ids if s != after]
    return later[0] if later else None


def _save(paths, queue, scale_id, decision, point=None, note=""):
    try:
        if decision == "focus":
            mf.save_decision(paths, scale_id, "focus", *point)
        else:
            mf.save_decision(paths, scale_id, "no_focus", note=note)
    except (ValueError, OSError) as err:   # OSError: e.g. the corrections file open in Excel
        st.session_state.mf_error = f"Not saved: {err}"
        return
    nxt = _next_pending(queue, scale_id)
    if nxt:
        st.session_state[_scale_key(paths.root.name)] = nxt


def _undo(paths, scale_id):
    try:
        mf.remove_decision(paths, scale_id)
    except (ValueError, OSError) as err:
        st.session_state.mf_error = f"Not undone: {err}"
    _points(paths.root.name).pop(scale_id, None)


def _apply(run_dir):
    if not start_manual_focus(run_dir):
        st.session_state.mf_error = "Corrections are already being applied to this run."


@st.fragment
def focus_review_panel(run_dir):
    """Focus review for the run in `run_dir` (shown when it has scales without a focus)."""
    try:
        paths = open_run(run_dir)
    except FileNotFoundError:
        return  # a run that is still starting has no run_info.json yet
    info = read_json(paths.info) or {}
    queue = mf.review_queue(paths)
    if not queue:
        return

    st.divider()
    st.subheader("Focus review")
    open_items = [q for q in queue if q["state"] != "applied"]
    n_applied = len(queue) - len(open_items)
    st.caption(f"{len(queue)} scale(s) where SSCD found no focus: set the focus by hand, or mark the scale as "
               f"having no usable focus. Corrected scales are added to this run's results "
               f"(focus_method = manual). {n_applied} applied so far.")

    if info.get("status") != "completed":
        st.info("Only a completed run can be corrected." if info.get("status") in ("failed", "stopped")
                else "The focus review is available when the run has completed.")
        return
    job = manual_focus_state(run_dir)
    if job["state"] in ("starting", "running"):
        st.info("Focus corrections are being applied - see the progress above.")
        return
    if job["state"] == "failed":
        st.error(f"Applying the corrections failed: {job['error'] or 'see the log above'}. The results are "
                 "unchanged; you can apply them again.")
    if err := st.session_state.pop("mf_error", None):
        st.error(err)

    if open_items:
        _review_one(paths, run_dir, queue, open_items, info)
    else:
        st.success("All scales without a focus have been reviewed and applied.")


def _pick(full, overview, points, scale_id, box, key):
    """The scale and an enlarged view of its focus, both clickable; a click updates points[scale_id]."""
    point = points.get(scale_id)
    col_all, col_zoom = st.columns([3, 2])
    with col_all:
        name = key.format("over")
        click = streamlit_image_coordinates(_marked(overview, point, box, overview.width / full.width),
                                            key=name, width="stretch", cursor="crosshair")
        if _new_click(name, click):
            k = full.width / click["width"]
            points[scale_id] = (int(round(click["x"] * k)), int(round(click["y"] * k)))
            st.rerun(scope="fragment")
    with col_zoom:
        if point is None:
            st.info("The enlarged view appears after the first click.")
            return
        side = max(ZOOM_SIDE, 2 * max(box))
        x0 = int(min(max(point[0] - side // 2, 0), max(full.width - side, 0)))
        y0 = int(min(max(point[1] - side // 2, 0), max(full.height - side, 0)))
        crop = full.crop((x0, y0, x0 + side, y0 + side)).resize((ZOOM_WIDTH, ZOOM_WIDTH))
        name = key.format("zoom")
        click = streamlit_image_coordinates(_marked(crop, point, box, ZOOM_WIDTH / side, offset=(x0, y0)),
                                            key=name, width="stretch", cursor="crosshair")
        if _new_click(name, click):
            k = side / click["width"]
            points[scale_id] = (int(round(x0 + click["x"] * k)), int(round(y0 + click["y"] * k)))
            st.rerun(scope="fragment")


def _review_one(paths, run_dir, queue, open_items, info):
    run = paths.root.name
    ids = [q["scale_id"] for q in open_items]
    if st.session_state.get(_scale_key(run)) not in ids:
        st.session_state[_scale_key(run)] = next((q["scale_id"] for q in open_items if q["state"] == "pending"),
                                                 ids[0])
    states = {q["scale_id"]: q for q in open_items}
    scale_id = st.selectbox("Scale", ids, key=_scale_key(run),
                            format_func=lambda s: f"{s}  ({STATE_LABELS[states[s]['state']]})")
    item = states[scale_id]
    key = f"{run}:{scale_id}"   # widget keys: per run and scale

    points = _points(run)
    if scale_id not in points and item["decision"] == "focus":
        points[scale_id] = (int(item["x_px"]), int(item["y_px"]))
    point = points.get(scale_id)

    try:
        jpg = mf.scale_jpg(paths, info["input_dir"], scale_id)
        full, overview = _load_scale(str(jpg), jpg.stat().st_mtime)
    except (OSError, ValueError) as err:
        st.error(f"The image of {scale_id} cannot be shown: {err}. (work/scales was deleted and the run's "
                 "input folder has moved or changed?)")
        return
    box = mf.focus_box_size(paths, full.width)

    st.caption("Click the centre of the focus. Then refine it on the enlarged view on the right, if needed.")
    _pick(full, overview, points, scale_id, box, f"mf_{{}}:{key}")
    if point is not None:
        st.caption(f"Focus at x = {point[0]}, y = {point[1]} px. The box ({box[0]} x {box[1]} px, the "
                   "median of this run's detected foci) sets the transect width.")

    col_set, col_none = st.columns(2)
    with col_set:
        st.button("Set focus here", type="primary", disabled=point is None, width="stretch",
                  on_click=_save, args=(paths, queue, scale_id, "focus", point))
    with col_none:
        with st.popover("No usable focus", width="stretch"):
            reason = st.text_input("Reason (recorded in scales_summary.csv)", key=f"mf_reason:{key}",
                                   placeholder="e.g. regenerated scale, focus damaged")
            st.button("Mark as no usable focus", key=f"mf_none:{key}",
                      on_click=_save, args=(paths, queue, scale_id, "no_focus", None, reason))
    if item["state"] in ("focus", "no_focus"):
        st.button("Undo the decision for this scale", type="tertiary", on_click=_undo, args=(paths, scale_id))

    decided = [q for q in open_items if q["state"] in ("focus", "no_focus")]
    n_left = sum(q["state"] == "pending" for q in open_items)
    st.write(f"**{len(decided)}** decided, **{n_left}** still to review.")
    st.button(f"Apply {len(decided)} correction(s)", disabled=not decided, on_click=_apply, args=(run_dir,),
              help="Cuts the transects and detects the circuli for the corrected scales and adds them to this "
                   "run's results. Runs in the background, like a run.")


def _save_check(paths, scale_id, box, source, note=""):
    try:
        mf.save_annotation(paths, scale_id, box, source, note)
    except (ValueError, OSError) as err:
        st.session_state.mf_error = f"Not saved: {err}"
        return
    left = [q["scale_id"] for q in mf.annotation_queue(paths) if q["checked"] is None]
    if left:
        st.session_state[f"fa_scale:{paths.root.name}"] = left[0]


@st.fragment
def training_data_panel(run_dir):
    """Check every focus of a completed run and export them as training data."""
    try:
        paths = open_run(run_dir)
    except FileNotFoundError:
        return
    info = read_json(paths.info) or {}
    queue = mf.annotation_queue(paths) if info.get("status") == "completed" else []
    if not queue:
        return
    st.divider()
    st.subheader("Training data")
    st.caption("Check the focus of every scale to train or evaluate a focus detector. This does not change "
               "the run's results.")
    if st.toggle("Check foci", key=f"fa_on:{paths.root.name}"):
        if err := st.session_state.pop("mf_error", None):
            st.error(err)
        _check_one(paths, queue, info)
    _export(paths, info)


def _check_one(paths, queue, info):
    run = paths.root.name
    blind = st.checkbox("Hide the focus SSCD found (for a test set, so its guess does not influence yours)",
                        key=f"fa_blind:{run}")
    items = {q["scale_id"]: q for q in queue}
    n_done = sum(q["checked"] is not None for q in queue)
    st.progress(n_done / len(queue), text=f"{n_done} of {len(queue)} scales checked")
    sel = f"fa_scale:{run}"
    if st.session_state.get(sel) not in items:
        st.session_state[sel] = next((s for s, q in items.items() if q["checked"] is None), queue[0]["scale_id"])
    labels = {None: "to check", "focus": "checked", "no_focus": "not usable"}
    scale_id = st.selectbox("Scale", list(items), key=sel, format_func=lambda s:
                            f"{s}  ({labels[(items[s]['checked'] or {}).get('decision')]})")
    item = items[scale_id]
    try:
        jpg = mf.scale_jpg(paths, info["input_dir"], scale_id)
        full, overview = _load_scale(str(jpg), jpg.stat().st_mtime)
    except (OSError, ValueError) as err:
        st.error(f"The image of {scale_id} cannot be shown: {err}.")
        return

    saved = (item["checked"] or {}).get("box")
    start = saved or (None if blind else item["found"])
    w, h = (start[2] - start[0], start[3] - start[1]) if start else mf.focus_box_size(paths, full.width)
    key = f"{run}:{scale_id}:{blind}"
    points = st.session_state.setdefault("fa_points", {}).setdefault((run, blind), {})
    centre = ((start[0] + start[2]) // 2, (start[1] + start[3]) // 2) if start else None
    if centre and scale_id not in points:
        points[scale_id] = centre
    size = st.slider("Box size (%)", 40, 250, 100, 10, key=f"fa_size:{key}",
                     help="The box should just enclose the focus, the small area inside the innermost circulus.")
    w, h = w * size / 100, h * size / 100
    _pick(full, overview, points, scale_id, (w, h), f"fa_{{}}:{key}")

    point = points.get(scale_id)
    if point is not None and point == centre and size == 100:
        box, source = start, "confirmed"
    elif point is not None:
        box = (point[0] - w / 2, point[1] - h / 2, point[0] + w / 2, point[1] + h / 2)
        source = "adjusted" if start else "manual"
    if blind:
        source = "blind"
    col_set, col_none = st.columns(2)
    with col_set:
        st.button("Focus is correct" if point == centre and size == 100 and point else "Save this focus",
                  key=f"fa_save:{key}", type="primary", disabled=point is None, width="stretch", shortcut="Enter",
                  on_click=_save_check, args=(paths, scale_id, box, source) if point else None)
    with col_none:
        with st.popover("Not usable", width="stretch"):
            reason = st.selectbox("Reason", ["no visible focus", "regenerated scale", "more than one scale",
                                             "no scale", "other"], key=f"fa_reason:{key}")
            st.button("Mark as not usable", key=f"fa_none:{key}", on_click=_save_check,
                      args=(paths, scale_id, None, "blind" if blind else "", reason))


def _export(paths, info):
    with st.expander("Export as training data"):
        st.caption("Writes the checked and the manually set foci as Pascal VOC annotations, with the scale images, to "
                   "`annotations/focus/` in the run folder: training data for the focus detector, and ground "
                   "truth for evaluating another run or a retrained detector on these scales.")
        include = st.checkbox("Also export detected foci that were not checked (marked as unverified)",
                              key="mf_export_detected")
        if st.button("Export focus annotations"):
            try:
                with st.spinner("Exporting..."):
                    out, n = mf.export_annotations(paths, info["input_dir"], include_detected=include)
                st.success(f"{n} annotation(s) written to `{Path(out)}`")
            except (OSError, ValueError) as err:
                st.error(f"Export failed: {err}. (A file of the previous export open in another program?)")
