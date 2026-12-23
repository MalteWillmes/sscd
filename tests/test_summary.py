"""results/scales_summary.csv."""

import math
import shutil

import pandas as pd

import sscd


def test_scales_summary_counts_and_means():
    focus = pd.DataFrame({"scale_id": ["A", "B"], "score": [0.99, 0.2], "focus_method": ["standard", "low_threshold"],
                          "n_focus_boxes": [2, 1]})
    # A: 3 transects, the one at 90 degrees without circuli; B: 2 transects, both empty; C: no focus
    transects = ["A_0", "A_45", "A_90", "B_0", "B_45"]
    circuli = pd.DataFrame({"scale_id": ["A"] * 7, "angle_deg": [0, 0, 0, 0, 45, 45, 45],
                            "spacing_px": [None, 10, 12, 11, None, 9, 13]})
    s = sscd.scales_summary(["A", "B", "C"], focus, transects, circuli).set_index("scale_id")

    assert s.loc["A", "focus_method"] == "standard" and s.loc["B", "focus_method"] == "low_threshold"
    assert s.loc["A", "n_focus_boxes"] == 2
    assert s.loc["A", "n_transects"] == 3
    assert s.loc["A", "total_n_circuli"] == 7
    assert s.loc["A", "mean_n_circuli"] == 3.5          # 7 circuli / 2 transects with circuli
    assert s.loc["A", "median_spacing_px"] == 11.0
    assert s.loc["A", "transects_without_circuli"] == "90"
    assert math.isnan(s.loc["B", "mean_n_circuli"])      # only empty transects
    assert s.loc["B", "transects_without_circuli"] == "0;45"
    assert not s.loc["C", "focus_found"] and s.loc["C", "n_transects"] == 0


def test_scale_ids_with_underscores():
    focus = pd.DataFrame({"scale_id": ["N Esk_2018_1"], "score": [0.9], "focus_method": ["standard"],
                          "n_focus_boxes": [1]})
    circuli = pd.DataFrame({"scale_id": ["N Esk_2018_1"], "angle_deg": [45], "spacing_px": [None]})
    s = sscd.scales_summary(["N Esk_2018_1"], focus, ["N Esk_2018_1_45"], circuli)
    assert s.loc[0, "n_transects"] == 1 and s.loc[0, "total_n_circuli"] == 1


def test_circuli_beyond_the_outline_are_marked():
    circuli = pd.DataFrame({"scale_id": ["A", "A", "A", "B"], "angle_deg": [0, 0, 90, 0],
                            "dist_from_focus_px": [520.0, 600.0, 100.0, 50.0]})   # 520: within 5%
    morph = {"A": {"radius_0_px": 500.0, "radius_90_px": None}}   # no radius at 90; B: no outline
    marked = sscd.mark_beyond_outline(circuli, morph)["beyond_outline"]
    assert marked.tolist()[:2] == [False, True]
    assert pd.isna(marked.iloc[2]) and pd.isna(marked.iloc[3])


def test_a_scale_with_two_focus_boxes_is_listed_once(tmp_path, monkeypatch, example_scales):
    scale = "N Esk NC_2018_186"
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    shutil.copy(example_scales / f"{scale}.tif", imgs)
    boxes = pd.DataFrame({"img_id": scale, "detection_nr": [1, 2], "class_name": "focus", "score": [0.9, 0.6],
                          "xmin": [1900, 900], "ymin": [1300, 900], "xmax": [1960, 960], "ymax": [1370, 970],
                          "img_prop": 0.0004})
    monkeypatch.setattr(sscd, "detect", lambda **kwargs: boxes)
    monkeypatch.setattr(sscd, "transects_and_circuli", lambda *args: (
        [], pd.DataFrame(columns=sscd.CIRCULI_COLUMNS), pd.DataFrame({"score": [0.0]})))
    paths = sscd.new_run(str(tmp_path / "out"), None, None)
    args = {"img_dir": str(imgs), "dets_separate_files": False, "plot_dets": False, "focus_retry": True,
            "overlays": False, "transect_angles": [90]}
    counts = sscd.run_pipeline(args, paths, sscd.RunControl(paths.root))

    assert counts["scales"] == counts["focus_found"] == 1
    summary = pd.read_csv(paths.summary_csv)
    assert summary["scale_id"].tolist() == [scale] and summary.loc[0, "n_focus_boxes"] == 2
    assert not pd.read_csv(paths.outlines_csv).duplicated(["scale_id", "point_nr"]).any()
