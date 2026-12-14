"""eval_detector.py: evaluating detections against annotations (no trained weights needed)."""

import shutil
import subprocess
import sys

import pandas as pd
import pytest
from PIL import Image

from conftest import REPO_DIR

EXAMPLE = REPO_DIR / "data" / "eval_example"


def _evaluate(tmp_path, img_dir, anns_dir, dets_csv, *extra):
    out = tmp_path / f"eval{len(list(tmp_path.glob('eval*')))}"   # a new folder each time
    result = subprocess.run(  # noqa: S603 - our own script
        [sys.executable, str(REPO_DIR / "eval_detector.py"), "--img_dir", str(img_dir), "--anns_dir", str(anns_dir),
         "--dets_csv", str(dets_csv), "--eval_dir", str(out), "--plot_dets_vs_anns", "false", *extra],
        cwd=REPO_DIR, capture_output=True, text=True)
    return result, out


def _ap(out):
    text = (out / "results" / "evaluation_results.txt").read_text()
    return float(text.split("AP: ")[1].split("%")[0])


def test_bundled_example(tmp_path):
    result, out = _evaluate(tmp_path, EXAMPLE / "imgs", EXAMPLE / "anns", EXAMPLE / "detections.csv")
    assert result.returncode == 0, result.stderr[-2000:]
    assert _ap(out) == 95.57
    by_image = pd.read_csv(out / "results" / "results_by_image.csv")
    assert len(by_image) == 7
    assert (by_image["TP"].sum(), by_image["FP"].sum(), by_image["FN"].sum()) == (455, 38, 17)
    text = (out / "results" / "evaluation_results.txt").read_text()
    assert "MCE: 1.3753" in text          # mean centre error from exact (not truncated) box centres


def test_manual_foci_are_not_evaluated_as_detections(tmp_path):
    # a run's focus.csv: one focus found by the detector, one set by hand (no score)
    imgs, anns = tmp_path / "imgs", tmp_path / "anns"
    imgs.mkdir()
    anns.mkdir()
    for name in ("a", "b"):
        Image.new("RGB", (100, 100)).save(imgs / f"{name}.jpg")
        (anns / f"{name}.xml").write_text(
            "<annotation><object><name>focus</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>30</xmax>"
            "<ymax>30</ymax></bndbox></object></annotation>")
    run = tmp_path / "run"
    (run / "results").mkdir(parents=True)
    pd.DataFrame({"scale_id": ["a", "b"], "class_name": "focus", "score": [0.9, None],
                  "focus_method": ["standard", "manual"], "xmin": 10, "ymin": 10, "xmax": 30, "ymax": 30}
                 ).to_csv(run / "results" / "focus.csv", index=False)
    pd.DataFrame({"scale_id": ["a", "b"]}).to_csv(run / "results" / "scales_summary.csv", index=False)

    result, out = _evaluate(tmp_path, imgs, anns, run / "results" / "focus.csv")
    assert result.returncode == 0, result.stderr[-2000:]
    assert _ap(out) == 50.0                      # 'b' counts as a missed focus, not as a hit


def test_annotation_without_boxes_and_missing_annotations(tmp_path):
    imgs, anns = tmp_path / "imgs", tmp_path / "anns"
    shutil.copytree(EXAMPLE / "imgs", imgs)
    shutil.copytree(EXAMPLE / "anns", anns)
    first, second = sorted(anns.glob("*.xml"))[:2]
    first.write_text("<annotation><filename>x.jpg</filename></annotation>")   # nothing labelled
    second.unlink()                                                             # no annotation file

    result, _ = _evaluate(tmp_path, imgs, anns, EXAMPLE / "detections.csv")
    assert result.returncode != 0 and "--missing_anns empty" in result.stderr    # stops, never asks
    result, out = _evaluate(tmp_path, imgs, anns, EXAMPLE / "detections.csv", "--missing_anns", "empty")
    assert result.returncode == 0, result.stderr[-2000:]
    assert (out / "results" / "evaluation_results.txt").exists()



def test_label_with_spaces_gives_a_clear_error(tmp_path):
    from sscd_libs.data_processing import pascal_to_evaltxt

    (tmp_path / "a.xml").write_text("<annotation><object><name>my circulus</name><bndbox><xmin>1</xmin>"
                                    "<ymin>1</ymin><xmax>5</xmax><ymax>5</ymax></bndbox></object></annotation>")
    with pytest.raises(ValueError, match="single words"):
        pascal_to_evaltxt(str(tmp_path), "a", str(tmp_path))
    (tmp_path / "b.xml").write_text("<annotation><object><name> circulus </name><bndbox><xmin>1</xmin>"
                                    "<ymin>1</ymin><xmax>5</xmax><ymax>5</ymax></bndbox></object></annotation>")
    pascal_to_evaltxt(str(tmp_path), "b", str(tmp_path))      # surrounding spaces: stripped
    assert (tmp_path / "b.txt").read_text().split() == ["circulus", "1", "1", "5", "5"]
