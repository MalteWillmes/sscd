# SSCD - Salmon Scale Circuli Detector

Finds the focus (centre) of salmon scale images and detects the circuli (growth rings) along
radial transects, using two YOLOv3 detectors.

> **Please cite the original method and model:**
> Hanson NN, Ounsley JP, Henry J, Terzić K, Caneco B (2024). Automatic detection of fish scale
> circuli using deep learning. *Biology Methods and Protocols* 9(1): bpae056.
> https://doi.org/10.1093/biomethods/bpae056

The original code by Bruno Caneco is at
[bitbucket.org/ffl-salmon-at-sea/sscd](https://bitbucket.org/ffl-salmon-at-sea/sscd/src/main/).
This is a fork of [NINAnor/sscd](https://github.com/NINAnor/sscd), updated for TensorFlow
2.16+/Keras 3, with a web app, overlays and a new output layout.

- [Getting started](#getting-started)
- [Outputs](#outputs)
- [Web app](#web-app)
- [Command line](#command-line)
- [Evaluating the detectors](#evaluating-the-detectors)
- [Training](#training)
- [Development](#development)
- [Quick notes (Windows paths)](#quick-notes-windows-paths)


## Getting started

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) (Windows PowerShell:
   `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`).
2. Get the code: `git clone https://github.com/MalteWillmes/sscd.git` (or download the ZIP).
3. Start the web app: double-click `start_sscd.bat` (Windows) or run `./start_sscd.sh` (Linux/macOS).
   A desktop shortcut on Windows: right-click the desktop > *New* > *Shortcut*, enter
   `cmd.exe /c "<SSCD folder>\start_sscd.bat"` and name it SSCD; for the SSCD icon, open its
   *Properties* > *Change Icon...* and choose `assets\sscd_icon.ico`. (This also works where
   Windows is set to open `.bat` files in an editor instead of running them.)

The first start installs everything (a few minutes, including a suitable Python - SSCD needs
3.11 or 3.12) and offers to download the trained weights (~790 MB, into the SSCD folder's
`data/` - in a Dropbox/OneDrive folder they are synced too). Windows: see
[Quick notes](#quick-notes-windows-paths) for long paths and Dropbox.

**For the command line / development**, set up the environment in the SSCD folder:

```bash
uv sync --dev --extra gui
uv run python -m sscd_libs.fetch weights
```

Re-run `uv sync --dev --extra gui` after pulling changes (plain `uv sync` removes the GUI packages).
This makes a second environment, in `.venv` in the SSCD folder - separate from the one
`start_sscd.bat` keeps in `%LOCALAPPDATA%`. On Windows, if the SSCD folder is in Dropbox/OneDrive
or has a long path, first point uv elsewhere (see [Quick notes](#quick-notes-windows-paths)).


## Outputs

Every run gets a new folder; results are never overwritten (applying [manual focus](#manual-focus)
corrections adds to a run's tables). The **output root** is, in this order: `--output_root`, the
`SSCD_OUTPUT_ROOT` environment variable, `output_root` in the [settings file](#settings-shared-server),
or by default `C:\sscd_outputs` (`~/sscd_outputs` on Linux/macOS, or if `C:\` is not writable).

```
<output root>
 ├── runs/<date>_<time>[_<run name>]/
 │    ├── run_info.json          input folder, parameters, code version, status, counts
 │    ├── sscd.log, progress.json (console.log, STOP: runs started from the GUI)
 │    ├── results/
 │    │    ├── circuli.csv        one row per circulus
 │    │    ├── focus.csv          focus per scale
 │    │    ├── scales_summary.csv one row per input scale
 │    │    ├── outlines.csv       scale outline points (see Scale morphometrics)
 │    │    ├── focus_corrections.csv  foci set by hand (see Manual focus)
 │    │    └── per_image/         one txt per image (--dets_separate_files True)
 │    ├── overlays/              <scale>_overlay.jpg: outline and circuli drawn on the scale
 │    ├── annotations/           foci checked for training data, and their export (Pascal VOC)
 │    └── work/                  images of each step - can be deleted once checked (keep
 │                               scales/ and transects/ to evaluate the detectors)
 │         ├── scales/           jpeg copies of the input scales
 │         ├── focus/            focus drawn on each scale; no_focus/, second_pass/
 │         ├── outline/          outline, length and radii drawn on each scale
 │         ├── transects/        the transect images
 │         └── circuli/          circuli drawn on each transect; no_circuli/
 └── evaluations/<date>_<time>[_<name>]/
```

**`circuli.csv`**: `scale_id`, `transect_id` (`<scale id>_<angle>`), `angle_deg`, `circulus_nr`
(from the focus outwards), `class_name`, `score`, `spacing_px` (to the previous circulus),
`dist_from_focus_px`, `beyond_outline`, `x_px`/`y_px` (centre on the scale image),
`xmin`...`ymax` (box in the transect image). Distances are in pixels of the original image. Only
transects with circuli appear; `scales_summary.csv` lists every scale and its transects without
circuli. Transects run to the image border, not to the scale's edge: `beyond_outline` is `True`
for a detection more than 5% farther from the focus than the scale's outline along its transect
- on the slide or on debris rather than on the scale - so these can be excluded (empty where the
scale has no outline radius in that direction). The 5% keeps real outermost circuli where the
outline lies slightly inside a faint margin (see below).

**`focus.csv`**: `scale_id`, `class_name`, `score`, `focus_method`, `n_focus_boxes`,
`xmin`...`ymax` (box), `x_px`/`y_px` (centre). Only scales with a focus appear; a focus set by
hand has no `score`.

**`scales_summary.csv`**: `scale_id`, `focus_found`, `focus_score`, `focus_method`,
`n_focus_boxes`, `n_transects`, `total_n_circuli`, `n_circuli_beyond_outline`, `mean_n_circuli` (per transect with at least
one circulus), `median_spacing_px`, `transects_without_circuli` (angles), the scale
morphometrics (`outline_found`, `area_px2`, `perimeter_px`, `length_px`, `width_px`, `solidity`,
`radius_<angle>_px`, `outline_flags`; see below) and `review_note` (manual focus review).

**`outlines.csv`**: `scale_id`, `point_nr`, `x_px`, `y_px` - the outline of each scale as a
closed polygon in pixels of the scale image.

**Scale morphometrics** (every scale, in pixels - not yet calibrated to µm):
- the outline is found from the image itself (no trained model): the scale is busier (circuli)
  and darker than the slide; debris touching it is cut off. On synthetic scales the outline lies
  within about 2 px of the true edge. On real scales whose margin is faint (the outermost
  circulus barely visible), it can follow the last clearly visible circulus instead - a few
  percent inside the edge, so area and radii are then slightly underestimated.
- `area_px2`, `perimeter_px` of the outline; `length_px` and `width_px` are the maximum and
  minimum Feret diameters (largest and smallest caliper width), so they don't depend on how the
  scale lies in the image; `solidity` = area / convex hull area.
- `radius_<angle>_px`: distance from the focus to the outline along each transect angle - the
  scale radius for back-calculation, measured on the same transects as the circuli.
- `outline_flags` - check these scales (outlines drawn in `work/outline/` with `--plot_dets True`):
  - `touches the image border`: the scale is cut off, so its area, perimeter and length are
    too small (the radii along transects that don't reach the cut are unaffected). This is
    common when the image is not much larger than the scale: in a test set of 110 scales imaged
    at 3840 x 2160 pixels, the posterior field ran off the bottom of the frame in 99. To measure
    whole scales, image them so that the entire scale fits in the frame.
  - `irregular outline`: solidity below 0.90, e.g. part of a faint scale missed.
  - `focus outside the outline`, `no outline found`.

**Focus QC flags**
- `focus_method`: `standard`, or found in the **second pass**, which retries only scales without
  a focus: `padded` (image padded to the training aspect ratio, 3840 x 2748) and then
  `low_threshold` (best box above `--focus_low_threshold`, default 0.1). In a test set of 110
  scales imaged at 3840 x 2160 pixels, it found 7 of the 16 foci the standard pass missed, with no
  false ones. Check these scales on the overlays.
  `manual`: set by hand after the run (see [Manual focus](#manual-focus)).
- `n_focus_boxes` > 1: several focus boxes were found; the most confident one is used. All boxes
  are drawn in `work/focus` - check for several scales in one image or a false detection.
- Identical duplicate image files are reported (GUI and run warnings), as they would be counted twice.
- 16-bit images: many cameras store 10-14-bit data in 16-bit files. The bit depth is decided once
  for all images of a run, from the largest value among them (recorded as `input_bit_depth` in
  `run_info.json`), so images from one camera are all scaled alike.
- The circuli quality checks warn about spacings above 250 pixels - a value for images like the
  training images (3840 x 2748 at 6.25x); at other resolutions, judge the spacings accordingly.


## Web app

Start with `start_sscd.bat` / `start_sscd.sh`, the **SSCD: GUI (web app)** configuration in
VS Code, or `uv run --extra gui python -m streamlit run sscd_app.py`. It opens at
http://localhost:8501.

- Choose the image folder: type the path, *Choose folder...* (your computer's folder window),
  *Recent folders*, or *Browse folders*. The folder is checked immediately (images, clashing
  names, duplicates).
- Set a run name, transect angles and advanced options; start the run.
- Follow progress per stage, counts and warnings. *Stop run* ends after the current image; the
  run's images and log are kept, but the results tables are only written by a run that completes.

Runs are separate processes: they keep going if the browser is closed. One run executes at a
time per output root (also counting command-line runs); others wait in a queue. Overlays are on
by default.

### Manual focus

When a run has scales without a focus, a **Focus review** appears under the run in the web app.
For each of these scales:

- click the centre of the focus on the scale, and refine it on the enlarged view; then
  *Set focus here*, or
- *No usable focus* with a reason (e.g. regenerated scale), recorded as `review_note`.

*Apply* then cuts the transects and detects the circuli for the corrected scales, with the run's
own settings, and adds them to the run's results (`focus_method = manual`) - and to the overlays,
if the run drew overlays. It runs in the background and in the queue, like a run, one apply at a
time per run. Only scales without a focus can be corrected; nothing already in the results
changes. If applying fails, the results are unchanged and it can be applied again.

- The focus box of a manual focus - which sets the transect width (half its shorter side) - has
  the median size of the foci detected in the same run.
- The clicks are kept in `results/focus_corrections.csv`; `run_info.json` records each apply.

**Training data** (below the focus review) prepares annotations for a focus detector, without
changing the run's results. With *Check foci* on, go through all scales of the run: confirm the
focus SSCD found, click to correct or set it, adjust the box size, or mark the scale as not
usable. *Hide the focus SSCD found* gives unbiased annotations for a test set. The checks are
kept in `annotations/focus_annotations.csv`.

*Export as training data* writes the checked and manual foci as Pascal VOC annotations to
`annotations/focus/` (`images/`, `xml/` and a `manifest.csv`; an earlier export is replaced):
training data, or ground truth for `eval_detector.py`. Unchecked detected foci can be included,
marked as unverified in the manifest.

From the command line, e.g. with a corrections file written by hand: save it as
`results/focus_corrections.csv` in the run folder - a CSV with the columns `scale_id`, `decision`
(exactly `focus` or `no_focus`), `x_px`, `y_px` (focus centre, in pixels of the scale image) and
`note`:

```bash
uv run python manual_focus.py apply --run_dir "<run folder>"
uv run python manual_focus.py export --run_dir "<run folder>" [--include_detected]
```

### Settings (shared server)

Optional `~/.sscd/settings.toml` (or the file in `SSCD_SETTINGS`):

```toml
output_root = "/data/sscd_outputs"
allowed_input_roots = ["/mnt/scale_archive"]   # input folders the web app accepts; hides "Choose folder..."
max_concurrent_runs = 1
```

The app has no login and only listens on `localhost` (`.streamlit/config.toml`); expose it
through a reverse proxy with single sign-on. Everyone who can open it can see, stop and correct
every run. `allowed_input_roots` restricts the web app only, not `sscd.py` run directly.


## Command line

```bash
uv run python run_example.py                    # the 3 bundled example scales (--overlay, --eval, --no_plots;
                                                 # --eval evaluates the bundled example detections)
uv run python sscd.py --img_dir "Z:\scales\2024" --run_name 2024-batch1
uv run python overlay_detections.py --latest    # draw detections of the latest run onto the scales
uv run python manual_focus.py apply --run_dir "<run folder>"   # add foci set by hand (see Manual focus)
```

In VS Code: select the environment as interpreter (*Python: Select Interpreter*) - the
project's `.venv` after `uv sync`, or the one `start_sscd.bat` made in
`%LOCALAPPDATA%\sscd\envs\` (or your `UV_PROJECT_ENVIRONMENT`) - then use the configurations under
*Run and Debug* (GUI, example, a folder of scales, overlays). Yes/no options take `True`/`False`
(also `true`/`false`, `1`/`0`).

### `sscd.py` options

| Option | Description | Default |
|---|---|---|
| `--img_dir` | Folder of scale images (`.tif`/`.tiff`/`.jpg`/`.jpeg`, 8/16-bit, grey or colour); only read | |
| `--run_name` | Appended to the run folder name | |
| `--output_root` | Root folder for all outputs | `$SSCD_OUTPUT_ROOT`, else the settings file's `output_root`, else `C:\sscd_outputs` (Windows) / `~/sscd_outputs` |
| `--run_dir` | Write to exactly this new/empty folder instead | |
| `--transect_angles` | Transect directions in degrees (0 = right, 90 = up); each used once, as 0-359 | `0 45 90 135 180` |
| `--plot_dets` | Save the detections and outlines drawn on the images (`work/focus`, `work/outline`, `work/circuli`) | `True` |
| `--dets_separate_files` | Also one txt per image (`results/per_image/`) | `False` |
| `--transect_max_boxes` | Maximum detections per transect | `500` |
| `--overlays` | Draw overlays at the end of the run | `False` (GUI: `True`) |
| `--focus_retry` | Second focus pass for scales without a focus | `True` |
| `--focus_low_threshold` | Score threshold of the second pass's last step (`0`: skip) | `0.1` |

### `overlay_detections.py` options

| Option | Description | Default |
|---|---|---|
| `--run_dir` / `--latest` | A run folder, or the latest completed run | |
| `--output_root` | Where to look for `--latest` | as `sscd.py` |
| `--label_every` | Number every n-th circulus (0: none) | `0` |

Overlays show the scale's outline (white), the focus box (yellow), each transect's outline and a
tick at each circulus, one colour per transect. If `work/` was deleted, the original images are
used. `overlay_detections.py` redraws (replaces) a run's existing overlays.

### Speed and memory

About 1.2 GB RAM and well under a minute per scale on a laptop CPU. If it takes minutes per
scale (seen on Intel 12th-gen "U" laptop CPUs), disable oneDNN: `setx TF_ENABLE_ONEDNN_OPTS 0`
(Windows) or `export TF_ENABLE_ONEDNN_OPTS=0`. Results are unaffected; leave it on elsewhere.


## Evaluating the detectors

`eval_detector.py` compares detections with manual annotations (Pascal VOC XML) and reports
precision, recall, average precision, F1 and mean centre error. A clear drop compared to the
[metrics at the last training][5] suggests retraining. Step-by-step guide: [docs/sscd_evaluate.md][6].

```bash
uv run python eval_detector.py --img_dir "./data/eval_example/imgs/" --anns_dir "./data/eval_example/anns/" --dets_csv "./data/eval_example/detections.csv" --eval_name example --sep_plots True
```

| Option | Description | Default |
|---|---|---|
| `--img_dir` | Images to evaluate (`.jpg`/`.jpeg`, e.g. a run's `work/transects` or `work/scales`) | |
| `--anns_dir` | Annotations: Pascal VOC XML (or evaluator `.txt`), one file per image | |
| `--dets_csv` | A run's `results/circuli.csv` or `results/focus.csv` (or a CSV with `img_id`, `class_name`, `score`, `xmin`, `ymin`, `xmax`, `ymax`); foci set by hand are left out | |
| `--iou_threshold` | IoU needed for a true positive (`--iou_threshould`, the original spelling, also works) | `0.5` |
| `--missing_anns` | Images without an annotation file: `stop`, or `empty` - evaluate them as having no labelled objects | `stop` |
| `--eval_name` / `--output_root` / `--eval_dir` | Where to write, as for `sscd.py` | |
| `--plot_dets_vs_anns` | Plot detections vs annotations | `True` |
| `--sep_plots` | Separate plots for detections and annotations (`False` recommended for focus) | `False` |
| `--get_details` | Per-detection and per-annotation details | `False` |

Outputs (`<output root>/evaluations/...`): `results/evaluation_results.txt`,
`results/results_by_image.csv`, `results/<class>_PRC.png` (precision-recall curve, e.g.
`circulus_PRC.png`), with `--get_details` also `results/det_details.csv` and `gt_details.csv`,
`plots/`, `eval.log`, `eval_info.json`.

A detection is a true positive if its IoU (overlap / union with an annotation box) is at least
the threshold; extra detections on the same annotation are false positives. Annotations are
themselves imperfect - check the plots before concluding the detector got worse.
Metrics code adapted from [Object-Detection-Metrics][4].


## Training

The detectors are YOLOv3 models ([yolov3-tf2][7]) trained by Hanson et al. (2024). This version
runs the trained detectors but does not include training code; the original training protocol
and tools are in the [original SSCD repository](https://bitbucket.org/ffl-salmon-at-sea/sscd/src/main/)
(for TensorFlow 2 with Keras 2). Annotations in Pascal VOC format - e.g. the
[manual focus](#manual-focus) export - can be used to retrain a detector.


## Development

```bash
uv run python -m pytest                  # all tests (~4 min; slow ones need the weights)
uv run python -m pytest -m "not slow"    # fast tests only (no weights needed)
```

GitHub runs the tests (*Tests*: all on Linux, the fast ones on Windows) and the pre-commit
checks (*CI*) on every push. To run the
checks locally: `uv tool install pre-commit`, `pre-commit install`, `pre-commit run --all-files`
(not possible where `.exe` launchers in user folders are blocked). Formatting on save is off in
VS Code so that files keep upstream's style.

Updates from the NINA Python template (for maintainers):
`uvx --with copier-template-extensions copier update --trust --defaults`.

## Quick notes (Windows paths)

Windows limits paths to 260 characters unless
[long paths are enabled](https://learn.microsoft.com/windows/win32/fileio/maximum-file-path-limitation)
(needs admin rights). Without that:

- **SSCD folder:** `start_sscd.bat` keeps its environment in `%LOCALAPPDATA%\sscd\envs\`, so the
  SSCD folder can be anywhere. With `uv sync` inside a long path, TensorFlow's deep file paths
  break the install (import errors); keep the environment elsewhere with
  `setx UV_PROJECT_ENVIRONMENT "%LOCALAPPDATA%\sscd\venv"` (cmd) or
  `setx UV_PROJECT_ENVIRONMENT "$env:LOCALAPPDATA\sscd\venv"` (PowerShell).
- **Output root:** output files are named after the image and angle, so long image file names
  plus a deep output root can fail. The default `C:\sscd_outputs` is short for this reason; keep
  any other root (`SSCD_OUTPUT_ROOT`) short too.
- **Dropbox / OneDrive:** uv may fail with "incompatible hardlinks": `setx UV_LINK_MODE copy`.

`setx` applies to new terminals; restart VS Code afterwards.

**References:** [yolov3-tf2][7] · [Diagonal crop][9] · [Object-Detection-Metrics][4] · [YOLOv3][10]

[4]: https://github.com/rafaelpadilla/Object-Detection-Metrics
[5]: docs/sscd_evaluate.md#evaluation-metrics-on-test-set-on-latest-training
[6]: docs/sscd_evaluate.md
[7]: https://github.com/zzh8829/yolov3-tf2
[9]: https://github.com/jobevers/diagonal-crop
[10]: https://arxiv.org/pdf/1804.02767.pdf
