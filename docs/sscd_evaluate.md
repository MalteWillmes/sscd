# Evaluating SSCD's performance

### Overview

Here we provide a guide for evaluating the performance of the Salmon Scale Circuli Detector (SSCD) on new, unseen to training, images. SSCD is composed by two distinct object detection models, the **focus** and the **circulus** detectors, and evaluation must therefore be carried separately for each detector.

Performance evaluation is based on geometric-based comparisons between detections and *ground truth* data (also referred to as annotations). In the context of object detection, ground truths consist of (manually) marked bounding boxes delimiting target objects in images.

This guide assumes the detection step has been already carried out (using the [`sscd.py`](../README.md#command-line)  function), and the goal now is to assess the performance of one of the detectors on a set of images used in detection. Obtained evaluation metrics can then be contrasted with those observed when the detector was last trained. Considerable drops (>10%) in metrics provide a strong indication that the detector's expected prediction accuracy has declined, and therefore it should be retrained with fresh images.

The following table provides the evaluation metrics of each detector obtained on the test set at the time of the latest training.

###### Evaluation metrics on test set on latest training
| Model            | Training date  | No. of images  | IOU<sub>Thresh</sub> | Average Precision (AP) | F<sub>1</sub>   |
|------------------|----------------|----------------|----------------------|------------------------|-----------------|
| Focus detector   | July 2020      | 103            |  0.5                 | 99.0%                  | 0.99            |
| Circulus detector| December 2020  | 81             |  0.5                 | 95.2%                  | 0.94            |



An important caveat in the evaluation process is the quality of the annotation data:

  - Labelling, the process by which ground truths are generated, needs to be as accurate and consistent as possible.

  - Labelling circulus, in particular, may at times be challenging as identifying circuli bands can be ambiguous due to e.g. packed bands (specially on river growth), poor scale-to-slide imprinting or the occurrence of fissures/discontinuities in scale deposition.

  - Poor quality annotation data will have a negative impact on performance metrics while the detector is still operating at expected levels of accuracy, potentially prompting the user to needlessly retrain the detector.

  - Visual inspection of detections vs annotations plots could help to discern decay in the detector's performance from poor labelling.




#### Annotation tools

- There is a [panoply][1] of annotation tools available for labelling objects in images.

- For its simplicity, speed and ease of use, we recommend [*LabelImg*][2] (see the [LabelImg documentation][4] for usage instructions). It does not need to be installed into SSCD's environment - see step 2 below.

- LabelImg is no longer maintained and has known crashes on recent Python versions (e.g. when drawing boxes). If it doesn't work for you, maintained alternatives that export Pascal VOC XML include [Label Studio](https://labelstud.io) and [CVAT](https://www.cvat.ai).

> Note: the evaluation tool expects annotation files to be in Pascal VOC format. Thus, if using a different annotation software without the option of Pascal VOC as an output format, annotations will need to be converted accordingly (e.g. this [python package][3] offers a range of format conversions).



## Evaluation walkthrough example

  - In order to proceed with this example, it is assumed that detection has already been run on a
    set of images (with `sscd.py` or the web app).


  - During the detection step, jpg images of scales and transects used in detection are stored in the run folder's `work/scales` and `work/transects` subdirectories (`<output root>/runs/<run>/work/...`, see the [README](../README.md#outputs)).

  - The example described here refers to the evaluation of the circulus detector.

  - To evaluate the performance of the focus detector, use the scale images in `work/scales`, the
    run's `results/focus.csv` and the label `focus` instead. `focus.csv` holds the most confident
    focus box of each scale, so this evaluates the focus that SSCD actually used; foci set by hand
    ([manual focus](../README.md#manual-focus)) are left out.

  - The [manual focus](../README.md#manual-focus) export can serve as focus annotations, with two
    caveats: its boxes all have the median size of the run's detected foci, so the IoU-based
    metrics partly measure box size - the mean centre error (MCE) is the more meaningful figure;
    and with *Also export the foci SSCD detected* the annotations include the detector's own,
    unchecked foci, so evaluating the same detector against them is circular.


### 1. Setting-up directories and files to use in evaluation

- Create a main directory to comprise the files required for the evaluation process (e.g. `<some_path>/eval_circuli_detector`)

- Select and copy the images to be used in the evaluation from the directory containing the transect images generated during detection (`<run folder>/work/transects`) to a dedicated subdirectory (e.g. `<some_path>/eval_circuli_detector/imgs`).

- Create a new subdirectory to take the annotation files (e.g. `<some_path>/eval_circuli_detector/anns`). Every image needs an annotation file - also an image without any circulus, saved with no boxes. (Otherwise the evaluation stops and lists the images without one; `--missing_anns empty` evaluates them as having no labelled objects.)

- The detections to evaluate are the run's `<run folder>/results/circuli.csv` (for the focus detector: `results/focus.csv`); it can be passed to `--dets_csv` directly. Only the images in the `imgs` subdirectory are evaluated.


### 2. Label the images

- Launch LabelImg in a temporary environment of its own (this doesn't add it to SSCD's
  dependencies; `setuptools` is needed because LabelImg still uses `distutils`, which Python
  3.12 removed):

  ```bash
  uv run --no-project --with labelImg --with setuptools python -m labelImg.labelImg
  ```

- Go to `File > Open Dir` and select the images' directory (here, `<some_path>/eval_circuli_detector/imgs`)

- Go to `File > Change Save Dir` (or `Ctrl + r`) and select the annotations directory (here, `<some_path>/eval_circuli_detector/anns`)

- Make sure the PascalVOC option is selected

  ![](../docs/images/labelImg_PascalVOC.jpg)

- On the right-hand side panel, tick the box "use default label" and type `circulus` on the adjacent text box. (The class names are listed in `data/labelImg_sscd_classes.txt`; labels must match them exactly.)

  ![](../docs/images/labelImg_default_label.jpg)


- Proceed with the labelling process, using the mouse to delimit rectangular boxes around **every target object** (the circulus in this case) present in each image
  - It is **critical** that each bounding box delimits the <ins>entirety</ins> of the target object in the image as accurately as possible, as exemplified below for labelling circuli

  ![](../docs/images/labelImg_object_delimiting.jpg)

  - Useful [hotkeys](https://github.com/tzutalin/labelImg#hotkeys) include:
    - `w` - create a new box
    - `Ctrl + d` - duplicate the current box. Useful for speeding up the process in images with high density of target objects (e.g. circuli in scale transects)
    - `Ctrl + s` - save annotations for current image
    - `d` - move to next image
    - `↑→↓←` - keyboard arrows: adjust position of selected box
    - `Ctrl + u` - load images from a directory
    - `Ctrl + r` - Set directory comprising the annotation files

### 3. Run evaluation

From the SSCD directory, run:

```bash
uv run python eval_detector.py --img_dir "<some_path>/eval_circuli_detector/imgs" --anns_dir "<some_path>/eval_circuli_detector/anns" --dets_csv "<run folder>/results/circuli.csv" --eval_name "circuli-2024-check" --sep_plots True
```

(one line, so it works in PowerShell and cmd as well as bash; `--iou_threshold 0.5` and
`--plot_dets_vs_anns True` are the defaults)

### 4. Read the results

The metrics are printed and saved in the new evaluation folder,
`<output root>/evaluations/<date>_<time>_circuli-2024-check/results/evaluation_results.txt`:
average precision (AP), F<sub>1</sub>, mean centre error (MCE, pixels) and the precision and recall
curve. Compare AP and F<sub>1</sub> with the [table above](#evaluation-metrics-on-test-set-on-latest-training).
`results/results_by_image.csv` gives the true and false positives and misses per image, and
`plots/` shows the detections against the annotations of each image - look at these before
concluding that the detector got worse. The bundled example (`uv run python run_example.py --eval`)
shows the whole process on 7 annotated transects.



[1]: https://www.simonwenkel.com/2019/07/19/list-of-annotation-tools-for-machine-learning-research.html
[2]: https://github.com/tzutalin/labelImg#labelimg
[3]: https://github.com/monocongo/cvdata
[4]: https://github.com/tzutalin/labelImg
