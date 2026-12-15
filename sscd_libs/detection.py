"""
Created on Fri Jan 22 19:42:58 2021

@author: Bruno Canecco

Purpose: Module with core worker functions for the detection process

"""

import os
import glob
import logging
from pathlib import Path


from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tqdm import tqdm
import numpy as np
import pandas as pd

# quieten TensorFlow's start-up notices (TF_CPP_MIN_LOG_LEVEL=0 shows everything)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
import tensorflow as tf  # noqa: E402 - must come after the log-level setting

if os.environ["TF_CPP_MIN_LOG_LEVEL"] != "0":
    tf.get_logger().setLevel("ERROR")


from yolov3_tf2.models import YoloV3
from yolov3_tf2.utils import load_keras2_checkpoint

from sscd_libs.helpers import unpack_for_string


logger = logging.getLogger(__name__)


def detections_as_df(detections_tf, img_orig_wh, img_id, class_names):
    """
    Combines the objects returned from the prediction step into a pandas DataFrame

    Args
    -----
    detections_tf : list
        list of objects returned from the prediction step, i.e. for each detection,
        the bounding boxes coords, the confidence score and index of object class

    img_orig_wh: list
        Width and height (in pixels) of the original image undergoing detection

    img_id : str
        Image ID, usually the name of the image file, without the file extension

    class_names : list
        Names of the object clases

    Returns
    -------
    DataFrame with detection data

    """

    boxes, scores, classes, nums = detections_tf

    boxes, scores, classes, nums = boxes[0], scores[0], classes[0], nums[0]
    boxes, scores, classes = boxes[:nums], scores[:nums], classes[:nums]

    classes = tf.cast(classes, tf.int16)
    class_names = [class_names[i] for i in classes]

    boxes_abs = boxes * np.tile(img_orig_wh, 2)
    # to whole pixels (truncated, as in the original implementation)
    boxes_abs = tf.cast(boxes_abs, tf.int32).numpy()

    id_classes_scores = pd.DataFrame(
        {"img_id": img_id, "class_name": class_names, "score": scores}
    )
    boxes_df = pd.DataFrame(boxes_abs, columns=["xmin", "ymin", "xmax", "ymax"])

    detections_df = pd.concat([id_classes_scores, boxes_df], axis=1)

    det_areas = (detections_df.xmax - detections_df.xmin) * (
        detections_df.ymax - detections_df.ymin
    )
    detections_df["img_prop"] = det_areas / (img_orig_wh[0] * img_orig_wh[1])

    detections_df = detections_df.assign(xcentre=lambda x: (x.xmax + x.xmin) / 2)
    detections_df.sort_values(by=["xcentre"], inplace=True, ignore_index=True)
    detections_df.drop("xcentre", axis=1, inplace=True)

    detections_df.insert(loc=1, column="detection_nr", value=detections_df.index + 1)

    # an image without detections: one row with only its img_id
    if len(detections_df) == 0:
        det_colnames = detections_df.columns.tolist()
        no_dets_fill = [img_id] + [np.nan] * (len(det_colnames) - 1)
        detections_df = pd.DataFrame(dict(zip(det_colnames, no_dets_fill, strict=True)), index=[0])

    return detections_df


def plot_detections(
    img,
    dets,
    output_dir,
    draw_ann=False,
    anns=None,
    anns_sepPlot=False,
    plot_conf=True,
    draw_det_num=False,
    fig_w=None,
    fig_h=None,
    img_id=None,
):
    """
    Generate image plot(s) with detections, and optionally annotations, drawn in a target image

    Parameters
    ----------
    img : 3D numpy array
        target image decoded as an array of pixel intensities
    dets : pandas DataFrame
        object detections on target image. It MUST contain, at least,
        columns with class names, boxes boundaries and confidence scores named, respectively,
        as 'class_name', 'xmin', 'ymin"', 'xmax', 'ymax, and 'score'. Expects boundaries
        coordinates as absolute values w.r.t. the size of the target image
    output_dir : str
        poth to directory where the generated image plot will be saved to
    draw_ann : bool, optional
        Option to draw annotations in the image plot. The default is False.
    anns : pandas DataFrame, optional
        annotations on target image - only required if draw_ann is set to True. The default is None.
        It MUST contain, at least, columns for class names and boxes boundaries named, respectively,
        as 'class_name', 'xmin', 'ymin"', 'xmax' and 'ymax. Expects boundaries
        coordinates as absolute values w.r.t. the size of the target image
    anns_sepPlot : bool, optional
        Option to generate a separate image plot for annotations, as well as a reference image plot.
        The default is False, which will draw annnotations and detections on the same image plot.
    plot_conf : bool, optional
        Option to add confidence scores to the plot. The default is True.
    draw_det_num : bool, optional
        Option to add detection (and annotation) counters to the plot, to help visual inspection.
        The default is False.
    fig_w, fig_h : float, optional
        figure width and height (inches); by default set from the image size.
    img_id : str, optional
        image ID used to name the plot file; required when `dets` is empty
        (defaults to the img_id of the detections)

    Raises
    ------
    ValueError
        If 'draw_ann' is set to True, the DataFrame 'anns' must be provided.

    Returns
    -------
    None.

    """

    if draw_ann and anns is None:
        raise ValueError("Missing annotations data to plot against detections")

    dets = dets.assign(
        xcentre=lambda x: (x.xmax + x.xmin) / 2,
        ycentre=lambda x: (x.ymax + x.ymin) / 2,
        width=lambda x: x.xmax - x.xmin,
        height=lambda x: x.ymax - x.ymin,
    )

    # left to right by box centre - the order of detection_nr (circulus_nr in circuli.csv)
    dets.sort_values(by=["xcentre"], inplace=True, ignore_index=True, kind="stable")

    if fig_w is None or fig_h is None:
        fig_w = min(img.shape[1] * 0.15, 100)
        fig_h = min(img.shape[0] * 0.15, 100)

    fig = plt.figure(figsize=(fig_w, fig_h))

    ax0 = fig.add_subplot(3, 1, 3)
    ax0.imshow(img)
    ax0.axis("off")

    for index, row in dets.iterrows():
        det_centre = (row["xcentre"], row["ycentre"])

        det_rect = patches.Rectangle(
            xy=(row["xmin"], row["ymin"]),
            width=row["width"],
            height=row["height"],
            linewidth=1.5,
            edgecolor="red",
            facecolor=(1, 0, 0, 0.1),
            fill=True,
        )

        det_dot = patches.Circle(xy=det_centre, radius=1, color="red")

        ax0.add_patch(det_rect)
        ax0.add_patch(det_dot)

        if plot_conf:
            ax0.text(
                det_centre[0],
                det_centre[1] + 3,
                round(row["score"], 2),
                fontsize="small",
                fontstyle="italic",
                c="white",
                ha="center",
                va="top",
            )

        if draw_det_num:
            ax0.text(
                det_centre[0],
                det_centre[1] - 2,
                int(row["detection_nr"]) if "detection_nr" in row and pd.notna(row["detection_nr"]) else index + 1,
                fontsize="small",
                c="red",
                ha="center",
                va="bottom",
            )

    if draw_ann:
        anns = anns.assign(
            xcentre=lambda x: (x.xmax + x.xmin) / 2,
            ycentre=lambda x: (x.ymax + x.ymin) / 2,
            width=lambda x: x.xmax - x.xmin,
            height=lambda x: x.ymax - x.ymin,
        )

        anns.sort_values(by=["xmin"], inplace=True, ignore_index=True)

        ann_bbxs_centres = []
        ann_bbxs_rects = []
        ann_bbxs_dots = []

        for _, row in anns.iterrows():
            ann_bbx_centre = (row["xcentre"], row["ycentre"])
            ann_bbxs_centres.append(ann_bbx_centre)

            ann_bbxs_rects.append(
                patches.Rectangle(
                    xy=(row["xmin"], row["ymin"]),
                    width=row["width"],
                    height=row["height"],
                    linewidth=1.5,
                    edgecolor="limegreen",
                    facecolor=(43 / 255, 195 / 255, 61 / 255, 0.3),  #'limegreen',
                    fill=True,
                )
            )

            ann_bbxs_dots.append(
                patches.Circle(xy=ann_bbx_centre, radius=0.5, color="limegreen")
            )

        if anns_sepPlot:
            ax1 = fig.add_subplot(3, 1, 2, sharex=ax0)
            ax1.imshow(img)
            ax1.axis("off")

            ax2 = fig.add_subplot(3, 1, 1, sharex=ax0)
            ax2.imshow(img)
            ax2.axis("off")

            for i in range(len(anns)):
                ax2.add_patch(ann_bbxs_rects[i])
                ax2.add_patch(ann_bbxs_dots[i])

                if draw_det_num:
                    ax2.text(
                        ann_bbxs_centres[i][0],
                        ann_bbxs_centres[i][1] - 2,
                        i + 1,
                        fontsize="small",
                        c="limegreen",
                        ha="center",
                        va="bottom",
                    )

        else:
            for i in range(len(anns)):
                ax0.add_patch(ann_bbxs_rects[i])
                ax0.add_patch(ann_bbxs_dots[i])

    if draw_ann:
        imgfile_label = "dets_vs_anns"
    else:
        imgfile_label = "detections"

    plt.savefig(
        os.path.join(output_dir, f"{img_id or dets.img_id.iloc[0]}_{imgfile_label}.jpg"),
        bbox_inches="tight",
        pad_inches=0,
    )

    plt.close(fig)


def write_detections_per_img(x, det_subdir):
    """
    Write detections in each image in separate files

    Args
    -----
    x: pandas DataFrame. Data to be written out. It expects a column named "img_id",
        specifying the ID of the image

    det_subdir: str. subdirectory comprising the detection files

    Returns
    -------
    0 to indicate successful completion

    """

    det_filepath = os.path.join(det_subdir, x.img_id.iloc[0] + ".txt")

    # an image without detections gets an empty file
    out = x.dropna(subset=["score"]).drop("img_id", axis=1)
    out.to_csv(det_filepath, header=False, index=False, sep=" ", mode="w")

    return 0


def detect(
    img_dir,
    weights,
    classes_file,
    input_width,
    input_height,
    no_det_dir,
    yolo_score_threshold=0.5,
    yolo_max_boxes=100,
    plot_dir=None,
    per_image_dir=None,
    draw_det_num=False,
    fig_w=25,
    fig_h=20,
    progress=None,
    report_no_detections=True,
    on_detections=None,
):
    """
    Run one YOLOv3 detector on every jpeg in `img_dir`.

    Parameters
    ----------
    img_dir : str
        directory with the .jpg images to run the detector on
    weights : str
        checkpoint prefix of the trained detector (Keras 2 TF-format checkpoint)
    classes_file : str
        file with the detector's class names, one per line
    input_width, input_height : int
        model input size images are resized to
    no_det_dir : str or None
        images without any detection are copied here, for visual checks (None: not copied)
    yolo_score_threshold : float
        minimum detection score
    yolo_max_boxes : int
        maximum number of detections per image
    plot_dir : str, optional
        if given, an image with the detections drawn on it is saved here per image
    per_image_dir : str, optional
        if given, the detections of each image are also written to <img_id>.txt here
    draw_det_num, fig_w, fig_h :
        plot options (number the boxes; figure size in inches)
    progress : callable, optional
        called as progress(done, total) after each image
    report_no_detections : bool
        log a warning listing the images without any detection
    on_detections : callable, optional
        called as on_detections(n) after each image, with its number of detections

    Returns
    -------
    DataFrame with one row per detection (in the processed image's pixel
    coordinates); an image without detections contributes a single row holding
    only its img_id.
    """

    if plot_dir:
        os.makedirs(plot_dir, exist_ok=True)

    physical_devices = tf.config.experimental.list_physical_devices("GPU")
    for physical_device in physical_devices:
        tf.config.experimental.set_memory_growth(physical_device, True)

    yolo = YoloV3(
        width=input_width,
        height=input_height,
        classes=1,
        yolo_max_boxes=yolo_max_boxes,
        yolo_score_threshold=yolo_score_threshold,
    )

    n_vars = load_keras2_checkpoint(yolo, weights)
    logger.info(f"weights loaded ({n_vars} variables)")

    # as a graph: eager Keras 3 keeps all activations (~5.6 GiB vs ~1 GiB for the focus model)
    predict = tf.function(lambda x: yolo(x, training=False))

    class_names = Path(classes_file).read_text(encoding="utf-8").split()
    logger.info("classes loaded")

    img_filepaths = sorted(glob.glob(os.path.join(glob.escape(img_dir), "*.jpg")))

    logger.info("Starting detection in %d images", len(img_filepaths))

    img_detections_dfs = []
    no_detections_img_id = []

    for i, img_filepath in enumerate(tqdm(img_filepaths, ascii=True, ncols=120), 1):
        img_orig = tf.image.decode_image(tf.io.read_file(img_filepath), channels=3)

        img_orig_wh = np.flip(img_orig.shape[0:2].as_list())

        img_id = Path(img_filepath).stem

        img = tf.expand_dims(img_orig, 0)
        img = tf.image.resize(img, (input_height, input_width)) / 255

        img_detections_tf = predict(img)

        img_detections_df = detections_as_df(
            img_detections_tf, img_orig_wh, img_id, class_names
        )

        img_detections_dfs.append(img_detections_df)

        img_detections_df = img_detections_df.dropna(subset=["score"])

        if plot_dir and img_detections_df.shape[0] > 0:
            plot_detections(
                img_orig,
                img_detections_df,
                plot_dir,
                draw_det_num=draw_det_num,
                fig_w=fig_w,
                fig_h=fig_h,
            )

        if img_detections_df.shape[0] == 0:
            no_detections_img_id.append(img_id)
        if img_detections_df.shape[0] == 0 and no_det_dir:
            os.makedirs(no_det_dir, exist_ok=True)
            im = Image.fromarray(img_orig.numpy())
            im.save(os.path.join(no_det_dir, img_id + ".jpeg"), "JPEG", quality=95)

        if on_detections:
            on_detections(img_detections_df.shape[0])
        if progress:
            progress(i, len(img_filepaths))


    # (images without detections: only their img_id - pandas deprecates all-NA frames in concat)
    has_dets = [df["score"].notna().any() for df in img_detections_dfs]
    if any(has_dets):
        columns = img_detections_dfs[has_dets.index(True)].columns
        all_detections = pd.concat(
            [df if dets else df[["img_id"]] for df, dets in zip(img_detections_dfs, has_dets, strict=True)],
            ignore_index=True,
        )[columns]
    elif img_detections_dfs:
        all_detections = pd.concat(
            [df[["img_id"]] for df in img_detections_dfs], ignore_index=True
        ).reindex(columns=img_detections_dfs[0].columns)
    else:
        all_detections = pd.DataFrame()

    if report_no_detections and len(no_detections_img_id) > 0:
        logger.warning(
            f"Failed to detect {unpack_for_string(class_names)} in {len(no_detections_img_id)} "
            f"image(s):\n\n\t{unpack_for_string(no_detections_img_id)}"
            f"\n\n\tImage(s) with no detections saved to {no_det_dir}\n\n"
        )

    if per_image_dir:
        os.makedirs(per_image_dir, exist_ok=True)
        for _, img_dets in all_detections.groupby("img_id"):
            write_detections_per_img(img_dets, det_subdir=per_image_dir)

    return all_detections
