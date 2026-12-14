# -*- coding: utf-8 -*-
"""
Created on Mon Feb 22 13:54:54 2021

@author: Bruno Caneco

Purpose: Main script to evaluate the current performance of Salmon Scale Circuli detector on fresh images. 

Brief pipeline description:
    (i) Convert annotations from pascal voc xml to text files 
    (ii) Convert detections from csv to text files
    (iii) Compute performance metrics
    (iv) draw plots comparing gt vs dets
    (v) delete generated txt files
    
    
Each evaluation is written to a new folder
<output root>/evaluations/<date>_<time>[_<eval name>] (see sscd_libs/outputs.py).
--dets_csv takes a run's results/circuli.csv (or results/focus.csv) directly.

Usage:

uv run python eval_detector.py \
    --img_dir "./data/eval_example/imgs/" \
    --anns_dir "./data/eval_example/anns/" \
    --dets_csv "./data/eval_example/detections.csv" \
    --iou_threshold 0.5 \
    --eval_name "example" \
    --plot_dets_vs_anns True \
    --sep_plots True
"""

# import built-in modules
import argparse
import os
import glob
import shutil
from datetime import datetime
from time import time
from pathlib import Path
import matplotlib.image as mpimg


# import installed packages
import logging
from tqdm import tqdm
import pandas as pd

# import local modules
from sscd_libs.helpers import (
    boolean_string,
    clean_output_dir,
    unpack_for_string,
    )
from sscd_libs.outputs import code_version, environment, new_evaluation, write_info

from sscd_libs.data_processing import pascal_to_evaltxt
from sscd_libs.detection import (
    write_detections_per_img,
    plot_detections
    )
from sscd_libs.evaluation import evaluate
from sscd_libs.manual_focus import MANUAL




logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
def FileNotFound_logAndOut(msg):
    """
    log error, close logging and force stop
    """     
    logger.error(msg)
    logging.shutdown()
    raise FileNotFoundError(msg)


    

# ------------------------------------------------------------------------------
def main():

    
    # parse the command line arguments
    args_parser = argparse.ArgumentParser(
        description='*** Tool to perform evaluation of sscd performance on new images ***',
        formatter_class=argparse.MetavarTypeHelpFormatter)
    args_parser.add_argument(
        "--img_dir",
        required=True,
        type=str,
        help="Directory path containing the images used for the evaluation. Expects JPEG images (.jpg/.jpeg)"
    )
    args_parser.add_argument(
        "--anns_dir",
        required=True,
        type=str,
        help="Directory path containing the annotation files. Expects XML files with" 
            " annotations in Pascal VOC format, containing bounding boxes",
    )
    args_parser.add_argument(
        "--dets_csv",
        required=True,
        type=str,
        help="Filepath to CSV file containing detection bounding boxes, "
        "produced under the sscd.py module"
    )
    args_parser.add_argument(
        "--iou_threshold", "--iou_threshould",   # the second: the original (misspelled) name
        dest="iou_threshold",
        required=False,
        type=float,
        default = 0.5,
        help="IOU threshold for evaluation, determining if a detection is TP or FP"
    )
    args_parser.add_argument(
        "--missing_anns",
        type=str,
        choices=["stop", "empty"],
        default="stop",
        help="images without an annotation file: 'stop' (default) or 'empty' - evaluate them as "
        "images in which no object was labelled"
    )
    args_parser.add_argument(
        "--output_root",
        type=str,
        default=None,
        help="root folder for all SSCD outputs (default: $SSCD_OUTPUT_ROOT, else the settings file's output_root, else C:\\sscd_outputs on Windows, ~/sscd_outputs elsewhere)"
    )
    args_parser.add_argument(
        "--eval_name",
        type=str,
        default=None,
        help="optional name appended to the evaluation folder, e.g. 'circuli-vs-Bruno'"
    )
    args_parser.add_argument(
        "--eval_dir",
        type=str,
        default=None,
        help="write the evaluation to exactly this (new or empty) folder instead of a new "
        "dated folder under <output_root>/evaluations"
    )
    args_parser.add_argument(
        "--plot_dets_vs_anns",
        required=False,
        type=boolean_string,
        default = True,
        help="Option to generate image plots contrasting detections and annotations"
    )
    args_parser.add_argument(
        "--sep_plots",
        required=False,
        type=boolean_string,
        default = False,
        help="Option to generate separate image plots for detections and annotations. If False, "
        "draw both in the same plot"
    )
    args_parser.add_argument(
        "--get_details",
        required=False,
        type=boolean_string,
        default = False,
        help="Option to return datasets with evaulation details for detections and ground truths "
    )

        
    args = vars(args_parser.parse_args())
    if not 0 < args["iou_threshold"] <= 1:
        args_parser.error("--iou_threshold must be more than 0 and at most 1")

    # --- Start runtime timer
    run_start = time()
        
    # --- Check inputs exist before touching the output directory
    for arg, check in (("img_dir", os.path.isdir), ("anns_dir", os.path.isdir), ("dets_csv", os.path.isfile)):
        if not check(args[arg]):
            raise FileNotFoundError(f"--{arg} not found: {args[arg]}")

    # --- New evaluation folder
    paths = new_evaluation(args["output_root"], args["eval_name"], args["eval_dir"])


    # --------------------------------- #
    # --      Initiate Logger       --- #
    # --------------------------------- #

    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # Create file handler
    file_handler = logging.FileHandler(paths.log, mode = 'w', encoding='utf-8')
    file_handler.setLevel(logging.INFO)

    # Set up logging to file and console
    logging.basicConfig(
        level=logging.INFO,
        format='%(levelname)s (%(asctime)s): %(message)s',
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=(console_handler, file_handler)
        )
    
    logger.info("Evaluation folder: %s", paths.root)

    info = {
        "status": "running",
        "started": datetime.now().isoformat(timespec="seconds"),
        "inputs": {k: str(Path(args[k]).resolve()) for k in ("img_dir", "anns_dir", "dets_csv")},
        "parameters": {k: args[k] for k in ("iou_threshold", "missing_anns", "plot_dets_vs_anns", "sep_plots",
                                            "get_details")},
        "code": code_version(),
        "environment": environment(),
    }
    write_info(paths.info, info)
    _current_eval.update(paths=paths, info=info)

    
    # ------------------------------------------------- #
    # --  Retrieve image ID's from each data set    --- #
    # ------------------------------------------------- #  
    
    logger.info("Fetching image ID's from each dataset")
        
    # images
    
    img_filepaths = sorted(str(p) for p in Path(args["img_dir"]).iterdir()
                           if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg"))
    if len(img_filepaths) == 0:
        FileNotFound_logAndOut("No JPG image files found in directory: {}".format(args["img_dir"]))
        
    img_ids = [Path(name).stem for name in img_filepaths]
        
    
    # annotations: Pascal VOC xml, or the evaluator's txt format
    ann_filepaths = glob.glob(os.path.join(glob.escape(args["anns_dir"]), "*.xml"))
    ann_format = "xml"
    if len(ann_filepaths) == 0:
        ann_filepaths = glob.glob(os.path.join(glob.escape(args["anns_dir"]), "*.txt"))
        ann_format = "txt"
    if len(ann_filepaths) == 0:
        FileNotFound_logAndOut("No XML or TXT annotation files found in directory: {}".format(args["anns_dir"]))
        
    ann_ids =[Path(name).stem for name in ann_filepaths]
    
    
    # detections (img_id as str: numeric file names must keep e.g. leading zeros)
    dets = pd.read_csv(args["dets_csv"], dtype={"img_id": str, "transect_id": str, "scale_id": str,
                                                "focus_method": str})
    if not {"img_id", "transect_id", "scale_id"} & set(dets.columns):
        raise ValueError(f"{args['dets_csv']}: expected an img_id, transect_id or scale_id column - use a run's "
                         "results/circuli.csv or results/focus.csv, or a CSV with img_id, class_name, score, "
                         "xmin, ymin, xmax, ymax")
    # only the detector's own detections: foci set by hand (manual_focus.py) are not
    # detections - those scales count as having none
    if "focus_method" in dets:
        manual = dets["focus_method"] == MANUAL
        if manual.any():
            logger.info("Leaving out %d focus/foci set by hand (focus_method = manual): evaluated as scales "
                        "without a detection", manual.sum())
        dets = dets[~manual]
    dets = dets.dropna(subset=["score"])
    # A run's results/circuli.csv (or focus.csv) names the image column differently,
    # and only lists images WITH detections: find which images the run processed,
    # so images without detections count as zero detections rather than as missing.
    processed_ids = None
    if "img_id" not in dets:
        is_circuli = "transect_id" in dets
        dets = dets.rename(columns={"transect_id": "img_id"} if is_circuli else {"scale_id": "img_id"})
        run_dir = Path(args["dets_csv"]).resolve().parent.parent
        if is_circuli and (run_dir / "work" / "transects").is_dir():
            processed_ids = {p.stem for p in (run_dir / "work" / "transects").glob("*.jpg")}
        elif not is_circuli and (run_dir / "results" / "scales_summary.csv").is_file():
            processed_ids = set(pd.read_csv(run_dir / "results" / "scales_summary.csv",
                                            dtype={"scale_id": str})["scale_id"])
        else:
            logger.warning("%s not found next to %s (not in a run folder, or work/ was deleted): every "
                           "image in --img_dir without a detection in it is counted as having none",
                           "work/transects" if is_circuli else "results/scales_summary.csv", args["dets_csv"])
            processed_ids = set(img_ids)

    det_ids = dets.img_id.unique().tolist()
    if processed_ids is not None:
        no_dets = [x for x in img_ids if x in processed_ids and x not in set(det_ids)]
        if no_dets:
            logger.info("No detections in the run for %d image(s) - counted as zero detections:"
                        "\n\n\t%s\n", len(no_dets), unpack_for_string(no_dets))
        det_ids = det_ids + no_dets

    

    
    # --------------------------------- #
    # --   Check ID's congruency    --- #
    # --------------------------------- #  

    logger.info("Checking image ID's matching between detasets")

     # find unmatched ID's
    img_id_missing = [x for x in ann_ids if x not in set(img_ids)]
    ann_id_missing = [x for x in img_ids if x not in set(ann_ids)]
    det_id_missing = [x for x in img_ids if x not in set(det_ids)]
    
    # Raise error for missing images
    if len(img_id_missing) > 0:        
        img_missing = [x + ".jpg" for x in img_id_missing]        
        FileNotFound_logAndOut(
            "Missing the following image file(s):"
            f"\n\n\t{unpack_for_string(img_missing)}"
           "\n\n\tOne image per annotation file required, with matching file names "
           "(e.g. 'img01.xml' contains annotations for 'img01.jpg')"
           )
        
    # Raise error for missing detection data
    if len(det_id_missing) > 0:        
        det_missing = [x + ".jpg" for x in det_id_missing]        
        FileNotFound_logAndOut(
            "Missing detection data for the following image file(s):"
            f"\n\n\t{unpack_for_string(det_missing)}"
            "\n\n\tPlease ensure the above image(s) are included in the "
            "detection step before performing the evaluation"
            )
        
    
    # Images without an annotation file: stop (the default), or evaluate them as images
    # in which no object was labelled (--missing_anns empty)
    if len(ann_id_missing) > 0:
        ann_missing = unpack_for_string(x + "." + ann_format for x in ann_id_missing)
        if args["missing_anns"] == "stop":
            FileNotFound_logAndOut(
                f"Missing the following annotation file(s):\n\n\t{ann_missing}\n\n\tLabel these images, "
                "remove them from --img_dir, or use --missing_anns empty to evaluate them as images in "
                "which no object was labelled")
        logger.warning("No annotation file for the following image(s) - evaluated as images in which no "
                       "object was labelled (--missing_anns empty):\n\n\t%s\n", ann_missing)

               
    
 
    
    # ------------------------------------------------------------------ #
    # --    Prepare detections and annotations data for evaluator     -- #
    # ------------------------------------------------------------------ #  
    
    logger.info("Preparing data for evaluation ")
    
    # --- Annotations (ground truth bounding boxes): convert from Pascal VOC xlm to txt files
    
    # (always work on copies in the output dir: the user's annotation dir is never written to)
    anns_temp_dir = str(paths.temp / "gt_temp")
    os.makedirs(anns_temp_dir, exist_ok=True)
    for ann_id in ann_ids:
        if ann_format == "xml":
            pascal_to_evaltxt(args["anns_dir"], ann_id, anns_temp_dir)
        else:
            shutil.copy(os.path.join(args["anns_dir"], ann_id + ".txt"), anns_temp_dir)
    
    # generate empty text files for missing xlm annotation files
    for ann_id in ann_id_missing:
        ann_filepath = os.path.join(anns_temp_dir, ann_id + ".txt")
        open(ann_filepath, 'w').close()
        

        
    # --- Detections: save detections in each image in separate txt files
    # image IDs in detection data being used in evaluation
    det_ids_eval = [x for x in img_ids if x in set(det_ids)]
    dets_eval = dets[dets['img_id'].isin(det_ids_eval)] # subset detection data
    # the evaluator reads these fields by position, so select them explicitly
    dets_eval = dets_eval[["img_id", "class_name", "score", "xmin", "ymin", "xmax", "ymax"]]
    
    # set up temporary directory to hold detection files
    dets_temp_dir = str(paths.temp / "dets_temp")
    os.makedirs(dets_temp_dir, exist_ok=True)
    
    # write out detection bounding boxes in each image in separate files
    for _, img_dets in dets_eval.groupby("img_id"):
        write_detections_per_img(img_dets, det_subdir = dets_temp_dir)
    
    
    
    # ---------------------------------------------------------------------------- #
    # --    Draw annotations and detections in images, if required by user      -- #
    # ---------------------------------------------------------------------------- #
    
    
    if(args["plot_dets_vs_anns"]):
        
        logger.info("Plotting images contrasting detections vs annotations")
        
        # Create directory to take detection images, if required
        dets_vs_anns_img_dir = str(paths.plots)
        os.makedirs(dets_vs_anns_img_dir, exist_ok=True)

        for img_filepath, img_id in tqdm(zip(img_filepaths, img_ids, strict=True), total = len(img_filepaths), 
                                         ascii=True, ncols=120):
                
            # read-in original img as a array of pixel intensities
            img_orig = mpimg.imread(img_filepath)
            
            # detections in current image
            img_dets = dets.query('img_id == @img_id').dropna(subset=["score"])
            
            # read in annotation txt file for current image
            img_anns = pd.read_csv(os.path.join(anns_temp_dir, img_id + ".txt"), 
                                 header=None, sep = " ",
                                 names=["class_name", "xmin", "ymin", "xmax", "ymax"])
            
            # plot detections and, optionally, annotations
            plot_detections(
                img = img_orig, 
                dets = img_dets, 
                output_dir = dets_vs_anns_img_dir, 
                draw_ann = True, 
                anns = img_anns, 
                anns_sepPlot = args["sep_plots"], 
                plot_conf = True,
                draw_det_num = True,
                img_id = img_id
                )
                        
            ## end of loop
       
    
    
    # ----------------------------------------------------- #
    # --               Perform evaluation                -- #
    # ----------------------------------------------------- #  
    
    logger.info("Performing evaluation and computing metrics\n")

    evaluate(
        gtFolder = anns_temp_dir, 
        detFolder = dets_temp_dir,
        savePath = str(paths.results),
        iouThreshold = args["iou_threshold"],
        gtFormat = "xyrb",
        detFormat ="xyrb",
        gtCoordinates = "abs",
        detCoordinates = "abs",
        showPlot=False,  # the PR curve is saved to results/
        get_details = args["get_details"]
        )

    logger.info("Results saved to %s", paths.results)

    ## --- Summarise Run
    num_images = len(img_ids)   
    num_dets = len(dets_eval)
    
    
    # calculate runtime duration (mins)
    run_duration = round((time() - run_start)/60, 2)
     
    logger.info("Evaluation finished"
                "\n\n---------------------------------------------------------"
                f"\nRuntime duration: {run_duration} mins"
                f"\nImages processed: {num_images}"
                f"\nDetections evaluated: {num_dets}"
                "\n---------------------------------------------------------")   
        

    # Clean temporary folders
    clean_output_dir(paths.temp)

    info.update(status="completed", finished=datetime.now().isoformat(timespec="seconds"),
                runtime_min=run_duration, counts={"images": num_images, "detections": num_dets})
    write_info(paths.info, info)

    # Stop logging process
    logging.shutdown()
    


    
# ------------------------------------------------------------------------------
# evaluation folder and record of the evaluation in progress, so a failure can be recorded
_current_eval = {}


def run():
    try:
        main()
    except BaseException as err:  # record failures (incl. Ctrl+C) before re-raising
        if _current_eval:
            info = _current_eval["info"]
            info.update(status="failed", finished=datetime.now().isoformat(timespec="seconds"),
                        error=f"{type(err).__name__}: {err}")
            write_info(_current_eval["paths"].info, info)
            clean_output_dir(_current_eval["paths"].temp)
        raise


if __name__ == "__main__":
    run()
    
    
    
