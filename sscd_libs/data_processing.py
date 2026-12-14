# -*- coding: utf-8 -*-
"""
Created on Mon Jan 18 19:45:28 2021

@author: Bruno Caneco

Module for utility functions dealing with data/image preparation and processing

"""

# import standard libraries
import os
from pathlib import Path
import collections
import hashlib
import concurrent.futures
import logging
import math

# import installed packages/libraries
from PIL import Image
from tqdm import tqdm
import numpy as np
from xml.etree import ElementTree
import pandas as pd


# import local modules
from tools.diagonal_crop import crop


logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# accepted input image types (matched case-insensitively)
IMAGE_EXTENSIONS = (".tif", ".tiff", ".jpg", ".jpeg")


HIGH_BIT_MODES = ("I;16", "I;16B", "I;16L", "I;16N", "I", "F")


def _bits_for(maximum):
    """The bit depth (8, 10, 12, 14 or 16) of data whose largest value is `maximum`."""
    return next(b for b in (8, 10, 12, 14, 16) if maximum < 2 ** b)


def batch_bit_depth(img_filepaths):
    """
    The bit depth of the high-bit-depth (e.g. 16-bit) images among `img_filepaths`,
    decided once for the whole batch from the largest pixel value of all of them -
    so all images from one camera are scaled alike, whatever their content. Many
    cameras store 10-14-bit data in 16-bit files. None if there are no such images.
    Unreadable images are ignored (they are reported when converted).
    """
    maximum = None
    for path in img_filepaths:
        try:
            with Image.open(path) as im:
                if im.mode not in HIGH_BIT_MODES:
                    continue
                pixels = np.nan_to_num(np.asarray(im, dtype=np.float64))
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            continue
        if pixels.min() < 0 or pixels.max() > 65535:
            continue   # not integer camera data: stretched per image instead
        maximum = max(maximum or 0, pixels.max())
    return None if maximum is None else _bits_for(maximum)


def to_8bit_rgb(im, bits=None):
    """
    Convert a PIL image of any common mode to 8-bit RGB, the input the detectors
    were trained on. 16-bit (and other high bit-depth) greyscale is scaled down
    to 8 bits rather than clipped, by `bits` - the bit depth of the batch (see
    batch_bit_depth); without it, by the bit depth this image's values need.
    Alpha channels are dropped.
    """
    if im.mode in HIGH_BIT_MODES:
        pixels = np.nan_to_num(np.asarray(im, dtype=np.float64))
        hi = pixels.max()
        if pixels.min() >= 0 and hi <= 65535:
            bits = max(bits or 8, _bits_for(hi))   # never clip
            scaled = pixels * (255 / (2 ** bits - 1))
        else:
            lo = pixels.min()
            scaled = (pixels - lo) / (hi - lo) * 255 if hi > lo else np.zeros_like(pixels)
        im = Image.fromarray(np.clip(np.round(scaled), 0, 255).astype(np.uint8), mode="L")
    return im if im.mode == "RGB" else im.convert("RGB")


def tiff_to_jpg(tiff_input_filepath, jpg_output_filepath, bits=None):
    """
    Converts a tiff (or jpeg) image to an 8-bit RGB jpeg (high bit depths scaled by
    `bits`, see to_8bit_rgb).
    """

    with Image.open(tiff_input_filepath) as im:
        if getattr(im, "n_frames", 1) > 1:
            logger.warning("%s has %d pages/frames - only the first is used",
                           Path(tiff_input_filepath).name, im.n_frames)
        to_8bit_rgb(im, bits).save(jpg_output_filepath, 'JPEG', quality=95)
    
    
    
    
# ------------------------------------------------------------------------------
def list_input_images(input_imgs_dir):
    """
    Scale image files in a directory (.tif/.tiff/.jpg/.jpeg, any case), sorted.

    Raises FileNotFoundError if there are none, and ValueError if two share a
    file name (ignoring extension), as they would overwrite each other's results.
    """
    # extension matched case-insensitively, without glob, so directory names
    # containing [ ] etc. work too
    img_input_fpaths = sorted(
        str(p) for p in Path(input_imgs_dir).iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        and not p.name.startswith("._")   # macOS metadata files on shared/USB drives
        )
    if len(img_input_fpaths) == 0:
        raise FileNotFoundError(f"No images of type {', '.join(IMAGE_EXTENSIONS)} found in {input_imgs_dir}")

    stems = collections.Counter(Path(p).stem.lower() for p in img_input_fpaths)
    duplicates = sorted(stem for stem, n in stems.items() if n > 1)
    if duplicates:
        raise ValueError("Several input images share the same file name (ignoring extension): "
                         + ", ".join(duplicates))
    return img_input_fpaths


# ------------------------------------------------------------------------------
def find_duplicate_images(img_filepaths):
    """
    Groups of image files with identical content (e.g. 'scale.tif' and 'scale (1).tif'
    from copying a file twice), which would otherwise be processed - and counted - twice.

    Cheap even for large files on a network share: only files of the same size are
    compared, first by their start and end, and only remaining candidates in full.
    Returns a list of groups (lists of paths), each with 2+ identical files.
    """
    def digest(path, full):
        h = hashlib.blake2b(digest_size=16)
        with open(path, "rb") as f:
            if full:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            else:
                h.update(f.read(1 << 18))
                f.seek(max(os.path.getsize(path) - (1 << 18), 0))
                h.update(f.read(1 << 18))
        return h.hexdigest()

    def group_by(paths, key):
        groups = collections.defaultdict(list)
        for p in paths:
            groups[key(p)].append(p)
        return [g for g in groups.values() if len(g) > 1]

    duplicates = []
    for same_size in group_by(img_filepaths, os.path.getsize):
        for same_ends in group_by(same_size, lambda p: digest(p, full=False)):
            duplicates.extend(group_by(same_ends, lambda p: digest(p, full=True)))
    return [sorted(g) for g in duplicates]


# ------------------------------------------------------------------------------
def images_tiff_to_jpeg(input_imgs_dir, output_imgs_dir, progress=None):
    """
    Convert the scale images of a directory (.tif/.tiff/.jpg/.jpeg, any case) to
    8-bit RGB jpegs in `output_imgs_dir`. Images that cannot be read (e.g. a
    truncated file) are skipped with a warning instead of stopping the run.

    progress : optional callable(done, total), called after each image

    Returns (the input paths of the images that could not be converted, the bit
    depth high-bit-depth images were scaled by - None if there were none).
    """
    img_input_fpaths = list_input_images(input_imgs_dir)
    img_output_fpaths = [os.path.join(output_imgs_dir, Path(name).stem + '.jpg')
                         for name in img_input_fpaths]
    bits = batch_bit_depth(img_input_fpaths)
    if bits:
        logger.info("High-bit-depth images are scaled to 8 bits as %d-bit data (from the largest "
                    "value in the batch)", bits)

    def convert(src, dst):
        try:
            tiff_to_jpg(src, dst, bits)
            return None
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as err:  # unreadable/too large
            logger.debug("Cannot read %s: %s", src, err)
            Path(dst).unlink(missing_ok=True)
            return src

    # convert images in parallel with a few threads (Pillow releases the GIL
    # while decoding/encoding). A process pool re-imports sscd.py - and with it
    # TensorFlow - in every worker on Windows, multiplying memory use.
    max_workers = min(4, os.cpu_count() or 1)
    failed = []
    logger.info("Converting %d images to jpeg format", len(img_input_fpaths))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        converted = executor.map(convert, img_input_fpaths, img_output_fpaths)
        for i, bad in enumerate(tqdm(converted, total=len(img_input_fpaths), ascii=True, ncols=120), 1):
            if bad:
                failed.append(bad)
            if progress:
                progress(i, len(img_input_fpaths))
    return failed, bits


# ------------------------------------------------------------------------------
def pol2cart(radius, phi):
    x = radius * np.cos(phi)
    y = radius * np.sin(phi)
    
    return [x, y]


# ------------------------------------------------------------------------------
def get_transect_base_coords(focus_centre, transect_rad, transect_width):
     
    """
    Compute the coordinates of the transect's base point, defined as the upper left point of the 
    area to be cropped before rotation. 
    Approached using a polar-to-cartesian system conversion, using the focus centre as the pole, 
    as the base's angle and distance to the focus centre are always known
    
    Args
    ----
        focus_centre: tuple
            (x,y) coordinates of the focus
        transect_rad: float
            Angle of the transect relative to image's horizontal line, in radians     
        transect_width: float
            Width of the transect, in pixels
        
    Returns
    -------
        A tuple with the (x,y) coordinate of the transect's base point 
    
    """
    
    # Get polar coordinates
    # get angle (radians) of base point in the polar plane - always perpendicular to transect angle
    # Note: need to work with inverted angles as the y-axis for images is inverted 
    # (i.e. coord (0,0) is at the top left of image)
    base_rad = (2*math.pi - transect_rad) - math.pi/2
    # get radial distance of base point = distance to focus center, known to be half of the transect width
    base_radius = transect_width/2
    
    # Convert to cartesian coords (relative to the pole)
    base_xy_0 = pol2cart(base_radius, base_rad)
    
    # Project coords in the image's coordinate space
    base_xy = (focus_centre[0] + base_xy_0[0], focus_centre[1] + base_xy_0[1])
    
    return base_xy



# ------------------------------------------------------------------------------
def line_x_rectangle(a, b, x_min, y_min, x_max, y_max):
    """
    The two points where the line y = a*x + b crosses the edges of a rectangle it
    passes through, sorted from left to right: ((x1, y1), (x2, y2)).

    The line must cross the rectangle - always the case for a transect, whose focus
    lies inside the image. (If it passes exactly through two opposite corners, the
    duplicated corner points sort next to each other and the result is still right.)
    """
    # intersections with the lines x = x_min, x = x_max, y = y_min, y = y_max; the two
    # in the middle (sorted by x) are those on the rectangle's border
    p1, p2 = (x_min, a * x_min + b), (x_max, a * x_max + b)
    p3, p4 = ((y_min - b) / a, y_min), ((y_max - b) / a, y_max)
    p1, p2, p3, p4 = sorted([p1, p2, p3, p4])
    return p2, p3


# ------------------------------------------------------------------------------
def get_transect_length(focus_centre, transect_rad, im_width, im_height):
    """
    Length (pixels) of the transect from the focus centre to the image border, along
    `transect_rad` (counter-clockwise from the image's x axis, any value).

    This is the original SSCD calculation, kept unchanged so transects - and with them
    the detections - stay identical to earlier versions: a change in the 12th decimal
    can change the cropped transect image by a pixel row.
    """
    transect_rad = transect_rad % (2 * math.pi)   # e.g. -90 degrees -> 270
    trans_slope = math.tan(2*math.pi - transect_rad)
    trans_yint = (focus_centre[1] - trans_slope*focus_centre[0])

    # the two points where the transect's line crosses the image border, left to right
    if trans_slope == 0:
        trans_x_img = ((0,trans_yint), (im_width,trans_yint))
    else:
        trans_x_img = line_x_rectangle(
        a = trans_slope,
        b = trans_yint,
        x_min = 0,
        y_min = 0,
        x_max = im_width,
        y_max = im_height
        )

    # the left one if the transect points left (2nd or 3rd quadrant), else the right one
    if 1/2*math.pi <= transect_rad < 3/2*math.pi:
        trans_int = trans_x_img[0]
    else:
        trans_int = trans_x_img[1]

    trans_adj_lt = focus_centre[0] - trans_int[0]
    trans_opp_lt = focus_centre[1] - trans_int[1]
    return math.sqrt(trans_adj_lt**2 + trans_opp_lt**2)


# ------------------------------------------------------------------------------
TransectGeometry = collections.namedtuple("TransectGeometry", ["base", "angle_rad", "width", "length"])


def transect_geometry(focus_bbox, angle_deg, im_width=None, im_height=None):
    """
    Geometry of the radial transect at `angle_deg` from a detected focus.

    Single source of truth for both cutting transects out of a scale image
    (get_transects) and mapping transect detections back onto it
    (transect_to_image), so the two can never drift apart.

    Args
    ----
        focus_bbox: dict-like with xmin, ymin, xmax, ymax of the focus (pixels)
        angle_deg: transect angle in degrees, counter-clockwise from the image's
            positive x axis (0 = right, 90 = up)
        im_width, im_height: scale image size in pixels (only needed for the length)

    Returns
    -------
        TransectGeometry(base, angle_rad, width, length): base is the (x, y)
        corner of the transect next to the focus (the transect image's top-left
        pixel), width is the transect's height across (pixels) and length its
        extent from the focus to the image border (pixels; None without image size).
    """
    xmin, ymin, xmax, ymax = (focus_bbox[k] for k in ("xmin", "ymin", "xmax", "ymax"))
    focus_centre = ((xmin + xmax)/2, (ymin + ymax)/2)
    width = min(xmax - xmin, ymax - ymin)/2
    angle_rad = math.radians(angle_deg)
    base = get_transect_base_coords(focus_centre, angle_rad, width)
    length = None
    if im_width is not None and im_height is not None:
        length = get_transect_length(focus_centre, angle_rad, im_width, im_height)
    return TransectGeometry(base, angle_rad, width, length)


def transect_to_image(geom, u, v):
    """
    Map transect-image pixel coordinates to scale-image coordinates.

    u runs along the transect (the transect image's x axis, 0 at the focus end)
    and v across it (the transect image's y axis). Works on scalars or arrays.

    Returns (x, y) in the scale image.
    """
    cos_a, sin_a = math.cos(geom.angle_rad), math.sin(geom.angle_rad)
    x = geom.base[0] + u*cos_a + v*sin_a
    y = geom.base[1] - u*sin_a + v*cos_a
    return x, y




# ------------------------------------------------------------------------------
def get_transects(focus_bbox, transect_degrees, img_filepath, output_dir):
    """
    Extract, and store, images of radial transects off the scale's focus
    
    Args:
    -----
        focus_bbox: dict
            focus bounding box limits (absolute measurements)
        
        transect_degrees: list
            Transect's radial angle(s) (in degrees)
        
        img_filepath: str
            path to scale image
            
        output_dir: str
            path to folder where transect images will be stored
        
    Returns:
    --------
        empty (saves images to output_dir)
        
    """
    
    im = Image.open(img_filepath)
    im.load()  # read pixels now so the file handle can be closed
    im_width, im_height = im.size
    img_id = Path(img_filepath).stem
    
    for angle_deg in transect_degrees:     
        
        geom = transect_geometry(focus_bbox, angle_deg, im_width, im_height)
        if geom.length < 1:
            # focus sits on the image border in this direction: nothing to crop
            logger.warning("Skipping transect %s_%s: focus lies on the image border", img_id, angle_deg)
            continue
        if geom.width < 1:
            # a focus box less than 2 pixels wide or high: no transect width
            logger.warning("Skipping transect %s_%s: the focus box is too small", img_id, angle_deg)
            continue
        cropped_im = crop(im, geom.base, geom.angle_rad, geom.width, geom.length)
        transect_outfile = os.path.join(output_dir, img_id + f'_{angle_deg}.jpg')
        cropped_im.save(transect_outfile, 'JPEG')
         




# ------------------------------------------------------------------------------
def pascal_to_evaltxt(ann_dir, ann_id, out_dir):
    """
    Convert the Pascal VOC annotation file <ann_dir>/<ann_id>.xml to the evaluator's
    text format, <out_dir>/<ann_id>.txt: one "label xmin ymin xmax ymax" line per box,
    sorted from left to right (an empty file if the image has no boxes).
    """

    ann_filepath = os.path.join(ann_dir, ann_id + ".xml")
    
    # list of bounding box annotations to eventually write to txt
    bboxes = []
    
    # load the contents of the annotations file into an ElementTree
    tree = ElementTree.parse(ann_filepath)  # noqa: S314 - the user's own local annotation files
    
    for obj in tree.iter("object"):
        
        label = (obj.find("name").text or "").strip()
        if not label or any(c.isspace() for c in label):
            raise ValueError(f"{ann_filepath}: label {label!r} - labels must be single words matching "
                             "the detector's class names (e.g. circulus, focus)")
        bndbox = obj.find("bndbox")
        bbox_min_x = int(float(bndbox.find("xmin").text))
        bbox_min_y = int(float(bndbox.find("ymin").text))
        bbox_max_x = int(float(bndbox.find("xmax").text))
        bbox_max_y = int(float(bndbox.find("ymax").text))
                
        # include this box in the list we'll return
        box = {
            "label": label,
            "xmin": bbox_min_x,
            "ymin": bbox_min_y,
            "xmax": bbox_max_x,
            "ymax": bbox_max_y,
            }
        
        bboxes.append(box)
        
    bboxes_df = pd.DataFrame(bboxes, columns=["label", "xmin", "ymin", "xmax", "ymax"])
    # sort annotation boxes by xmin (i.e. from left to right)
    bboxes_df.sort_values(by=['xmin'], inplace = True, ignore_index=True)
    
    txt_filepath = os.path.join(out_dir, ann_id + ".txt")
    bboxes_df.to_csv(txt_filepath, header = False, sep = ' ', index=False)
