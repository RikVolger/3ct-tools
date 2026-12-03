import os
import sys
import filecmp
import yaml
import warnings
import numpy as np
from datetime import datetime
from pathlib import Path

from tri_ct_tools.image.reader import single_img, singlecam_mean
from tri_ct_tools.image.writer import array_to_tif


def read_detector_settings(source_dir: Path):
    """Read detector settings from a settings data file.

    Args:
        source_dir (Path): Path to the directory containing the settings data file.

    Returns:
        tuple: A tuple containing (cam_mode, VROI, framerate, timestamp, cameras).
    """
    filename = source_dir / "settings  data.txt"

    cam_mode = ''
    VROI = [0, 1]
    framerate = 0
    timestamp = datetime.now()
    cameras = []

    settings = {}
    with open(filename) as f:
        for line in f:
            split_line = line.split(":")

            # TriggerDelay does not contain the colon, and would break the rest of the flow.
            if len(split_line) < 2:
                continue
            (key, val) = split_line

            val = val.strip()
            settings[key] = val

    cam_mode = str(settings['Cam Mode'])
    if cam_mode == "MAG0":
        VROI = [0, 1523]

    if cam_mode == "VROI":
        VROI[0] = int(settings['StartLine1'])
        VROI[1] = int(settings['StopLine1'])

    framerate = int(settings['Framerate'])
    timestamp = datetime.strptime(settings['Date/time'], '%Y%m%d_%H%M%S_0')

    for i in range(1, 4):
        if settings[f'Cam {i}'] == "On":
            cameras.append(i)

    return (cam_mode, VROI, framerate, timestamp, cameras)


def vertical_interpolation(image, x, y):
    """Correct a dead pixel through vertical interpolation.

    Interpolates the pixel value between vertical neighbours and rounds to the
    nearest integer.

    Args:
        image (np.ndarray): 2D image array.
        x (int): X coordinate of the dead pixel.
        y (int): Y coordinate of the dead pixel.

    Returns:
        np.ndarray: Image with corrected pixel.
    """

    image[y, x] = np.round((image[y - 1, x] + image[y + 1, x]) / 2)

    return image


def vertical_interpolation_vec(image, x_min, x_max, y):
    """Correct multiple dead pixels through vertical interpolation.

    Vectorized version that interpolates multiple pixel values between vertical
    neighbours and rounds to the nearest integer.

    Args:
        image (np.ndarray): 2D image array.
        x_min (int): Minimum X coordinate.
        x_max (int): Maximum X coordinate.
        y (int): Y coordinate of the dead pixels.

    Returns:
        np.ndarray: Corrected pixel values.
    """

    x_range = slice(x_min, x_max+1)
    return np.round((image[y - 1, x_range] + image[y + 1, x_range]) / 2)


def double_horizontal_interpolation(image, x1, x2, y):
    """Correct two adjacent dead pixels through horizontal interpolation.

    Interpolates the pixel values between horizontal neighbours and rounds to the
    nearest integer. Both dead pixels are assigned the same interpolated value.

    Args:
        image (np.ndarray): 2D image array.
        x1 (int): X coordinate of the first dead pixel.
        x2 (int): X coordinate of the second dead pixel.
        y (int): Y coordinate of the dead pixels.

    Returns:
        np.ndarray: Image with corrected pixels.
    """

    image[y, x1] = np.round((image[y, x1 - 1] + image[y, x2 + 1]) / 2)
    image[y, x2] = image[y, x1]
    return image


def double_horizontal_interpolation_vec(image, x1, x2):
    """Correct multiple pairs of dead pixels through horizontal interpolation.

    Vectorized version that interpolates multiple pixel values between horizontal
    neighbours and rounds to the nearest integer. All dead pixels in the range
    are assigned the same interpolated values.

    Args:
        image (np.ndarray): 2D image array.
        x1 (int): X coordinate of the first dead pixel column.
        x2 (int): X coordinate of the second dead pixel column.

    Returns:
        np.ndarray: Corrected pixel values.
    """

    n_tiles = abs(x1-x2) + 1
    interpolated_values = np.round((image[:, x1 - 1] + image[:, x2 + 1]) / 2)
    return np.tile(interpolated_values, (n_tiles, 1)).transpose()


def horizontal_interpolation(image, x, y):
    """Correct a dead pixel through horizontal interpolation.

    Interpolates the pixel value between horizontal neighbours and rounds to the
    nearest integer.

    Args:
        image (np.ndarray): 2D image array.
        x (int): X coordinate of the dead pixel.
        y (int): Y coordinate of the dead pixel.

    Returns:
        np.ndarray: Image with corrected pixel.
    """

    image[y, x] = round((image[y, x - 1] + image[y, x + 1]) / 2)

    return image


def horizontal_interpolation_vec(image, x, y_min, y_max):
    """Correct multiple dead pixels through horizontal interpolation.

    Vectorized version that interpolates multiple pixel values between horizontal
    neighbours and rounds to the nearest integer.

    Args:
        image (np.ndarray): 2D image array.
        x (int): X coordinate of the dead pixels.
        y_min (int): Minimum Y coordinate.
        y_max (int): Maximum Y coordinate.

    Returns:
        np.ndarray: Corrected pixel values.
    """

    y_range = slice(y_min, y_max+1)
    return np.round((image[y_range, x - 1] + image[y_range, x + 1]) / 2)


def correct_lines(image, VROI, hline, vert_tophalf, vert_bothalf, double_vert):
    """Correct all dead pixel lines in an image using interpolation.

    Applies vertical and horizontal interpolation to correct dead pixels at
    specified locations.

    Args:
        image (np.ndarray): 2D image array with dead pixels.
        VROI (list): Vertical region of interest [start, stop].
        hline (int): Horizontal line position.
        vert_tophalf (list): Vertical dead pixel positions in top half.
        vert_bothalf (list): Vertical dead pixel positions in bottom half.
        double_vert (list): Positions of double vertical dead pixels.

    Returns:
        np.ndarray: Image with corrected dead pixel lines.
    """
    y_max = image.shape[0]
    x_max = image.shape[1]

    hline_included = True

    if hline > 0:
        image[0:hline+1, vert_tophalf] = horizontal_interpolation_vec(image, vert_tophalf, 0, hline)
    else:
        hline_included = False

    if hline < (VROI[1] - VROI[0]):
        image[hline:y_max, vert_bothalf] = horizontal_interpolation_vec(image, vert_bothalf, hline, y_max)
    else:
        hline_included = False

    if hline_included:
        image[hline, :] = vertical_interpolation_vec(image, 0, x_max, hline)

    # horizontal line at the very top of detector
    image[0, :] = image[1, :]

    x1 = min(double_vert)
    x2 = max(double_vert)
    image[:, x1:x2+1] = double_horizontal_interpolation_vec(image, x1, x2)

    return image


def dead_pixel_correction(image, cam_no, offsets, VROI=[0, 1523]):
    """Take an image and correct the dead pixels

    The function currently only corrects for dead pixel lines, not for individual
    dead pixels. Identification and correction of these could still be done in the
    future.

    Args:
        image (np.ndarray): 2D image with dead pixels
        cam_no (int): camera number
        offsets (dict): Dictionary with the horizontal and vertical offsets for this camera
        VROI (list, optional): VROI settings for the measurement. Defaults to [0, 1523].

    Returns:
        np.ndarray: 2D image with dead pixels corrected through interpolation
    """
    # Dead pixel (-lines) correction
    # pixels are defined based on camera 1 (*73), need to check for other cameras!
    # especially for single pixel corrections, which are different for all cameras.

    # define ROI used, to correct the line numbers with
    start_line_correction = 12

    if min(VROI) == 0:
        start_line = 0
    else:
        # [ ] Check what happens when VROI is set top the top part of the detector
        # Start line would still be 0, but is the offset needed? i.e. is the offset
        # VROI-dependent or start line location dependent? And what happens when
        # the start line is < 12 here?
        # if not zero, requires addition of 12. Not sure yet why this is needed, or if its the same every time
        start_line = min(VROI) - start_line_correction

    # Correct hline position for VROI settings
    hline = 763 - start_line

    with open('src/tri_ct_tools/preprocess/dead_pixel_lines.yaml') as dpl_file:
        dpl = yaml.safe_load(dpl_file)

    vert_tophalf = offsets[cam_no]['vertical']['top'] + np.array(dpl[f'cam{cam_no}']['vertical']['top'])
    vert_bothalf = offsets[cam_no]['vertical']['bot'] + np.array(dpl[f'cam{cam_no}']['vertical']['bot'])

    double_vert = np.array(dpl[f'cam{cam_no}']['double_vert']) + offsets[cam_no]['double_vert']

    image = correct_lines(image, VROI, hline, vert_tophalf, vert_bothalf, double_vert)

    return image


def transform_image(image, rotate=0, mirror=False):
    """Rotate counterclockwise, then optionally flip left-to-right."""
    if (isinstance(rotate, bool) or not isinstance(rotate, int)
            or rotate not in (0, 90, 180, 270)):
        raise ValueError("rotate must be one of 0, 90, 180, or 270 degrees")

    if rotate:
        image = np.rot90(image, k=rotate // 90).copy()
    if mirror:
        image = np.fliplr(image).copy()

    return image


def find_subdirectories(directory: Path, subdirectories=None) -> list[Path]:
    """Find all subdirectories in a given directory.

    Args:
        directory (Path): Path to the directory to search.
        subdirectories (list, optional): List to accumulate results. Defaults to None.

    Returns:
        list[Path]: List of paths to all subdirectories found.
    """
    if subdirectories is None:
        subdirectories = []

    for entry in directory.iterdir():
        if entry.is_dir():
            subdirectories.append(entry)

    return subdirectories


def list_subdirectories(
        source_dir: str | list,
        target_dir: str | list
        ) -> tuple[list[Path], list[Path]]:
    """Map source directories to target directories for batch processing.

    Handles both single directory pairs and multiple source/target directory pairs.
    Finds subdirectories for each source directory and maps them to corresponding
    target directories.

    Args:
        source_dir (str | list): Source directory path or list of paths.
        target_dir (str | list): Target directory path or list of paths.

    Returns:
        tuple[list, list]: Lists of source directories and their corresponding target directories.

    Raises:
        ValueError: If source_dir and target_dir types don't match (should be both str or both list).
    """
    if isinstance(source_dir, str) and isinstance(target_dir, str):
        # Simple case: find subdirectories and return a list of those, with same
        # target dir for each
        subdirs = find_subdirectories(Path(source_dir))
        target_dirs = [Path(target_dir)] * len(subdirs)
        return subdirs, target_dirs

    if not isinstance(source_dir, list) and isinstance(target_dir, list):
        raise ValueError(
            "Unexpected input types for list_subdirectories(). Arguments should "
            "be either both strings or both lists"
        )
    # get subdirs for each entry in source_dir
    source_dirs = []
    target_dirs = []
    for sdir, tdir in zip(source_dir, target_dir):
        subdirs = []
        subdirs = find_subdirectories(Path(sdir))
        source_dirs += subdirs
        target_dirs += [Path(tdir)] * len(subdirs)

    return source_dirs, target_dirs


def process_file(
        i, file: Path, n_cam, VROI, target_dir, total_files, offsets, dark_img,
        rotate=0, mirror=False
        ):
    """Process a single image file: apply dark correction and dead pixel correction.

    Loads an image, applies dark frame subtraction and dead pixel correction, then
    saves the corrected image. Skips processing if the output file already exists
    and is identical.

    Args:
        i (int): Frame index for progress display.
        file (Path): Path to the image file to process.
        n_cam (int): Camera number.
        VROI (list): Vertical region of interest.
        target_dir (Path): Directory to save processed image.
        total_files (int): Total number of files for progress display.
        offsets (dict): Dead pixel offset corrections for this camera.
        dark_img (np.ndarray): Dark frame image for subtraction.
        rotate (int): Counterclockwise rotation in degrees.
        mirror (bool): Whether to flip along the vertical axis.
    """
    output_file = target_dir / file.name

    if output_file.exists() and filecmp.cmp(file, output_file):
        print(f"\nFile {file.name} already exists, skipping")
    else:
        print(f"Frame number {i + 1} / {total_files}", end='\r', flush=True)
        image_array = single_img(file, quiet=True)
        np.clip(image_array - dark_img, 0, None, out=image_array)

        image_array = dead_pixel_correction(image_array, n_cam, offsets, VROI=VROI)
        image_array = transform_image(image_array, rotate=rotate, mirror=mirror)

        array_to_tif(image_array, target_dir, file.name)
        # Image.fromarray(image_array).save(output_file)


def load_darks(config):
    """Load dark frame images from configuration.

    Loads dark frames from one or more directories specified in the config.
    Handles both single directory (returns simple array) and multiple directories
    (returns dictionary with metadata).

    Args:
        config (dict): Configuration dictionary with 'dark' and 'darkframes' keys.

    Returns:
        np.ndarray | dict: For single dark directory, returns dark frame array.
                          For multiple directories, returns dict with keys:
                          'crop', 'startline', 'stopline', 'img_shape', 'framerate',
                          'timestamp', 'cameras', 'images'.
    """
    dirs = config['dark']
    darkframes = range(
        config['darkframes']['start'],
        config['darkframes']['stop'],
        config['darkframes']['step']
    )
    # Shortcut for when a single dark image is provided.
    if isinstance(dirs, str):
        dark_path = Path(dirs)
        cam_folders = list(dark_path.glob("camera*"))
        img_shape = single_img(cam_folders[0] / 'img_10.tif').shape
        dark_img = np.zeros((len(cam_folders), *img_shape), dtype=np.int16)
        for i, cam_folder in enumerate(cam_folders):
            assert cam_folder.is_dir()
            dark_img[i, ...] = singlecam_mean(cam_folder, darkframes, img_shape)
        return dark_img

    darks = {}
    dark_info = [
        [],     # crop
        [],     # startline
        [],     # stopline
        [],     # image size
        [],     # framerate
        [],     # date
        [],     # cameras
        [],     # images
    ]
    for dir in dirs:
        dark_path = Path(dir)
        cam_folders = list(dark_path.glob("camera*"))
        img_shape = single_img(cam_folders[0] / 'img_10.tif').shape
        # load images
        dark_img = np.zeros((len(cam_folders), *img_shape), dtype=np.int16)
        for i, cam_folder in enumerate(cam_folders):
            assert cam_folder.is_dir()
            dark_img[i, ...] = singlecam_mean(cam_folder, darkframes, img_shape)
        # Obtain metadata
        xray_settings = read_detector_settings(dark_path)
        (cam_mode, VROI, framerate, timestamp, cameras) = xray_settings
        dark_info[0].append(cam_mode)
        dark_info[1].append(VROI[0])
        dark_info[2].append(VROI[1])
        dark_info[3].append(img_shape)
        dark_info[4].append(framerate)
        dark_info[5].append(timestamp)
        dark_info[6].append(cameras)
        dark_info[7].append(dark_img)

    # Convert dark info to dictionary for more meaningful indexing
    darks['crop'] = np.array(dark_info[0])
    darks['startline'] = np.array(dark_info[1])
    darks['stopline'] = np.array(dark_info[2])
    darks['img_shape'] = np.array(dark_info[3])
    darks['framerate'] = np.array(dark_info[4])
    darks['timestamp'] = np.array(dark_info[5])
    darks['cameras'] = dark_info[6]
    # images will have shape (n_darks, n_cams, *img_shape)
    darks['images'] = dark_info[7]
    return darks


def pick_dark(source_dir, darks):
    """Select the most appropriate dark frame for a given source directory.

    Matches dark frames based on image shape, framerate, and timestamp proximity.
    If an exact match is found, returns it. If multiple matches exist, picks the
    one closest in time. If no exact match but a full-size dark exists, crops it
    to match the source image size.

    Args:
        source_dir (Path): Source directory with experiment data.
        darks (np.ndarray | dict): Dark frame data or dictionary of dark frame metadata.

    Returns:
        np.ndarray: Selected dark frame(s) for the source directory.

    Raises:
        LookupError: If no suitable dark frame is found.
    """
    if isinstance(darks, np.ndarray):
        return darks
    source_settings = read_detector_settings(source_dir)
    cam_folders = list(source_dir.glob("camera*"))
    img_shape = single_img(cam_folders[0] / 'img_10.tif').shape

    (cam_mode, VROI, framerate, timestamp, cameras) = source_settings

    same_shape = (darks['img_shape'] == img_shape).all(axis=1)
    same_framerate = darks['framerate'] == framerate
    full_shape = (darks['img_shape'] == (1524, 1548)).all(axis=1)
    if np.sum(same_shape & same_framerate) == 1:
        dark_img = darks['images'][np.argmax(same_shape & same_framerate)]
    elif np.sum(same_shape & same_framerate) > 1:
        # Pick the closest date
        timedeltas = abs(darks['timestamp'] - timestamp)
        valid_idx = np.where(same_shape & same_framerate)[0]
        idx_date_based = valid_idx[timedeltas[valid_idx].argmin()]
        # idx_date_based = np.argmin(abs(darks['timestamp'][same_shape & same_framerate] - timestamp))
        dark_img = darks['images'][idx_date_based]
    elif np.sum(same_framerate & full_shape) >= 1:
        # Find the shapes that are larger or equal to shape of source
        dark_img = darks['images'][np.argmax(full_shape & same_framerate)]
        # Crop to source image size
        dark_img = dark_img[:, VROI[0]:VROI[1], :]
    else:
        warnings.warn(f"Could not find dark image for {source_dir}. No dark "
                      "images with the same framerate and equal or larger "
                      "image size provided.", stacklevel=2)
        dark_img = None

    return dark_img


def main(config_path=R'inputs\dead_pixel_multisource.yaml'):
    """Main processing pipeline for dead pixel correction of X-ray images.

    Processes raw X-ray detector data by applying dark frame subtraction and
    dead pixel correction. Supports optional raw file copying and averaging modes.
    Processes all camera folders recursively from source directories.

    Args:
        config_path (Path): Path to config file to use. Defaults to the file 
            `dead_pixel_multisource.yaml` in `inputs/`
    """
    print(f"Reading config from {config_path}")
    # initial processing of raw data (dead pixel correction, rotate, flip, contrast)
    with open(config_path) as dp_file:
        config = yaml.safe_load(dp_file)

    root_source_dir = config['input_folder']
    root_target_dir = config['output_folder']

    copy_raw = bool(config['copy_raw'])
    avg_only = bool(config['avg_only'])
    if avg_only:
        framestart = int(config['framestart'])
    else:
        framestart = None
    rotate = config.get('rotate', 0)
    mirror = config.get('mirror', False)
    offsets = config['offsets']
    # VROI = get_VROI_setting()

    # Get a list of all subfolders in this folder.
    source_dirs, target_dirs = list_subdirectories(root_source_dir, root_target_dir)
    darks = load_darks(config)

    for source_dir, target_dir in zip(source_dirs, target_dirs):
        # skip already preprocessed directories
        if 'preprocessed' in source_dir.name:
            continue
        if 'error' in source_dir.name.lower():
            continue

        dark_images = pick_dark(source_dir, darks)
        if dark_images is None:
            warnings.warn(f"No matching dark image for {source_dir}. Skipping.",
                          stacklevel=2)
            continue

        # Make output directory
        preprocessed_dir = target_dir / source_dir.name
        os.makedirs(preprocessed_dir, exist_ok=True)

        if copy_raw:
            raw_dir = target_dir.parent / '01_raw' / source_dir.name
            raw_dir.mkdir(parents=True, exist_ok=True)

        # gather settings from "setting  data.txt"
        xray_settings = read_detector_settings(source_dir)
        VROI = xray_settings[1]

        # Copy "settings  data.txt" files for camera folder
        os.system(f'robocopy "{source_dir}" "{preprocessed_dir}" '
                  f'"settings  data.txt" /njh /njs /ndl /nc /ns')
        if copy_raw:
            os.system(f'robocopy "{source_dir}" "{raw_dir}" '
                      f'"settings  data.txt" /njh /njs /ndl /nc /ns')

        for i, n_cam in enumerate(range(1, 4)):
            dark_img = dark_images[i, :, :]
            camdir = source_dir / f'camera {str(n_cam)}'
            # load filenames of all images in directory
            total_files = sum(1 for _ in camdir.glob('img_*.tif'))

            if total_files == 0:
                print(f"No files in {camdir}. That might be a problem.")
                continue

            # Create output directory
            output_directory = preprocessed_dir / f"camera {n_cam}"
            output_directory.mkdir(parents=True, exist_ok=True)

            if copy_raw:
                raw_output_dir = raw_dir / f"camera {n_cam}"
                raw_output_dir.mkdir(parents=True, exist_ok=True)

            # Copy "timestamp data.txt" files for camera folder
            os.system(f'robocopy "{camdir}" "{output_directory}" '
                      f'"timestamp data.txt"  /njh /njs /ndl /nc /ns')
            if copy_raw:
                os.system(f'robocopy "{camdir}" "{raw_output_dir}" '
                          f'"timestamp data.txt"  /njh /njs /ndl /nc /ns')

            print(f"Processing files in {camdir}")
            img_list = list(camdir.glob("img_*.tif"))
            img_shape = single_img(img_list[0], quiet=True).shape
            if avg_only:
                # Determine framerange from number of 'img_*.tif' files.
                n_frames = len(img_list)
                framerange = range(framestart, n_frames)
                # read mean of img files in the folder
                img_array = singlecam_mean(camdir, framerange, img_shape,
                                           dark=dark_img, quiet=True,
                                           use_existing=False)
                # apply dpc to mean img
                img_array = dead_pixel_correction(img_array, n_cam, offsets,
                                                  VROI)
                img_array = transform_image(
                    img_array, rotate=rotate, mirror=mirror
                )
                # write that to target_dir / average.tif
                array_to_tif(img_array, output_directory, 'average.tif')
            else:
                for j, file in enumerate(img_list):
                    process_file(j, file, n_cam, VROI, output_directory,
                                 total_files, offsets, dark_img, rotate, mirror)

            if copy_raw:
                print('Copying raw images...')
                for j, file in enumerate(img_list):
                    os.system(f'robocopy "{camdir}" "{raw_output_dir}" '
                              f'"{file.name}"  /njh /njs /ndl /nc /ns')
            print('')


if __name__ == "__main__":
    # 2 ways to use:
    # 0. Provide no command line arguments. The YAML config in `inputs/` will be
    #   used for in- and outputs
    # 1. Provide the path to a config YAML in command line, this will be used.
    if len(sys.argv) > 1:
        config_path = Path(sys.argv[1])
        main(config_path)
    else:
        main()
