import matplotlib.pyplot as plt
import ast
import os
import cv2 as cv
import numpy as np
import decord
import glob
import subprocess
from typing import Optional
from pathlib import Path
from logConfig import setupLogger
import shutil

# NOTE: Type hints and docstrings may not be accurate as they were generated
# through chatgpt.

logger = setupLogger(
    "loggingConfig.toml", "messages.log", "fileAndStdout", "DEBUG"
)


def openTXT(filePath: str) -> list:
    """
    Read a text file where each line is a Python literal and return the parsed
    values.

    Parameters
    ----------
    filePath : str
        Path to the text file. Each line must be a valid Python literal
        (e.g., list, tuple, int, float, str) parsable by ast.literal_eval.

    Returns
    -------
    list
        Parsed values, one element per line.

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    ValueError, SyntaxError
        If any line is not a valid Python literal.
    """
    with open(filePath, "r") as f:
        lines = [ast.literal_eval(line.strip()) for line in f]
    return lines


def openTXTline(filePath: str, numberline: int) -> object:
    """
    Read and parse a specific 1-based line from a text file using
    ast.literal_eval.

    Parameters
    ----------
    filePath : str
        Path to the text file.
    numberline : int
        1-based index of the line to read and parse.

    Returns
    -------
    object
        The Python object represented by the requested line.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file has fewer than `numberline` lines.
    ValueError, SyntaxError
        If the target line is not a valid Python literal.
    """
    with open(filePath, "r") as f:
        for i, line in enumerate(f, start=1):
            if i == numberline:
                return ast.literal_eval(line.strip())
    raise ValueError(f"The file does not have {numberline} lines.")


def showROI(
    videoPath: str, roi: tuple[int, int, int, int], significantFrame: int
) -> None:
    """
    Display a video frame and its cropped ROI side by side for inspection.

    Parameters
    ----------
    videoPath : str
        Path to the input video readable by OpenCV.
    roi : tuple[int, int, int, int]
        ROI rectangle in (x, y, width, height) pixel coordinates on the frame.
    significantFrame : int
        0-based frame index to seek and display.

    Returns
    -------
    None

    Notes
    -----
    Uses matplotlib for visualization. Prints an error and returns if the
    frame or video cannot be read.
    """
    cap = cv.VideoCapture(videoPath)
    if not cap.isOpened():
        print("Error opening the video!")
        return
    cap.set(cv.CAP_PROP_POS_FRAMES, significantFrame)
    ret, frame = cap.read()
    if not ret:
        print("Could not read the frame.")
        return
    x, y, width, height = roi
    frameRoi = frame[y : y + height, x : x + width]
    frameRgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    frameRoiRgb = cv.cvtColor(frameRoi, cv.COLOR_BGR2RGB)
    plt.figure(figsize=(10, 10))
    plt.subplot(1, 2, 1)
    plt.imshow(frameRgb)
    plt.title(f"Frame {significantFrame} with ROI")
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.imshow(frameRoiRgb)
    plt.title(f"ROI in Frame {significantFrame}")
    plt.axis("off")
    plt.show()
    cap.release()


def ensureDirectoriesExist() -> None:
    """
    Create required working directories if they do not exist.

    Directories created:
    - 'VideosYoloDetect'
    - 'SaveRois'
    - 'VideoFrame'

    Returns
    -------
    None
    """
    if not os.path.exists("VideosYoloDetect"):
        os.makedirs("VideosYoloDetect")
    if not os.path.exists("SaveRois"):
        os.makedirs("SaveRois")
    if not os.path.exists("VideoFrame"):
        os.makedirs("VideoFrame")


def transformVideoframe1010(
    inputName: str, outputName: str, numberFrames: int, scale_factor: float
) -> None:
    """
    Downsample a video temporally and spatially using Decord for reading and
    OpenCV for writing.

    Parameters
    ----------
    inputName : str
        Path to the input video file.
    outputName : str
        Path to the output video file (MP4 container with 'mp4v' codec).
    numberFrames : int
        Temporal stride. Keep every `numberFrames`-th frame.
    scale_factor : float
        Spatial scale factor applied to width and height (e.g., 0.5 halves
        size).

    Returns
    -------
    None

    Notes
    -----
    Frame rate of the output is approximated by `avg_fps // numberFrames` from
    Decord.
    """
    vr = decord.VideoReader(inputName, ctx=decord.cpu(0))
    try:
        indices = np.arange(0, len(vr), numberFrames)
        frames = vr.get_batch(indices).asnumpy()
        resized_frames = [
            cv.resize(frame, None, fx=scale_factor, fy=scale_factor)
            for frame in frames
        ]
        if resized_frames:
            height, width = resized_frames[0].shape[:2]
            fps = int(vr.get_avg_fps() // numberFrames)
            writer = cv.VideoWriter(
                outputName,
                cv.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )
            for frame in resized_frames:
                writer.write(cv.cvtColor(frame, cv.COLOR_RGB2BGR))
            writer.release()
    finally:
        del vr


def getRotationDeg(cap: cv.VideoCapture) -> int:
    """
    Extract rotation metadata from an OpenCV VideoCapture, if available.

    Parameters
    ----------
    cap : cv.VideoCapture
        OpenCV capture handle for the opened video.

    Returns
    -------
    int
        One of {0, 90, 180, 270}, representing clockwise rotation degrees.
    """
    rot = 0
    prop = getattr(cv, "CAP_PROP_ORIENTATION_META", None)
    if prop is not None:
        val = cap.get(prop)
        if not np.isnan(val):
            v = int(val) % 360
            if v in (0, 90, 180, 270):
                rot = v
    return rot


def transformVideoframe1010_opencv(
    inputName: str, outputName: str, numberFrames: int, scale_factor: float
) -> None:
    """
    Downsample a video with OpenCV only, honoring rotation metadata when
    present.

    Parameters
    ----------
    inputName : str
        Path to the input video.
    outputName : str
        Path to the output video.
    numberFrames : int
        Temporal stride. Write one frame every `numberFrames` input frames.
    scale_factor : float
        Spatial scaling applied to rotated dimensions before writing.

    Returns
    -------
    None

    Raises
    ------
    IOError
        If the input cannot be opened or the writer cannot be created.
    """
    cap = cv.VideoCapture(inputName)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {inputName}")
    fps = cap.get(cv.CAP_PROP_FPS) or 0.0
    if fps <= 0:
        fps = 25.0
    in_w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    rot = getRotationDeg(cap)
    rot_w, rot_h = (in_h, in_w) if rot in (90, 270) else (in_w, in_h)
    out_w = max(1, int(round(rot_w * scale_factor)))
    out_h = max(1, int(round(rot_h * scale_factor)))
    out_fps = fps / max(1, numberFrames)
    fourcc = cv.VideoWriter_fourcc(*"mp4v")
    out = cv.VideoWriter(outputName, fourcc, out_fps, (out_w, out_h))
    if not out.isOpened():
        cap.release()
        raise IOError(f"Cannot open writer: {outputName}")
    interp = cv.INTER_AREA if scale_factor < 1.0 else cv.INTER_LINEAR
    rotate_flags = (
        cv.ROTATE_90_CLOCKWISE,
        cv.ROTATE_180,
        cv.ROTATE_90_COUNTERCLOCKWISE,
    )
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % numberFrames == 0:
            if rot > 0:
                frame = cv.rotate(frame, rotate_flags[rot // 90 - 1])
            if scale_factor != 1.0:
                frame = cv.resize(frame, (out_w, out_h), interpolation=interp)
            out.write(frame)
        frame_idx += 1
    cap.release()
    out.release()


def getLatestVideo(
    folder_path: str,
    extensions: tuple[str, ...] = ("mp4", "avi", "mov", "mkv"),
) -> str:
    """
    Return the most recently modified video file path in a folder.

    Parameters
    ----------
    folder_path : str
        Directory to search.
    extensions : tuple[str, ...]
        File extensions to include without dot, e.g. ('mp4','avi').

    Returns
    -------
    str
        Absolute path to the latest video file by modification time.

    Raises
    ------
    FileNotFoundError
        If no matching files are found.
    """
    video_files = []
    for ext in extensions:
        video_files.extend(glob.glob(os.path.join(folder_path, f"*.{ext}")))
    if not video_files:
        raise FileNotFoundError(
            f"No video was found in {folder_path} with the extensions {extensions}"
        )
    latest_video = max(video_files, key=os.path.getmtime)
    logger.info(f"Using most recent video: {latest_video}")
    return latest_video


def transformVideoframe1010_ffmpeg(
    inputName: str, outputName: str, numberFrames: int, scale_factor: float
) -> None:
    # {{{
    """
    Downsample and rescale a video using ffmpeg via a subprocess call.

    Parameters
    ----------
    inputName : str
        Path to the input video.
    outputName : str
        Path to the output video.
    numberFrames : int
        Temporal stride. Keep every `numberFrames`-th frame.
    scale_factor : float
        Spatial scale factor applied by ffmpeg's scale filter.

    Returns
    -------
    None

    Notes
    -----
    Requires ffmpeg in PATH. Prints an error message if ffmpeg is missing
    or returns a non-zero exit status.
    """
    cmd = [
        "ffmpeg",
        "-v",
        "quiet",  # suppress all output
        "-i",
        inputName,
        "-vf",
        f"select=not(mod(n\\,{numberFrames})),scale=iw*{scale_factor}:ih*{scale_factor}:in_range=pc:out_range=tv,format=yuv420p",
        "-fps_mode",
        "vfr",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-an",
        "-y",
        outputName,
    ]
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError as e:
        print(f"❌ ffmpeg package not found:: {e}")
    except subprocess.CalledProcessError as e:
        print(f"❌ ffmpeg package not found: {e}")


# }}}


def checkFFmpegAvailable(ffmpeg_path: Optional[str] = None) -> bool:
    # {{{
    # {{{
    """
    Check if ffmpeg is available and can be executed.

    Parameters
    ----------
    ffmpeg_path : str, optional
        Explicit path to ffmpeg binary. If not given, system PATH is searched.

    Returns
    -------
    bool
        True if ffmpeg is available and executable, False otherwise.
    """
    # }}}
    exe = None

    if ffmpeg_path:
        # Accept Path objects or strings
        candidate = Path(ffmpeg_path).expanduser().resolve()
        if candidate.exists():
            exe = str(candidate)
        else:
            logger.warning(f"Path {candidate} does not exist")
    if exe is None:
        exe = shutil.which("ffmpeg")

    if exe is None:
        logger.error(
            "FFMPEG is not in PATH and an alternative path was not provided"
        )
        return False
    else:
        logger.info(f"Found FFMPEG executable in {exe}")

    try:
        subprocess.run(
            [exe, "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        logger.info(f"Successfully executed {exe}")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.error(f"Cound not execute {exe}")
        return False


# }}}
