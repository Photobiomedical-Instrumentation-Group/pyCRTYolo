from typing import Any, List, Tuple
import decord
from decord import cpu
import cv2 as cv
import numpy as np
import torch
import logging
import warnings
from logConfig import setupLogger
from pathlib import Path

warnings.filterwarnings(
    "ignore", message="pkg_resources is deprecated.*", category=UserWarning
)
logging.getLogger("ultralytics").setLevel(logging.ERROR)
model: Any = torch.hub.load(
    "ultralytics/yolov5", "custom", path="finger.pt", verbose=False
)

logger = setupLogger(
    "loggingConfig.toml", "messages.log", "fileAndStdout", "DEBUG"
)


def detectFinger(image: np.ndarray, confidenceThreshold: float) -> Any:
    """
    Run YOLOv5 on a BGR image and keep only detections with confidence ≥
    threshold.

    Parameters
    ----------
    image : numpy.ndarray
        Input frame in BGR color order (H×W×3, dtype=uint8).
    confidenceThreshold : float
        Minimum confidence score to keep a detection. Typical range [0.0, 1.0].

    Returns
    -------
    Any
        Ultralytics YOLOv5 Results object whose `xyxy[0]` tensor is filtered to
        only include rows with score ≥ `confidenceThreshold`. The tensor rows
        follow [x1, y1, x2, y2, conf, cls].
    """
    results: Any = model(image)
    detections: np.ndarray = results.xyxy[0].numpy()
    detections = [det for det in detections if det[4] >= confidenceThreshold]
    results.xyxy[0] = torch.tensor(np.array(detections))
    return results


def hasSkinImage(videoPath: str) -> bool:
    """
    Scan a video and report whether any frame contains skin-like pixels.

    Parameters
    ----------
    videoPath : str
        Path to the input video file.

    Returns
    -------
    bool
        True if at least one frame contains pixels that pass both masks:
        HSV in [H:0–255, S:20–255, V:80–255] and YCrCb in
        [Y:0–255, Cr:136–173, Cb:0–127]. False otherwise.
    """
    hasSkin: bool = False
    cap = cv.VideoCapture(videoPath)
    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        hsvImage = cv.cvtColor(frame_bgr, cv.COLOR_BGR2HSV)
        lowerHsv = np.array([0, 20, 80], dtype="uint8")
        upperHsv = np.array([255, 255, 255], dtype="uint8")
        hsvMask = cv.inRange(hsvImage, lowerHsv, upperHsv)
        ycrcbImage = cv.cvtColor(frame_bgr, cv.COLOR_BGR2YCrCb)
        lowerYcrcb = np.array([0, 136, 0], dtype="uint8")
        upperYcrcb = np.array([255, 173, 127], dtype="uint8")
        ycrcbMask = cv.inRange(ycrcbImage, lowerYcrcb, upperYcrcb)
        combinedMask = cv.bitwise_and(hsvMask, ycrcbMask)
        if np.count_nonzero(combinedMask) > 0:
            hasSkin = True
        else:
            hasSkin = False
    cap.release()
    return hasSkin


def processDetectFinger(
    inputVideo: str, outputVideo: str, roiFile: str, confidenceThreshold: float
) -> None:
    """
    Run finger detection on a video, draw detections, write an output video,
    and save ROI candidates.

    Parameters
    ----------
    inputVideo : str
        Path to the input video file to analyze.
    outputVideo : str
        Path to the output video file (written with MP4V at the source FPS and
        size).
    roiFile : str
        Path to a text file where each line stores an ROI tuple `(x, y, w, h)`
        for every detection found across frames.
    confidenceThreshold : float
        Minimum YOLOv5 detection confidence to accept a bounding box.

    Returns
    -------
    None
        Writes side-effect outputs: a rendered video with detections and a text
        file of ROI tuples.
    """
    if not hasSkinImage(inputVideo):
        logger.error("No skin images found. Add another video")
        return
    vr: decord.VideoReader = decord.VideoReader(inputVideo, ctx=cpu(0))
    writer = cv.VideoWriter(
        outputVideo,
        cv.VideoWriter_fourcc(*"mp4v"),
        vr.get_avg_fps(),
        (vr[0].shape[1], vr[0].shape[0]),
    )
    roiValues: List[Tuple[int, int, int, int]] = []
    for i in range(len(vr)):
        frame = vr[i].asnumpy()
        frame_bgr = cv.cvtColor(frame, cv.COLOR_RGB2BGR)
        results = detectFinger(frame_bgr, confidenceThreshold)
        detectedFrame = results.render()[0]
        if len(results.xyxy[0]) > 0:
            for detection in results.xyxy[0]:
                x1, y1, x2, y2 = map(int, detection[0:4])
                centerX = int((x1 + x2) / 2)
                centerY = int((y1 + y2) / 2)
                roiWidth = int(x2 - x1)
                roiHeight = int(y2 - y1)
                roiPcrt = (
                    centerX - int(roiWidth / 2),
                    centerY - int(roiHeight / 2),
                    roiWidth,
                    roiHeight,
                )
                roiValues.append(roiPcrt)
        writer.write(detectedFrame)
    writer.release()
    del vr
    logger.info(f"Processing complete. Video saved as {outputVideo}")

    roiDirPath = Path(roiFile).parent
    try:
        roiDirPath.mkdir(parents=True, exist_ok=False)
        logger.info(f"Directory {roiDirPath} created.")
    except FileExistsError:
        pass

    with open(roiFile, "w") as f:
        f.writelines(f"{roi}\n" for roi in roiValues)
    logger.info(f"ROI values saved in {roiFile}")
