import time
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import pandas as pd
import cv2 as cv
import matplotlib

matplotlib.use("TkAgg")
from processYolo import processDetectFinger
from processLucasKanadev2 import processLucasKanade
from validationROIv2 import validateROI
from dataOperationv2 import (
    openTXT,
    ensureDirectoriesExist,
    transformVideoframe1010_opencv,
    transformVideoframe1010_ffmpeg,
    getLatestVideo,
    checkFFmpegAvailable,
)
from pyCRT import PCRT
from logConfig import setupLogger
import argparse

ROI = Tuple[int, int, int, int]


def calculatetimeprocess(func, *args, **kwargs):
    # {{{
    startTime = time.time()
    result = func(*args, **kwargs)
    endTime = time.time()
    logger.debug(
        f"Processing time for {func.__name__}: {endTime - startTime:.2f} seconds"
    )
    return result


# }}}


def selectInputVideo(inputVideo: Optional[Path]) -> Path:
    # {{{
    """Return provided video path or resolve the most recent video under
    ./Videos."""
    if inputVideo is not None:
        p = Path(inputVideo).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Video not found: {p}")
        return p
    folder = Path("Videos")
    latest = getLatestVideo(str(folder))
    return Path(latest).resolve()


# }}}


def buildPaths(videoPath: Path) -> Dict[str, Path]:
    # {{{
    """Derive all output paths from the input video name using OS-agnostic
    Paths."""
    videoName = videoPath.name
    paths = {
        "videoName": videoName,
        "outputFrame": Path("VideoFrame") / f"{videoName}_frame1010.mp4",
        "outputYolo": Path("VideosYoloDetect") / f"{videoName}_Yolo.mp4",
        "roiFile": Path("SaveRois") / f"{videoName}.txt",
        "roiFileFiltered": Path("SaveRois") / f"{videoName}_filtered.txt",
        "excel": Path("SaveExcelData") / f"{videoName}.xlsx",
        "txt": Path("SaveData") / f"{videoName}.txt",
    }
    return paths


# }}}


def convertVideo(
    inputVideo: Path,
    outFrameVideo: Path,
    numberFrames: int,
    scaleFactor: float,
    backend: str = "ffmpeg",
    ffmpegPath: Optional[str] = None,
) -> None:
    outFrameVideo.parent.mkdir(parents=True, exist_ok=True)

    if backend == "ffmpeg":
        transformVideo = transformVideoframe1010_ffmpeg
    elif backend == "opencv":
        transformVideo = transformVideoframe1010_opencv
    elif backend == "prefer ffmpeg":
        if checkFFmpegAvailable(ffmpegPath):
            transformVideo = transformVideoframe1010_ffmpeg
        else:
            transformVideo = transformVideoframe1010_opencv

    calculatetimeprocess(
        transformVideo,
        str(inputVideo),
        str(outFrameVideo),
        numberFrames,
        scaleFactor,
    )
    if not outFrameVideo.exists():
        raise FileNotFoundError("Conversion failed. Output video not created.")


def runYolo(
    inVideo: Path,
    outVideo: Path,
    roiFile: Path,
    confidenceThreshold: float = 0.7,
) -> None:
    # {{{
    outVideo.parent.mkdir(parents=True, exist_ok=True)
    roiFile.parent.mkdir(parents=True, exist_ok=True)
    calculatetimeprocess(
        processDetectFinger,
        str(inVideo),
        str(outVideo),
        str(roiFile),
        confidenceThreshold,
    )


# }}}


def readAndFilterRois(roiFile: Path) -> List[ROI]:
    # {{{
    rois = openTXT(str(roiFile))
    roiFiltered = [tuple(r) for r in rois if r[0] >= 5 and r[1] >= 5]
    return roiFiltered


# }}}


def writeFilteredRois(roiFileFiltered: Path, roiFiltered: List[ROI]) -> None:
    # {{{
    roiFileFiltered.parent.mkdir(parents=True, exist_ok=True)
    with roiFileFiltered.open("w", encoding="utf-8") as f:
        for r in roiFiltered:
            f.write(f"{r}\n")


# }}}


def findSignificantFrame(
    video: Path, rois: List[ROI], numberFrames: int, visualize: bool = False
) -> int:
    # {{{
    frame = calculatetimeprocess(
        processLucasKanade, str(video), rois, numberFrames, visualize=visualize
    )
    if frame is None:
        raise ValueError("No significant frame found.")
    return int(frame)


# }}}


def validateBestRoi(
    videoName: str,
    originalVideo: Path,
    roiFiltered: List[ROI],
    significantFrame: int,
    scaleFactor: float,
) -> ROI:
    # {{{
    roi = calculatetimeprocess(
        validateROI,
        videoName,
        str(originalVideo),
        roiFiltered,
        significantFrame,
        scaleFactor,
    )
    if roi is None:
        raise ValueError("ROI validation failed.")
    return tuple(map(int, roi))


# }}}


def adjustRoi(roi: ROI, scaleFactor: float) -> ROI:
    # {{{
    x, y, w, h = roi
    newW = int(w * (1 - scaleFactor))
    newH = int(h * (1 - scaleFactor))
    deltaX = (w - newW) // 2
    deltaY = (h - newH) // 2
    return (x + deltaX, y + deltaY, newW, newH)


# }}}


def getFrameTime(videoPath: Path, frameNumber: int) -> float:
    # {{{
    cap = cv.VideoCapture(str(videoPath))
    fps = cap.get(cv.CAP_PROP_FPS)
    cap.release()
    if fps == 0:
        raise ValueError("Could not retrieve FPS from video.")
    return frameNumber / fps


# }}}


def runPcrt(
    originalVideo: Path, roi: ROI, exclusionCriteria: float, fromTime: float
):
    # {{{
    pcrt = calculatetimeprocess(
        PCRT.fromVideoFile,
        str(originalVideo),
        roi=roi,
        displayVideo=False,
        exclusionMethod="best fit",
        exclusionCriteria=exclusionCriteria,
        livePlot=False,
        fromTime=fromTime,
    )
    pcrt.showAvgIntensPlot()
    pcrt.showPCRTPlot()
    return pcrt


# }}}


def saveResults(
    outputExcel: Path,
    outputTxt: Path,
    inputVideo: Path,
    videoName: str,
    pcrt,
    roi: ROI,
) -> None:
    # {{{
    outputExcel.parent.mkdir(parents=True, exist_ok=True)
    outputTxt.parent.mkdir(parents=True, exist_ok=True)
    results = [
        {
            "Folder": str(inputVideo),
            "Video": videoName,
            "pCRT": pcrt.pCRT[0],
            "uncert_pCRT": pcrt.pCRT[1],
            "CriticalTime": pcrt.criticalTime,
            "ROI": roi,
        }
    ]
    df = pd.DataFrame(results)
    df.to_excel(str(outputExcel), index=False)
    with outputTxt.open("w", encoding="utf-8") as f:
        f.write("\t".join(df.columns) + "\n")
        for _, row in df.iterrows():
            f.write("\t".join(map(str, row)) + "\n")


# }}}


def runPipeline(
    inputVideo: Optional[str] = None,
    numberFrames: int = 10,
    scaleFactor: float = 0.5,
    exclusionCriteria: float = 1.0,
    confidenceThreshold: float = 0.7,
    backend: str = "opencv",
    visualize: bool = False,
) -> Dict[str, Any]:
    # {{{
    """Run the full pipeline. If inputVideo is None, use the most recent video
    in ./Videos."""

    ensureDirectoriesExist()
    originalVideo = selectInputVideo(Path(inputVideo) if inputVideo else None)
    paths = buildPaths(originalVideo)
    convertVideo(
        originalVideo,
        paths["outputFrame"],
        numberFrames,
        scaleFactor,
        backend=backend,
    )
    runYolo(
        paths["outputFrame"],
        paths["outputYolo"],
        paths["roiFile"],
        confidenceThreshold,
    )
    roiFiltered = readAndFilterRois(paths["roiFile"])
    writeFilteredRois(paths["roiFileFiltered"], roiFiltered)
    significantFrame = findSignificantFrame(
        paths["outputFrame"], roiFiltered, numberFrames, visualize
    )
    roiCorrect = validateBestRoi(
        paths["videoName"],
        originalVideo,
        roiFiltered,
        significantFrame,
        scaleFactor,
    )
    timestampSeconds = getFrameTime(originalVideo, significantFrame)
    pcrt = runPcrt(
        originalVideo, roiCorrect, exclusionCriteria, timestampSeconds
    )
    saveResults(
        paths["excel"],
        paths["txt"],
        originalVideo,
        paths["videoName"],
        pcrt,
        roiCorrect,
    )
    return {
        "inputVideo": str(originalVideo),
        "outputFrameVideo": str(paths["outputFrame"]),
        "outputYoloVideo": str(paths["outputYolo"]),
        "roiFile": str(paths["roiFile"]),
        "roiFileFiltered": str(paths["roiFileFiltered"]),
        "significantFrame": int(significantFrame),
        "timestampSeconds": float(timestampSeconds),
        "roi": tuple(map(int, roiCorrect)),
        "pcrt": (float(pcrt.pCRT[0]), float(pcrt.pCRT[1])),
        "criticalTime": float(pcrt.criticalTime),
        "excel": str(paths["excel"]),
        "txt": str(paths["txt"]),
    }


# }}}


def parseArgs() -> dict:
    # {{{
    """
    Parse command-line arguments for mainprocess.py.

    Returns
    -------
    dict
        Parsed arguments: {
            "input_video": str | None,
            "verbosity": str,
            "backend": str
        }
    """
    parser = argparse.ArgumentParser(
        description="Run pyCRTYolo pipeline on a video."
    )
    parser.add_argument(
        "inputVideo",
        nargs="?",
        help="Path to input video. If omitted, the most recent video in ./Videos is used.",
    )
    parser.add_argument(
        "-v",
        "--verbosity",
        choices=["debug", "info", "warning", "error", "critical"],
        default="info",
        help="Logging verbosity level (default: info).",
    )
    parser.add_argument(
        "-b",
        "--backend",
        choices=["opencv", "ffmpeg"],
        default="ffmpeg",
        help="Backend for video downsampling (default: ffmpeg).",
    )
    args = parser.parse_args()
    return {
        "inputVideo": args.inputVideo,
        "verbosity": args.verbosity,
        "backend": args.backend,
    }


# }}}


if __name__ == "__main__":
    args = parseArgs()

    logger = setupLogger(
        "loggingConfig.toml",
        "messages.log",
        "fileAndStdout",
        args["verbosity"].upper(),
    )

    results = runPipeline(args["inputVideo"])
    logger.info("Pipeline finished:")
    for k, v in results.items():
        print(f"  {k}: {v}")
