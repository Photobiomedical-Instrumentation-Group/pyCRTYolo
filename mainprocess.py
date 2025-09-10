import sys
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
    ensure_directories_exist,
    transformVideoframe1010_ffmpeg as transformVideo,
    get_latest_video,
)
from pyCRT import PCRT

ROI = Tuple[int, int, int, int]


def calculatetimeprocess(func, *args, **kwargs):
    start_time = time.time()
    result = func(*args, **kwargs)
    end_time = time.time()
    print(
        f"Processing time for {func.__name__}: {end_time - start_time:.2f} seconds"
    )
    return result


# -----------------------------
# Small focused helpers
# -----------------------------


def select_input_video(input_video: Optional[Path]) -> Path:
    """Return provided video path or resolve the most recent video under ./Videos."""
    if input_video is not None:
        p = Path(input_video).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Video not found: {p}")
        return p
    folder = Path("Videos")
    latest = get_latest_video(str(folder))
    return Path(latest).resolve()


def build_paths(video_path: Path) -> Dict[str, Path]:
    """Derive all output paths from the input video name using OS-agnostic Paths."""
    video_name = video_path.name
    paths = {
        "video_name": video_name,
        "output_frame": Path("VideoFrame") / f"{video_name}_frame1010.mp4",
        "output_yolo": Path("VideosYoloDetect") / f"{video_name}_Yolo.mp4",
        "roi_file": Path("SaveRois") / f"{video_name}.txt",
        "roi_file_filtered": Path("SaveRois") / f"{video_name}_filtered.txt",
        "excel": Path("SaveExcelData") / f"{video_name}.xlsx",
        "txt": Path("SaveData") / f"{video_name}.txt",
    }
    return paths


def convert_video(
    input_video: Path,
    out_frame_video: Path,
    number_frames: int,
    scale_factor: float,
) -> None:
    out_frame_video.parent.mkdir(parents=True, exist_ok=True)
    calculatetimeprocess(
        transformVideo,
        str(input_video),
        str(out_frame_video),
        number_frames,
        scale_factor,
    )
    if not out_frame_video.exists():
        raise FileNotFoundError("Conversion failed. Output video not created.")


def run_yolo(
    in_video: Path,
    out_video: Path,
    roi_file: Path,
    confidence_threshold: float = 0.70,
) -> None:
    out_video.parent.mkdir(parents=True, exist_ok=True)
    roi_file.parent.mkdir(parents=True, exist_ok=True)
    calculatetimeprocess(
        processDetectFinger,
        str(in_video),
        str(out_video),
        str(roi_file),
        confidence_threshold,
    )


def read_and_filter_rois(roi_file: Path) -> List[ROI]:
    rois = openTXT(str(roi_file))
    roi_filtered = [
        tuple(r) for r in rois if r[0] >= 5 and r[1] >= 5
    ]  # remove borders
    return roi_filtered  # type: ignore[return-value]


def write_filtered_rois(
    roi_file_filtered: Path, roi_filtered: List[ROI]
) -> None:
    roi_file_filtered.parent.mkdir(parents=True, exist_ok=True)
    with roi_file_filtered.open("w", encoding="utf-8") as f:
        for r in roi_filtered:
            f.write(f"{r}\n")


def find_significant_frame(
    video: Path, rois: List[ROI], number_frames: int, visualize: bool = False
) -> int:
    frame = calculatetimeprocess(
        processLucasKanade,
        str(video),
        rois,
        number_frames,
        visualize=visualize,
    )
    if frame is None:
        raise ValueError("No significant frame found.")
    return int(frame)


def validate_best_roi(
    video_name: str,
    original_video: Path,
    roi_filtered: List[ROI],
    significant_frame: int,
    scale_factor: float,
) -> ROI:
    roi = calculatetimeprocess(
        validateROI,
        video_name,
        str(original_video),
        roi_filtered,
        significant_frame,
        scale_factor,
    )
    if roi is None:
        raise ValueError("ROI validation failed.")
    return tuple(map(int, roi))  # type: ignore[return-value]


def adjust_roi(roi: ROI, scale_factor: float) -> ROI:
    x, y, w, h = roi
    new_w = int(w * (1 - scale_factor))
    new_h = int(h * (1 - scale_factor))
    delta_x = (w - new_w) // 2
    delta_y = (h - new_h) // 2
    return (x + delta_x, y + delta_y, new_w, new_h)


def get_frame_time(video_path: Path, frame_number: int) -> float:
    cap = cv.VideoCapture(str(video_path))
    fps = cap.get(cv.CAP_PROP_FPS)
    cap.release()
    if fps == 0:
        raise ValueError("Could not retrieve FPS from video.")
    return frame_number / fps


def run_pcrt(
    original_video: Path, roi: ROI, exclusion_criteria: float, from_time: float
):
    pcrt = calculatetimeprocess(
        PCRT.fromVideoFile,
        str(original_video),
        roi=roi,
        displayVideo=False,
        exclusionMethod="best fit",
        exclusionCriteria=exclusion_criteria,
        livePlot=False,
        fromTime=from_time,
    )
    # Optional plots
    pcrt.showAvgIntensPlot()
    pcrt.showPCRTPlot()
    return pcrt


def save_results(
    output_excel: Path,
    output_txt: Path,
    input_video: Path,
    video_name: str,
    pcrt,
    roi: ROI,
) -> None:
    output_excel.parent.mkdir(parents=True, exist_ok=True)
    output_txt.parent.mkdir(parents=True, exist_ok=True)

    results = [
        {
            "Folder": str(input_video),
            "Video": video_name,
            "pCRT": pcrt.pCRT[0],
            "uncert_pCRT": pcrt.pCRT[1],
            "CriticalTime": pcrt.criticalTime,
            "ROI": roi,
        }
    ]

    df = pd.DataFrame(results)
    df.to_excel(str(output_excel), index=False)

    with output_txt.open("w", encoding="utf-8") as f:
        f.write("\t".join(df.columns) + "\n")
        for _, row in df.iterrows():
            f.write("\t".join(map(str, row)) + "\n")


# -----------------------------
# Orchestrator
# -----------------------------


def run_pipeline(
    input_video: Optional[str] = None,
    number_frames: int = 10,
    scale_factor: float = 0.5,
    exclusion_criteria: float = 1.0,
    confidence_threshold: float = 0.70,
    visualize: bool = False,
) -> Dict[str, Any]:
    """Run the full pipeline. If input_video is None, use the most recent video in ./Videos."""
    ensure_directories_exist()

    # Resolve inputs and derived paths
    original_video = select_input_video(
        Path(input_video) if input_video else None
    )
    paths = build_paths(original_video)

    # Step 1: convert
    convert_video(
        original_video, paths["output_frame"], number_frames, scale_factor
    )

    # Step 2: YOLO finger detection
    run_yolo(
        paths["output_frame"],
        paths["output_yolo"],
        paths["roi_file"],
        confidence_threshold,
    )

    # Step 3: read and filter ROIs
    roi_filtered = read_and_filter_rois(paths["roi_file"])
    write_filtered_rois(paths["roi_file_filtered"], roi_filtered)

    # Step 4: Lucas–Kanade significant frame
    significant_frame = find_significant_frame(
        paths["output_frame"], roi_filtered, number_frames, visualize
    )

    # Step 5: Validate ROI on original video
    roi_correct = validate_best_roi(
        paths["video_name"],
        original_video,
        roi_filtered,
        significant_frame,
        scale_factor,
    )

    # Step 6: Timestamp for significant frame
    timestamp_seconds = get_frame_time(original_video, significant_frame)

    # Step 7: pCRT
    pcrt = run_pcrt(
        original_video, roi_correct, exclusion_criteria, timestamp_seconds
    )

    # Step 8: Save
    save_results(
        paths["excel"],
        paths["txt"],
        original_video,
        paths["video_name"],
        pcrt,
        roi_correct,
    )

    return {
        "input_video": str(original_video),
        "output_frame_video": str(paths["output_frame"]),
        "output_yolo_video": str(paths["output_yolo"]),
        "roi_file": str(paths["roi_file"]),
        "roi_file_filtered": str(paths["roi_file_filtered"]),
        "significant_frame": int(significant_frame),
        "timestamp_seconds": float(timestamp_seconds),
        "roi": tuple(map(int, roi_correct)),
        "pcrt": (float(pcrt.pCRT[0]), float(pcrt.pCRT[1])),
        "critical_time": float(pcrt.criticalTime),
        "excel": str(paths["excel"]),
        "txt": str(paths["txt"]),
    }


if __name__ == "__main__":
    # CLI entry: pass a video path as the first argument or none to auto-select latest
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    results = run_pipeline(arg)
    print("Pipeline finished:")
    for k, v in results.items():
        print(f"  {k}: {v}")
