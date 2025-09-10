import cv2
import numpy as np
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

# NOTE: Type hints and docstrings may not be accurate as they were generated
# through chatgpt.


def calculateMovement(oldPts: np.ndarray, newPts: np.ndarray) -> float:
    # {{{
    """
    Compute the mean Euclidean displacement between two sets of 2D points.

    Parameters
    ----------
    oldPts : numpy.ndarray
        Array of shape (N, 2). Previous point coordinates in pixels.
    newPts : numpy.ndarray
        Array of shape (N, 2). Current point coordinates in pixels.

    Returns
    -------
    float
        Mean L2 distance in pixels across corresponding points.
    """
    return np.mean(np.linalg.norm(newPts - oldPts, axis=1))


# }}}


def processLucasKanade(
    videoPath: str,
    rois: list[tuple[int, int, int, int]],
    numberFrames: int,
    visualize: bool = False,
) -> int:
    # {{{
    """
    Detect the earliest significant movement across ROIs using Lucas–Kanade
    optical flow.

    The function computes optical flow within each ROI across the video, builds
    a per-ROI movement curve (mean point displacement per step), and finds the
    first step where the movement exceeds 80% of that ROI's maximum. It returns
    the earliest such frame index among all ROIs, scaled by `numberFrames`,
    then shifted back by two seconds.

    Parameters
    ----------
    videoPath : str
        Path to the input video file readable by OpenCV.
    rois : list[tuple[int, int, int, int]]
        List of rectangular regions of interest on the first frame, as (x, y,
        w, h) in pixels.
    numberFrames : int
        Step size used to map movement steps back to original video frames. The
        returned index is `first_crossing_step * numberFrames` for the earliest
        ROI crossing.
    visualize : bool, optional
        If True, plot movement curves, per-ROI thresholds, and the chosen
        frame.

    Returns
    -------
    int
        Frame index in the original video at the earliest threshold crossing
        across ROIs, minus a two‑second shift based on the video FPS.

    Raises
    ------
    IOError
        If the video cannot be opened.
    RuntimeError
        If the first frame cannot be read, if no movement is detected in any
        ROI, or if no threshold crossing occurs.
    """
    cap = cv2.VideoCapture(videoPath)
    if not cap.isOpened():
        raise IOError(f"Cannot open video {videoPath}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    twoSecondsShift = int(fps * 2)
    ret, oldFrame = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError("Cannot read first frame")
    oldGray = cv2.cvtColor(oldFrame, cv2.COLOR_BGR2GRAY)
    featureParams = dict(
        maxCorners=400, qualityLevel=0.3, minDistance=4, blockSize=7
    )
    lkParams = dict(
        winSize=(15, 15),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.01),
    )
    roi_results = []
    for roi in rois:
        x, y, w, h = roi
        mask = np.zeros_like(oldGray)
        mask[y : y + h, x : x + w] = 255
        p0 = cv2.goodFeaturesToTrack(oldGray, mask=mask, **featureParams)
        if p0 is None:
            print(f"[WARN] no features in ROI {roi}")
            continue
        movements = []
        oldRoiGray = oldGray.copy()
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            p1, st, _ = cv2.calcOpticalFlowPyrLK(
                oldRoiGray, gray, p0, None, **lkParams
            )
            if p1 is None or st is None or (not np.any(st == 1)):
                p0 = cv2.goodFeaturesToTrack(
                    oldRoiGray, mask=mask, **featureParams
                )
                continue
            goodNew = p1[st == 1].reshape(-1, 2)
            goodOld = p0[st == 1].reshape(-1, 2)
            movements.append(calculateMovement(goodOld, goodNew))
            oldRoiGray = gray.copy()
            p0 = goodNew.reshape(-1, 1, 2)
        if not movements:
            continue
        mov = np.array(movements)
        threshold = 0.8 * mov.max()
        roi_results.append((roi, mov, threshold))
    cap.release()
    if not roi_results:
        raise RuntimeError("No movement detected in any ROI")
    bestFrame = None
    for roi, mov, thr in roi_results:
        idx = np.argmax(mov > thr) if np.any(mov > thr) else None
        if idx is None:
            continue
        frame_idx = idx * numberFrames
        if bestFrame is None or frame_idx < bestFrame:
            bestFrame = frame_idx
    if bestFrame is None:
        raise RuntimeError("No threshold crossing found in any ROI")
    if visualize:
        plt.figure(figsize=(8, 4))
        for idx, (roi, mov, thr) in enumerate(roi_results, 1):
            plt.plot(
                np.arange(len(mov)) * numberFrames, mov, label=f"ROI{idx}"
            )
            plt.hlines(
                thr,
                0,
                len(mov) * numberFrames,
                colors="k",
                linestyles="dashed",
            )
        plt.axvline(bestFrame, color="r", label=f"Chosen frame: {bestFrame}")
        plt.xlabel("Video frame")
        plt.ylabel("Avg. optical-flow magnitude")
        plt.legend()
        plt.title("Lucas–Kanade movement curves")
        plt.show()
    return bestFrame - twoSecondsShift


# }}}
