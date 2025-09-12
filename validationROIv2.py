import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import cv2
import decord
import numpy as np
from typing import Optional, List, Tuple


class ROIValidator:
    def __init__(
        self,
        videoPath: str,
        rois: List[Tuple[int, int, int, int]],
        significantFrame: int,
    ) -> None:
        """
        Initialize the ROI validation UI for a given video and candidate ROIs.

        Parameters
        ----------
        video_path : str
            Path to the input video readable by Decord/OpenCV.
        rois : List[Tuple[int, int, int, int]]
            Candidate regions of interest as (x, y, width, height) in pixels.
        significant_frame : int
            0-based frame index to display when validating ROIs.

        Returns
        -------
        None
        """
        self.root = tk.Tk()
        self.root.title("ROI Validation Tool")
        self.root.geometry("1200x800")
        self.video_path = videoPath
        self.rois = rois
        self.significant_frame = significantFrame
        self.current_roi_idx = 0
        self.createWidgets()
        self.updateDisplay()

    def createWidgets(self) -> None:
        """
        Build and lay out Tkinter widgets for the validation UI.

        Returns
        -------
        None
        """
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        self.image_frame = ttk.Frame(main_frame)
        self.image_frame.pack(fill=tk.BOTH, expand=True)
        self.original_label = ttk.Label(self.image_frame)
        self.original_label.pack(side=tk.LEFT, expand=True)
        self.roi_label = ttk.Label(self.image_frame)
        self.roi_label.pack(side=tk.RIGHT, expand=True)
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill=tk.X, pady=20)
        self.btn_prev = ttk.Button(
            control_frame,
            text="← Previous",
            command=self.prevRoi,
            style="TButton",
            state=tk.DISABLED,
        )
        self.btn_prev.pack(side=tk.LEFT, padx=10)
        self.btn_accept = ttk.Button(
            control_frame,
            text="Accept ROI ✓",
            command=self.acceptRoi,
            style="Success.TButton",
        )
        self.btn_accept.pack(side=tk.LEFT, padx=10)
        self.btn_reject = ttk.Button(
            control_frame,
            text="Reject ✗",
            command=self.rejectRoi,
            style="Danger.TButton",
        )
        self.btn_reject.pack(side=tk.LEFT, padx=10)
        self.btn_next = ttk.Button(
            control_frame,
            text="Next ROI →",
            command=self.nextRoi,
            style="TButton",
        )
        self.btn_next.pack(side=tk.RIGHT, padx=10)
        style = ttk.Style()
        style.configure("TButton", font=("Helvetica", 16), padding=15)
        style.configure(
            "Success.TButton",
            foreground="green",
            font=("Helvetica", 16, "bold"),
        )
        style.configure(
            "Danger.TButton", foreground="red", font=("Helvetica", 16, "bold")
        )

    def loadImages(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load the significant frame and crop the current ROI for display.

        Returns
        -------
        Tuple[numpy.ndarray, numpy.ndarray]
            The full frame with the ROI rectangle drawn, and the cropped ROI image.
        """

        def reduceRoiCentered(x, y, w, h, reductionFactor=0.8):
            cx = x + w // 2
            cy = y + h // 2
            new_w = int(w * reductionFactor)
            new_h = int(h * reductionFactor)
            new_x = cx - new_w // 2
            new_y = cy - new_h // 2
            return (new_x, new_y, new_w, new_h)

        vr = decord.VideoReader(self.video_path)
        frame = vr[self.significant_frame].asnumpy()
        x, y, w, h = self.currentRoi
        x, y, w, h = reduceRoiCentered(x, y, w, h, reductionFactor=0.8)
        frame_with_roi = cv2.rectangle(
            frame.copy(), (x, y), (x + w, y + h), (0, 255, 0), 3
        )
        roi_image = frame[y : y + h, x : x + w]
        return (frame_with_roi, roi_image)

    def updateDisplay(self) -> None:
        """
        Refresh the UI with the current ROI images and update button states.

        Returns
        -------
        None
        """
        original_img, roi_img = self.loadImages()
        original_img = cv2.resize(original_img, (800, 600))
        roi_img = (
            cv2.resize(roi_img, (600, 600))
            if roi_img.size > 0
            else np.zeros((600, 600, 3), dtype=np.uint8)
        )
        self.original_photo = ImageTk.PhotoImage(Image.fromarray(original_img))
        self.roi_photo = ImageTk.PhotoImage(Image.fromarray(roi_img))
        self.original_label.config(image=self.original_photo)
        self.roi_label.config(image=self.roi_photo)
        self.btn_prev["state"] = (
            tk.NORMAL if self.current_roi_idx > 0 else tk.DISABLED
        )
        self.btn_next["state"] = (
            tk.NORMAL
            if self.current_roi_idx < len(self.rois) - 1
            else tk.DISABLED
        )

    @property
    def currentRoi(self) -> Tuple[int, int, int, int]:
        """
        Current ROI rectangle.

        Returns
        -------
        Tuple[int, int, int, int]
            (x, y, width, height) of the currently selected ROI.
        """
        return self.rois[self.current_roi_idx]

    def prevRoi(self) -> None:
        """
        Select the previous ROI and refresh the display, if available.

        Returns
        -------
        None
        """
        if self.current_roi_idx > 0:
            self.current_roi_idx -= 1
            self.updateDisplay()

    def nextRoi(self) -> None:
        """
        Select the next ROI and refresh the display, if available.

        Returns
        -------
        None
        """
        if self.current_roi_idx < len(self.rois) - 1:
            self.current_roi_idx += 1
            self.updateDisplay()

    def acceptRoi(self) -> None:
        """
        Accept the current ROI and close the UI.

        Side Effects
        ------------
        Sets `self.selected_roi` to the accepted ROI, then destroys the Tk
        root.

        Returns
        -------
        None
        """
        self.selected_roi = self.currentRoi
        self.root.destroy()

    def rejectRoi(self) -> None:
        """
        Reject the current ROI, remove it from the list, and refresh the
        display.

        Returns
        -------
        None
        """
        self.rois.pop(self.current_roi_idx)
        if self.current_roi_idx >= len(self.rois):
            self.current_roi_idx = len(self.rois) - 1
        self.updateDisplay()

    def run(self) -> Optional[Tuple[int, int, int, int]]:
        """
        Start the Tkinter main loop and return the selected ROI, if any.

        Returns
        -------
        Optional[Tuple[int, int, int, int]]
            The accepted ROI rectangle, or None if no ROI was accepted.
        """
        self.root.mainloop()
        return getattr(self, "selected_roi", None)


def validateROI(
    videoName: str,
    videoPath: str,
    rois: List[Tuple[int, int, int, int]],
    significantFrame: int,
    scaleFactor: float,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Validate candidate ROIs on the original-resolution video using a UI.

    The function rescales the provided ROIs from a downsampled space back to
    the original frame coordinates using `scale_factor`, launches the
    ROIValidator UI, and writes the accepted ROI to
    `SaveRois/{video_name}_validated.txt`.

    Parameters
    ----------
    video_name : str
        Base name used when saving the validated ROI to disk.
    video_path : str
        Path to the original-resolution video.
    rois : List[Tuple[int, int, int, int]]
        Candidate ROIs defined in the downsampled coordinate space.
    significant_frame : int
        0-based frame index to display during validation.
    scale_factor : float
        Factor used during preprocessing. Original = round(downsampled /
        scale_factor).

    Returns
    -------
    Optional[Tuple[int, int, int, int]]
        The accepted ROI in original coordinates, or None if no ROI was
        selected.
    """
    original_rois = [
        (
            int(x / scaleFactor),
            int(y / scaleFactor),
            int(w / scaleFactor),
            int(h / scaleFactor),
        )
        for x, y, w, h in rois
    ]
    validator = ROIValidator(videoPath, original_rois, significantFrame)
    selected_roi = validator.run()
    if selected_roi:
        with open(f"SaveRois/{videoName}_validated.txt", "w") as f:
            f.write(str(selected_roi))
        return selected_roi
    print("No valid ROI selected.")
    return None
