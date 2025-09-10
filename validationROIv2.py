import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import cv2
import decord
import numpy as np
from typing import Optional, List, Tuple

# NOTE: Type hints and docstrings may not be accurate as they were generated
# through chatgpt.


class ROIValidator:
    def __init__(
        self,
        video_path: str,
        rois: List[Tuple[int, int, int, int]],
        significant_frame: int,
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
        self.video_path = video_path
        self.rois = rois
        self.significant_frame = significant_frame
        self.current_roi_idx = 0
        self.create_widgets()
        self.update_display()

    def create_widgets(self) -> None:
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
            command=self.prev_roi,
            style="TButton",
            state=tk.DISABLED,
        )
        self.btn_prev.pack(side=tk.LEFT, padx=10)
        self.btn_accept = ttk.Button(
            control_frame,
            text="Accept ROI ✓",
            command=self.accept_roi,
            style="Success.TButton",
        )
        self.btn_accept.pack(side=tk.LEFT, padx=10)
        self.btn_reject = ttk.Button(
            control_frame,
            text="Reject ✗",
            command=self.reject_roi,
            style="Danger.TButton",
        )
        self.btn_reject.pack(side=tk.LEFT, padx=10)
        self.btn_next = ttk.Button(
            control_frame,
            text="Next ROI →",
            command=self.next_roi,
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

    def load_images(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load the significant frame and crop the current ROI for display.

        Returns
        -------
        Tuple[numpy.ndarray, numpy.ndarray]
            The full frame with the ROI rectangle drawn, and the cropped ROI image.
        """

        def reduce_roi_centered(x, y, w, h, reduction_factor=0.8):
            cx = x + w // 2
            cy = y + h // 2
            new_w = int(w * reduction_factor)
            new_h = int(h * reduction_factor)
            new_x = cx - new_w // 2
            new_y = cy - new_h // 2
            return (new_x, new_y, new_w, new_h)

        vr = decord.VideoReader(self.video_path)
        frame = vr[self.significant_frame].asnumpy()
        x, y, w, h = self.current_roi
        x, y, w, h = reduce_roi_centered(x, y, w, h, reduction_factor=0.8)
        frame_with_roi = cv2.rectangle(
            frame.copy(), (x, y), (x + w, y + h), (0, 255, 0), 3
        )
        roi_image = frame[y : y + h, x : x + w]
        return (frame_with_roi, roi_image)

    def update_display(self) -> None:
        """
        Refresh the UI with the current ROI images and update button states.

        Returns
        -------
        None
        """
        original_img, roi_img = self.load_images()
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
    def current_roi(self) -> Tuple[int, int, int, int]:
        """
        Current ROI rectangle.

        Returns
        -------
        Tuple[int, int, int, int]
            (x, y, width, height) of the currently selected ROI.
        """
        return self.rois[self.current_roi_idx]

    def prev_roi(self) -> None:
        """
        Select the previous ROI and refresh the display, if available.

        Returns
        -------
        None
        """
        if self.current_roi_idx > 0:
            self.current_roi_idx -= 1
            self.update_display()

    def next_roi(self) -> None:
        """
        Select the next ROI and refresh the display, if available.

        Returns
        -------
        None
        """
        if self.current_roi_idx < len(self.rois) - 1:
            self.current_roi_idx += 1
            self.update_display()

    def accept_roi(self) -> None:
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
        self.selected_roi = self.current_roi
        self.root.destroy()

    def reject_roi(self) -> None:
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
        self.update_display()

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
    video_name: str,
    video_path: str,
    rois: List[Tuple[int, int, int, int]],
    significant_frame: int,
    scale_factor: float,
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
            int(x / scale_factor),
            int(y / scale_factor),
            int(w / scale_factor),
            int(h / scale_factor),
        )
        for x, y, w, h in rois
    ]
    validator = ROIValidator(video_path, original_rois, significant_frame)
    selected_roi = validator.run()
    if selected_roi:
        with open(f"SaveRois/{video_name}_validated.txt", "w") as f:
            f.write(str(selected_roi))
        return selected_roi
    print("No valid ROI selected.")
    return None
