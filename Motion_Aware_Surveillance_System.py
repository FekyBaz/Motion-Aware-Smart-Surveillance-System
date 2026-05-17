"""Motion-Aware Smart Surveillance System.

This module implements an advanced, real-time smart surveillance system utilizing
OpenCV and NumPy. Key features include background subtraction (MOG2), morphological
noise filtering, object tracking, Canny edge detection, Hough transforms (lines & circles)
for shape classification, virtual tripwire counting, and an interactive HUD.

Structured with professional Object-Oriented principles, comprehensive type annotations,
and robust logging.
"""

import math
import os
import sys
import logging
from typing import Dict, List, Tuple, Set, Optional, Any
from dataclasses import dataclass, field

import cv2
import numpy as np

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("SurveillanceSystem")


@dataclass
class SurveillanceConfig:
    """Configuration parameters for the surveillance system."""
    canny_low: int = 50
    canny_high: int = 150
    min_area: int = 1500
    max_area: int = 90000
    min_r: int = 15
    max_r: int = 75
    param2: int = 28
    lines_thresh: int = 50
    min_line_len: int = 35
    max_line_gap: int = 12
    line_y: int = 350
    tracking_max_dist: float = 80.0
    max_lost_frames: int = 15
    history_limit: int = 20
    video_source: Any = "traffic.mp4"
    main_win_name: str = "Motion-Aware Smart Surveillance System"
    ctrl_win_name: str = "Controls"


@dataclass
class TrackedObject:
    """Represents a single tracked object within the surveillance scene."""
    obj_id: int
    center: Tuple[int, int]
    label: str
    color: Tuple[int, int, int]
    crossed: bool = False
    lost_frames: int = 0
    history: List[Tuple[int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.history:
            self.history = [self.center]

    def update(self, new_center: Tuple[int, int], new_label: str, new_color: Tuple[int, int, int], history_limit: int) -> None:
        """Updates the state of the tracked object."""
        self.center = new_center
        self.label = new_label
        self.color = new_color
        self.lost_frames = 0
        self.history.append(new_center)
        if len(self.history) > history_limit:
            self.history.pop(0)


@dataclass
class DetectionResult:
    """Data container for a detected bounding box and its shape attributes."""
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    center: Tuple[int, int]
    label: str
    color: Tuple[int, int, int]
    circles_count: int
    lines_count: int


class MotionDetector:
    """Handles background subtraction and morphological noise removal."""

    def __init__(self, history: int = 500, var_threshold: float = 50.0, detect_shadows: bool = True) -> None:
        self.fgbg = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=detect_shadows
        )
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Applies MOG2 background subtraction and cleans up noise.

        Args:
            frame: BGR input video frame.

        Returns:
            Binary mask containing clean foreground motion targets.
        """
        fgmask = self.fgbg.apply(frame)
        # Remove shadows (represented by gray values around 127) by thresholding
        _, thresh = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)

        # Advanced Morphological filtering: Open to remove speckles, Close to fill target gaps
        clean_mask = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, self.kernel)
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, self.kernel)
        return clean_mask


class ObjectAnalyzer:
    """Analyzes regions of interest (ROIs) to classify targets based on shapes and dimensions."""

    def __init__(self, config: SurveillanceConfig) -> None:
        self.config = config

    def analyze(self, frame: np.ndarray, clean_mask: np.ndarray, dp: float) -> List[DetectionResult]:
        """Finds contours and analyzes each region of interest for lines, circles, and classes."""
        contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: List[DetectionResult] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.config.min_area or area > self.config.max_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            roi = frame[y:y + h, x:x + w]
            if roi.size == 0:
                continue

            # Convert ROI to grayscale and smooth
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray_roi, (5, 5), 0)
            edges = cv2.Canny(blurred, self.config.canny_low, self.config.canny_high)

            # Hough Transforms
            circles = cv2.HoughCircles(
                blurred, cv2.HOUGH_GRADIENT, dp, minDist=25,
                param1=50, param2=self.config.param2,
                minRadius=self.config.min_r, maxRadius=self.config.max_r
            )
            lines = cv2.HoughLinesP(
                edges, 1, np.pi / 180, self.config.lines_thresh,
                minLineLength=self.config.min_line_len, maxLineGap=self.config.max_line_gap
            )

            circles_count = len(circles[0]) if circles is not None else 0
            lines_count = len(lines) if lines is not None else 0

            # Draw internal shape overlays on ROI
            if circles is not None:
                circles_d = np.uint16(np.around(circles))
                for cx_circ, cy_circ, r_circ in circles_d[0]:
                    cv2.circle(roi, (cx_circ, cy_circ), r_circ, (0, 255, 255), 2)

            if lines is not None:
                for line in lines:
                    lx1, ly1, lx2, ly2 = line[0]
                    cv2.line(roi, (lx1, ly1), (lx2, ly2), (255, 0, 255), 2)

            # Object Classification Logic
            aspect_ratio = w / float(h)
            if area < 12000 and aspect_ratio < 0.9:
                label, color = "Person", (0, 255, 255)  # Yellow
            elif area > 35000 or lines_count >= 10:
                label, color = "Truck/Bus", (0, 80, 255)  # Red/Orange
            elif circles_count >= 2 and area < 20000:
                label, color = "Bicycle", (255, 0, 0)  # Blue
            elif lines_count >= 6 or area >= 12000:
                label, color = "Car", (0, 255, 0)  # Green
            else:
                label, color = "Moving Target", (200, 200, 200)  # Gray

            center = (x + w // 2, y + h // 2)
            detections.append(DetectionResult(
                bbox=(x, y, w, h),
                center=center,
                label=label,
                color=color,
                circles_count=circles_count,
                lines_count=lines_count
            ))

        return detections


class SurveillanceTracker:
    """Manages tracking identities across frames and calculates virtual tripwire crossings."""

    def __init__(self, config: SurveillanceConfig) -> None:
        self.config = config
        self.tracked_objects: Dict[int, TrackedObject] = {}
        self.next_object_id: int = 1
        self.entered_count: int = 0
        self.left_count: int = 0
        self.active_count: int = 0

    def update(self, detections: List[DetectionResult]) -> List[Tuple[DetectionResult, int]]:
        """Matches detections with tracked objects and computes crossings.

        Args:
            detections: List of current frame detections.

        Returns:
            List of tuples pairing each DetectionResult with its assigned object ID.
        """
        self.active_count = len(detections)
        updated_ids: Set[int] = set()
        matched_results: List[Tuple[DetectionResult, int]] = []

        for det in detections:
            cx, cy = det.center
            matched_id: Optional[int] = None
            min_dist = float('inf')

            for obj_id, obj_data in self.tracked_objects.items():
                prev_cx, prev_cy = obj_data.center
                dist = math.hypot(cx - prev_cx, cy - prev_cy)
                if dist < self.config.tracking_max_dist and dist < min_dist:
                    min_dist = dist
                    matched_id = obj_id

            if matched_id is not None:
                obj = self.tracked_objects[matched_id]
                prev_cy = obj.center[1]
                obj.update(det.center, det.label, det.color, self.config.history_limit)

                # Virtual Line Crossing Check
                if not obj.crossed:
                    if prev_cy < self.config.line_y <= cy:
                        self.entered_count += 1
                        obj.crossed = True
                        logger.info("Object #%d [%s] entered the scene (Y=%d).", matched_id, det.label, self.config.line_y)
                    elif prev_cy > self.config.line_y >= cy:
                        self.left_count += 1
                        obj.crossed = True
                        logger.info("Object #%d [%s] left the scene (Y=%d).", matched_id, det.label, self.config.line_y)

                updated_ids.add(matched_id)
                curr_id = matched_id
            else:
                # Register new object
                curr_id = self.next_object_id
                self.tracked_objects[curr_id] = TrackedObject(
                    obj_id=curr_id, center=det.center, label=det.label, color=det.color
                )
                updated_ids.add(curr_id)
                self.next_object_id += 1

            matched_results.append((det, curr_id))

        # Purge lost objects
        lost_ids = []
        for obj_id, obj_data in self.tracked_objects.items():
            if obj_id not in updated_ids:
                obj_data.lost_frames += 1
                if obj_data.lost_frames > self.config.max_lost_frames:
                    lost_ids.append(obj_id)
        for id_to_remove in lost_ids:
            del self.tracked_objects[id_to_remove]

        return matched_results

    def reset_counters(self) -> None:
        """Resets all tracking histories and counter statistics."""
        self.entered_count = 0
        self.left_count = 0
        self.tracked_objects.clear()
        logger.info("Surveillance counters and object registries successfully reset.")


class HUDOverlay:
    """Renders HUD information, counters, bounding boxes, and trajectories on the video frame."""

    @staticmethod
    def draw(frame: np.ndarray, matched_results: List[Tuple[DetectionResult, int]], tracker: SurveillanceTracker, config: SurveillanceConfig) -> None:
        """Overlays bounding boxes, labels, tripwire, and statistics dashboard on the frame."""
        # 1. Bounding Boxes and Trajectories
        for det, obj_id in matched_results:
            x, y, w, h = det.bbox
            cv2.rectangle(frame, (x, y), (x + w, y + h), det.color, 3)
            cv2.putText(frame, f"#{obj_id} {det.label}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, det.color, 2)
            cv2.putText(frame, f"C:{det.circles_count} L:{det.lines_count}", (x, y + h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # Draw Motion Trajectory
            if obj_id in tracker.tracked_objects:
                hist = tracker.tracked_objects[obj_id].history
                for i in range(1, len(hist)):
                    cv2.line(frame, hist[i - 1], hist[i], (0, 150, 255), 2)

        # 2. Virtual Line (Tripwire)
        cv2.line(frame, (0, config.line_y), (frame.shape[1], config.line_y), (0, 0, 255), 3)
        cv2.putText(frame, "VIRTUAL LINE (SURVEILLANCE TRIPWIRE)", (10, config.line_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # 3. Counters Dashboard Panel
        panel_h, panel_w = 160, 340
        cv2.rectangle(frame, (10, 10), (panel_w, panel_h), (20, 20, 20), -1)
        cv2.rectangle(frame, (10, 10), (panel_w, panel_h), (160, 160, 160), 1)
        cv2.putText(frame, "SURVEILLANCE MONITOR", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.line(frame, (20, 52), (panel_w - 20, 52), (160, 160, 160), 1)

        stats = [
            (f"Entered Scene: {tracker.entered_count}", (0, 255, 0)),
            (f"Left Scene: {tracker.left_count}", (0, 165, 255)),
            (f"Active Targets: {tracker.active_count}", (255, 255, 0))
        ]
        for i, (text, col) in enumerate(stats):
            cv2.putText(frame, text, (20, 85 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)


class SurveillanceApp:
    """Manages the application lifecycle, GUI controls, and frame processing loop."""

    def __init__(self, config: SurveillanceConfig) -> None:
        self.config = config
        self.detector = MotionDetector()
        self.analyzer = ObjectAnalyzer(self.config)
        self.tracker = SurveillanceTracker(self.config)
        self.cap: Optional[cv2.VideoCapture] = None

    def _setup_gui(self) -> None:
        """Initializes OpenCV windows and interactive trackbars."""
        def nothing(x: int) -> None: pass

        cv2.namedWindow(self.config.main_win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.config.main_win_name, 900, 600)

        cv2.namedWindow(self.config.ctrl_win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.config.ctrl_win_name, 700, 550)

        cv2.createTrackbar("Canny Low", self.config.ctrl_win_name, self.config.canny_low, 255, nothing)
        cv2.createTrackbar("Canny High", self.config.ctrl_win_name, self.config.canny_high, 255, nothing)
        cv2.createTrackbar("Hough dp x10", self.config.ctrl_win_name, 12, 30, nothing)
        cv2.createTrackbar("Min Radius", self.config.ctrl_win_name, self.config.min_r, 100, nothing)
        cv2.createTrackbar("Max Radius", self.config.ctrl_win_name, self.config.max_r, 150, nothing)
        cv2.createTrackbar("Circle Sensitivity", self.config.ctrl_win_name, self.config.param2, 80, nothing)
        cv2.createTrackbar("Lines Threshold", self.config.ctrl_win_name, self.config.lines_thresh, 150, nothing)
        cv2.createTrackbar("Min Line Length", self.config.ctrl_win_name, self.config.min_line_len, 150, nothing)
        cv2.createTrackbar("Min Area (x100)", self.config.ctrl_win_name, self.config.min_area // 100, 100, nothing)
        cv2.createTrackbar("Virtual Line Y", self.config.ctrl_win_name, self.config.line_y, 580, nothing)

    def _sync_trackbars(self) -> float:
        """Reads GUI trackbars and updates internal configuration."""
        try:
            self.config.canny_low = max(1, cv2.getTrackbarPos("Canny Low", self.config.ctrl_win_name))
            self.config.canny_high = max(2, cv2.getTrackbarPos("Canny High", self.config.ctrl_win_name))
            if self.config.canny_low >= self.config.canny_high:
                self.config.canny_high = self.config.canny_low + 1

            dp = max(1.0, cv2.getTrackbarPos("Hough dp x10", self.config.ctrl_win_name) / 10.0)
            self.config.min_r = max(1, cv2.getTrackbarPos("Min Radius", self.config.ctrl_win_name))
            self.config.max_r = max(2, cv2.getTrackbarPos("Max Radius", self.config.ctrl_win_name))
            if self.config.min_r >= self.config.max_r:
                self.config.max_r = self.config.min_r + 1

            self.config.param2 = max(1, cv2.getTrackbarPos("Circle Sensitivity", self.config.ctrl_win_name))
            self.config.lines_thresh = max(1, cv2.getTrackbarPos("Lines Threshold", self.config.ctrl_win_name))
            self.config.min_line_len = max(1, cv2.getTrackbarPos("Min Line Length", self.config.ctrl_win_name))
            self.config.min_area = max(500, cv2.getTrackbarPos("Min Area (x100)", self.config.ctrl_win_name) * 100)
            self.config.line_y = max(20, cv2.getTrackbarPos("Virtual Line Y", self.config.ctrl_win_name))
            return dp
        except cv2.error:
            return 1.2

    def run(self) -> None:
        """Executes the surveillance video stream and real-time processing loop."""
        logger.info("Initializing Motion-Aware Smart Surveillance System...")
        logger.info("Key bindings: [q] Quit | [r] Reset Counters")

        if not (os.path.exists(str(self.config.video_source)) or self.config.video_source == 0):
            logger.error("Video file '%s' was not found in the current directory.", self.config.video_source)
            logger.info("Please copy '%s' into this directory or change video_source to 0 for webcam.", self.config.video_source)
            sys.exit(1)

        self.cap = cv2.VideoCapture(self.config.video_source)
        if not self.cap.isOpened():
            logger.error("Could not open video source '%s'.", self.config.video_source)
            sys.exit(1)

        self._setup_gui()

        while True:
            # Check window visibility status
            try:
                if cv2.getWindowProperty(self.config.ctrl_win_name, cv2.WND_PROP_VISIBLE) < 1 or \
                   cv2.getWindowProperty(self.config.main_win_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

            ret, frame = self.cap.read()
            if not ret:
                # Loop video if end is reached
                if self.cap.get(cv2.CAP_PROP_POS_FRAMES) > 1:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    logger.error("Failed to read video frame or stream is corrupted.")
                    break

            frame = cv2.resize(frame, (900, 600))
            dp = self._sync_trackbars()

            clean_mask = self.detector.process_frame(frame)
            detections = self.analyzer.analyze(frame, clean_mask, dp)
            matched_results = self.tracker.update(detections)

            HUDOverlay.draw(frame, matched_results, self.tracker, self.config)
            cv2.imshow(self.config.main_win_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                logger.info("Shutting down surveillance system...")
                break
            elif key == ord('r'):
                self.tracker.reset_counters()

        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        logger.info("System successfully closed.")


if __name__ == "__main__":
    app = SurveillanceApp(SurveillanceConfig())
    app.run()
