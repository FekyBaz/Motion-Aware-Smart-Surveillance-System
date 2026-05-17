# Motion-Aware Smart Surveillance System (Option 2) 🚦👁️

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10.0-green?logo=opencv&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-success.svg)

This repository contains the complete implementation for **Option 2: Motion-Aware Smart Surveillance System**, designed for real-time intelligent traffic and security monitoring.

## 🌟 Key Features & Requirements Met

1. **Robust Motion Detection & Background Subtraction:** Utilizes OpenCV's `MOG2` algorithm (`createBackgroundSubtractorMOG2`) to isolate moving targets and eliminate background noise and static objects. Shadows are automatically filtered and thresholded.
2. **Advanced Morphological Filtering:** Applies consecutive `MORPH_OPEN` and `MORPH_CLOSE` operations with a custom `(5, 5)` structuring element to remove noise speckles and fill gaps within moving targets.
3. **Object Tracking & Bounding Boxes:** Isolates external contours (`RETR_EXTERNAL`) to track individual moving objects with precise bounding rectangles (`x, y, w, h`).
4. **Canny Edge & Hough Transform Analysis:** Extracts regions of interest (ROIs) to perform Canny edge detection, Hough Line transformation (detecting structural vehicle lines), and Hough Circle transformation (detecting wheels).
5. **Rule-Based Object Classification:** Classifies targets dynamically based on contour area, aspect ratio, lines count, and circles count:
   - 🚶 **Person** (Yellow bounding box)
   - 🚲 **Bicycle** (Blue bounding box)
   - 🚗 **Car** (Green bounding box)
   - 🚛 **Truck / Bus** (Red bounding box)
6. **Virtual Tripwire & Counters (Surveillance Overlay):** Implements an adjustable virtual line across the frame (`Y = 350`). As moving objects' centroids cross the line, the system counts and categorizes transitions into **"Entered Scene"** and **"Left Scene"**.
7. **Real-Time Trajectory Memory:** Maintains coordinate histories for tracked objects, rendering vibrant orange motion trails across the video frame.
8. **Real-Time GUI Controls:** Features an interactive `Controls` trackbar window enabling instant adjustments to Canny thresholds, Hough sensitivities, minimum area detection, and virtual line vertical placement.

---

## 📁 Repository Structure

```text
📁 Project/
 ├── 📄 Computer_Vision_Project.ipynb      # Complete Jupyter Notebook implementation
 ├── 📄 Motion_Aware_Surveillance_System.py # Standalone modular Python script
 ├── 📄 Final Projects.pdf                  # Official Project Requirements Document
 ├── 🎬 traffic.mp4                         # Sample surveillance & traffic video (6MB)
 └── 📄 README.md                           # Project Documentation
```

---

## 🚀 How to Run

### Prerequisite
Ensure Python 3.x and OpenCV are installed:
```bash
pip install opencv-python numpy
```

### Running the Standalone Script
Execute the Python script directly from your terminal:
```bash
python Motion_Aware_Surveillance_System.py
```

### Interactive Key Controls
- Press **`q`** to safely quit the surveillance application.
- Press **`r`** to instantly reset surveillance counters to zero.

---

## 🖥️ Surveillance HUD Preview

When executed, the system displays an interactive Heads-Up Display (HUD) showing:
- Active target count
- Real-time entrance/exit tallies
- Bounding boxes labeled with unique Object #IDs, classifications, and shape detection counts (`C: circles, L: lines`).

---
*Developed as part of the Computer Vision Advanced Systems Project.*
