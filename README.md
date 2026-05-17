# Motion-Aware Smart Surveillance System 🚦👁️

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?logo=numpy&logoColor=white)
![Architecture](https://img.shields.io/badge/Architecture-OOP%20%7C%20Modular-purple)
![Status](https://img.shields.io/badge/Status-Production_Ready-success.svg)

An advanced, real-time intelligent traffic and security monitoring surveillance system developed using Python, OpenCV, and NumPy. Structured with clean, modular Object-Oriented Programming (OOP) principles and robust tracking algorithms.

---

## 🌟 Key Features & Architecture

```mermaid
graph TD
    A[Video Stream / Camera Input] --> B[MotionDetector]
    B -->|MOG2 Background Subtraction & Morphology| C[Clean Foreground Mask]
    C --> D[ObjectAnalyzer]
    D -->|Canny, Hough Lines & Circles, Dimension Analysis| E[Detection Results]
    E --> F[SurveillanceTracker]
    F -->|Centroid Tracking & Virtual Tripwire Check| G[HUD Overlay Dashboard]
```

1. **Object-Oriented Architecture:** Designed cleanly into modular components (`SurveillanceConfig`, `MotionDetector`, `ObjectAnalyzer`, `SurveillanceTracker`, `HUDOverlay`, and `SurveillanceApp`) for ultimate maintainability and extensibility.
2. **Robust Background Subtraction & Motion Detection:** Utilizes OpenCV's `MOG2` algorithm (`createBackgroundSubtractorMOG2`) to isolate moving targets, eliminate static background noise, and dynamically filter shadows.
3. **Advanced Morphological Filtering:** Applies consecutive morphological Opening and Closing operations with a custom rectangular structuring element to clean up noise speckles and bridge interior object gaps.
4. **Canny Edge & Multi-Hough Analysis:** Extracts localized Regions of Interest (ROIs) to perform Canny edge detection, Hough Line transformation (detecting structural vehicle lines), and Hough Circle transformation (detecting wheels).
5. **Rule-Based Dynamic Classification:** Accurately classifies detected targets based on contour area dimensions, bounding box aspect ratio, line counts, and circle counts:
   - 🚶 **Person** (Yellow bounding box)
   - 🚲 **Bicycle** (Blue bounding box)
   - 🚗 **Car** (Green bounding box)
   - 🚛 **Truck / Bus** (Red bounding box)
   - 🎯 **Moving Target** (Default Gray bounding box)
6. **Virtual Tripwire & Counters (Surveillance Overlay):** Configures an adjustable virtual tripwire line across the scene (`Y = 350`). As moving object centroids cross the threshold, the tracking module increments and categorizes events into **"Entered Scene"** and **"Left Scene"**.
7. **Real-Time Trajectory Memory:** Maintains precise spatial coordinate histories for tracked targets, rendering vibrant orange motion trail trajectories across the video frame.
8. **Real-Time GUI Controls & Dashboard:** Features an interactive `Controls` trackbar window enabling instant adjustments to Canny thresholds, Hough sensitivities, minimum area thresholds, and virtual tripwire vertical placement.

---

## 📁 Repository Structure

```text
📁 Project/
 ├── 📄 Computer_Vision_Project.ipynb      # Complete Jupyter Notebook implementation & testing environment
 ├── 📄 Motion_Aware_Surveillance_System.py # Standalone modular Object-Oriented Python script
 ├── 📄 requirements.txt                    # Project dependency manifest
 ├── 📄 Final Projects.pdf                  # Official Project Requirements Document
 ├── 🎬 traffic.mp4                         # Sample surveillance & traffic video asset
 └── 📄 README.md                           # Project Documentation
```

---

## 🚀 Installation & Usage

### 1. Prerequisite Setup
We highly recommend setting up an isolated virtual environment:

```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On Linux / macOS:
source venv/bin/activate
```

### 2. Install Dependencies
Install all required libraries via the provided dependency manifest:

```bash
pip install -r requirements.txt
```

### 3. Run the Surveillance System
Execute the standalone modular Python application directly from your terminal:

```bash
python Motion_Aware_Surveillance_System.py
```

### 4. Interactive Key Controls
- Press **`q`** to safely shutdown the surveillance application.
- Press **`r`** to instantly reset all active tracking registries and surveillance counters to zero.

---

## 🖥️ Surveillance HUD Dashboard Preview

When launched, the system presents an interactive Heads-Up Display (HUD) rendering:
- Active target count
- Real-time entrance and exit tallies
- Bounding boxes labeled with unique Object IDs `#`, real-time classifications, and structural shape detection metrics (`C: circles, L: lines`).

---

*Developed with clean code and robust engineering standards.*
