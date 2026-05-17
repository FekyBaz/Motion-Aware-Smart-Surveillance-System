import cv2
import numpy as np
import math
import sys
import os

# Parameters for Option 2: Motion-Aware Smart Surveillance System
params = {
    "canny_low": 50,
    "canny_high": 150,
    "min_area": 1500,
    "max_area": 90000,
    "min_r": 15,
    "max_r": 75,
    "param2": 28,
    "lines_thresh": 50,
    "min_line_len": 35,
    "max_line_gap": 12,
    "line_y": 350
}

# Counters for Surveillance System
entered_count = 0
left_count = 0
active_objects_count = 0

# Dictionary to store tracked objects: {id: {'center': (cx, cy), 'label': str, 'crossed': bool, 'lost_frames': int, 'history': list}}
tracked_objects = {}
next_object_id = 1

def nothing(x): pass

print("Option 2: Motion-Aware Smart Surveillance System")
print("q: Quit | r: Reset Counters")

video_path = "traffic.mp4"
# Check if file exists before trying to open
if not (os.path.exists(str(video_path)) or video_path == 0):
    print(f"\n[ALERT]: Video file '{video_path}' was not found in the current directory.")
    print("-> To test live webcam, change video_path to 0 in the code.")
    print("-> Or copy your surveillance video file into this directory and name it 'traffic.mp4'.\n")
    sys.exit(1)

# Background Subtractor MOG2 for Motion Detection
fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"[ERROR]: Could not open video source '{video_path}'.")
    sys.exit(1)

# Create GUI Windows
main_win_name = "Motion-Aware Smart Surveillance System"
ctrl_win_name = "Controls"

cv2.namedWindow(main_win_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(main_win_name, 900, 600)

cv2.namedWindow(ctrl_win_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(ctrl_win_name, 700, 550)

cv2.createTrackbar("Canny Low", ctrl_win_name, params["canny_low"], 255, nothing)
cv2.createTrackbar("Canny High", ctrl_win_name, params["canny_high"], 255, nothing)
cv2.createTrackbar("Hough dp x10", ctrl_win_name, 12, 30, nothing)
cv2.createTrackbar("Min Radius", ctrl_win_name, params["min_r"], 100, nothing)
cv2.createTrackbar("Max Radius", ctrl_win_name, params["max_r"], 150, nothing)
cv2.createTrackbar("Circle Sensitivity", ctrl_win_name, params["param2"], 80, nothing)
cv2.createTrackbar("Lines Threshold", ctrl_win_name, params["lines_thresh"], 150, nothing)
cv2.createTrackbar("Min Line Length", ctrl_win_name, params["min_line_len"], 150, nothing)
cv2.createTrackbar("Min Area (x100)", ctrl_win_name, 15, 100, nothing)
cv2.createTrackbar("Virtual Line Y", ctrl_win_name, params["line_y"], 580, nothing)

while True:
    # Check if user closed any window via the 'X' button
    try:
        if cv2.getWindowProperty(ctrl_win_name, cv2.WND_PROP_VISIBLE) < 1 or \
           cv2.getWindowProperty(main_win_name, cv2.WND_PROP_VISIBLE) < 1:
            break
    except cv2.error:
        # Window already closed or destroyed
        break

    ret, frame = cap.read()
    if not ret:
        # Loop the video if we successfully read frames previously
        if cap.get(cv2.CAP_PROP_POS_FRAMES) > 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        else:
            print("\n[ERROR]: Failed to read video or file is empty/corrupted.")
            break

    frame = cv2.resize(frame, (900, 600))
    
    # Read Trackbar Values dynamically
    try:
        canny_low = max(1, cv2.getTrackbarPos("Canny Low", ctrl_win_name))
        canny_high = max(2, cv2.getTrackbarPos("Canny High", ctrl_win_name))
        if canny_low >= canny_high: canny_high = canny_low + 1
        
        dp = max(1.0, cv2.getTrackbarPos("Hough dp x10", ctrl_win_name) / 10.0)
        min_r = max(1, cv2.getTrackbarPos("Min Radius", ctrl_win_name))
        max_r = max(2, cv2.getTrackbarPos("Max Radius", ctrl_win_name))
        if min_r >= max_r: max_r = min_r + 1
        
        param2 = max(1, cv2.getTrackbarPos("Circle Sensitivity", ctrl_win_name))
        lines_thresh = max(1, cv2.getTrackbarPos("Lines Threshold", ctrl_win_name))
        min_line_len = max(1, cv2.getTrackbarPos("Min Line Length", ctrl_win_name))
        min_area = max(500, cv2.getTrackbarPos("Min Area (x100)", ctrl_win_name) * 100)
        line_y = max(20, cv2.getTrackbarPos("Virtual Line Y", ctrl_win_name))
    except cv2.error:
        break

    # 1 & 2. Motion Detection & Processing
    fgmask = fgbg.apply(frame)
    # Remove shadows (gray values around 127) by thresholding
    _, thresh = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)
    
    # Morphological Operations to remove noise and fill gaps (Requirement #2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    clean_mask = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel)

    # 3. Object Detection (Contours)
    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    current_detections = []  # list of (x, y, w, h, center, label, color, circles_count, lines_count)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > params["max_area"]:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        roi = frame[y:y+h, x:x+w]
        if roi.size == 0:
            continue

        # 4. Edge Detection (Canny required)
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray_roi, (5, 5), 0)
        edges = cv2.Canny(blurred, canny_low, canny_high)

        # 5. Hough Transform (Circles and Lines)
        circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp, minDist=25,
                                   param1=50, param2=param2, minRadius=min_r, maxRadius=max_r)
        
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, lines_thresh,
                                minLineLength=min_line_len, maxLineGap=params["max_line_gap"])

        circles_count = len(circles[0]) if circles is not None else 0
        lines_count = len(lines) if lines is not None else 0

        # Draw Shapes on ROI
        if circles is not None:
            circles_d = np.uint16(np.around(circles))
            for cx_circ, cy_circ, r_circ in circles_d[0]:
                cv2.circle(roi, (cx_circ, cy_circ), r_circ, (0, 255, 255), 2)

        if lines is not None:
            for line in lines:
                lx1, ly1, lx2, ly2 = line[0]
                cv2.line(roi, (lx1, ly1), (lx2, ly2), (255, 0, 255), 2)

        # 6. Object Classification (Size, Shape, Movement)
        aspect_ratio = w / float(h)
        if area < 12000 and aspect_ratio < 0.9:
            label, color = "Person", (0, 255, 255)
        elif area > 35000 or lines_count >= 10:
            label, color = "Truck/Bus", (0, 80, 255)
        elif circles_count >= 2 and area < 20000:
            label, color = "Bicycle", (255, 0, 0)
        elif lines_count >= 6 or area >= 12000:
            label, color = "Car", (0, 255, 0)
        else:
            label, color = "Moving Target", (200, 200, 200)

        center = (x + w // 2, y + h // 2)
        current_detections.append((x, y, w, h, center, label, color, circles_count, lines_count))

    # 7. Tracking & Line Crossing (Counting)
    updated_object_ids = set()
    active_objects_count = len(current_detections)

    for det in current_detections:
        x, y, w, h, center, label, color, c_cnt, l_cnt = det
        cx, cy = center
        
        # Match with existing tracked objects
        matched_id = None
        min_dist = float('inf')
        for obj_id, obj_data in tracked_objects.items():
            prev_cx, prev_cy = obj_data["center"]
            dist = math.hypot(cx - prev_cx, cy - prev_cy)
            if dist < 80 and dist < min_dist:
                min_dist = dist
                matched_id = obj_id

        if matched_id is not None:
            obj = tracked_objects[matched_id]
            prev_cy = obj["center"][1]
            obj["center"] = center
            obj["label"] = label
            obj["lost_frames"] = 0
            obj["history"].append(center)
            if len(obj["history"]) > 20: obj["history"].pop(0)

            # Virtual Line Crossing Check
            if not obj["crossed"]:
                if prev_cy < line_y <= cy:
                    entered_count += 1
                    obj["crossed"] = True
                elif prev_cy > line_y >= cy:
                    left_count += 1
                    obj["crossed"] = True
            updated_object_ids.add(matched_id)
            curr_id = matched_id
        else:
            # New Object
            curr_id = next_object_id
            tracked_objects[curr_id] = {
                "center": center, "label": label, "crossed": False, "lost_frames": 0, "history": [center]
            }
            updated_object_ids.add(curr_id)
            next_object_id += 1

        # 8. Display on Frame
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
        cv2.putText(frame, f"#{curr_id} {label}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        info = f"C:{c_cnt} L:{l_cnt}"
        cv2.putText(frame, info, (x, y+h+25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Draw Trajectory
        hist = tracked_objects[curr_id]["history"]
        for pt_idx in range(1, len(hist)):
            cv2.line(frame, hist[pt_idx-1], hist[pt_idx], (0, 150, 255), 2)

    # Clean up lost objects
    lost_ids = []
    for obj_id, obj_data in tracked_objects.items():
        if obj_id not in updated_object_ids:
            obj_data["lost_frames"] += 1
            if obj_data["lost_frames"] > 15:
                lost_ids.append(obj_id)
    for id_to_remove in lost_ids:
        del tracked_objects[id_to_remove]

    # Draw Virtual Line on Frame
    cv2.line(frame, (0, line_y), (frame.shape[1], line_y), (0, 0, 255), 3)
    cv2.putText(frame, "VIRTUAL LINE (SURVEILLANCE TRIPWIRE)", (10, line_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # Counters Panel
    panel_h = 160
    panel_w = 340
    cv2.rectangle(frame, (10, 10), (panel_w, panel_h), (20, 20, 20), -1)
    cv2.rectangle(frame, (10, 10), (panel_w, panel_h), (160, 160, 160), 1)
    cv2.putText(frame, "SURVEILLANCE MONITOR", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.line(frame, (20, 52), (panel_w - 20, 52), (160, 160, 160), 1)

    surveillance_counters = [
        (f"Entered Scene: {entered_count}", (0, 255, 0)),
        (f"Left Scene: {left_count}", (0, 165, 255)),
        (f"Active Targets: {active_objects_count}", (255, 255, 0))
    ]

    for i, (text, col) in enumerate(surveillance_counters):
        cv2.putText(frame, text, (20, 85 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)

    cv2.imshow(main_win_name, frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        entered_count = left_count = 0
        tracked_objects.clear()
        print("Surveillance Counters Reset!")

cap.release()
cv2.destroyAllWindows()
