"""
Ring-Road Lane & Vehicle-Edge Detector, command-line version of the notebook.
Same pipeline, written top to bottom. Use the notebook to tune and see every step.

Usage:
    python main.py --video samples/your_clip.mp4
    python main.py --video samples/your_clip.mp4 --max-frames 150   # quick test run
"""
import argparse
import os

import cv2
import numpy as np

parser = argparse.ArgumentParser(description="Detect lanes in a dashcam clip.")
parser.add_argument("--video", required=True, help="path to ONE dashcam clip")
parser.add_argument("--output", default="outputs", help="folder for the result video")
parser.add_argument("--max-frames", type=int, default=None, help="only process this many frames")
args = parser.parse_args()

# settings you may want to adjust (same as the notebook)
PROCESS_WIDTH = 960
BLUR_KERNEL = 5
CANNY_LOW, CANNY_HIGH = 50, 150
ROI_TOP_Y, ROI_BOTTOM_Y = 0.60, 0.95
ROI_TOP_LEFT_X, ROI_TOP_RIGHT_X = 0.45, 0.55
ROI_BOTTOM_LEFT_X, ROI_BOTTOM_RIGHT_X = 0.10, 0.90
HOUGH_THRESHOLD, HOUGH_MIN_LENGTH, HOUGH_MAX_GAP = 40, 30, 120
MIN_SLOPE, MAX_SLOPE = 0.4, 3.0
SMOOTHING_ALPHA = 0.2
MAX_MISSED_FRAMES = 15
LANE_WIDTH_M = 3.5
WARNING_OFFSET_M = 0.6
MAX_FRAMES = args.max_frames

# ---- open the video ----------------------------------------------------------
cap = cv2.VideoCapture(args.video)
if not cap.isOpened():
    raise SystemExit(f"Couldn't open '{args.video}'. Is it a valid video file?")
fps = cap.get(cv2.CAP_PROP_FPS) or 30
orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
proc_w = PROCESS_WIDTH
proc_h = int(orig_h * proc_w / orig_w)

# ---- trapezoidal ROI mask (built once, reused for every frame) -----------------
y_top = int(proc_h * ROI_TOP_Y)
y_bottom = int(proc_h * ROI_BOTTOM_Y)
roi_polygon = np.array([[int(proc_w * ROI_BOTTOM_LEFT_X), y_bottom],
                        [int(proc_w * ROI_TOP_LEFT_X), y_top],
                        [int(proc_w * ROI_TOP_RIGHT_X), y_top],
                        [int(proc_w * ROI_BOTTOM_RIGHT_X), y_bottom]], dtype=np.int32)
roi_mask = np.zeros((proc_h, proc_w), dtype=np.uint8)
cv2.fillPoly(roi_mask, [roi_polygon], 255)

# ---- process every frame -----------------------------------------------------------
os.makedirs(args.output, exist_ok=True)
stem = os.path.splitext(os.path.basename(args.video))[0]
OUTPUT_PATH = os.path.join(args.output, f"{stem}_lanes.mp4")

# open the video again from the first frame and prepare the output video writer
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
writer = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"), fps, (proc_w, proc_h))

# the smoother's "memory": last smoothed lane lines as [x at bottom, x at top]
smooth_left = None
smooth_right = None
missed_left = 0     # frames in a row where the left lane wasn't found
missed_right = 0

# one entry per frame, used for the report at the end
raw_left_x, raw_right_x = [], []
smooth_left_x, smooth_right_x = [], []
offsets_m = []
warning_frames = 0
frame_no = 0

while True:
    ok, frame = cap.read()
    if not ok or (MAX_FRAMES is not None and frame_no >= MAX_FRAMES):
        break
    frame = cv2.resize(frame, (proc_w, proc_h))

    # steps 3-5: grayscale + blur -> Canny -> keep only the edges inside the trapezoid
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (BLUR_KERNEL, BLUR_KERNEL), 0)
    edges = cv2.Canny(blur, CANNY_LOW, CANNY_HIGH)
    edges = cv2.bitwise_and(edges, roi_mask)

    # step 6: straight line segments with probabilistic Hough
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, HOUGH_THRESHOLD,
                            minLineLength=HOUGH_MIN_LENGTH, maxLineGap=HOUGH_MAX_GAP)

    # steps 7-8: split by slope, then average each side into ONE line (this frame only)
    new_left = None
    new_right = None
    if lines is not None:
        segs = lines.reshape(-1, 4).astype("float64")
        dx = segs[:, 2] - segs[:, 0]
        dy = segs[:, 3] - segs[:, 1]
        slopes = dy / (dx + 1e-6)
        lengths = np.hypot(dx, dy)
        intercepts = segs[:, 1] - slopes * segs[:, 0]
        left_sel = (slopes < -MIN_SLOPE) & (slopes > -MAX_SLOPE)
        right_sel = (slopes > MIN_SLOPE) & (slopes < MAX_SLOPE)
        if left_sel.any():
            m = np.average(slopes[left_sel], weights=lengths[left_sel])
            b = np.average(intercepts[left_sel], weights=lengths[left_sel])
            new_left = np.array([(y_bottom - b) / m, (y_top - b) / m])
        if right_sel.any():
            m = np.average(slopes[right_sel], weights=lengths[right_sel])
            b = np.average(intercepts[right_sel], weights=lengths[right_sel])
            new_right = np.array([(y_bottom - b) / m, (y_top - b) / m])

    # step 9: temporal smoothing (exponential moving average).
    # New measurement gets weight ALPHA, the old smoothed line keeps the rest.
    # If a lane disappears for a moment we just hold the old line, and only
    # drop it after MAX_MISSED_FRAMES frames without a detection.
    if new_left is not None:
        smooth_left = new_left if smooth_left is None else \
            SMOOTHING_ALPHA * new_left + (1 - SMOOTHING_ALPHA) * smooth_left
        missed_left = 0
    else:
        missed_left += 1
        if missed_left > MAX_MISSED_FRAMES:
            smooth_left = None
    if new_right is not None:
        smooth_right = new_right if smooth_right is None else \
            SMOOTHING_ALPHA * new_right + (1 - SMOOTHING_ALPHA) * smooth_right
        missed_right = 0
    else:
        missed_right += 1
        if missed_right > MAX_MISSED_FRAMES:
            smooth_right = None

    # draw the smoothed lanes on the frame
    result = frame.copy()
    offset_m = None
    if smooth_left is not None and smooth_right is not None:
        # translucent green fill between the two lanes
        lane_area = np.array([[smooth_left[0], y_bottom], [smooth_left[1], y_top],
                              [smooth_right[1], y_top], [smooth_right[0], y_bottom]],
                             dtype=np.int32)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [lane_area], (0, 255, 0))
        result = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
    if smooth_left is not None:
        cv2.line(result, (int(smooth_left[0]), y_bottom), (int(smooth_left[1]), y_top), (0, 255, 0), 5)
    if smooth_right is not None:
        cv2.line(result, (int(smooth_right[0]), y_bottom), (int(smooth_right[1]), y_top), (0, 255, 0), 5)

    # lane-departure check (stretch goal): how far is the car from the lane center?
    # We assume the camera sits in the middle of the car, so the car center is the
    # middle of the image. Lane width in pixels at the bottom row = LANE_WIDTH_M meters.
    if smooth_left is not None and smooth_right is not None:
        lane_width_px = smooth_right[0] - smooth_left[0]
        if lane_width_px > 0:
            lane_center_px = (smooth_left[0] + smooth_right[0]) / 2
            offset_m = (proc_w / 2 - lane_center_px) / lane_width_px * LANE_WIDTH_M  # + = right of center
            cv2.putText(result, f"Offset: {offset_m:+.2f} m", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            if abs(offset_m) > WARNING_OFFSET_M:
                cv2.putText(result, "LANE DEPARTURE WARNING", (20, 85),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                warning_frames += 1

    writer.write(result)

    # remember this frame's numbers (NaN = nothing there)
    raw_left_x.append(new_left[0] if new_left is not None else np.nan)
    raw_right_x.append(new_right[0] if new_right is not None else np.nan)
    smooth_left_x.append(smooth_left[0] if smooth_left is not None else np.nan)
    smooth_right_x.append(smooth_right[0] if smooth_right is not None else np.nan)
    offsets_m.append(offset_m if offset_m is not None else np.nan)
    frame_no += 1

cap.release()
writer.release()

raw_left_x, raw_right_x = np.array(raw_left_x), np.array(raw_right_x)
smooth_left_x, smooth_right_x = np.array(smooth_left_x), np.array(smooth_right_x)
offsets_m = np.array(offsets_m)

# the robustness number: how often did the detector find BOTH lanes by itself?
detection_rate = 100 * np.mean(~np.isnan(raw_left_x) & ~np.isnan(raw_right_x))
print(f"Processed {frame_no} frames -> {OUTPUT_PATH}")
print(f"Both lanes detected in {detection_rate:.1f}% of frames")
print(f"Lane-departure warnings in {warning_frames} frames "
      f"({100 * warning_frames / max(frame_no, 1):.1f}%)")
