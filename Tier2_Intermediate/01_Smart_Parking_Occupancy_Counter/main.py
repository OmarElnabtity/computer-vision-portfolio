"""Smart Parking Occupancy Counter. Run: python main.py (close each plot window to continue)."""


# ## Step 0: Setup
# Run from the project folder, in a local Jupyter (file dialogs and mouse clicks need a desktop).
# Step 0: imports and folders
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

import cv2
import numpy as np
import matplotlib.pyplot as plt

SAMPLES_DIR = Path("samples")   # folder the upload dialog opens in
OUTPUT_DIR = Path("outputs")    # calibration, bay ROIs and results are saved here
PLOT_COLUMNS = 3                # photos per row in every plot
OUTPUT_DIR.mkdir(exist_ok=True)


# ## Step 1: One-time camera calibration
# Upload 10-20 chessboard photos taken with the parking camera at the same resolution as the parking photos. After the first run, set RUN_CALIBRATION = False.
# Refining
# - No corners drawn: check CHESSBOARD_SIZE (inner corners, not squares).
# - Error above about 1 px: remove blurry photos and add more tilted views.
# - Borders look warped after undistortion: add photos with the board near the image edges.
# Step 1: camera calibration
RUN_CALIBRATION = True          # True: calibrate and save. False: load the saved calibration
CHESSBOARD_SIZE = (9, 6)        # inner corners (columns, rows) of the printed chessboard
SQUARE_SIZE = 25.0              # side of one square in mm
CALIBRATION_FILE = OUTPUT_DIR / "calibration.npz"

if RUN_CALIBRATION:
    # Upload the chessboard photos (multi-select)
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    calib_paths = filedialog.askopenfilenames(title="Select CHESSBOARD photos", initialdir=SAMPLES_DIR)
    root.destroy()

    # Real-world coordinates of the chessboard corners (flat board, z = 0)
    board = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
    board[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2) * SQUARE_SIZE

    object_points, image_points, previews = [], [], []
    for path in calib_paths:
        image = cv2.imread(path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE)
        if found:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            object_points.append(board)
            image_points.append(corners)
        cv2.drawChessboardCorners(image, CHESSBOARD_SIZE, corners, found)
        previews.append(image)

    # Plot detected corners for every photo
    rows = int(np.ceil(len(previews) / PLOT_COLUMNS))
    fig, axes = plt.subplots(rows, PLOT_COLUMNS, figsize=(15, 4 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, path in zip(axes.flat, previews, calib_paths):
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(Path(path).name)
    plt.tight_layout()
    plt.show()

    error, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
        object_points, image_points, gray.shape[::-1], None, None)
    np.savez(CALIBRATION_FILE, camera_matrix=camera_matrix, dist_coeffs=dist_coeffs, error=error)

calibration = np.load(CALIBRATION_FILE)
camera_matrix = calibration["camera_matrix"]
dist_coeffs = calibration["dist_coeffs"]
print(f"RMS reprojection error: {float(calibration['error']):.3f} px")


# ## Step 2: Upload parking photos and undistort
# Select all photos at once. They must come from one fixed camera. They are processed in filename order, so name them by time (001.jpg, 002.jpg, ...).
# Refining
# - Straight lines still curved: redo Step 1.
# - Bays do not line up between photos: the camera moved, so use only photos from one position.
# Step 2: batch upload and undistortion
FILE_TYPES = [("Images", "*.jpg *.jpeg *.png *.bmp")]   # accepted photo formats

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
photo_paths = sorted(filedialog.askopenfilenames(
    title="Select PARKING photos", initialdir=SAMPLES_DIR, filetypes=FILE_TYPES))
root.destroy()

photos = [cv2.undistort(cv2.imread(p), camera_matrix, dist_coeffs) for p in photo_paths]
names = [Path(p).name for p in photo_paths]

rows = int(np.ceil(len(photos) / PLOT_COLUMNS))
fig, axes = plt.subplots(rows, PLOT_COLUMNS, figsize=(15, 4 * rows), squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for ax, image, name in zip(axes.flat, photos, names):
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.set_title(name)
plt.tight_layout()
plt.show()


# ## Step 3: One-time bay ROI definition
# Click the 4 corners of each bay, going around it. Right-click removes the last point. After the first run, set RUN_ROI_SELECTION = False.
# Refining
# - Painted lines counted as edges: click slightly inside the lines.
# - Neighbouring cars leak into a bay: make that bay's shape smaller.
# - Wrong number of bays: change NUMBER_OF_BAYS.
# Step 3: bay ROI definition
RUN_ROI_SELECTION = True        # True: click the bays and save. False: load the saved bays
NUMBER_OF_BAYS = 6              # how many bays to mark
REFERENCE_PHOTO = 0             # index of the photo used for clicking
BAYS_FILE = OUTPUT_DIR / "bays.npy"

if RUN_ROI_SELECTION:
    plt.figure(figsize=(14, 9))
    plt.imshow(cv2.cvtColor(photos[REFERENCE_PHOTO], cv2.COLOR_BGR2RGB))
    bays = []
    for i in range(NUMBER_OF_BAYS):
        plt.title(f"Click the 4 corners of bay {i + 1}")
        points = plt.ginput(4, timeout=0)
        bays.append(points)
        outline = np.array(points + [points[0]])
        plt.plot(outline[:, 0], outline[:, 1], "y-")
    plt.close()
    np.save(BAYS_FILE, np.array(bays, dtype=np.int32))

bays = np.load(BAYS_FILE)

# Plot the saved bays with their numbers
preview = photos[REFERENCE_PHOTO].copy()
for i, bay in enumerate(bays):
    cv2.polylines(preview, [bay], True, (0, 255, 255), 2)
    cv2.putText(preview, str(i + 1), tuple(map(int, bay.mean(axis=0))),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
plt.figure(figsize=(12, 8))
plt.imshow(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()


# ## Step 4: Edge density per bay
# A parked car produces many more edges than empty pavement.
# Refining
# - Empty bays show many edges (texture, shadows): increase BLUR_KERNEL or raise both Canny thresholds.
# - Cars show few edges (dark cars, night): lower CANNY_LOW and CANNY_HIGH.
# Step 4: edge detection and edge density inside each bay
BLUR_KERNEL = 5                 # odd number; larger removes more pavement noise
CANNY_LOW = 50                  # lower Canny threshold; lower keeps more weak edges
CANNY_HIGH = 150                # upper Canny threshold; lower finds more strong edges

edge_maps = []
for image in photos:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (BLUR_KERNEL, BLUR_KERNEL), 0)
    edge_maps.append(cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH))

# densities[photo, bay] = fraction of the bay's pixels that are edges
densities = np.zeros((len(photos), len(bays)))
for p, edges in enumerate(edge_maps):
    for b, bay in enumerate(bays):
        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, [bay], 255)
        densities[p, b] = np.count_nonzero(edges[mask == 255]) / np.count_nonzero(mask)

rows = int(np.ceil(len(photos) / PLOT_COLUMNS))
fig, axes = plt.subplots(rows, PLOT_COLUMNS, figsize=(15, 4 * rows), squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for ax, edges, name in zip(axes.flat, edge_maps, names):
    view = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    cv2.polylines(view, list(bays), True, (255, 255, 0), 2)
    ax.imshow(view)
    ax.set_title(name)
plt.tight_layout()
plt.show()


# ## Step 5: Per-bay occupancy classification
# A bay is occupied when its density is above the threshold (red line).
# Refining
# - Empty bays marked occupied: increase DENSITY_THRESHOLD.
# - Cars marked free: decrease DENSITY_THRESHOLD.
# - Best value: between the tallest empty bar and the shortest occupied bar.
# Step 5: classify each bay in each photo
DENSITY_THRESHOLD = 0.08        # edge fraction above which a bay is occupied

raw_status = densities > DENSITY_THRESHOLD

bay_numbers = np.arange(1, len(bays) + 1)
rows = int(np.ceil(len(photos) / PLOT_COLUMNS))
fig, axes = plt.subplots(rows, PLOT_COLUMNS, figsize=(15, 3.5 * rows), squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for p, ax in enumerate(axes.flat[:len(photos)]):
    ax.axis("on")
    ax.bar(bay_numbers, densities[p], color=np.where(raw_status[p], "red", "green"))
    ax.axhline(DENSITY_THRESHOLD, color="red", linestyle="--")
    ax.set_title(names[p])
    ax.set_xlabel("bay")
    ax.set_ylabel("edge density")
    ax.set_xticks(bay_numbers)
plt.tight_layout()
plt.show()


# ## Step 6: Temporal smoothing
# Each bay takes the majority vote of the current and previous photos. A tie counts as free.
# Refining
# - Status flickers (people or shadows passing): increase WINDOW_SIZE.
# - Status reacts too late to cars arriving or leaving: decrease WINDOW_SIZE.
# - Photos are not a time sequence: set WINDOW_SIZE = 1 (no smoothing).
# Step 6: majority vote over a sliding window of photos
WINDOW_SIZE = 3                 # number of photos that vote (current + previous)

status = np.array([raw_status[max(0, p - WINDOW_SIZE + 1):p + 1].mean(axis=0) > 0.5
                   for p in range(len(photos))])

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, data, title in zip(axes, [raw_status, status], ["Before smoothing", "After smoothing"]):
    ax.imshow(data, cmap="RdYlGn_r", vmin=0, vmax=1, aspect="auto")
    ax.set_title(title + " (red = occupied)")
    ax.set_xlabel("bay")
    ax.set_xticks(range(len(bays)), range(1, len(bays) + 1))
    ax.set_yticks(range(len(photos)), names)
plt.tight_layout()
plt.show()


# ## Step 7: Plot and save the results
# Each photo is annotated, shown and saved to outputs/.
# Refining
# - Labels too small or large: change FONT_SCALE.
# - Outlines hard to see: increase LINE_THICKNESS.
# Step 7: draw the final status, plot and save
FONT_SCALE = 1.0                # size of the text on the result
LINE_THICKNESS = 3              # thickness of bay outlines and text

for p, image in enumerate(photos):
    result = image.copy()
    for b, bay in enumerate(bays):
        color = (0, 0, 255) if status[p, b] else (0, 255, 0)   # BGR: red / green
        cv2.polylines(result, [bay], True, color, LINE_THICKNESS)
        cv2.putText(result, str(b + 1), tuple(map(int, bay.mean(axis=0))),
                    cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, color, LINE_THICKNESS)

    occupied = int(status[p].sum())
    summary = f"Occupied: {occupied}/{len(bays)}  Free: {len(bays) - occupied}"
    cv2.putText(result, summary, (20, int(40 * FONT_SCALE)),
                cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (0, 255, 255), LINE_THICKNESS)

    cv2.imwrite(str(OUTPUT_DIR / f"result_{Path(names[p]).stem}.png"), result)
    plt.figure(figsize=(12, 8))
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title(f"{names[p]}: {summary}")
    plt.axis("off")
    plt.show()
