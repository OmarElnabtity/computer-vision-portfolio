"""Luggage-Tag Rectifier: same pipeline as the notebook. Run: python main.py"""

# ===== Setup =====
# Import libraries and set the project folders
import os
import tkinter as tk
from tkinter import filedialog

import cv2
import numpy as np
import matplotlib.pyplot as plt

SAMPLES_DIR = "samples"   # folder the upload window opens in
OUTPUT_DIR = "outputs"    # folder the final images are saved to
FIG_COLS = 3              # number of photos per row in every plot

# ===== Step 1: Upload a batch of photos =====
# Ask for multiple photos, load them and show the originals
FILE_TYPES = [("Images", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG")]  # selectable file types

root = tk.Tk()
root.withdraw()                    # hide the empty main window
root.attributes("-topmost", True)  # keep the file window in front
PATHS = filedialog.askopenfilenames(title="Select luggage tag photos",
                                    initialdir=SAMPLES_DIR, filetypes=FILE_TYPES)
root.destroy()

NAMES = [os.path.basename(p) for p in PATHS]
images = [cv2.imread(p) for p in PATHS]
COLS = min(FIG_COLS, len(images))
ROWS = (len(images) + COLS - 1) // COLS

plt.figure(figsize=(5 * COLS, 5 * ROWS))
for i, img in enumerate(images):
    plt.subplot(ROWS, COLS, i + 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(NAMES[i])
    plt.axis("off")
plt.suptitle("Originals")
plt.tight_layout()
plt.show()

# ===== Step 2: Edge detection =====
# Grayscale -> blur -> Canny edges -> close small gaps in the outline
BLUR_KERNEL = 5    # Gaussian blur size (odd number); higher removes more noise
CANNY_LOW = 50     # lower edge threshold; lower keeps more weak edges
CANNY_HIGH = 150   # upper edge threshold; lower detects more strong edges
CLOSE_KERNEL = 5   # gap-closing size; higher joins bigger breaks

edges = []
for img in images:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (BLUR_KERNEL, BLUR_KERNEL), 0)
    edge = cv2.Canny(blur, CANNY_LOW, CANNY_HIGH)
    kernel = np.ones((CLOSE_KERNEL, CLOSE_KERNEL), np.uint8)
    edges.append(cv2.morphologyEx(edge, cv2.MORPH_CLOSE, kernel))

plt.figure(figsize=(5 * COLS, 5 * ROWS))
for i, img in enumerate(edges):
    plt.subplot(ROWS, COLS, i + 1)
    plt.imshow(img, cmap="gray")
    plt.title(NAMES[i])
    plt.axis("off")
plt.suptitle("Edges")
plt.tight_layout()
plt.show()

# ===== Step 3: Find the four tag corners =====
# Take the largest 4-point contour as the tag and order its corners
EPSILON = 0.02        # polygon simplification (fraction of perimeter)
MIN_AREA = 0.10       # smallest accepted tag, as a fraction of the photo area
MARK_THICKNESS = 8    # thickness of the drawn outline (display only)

corners, marked = [], []
for name, img, edge in zip(NAMES, images, edges):
    contours, _ = cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    quad = None
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        approx = cv2.approxPolyDP(c, EPSILON * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.contourArea(approx) > MIN_AREA * edge.size:
            quad = approx.reshape(4, 2).astype(np.float32)
            break
    assert quad is not None, f"No 4-corner outline in {name}: adjust Step 2 or Step 3"

    # Order: top-left, top-right, bottom-right, bottom-left
    s = quad.sum(axis=1)
    d = np.diff(quad, axis=1).ravel()   # y - x
    pts = np.array([quad[s.argmin()], quad[d.argmin()],
                    quad[s.argmax()], quad[d.argmax()]], dtype=np.float32)
    corners.append(pts)
    marked.append(cv2.polylines(img.copy(), [pts.astype(np.int32)], True,
                                (0, 255, 0), MARK_THICKNESS))

plt.figure(figsize=(5 * COLS, 5 * ROWS))
for i, img in enumerate(marked):
    plt.subplot(ROWS, COLS, i + 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(NAMES[i])
    plt.axis("off")
plt.suptitle("Detected corners")
plt.tight_layout()
plt.show()

# ===== Step 4: Homography rectification =====
# Map the four corners to a flat, front-facing rectangle
ASPECT_RATIO = None   # real tag width / height, or None to estimate from the photo
CROP_MARGIN = 0       # pixels trimmed from each side after warping

rectified = []
for img, pts in zip(images, corners):
    tl, tr, br, bl = pts
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    if ASPECT_RATIO:
        h = int(w / ASPECT_RATIO)
    target = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    H, _ = cv2.findHomography(pts, target)
    warped = cv2.warpPerspective(img, H, (w, h))
    rectified.append(warped[CROP_MARGIN:h - CROP_MARGIN, CROP_MARGIN:w - CROP_MARGIN])

plt.figure(figsize=(5 * COLS, 5 * ROWS))
for i, img in enumerate(rectified):
    plt.subplot(ROWS, COLS, i + 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(NAMES[i])
    plt.axis("off")
plt.suptitle("Rectified")
plt.tight_layout()
plt.show()

# ===== Step 5: White balance (gray world) =====
# Scale each colour channel towards a neutral average
WB_STRENGTH = 0.8   # 0 = no correction, 1 = full gray-world correction

balanced = []
for img in rectified:
    means = img.reshape(-1, 3).mean(axis=0)            # average B, G, R
    gains = 1 + WB_STRENGTH * (means.mean() / means - 1)
    balanced.append(np.clip(img * gains, 0, 255).astype(np.uint8))

plt.figure(figsize=(5 * COLS, 5 * ROWS))
for i, img in enumerate(balanced):
    plt.subplot(ROWS, COLS, i + 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(NAMES[i])
    plt.axis("off")
plt.suptitle("White balanced")
plt.tight_layout()
plt.show()

# ===== Step 6: Local contrast enhancement (CLAHE) =====
# Apply CLAHE to lightness only (LAB), so colours are preserved
CLIP_LIMIT = 2.0   # contrast limit; higher gives stronger contrast and more noise
TILE_GRID = 8      # tiles per side; higher makes the correction more local

clahe = cv2.createCLAHE(clipLimit=CLIP_LIMIT, tileGridSize=(TILE_GRID, TILE_GRID))
enhanced = []
for img in balanced:
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    lab = cv2.merge((clahe.apply(l), a, b))
    enhanced.append(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))

plt.figure(figsize=(5 * COLS, 5 * ROWS))
for i, img in enumerate(enhanced):
    plt.subplot(ROWS, COLS, i + 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(NAMES[i])
    plt.axis("off")
plt.suptitle("CLAHE enhanced")
plt.tight_layout()
plt.show()

# ===== Step 7: Final result and save =====
# Plot the final images and save them to the outputs folder
OUTPUT_SUFFIX = "_rectified.png"   # added to each original file name

plt.figure(figsize=(5 * COLS, 5 * ROWS))
for i, img in enumerate(enhanced):
    plt.subplot(ROWS, COLS, i + 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(NAMES[i])
    plt.axis("off")
plt.suptitle("Final result")
plt.tight_layout()
plt.show()

os.makedirs(OUTPUT_DIR, exist_ok=True)
for name, img in zip(NAMES, enhanced):
    out_path = os.path.join(OUTPUT_DIR, os.path.splitext(name)[0] + OUTPUT_SUFFIX)
    cv2.imwrite(out_path, img)
    print("Saved", out_path)
