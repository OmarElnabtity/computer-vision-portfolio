# %% Setup
# Imports used by every step.
import itertools
import os
import tkinter as tk
from tkinter import filedialog

import cv2
import matplotlib.pyplot as plt
import numpy as np

# %% Step 1: Upload photos
# Open a file dialog, load every selected photo and resize all to one width.
WORK_WIDTH = 1280      # processing width in pixels; all pixel settings below depend on it
FIG_WIDTH = 10         # width of the plots in inches

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
paths = filedialog.askopenfilenames(title="Select court photos",
                                    filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
root.destroy()

names, images = [], []
for path in paths:
    img = cv2.imread(path)
    scale = WORK_WIDTH / img.shape[1]
    images.append(cv2.resize(img, None, fx=scale, fy=scale))
    names.append(os.path.splitext(os.path.basename(path))[0])

fig, axes = plt.subplots(len(images), 1, figsize=(FIG_WIDTH, 6 * len(images)), squeeze=False)
for ax, name, img in zip(axes[:, 0], names, images):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title(name)
    ax.axis("off")
plt.tight_layout()
plt.show()

# %% Step 2: Color segmentation
# Keep bright, low-saturation (white) pixels in HSV space.
WHITE_V_MIN = 170      # minimum brightness of a line pixel (0-255)
WHITE_S_MAX = 70       # maximum saturation of a line pixel (0-255)
FIG_WIDTH = 10         # width of the plots in inches

color_masks = []
for img in images:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    color_masks.append(cv2.inRange(hsv, (0, 0, WHITE_V_MIN), (180, WHITE_S_MAX, 255)))

fig, axes = plt.subplots(len(images), 1, figsize=(FIG_WIDTH, 6 * len(images)), squeeze=False)
for ax, name, mask in zip(axes[:, 0], names, color_masks):
    ax.imshow(mask, cmap="gray")
    ax.set_title(f"{name}: white mask")
    ax.axis("off")
plt.tight_layout()
plt.show()

# %% Step 3: Edge-based segmentation
# Keep only white pixels that lie close to a Canny edge (drops large flat white areas).
BLUR_SIZE = 5          # Gaussian blur kernel (odd number); removes noise before Canny
CANNY_LOW = 50         # lower Canny threshold
CANNY_HIGH = 150       # upper Canny threshold
EDGE_DILATE = 7        # how far (pixels) around an edge white pixels are kept
FIG_WIDTH = 14         # width of the plots in inches

edge_maps, line_masks = [], []
for img, color_mask in zip(images, color_masks):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (BLUR_SIZE, BLUR_SIZE), 0)
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
    near_edges = cv2.dilate(edges, np.ones((EDGE_DILATE, EDGE_DILATE), np.uint8))
    edge_maps.append(edges)
    line_masks.append(cv2.bitwise_and(color_mask, near_edges))

fig, axes = plt.subplots(len(images), 2, figsize=(FIG_WIDTH, 4.5 * len(images)), squeeze=False)
for row, name, edges, mask in zip(axes, names, edge_maps, line_masks):
    row[0].imshow(edges, cmap="gray")
    row[0].set_title(f"{name}: Canny edges")
    row[1].imshow(mask, cmap="gray")
    row[1].set_title(f"{name}: line mask (color + edge)")
    row[0].axis("off")
    row[1].axis("off")
plt.tight_layout()
plt.show()

# %% Step 4: Hough line detection
# Probabilistic Hough transform on the line mask.
HOUGH_THRESHOLD = 80   # minimum votes to accept a line
MIN_LINE_LENGTH = 80   # shortest accepted segment (pixels)
MAX_LINE_GAP = 20      # largest gap bridged inside one segment (pixels)
FIG_WIDTH = 10         # width of the plots in inches

segments = []
for mask in line_masks:
    found = cv2.HoughLinesP(mask, 1, np.pi / 180, HOUGH_THRESHOLD,
                            minLineLength=MIN_LINE_LENGTH, maxLineGap=MAX_LINE_GAP)
    segments.append(found.reshape(-1, 4))

fig, axes = plt.subplots(len(images), 1, figsize=(FIG_WIDTH, 6 * len(images)), squeeze=False)
for ax, name, img, segs in zip(axes[:, 0], names, images, segments):
    canvas = img.copy()
    for x1, y1, x2, y2 in segs:
        cv2.line(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
    ax.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    ax.set_title(f"{name}: {len(segs)} Hough segments")
    ax.axis("off")
plt.tight_layout()
plt.show()

# %% Step 5: Group and merge segments
# Split segments into across-court and along-court lines, then merge duplicates.
H_ANGLE_MAX = 25       # segments within this many degrees of flat are "horizontal"
MERGE_DIST = 20        # segments closer than this (pixels) are one line
MERGE_ANGLE = 6        # segments within this angle (degrees) can be one line
MAX_LINES = 8          # longest lines kept per group
FIG_WIDTH = 10         # width of the plots in inches

all_lines = []         # per image: {"h": [...], "v": [...]}, lines as (a, b, c)
for img, segs in zip(images, segments):
    height, width = img.shape[:2]
    clusters = {"h": [], "v": []}
    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])

    for i in np.argsort(-lengths):
        x1, y1, x2, y2 = segs[i].astype(float)
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        group = "h" if min(angle, 180 - angle) < H_ANGLE_MAX else "v"
        # Position where the line crosses the middle of the image
        if group == "h":
            pos = y1 + (y2 - y1) * (width / 2 - x1) / (x2 - x1)
        else:
            pos = x1 + (x2 - x1) * (height / 2 - y1) / (y2 - y1)

        for c in clusters[group]:
            diff = abs(angle - c["angle"])
            if abs(pos - c["pos"]) < MERGE_DIST and min(diff, 180 - diff) < MERGE_ANGLE:
                c["points"] += [(x1, y1), (x2, y2)]
                c["length"] += lengths[i]
                break
        else:
            clusters[group].append({"pos": pos, "angle": angle, "length": lengths[i],
                                    "points": [(x1, y1), (x2, y2)]})

    merged = {}
    for group in ("h", "v"):
        longest = sorted(clusters[group], key=lambda c: -c["length"])[:MAX_LINES]
        merged[group] = []
        # Sorted top-to-bottom (h) and left-to-right (v)
        for c in sorted(longest, key=lambda c: c["pos"]):
            pts = np.array(c["points"], np.float32)
            vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
            merged[group].append(np.cross([x0, y0, 1], [x0 + 100 * vx, y0 + 100 * vy, 1]))
    all_lines.append(merged)

fig, axes = plt.subplots(len(images), 1, figsize=(FIG_WIDTH, 6 * len(images)), squeeze=False)
for ax, name, img, lines in zip(axes[:, 0], names, images, all_lines):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    for group, color in (("h", "red"), ("v", "cyan")):
        for a, b, c in lines[group]:
            ax.axline((-a * c / (a * a + b * b), -b * c / (a * a + b * b)),
                      slope=-a / b if b != 0 else np.inf, color=color, linewidth=1)
    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], 0)
    ax.set_title(f"{name}: {len(lines['h'])} horizontal (red), {len(lines['v'])} vertical (cyan)")
    ax.axis("off")
plt.tight_layout()
plt.show()

# %% Step 6: Court template
# Tennis court in meters (ITF dimensions). Origin is the far-left doubles corner.
TEMPLATE_Y = [0.0, 5.485, 18.285, 23.77]          # baselines and service lines
TEMPLATE_X = [0.0, 1.372, 5.485, 9.598, 10.97]    # sidelines and center service line
TEMPLATE_SEGMENTS = [                             # painted lines: (x1, y1, x2, y2)
    (0, 0, 10.97, 0), (0, 23.77, 10.97, 23.77),
    (1.372, 5.485, 9.598, 5.485), (1.372, 18.285, 9.598, 18.285),
    (0, 0, 0, 23.77), (10.97, 0, 10.97, 23.77),
    (1.372, 0, 1.372, 23.77), (9.598, 0, 9.598, 23.77),
    (5.485, 5.485, 5.485, 18.285),
]
FIG_HEIGHT = 8         # height of the plot in inches

plt.figure(figsize=(FIG_HEIGHT / 2, FIG_HEIGHT))
for x1, y1, x2, y2 in TEMPLATE_SEGMENTS:
    plt.plot([x1, x2], [y1, y2], "k")
plt.gca().invert_yaxis()
plt.axis("equal")
plt.title("Court template (meters)")
plt.show()

# %% Step 7: Match detected lines to the template
# Try every pair of horizontal and vertical lines against every template pair.
# The best match puts the most template line length on top of line-mask pixels.
MATCH_DILATE = 7       # tolerance (pixels) between a projected line and the mask
MISS_PENALTY = 0.5     # cost of template length that falls off the mask
MIN_COURT_AREA = 0.15  # smallest court accepted, as a fraction of the image area
SAMPLES = 60           # points checked along each template line
FIG_WIDTH = 10         # width of the plots in inches

t = np.linspace(0, 1, SAMPLES)[:, None]
samples = np.array([np.array([x1, y1]) * (1 - t) + np.array([x2, y2]) * t
                    for x1, y1, x2, y2 in TEMPLATE_SEGMENTS])
samples = np.dstack([samples, np.ones(samples.shape[:2])])
court = np.array([[0, 0, 1], [10.97, 0, 1], [10.97, 23.77, 1], [0, 23.77, 1]])

matches = []           # per image: (image corners, template corners in meters)
for name, img, mask, lines in zip(names, images, line_masks, all_lines):
    height, width = img.shape[:2]
    wide = cv2.dilate(mask, np.ones((MATCH_DILATE, MATCH_DILATE), np.uint8)) > 0
    best_score, best_match, best_coverage = -np.inf, None, 0

    for (top, bottom), (left, right) in itertools.product(
            itertools.combinations(lines["h"], 2), itertools.combinations(lines["v"], 2)):
        points = np.array([np.cross(top, left), np.cross(top, right),
                           np.cross(bottom, right), np.cross(bottom, left)])
        image_pts = np.float32(points[:, :2] / points[:, 2:])

        for (ty1, ty2), (tx1, tx2) in itertools.product(
                itertools.combinations(TEMPLATE_Y, 2), itertools.combinations(TEMPLATE_X, 2)):
            court_pts = np.float32([[tx1, ty1], [tx2, ty1], [tx2, ty2], [tx1, ty2]])
            H = cv2.getPerspectiveTransform(court_pts, image_pts)

            # Reject impossible views: behind the camera, twisted or too small
            corners = court @ H.T
            if np.any(corners[:, 2] <= 0):
                continue
            outline = np.float32(corners[:, :2] / corners[:, 2:])
            if not cv2.isContourConvex(outline) or cv2.contourArea(outline) < MIN_COURT_AREA * width * height:
                continue

            proj = samples @ H.T
            if np.any(proj[..., 2] <= 0):
                continue
            xy = proj[..., :2] / proj[..., 2:]
            step = np.linalg.norm(np.diff(xy, axis=1), axis=2)
            mid = (xy[:, 1:] + xy[:, :-1]) / 2
            inside = ((mid >= 0) & (mid < [width, height])).all(axis=2)
            px = np.clip(mid, 0, [width - 1, height - 1]).astype(int)
            hit = wide[px[..., 1], px[..., 0]]
            on = step[inside & hit].sum()
            off = step[inside & ~hit].sum()
            score = on - MISS_PENALTY * off

            if score > best_score:
                best_score, best_match = score, (image_pts, court_pts)
                best_coverage = 100 * on / (on + off)

    matches.append(best_match)
    print(f"{name}: template line coverage {best_coverage:.1f}%")

fig, axes = plt.subplots(len(images), 1, figsize=(FIG_WIDTH, 6 * len(images)), squeeze=False)
for ax, name, img, (image_pts, court_pts) in zip(axes[:, 0], names, images, matches):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.scatter(image_pts[:, 0], image_pts[:, 1], c="yellow", s=60)
    for (x, y), (mx, my) in zip(image_pts, court_pts):
        ax.text(x, y, f"({mx:.1f}, {my:.1f}) m", color="yellow")
    ax.set_title(f"{name}: matched corners")
    ax.axis("off")
plt.tight_layout()
plt.show()

# %% Step 8: Homography
# Map the 4 matched image corners to their top-down pixel positions.
PIXELS_PER_METER = 40  # resolution of the top-down view
MARGIN_M = 2.0         # border around the court (meters)
FIG_WIDTH = 10         # width of the plots in inches

homographies = []
for image_pts, court_pts in matches:
    top_pts = np.float32((court_pts + MARGIN_M) * PIXELS_PER_METER)
    homographies.append(cv2.getPerspectiveTransform(image_pts, top_pts))

# Check: draw the template back onto each photo with the inverse homography
fig, axes = plt.subplots(len(images), 1, figsize=(FIG_WIDTH, 6 * len(images)), squeeze=False)
for ax, name, img, H in zip(axes[:, 0], names, images, homographies):
    canvas = img.copy()
    for seg in TEMPLATE_SEGMENTS:
        ends = np.float32((np.array(seg).reshape(2, 2) + MARGIN_M) * PIXELS_PER_METER)
        p1, p2 = cv2.perspectiveTransform(ends[None], np.linalg.inv(H))[0].astype(int)
        cv2.line(canvas, p1.tolist(), p2.tolist(), (0, 255, 0), 2)
    ax.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    ax.set_title(f"{name}: template reprojected")
    ax.axis("off")
plt.tight_layout()
plt.show()

# %% Step 9: Warp to top-down view
# Apply each homography to its photo.
FIG_HEIGHT = 8         # height of the plots in inches

size = (int((10.97 + 2 * MARGIN_M) * PIXELS_PER_METER),
        int((23.77 + 2 * MARGIN_M) * PIXELS_PER_METER))
warped = [cv2.warpPerspective(img, H, size) for img, H in zip(images, homographies)]

fig, axes = plt.subplots(1, len(warped), figsize=(FIG_HEIGHT / 2 * len(warped), FIG_HEIGHT), squeeze=False)
for ax, name, top in zip(axes[0], names, warped):
    ax.imshow(cv2.cvtColor(top, cv2.COLOR_BGR2RGB))
    ax.set_title(f"{name}: top-down")
    ax.axis("off")
plt.tight_layout()
plt.show()

# %% Step 10: Plot final result and save
# Show photo and top-down view side by side, then save the top-down image.
OUTPUT_DIR = "outputs" # folder for the saved images
FIG_WIDTH = 12         # width of the plots in inches

for name, img, top in zip(names, images, warped):
    fig, (left, right) = plt.subplots(1, 2, figsize=(FIG_WIDTH, 7), width_ratios=[2.5, 1])
    left.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    left.set_title(name)
    right.imshow(cv2.cvtColor(top, cv2.COLOR_BGR2RGB))
    right.set_title("Top-down view")
    left.axis("off")
    right.axis("off")
    plt.tight_layout()
    plt.show()

    out_path = os.path.join(OUTPUT_DIR, f"{name}_topdown.png")
    cv2.imwrite(out_path, top)
    print("Saved", out_path)
