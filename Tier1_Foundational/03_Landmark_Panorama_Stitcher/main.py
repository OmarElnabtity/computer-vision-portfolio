# Step 0: Imports
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog

# ===== ADJUSTABLE =====
INITIAL_DIR = 'samples'   # folder the file dialog opens in
MAX_WIDTH = 1000          # photos wider than this (px) are shrunk to it; lower = faster, fewer keypoints
# ======================

# Step 1: Upload the batch of photos
# Select 3+ overlapping photos in one go. They are sorted by file name,
# so name them in left-to-right order (e.g. 01.jpg, 02.jpg, 03.jpg).
root = tk.Tk()
root.withdraw()
root.attributes('-topmost', True)
paths = sorted(filedialog.askopenfilenames(
    title='Select 3+ overlapping photos',
    initialdir=os.path.abspath(INITIAL_DIR),
    filetypes=[('Images', '*.jpg *.jpeg *.png')]))
root.destroy()

# Load every selected photo (BGR, as OpenCV expects) and shrink the wide ones
imgs = []
for p in paths:
    img = cv2.imread(p)
    if img.shape[1] > MAX_WIDTH:
        scale = MAX_WIDTH / img.shape[1]
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    imgs.append(img)
n = len(imgs)
print(f'{n} images loaded')

# Plot the input images
fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
for ax, img, p in zip(axes, imgs, paths):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title(os.path.basename(p))
    ax.axis('off')
plt.show()

# ===== ADJUSTABLE =====
SIFT_NFEATURES = 0              # max keypoints kept per image (0 = keep all)
SIFT_CONTRAST_THRESHOLD = 0.04  # lower = more (weaker) keypoints, e.g. in low-texture scenes
SIFT_EDGE_THRESHOLD = 10        # higher = keeps more keypoints that lie on edges
SIFT_SIGMA = 1.6                # Gaussian blur of the first octave
# ======================

# Step 2: SIFT keypoint detection and descriptor extraction on every image
sift = cv2.SIFT_create(nfeatures=SIFT_NFEATURES,
                       contrastThreshold=SIFT_CONTRAST_THRESHOLD,
                       edgeThreshold=SIFT_EDGE_THRESHOLD,
                       sigma=SIFT_SIGMA)
kps, dess = [], []
for img in imgs:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kp, des = sift.detectAndCompute(gray, None)
    kps.append(kp)
    dess.append(des)

# Plot the detected keypoints (circle size = scale, line = orientation)
fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
for ax, img, kp in zip(axes, imgs, kps):
    vis = cv2.drawKeypoints(img, kp, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    ax.set_title(f'{len(kp)} keypoints')
    ax.axis('off')
plt.show()

# ===== ADJUSTABLE =====
DRAW_TOP_N = 100   # how many of the best raw matches are drawn (plot only, does not change the result)
# ======================

# Step 3: Match descriptors between each pair of neighbouring images (k=2 nearest neighbours)
bf = cv2.BFMatcher(cv2.NORM_L2)
knn_matches = []
for i in range(n - 1):
    knn_matches.append(bf.knnMatch(dess[i], dess[i + 1], k=2))

    # Plot the best raw matches of this pair (all of them would be unreadable)
    raw = sorted([m[0] for m in knn_matches[i]], key=lambda m: m.distance)[:DRAW_TOP_N]
    vis = cv2.drawMatches(imgs[i], kps[i], imgs[i + 1], kps[i + 1], raw, None,
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    plt.figure(figsize=(14, 5))
    plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    plt.title(f'Pair {i}-{i + 1}: {len(knn_matches[i])} raw matches (best {DRAW_TOP_N} drawn)')
    plt.axis('off')
    plt.show()

# ===== ADJUSTABLE =====
RATIO = 0.75   # Lowe's ratio threshold: lower = stricter (fewer, cleaner matches), higher = more matches
# ======================

# Step 4: Lowe's ratio test - keep a match only if it is clearly better than the 2nd best
good_matches = []
for i in range(n - 1):
    good = [m for m, s in knn_matches[i] if m.distance < RATIO * s.distance]
    good_matches.append(good)

    # Plot the matches that survived the ratio test
    vis = cv2.drawMatches(imgs[i], kps[i], imgs[i + 1], kps[i + 1], good, None,
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    plt.figure(figsize=(14, 5))
    plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    plt.title(f'Pair {i}-{i + 1}: {len(good)} matches after ratio test (RATIO={RATIO})')
    plt.axis('off')
    plt.show()

# ===== ADJUSTABLE =====
RANSAC_THRESH = 5.0        # max reprojection error (px) for a match to count as an inlier; lower = stricter
RANSAC_MAX_ITERS = 2000    # number of random samples RANSAC tries
RANSAC_CONFIDENCE = 0.995  # desired probability that the found homography is correct
# ======================

# Step 5: RANSAC homography for each neighbouring pair (H_pairs[i] maps image i -> image i+1)
H_pairs = []
for i in range(n - 1):
    src_pts = np.float32([kps[i][m.queryIdx].pt for m in good_matches[i]]).reshape(-1, 1, 2)
    dst_pts = np.float32([kps[i + 1][m.trainIdx].pt for m in good_matches[i]]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, RANSAC_THRESH,
                                 maxIters=RANSAC_MAX_ITERS, confidence=RANSAC_CONFIDENCE)
    H_pairs.append(H)

    # Plot only the RANSAC inliers (outliers are dropped)
    n_inliers = int(mask.sum())
    vis = cv2.drawMatches(imgs[i], kps[i], imgs[i + 1], kps[i + 1], good_matches[i], None,
                          matchesMask=mask.ravel().tolist(),
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    plt.figure(figsize=(14, 5))
    plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    plt.title(f'Pair {i}-{i + 1}: RANSAC inliers {n_inliers}/{len(good_matches[i])} '
              f'({100 * n_inliers / len(good_matches[i]):.1f}%)')
    plt.axis('off')
    plt.show()

# ===== ADJUSTABLE =====
REF_INDEX = n // 2   # index of the image that stays un-warped (0 = first); all others are mapped onto it
# ======================

# Step 6: Chain the pairwise homographies so every image maps into the reference image's frame,
# then compute the size of the canvas that fits all warped images.
ref = REF_INDEX
H_to_ref = [None] * n
H_to_ref[ref] = np.eye(3)
for i in range(ref + 1, n):          # images right of the reference: i -> i-1 -> ... -> ref
    H_to_ref[i] = H_to_ref[i - 1] @ np.linalg.inv(H_pairs[i - 1])
for i in range(ref - 1, -1, -1):     # images left of the reference: i -> i+1 -> ... -> ref
    H_to_ref[i] = H_to_ref[i + 1] @ H_pairs[i]

# Transform each image's corners to find the bounding box of the whole panorama
corners = []
for i in range(n):
    h, w = imgs[i].shape[:2]
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    corners.append(cv2.perspectiveTransform(c, H_to_ref[i]))
all_pts = np.concatenate(corners).reshape(-1, 2)
x_min, y_min = np.floor(all_pts.min(axis=0)).astype(int)
x_max, y_max = np.ceil(all_pts.max(axis=0)).astype(int)

# Translation that shifts everything into positive canvas coordinates
T = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float64)
canvas_w, canvas_h = int(x_max - x_min), int(y_max - y_min)
print(f'Reference image: {ref} | canvas: {canvas_w}x{canvas_h} px')

# Plot the outline of every image on the canvas
plt.figure(figsize=(12, 5))
for i in range(n):
    pts = cv2.perspectiveTransform(corners[i], T).reshape(-1, 2)
    pts = np.vstack([pts, pts[0]])
    plt.plot(pts[:, 0], pts[:, 1], label=f'Image {i}')
plt.xlim(0, canvas_w)
plt.ylim(canvas_h, 0)
plt.gca().set_aspect('equal')
plt.legend()
plt.title('Image footprints on the panorama canvas')
plt.show()

# ===== ADJUSTABLE =====
INTERPOLATION = cv2.INTER_LINEAR   # pixel lookup quality: cv2.INTER_NEAREST (fast) / INTER_LINEAR / INTER_CUBIC (smoothest)
# ======================

# Step 7: Inverse warping - for every canvas pixel, look up where it comes from in the source image.
# WARP_INVERSE_MAP tells OpenCV the matrix given is already the canvas -> source mapping.
warped_imgs, warped_masks = [], []
for i in range(n):
    M_inv = np.linalg.inv(T @ H_to_ref[i])
    warped = cv2.warpPerspective(imgs[i], M_inv, (canvas_w, canvas_h),
                                 flags=INTERPOLATION | cv2.WARP_INVERSE_MAP)
    # Warp an all-white mask the same way to know which canvas pixels this image covers
    mask = cv2.warpPerspective(np.full(imgs[i].shape[:2], 255, np.uint8), M_inv, (canvas_w, canvas_h),
                               flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    warped_imgs.append(warped)
    warped_masks.append(mask)

# Plot every warped image on its own canvas
fig, axes = plt.subplots(n, 1, figsize=(12, 4 * n))
for i, ax in enumerate(axes):
    ax.imshow(cv2.cvtColor(warped_imgs[i], cv2.COLOR_BGR2RGB))
    ax.set_title(f'Image {i} warped')
    ax.axis('off')
plt.show()

# ===== ADJUSTABLE =====
FEATHER_POWER = 1.0   # 1 = linear fade across the overlap; >1 = sharper, narrower seam; <1 = softer, wider blend
# ======================

# Step 8: Feather blending across all images.
# Each pixel's weight is its distance to the edge of its image, so weights fade smoothly to 0 at
# the borders; the panorama is the weighted average of all images covering each pixel.
blend = np.zeros((canvas_h, canvas_w, 3), np.float32)
weight_sum = np.zeros((canvas_h, canvas_w), np.float32)
weights = []
for i in range(n):
    w = cv2.distanceTransform(warped_masks[i], cv2.DIST_L2, 5) ** FEATHER_POWER
    weights.append(w)
    blend += warped_imgs[i].astype(np.float32) * w[:, :, None]
    weight_sum += w
panorama = (blend / np.maximum(weight_sum, 1e-6)[:, :, None]).astype(np.uint8)

# Plot the feather weight maps and the blended result
fig, axes = plt.subplots(n + 1, 1, figsize=(12, 4 * (n + 1)))
for i in range(n):
    axes[i].imshow(weights[i], cmap='gray')
    axes[i].set_title(f'Feather weights of image {i}')
    axes[i].axis('off')
axes[n].imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
axes[n].set_title('Blended panorama')
axes[n].axis('off')
plt.show()

# ===== ADJUSTABLE =====
OUTPUT_PATH = 'outputs/panorama.jpg'   # where the panorama is saved (.png also works)
JPEG_QUALITY = 95                      # 0-100, only used for .jpg output
FIG_SIZE = (14, 6)                     # size of the final plot
# ======================

# Step 9: Plot the final panorama and save it to the outputs folder
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
cv2.imwrite(OUTPUT_PATH, panorama, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

plt.figure(figsize=FIG_SIZE)
plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
plt.title(f'Final panorama ({canvas_w}x{canvas_h} px) - saved to {OUTPUT_PATH}')
plt.axis('off')
plt.show()
