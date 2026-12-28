"""Multi-Exposure HDR Fusion: same pipeline as the notebook. Run: python main.py"""

# ===== Setup =====
# Import libraries and set the settings shared by all steps
import os

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

OUTPUT_DIR = "outputs"   # folder the final image is saved to
FIG_WIDTH = 4            # width in inches of each photo in the plots

# ===== Step 1a: Upload the exposure bracket =====
# Ask for the whole bracket in one file window
import tkinter as tk
from tkinter import filedialog

SAMPLES_DIR = "samples"   # folder the file window opens in
FILE_TYPES = [("JPEG photos", "*.jpg *.jpeg *.JPG *.JPEG")]   # selectable file types

root = tk.Tk()
root.withdraw()                    # hide the empty main window
root.attributes("-topmost", True)  # keep the file window in front
PATHS = filedialog.askopenfilenames(title="Select 3 to 5 bracketed photos",
                                    initialdir=SAMPLES_DIR, filetypes=FILE_TYPES)
root.destroy()

# ===== Step 1b: Load the bracket =====
# Load the photos, read their exposure from EXIF, sort dark to bright and plot them
MAX_SIDE = 2000   # longest image side in pixels; lower is faster and uses less memory

assert 3 <= len(PATHS) <= 5, "Select 3 to 5 photos of the same scene"

images, exposures = [], []
for path in PATHS:
    exif = Image.open(path).getexif().get_ifd(0x8769)   # camera settings block
    assert 0x829A in exif and 0x8827 in exif, f"No exposure time / ISO in {path}: upload the original file"
    # Effective exposure = shutter time x ISO, because auto mode may change both
    exposures.append(float(exif[0x829A]) * float(exif[0x8827]) / 100)

    img = cv2.imread(path)
    scale = min(1.0, MAX_SIDE / max(img.shape[:2]))
    images.append(cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))

order = np.argsort(exposures)
images = [images[i] for i in order]
exposures = [exposures[i] for i in order]
names = [os.path.basename(PATHS[i]) for i in order]

assert len({img.shape for img in images}) == 1, "All photos must have the same size and orientation"

plt.figure(figsize=(FIG_WIDTH * len(images), FIG_WIDTH * 1.4))
for i, img in enumerate(images):
    plt.subplot(1, len(images), i + 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(f"{names[i]}\nexposure {exposures[i]:.4g} s")
    plt.axis("off")
plt.suptitle("Step 1: exposure bracket (dark to bright)")
plt.tight_layout()
plt.show()

# ===== Step 2: Linearize (undo gamma) =====
# Undo the camera's gamma so that pixel values are proportional to light
GAMMA = 2.2   # display gamma of the photos; also used to re-encode in Step 4

linear = [(img.astype(np.float32) / 255) ** GAMMA for img in images]

plt.figure(figsize=(FIG_WIDTH * len(linear), FIG_WIDTH * 1.4))
for i, img in enumerate(linear):
    plt.subplot(1, len(linear), i + 1)
    plt.imshow(img[:, :, ::-1])   # BGR -> RGB; linear images look darker, this is expected
    plt.title(names[i])
    plt.axis("off")
plt.suptitle("Step 2: linearized")
plt.tight_layout()
plt.show()

# ===== Step 3: Weighted merge =====
# Weighted average of (linear value / exposure), trusting mid-tones the most
WEIGHT_POWER = 2.0    # 1 = sharp preference for mid-grey; higher trusts a wider range
WEIGHT_FLOOR = 1e-4   # tiny minimum weight, avoids dividing by zero on clipped pixels

total = np.zeros_like(linear[0])
weight_sum = np.zeros_like(linear[0])
weights = []
for img, lin, t in zip(images, linear, exposures):
    z = img.astype(np.float32) / 255                        # encoded value, 0 to 1
    w = 1 - np.abs(2 * z - 1) ** WEIGHT_POWER + WEIGHT_FLOOR   # 1 at mid-grey, ~0 at 0 and 1
    total += w * lin / t
    weight_sum += w
    weights.append(w.mean(axis=2))                          # kept for plotting

hdr = total / weight_sum   # radiance map: floating point, not limited to 0-255

# Which pixels each photo contributes (bright = trusted)
plt.figure(figsize=(FIG_WIDTH * len(weights), FIG_WIDTH * 1.4))
for i, w in enumerate(weights):
    plt.subplot(1, len(weights), i + 1)
    plt.imshow(w, cmap="gray", vmin=0, vmax=1)
    plt.title(names[i])
    plt.axis("off")
plt.suptitle("Step 3: weight maps")
plt.tight_layout()
plt.show()

# The merged radiance, on a log scale so the whole range is visible
plt.figure(figsize=(FIG_WIDTH * 2, FIG_WIDTH * 2))
plt.imshow(np.log2(hdr.mean(axis=2) + 1e-6), cmap="inferno")
plt.colorbar(label="log2 radiance (stops)")
plt.title("Step 3: merged HDR radiance map")
plt.axis("off")
plt.show()

# ===== Step 4: Tone-map to 8-bit =====
# Compress the radiance map to 8 bits (global Reinhard tone mapping)
KEY = 0.09               # overall brightness; higher is brighter (try 0.18 for daylight)
WHITE_PERCENTILE = 99.5  # radiance percentile that becomes pure white
SATURATION = 0.9         # colour strength; 1 = unchanged, lower is paler

lum = 0.0722 * hdr[:, :, 0] + 0.7152 * hdr[:, :, 1] + 0.2126 * hdr[:, :, 2] + 1e-6   # BGR weights
scaled = KEY * lum / np.exp(np.log(lum).mean())          # normalise by log-average brightness
white = np.percentile(scaled, WHITE_PERCENTILE)
mapped = scaled * (1 + scaled / white ** 2) / (1 + scaled)   # compresses highlights most

color = (hdr / lum[:, :, None]) ** SATURATION * mapped[:, :, None]   # put colour back
result = (np.clip(color, 0, 1) ** (1 / GAMMA) * 255).round().astype(np.uint8)   # re-apply gamma

plt.figure(figsize=(FIG_WIDTH * 3, FIG_WIDTH * 2))
plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title("Tone-mapped 8-bit image")
plt.axis("off")
plt.subplot(1, 2, 2)
plt.hist(result.ravel(), bins=256, range=(0, 256))
plt.title("Pixel value histogram")
plt.suptitle("Step 4: tone mapping")
plt.tight_layout()
plt.show()

# ===== Step 5: Final result and save =====
# Plot the final image, save it and report how many pixels are still clipped
OUTPUT_NAME = "hdr_result.jpg"   # file name inside OUTPUT_DIR
CLIP_LOW = 5                     # all channels at or below this = lost shadow
CLIP_HIGH = 250                  # any channel at or above this = lost highlight

plt.figure(figsize=(FIG_WIDTH * 2, FIG_WIDTH * 2.6))
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title("Step 5: final HDR fusion")
plt.axis("off")
plt.show()

os.makedirs(OUTPUT_DIR, exist_ok=True)
out_path = os.path.join(OUTPUT_DIR, OUTPUT_NAME)
cv2.imwrite(out_path, result)
print("Saved", out_path)

clipped = [100 * np.mean((img.max(axis=2) <= CLIP_LOW) | (img.max(axis=2) >= CLIP_HIGH))
           for img in images + [result]]
print(f"Clipped pixels: best single exposure {min(clipped[:-1]):.1f}% -> fused {clipped[-1]:.1f}%")
