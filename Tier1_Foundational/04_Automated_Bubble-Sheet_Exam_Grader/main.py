# Automated Bubble-Sheet Exam Grader (command-line version of the notebook)
# Close the plot windows of each step to continue to the next one.

# ===== Setup =====
# Imports used by the whole pipeline
import os
from tkinter import Tk, filedialog

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ===== Step 1: Upload a batch of photos =====
SAMPLES_DIR = "samples"                  # folder the file dialog opens in
FILE_TYPES = "*.jpg *.jpeg *.png *.bmp"  # image types shown in the dialog
PLOT_SIZE = 8                            # height of each plotted figure (inches), used by all steps

# Open a dialog and let the user pick multiple photos
window = Tk()
window.withdraw()
window.attributes("-topmost", True)
paths = filedialog.askopenfilenames(initialdir=SAMPLES_DIR, filetypes=[("Images", FILE_TYPES)])
window.destroy()

# Load the photos and keep the file names as student names
names = [os.path.splitext(os.path.basename(p))[0] for p in paths]
images = [cv2.imread(p) for p in paths]

# Plot the uploaded photos
for name, image in zip(names, images):
    plt.figure(figsize=(PLOT_SIZE, PLOT_SIZE))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(f"{name}: original")
    plt.axis("off")
plt.show()


# ===== Step 2: Homography rectification (4 corner markers) =====
MARKER_BLUR = 5              # Gaussian blur kernel size (odd) applied before finding markers
MIN_MARKER_AREA = 0.0002     # smallest marker area, as a fraction of the photo area
MAX_MARKER_AREA = 0.01       # largest marker area, as a fraction of the photo area
MIN_MARKER_EXTENT = 0.85     # how completely a marker fills its rotated box (1.0 = perfect rectangle)
MIN_MARKER_ASPECT = 0.7      # minimum short side / long side (1.0 = perfect square)
WARP_WIDTH = 1000            # width of the rectified sheet (pixels)
WARP_HEIGHT = 1400           # height of the rectified sheet (pixels)

warped_images = []
for name, image in zip(names, images):
    # Dark regions become white so the black markers can be traced
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (MARKER_BLUR, MARKER_BLUR), 0)
    _, dark = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(dark, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # Keep contours that are solid, 4-sided and roughly square
    candidates, centers = [], []
    image_area = gray.shape[0] * gray.shape[1]
    for c in contours:
        area = cv2.contourArea(c)
        if not MIN_MARKER_AREA * image_area <= area <= MAX_MARKER_AREA * image_area:
            continue
        approx = cv2.approxPolyDP(c, 0.04 * cv2.arcLength(c, True), True)
        (cx, cy), (w, h), _ = cv2.minAreaRect(c)
        if len(approx) == 4 and area / (w * h) >= MIN_MARKER_EXTENT and min(w, h) / max(w, h) >= MIN_MARKER_ASPECT:
            candidates.append(c)
            centers.append((cx, cy))

    # Plot the candidates
    preview = image.copy()
    cv2.drawContours(preview, candidates, -1, (0, 0, 255), 4)
    plt.figure(figsize=(PLOT_SIZE * 2, PLOT_SIZE))
    plt.subplot(1, 2, 1)
    plt.title(f"{name}: {len(candidates)} marker candidates")
    plt.axis("off")

    # For each photo corner (TL, TR, BR, BL) take the nearest candidate
    height, width = gray.shape
    photo_corners = [(0, 0), (width, 0), (width, height), (0, height)]
    markers = np.array([min(centers, key=lambda p: np.hypot(p[0] - x, p[1] - y))
                        for x, y in photo_corners], dtype=np.float32)
    for x, y in markers:
        cv2.circle(preview, (int(x), int(y)), 12, (0, 255, 0), -1)
    plt.imshow(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))

    # Compute the homography and warp the sheet to a flat top-down view
    target = np.array([[0, 0], [WARP_WIDTH - 1, 0], [WARP_WIDTH - 1, WARP_HEIGHT - 1],
                       [0, WARP_HEIGHT - 1]], dtype=np.float32)
    H, _ = cv2.findHomography(markers, target)
    warped = cv2.warpPerspective(image, H, (WARP_WIDTH, WARP_HEIGHT))
    warped_images.append(warped)

    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))
    plt.title(f"{name}: rectified")
    plt.axis("off")
plt.show()


# ===== Step 3: Adaptive threshold =====
BLOCK_SIZE = 75   # neighbourhood size (odd) used to compute each local threshold
THRESH_C = 10     # value subtracted from the local mean; higher keeps only darker ink
BLUR_SIZE = 5     # Gaussian blur kernel size (odd) to reduce noise

binary_images = []
for name, warped in zip(names, warped_images):
    # Threshold each region locally so uneven lighting has less effect
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (BLUR_SIZE, BLUR_SIZE), 0)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, BLOCK_SIZE, THRESH_C)
    binary_images.append(binary)

    plt.figure(figsize=(PLOT_SIZE, PLOT_SIZE))
    plt.imshow(binary, cmap="gray")
    plt.title(f"{name}: adaptive threshold")
    plt.axis("off")
plt.show()


# ===== Step 4: Contour detection of bubbles =====
NUM_QUESTIONS = 20       # total questions on the sheet (must divide evenly by NUM_COLUMNS)
NUM_CHOICES = 5          # bubbles per question
NUM_COLUMNS = 2          # number of question columns on the sheet
MIN_BUBBLE_SIZE = 25     # minimum bubble width and height (pixels, rectified sheet)
MAX_BUBBLE_SIZE = 60     # maximum bubble width and height (pixels, rectified sheet)
MIN_CIRCULARITY = 0.75   # 1.0 = perfect circle
MAX_ASPECT_ERROR = 0.25  # allowed difference of width / height from 1.0

all_bubbles = []
for name, warped, binary in zip(names, warped_images, binary_images):
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Keep contours with the size and round shape of a bubble
    bubbles = []  # (center x, center y, radius)
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        perimeter = cv2.arcLength(c, True)
        if not (MIN_BUBBLE_SIZE <= w <= MAX_BUBBLE_SIZE and MIN_BUBBLE_SIZE <= h <= MAX_BUBBLE_SIZE):
            continue
        circularity = 4 * np.pi * cv2.contourArea(c) / perimeter ** 2
        if circularity >= MIN_CIRCULARITY and abs(w / h - 1) <= MAX_ASPECT_ERROR:
            bubbles.append((x + w // 2, y + h // 2, min(w, h) // 2))
    all_bubbles.append(bubbles)

    preview = warped.copy()
    for x, y, r in bubbles:
        cv2.circle(preview, (x, y), r, (0, 255, 0), 3)
    plt.figure(figsize=(PLOT_SIZE, PLOT_SIZE))
    plt.imshow(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
    plt.title(f"{name}: {len(bubbles)} bubbles (expected {NUM_QUESTIONS * NUM_CHOICES})")
    plt.axis("off")
plt.show()

# A wrong count would shift answers to the wrong questions
for name, bubbles in zip(names, all_bubbles):
    assert len(bubbles) == NUM_QUESTIONS * NUM_CHOICES, f"{name}: wrong bubble count, adjust Step 4"


# ===== Step 5: Filled-bubble ratio per question =====
INNER_RADIUS = 0.7    # fraction of the bubble radius measured (excludes the printed outline)
FILL_THRESHOLD = 0.5  # a bubble is marked if at least this fraction of it is ink

all_ratios = []
for name, warped, binary, bubbles in zip(names, warped_images, binary_images, all_bubbles):
    # Order the bubbles: split into columns (left to right), then rows (top to bottom)
    rows_per_column = NUM_QUESTIONS // NUM_COLUMNS
    by_x = sorted(bubbles, key=lambda b: b[0])
    questions = []
    for col in range(NUM_COLUMNS):
        size = rows_per_column * NUM_CHOICES
        column = sorted(by_x[col * size:(col + 1) * size], key=lambda b: b[1])
        for row in range(rows_per_column):
            questions.append(sorted(column[row * NUM_CHOICES:(row + 1) * NUM_CHOICES], key=lambda b: b[0]))

    # Ratio of ink pixels inside each bubble
    ratios = np.zeros((NUM_QUESTIONS, NUM_CHOICES))
    preview = warped.copy()
    for q, question in enumerate(questions):
        for i, (x, y, r) in enumerate(question):
            mask = np.zeros(binary.shape, dtype=np.uint8)
            cv2.circle(mask, (x, y), int(r * INNER_RADIUS), 255, -1)
            ratios[q, i] = cv2.countNonZero(cv2.bitwise_and(binary, mask)) / cv2.countNonZero(mask)
            color = (0, 0, 255) if ratios[q, i] >= FILL_THRESHOLD else (0, 255, 0)
            cv2.circle(preview, (x, y), r, color, 2)
            cv2.putText(preview, f"{ratios[q, i]:.2f}", (x - r, y - r - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        x, y, r = question[0]
        cv2.putText(preview, str(q + 1), (x - 3 * r, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    all_ratios.append((questions, ratios))

    plt.figure(figsize=(PLOT_SIZE * 1.5, PLOT_SIZE * 1.5))
    plt.imshow(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
    plt.title(f"{name}: filled ratios")
    plt.axis("off")
plt.show()


# ===== Step 6: Compare against the answer key =====
CHOICES = "ABCDE"  # choice letters, left to right (length = NUM_CHOICES)
ANSWER_KEY = ["A", "B", "C", "D", "E", "A", "B", "C", "D", "E",
              "A", "B", "C", "D", "E", "A", "B", "C", "D", "E"]  # correct letter for each question

results = []  # one row per student: True where the question is correct
graded_images = []
for name, warped, (questions, ratios) in zip(names, warped_images, all_ratios):
    correct = []
    graded = warped.copy()
    for q, question in enumerate(questions):
        key = CHOICES.index(ANSWER_KEY[q])
        marked = list(np.where(ratios[q] >= FILL_THRESHOLD)[0])
        correct.append(marked == [key])  # exactly one mark, and it is the key

        for i in marked:
            x, y, r = question[i]
            cv2.circle(graded, (x, y), r + 3, (0, 200, 0) if i == key else (0, 0, 255), 4)
        if key not in marked:
            x, y, r = question[key]
            cv2.circle(graded, (x, y), r + 3, (255, 0, 0), 4)
    results.append(correct)
    graded_images.append(graded)

    plt.figure(figsize=(PLOT_SIZE, PLOT_SIZE))
    plt.imshow(cv2.cvtColor(graded, cv2.COLOR_BGR2RGB))
    plt.title(f"{name}: compared with key")
    plt.axis("off")
plt.show()


# ===== Step 7: Per-student score and item analysis =====
CHART_WIDTH = 12   # width of the charts (inches)
CHART_HEIGHT = 4   # height of the charts (inches)

results_array = np.array(results)
scores = results_array.sum(axis=1)       # correct answers per student
facility = results_array.mean(axis=0)    # fraction correct per question

for name, score in zip(names, scores):
    print(f"{name}: {score}/{NUM_QUESTIONS} ({100 * score / NUM_QUESTIONS:.1f}%)")
print(f"Mean score: {scores.mean():.2f}/{NUM_QUESTIONS}")
for q, value in enumerate(facility):
    print(f"Q{q + 1} facility: {value:.2f}")

plt.figure(figsize=(CHART_WIDTH, CHART_HEIGHT))
plt.bar(names, scores)
plt.ylim(0, NUM_QUESTIONS)
plt.title("Score per student")
plt.xticks(rotation=45, ha="right")

plt.figure(figsize=(CHART_WIDTH, CHART_HEIGHT))
plt.bar(range(1, NUM_QUESTIONS + 1), facility)
plt.ylim(0, 1)
plt.xticks(range(1, NUM_QUESTIONS + 1))
plt.xlabel("Question")
plt.title("Item analysis: facility per question")
plt.show()


# ===== Step 8: Plot and save the final graded images =====
OUTPUT_DIR = "outputs"    # folder where graded images are saved
TEXT_POSITION = (100, 60) # (x, y) of the score text on the sheet
TEXT_SCALE = 1.5          # size of the score text

os.makedirs(OUTPUT_DIR, exist_ok=True)
for name, graded, score in zip(names, graded_images, scores):
    # Write the score on the sheet, save it, then plot it
    final = graded.copy()
    cv2.putText(final, f"Score: {score}/{NUM_QUESTIONS}", TEXT_POSITION,
                cv2.FONT_HERSHEY_SIMPLEX, TEXT_SCALE, (255, 0, 0), 3)
    cv2.imwrite(os.path.join(OUTPUT_DIR, f"{name}_graded.png"), final)

    plt.figure(figsize=(PLOT_SIZE, PLOT_SIZE))
    plt.imshow(cv2.cvtColor(final, cv2.COLOR_BGR2RGB))
    plt.title(f"{name}: final")
    plt.axis("off")
plt.show()
