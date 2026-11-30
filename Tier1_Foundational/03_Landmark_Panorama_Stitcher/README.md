# Landmark Panorama Stitcher

A classical panorama stitcher for landmark photos. It takes a batch of three or more overlapping photos and merges them into one seamless panorama using only classical computer vision (SIFT features, Lowe's ratio test, RANSAC homography, inverse warping and feather blending), so every decision can be inspected step by step, unlike a black-box deep-learning stitcher. Each stage plots its own result, so you can see exactly where a bad match or a visible seam comes from and tune it.

![demo](docs/demo.gif)

## Result

RANSAC inliers: **525/568 matches (92.4%) pair 0-1** & **383/455 matches (84.2%) pair 1-2** · Final panorama: **1927×803 px** from **3** photos

| Pair | Raw matches | After ratio test | RANSAC inliers |
|---|---|---|---|
| 0 → 1 | 1861 | 568 | 525 |
| 1 → 2 | 1309 | 455 | 383 |

## Pipeline

```
photos → SIFT keypoints + descriptors → kNN matching → ratio test → RANSAC homography
       → chain to reference image → inverse warping onto one canvas → feather blending → panorama
```

| Step | What happens |
|---|---|
| 1. Upload | a file dialog lets you pick 3+ photos at once; they are sorted by file name (left to right) |
| 2. SIFT | finds scale- and rotation-invariant keypoints and a 128-number descriptor for each |
| 3. Matching | each descriptor is compared with the next photo's descriptors (2 nearest neighbours) |
| 4. Ratio test | a match is kept only if it is clearly better than the second-best one, which removes ambiguous matches |
| 5. RANSAC homography | fits the 3×3 transform between neighbouring photos and ignores the remaining wrong matches (outliers) |
| 6. Chaining + canvas | all homographies are chained to the middle photo, and the canvas size is computed from the warped corners |
| 7. Inverse warping | for every canvas pixel, the source pixel is looked up in the photo, so the result has no holes |
| 8. Feather blending | each photo is weighted by its distance to its own border, so overlaps fade smoothly instead of showing a hard seam |
| 9. Output | the final panorama is plotted and saved to `outputs/` |

## How to run

```bash
git clone https://github.com/OmarElnabtity/computer-vision-portfolio
cd computer-vision-portfolio/TIER1_Foundational/03_Landmark_Panorama_Stitcher
pip install -r requirements.txt
python main.py
```

A file dialog opens: select your 3 or more photos (name them `01.jpg`, `02.jpg`, `03.jpg`… in left-to-right order). The panorama is saved to `outputs/panorama.jpg`. For the step-by-step plots and parameter tuning, open `Panorama_Stitcher.ipynb` locally (Jupyter or VS Code) and run the cells in order.

## Tuning

Each notebook cell has its adjustable settings in capital letters in an **ADJUSTABLE** block at the top (they are also in the same place in `main.py`):

| If you see | Change |
|---|---|
| Too few keypoints (flat walls, sky, low light) | lower `SIFT_CONTRAST_THRESHOLD` |
| Slow run or too many keypoints | lower `MAX_WIDTH` or set `SIFT_NFEATURES` |
| Wrong matches survive the ratio test | lower `RATIO` |
| Too few matches survive the ratio test | raise `RATIO` |
| Panorama is warped or twisted | lower `RANSAC_THRESH`, raise `RANSAC_MAX_ITERS` |
| Panorama is too stretched at the edges | change `REF_INDEX` to the most central photo |
| Jagged or blocky edges | use `cv2.INTER_CUBIC` for `INTERPOLATION` |
| Visible seams between photos | lower `FEATHER_POWER` for a wider blend |
| Ghosting (double edges) in overlaps | raise `FEATHER_POWER` for a narrower blend |

## Limitations

- A single homography per pair assumes the scene is flat or the camera only rotates, so photos taken while walking sideways show parallax errors on near objects.
- Neighbouring photos need enough overlap (roughly 30% or more) and texture, otherwise too few matches survive.
- Feather blending hides exposure differences but does not remove moving objects (people, cars), which can appear as ghosts.
- Photos must be selected in left-to-right order (sorted by file name).
- The file dialog uses Tkinter, so it needs a local desktop Python (it does not run in Google Colab). On Linux you may need to install `python3-tk`.

## Project structure

```
03_Landmark_Panorama_Stitcher/
├── Panorama_Stitcher.ipynb   # the pipeline, one cell per step (tune here)
├── main.py                   # same pipeline as a command-line script
├── requirements.txt
├── samples/                  # put your own photos here (not committed)
├── outputs/                  # the panorama is saved here (not committed)
└── docs/                     # demo.gif
```

## Privacy note

Don't commit API keys, passwords or personal data. Landmark photos can show faces and license plates, so images are excluded by `.gitignore` and stay on your machine. For `docs/demo.gif`, use photos you took yourself or from a public dataset that allows redistribution (check its license), or blur faces and plates first.

## What I learned

Reflections could cause a high reprojection error, which should be mitigated through the ransac threshold limit to allow limit pixels for a match to count.

## Built with

Python · OpenCV · NumPy · Matplotlib — Computer Vision, MSA University
