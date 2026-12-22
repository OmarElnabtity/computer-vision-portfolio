# Sports Court Line Detector

Turns photos of a tennis court, taken at an angle, into flat top-down views, solved with classical computer vision (no deep learning). It segments the white lines by color and edges, detects them with the Hough transform, matches them to a known court template and warps each photo with a homography. A top-down view gives real court positions, which is useful for player tracking and shot analysis.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OmarElnabtity/computer-vision-portfolio/blob/main/<Tier_folder>/05_Sports_Court_Line_Detector/court_detector.ipynb)

![demo](docs/demo.gif)

## Result

Output: `598 x 1110` px top-down view · Template line coverage: **XX.X%**

## Pipeline

```
photos → color + edge segmentation → Hough lines → template matching → homography → warpPerspective → top-down view
```

| Step | What happens |
|---|---|
| 1. Color + edge segmentation | keep white pixels that lie close to a Canny edge |
| 2. Hough line detection | find line segments, then merge duplicates into across-court and along-court lines |
| 3. Template matching | try line pairs against the court template and keep the best-covered fit |
| 4. Homography + warpPerspective | 4 matched corners are mapped onto the top-down court |

## How to run

```bash
git clone https://github.com/OmarElnabtity/computer-vision-portfolio
cd computer-vision-portfolio/<Tier_folder>/05_Sports_Court_Line_Detector
pip install -r requirements.txt
python main.py
```

A file dialog asks for one or more photos, and the top-down views are saved to `outputs/`. You can also open `court_detector.ipynb` in Google Colab (badge above), run the cells in order and upload your photos when asked.

## Tuning

Every step has a few settings at the top of its notebook cell (also in `main.py`):

| If you see | Change |
|---|---|
| Court lines missing from the mask | lower `WHITE_V_MIN` or raise `WHITE_S_MAX` |
| Too much background in the mask | raise `WHITE_V_MIN` or lower `WHITE_S_MAX` |
| Lines not detected | lower `HOUGH_THRESHOLD` or `MIN_LINE_LENGTH` |
| Duplicate lines | raise `MERGE_DIST` |
| Court fitted onto a small area | raise `MIN_COURT_AREA` |

## Limitations

- Tennis courts with white lines only, photographed from behind a baseline.
- At least two across-court and two along-court lines have to be visible.
- A photo with too few detected lines stops the run.
- A homography maps the ground plane only, so players and the net look stretched.

## Project structure

```
05_Sports_Court_Line_Detector/
├── court_detector.ipynb
├── main.py
├── requirements.txt
├── samples/
├── outputs/
└── docs/
```

## Privacy note

Don't commit API keys, passwords or personal data. Photos of people are personal data, so `samples/` and `outputs/` are excluded by `.gitignore`. Running in Colab uploads your photos to Google's servers. Use only non-sensitive images for `docs/demo.gif`.

## What I learned

<Write two sentences about your own experience here.>

## Built with

Python · OpenCV · NumPy · Matplotlib — Computer Vision, MSA University
