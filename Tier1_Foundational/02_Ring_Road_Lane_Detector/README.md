# Ring-Road Lane & Vehicle-Edge Detector

A classical, explainable lane-marking detector for Cairo Ring-Road-style dashcam footage. It uses only simple image-processing steps (Canny edges, a trapezoidal region of interest, probabilistic Hough lines and slope-based filtering), so every decision can be inspected and audited line by line, unlike a black-box CNN. Temporal smoothing keeps the lanes stable across frames, and a simple lane-departure warning shows how far the car is from the lane center.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OmarElnabtity/computer-vision-portfolio/blob/main/Tier1_Foundational/02_Ring_Road_Lane_Detector/Lane_Detector.ipynb)

![demo](docs/demo.gif)

## Result

Both lanes detected in *78%** of frames (day clip) vs **55.4%** (night clip) · Lane-departure warnings in **0** frames

| Clip | Frames | Both lanes detected | Warning frames |
|---|---|---|---|
| Day | 303 | 78% | 0 |
| Night | 249 | 55.4% | 0 |

## Pipeline

```
frame → grayscale + blur → Canny → trapezoidal ROI mask → HoughLinesP
      → slope-based left/right separation → temporal smoothing → lane overlay + departure warning
```

| Step | What happens |
|---|---|
| 1. Grayscale + blur | lane paint is about brightness; blur removes road texture noise |
| 2. Canny | keeps sharp brightness changes (paint next to asphalt) |
| 3. Trapezoidal ROI | discards sky, buildings and the car's hood; only the road ahead stays |
| 4. HoughLinesP | turns edge pixels into straight line segments |
| 5. Slope separation | negative slope = left lane, positive = right lane; flat and vertical segments are rejected |
| 6. One line per lane | length-weighted average of each side's segments |
| 7. Temporal smoothing | exponential moving average over frames; a lost lane is held for a few frames |
| 8. Lane departure (stretch goal) | offset from the lane center in meters; warning when it is too large |

## How to run

```bash
git clone https://github.com/OmarElnabtity/computer-vision-portfolio
cd computer-vision-portfolio/Tier1_Foundational/02_Ring_Road_Lane_Detector
pip install -r requirements.txt
python main.py --video samples/your_clip.mp4
```

The result video is saved to `outputs/`. For the step-by-step plots and parameter tuning, open `Lane_Detector.ipynb` in Google Colab (badge above), upload one clip and run the cells in order. Add `--max-frames 150` to `main.py` for a quick trial run.

## Tuning

Each notebook cell has its adjustable settings in capital letters at the top (they are also at the top of `main.py`):

| If you see | Change |
|---|---|
| Lanes missing in the edge map (night clips especially) | lower `CANNY_LOW` / `CANNY_HIGH` |
| Trapezoid doesn't match the road | adjust the `ROI_*` values |
| Dashed lines not detected | lower `HOUGH_THRESHOLD` / `HOUGH_MIN_LENGTH`, raise `HOUGH_MAX_GAP` |
| Lines jitter between frames | lower `SMOOTHING_ALPHA` |
| Lines react too slowly in curves | raise `SMOOTHING_ALPHA` |
| Warnings too frequent or too rare | change `WARNING_OFFSET_M` |

## Limitations

- Straight-line model: sharp curves are only approximated by a straight lane.
- The offset assumes the camera is centered in the car and that lanes are about 3.5 m wide, so the distance in meters is an estimate, not a measurement.
- Faded markings, heavy glare or rain reduce the detection rate.

## Project structure

```
02_Ring_Road_Lane_Detector/
├── Lane_Detector.ipynb   # the pipeline, one cell per step (tune here)
├── main.py               # same pipeline as a command-line script
├── requirements.txt
├── samples/              # put your own clip here (not committed)
├── outputs/              # result videos are saved here (not committed)
└── docs/                 # demo.gif
```

## Privacy note

Don't commit API keys, passwords or personal data. Dashcam footage shows license plates and faces, so videos are excluded by `.gitignore` and stay on your machine. For `docs/demo.gif`, use a clip from a public dataset that allows redistribution (check its license), or blur plates and faces first.

## What I learned

Lane detection is very sensitive to ROI dimension changes, which should be adjusted based on the camera position, angle and road nature. Detection of the lane separator might confuse the model as it is not one continuous line but can be overcome by lowering the sensitivity of edges.

## Built with

Python · OpenCV · NumPy · Matplotlib — Computer Vision, MSA University
