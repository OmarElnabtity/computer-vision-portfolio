# Smart Parking Occupancy Counter

Turns a batch of photos from a fixed parking-lot camera into an occupied/free count for every bay, solved with classical computer vision (no deep learning). It undistorts each photo using a one-time camera calibration, measures the edge density inside hand-marked bays and smooths the result over consecutive photos. It is useful for showing drivers and operators where space is available.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OmarElnabtity/computer-vision-portfolio/blob/main/<tier_folder>/01_Smart_Parking_Occupancy_Counter/occupancy_counter.ipynb)

![demo](docs/demo.gif)

## Result

RMS reprojection error: `__ px` · Latest photo: `__ / __` bays occupied

## Pipeline

```
photos → undistort → bay ROIs → edge density → classification → temporal smoothing → annotated result
```

| Step | What happens |
|---|---|
| 1. Camera calibration | chessboard photos give the camera matrix and lens distortion (once) |
| 2. Upload and undistort | the photo batch is loaded in filename order and corrected |
| 3. Bay ROIs | 4 corners are clicked per bay (once) |
| 4. Edge density | blur, Canny, then the fraction of edge pixels in each bay |
| 5. Classification | density above the threshold means occupied |
| 6. Temporal smoothing | majority vote over the latest photos |
| 7. Result | bays drawn in red or green with the counts |

## How to run

Click the Colab badge above and run the cells in order. To run locally instead:

```bash
git clone https://github.com/OmarElnabtity/computer-vision-portfolio
cd computer-vision-portfolio/<tier_folder>/01_Smart_Parking_Occupancy_Counter
pip install -r requirements.txt
python main.py
```

Results are saved to `outputs/`.

## Tuning

Every step has its settings in capital letters in its notebook cell (also in `main.py`):

| If you see | Change |
|---|---|
| Empty bay marked occupied | raise `DENSITY_THRESHOLD` or `BLUR_KERNEL` |
| Parked car marked free | lower `DENSITY_THRESHOLD` or `CANNY_LOW` / `CANNY_HIGH` |
| Status flickers between photos | raise `WINDOW_SIZE` |
| Status reacts too late | lower `WINDOW_SIZE` |

## Limitations

- The camera must stay fixed, and all photos must have the same resolution as the calibration photos.
- Strong shadows, road markings or debris add edges and can look like a car.
- Temporal smoothing only makes sense for photos taken in sequence.

## Project structure

```
01_Smart_Parking_Occupancy_Counter/
├── occupancy_counter.ipynb
├── main.py
├── requirements.txt
├── samples/
├── outputs/
└── docs/
```

## Privacy note

Don't commit API keys, passwords or personal data. Licence plates and people are personal data, so `samples/` and `outputs/` are excluded by `.gitignore`. Use only non-sensitive images for `docs/demo.gif`.

## What I learned

_Write two sentences after running the project._

## Built with

Python · OpenCV · NumPy · Matplotlib — Computer Vision, MSA University
