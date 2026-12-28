# Multi-Exposure HDR Fusion

Merges 3 to 5 photos of the same scene, taken at different exposures, into one 8-bit image that keeps detail in both shadows and highlights. A camera cannot record a high-contrast scene in a single shot, so this project uses classical computer vision (no deep learning): it undoes the camera's gamma, takes a weighted average of the exposures to build a radiance map, and tone-maps that map back to a displayable image.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OmarElnabtity/computer-vision-portfolio/blob/main/Tier2_Intermediate/03_Multi-Exposure_HDR_Fusion/HDR_Fusion.ipynb)

![demo](docs/demo.gif)

## Result

**Clipped pixels: 8.1% in the best single exposure → 3.4% in the fused image**, from a 4-photo bracket spanning 1/30 s to 15 s (about 8.8 stops).

Input: 4 × `2816 x 2112` px photos → Output: one `2000 x 1500` px image

Measured on the public [LearnOpenCV HDR bracket](https://github.com/spmallick/learnopencv/tree/master/hdr) (St. Louis at night). Its files have no ISO tag, so ISO 100 was added to local copies. A pixel counts as clipped if its brightest channel is ≤ 5 or ≥ 250.

## Pipeline

```
3-5 photos → linearize (undo gamma) → weighted merge → tone-map → 8-bit image
```

| Step | What happens |
|---|---|
| 1. Load bracket | read shutter time and ISO from EXIF, resize, sort dark to bright |
| 2. Linearize | raise pixel values to `GAMMA`, so they are proportional to light |
| 3. Weighted merge | average of value / exposure, with mid-tones trusted most |
| 4. Tone-map | global Reinhard curve, then gamma re-applied to get 8 bits |
| 5. Save | plot the final image, save it and print the clipped-pixel figure |

Every step plots its result.

## How to run

```bash
git clone https://github.com/OmarElnabtity/computer-vision-portfolio
cd computer-vision-portfolio/Tier2_Intermediate/03_Multi-Exposure_HDR_Fusion
pip install -r requirements.txt
python main.py
```

A file window opens: select all 3 to 5 photos together. Close each plot window to continue to the next step. The result is saved to `outputs/`.

`main.py` needs a local machine with Python 3.10 to 3.13 and Tkinter. To tune step by step, open `HDR_Fusion.ipynb` in Google Colab (badge above), run the cells in order and upload the photos when asked. In Colab the result is saved to the session's `outputs/` folder (see the Files panel).

## Capturing a bracket

- Keep the phone on a tripod or a solid surface, and choose a scene with no movement.
- Take 3 to 5 shots about 2 stops apart, changing only the exposure. Lock focus and white balance.
- Use the original JPG files (on iPhone, set Camera → Formats → Most Compatible). Chat apps and screenshots remove the EXIF data.

## Tuning

Settings are in upper case at the top of each notebook cell (and of each step in `main.py`):

| If you see | Change |
|---|---|
| Final image too dark / too bright | raise / lower `KEY` |
| Highlights blown out | raise `WHITE_PERCENTILE` |
| Noise or patches | raise `WEIGHT_POWER` |
| Grey or off-colour highlights | lower `WEIGHT_POWER` |
| Colours too strong | lower `SATURATION` |
| Out of memory or slow | lower `MAX_SIDE` |

## Limitations

- Photos are not aligned, so camera shake or moving objects cause ghosting and colour fringes.
- A single gamma value only approximates a phone's real response curve.
- Areas clipped in every exposure cannot be recovered.
- Global tone mapping can reduce local contrast.

## Project structure

```
03_Multi-Exposure_HDR_Fusion/
├── HDR_Fusion.ipynb
├── main.py
├── requirements.txt
├── samples/
├── outputs/
└── docs/
```

## Privacy note

Don't commit API keys, passwords or personal data. Photos can show faces and carry GPS location in their EXIF data, so `samples/` and `outputs/` are excluded by `.gitignore`. Use only non-sensitive images for `docs/demo.gif`.

## What I learned

The longest exposure is not the best one by itself: it shows the shadows but burns out the lit buildings, and weighting by mid-tones lets each photo contribute only where it is reliable. Tone mapping matters as much as merging, since lowering `KEY` from 0.18 to 0.09 on the night scene cut clipped pixels from 6.5% to 3.4%.

## Built with

Python · OpenCV · NumPy · Pillow · Matplotlib — CSE381 Computer Vision, MSA University
