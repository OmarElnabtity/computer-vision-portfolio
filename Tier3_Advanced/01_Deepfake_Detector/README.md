# Deepfake Detector

Decides whether a video of a face is real or a deepfake. Deepfakes can put words and actions on a real person, so a quick automatic check is useful before a clip is trusted or shared. The pipeline finds and crops the face in each frame with a classical Haar cascade, classifies every crop with an EfficientNet-B0 transfer-learned from ImageNet, and takes a majority vote over the frames to give one verdict per video.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OmarElnabtity/computer-vision-portfolio/blob/main/Tier3_Advanced/01_Deepfake_Detector/Deepfake_Detector.ipynb)

![training and test results](docs/results.png)

## Result

**Video-level accuracy: 92.8% (116/125) on held-out test videos vs 50% chance** (frame level: 91.1%, AUC 0.985).

| Test set (balanced, pre-cropped faces) | Real correct | Fake correct | Accuracy |
|---|---|---|---|
| 2,400 frames | 1177 / 1200 | 1009 / 1200 | 91.1% |
| 125 videos (majority vote) | 62 / 63 | 54 / 62 | 92.8% |

**Full-video check, including face detection:** 10 of 16 videos correct (real 5/5, DFDC fakes 4/6, FaceForensics++ fakes 1/5), using 10 frames per video from the [sample videos of icpr2020dfdc](https://github.com/polimi-ispl/icpr2020dfdc/tree/master/test/data). `CROP_MARGIN` was chosen on these videos, so treat this as a sanity check rather than an independent test. The detector misses many fakes outside its training data.

## Pipeline

```
frames → Haar face detection + crop → EfficientNet-B0 → P(fake) per frame → majority vote per video
```

| Step | What happens |
|---|---|
| 1. Upload | pick all frames at once, named `video_number` |
| 2. Face detection and cropping | largest face per frame, resized to 128 × 128 |
| 3. Transfer-learned classifier | load the trained model (or retrain) and show its curves and test results |
| 4. Frame-level prediction | P(fake) for every face |
| 5. Video-level majority vote | share of frames voted fake, per video |
| 6. Save | final plot saved to `outputs/` |

## Training

- **Data:** face crops from FaceForensics++ and Celeb-DF, taken from the public [deepfake_vids_dataset](https://github.com/SamariTanOG/deepfake_vids_dataset) mirror.
- **Splits:** 7,209 training frames (730 videos), 2,383 validation frames (133 videos), 2,400 test frames (125 videos). Training videos sharing a person with validation or test were removed. The test set is FaceForensics++ only.
- **Model:** ImageNet EfficientNet-B0, first three block stages frozen, 4 epochs, best epoch chosen by validation AUC (0.980).

## How to run

```bash
git clone https://github.com/OmarElnabtity/computer-vision-portfolio
cd computer-vision-portfolio/Tier3_Advanced/01_Deepfake_Detector
pip install -r requirements.txt
python main.py
```

Use Python 3.10 to 3.13 with Tkinter. A file window opens: select all frames together. Name them `video_001.jpg`, `video_002.jpg` and so on; 10 to 20 frames per video works well. Close each plot window to continue.

In Google Colab (badge above), run the cells in order and upload the frames when asked. The result is saved to the session's `outputs/` folder.

To retrain, set `TRAIN = True`. The dataset (about 800 MB) downloads automatically. A Colab T4 GPU should take about 5 to 10 minutes (estimate); a single CPU core takes about 25 minutes. Retrained scores vary slightly.

## Tuning

| If you see | Change |
|---|---|
| Faces missed | lower `MIN_NEIGHBORS` or `MIN_FACE` |
| Wrong objects boxed | raise `MIN_NEIGHBORS` |
| Real videos called fake | raise `VIDEO_THRESHOLD` or `FRAME_THRESHOLD` |
| Fake videos called real | lower `VIDEO_THRESHOLD` or `FRAME_THRESHOLD` |
| Overfitting while retraining | lower `EPOCHS` or raise `FREEZE_BLOCKS` |

## Limitations

- Accuracy drops sharply on manipulation methods and sources unlike the training data.
- Haar detection works best on front-facing, well-lit faces.
- Only single frames are analysed, so flicker between frames is not used.
- A verdict is a hint, not proof that a video is real or fake.

## Project structure

```
01_Deepfake_Detector/
├── Deepfake_Detector.ipynb
├── main.py
├── deepfake_model.pt      # trained weights (16 MB)
├── requirements.txt
├── samples/
├── outputs/
└── docs/
```

## Privacy note

Don't commit API keys, passwords or personal data. Face photos are personal data, so `samples/`, `outputs/` and the downloaded `data/` stay out of Git. FaceForensics++ and Celeb-DF have their own terms of use (research and education, access by request from their authors), so don't redistribute their images.

## What I learned

A high test score does not mean the detector works everywhere: it reached 92.8% on videos from the same source as its training data but did much worse on full videos from other methods. The face crop also matters, because tightening it to match the training data changed which fakes were caught.

## Built with

Python · PyTorch · timm · OpenCV · NumPy · Matplotlib — CSE381 Computer Vision, MSA University
