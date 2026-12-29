"""Deepfake Detector: same pipeline as the notebook. Run: python main.py"""

# ===== Setup =====
# Import libraries and set the settings shared by all steps
import glob
import os
import re
import subprocess

import cv2
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch

MODEL_PATH = "deepfake_model.pt"   # trained classifier that is saved / loaded
OUTPUT_DIR = "outputs"             # folder the final image is saved to
IMG_SIZE = 128                     # face crop size in pixels (the dataset's size)
MAX_SHOWN = 8                      # most photos shown per row in the plots
SEED = 0                           # makes training repeatable

torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)   # ImageNet colour mean
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)    # ImageNet colour spread

# ===== Step 1: Upload the frames =====
# Ask for all video frames in one file window
import tkinter as tk
from tkinter import filedialog

SAMPLES_DIR = "samples"   # folder the file window opens in
FILE_TYPES = [("Photos", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG")]   # selectable file types

root = tk.Tk()
root.withdraw()                    # hide the empty main window
root.attributes("-topmost", True)  # keep the file window in front
PATHS = sorted(filedialog.askopenfilenames(title="Select video frames (video_001.jpg, ...)",
                                           initialdir=SAMPLES_DIR, filetypes=FILE_TYPES))
root.destroy()

# ===== Step 2: Face detection and cropping =====
# Find the largest face in every frame with a Haar cascade, then crop and resize it
SCALE_FACTOR = 1.1   # image pyramid step; closer to 1 finds more faces but is slower
MIN_NEIGHBORS = 5    # detections needed to accept a face; higher gives fewer false faces
MIN_FACE = 60        # smallest face in pixels that is accepted
CROP_MARGIN = -0.1   # border added around the face box (fraction of width); negative is tighter

detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

names, crops, boxed = [], [], []
for path in PATHS:
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found = detector.detectMultiScale(gray, SCALE_FACTOR, MIN_NEIGHBORS, minSize=(MIN_FACE, MIN_FACE))
    if len(found) == 0:
        print("No face found, frame not used:", os.path.basename(path))
        continue
    x, y, w, h = max(found, key=lambda box: box[2] * box[3])   # largest face
    m = int(CROP_MARGIN * w)
    face = img[max(y - m, 0):y + h + m, max(x - m, 0):x + w + m]
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), max(2, img.shape[1] // 200))
    names.append(os.path.basename(path))
    crops.append(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
    boxed.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

assert crops, "No face was found in any photo"

shown = min(len(crops), MAX_SHOWN)
plt.figure(figsize=(2.5 * shown, 5))
for i in range(shown):
    plt.subplot(2, shown, i + 1)
    plt.imshow(boxed[i])
    plt.title(names[i], fontsize=8)
    plt.axis("off")
    plt.subplot(2, shown, shown + i + 1)
    plt.imshow(crops[i])
    plt.axis("off")
plt.suptitle(f"Step 2: face detection and cropping ({len(crops)} of {len(PATHS)} frames)")
plt.tight_layout()
plt.show()

# ===== Step 3: Transfer-learned classifier =====
# Transfer learning: fine-tune an ImageNet EfficientNet-B0 to output P(fake)
TRAIN = False             # True retrains and overwrites MODEL_PATH (GPU advised); False loads it
FRAMES_PER_VIDEO = 10     # frames taken from each training video
EPOCHS = 4                # passes over the training frames
BATCH_SIZE = 32           # frames per training step
LEARNING_RATE = 3e-4      # step size of the optimiser
FREEZE_BLOCKS = 3         # early blocks that keep their ImageNet weights (0 to 7)
DATA_DIR = "data"         # where the public dataset is downloaded
DATA_URL = "https://github.com/SamariTanOG/deepfake_vids_dataset"   # FaceForensics++ / Celeb-DF faces
DATA_COMMIT = "429999c510cc52171ea358bf41e95490ca13f75c"            # exact dataset version
WEIGHTS_URL = ("https://github.com/rwightman/pytorch-image-models/releases/download/"
               "v0.1-weights/efficientnet_b0_ra-3dd342df.pth")       # ImageNet weights

if TRAIN:
    # Download the dataset once
    if not os.path.isdir(os.path.join(DATA_DIR, "train")):
        subprocess.run(["git", "init", "-q", DATA_DIR], check=True)
        subprocess.run(["git", "-C", DATA_DIR, "fetch", "-q", "--depth", "1", DATA_URL, DATA_COMMIT], check=True)
        subprocess.run(["git", "-C", DATA_DIR, "checkout", "-q", "FETCH_HEAD"], check=True)

    # List the frames of each video. File names are <video>_<frame>.png
    videos = {}
    for split in ["train", "validation", "test"]:
        videos[split] = {}
        for label, folder in enumerate(["real", "fake"]):
            for path in glob.glob(os.path.join(DATA_DIR, split, folder, "*.png")):
                video, frame = os.path.basename(path)[:-4].rsplit("_", 1)
                videos[split].setdefault((video, label), []).append((int(frame), path))

    # Keep the splits separate: no test video in validation, no held-out person in training
    for key in list(videos["validation"]):
        if key in videos["test"]:
            del videos["validation"][key]
    people = lambda video: set(re.findall(r"id\d+" if video.startswith("id") else r"\d{3}", video))
    held_out = set().union(*[people(v) for s in ["validation", "test"] for v, _ in videos[s]])
    videos["train"] = {k: f for k, f in videos["train"].items() if not people(k[0]) & held_out}

    # Load the frames into memory (evenly spaced frames for training, all frames otherwise)
    X, Y, V = {}, {}, {}
    for split in videos:
        images, labels, ids = [], [], []
        for (video, label), frames in sorted(videos[split].items()):
            frames = sorted(frames)
            if split == "train":
                frames = frames[::max(1, len(frames) // FRAMES_PER_VIDEO)][:FRAMES_PER_VIDEO]
            for _, path in frames:
                images.append(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB))
                labels.append(label)
                ids.append(f"{video}|{label}")
        X[split] = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
        Y[split] = np.array(labels)
        V[split] = np.array(ids)
        print(f"{split}: {len(videos[split])} videos, {len(labels)} frames")

    # Build the network: pretrained backbone, new one-output head, early layers frozen
    model = timm.create_model("efficientnet_b0")
    model.load_state_dict(torch.hub.load_state_dict_from_url(WEIGHTS_URL))
    model.reset_classifier(1)
    model.to(DEVICE)
    frozen = [model.conv_stem, model.bn1] + list(model.blocks[:FREEZE_BLOCKS])
    for layer in frozen:
        layer.requires_grad_(False)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=0.01)
    steps = EPOCHS * (len(Y["train"]) // BATCH_SIZE)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, total_steps=steps)
    history, best_auc = {"loss": [], "val_acc": [], "val_auc": []}, 0

    for epoch in range(EPOCHS):
        model.train()
        for layer in frozen:
            layer.eval()
        order = torch.randperm(len(Y["train"]))
        losses = []
        for b in range(len(order) // BATCH_SIZE):
            idx = order[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
            x = X["train"][idx].to(DEVICE).float() / 255
            y = torch.from_numpy(Y["train"][idx.numpy()]).float().to(DEVICE)
            # Augmentation: mirror, small shift, brightness change, random loss of detail
            flip = torch.rand(len(x), device=DEVICE) < 0.5
            x[flip] = x[flip].flip(3)
            top, left = torch.randint(0, 17, (2,)).tolist()
            x = torch.nn.functional.pad(x, (8, 8, 8, 8), mode="reflect")[:, :, top:top + IMG_SIZE, left:left + IMG_SIZE]
            x = (x * (0.8 + 0.4 * torch.rand(len(x), 1, 1, 1, device=DEVICE))).clamp(0, 1)
            if torch.rand(1) < 0.3:
                small = torch.nn.functional.interpolate(x, size=int(torch.randint(64, 112, (1,))), mode="bilinear")
                x = torch.nn.functional.interpolate(small, size=IMG_SIZE, mode="bilinear")

            loss = torch.nn.functional.binary_cross_entropy_with_logits(model((x - MEAN) / STD)[:, 0], y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())

        # Check on the validation videos and keep the best epoch
        model.eval()
        with torch.no_grad():
            p = np.concatenate([torch.sigmoid(model((b.to(DEVICE).float() / 255 - MEAN) / STD))[:, 0].cpu().numpy()
                                for b in X["validation"].split(64)])
        rank = p.argsort().argsort() + 1
        n1 = Y["validation"].sum()
        auc = (rank[Y["validation"] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(p) - n1))
        history["loss"].append(float(np.mean(losses)))
        history["val_acc"].append(float(np.mean((p >= 0.5) == Y["validation"])))
        history["val_auc"].append(float(auc))
        print(f"epoch {epoch + 1}: loss {history['loss'][-1]:.3f}, "
              f"val accuracy {history['val_acc'][-1]:.3f}, val AUC {auc:.3f}")
        if auc > best_auc:
            best_auc = auc
            best = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Score the best epoch once on the untouched test videos (frame level and majority vote)
    model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        p = np.concatenate([torch.sigmoid(model((b.to(DEVICE).float() / 255 - MEAN) / STD))[:, 0].cpu().numpy()
                            for b in X["test"].split(64)])
    y = Y["test"]
    frame_cm = [[int(np.sum((y == t) & ((p >= 0.5) == g))) for g in (0, 1)] for t in (0, 1)]
    video_cm = [[0, 0], [0, 0]]
    for video in np.unique(V["test"]):
        mask = V["test"] == video
        video_cm[y[mask][0]][int(np.mean(p[mask] >= 0.5) > 0.5)] += 1
    rank = p.argsort().argsort() + 1
    auc = (rank[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum()))
    torch.save({"model": best, "history": history, "frame_cm": frame_cm,
                "video_cm": video_cm, "test_auc": float(auc)}, MODEL_PATH)

# Load the trained classifier and show how it was trained and how well it tested
saved = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
model = timm.create_model("efficientnet_b0", num_classes=1)
model.load_state_dict(saved["model"])
model.to(DEVICE).eval()

plt.figure(figsize=(16, 3.8))
plt.subplot(1, 4, 1)
plt.plot(range(1, len(saved["history"]["loss"]) + 1), saved["history"]["loss"], "o-")
plt.title("Training loss")
plt.xlabel("epoch")
plt.subplot(1, 4, 2)
plt.plot(range(1, len(saved["history"]["loss"]) + 1), saved["history"]["val_acc"], "o-", label="accuracy")
plt.plot(range(1, len(saved["history"]["loss"]) + 1), saved["history"]["val_auc"], "o-", label="AUC")
plt.title("Validation")
plt.xlabel("epoch")
plt.legend()
for n, (key, title) in enumerate([("frame_cm", "Test frames"), ("video_cm", "Test videos (majority vote)")]):
    cm = np.array(saved[key])
    plt.subplot(1, 4, 3 + n)
    plt.imshow(cm, cmap="Blues")
    for t in range(2):
        for g in range(2):
            plt.text(g, t, cm[t, g], ha="center", va="center",
                     color="white" if cm[t, g] > cm.max() / 2 else "black")
    plt.xticks([0, 1], ["real", "fake"])
    plt.yticks([0, 1], ["real", "fake"])
    plt.xlabel("predicted")
    plt.ylabel("true")
    plt.title(f"{title}: {np.trace(cm) / cm.sum():.1%}")
plt.suptitle(f"Step 3: classifier (test frame AUC {saved['test_auc']:.3f})")
plt.tight_layout()
plt.show()

# ===== Step 4: Frame-level prediction =====
# Classify every face crop on its own
FRAME_THRESHOLD = 0.5   # P(fake) at or above this marks the frame as fake

batch = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2)
with torch.no_grad():
    probs = np.concatenate([torch.sigmoid(model((b.to(DEVICE).float() / 255 - MEAN) / STD))[:, 0].cpu().numpy()
                            for b in batch.split(64)])

cols = MAX_SHOWN
rows = int(np.ceil(len(crops) / cols))
plt.figure(figsize=(2 * cols, 2.4 * rows))
for i, (face, p) in enumerate(zip(crops, probs)):
    plt.subplot(rows, cols, i + 1)
    plt.imshow(face)
    plt.title(f"{names[i]}\nP(fake) {p:.2f}", fontsize=8, color="red" if p >= FRAME_THRESHOLD else "green")
    plt.axis("off")
plt.suptitle("Step 4: frame-level prediction")
plt.tight_layout()
plt.show()

# ===== Step 5: Video-level majority vote =====
# Group frames by video (file name without the last _number) and take a majority vote
VIDEO_THRESHOLD = 0.5   # a video is fake if more than this share of its frames is fake

video_of = [re.sub(r"_\d+$", "", os.path.splitext(n)[0]) for n in names]
verdicts = {}
for video in dict.fromkeys(video_of):
    votes = [p >= FRAME_THRESHOLD for p, v in zip(probs, video_of) if v == video]
    share = float(np.mean(votes))
    verdicts[video] = ("FAKE" if share > VIDEO_THRESHOLD else "REAL", share, len(votes))
    print(f"{video}: {sum(votes)}/{len(votes)} frames fake -> {verdicts[video][0]}")

plt.figure(figsize=(8, 1 + 0.6 * len(verdicts)))
plt.barh(list(verdicts), [v[1] for v in verdicts.values()],
         color=["red" if v[0] == "FAKE" else "green" for v in verdicts.values()])
plt.axvline(VIDEO_THRESHOLD, color="black", linestyle="--")
plt.xlim(0, 1)
plt.xlabel("share of frames voted fake")
plt.title("Step 5: video-level majority vote")
plt.tight_layout()
plt.show()

# ===== Step 6: Final result and save =====
# Plot the final result (one row per video) and save it
OUTPUT_NAME = "deepfake_result.png"   # file name inside OUTPUT_DIR
DPI = 150                             # resolution of the saved image

cols = MAX_SHOWN
fig = plt.figure(figsize=(2 * cols, 2.5 * len(verdicts)))
for row, (video, (verdict, share, count)) in enumerate(verdicts.items()):
    members = [i for i, v in enumerate(video_of) if v == video][:cols]
    for col, i in enumerate(members):
        plt.subplot(len(verdicts), cols, row * cols + col + 1)
        plt.imshow(crops[i])
        title = f"P(fake) {probs[i]:.2f}"
        if col == 0:
            title = f"{video}: {verdict} ({share:.0%} of {count})\n" + title
        plt.title(title, fontsize=9, loc="left", color="red" if probs[i] >= FRAME_THRESHOLD else "green")
        plt.axis("off")
plt.tight_layout()

os.makedirs(OUTPUT_DIR, exist_ok=True)
out_path = os.path.join(OUTPUT_DIR, OUTPUT_NAME)
fig.savefig(out_path, dpi=DPI)
plt.show()
print("Saved", out_path)
