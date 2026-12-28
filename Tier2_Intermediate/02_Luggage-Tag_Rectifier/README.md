# Luggage-Tag Rectifier

Takes a batch of angled luggage-tag photos, flattens each tag with a homography, then applies gray-world white balance and CLAHE. The goal is to reduce perspective distortion and harsh sun/shadow lighting before any OCR step.

![demo](docs/demo.gif)

## Result

TODO after your run: e.g. "Rectified X of Y tag photos".

## How to run

```bash
git clone https://github.com/<username>/<repo>
cd <repo>/02_Luggage-Tag_Rectifier
pip install -r requirements.txt
python main.py
```

A file window opens: select one or more photos. Results are saved in `outputs/`.
To tune step by step, run `jupyter notebook tag_rectifier_counter.ipynb`.

Requires Python 3.10 to 3.13 with Tkinter, on a local machine (the file window does not work in Colab or on a remote server).

## Privacy

Do not commit real tags that show names, addresses, phone numbers, booking codes or barcodes. Use a mock tag for the demo.

## What I learned

TODO: two sentences in your own words.

## Built with

Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
