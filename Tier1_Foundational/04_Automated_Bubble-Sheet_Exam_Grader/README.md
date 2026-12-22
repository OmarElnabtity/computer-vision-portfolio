# Automated Bubble-Sheet Exam Grader
 
Grades a batch of phone photos of bubble-sheet exams, solved with classical computer vision (no deep learning). It finds 4 corner markers, flattens each sheet with a homography, applies adaptive thresholding, detects the bubbles and compares the filled ones against an answer key. It gives each student a score and an item analysis (facility per question), replacing slow and error-prone manual marking.
 
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OmarElnabtity/computer-vision-portfolio/blob/main/Tier1_Foundational/04_Automated_Bubble-Sheet_Exam_Grader/Automated_Grader.ipynb)

![demo](docs/demo.gif)
 
## Result
 
Graded `3` sheets · Mean score: `17/20` · Bubble reading accuracy vs. manual marking: `100%`
 
## Pipeline
 
```
photos → 4 corner markers → homography → warpPerspective → adaptive threshold → bubble contours → filled ratio → answer key → score + item analysis
```
 
| Step | What happens |
|---|---|
| 1. Upload | a file dialog loads a batch of photos |
| 2. Homography rectification | 4 solid square markers are found and mapped onto a flat rectangle |
| 3. Adaptive threshold | each pixel is compared with its local neighbourhood, so ink turns white |
| 4. Bubble detection | contours are filtered by size, circularity and aspect ratio |
| 5. Filled-bubble ratio | the fraction of ink inside each bubble is measured |
| 6. Answer key | a question is correct only if the key's bubble is the only one marked |
| 7. Scores and item analysis | score per student and facility (fraction correct) per question |
| 8. Save | the score is written on each graded sheet and saved |
 
## How to run
 
Requires Python 3.12 or newer.
 
```bash
git clone https://github.com/OmarElnabtity/computer-vision-portfolio
cd computer-vision-portfolio/Tier1_Foundational/04_Automated_Bubble-Sheet_Exam_Grader
pip install -r requirements.txt
python main.py
```
 
Select one or more photos in the dialog. Each step is plotted; close its windows to continue. Graded sheets are saved to `outputs/`. To tune step by step, open `Automated_Grader.ipynb` in local Jupyter or VS Code. The file dialog does not work in Google Colab.
 
## Sheet requirements
 
- 4 solid black square markers, one per corner, with all bubbles inside them.
- Set `NUM_QUESTIONS`, `NUM_CHOICES`, `NUM_COLUMNS` (Step 4) and `CHOICES`, `ANSWER_KEY` (Step 6) to match your exam.
- The photo's file name is used as the student name.
 
## Tuning
 
Each step's settings are at the top of its notebook cell (and of its section in `main.py`):
 
| If you see | Change |
|---|---|
| A corner marker is missed | lower `MIN_MARKER_AREA` or `MIN_MARKER_EXTENT` |
| Filled bubbles look hollow | raise `BLOCK_SIZE` |
| Speckles in the background | raise `THRESH_C` |
| Bubbles are missed | lower `MIN_BUBBLE_SIZE` or `MIN_CIRCULARITY` |
| Letters detected as bubbles | raise `MIN_BUBBLE_SIZE` or `MIN_CIRCULARITY` |
| Light marks are missed | lower `FILL_THRESHOLD` |
 
## Limitations
 
- All 4 markers have to be in the frame, and the photo must be upright.
- The detected bubble count must match the sheet layout, otherwise the run stops at Step 4.
- A printed box around the bubbles hides them from contour detection.
- A homography assumes a flat sheet, so creased or curled paper won't be fully flattened.
 
## Project structure
 
```
04_Automated_Bubble-Sheet_Exam_Grader/
├── Automated_Grader.ipynb
├── main.py
├── requirements.txt
├── samples/
├── outputs/
└── docs/
```
 
## Privacy note
 
Don't commit API keys, passwords or personal data. Exam sheets, names and scores are personal data, so `samples/` and `outputs/` are excluded by `.gitignore`. Clear all notebook outputs before committing, because plots and scores are stored inside the notebook. Use only made-up sheets for `docs/demo.gif`.
 
## What I learned
 
Automatic grading needs refinement of the program based on the shape of bubbles, paper outlines, number of columns and answers. It is generaly recommended to add squares at the corners of the page to help the model identify the paper edges.
 
## Built with
 
Python · OpenCV · NumPy · Matplotlib — Computer Vision, MSA University
 