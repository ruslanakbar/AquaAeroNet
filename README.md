# YOLO MC-Dropout Demo

This work contains Colab notebook that shows how to add Monte Carlo (MC) Dropout into a YOLOv8 object-detection model to get uncertainty estimates alongside your usual detections. You’ll learn how to pull down pre-trained models & data, inject dropout at inference, run multiple stochastic forward passes, and visualize both performance and per-object uncertainty.

---

##  Setup

1. **Fetch models & data**  
   ```bash
   bash download_models.sh

This downloads the entire yolotest/ folder (models, YAML, test/ & valid/ images) into your Colab VM.

Or run the first notebook cell
If you prefer not to run a shell script, the very first cell in the notebook does the same thing via gdown --folder ….

Install dependencies
Each notebook cell that needs a library will install it on the fly (e.g. ultralytics, PyYAML, pandas, torch). No extra steps required.


📝 Project Overview
Baseline vs. MC-Dropout YOLO

Baseline: A standard YOLOv8 model that emits a single confidence score per detection.

MC-Dropout: We rewire YOLO’s detection head to keep dropout active at inference time. By running 𝑛 stochastic forward passes and collecting the per-object confidence scores, we can compute:

Mean confidence (same as baseline’s score, averaged)

Uncertainty (standard deviation across passes)

==============================================================================

-> Why Uncertainty Matters??


1. Helps flag low-confidence / ambiguous detections

2. Crucial for safety-critical applications (e.g. SAR drone detecting people in water)

3. Enables downstream systems to decide when to re-scan or hand off to a human operator


=================================================================================

KEY STEPS IN THE NOTEBOOK



Download assets (models + data)

Load class names from data.yaml

Load YOLO models (baseline_model = YOLO(...), dropout_model = YOLO(...))

Inject MC Dropout into the detection head (override its forward with a dropout-preserving version)

Run validation on the valid/ split to compare mAP and uncertainty metrics

Visualize results:

Precision-Recall curves

Uncertainty histograms

Per-image heatmaps of uncertainty


=================================================================================


Code Snippet Explanations

1. Download script (download_models.sh)
bash
Copy
Edit
#!/usr/bin/env bash
pip install --quiet gdown
gdown --folder https://drive.google.com/drive/folders/1yPL6i7XtH8KUtSB0QECxNQGbdA8HcAHu -O yolotest
Purpose: Grabs your entire yolotest/ Drive folder in one go.


=================================================================================



2. First notebook cell (Colab)
python
Copy
Edit
!pip install --quiet gdown
!gdown --folder https://drive.google.com/drive/folders/... -O yolotest
Accomplishes the same as the shell script, but inline in Python.


=================================================================================


3. Loading models & classes
python
Copy
Edit
import yaml
from ultralytics import YOLO

# Load class names
with open("yolotest/data.yaml") as f:
    class_names = yaml.safe_load(f)["names"]

# Load YOLO models
baseline_model = YOLO("yolotest/base_best.pt")
dropout_model  = YOLO("yolotest/dropout_best.pt")
What it does:


Instantiates two YOLOv8 models: one standard, one with MC-Dropout enabled.


=================================================================================

4. Evaluating & comparing
python
Copy
Edit
baseline_metrics  = baseline_model.val(data="yolotest/data.yaml", split="val")
dropout_metrics   = dropout_model.val(data="yolotest/data.yaml", split="val")
Goal: Compare mAP, precision, recall for both models on the validation split.






####Feel free to tweak any paths or parameters—everything lives under yolotest/, and this README should give you a clear roadmap for each section of the workflow. Happy detecting (and quantifying your uncertainty)!





