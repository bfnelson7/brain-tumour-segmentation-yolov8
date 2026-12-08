# Brain Tumour Segmentation from MRI

Instance segmentation and classification of three brain tumour types in MRI scans using YOLOv8n-seg. Mask mAP50 of 0.927 on a held-out test set, trained on a laptop CPU.

## Problem

Brain tumour diagnosis from MRI depends on expert reading, and in settings with few radiologists that creates delay at the point where early detection matters most. This project segments and classifies three tumour types at pixel level, producing a mask rather than a label, so the output is a decision aid a clinician can inspect rather than a verdict they have to trust.

## Data

3,064 MRI images from a public Kaggle dataset, in three classes: glioma, meningioma and pituitary. Healthy scans are included so the model is exposed to negative examples rather than learning that every scan contains a tumour.

| Split | Images |
|---|---|
| Train | 2,145 |
| Validation | 613 |
| Test | 306 |

Annotation was done by hand in CVAT using polygonal masks rather than bounding boxes, then exported to YOLO segmentation format through Roboflow. Tumour boundaries are irregular, and a box around a glioma includes a large amount of healthy tissue, which weakens the training signal for exactly the class that is hardest to segment.

## Approach

YOLOv8n-seg, fine tuned from the pretrained checkpoint. 30 epochs, 640 pixel input, batch size 32.

The nano variant was not a default. Training ran on CPU and took 16.4 hours, which is the constraint the whole design sits inside. The intended deployment setting is a hospital without dedicated GPU hardware, and a model that cannot be trained or served on ordinary machines does not reach the people it is for. The question this answers is whether the smallest variant is good enough, not how high accuracy can be pushed.

Full hyperparameters are in `results/args.yaml` and the per-epoch history in `results/results.csv`.

## Results

Evaluated on the held-out test set of 306 images. Segmentation average precision at IoU 0.5:

| Class | mAP50 |
|---|---|
| Glioma | 0.833 |
| Meningioma | 0.980 |
| Pituitary | 0.968 |
| All classes | 0.927 |

![Precision-recall curve by class](figures/mask_pr_curve.png)

On the validation set at epoch 30, from `results/results.csv`:

| Metric | Mask | Box |
|---|---|---|
| Precision | 0.904 | 0.915 |
| Recall | 0.850 | 0.844 |
| mAP50 | 0.925 | 0.924 |
| mAP50-95 | 0.652 | 0.659 |

Losses fall and metrics rise across all 30 epochs, with validation tracking training throughout and no sign of the two curves separating.

![Training and validation curves](figures/training_curves.png)

## What the output looks like

Ground truth masks first, model predictions second, on the same images.

![Ground truth annotations](figures/predictions_ground_truth.jpg)

![Model predictions with confidence scores](figures/predictions_model.jpg)

Confidence scores run from 0.37 to 0.9, and one image in the panel receives no detection at all. Both are left visible rather than replaced with a cleaner selection.

## Where it falls short

Every weakness in this model is glioma, and it runs in both directions at once.

![Normalised confusion matrix](figures/confusion_matrix_normalized.png)

Gliomas are missed. 15% of true gliomas are predicted as background, meaning no detection at all. In a diagnostic aid a missed tumour costs far more than a false alarm, so this is the number that matters most and it is the worst one here.

Gliomas are also seen where they are not. Of all false positive detections, 71% are glioma predictions against background, against 19% pituitary and 10% meningioma. Glioma mAP50 of 0.833 sits well below the 0.980 and 0.968 of the other two classes for this reason rather than through any single failure mode.

My read is that the ceiling is in the labels rather than the architecture. Gliomas have the most diffuse boundaries of the three classes and my own annotations were least confident there, which would produce exactly this pattern: an uncertain class boundary makes the model both hesitant on true cases and loose on background.

Mask mAP50-95 of 0.652 against mAP50 of 0.925 points the same way. The model finds tumours reliably and places their boundaries loosely, which is the signature of noisy masks rather than an underpowered model.

Two things would separate those explanations. Having the annotations reviewed by someone with clinical imaging training would establish how much of the error is mine. Training a larger YOLOv8 variant on the same labels would establish how much is the model. Without both, the honest statement is that glioma performance is a floor on this dataset as annotated, not a property of the method.

One further limitation. Every figure here comes from a single run with `seed: 0`, so none of them carry an error bar. At 16.4 hours per run on CPU, repeated runs were not available to me.

## Running this

Requires Python 3.12 and Ultralytics 8.3 or later. Earlier versions do not accept all the arguments recorded in `results/args.yaml`.

```
pip install -r requirements.txt
python train_MRI.py
python img_test.py
```

The dataset is not committed. Obtain it from Kaggle, annotate or export the segmentation masks, and arrange it in the repository root as below.

```
images/train   labels/train
images/val     labels/val
images/test    labels/test
```

Expect a long training run on CPU. Reduce `epochs` in `train_MRI.py` first if you only want to confirm the pipeline works.

## Repository contents

```
data.yaml              dataset configuration and class names
train_MRI.py           fine tuning run
test_MRI.py            validation and single image inference
img_test.py            batch inference over the test set and segmentation metrics
figures/               PR curve, training curves, predictions, confusion matrix
results/results.csv    per-epoch metrics from the training run
results/args.yaml      full hyperparameter record
```

## Context

Built as coursework for the Computer Vision and Artificial Intelligence module of an MSc in Data Analytics at the Berlin School of Business and Innovation, 2026.
