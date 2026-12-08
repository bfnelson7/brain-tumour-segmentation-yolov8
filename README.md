# Brain Tumour Segmentation from MRI

Instance segmentation and classification of three brain tumour types in MRI scans using YOLOv8, trained on a laptop CPU.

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

The nano variant was not a default. Training ran on CPU and took 16.4 hours for 30 epochs, which is the constraint the whole design sits inside. The intended deployment setting is a hospital without dedicated GPU hardware, and a model that cannot be trained or served on ordinary machines does not reach the people it is for. The question this answers is whether the smallest variant is good enough, not how high accuracy can be pushed.

Full hyperparameters are in `results/args.yaml` and the per-epoch history in `results/results.csv`.

## Results

On the validation set at epoch 30, from `results/results.csv`:

| Metric | Mask | Box |
|---|---|---|
| Precision | 0.904 | 0.915 |
| Recall | 0.850 | 0.844 |
| mAP50 | 0.925 | 0.924 |
| mAP50-95 | 0.652 | 0.659 |

Per class on the held-out test set:

| Class | Precision | Recall |
|---|---|---|
| Glioma | 85.7% | 76.1% |
| Meningioma | 93.6% | 98.3% |
| Pituitary | 90.8% | 92.9% |

Averaging those per-class figures without weighting by frequency gives precision 90.0% and recall 89.1%, which is the headline pair quoted for this project.

Training curves, precision-recall curves, confusion matrices, and a ground truth against prediction comparison are in `figures/`.

## Where it falls short

Glioma recall is 76%, so roughly a quarter are missed. In a diagnostic aid a false negative costs far more than a false positive, which makes this the number that matters and the one that is weakest. Gliomas have the most diffuse boundaries of the three classes and my own annotations were least confident there, so I expect the ceiling sits in the labels rather than the architecture.

Mask mAP50-95 of 0.652 against mAP50 of 0.925 points the same way. The model finds the tumour reliably and places its boundary loosely, which is the signature of noisy masks rather than an underpowered model.

Two things would separate those explanations. Having the annotations reviewed by someone with clinical imaging training would establish how much of the error is mine. Training a larger YOLOv8 variant on the same labels would establish how much is the model. Without both, the honest statement is that 76% glioma recall is a floor on this dataset as annotated, not a property of the method.

A third limitation is the single run. Every figure here comes from one training run with `seed: 0`, so none of them carry an error bar. At 16.4 hours per run on CPU, repeated runs were not available to me.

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
figures/               training curves, PR curves, confusion matrices, predictions
results/results.csv    per-epoch metrics from the training run
results/args.yaml      full hyperparameter record
```

## Context

Built as coursework for the Computer Vision and Artificial Intelligence module of an MSc in Data Analytics at the Berlin School of Business and Innovation, 2026.
