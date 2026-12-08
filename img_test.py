from pathlib import Path

from ultralytics import YOLO, settings

ROOT = Path(__file__).resolve().parent

settings.update({"datasets_dir": str(ROOT)})

model_path = ROOT / "runs" / "segment" / "train" / "weights" / "best.pt"
model = YOLO(model_path)

test_dir = ROOT / "images" / "test"

results = model.predict(
    source=str(test_dir),
    save=True,
    conf=0.5,
    line_width=1,
    project=str(ROOT),
    name="Brain_Seg_test_results",
    exist_ok=True,
)

metrics = model.val(
    data=str(ROOT / "data.yaml"),
    split="test",
    project=str(ROOT),
    name="Brain_Segmentation_eval",
)

print(f"mAP50-95: {metrics.seg.map}")
print(f"mAP50: {metrics.seg.map50}")
print(f"Mean precision: {metrics.seg.mp}")
print(f"Mean recall: {metrics.seg.mr}")
print(f"Per-class precision: {metrics.seg.p}")
print(f"Per-class recall: {metrics.seg.r}")
print(f"Per-class F1: {metrics.seg.f1}")
