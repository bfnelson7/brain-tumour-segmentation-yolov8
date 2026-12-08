from pathlib import Path

from ultralytics import YOLO, settings

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "runs" / "segment" / "train" / "weights" / "best.pt"

settings.update({"datasets_dir": str(ROOT)})


def validate_model(model_path=WEIGHTS):
    model = YOLO(model_path)

    metrics = model.val(data=str(ROOT / "data.yaml"))
    print("validation results\n", metrics)


def inference_on_img(img_path, model_path=WEIGHTS, save_dir=ROOT / "Seg_MRI"):
    model = YOLO(model_path)

    results = model(img_path)

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # model() returns a list of Results, one per input image.
    for i, result in enumerate(results):
        result.save(filename=str(save_dir / f"prediction_{i}.jpg"))

    print(f"Results saved to {save_dir}")


if __name__ == "__main__":
    validate_model()
