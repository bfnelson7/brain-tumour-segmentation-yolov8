from pathlib import Path

from ultralytics import YOLO, settings

ROOT = Path(__file__).resolve().parent


settings.update({"datasets_dir": str(ROOT)})


def main():
    model = YOLO("yolov8n-seg.pt")

    model.train(
        data=str(ROOT / "data.yaml"),
        epochs=30,
        imgsz=640,
        batch=32,
    )


if __name__ == "__main__":
    main()
