from __future__ import annotations

from pathlib import Path

from ultralytics import YOLO #type:ignore


class ModelEvaluator:
    """
    Evaluates trained YOLO model on validation set.
    """

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path

    def evaluate(self, data_config_path: Path, imgsz: int = 640) -> None:
        print(f"[INFO] Evaluating model: {self.model_path}")

        model = YOLO(str(self.model_path))

        metrics = model.val(
            data=str(data_config_path),
            imgsz=imgsz,
        )

        print("[INFO] Evaluation completed")
        print(metrics)