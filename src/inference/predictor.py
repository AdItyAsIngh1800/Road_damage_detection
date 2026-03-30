from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from ultralytics import YOLO  # type: ignore

from src.common.constants import CLASS_ID_TO_NAME, DEFAULT_CONFIDENCE_THRESHOLD


class RoadDamagePredictor:
    """
    Reusable inference wrapper for YOLO road damage detection.
    """

    def __init__(self, model_path: Path, confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD) -> None:
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.model = YOLO(str(model_path))

    def predict(self, image_path: Path, imgsz: int = 640) -> List[Dict[str, Any]]:
        """
        Run inference on a single image and return structured detections.
        """
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        if not image_path.is_file():
            raise ValueError(
                f"Expected a single image file, but got: {image_path}. "
                "Use an image path like data/raw/val/images/000001.jpg"
            )

        results = self.model.predict(
            source=str(image_path),
            conf=self.confidence_threshold,
            imgsz=imgsz,
            verbose=False,
        )

        detections: List[Dict[str, Any]] = []

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                detections.append(
                    {
                        "class_id": cls_id,
                        "class_name": CLASS_ID_TO_NAME.get(cls_id, f"unknown_{cls_id}"),
                        "confidence": round(conf, 4),
                        "bbox": {
                            "x1": int(x1),
                            "y1": int(y1),
                            "x2": int(x2),
                            "y2": int(y2),
                        },
                    }
                )

        return detections

    def predict_with_conf(self, image_path: Path, conf: float, imgsz: int = 640) -> List[Dict[str, Any]]:
        """
        Run inference with a one-time confidence override.
        """
        original_conf = self.confidence_threshold
        self.confidence_threshold = conf

        try:
            detections = self.predict(image_path, imgsz)
        finally:
            self.confidence_threshold = original_conf

        return detections