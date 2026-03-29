from __future__ import annotations

from pathlib import Path
from typing import Optional

from ultralytics import YOLO #type:ignore

from src.common.constants import PROJECT_ROOT


class ModelTrainer:
    """
    Handles training of YOLO models for road damage detection.
    """

    def __init__(
        self,
        data_config_path: Path,
        model_path: str = "yolov8s.pt",
        output_dir: Optional[Path] = None,
    ) -> None:
        self.data_config_path = data_config_path
        self.model_path = model_path
        self.output_dir = output_dir or (PROJECT_ROOT / "runs" / "detect")

    def train(
        self,
        experiment_name: str = "rdd2022_exp",
        epochs: int = 20,
        imgsz: int = 640,
        batch: int = 16,
        device: str = "auto",
    ) -> None:
        print(f"[INFO] Starting training: {experiment_name}")
        print(f"[INFO] Using model: {self.model_path}")

        model = YOLO(self.model_path)

        model.train(
            data=str(self.data_config_path),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            project=str(self.output_dir),
            name=experiment_name,
            exist_ok=True,
        )

        print(f"[INFO] Training completed for experiment: {experiment_name}")