from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

from ultralytics import YOLO  # type: ignore

from src.common.constants import CANONICAL_MODEL_PATH, PROJECT_ROOT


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
        experiment_name: str = "rdd2022_baseline",
        epochs: int = 20,
        imgsz: int = 640,
        batch: int = 16,
        device: str = "auto",
    ) -> Path:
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

        run_dir = self.output_dir / experiment_name
        best_weights = run_dir / "weights" / "best.pt"

        if not best_weights.exists():
            raise FileNotFoundError(f"Best weights not found after training: {best_weights}")

        CANONICAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_weights, CANONICAL_MODEL_PATH)

        print(f"[INFO] Training completed for experiment: {experiment_name}")
        print(f"[INFO] Canonical model saved to: {CANONICAL_MODEL_PATH}")

        return CANONICAL_MODEL_PATH