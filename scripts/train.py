from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.trainer import ModelTrainer


def main() -> None:
    data_config_path = PROJECT_ROOT / "configs" / "data.yaml"

    trainer = ModelTrainer(
        data_config_path=data_config_path,
        model_path="yolov8s.pt",
    )

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    model_path = trainer.train(
        experiment_name="rdd2022_baseline",
        epochs=20,
        imgsz=640,
        batch=16,
        device=device,
    )

    print(f"[INFO] Final model available at: {model_path}")


if __name__ == "__main__":
    main()