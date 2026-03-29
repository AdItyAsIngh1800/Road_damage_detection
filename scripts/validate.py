from __future__ import annotations

import sys
from pathlib import Path

# Fix imports
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.evaluator import ModelEvaluator


def main() -> None:
    data_config_path = PROJECT_ROOT / "configs" / "data.yaml"

    # You can change this path later
    model_path = PROJECT_ROOT / "runs" / "detect" / "rdd2022_safe" / "weights" / "best.pt"

    evaluator = ModelEvaluator(model_path=model_path)

    evaluator.evaluate(data_config_path=data_config_path)


if __name__ == "__main__":
    main()