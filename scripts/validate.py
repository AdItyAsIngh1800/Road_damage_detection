from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.constants import CANONICAL_MODEL_PATH
from src.training.evaluator import ModelEvaluator


def main() -> None:
    data_config_path = PROJECT_ROOT / "configs" / "data.yaml"
    model_path = CANONICAL_MODEL_PATH

    if not model_path.exists():
        raise FileNotFoundError(
            f"Canonical model not found: {model_path}. Run training first or copy best.pt there."
        )

    evaluator = ModelEvaluator(model_path=model_path)
    evaluator.evaluate(data_config_path=data_config_path)


if __name__ == "__main__":
    main()