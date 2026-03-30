from pathlib import Path
from typing import Any, Dict, List

from src.inference.predictor import RoadDamagePredictor
from src.common.constants import OUTPUTS_DIR


class InferenceService:
    """
    Handles model loading and inference execution.
    """

    def __init__(self, model_path: Path) -> None:
        self.predictor = RoadDamagePredictor(model_path=model_path)

    def predict_image(self, image_path: Path) -> Dict[str, Any]:
        detections: List[Dict[str, Any]] = self.predictor.predict(image_path)

        output_path = OUTPUTS_DIR / "predictions" / f"{image_path.stem}_api.jpg"

        return {
            "image_path": str(image_path),
            "output_path": str(output_path),
            "detections": detections,
        }