from pathlib import Path
from typing import Any, Dict, List

from src.common.constants import OUTPUTS_DIR
from src.inference.predictor import RoadDamagePredictor
from src.inference.visualizer import PredictionVisualizer


class InferenceService:
    """
    Handles model loading and inference execution.
    """

    def __init__(self, model_path: Path) -> None:
        self.predictor = RoadDamagePredictor(model_path=model_path)
        self.visualizer = PredictionVisualizer()

    def predict_image(self, image_path: Path) -> Dict[str, Any]:
        detections: List[Dict[str, Any]] = self.predictor.predict(image_path)

        output_path = OUTPUTS_DIR / "predictions" / f"{image_path.stem}_api.jpg"

        self.visualizer.draw_detections(
            image_path=image_path,
            detections=detections,
            output_path=output_path,
        )

        return {
            "image_path": str(image_path),
            "output_path": str(output_path),
            "detections": detections,
        }