from pathlib import Path
from typing import Any, Dict

from sqlalchemy.orm import Session

from app.db.models.detection import Detection
from app.db.models.prediction import Prediction
from app.db.session import SessionLocal
from src.common.constants import OUTPUTS_DIR
from src.inference.predictor import RoadDamagePredictor
from src.inference.visualizer import PredictionVisualizer


class InferenceService:
    def __init__(self, model_path: Path) -> None:
        self.predictor = RoadDamagePredictor(model_path=model_path)
        self.visualizer = PredictionVisualizer()

    def predict_image(
        self,
        image_path: Path,
        confidence: float = 0.25,
        batch_id: str | None = None,
    ) -> Dict[str, Any]:
        detections = self.predictor.predict_with_conf(image_path, confidence)

        output_path = OUTPUTS_DIR / "predictions" / f"{image_path.stem}_api.jpg"

        self.visualizer.draw_detections(
            image_path=image_path,
            detections=detections,
            output_path=output_path,
        )

        db: Session = SessionLocal()

        try:
            prediction = Prediction(
                image_path=str(image_path),
                output_path=str(output_path),
                batch_id=batch_id,
            )
            db.add(prediction)
            db.commit()
            db.refresh(prediction)

            for det in detections:
                bbox = det["bbox"]

                detection = Detection(
                    prediction_id=prediction.id,
                    class_id=det["class_id"],
                    confidence=det["confidence"],
                    x1=bbox["x1"],
                    y1=bbox["y1"],
                    x2=bbox["x2"],
                    y2=bbox["y2"],
                )
                db.add(detection)

            db.commit()

        finally:
            db.close()

        outputs_root = Path("outputs").resolve()
        output_relative = output_path.resolve().relative_to(outputs_root)
        input_relative = image_path.resolve().relative_to(outputs_root)

        summary: Dict[str, int] = {}
        for det in detections:
            name = det["class_name"]
            summary[name] = summary.get(name, 0) + 1

        return {
            "image_path": f"/outputs/{input_relative.as_posix()}",
            "output_path": f"/outputs/{output_relative.as_posix()}",
            "detections": detections,
            "confidence": confidence,
            "summary": summary,
            "batch_id": batch_id,
            "prediction_id": int(str(prediction.id)),
        }