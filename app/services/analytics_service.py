from collections import Counter
from typing import Dict, List

from sqlalchemy.orm import Session

from app.db.models.detection import Detection
from app.db.models.prediction import Prediction


class AnalyticsService:
    def __init__(self, db: Session):
        self.db = db

    def get_summary(self) -> Dict:
        predictions_count = self.db.query(Prediction).count()
        detections = self.db.query(Detection).all()

        total_detections = len(detections)

        class_counts = Counter(int(str(d.class_id)) for d in detections)

        confidence_values: List[float] = [float(str(d.confidence)) for d in detections]

        avg_confidence: float = (
            sum(confidence_values) / len(confidence_values)
            if confidence_values
            else 0.0
        )

        return {
            "total_predictions": int(predictions_count),
            "total_detections": total_detections,
            "class_distribution": dict(class_counts),
            "avg_confidence": round(float(avg_confidence), 3),
        }