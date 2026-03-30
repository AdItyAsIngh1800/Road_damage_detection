from fastapi import APIRouter
from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.db.models.prediction import Prediction

router = APIRouter()


@router.get("/history")
def get_history():
    db: Session = SessionLocal()

    try:
        predictions = db.query(Prediction).order_by(Prediction.id.desc()).limit(20).all()

        return [
            {
                "id": p.id,
                "image_path": p.image_path,
                "output_path": p.output_path,
            }
            for p in predictions
        ]

    finally:
        db.close()