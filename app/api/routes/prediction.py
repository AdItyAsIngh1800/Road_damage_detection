from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.db.models.prediction import Prediction
from app.db.models.detection import Detection

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


def to_web_output_url(path_str: str) -> str:
    from pathlib import Path

    normalized = Path(path_str.replace("\\", "/"))
    parts = normalized.parts

    if "outputs" in parts:
        idx = parts.index("outputs")
        return "/outputs/" + "/".join(parts[idx + 1 :])

    return "/" + path_str.replace("\\", "/")


@router.get("/prediction/{prediction_id}", response_class=HTMLResponse)
def get_prediction_detail(request: Request, prediction_id: int):
    db: Session = SessionLocal()

    try:
        prediction = db.query(Prediction).filter(Prediction.id == prediction_id).first()

        if not prediction:
            raise HTTPException(status_code=404, detail="Prediction not found")

        detections = db.query(Detection).filter(
            Detection.prediction_id == prediction_id
        ).all()

        return templates.TemplateResponse(
            request,
            "detail.html",
            {
                "request": request,
                "prediction": {
                    "id": int(str(prediction.id)),
                    "image_path": to_web_output_url(str(prediction.image_path)),
                    "output_path": to_web_output_url(str(prediction.output_path)),
                },
                "detections": [
                    {
                        "class_id": d.class_id,
                        "confidence": d.confidence,
                        "bbox": {
                            "x1": d.x1,
                            "y1": d.y1,
                            "x2": d.x2,
                            "y2": d.y2,
                        },
                    }
                    for d in detections
                ],
            },
        )

    finally:
        db.close()