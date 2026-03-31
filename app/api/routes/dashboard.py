from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.services.analytics_service import AnalyticsService

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


CLASS_ID_TO_NAME = {
    0: "Longitudinal Crack",
    1: "Transverse Crack",
    2: "Alligator Crack",
    3: "Other Corruption",
    4: "Pothole",
}


@router.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request):
    db: Session = SessionLocal()

    try:
        service = AnalyticsService(db)
        data = service.get_summary()

        # convert class ids to names
        class_data = {
            CLASS_ID_TO_NAME.get(int(k), str(k)): v
            for k, v in data["class_distribution"].items()
        }

        return templates.TemplateResponse(
            request,
            "dashboard.html",
            {
                "request": request,
                "total_predictions": data["total_predictions"],
                "total_detections": data["total_detections"],
                "avg_confidence": data["avg_confidence"],
                "class_labels": list(class_data.keys()),
                "class_values": list(class_data.values()),
            },
        )

    finally:
        db.close()