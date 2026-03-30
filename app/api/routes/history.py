from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.db.models.prediction import Prediction

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


@router.get("/history", response_class=HTMLResponse)
def get_history(request: Request, response_type: str = "html"):
    db: Session = SessionLocal()

    try:
        predictions = (
            db.query(Prediction)
            .order_by(Prediction.id.desc())
            .limit(20)
            .all()
        )

        data = [
            {
                "id": p.id,
                "image_path": "/" + p.image_path.replace("\\", "/"),
                "output_path": "/" + p.output_path.replace("\\", "/"),
            }
            for p in predictions
        ]

        if response_type == "json":
            return JSONResponse(content=data)

        return templates.TemplateResponse(
            request,
            "history.html",
            {
                "request": request,
                "predictions": data,
            },
        )

    finally:
        db.close()