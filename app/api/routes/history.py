from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.db.models.prediction import Prediction
from app.db.session import SessionLocal

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


def to_web_output_url(path_str: str) -> str:
    """
    Convert stored DB path into a browser-safe /outputs/... URL.
    Works for both:
    - relative paths like outputs/predictions/file.jpg
    - absolute paths like /Users/.../road_damage_app/outputs/predictions/file.jpg
    """
    normalized = Path(path_str.replace("\\", "/"))

    parts = normalized.parts
    if "outputs" in parts:
        outputs_index = parts.index("outputs")
        relative_parts = parts[outputs_index + 1 :]
        return "/outputs/" + "/".join(relative_parts)

    return "/" + path_str.replace("\\", "/")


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
                "image_path": to_web_output_url(p.image_path),
                "output_path": to_web_output_url(p.output_path),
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