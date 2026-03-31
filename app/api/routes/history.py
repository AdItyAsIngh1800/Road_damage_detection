from collections import defaultdict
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
            .limit(50)
            .all()
        )

        normalized_predictions = [
            {
                "id": int(str(p.id)),
                "batch_id": str(p.batch_id) if p.batch_id is not None else None,
                "image_path": to_web_output_url(str(p.image_path)),
                "output_path": to_web_output_url(str(p.output_path)),
            }
            for p in predictions
        ]

        grouped = defaultdict(list)
        for pred in normalized_predictions:
            key = pred["batch_id"] if pred["batch_id"] else f"single-{pred['id']}"
            grouped[key].append(pred)

        if response_type == "json":
            return JSONResponse(
                content={
                    "groups": dict(grouped)
                }
            )

        return templates.TemplateResponse(
            request,
            "history.html",
            {
                "request": request,
                "groups": dict(grouped),
            },
        )

    finally:
        db.close()