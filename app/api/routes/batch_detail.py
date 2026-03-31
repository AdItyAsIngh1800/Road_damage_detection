from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.db.models.prediction import Prediction
from app.db.session import SessionLocal

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


def to_web_path(path: str) -> str:
    if "outputs" in path:
        idx = path.index("outputs")
        return "/" + path[idx:].replace("\\", "/")
    return path


@router.get("/batch/{batch_id}", response_class=HTMLResponse)
def get_batch_detail(request: Request, batch_id: str):
    db: Session = SessionLocal()

    try:
        predictions = (
            db.query(Prediction)
            .filter(Prediction.batch_id == batch_id)
            .order_by(Prediction.id.desc())
            .all()
        )

        if not predictions:
            raise HTTPException(status_code=404, detail="Batch not found")

        items = [
            {
                "id": int(str(p.id)),
                "image_path": to_web_path(str(p.image_path)),
                "output_path": to_web_path(str(p.output_path)),
            }
            for p in predictions
        ]

        return templates.TemplateResponse(
            request,
            "batch_detail.html",
            {
                "request": request,
                "batch_id": batch_id,
                "items": items,
                "count": len(items),
            },
        )

    finally:
        db.close()