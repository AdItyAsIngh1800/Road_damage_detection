from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.services.evaluation_service import EvaluationService

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


@router.get("/evaluation", response_class=HTMLResponse)
def evaluation_dashboard(request: Request):
    service = EvaluationService()

    assets = service.get_assets()
    metrics = service.get_metrics()

    return templates.TemplateResponse(
        request,
        "evaluation.html",
        {
            "request": request,
            **assets,
            **metrics,
        },
    )