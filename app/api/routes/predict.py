from pathlib import Path
import shutil

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from app.services.inference_service import InferenceService

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")

MODEL_PATH = Path("models/checkpoints/rdd2022_safe_best.pt")

if not MODEL_PATH.exists():
    raise RuntimeError(f"Model not found at {MODEL_PATH}")

inference_service = InferenceService(model_path=MODEL_PATH)

UPLOAD_DIR = Path("outputs/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {"request": request},
    )


@router.post("/predict")
async def predict(
    request: Request,
    file: UploadFile = File(...),
    confidence: float = Form(0.25),
    response_type: str = Form("html"),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    file_path = UPLOAD_DIR / file.filename

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = inference_service.predict_image(file_path, confidence)

        if response_type == "json":
            return JSONResponse(
                content={
                    "status": "success",
                    "data": result,
                }
            )

        return templates.TemplateResponse(
            request,
            "result.html",
            {
                "request": request,
                "input_image": result["image_path"],
                "output_image": result["output_path"],
                "detections": result["detections"],
                "confidence": result["confidence"],
                "summary": result["summary"],
            },
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))