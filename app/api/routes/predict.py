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
    response_type: str = Form("html"),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    file_path = UPLOAD_DIR / file.filename

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = inference_service.predict_image(file_path)

        if response_type == "json":
            return JSONResponse(
                content={
                    "status": "success",
                    "data": result,
                }
            )

        output_relative = "/" + result["output_path"].replace("\\", "/")
        input_relative = "/" + result["image_path"].replace("\\", "/")

        return templates.TemplateResponse(
            request,
            "result.html",
            {
                "request": request,
                "input_image": input_relative,
                "output_image": output_relative,
                "detections": result["detections"],
            },
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))