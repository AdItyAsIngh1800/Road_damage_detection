from __future__ import annotations

import shutil
from pathlib import Path
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from app.services.batch_inference_service import BatchInferenceService
from app.services.inference_service import InferenceService
from src.common.constants import CANONICAL_MODEL_PATH

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")

MODEL_PATH = CANONICAL_MODEL_PATH

if not MODEL_PATH.exists():
    raise RuntimeError(
        f"Model not found at {MODEL_PATH}. "
        "Expected existing trained run at runs/detect/rdd2022_safe/weights/best.pt"
    )

inference_service = InferenceService(model_path=MODEL_PATH)
batch_inference_service = BatchInferenceService(inference_service=inference_service)

UPLOAD_DIR = Path("outputs/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.get("/batch", response_class=HTMLResponse)
async def batch_home(request: Request):
    return templates.TemplateResponse(
        request,
        "batch_upload.html",
        {"request": request},
    )


@router.post("/predict-batch")
async def predict_batch(
    request: Request,
    files: List[UploadFile] = File(...),
    confidence: float = Form(0.25),
    response_type: str = Form("html"),
):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    saved_paths: List[Path] = []

    try:
        for file in files:
            if not file.filename:
                continue

            file_path = UPLOAD_DIR / file.filename
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

            saved_paths.append(file_path)

        if not saved_paths:
            raise HTTPException(status_code=400, detail="No valid files uploaded")

        results = batch_inference_service.predict_images(
            image_paths=saved_paths,
            confidence=confidence,
        )

        if response_type == "json":
            return JSONResponse(
                content={
                    "status": "success",
                    "count": len(results),
                    "data": results,
                }
            )

        return templates.TemplateResponse(
            request,
            "batch_result.html",
            {
                "request": request,
                "results": results,
                "confidence": confidence,
                "total_images": len(results),
            },
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))