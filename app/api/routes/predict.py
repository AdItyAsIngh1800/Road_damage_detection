from pathlib import Path
import shutil

from fastapi import APIRouter, File, UploadFile, HTTPException

from app.services.inference_service import InferenceService

router = APIRouter()

# Load model once (IMPORTANT)
MODEL_PATH = Path("models/checkpoints/rdd2022_safe_best.pt")

if not MODEL_PATH.exists():
    raise RuntimeError(f"Model not found at {MODEL_PATH}")

inference_service = InferenceService(model_path=MODEL_PATH)

UPLOAD_DIR = Path("outputs/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post("/")
async def predict(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    file_path = UPLOAD_DIR / file.filename

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = inference_service.predict_image(file_path)

        return {
            "status": "success",
            "data": result,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))