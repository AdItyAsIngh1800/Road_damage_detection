from fastapi import FastAPI

from app.api.routes.health import router as health_router
from app.api.routes.predict import router as predict_router

app = FastAPI(
    title="Road Damage Detection API",
    version="1.0.0",
)

app.include_router(health_router, prefix="/health", tags=["Health"])
app.include_router(predict_router, prefix="/predict", tags=["Prediction"])