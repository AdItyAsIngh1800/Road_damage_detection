from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes.batch_detail import router as batch_detail_router
from app.api.routes.batch_predict import router as batch_predict_router
from app.api.routes.dashboard import router as dashboard_router
from app.api.routes.evaluation import router as evaluation_router
from app.api.routes.health import router as health_router
from app.api.routes.history import router as history_router
from app.api.routes.predict import router as predict_router
from app.api.routes.prediction import router as prediction_router
from app.db.models import detection, prediction
from app.db.session import Base, engine

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Road Damage Detection API",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory="app/static"), name="static")
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")
app.mount("/runs", StaticFiles(directory="runs"), name="runs")

app.include_router(health_router, prefix="/health", tags=["Health"])
app.include_router(predict_router, tags=["Prediction"])
app.include_router(history_router, tags=["History"])
app.include_router(prediction_router, tags=["Prediction Detail"])
app.include_router(dashboard_router, tags=["Dashboard"])
app.include_router(batch_predict_router, tags=["Batch Prediction"])
app.include_router(batch_detail_router, tags=["Batch Detail"])
app.include_router(evaluation_router, tags=["Evaluation"])