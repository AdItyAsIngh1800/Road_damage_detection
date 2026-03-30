from sqlalchemy import Column, Integer, Float, ForeignKey
from app.db.session import Base


class Detection(Base):
    __tablename__ = "detections"

    id = Column(Integer, primary_key=True, index=True)

    prediction_id = Column(Integer, ForeignKey("predictions.id"))

    class_id = Column(Integer)
    confidence = Column(Float)

    x1 = Column(Integer)
    y1 = Column(Integer)
    x2 = Column(Integer)
    y2 = Column(Integer)