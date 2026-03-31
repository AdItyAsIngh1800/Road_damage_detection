from sqlalchemy import Column, Integer, String
from app.db.session import Base


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)

    image_path = Column(String, nullable=False)
    output_path = Column(String, nullable=False)

    # NEW FIELD
    batch_id = Column(String, nullable=True, index=True)