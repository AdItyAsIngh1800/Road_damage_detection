from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from app.services.inference_service import InferenceService


class BatchInferenceService:
    def __init__(self, inference_service: InferenceService) -> None:
        self.inference_service = inference_service

    def predict_images(
        self,
        image_paths: List[Path],
        confidence: float = 0.25,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []

        for image_path in image_paths:
            result = self.inference_service.predict_image(
                image_path=image_path,
                confidence=confidence,
            )
            results.append(result)

        return results