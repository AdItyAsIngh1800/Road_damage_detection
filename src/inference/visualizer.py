from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import cv2


class PredictionVisualizer:
    """
    Draws bounding boxes and labels on images.
    """

    def draw_detections(
        self,
        image_path: Path,
        detections: List[Dict[str, Any]],
        output_path: Path,
    ) -> Path:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")

        for detection in detections:
            bbox = detection["bbox"]
            class_name = detection["class_name"]
            confidence = detection["confidence"]

            x1 = bbox["x1"]
            y1 = bbox["y1"]
            x2 = bbox["x2"]
            y2 = bbox["y2"]

            label = f"{class_name}: {confidence:.2f}"

            # Bounding box
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Label background
            (text_width, text_height), _ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                1,
            )

            label_y1 = max(y1 - text_height - 10, 0)
            label_y2 = max(y1, text_height + 10)

            cv2.rectangle(
                image,
                (x1, label_y1),
                (x1 + text_width + 8, label_y2),
                (0, 255, 0),
                -1,
            )

            # Label text
            cv2.putText(
                image,
                label,
                (x1 + 4, max(y1 - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), image)
        return output_path
    