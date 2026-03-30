from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Fix imports when running script directly
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.constants import OUTPUTS_DIR
from src.inference.predictor import RoadDamagePredictor
from src.inference.visualizer import PredictionVisualizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run road damage prediction on a single image.")
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(PROJECT_ROOT / "runs" / "detect" / "rdd2022_safe" / "weights" / "best.pt"),
        help="Path to trained YOLO model",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    if not image_path.is_file():
        raise ValueError(
            f"Expected a single image file, but got: {image_path}. "
            "Pass a file path like data/raw/val/images/000001.jpg"
        )
    model_path = Path(args.model)

    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    predictor = RoadDamagePredictor(
        model_path=model_path,
        confidence_threshold=args.conf,
    )
    visualizer = PredictionVisualizer()

    detections = predictor.predict(image_path=image_path, imgsz=args.imgsz)

    output_path = OUTPUTS_DIR / "predictions" / f"{image_path.stem}_pred.jpg"
    visualizer.draw_detections(
        image_path=image_path,
        detections=detections,
        output_path=output_path,
    )

    print("=" * 80)
    print("ROAD DAMAGE PREDICTION RESULT")
    print("=" * 80)
    print(f"Input image: {image_path}")
    print(f"Model used: {model_path}")
    print(f"Detections found: {len(detections)}")
    print(f"Output image saved to: {output_path}")
    print("-" * 80)

    if not detections:
        print("No detections found.")
    else:
        for idx, detection in enumerate(detections, start=1):
            bbox = detection["bbox"]
            print(
                f"{idx}. {detection['class_name']} "
                f"(class_id={detection['class_id']}, conf={detection['confidence']}) "
                f"bbox=({bbox['x1']}, {bbox['y1']}, {bbox['x2']}, {bbox['y2']})"
            )

    print("=" * 80)


if __name__ == "__main__":
    main()