from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from src.common.constants import (
    CLASS_ID_TO_NAME,
    SANITY_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
    TRAIN_DIR,
    VAL_DIR,
)


@dataclass
class ValidationResult:
    split_name: str
    total_images: int = 0
    total_labels: int = 0
    missing_images: List[str] = field(default_factory=list)
    missing_labels: List[str] = field(default_factory=list)
    empty_labels: List[str] = field(default_factory=list)
    invalid_labels: List[str] = field(default_factory=list)
    class_counts: Dict[int, int] = field(default_factory=lambda: {i: 0 for i in CLASS_ID_TO_NAME.keys()})

    def to_summary_text(self) -> str:
        lines = [
            f"Split: {self.split_name}",
            f"Total images: {self.total_images}",
            f"Total label files: {self.total_labels}",
            f"Missing images for label files: {len(self.missing_images)}",
            f"Missing labels for image files: {len(self.missing_labels)}",
            f"Empty label files: {len(self.empty_labels)}",
            f"Invalid label rows/files: {len(self.invalid_labels)}",
            "Class counts:",
        ]
        for class_id, class_name in CLASS_ID_TO_NAME.items():
            lines.append(f"  {class_id} ({class_name}): {self.class_counts[class_id]}")
        return "\n".join(lines)


class DatasetValidator:
    """
    Validates YOLO-style dataset structure for train/val splits.

    Expected structure:
    data/raw/<split>/images
    data/raw/<split>/labels
    """

    def __init__(self) -> None:
        self.split_dirs = {
            "train": TRAIN_DIR,
            "val": VAL_DIR,
        }

    def validate_all(self) -> Dict[str, ValidationResult]:
        results: Dict[str, ValidationResult] = {}

        for split_name, split_dir in self.split_dirs.items():
            results[split_name] = self._validate_split(split_name, split_dir)

        return results

    def _validate_split(self, split_name: str, split_dir: Path) -> ValidationResult:
        result = ValidationResult(split_name=split_name)

        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"

        if not images_dir.exists():
            result.invalid_labels.append(f"{split_name}: missing images directory -> {images_dir}")
            return result

        if not labels_dir.exists():
            result.invalid_labels.append(f"{split_name}: missing labels directory -> {labels_dir}")
            return result

        image_files = sorted(
            [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS]
        )
        label_files = sorted([p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"])

        result.total_images = len(image_files)
        result.total_labels = len(label_files)

        image_stems = {p.stem: p for p in image_files}
        label_stems = {p.stem: p for p in label_files}

        # Images without labels
        for stem, image_path in image_stems.items():
            if stem not in label_stems:
                result.missing_labels.append(str(image_path))

        # Labels without images
        for stem, label_path in label_stems.items():
            if stem not in image_stems:
                result.missing_images.append(str(label_path))

        # Validate label file contents
        for stem, label_path in label_stems.items():
            if stem not in image_stems:
                # already captured as missing image; skip detailed validation
                continue

            self._validate_label_file(label_path, result)

        return result

    def _validate_label_file(self, label_path: Path, result: ValidationResult) -> None:
        try:
            raw_text = label_path.read_text(encoding="utf-8").strip()
        except Exception as exc:
            result.invalid_labels.append(f"{label_path}: failed to read file ({exc})")
            return

        if not raw_text:
            result.empty_labels.append(str(label_path))
            return

        lines = raw_text.splitlines()

        for line_number, line in enumerate(lines, start=1):
            stripped = line.strip()

            if not stripped:
                continue

            parts = stripped.split()

            if len(parts) != 5:
                result.invalid_labels.append(
                    f"{label_path}: line {line_number} has {len(parts)} values, expected 5 -> '{stripped}'"
                )
                continue

            class_id_text, x_center_text, y_center_text, width_text, height_text = parts

            # Validate class id
            try:
                class_id = int(class_id_text)
            except ValueError:
                result.invalid_labels.append(
                    f"{label_path}: line {line_number} has non-integer class id -> '{class_id_text}'"
                )
                continue

            if class_id not in CLASS_ID_TO_NAME:
                result.invalid_labels.append(
                    f"{label_path}: line {line_number} has invalid class id -> {class_id}"
                )
                continue

            # Validate bbox floats
            try:
                x_center = float(x_center_text)
                y_center = float(y_center_text)
                width = float(width_text)
                height = float(height_text)
            except ValueError:
                result.invalid_labels.append(
                    f"{label_path}: line {line_number} has non-float bbox values -> '{stripped}'"
                )
                continue

            # Basic YOLO value validation
            bbox_values: List[Tuple[str, float]] = [
                ("x_center", x_center),
                ("y_center", y_center),
                ("width", width),
                ("height", height),
            ]

            invalid_range = False
            for name, value in bbox_values:
                if not (0.0 <= value <= 1.0):
                    result.invalid_labels.append(
                        f"{label_path}: line {line_number} has {name} out of range [0, 1] -> {value}"
                    )
                    invalid_range = True

            if invalid_range:
                continue

            if width <= 0.0 or height <= 0.0:
                result.invalid_labels.append(
                    f"{label_path}: line {line_number} has non-positive width/height -> w={width}, h={height}"
                )
                continue

            result.class_counts[class_id] += 1

    def write_reports(self, results: Dict[str, ValidationResult]) -> None:
        SANITY_DIR.mkdir(parents=True, exist_ok=True)

        missing_images_path = SANITY_DIR / "missing_images.txt"
        empty_labels_path = SANITY_DIR / "empty_labels.txt"
        invalid_labels_path = SANITY_DIR / "invalid_labels.txt"
        label_summary_path = SANITY_DIR / "label_summary.txt"

        missing_image_lines: List[str] = []
        empty_label_lines: List[str] = []
        invalid_label_lines: List[str] = []
        summary_lines: List[str] = []

        total_class_counts = {i: 0 for i in CLASS_ID_TO_NAME.keys()}

        for split_name, result in results.items():
            missing_image_lines.append(f"===== {split_name.upper()} =====")
            missing_image_lines.extend(result.missing_images or ["None"])
            missing_image_lines.append("")

            empty_label_lines.append(f"===== {split_name.upper()} =====")
            empty_label_lines.extend(result.empty_labels or ["None"])
            empty_label_lines.append("")

            invalid_label_lines.append(f"===== {split_name.upper()} =====")
            invalid_label_lines.extend(result.invalid_labels or ["None"])
            invalid_label_lines.append("")

            summary_lines.append(result.to_summary_text())
            summary_lines.append("")

            for class_id, count in result.class_counts.items():
                total_class_counts[class_id] += count

        summary_lines.append("Overall Class Counts:")
        for class_id, class_name in CLASS_ID_TO_NAME.items():
            summary_lines.append(f"  {class_id} ({class_name}): {total_class_counts[class_id]}")

        missing_images_path.write_text("\n".join(missing_image_lines), encoding="utf-8")
        empty_labels_path.write_text("\n".join(empty_label_lines), encoding="utf-8")
        invalid_labels_path.write_text("\n".join(invalid_label_lines), encoding="utf-8")
        label_summary_path.write_text("\n".join(summary_lines), encoding="utf-8")