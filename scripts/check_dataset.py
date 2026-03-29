from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is importable when running the script directly
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.validator import DatasetValidator


def main() -> None:
    validator = DatasetValidator()
    results = validator.validate_all()
    validator.write_reports(results)

    print("=" * 80)
    print("RDD2022 DATASET SANITY CHECK REPORT")
    print("=" * 80)

    for split_name, result in results.items():
        print(result.to_summary_text())
        print("-" * 80)

    total_missing_images = sum(len(result.missing_images) for result in results.values())
    total_missing_labels = sum(len(result.missing_labels) for result in results.values())
    total_empty_labels = sum(len(result.empty_labels) for result in results.values())
    total_invalid_labels = sum(len(result.invalid_labels) for result in results.values())

    print("FINAL SUMMARY")
    print(f"Total missing images: {total_missing_images}")
    print(f"Total missing labels: {total_missing_labels}")
    print(f"Total empty labels: {total_empty_labels}")
    print(f"Total invalid labels: {total_invalid_labels}")
    print("=" * 80)
    print("Sanity reports written to: data/sanity/")


if __name__ == "__main__":
    main()