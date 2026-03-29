# Road Damage Detection App

A beginner-to-professional computer vision project for detecting and classifying road damage using the RDD2022 dataset.

## Project Goal

Build an object detection system that can identify and classify:

- Longitudinal crack
- Transverse crack
- Alligator crack
- Other corruption
- Pothole

The system will evolve in stages:

1. Dataset validation
2. Baseline YOLO training
3. Single-image inference
4. FastAPI backend
5. Simple frontend
6. Professional production upgrades

## Dataset Structure

```text
data/
├── raw/
│   ├── train/
│   ├── val/
│   └── test/
└── sanity/
    ├── empty_labels.txt
    ├── invalid_labels.txt
    ├── label_summary.txt
    └── missing_images.txt