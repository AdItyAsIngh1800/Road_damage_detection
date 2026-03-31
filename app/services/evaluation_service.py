from pathlib import Path
from typing import Dict

from src.common.constants import RUNS_DIR


class EvaluationService:
    def __init__(self, run_name: str = "rdd2022_safe"):
        self.run_dir = RUNS_DIR / run_name

    def get_assets(self) -> Dict:
        def path(p: str) -> str:
            full = self.run_dir / p
            return "/" + str(full).replace("\\", "/")

        return {
            "confusion_matrix": path("confusion_matrix.png"),
            "results_plot": path("results.png"),
            "pr_curve": path("BoxPR_curve.png"),
            "f1_curve": path("BoxF1_curve.png"),
        }