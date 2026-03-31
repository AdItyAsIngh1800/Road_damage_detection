from pathlib import Path
from typing import Dict

import pandas as pd

from src.common.constants import RUNS_DIR


class EvaluationService:
    def __init__(self, run_name: str = "rdd2022_safe"):
        self.run_dir = RUNS_DIR / run_name

    def _web_path(self, p: Path) -> str:
        return "/" + str(p).replace("\\", "/")

    def get_assets(self) -> Dict:
        return {
            "confusion_matrix": self._web_path(self.run_dir / "confusion_matrix.png"),
            "results_plot": self._web_path(self.run_dir / "results.png"),
            "pr_curve": self._web_path(self.run_dir / "BoxPR_curve.png"),
            "f1_curve": self._web_path(self.run_dir / "BoxF1_curve.png"),
        }

    def get_metrics(self) -> Dict:
        csv_path = self.run_dir / "results.csv"

        if not csv_path.exists():
            return {}

        df = pd.read_csv(csv_path)

        if df.empty:
            return {}

        last_row = df.iloc[-1]

        return {
            "precision": round(float(last_row.get("metrics/precision(B)", 0)), 3),
            "recall": round(float(last_row.get("metrics/recall(B)", 0)), 3),
            "map50": round(float(last_row.get("metrics/mAP50(B)", 0)), 3),
            "map5095": round(float(last_row.get("metrics/mAP50-95(B)", 0)), 3),
        }