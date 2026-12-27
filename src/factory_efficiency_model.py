"""100% Real-Data Garment Factory Productivity ML Benchmark (UCI ML Repository #597).

Trains a scikit-learn GradientBoostingRegressor directly on the 1,197 real-world
garment manufacturing records from `data/public/uci_garment_factory_productivity.csv`
(CC BY 4.0) with ZERO synthetic targets, using a strict chronological 80/20 split
(earlier production dates train, later production dates evaluate).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

UCI_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "public" / "uci_garment_factory_productivity.csv"

READABLE_UCI_NAMES: Dict[str, str] = {
    "targeted_productivity": "Factory Target Efficiency",
    "smv": "Sewing Time per Garment (SMV Minutes)",
    "wip": "Work-in-Progress Units on Floor",
    "over_time": "Team Overtime Minutes",
    "incentive": "Worker Piece-Rate Incentive",
    "idle_time": "Production Line Idle Time",
    "idle_men": "Idle Workers Count",
    "no_of_style_change": "Style Changeovers on Line",
    "no_of_workers": "Sewing Team Size (Workers)",
    "department": "Factory Department (Sewing vs Finishing)",
    "team": "Production Line / Team ID",
    "day": "Day of Production Week",
}


@dataclass(frozen=True)
class RealFactoryMLSummary:
    total_records: int
    train_records: int
    test_records: int
    ml_mae: float
    target_baseline_mae: float
    historical_mean_mae: float
    error_reduction_vs_mean_pct: float
    error_reduction_vs_target_pct: float
    ml_r2: float
    feature_importance: List[Dict[str, float | str]]


def _aggregate_feature_importance(
    pipe: Pipeline,
    cat_cols: List[str],
    num_cols: List[str],
    name_map: Dict[str, str],
) -> List[Dict[str, float | str]]:
    """Aggregate one-hot encoded GBDT importances back to human-readable source features."""
    prep: ColumnTransformer = pipe.named_steps["prep"]
    reg: GradientBoostingRegressor = pipe.named_steps["reg"]
    raw_names = list(prep.get_feature_names_out())
    raw_imps = reg.feature_importances_

    grouped: Dict[str, float] = {}
    for fname, imp in zip(raw_names, raw_imps):
        # Strip ColumnTransformer prefix ("cat__" or "num__")
        clean = fname.split("__", 1)[-1]
        base_col = clean
        for c in cat_cols:
            if clean.startswith(f"{c}_"):
                base_col = c
                break
        label = name_map.get(base_col, base_col)
        grouped[label] = grouped.get(label, 0.0) + float(imp)

    ranked = sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)
    return [{"Feature": k, "Importance (%)": round(v * 100.0, 1)} for k, v in ranked if v > 0.005]


@lru_cache(maxsize=1)
def train_real_uci_factory_model(seed: int = 42) -> RealFactoryMLSummary:
    """Train & evaluate a real-data GBDT model on raw UCI #597 factory records."""
    df = pd.read_csv(UCI_CSV_PATH)
    df["date_dt"] = pd.to_datetime(df["date"], format="%m/%d/%Y", errors="coerce")
    df = df.sort_values("date_dt").reset_index(drop=True)
    df["department"] = df["department"].astype(str).str.strip().str.lower().replace({"sweing": "sewing"})
    df["day"] = df["day"].astype(str).str.strip()
    df["team"] = df["team"].astype(str).str.strip()
    df["wip"] = pd.to_numeric(df["wip"], errors="coerce").fillna(0.0)

    cat_cols = ["department", "day"]
    num_cols = [
        "targeted_productivity",
        "smv",
        "wip",
        "over_time",
        "incentive",
        "idle_time",
        "idle_men",
        "no_of_style_change",
        "no_of_workers",
    ]
    target_col = "actual_productivity"

    # Strict chronological 80/20 holdout split (predict future factory runs from past runs)
    split_idx = int(len(df) * 0.80)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    pipe = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
                        ("num", "passthrough", num_cols),
                    ]
                ),
            ),
            (
                "reg",
                GradientBoostingRegressor(
                    loss="huber",
                    n_estimators=120,
                    max_depth=3,
                    learning_rate=0.05,
                    random_state=seed,
                ),
            ),
        ]
    )
    pipe.fit(train_df[cat_cols + num_cols], train_df[target_col])

    preds = np.clip(pipe.predict(test_df[cat_cols + num_cols]), 0.0, 1.15)
    y_true = test_df[target_col].to_numpy(dtype=np.float64)
    # Two honest baselines: (1) historical mean efficiency, (2) posted factory target
    y_mean_base = np.full_like(y_true, float(train_df[target_col].mean()))
    y_target_base = test_df["targeted_productivity"].to_numpy(dtype=np.float64)

    ml_mae = float(mean_absolute_error(y_true, preds))
    mean_base_mae = float(mean_absolute_error(y_true, y_mean_base))
    target_base_mae = float(mean_absolute_error(y_true, y_target_base))
    err_red_mean = (1.0 - ml_mae / max(mean_base_mae, 1e-6)) * 100.0
    err_red_target = (1.0 - ml_mae / max(target_base_mae, 1e-6)) * 100.0
    r2 = float(r2_score(y_true, preds))

    feat_imp = _aggregate_feature_importance(pipe, cat_cols, num_cols, READABLE_UCI_NAMES)

    return RealFactoryMLSummary(
        total_records=len(df),
        train_records=len(train_df),
        test_records=len(test_df),
        ml_mae=round(ml_mae, 4),
        target_baseline_mae=round(target_base_mae, 4),
        historical_mean_mae=round(mean_base_mae, 4),
        error_reduction_vs_mean_pct=round(err_red_mean, 1),
        error_reduction_vs_target_pct=round(err_red_target, 1),
        ml_r2=round(r2, 3),
        feature_importance=feat_imp,
    )
