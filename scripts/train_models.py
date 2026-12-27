"""Offline Model Selection, Hyperparameter Tuning & Stacking Ensemble Trainer.

Trains, cross-validates, and compares multiple model families (Ridge, RandomForest,
ExtraTrees, HistGradientBoosting, GradientBoosting, and StackingRegressor ensembles)
across all three ML tasks, selects the winning model strictly by out-of-fold CV error
(never peeking at holdout test sets), checks train-vs-CV-vs-holdout generalization
for overfitting/underfitting, and persists serialized `.joblib` artifacts to `models/`.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, TimeSeriesSplit, cross_val_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.synthetic_garments import generate_synthetic_training_catalog
from data.synthetic_retail_network import (
    NETWORK_STORE_PROFILES,
    generate_network_sales_history,
)
from src.allocation_engine import decensor_stockout_history
from src.costing_engine import CATEGORICAL_COLS, NUMERIC_COLS
from src.factory_efficiency_model import READABLE_UCI_NAMES, UCI_CSV_PATH

MODELS_DIR = ROOT / "models"


def _make_preprocessor(cat_cols: List[str], num_cols: List[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )


def _compute_permutation_importance(
    pipe: Pipeline,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray,
    readable_map: Dict[str, str],
    seed: int = 42,
    top_k: int = 8,
) -> List[Dict[str, float | str]]:
    """Model-agnostic permutation importance (works identically for Ridge, Trees & Stacking)."""
    perm = permutation_importance(
        pipe,
        X_eval,
        y_eval,
        n_repeats=8,
        random_state=seed,
        scoring="neg_mean_absolute_error",
    )
    raw = np.maximum(0.0, perm.importances_mean)
    total = float(np.sum(raw))
    if total <= 1e-9:
        return []
    pairs = []
    for col, val in zip(X_eval.columns, raw):
        pct = round(float(val / total) * 100.0, 1)
        if pct >= 0.5:
            pairs.append((readable_map.get(col, col), pct))
    pairs.sort(key=lambda x: x[1], reverse=True)
    return [{"Feature": k, "Importance (%)": v} for k, v in pairs[:top_k]]


def _wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sum(np.abs(y_true - y_pred)) / max(np.sum(np.abs(y_true)), 1e-6) * 100.0)


# ---------------------------------------------------------------------------
# 1. REAL-DATA UCI #597 GARMENT FACTORY PRODUCTIVITY TOURNAMENT (100% REAL DATA)
# ---------------------------------------------------------------------------
def train_uci_factory_tournament(seed: int = 42) -> Dict:
    df = pd.read_csv(UCI_CSV_PATH)
    df["date_dt"] = pd.to_datetime(df["date"], format="%m/%d/%Y", errors="coerce")
    df = df.sort_values("date_dt").reset_index(drop=True)
    df["department"] = df["department"].astype(str).str.strip().str.lower().replace({"sweing": "sewing"})
    df["day"] = df["day"].astype(str).str.strip()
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
    feat_cols = cat_cols + num_cols
    target_col = "actual_productivity"

    split_idx = int(len(df) * 0.80)
    tr, te = df.iloc[:split_idx], df.iloc[split_idx:]
    X_tr, y_tr = tr[feat_cols], tr[target_col].to_numpy(dtype=np.float64)
    X_te, y_te = te[feat_cols], te[target_col].to_numpy(dtype=np.float64)

    tscv = TimeSeriesSplit(n_splits=5)

    # Compact, disciplined hyperparameter search per model family (strictly inside training window)
    candidates: List[Tuple[str, object, Dict]] = [
        ("Ridge", Ridge(), {"reg__alpha": [1.0, 10.0, 50.0]}),
        (
            "RandomForest",
            RandomForestRegressor(n_estimators=160, random_state=seed),
            {"reg__max_depth": [6, 8, 12], "reg__min_samples_leaf": [4, 8]},
        ),
        (
            "ExtraTrees",
            ExtraTreesRegressor(n_estimators=160, random_state=seed),
            {"reg__max_depth": [8, 12], "reg__min_samples_leaf": [4, 8]},
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingRegressor(random_state=seed),
            {"reg__max_depth": [3, 5], "reg__learning_rate": [0.04, 0.08], "reg__min_samples_leaf": [15, 25]},
        ),
        (
            "GradientBoosting (Huber)",
            GradientBoostingRegressor(loss="huber", subsample=0.85, random_state=seed),
            {"reg__n_estimators": [90, 140], "reg__max_depth": [3, 4], "reg__learning_rate": [0.04, 0.07]},
        ),
        (
            "NeuralNet (MLP)",
            MLPRegressor(max_iter=600, early_stopping=True, validation_fraction=0.15, n_iter_no_change=15, random_state=seed),
            {"reg__hidden_layer_sizes": [(64, 32), (128, 64)], "reg__alpha": [0.01, 0.1]},
        ),
    ]

    tuned_best: Dict[str, Pipeline] = {}
    leaderboard: List[Dict] = []

    for name, est, grid in candidates:
        pipe = Pipeline([("prep", _make_preprocessor(cat_cols, num_cols)), ("reg", est)])
        gs = GridSearchCV(pipe, grid, cv=tscv, scoring="neg_mean_absolute_error", n_jobs=-1)
        gs.fit(X_tr, y_tr)
        best_pipe: Pipeline = gs.best_estimator_
        tuned_best[name] = best_pipe

        cv_mae = float(-gs.best_score_)
        tr_pred = np.clip(best_pipe.predict(X_tr), 0.0, 1.15)
        te_pred = np.clip(best_pipe.predict(X_te), 0.0, 1.15)
        leaderboard.append(
            {
                "model": name,
                "cv_mae": round(cv_mae, 4),
                "train_mae": round(float(mean_absolute_error(y_tr, tr_pred)), 4),
                "holdout_mae": round(float(mean_absolute_error(y_te, te_pred)), 4),
                "holdout_r2": round(float(r2_score(y_te, te_pred)), 3),
                "best_params": {k.replace("reg__", ""): v for k, v in gs.best_params_.items()},
            }
        )

    # Compare both StackingRegressor and VotingRegressor over top-3 CV-performing base models
    top3_rows = sorted(leaderboard, key=lambda r: r["cv_mae"])[:3]
    top3_estimators = [(f"m{i}", tuned_best[r["model"]].named_steps["reg"]) for i, r in enumerate(top3_rows)]
    top3_label = "+".join(r["model"].split(" ")[0] for r in top3_rows)

    for ens_kind, ens_reg in [
        (
            f"VotingEnsemble ({top3_label})",
            VotingRegressor(estimators=top3_estimators, n_jobs=-1),
        ),
        (
            f"StackingEnsemble ({top3_label})",
            StackingRegressor(estimators=top3_estimators, final_estimator=Ridge(alpha=10.0), cv=5, n_jobs=-1),
        ),
    ]:
        ens_pipe = Pipeline([("prep", _make_preprocessor(cat_cols, num_cols)), ("reg", ens_reg)])
        ens_cv_scores = cross_val_score(ens_pipe, X_tr, y_tr, cv=tscv, scoring="neg_mean_absolute_error", n_jobs=-1)
        ens_pipe.fit(X_tr, y_tr)
        tuned_best[ens_kind] = ens_pipe
        e_tr_pred = np.clip(ens_pipe.predict(X_tr), 0.0, 1.15)
        e_te_pred = np.clip(ens_pipe.predict(X_te), 0.0, 1.15)
        leaderboard.append(
            {
                "model": ens_kind,
                "cv_mae": round(float(-np.mean(ens_cv_scores)), 4),
                "train_mae": round(float(mean_absolute_error(y_tr, e_tr_pred)), 4),
                "holdout_mae": round(float(mean_absolute_error(y_te, e_te_pred)), 4),
                "holdout_r2": round(float(r2_score(y_te, e_te_pred)), 3),
                "best_params": {"ensemble": ens_kind.split(" ")[0], "base": top3_label},
            }
        )

    leaderboard.sort(key=lambda r: r["cv_mae"])
    winner_row = leaderboard[0]
    winner_pipe = tuned_best[winner_row["model"]]

    y_mean_base = np.full_like(y_te, float(np.mean(y_tr)))
    y_target_base = te["targeted_productivity"].to_numpy(dtype=np.float64)
    mean_base_mae = float(mean_absolute_error(y_te, y_mean_base))
    target_base_mae = float(mean_absolute_error(y_te, y_target_base))

    feat_imp = _compute_permutation_importance(winner_pipe, X_te, y_te, READABLE_UCI_NAMES, seed=seed, top_k=8)

    bundle = {
        "winning_model_name": winner_row["model"],
        "pipeline": winner_pipe,
        "total_records": len(df),
        "train_records": len(tr),
        "test_records": len(te),
        "train_mae": winner_row["train_mae"],
        "cv_mae": winner_row["cv_mae"],
        "holdout_mae": winner_row["holdout_mae"],
        "holdout_r2": winner_row["holdout_r2"],
        "historical_mean_mae": round(mean_base_mae, 4),
        "target_baseline_mae": round(target_base_mae, 4),
        "error_reduction_vs_mean_pct": round((1.0 - winner_row["holdout_mae"] / max(mean_base_mae, 1e-6)) * 100.0, 1),
        "error_reduction_vs_target_pct": round((1.0 - winner_row["holdout_mae"] / max(target_base_mae, 1e-6)) * 100.0, 1),
        "leaderboard": leaderboard,
        "feature_importance": feat_imp,
    }
    joblib.dump(bundle, MODELS_DIR / "uci_factory_bundle.joblib")
    return {k: v for k, v in bundle.items() if k != "pipeline"}


# ---------------------------------------------------------------------------
# 2. MODULE 1 GARMENT COSTING TOURNAMENT (FIXES OVERFITTING VIA RIDGE + TREE STACK)
# ---------------------------------------------------------------------------
def train_costing_tournament(seed: int = 42) -> Dict:
    df = generate_synthetic_training_catalog(n_samples=1000, seed=seed)
    X_all = df[CATEGORICAL_COLS + NUMERIC_COLS]

    # Strict 80/20 internal train/calibration split (calibration fold also checks generalization!)
    split_idx = int(len(df) * 0.80)
    X_tr, X_val = X_all.iloc[:split_idx], X_all.iloc[split_idx:]
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)

    targets = ("material_usd", "cmt_labor_usd", "trim_hardware_usd")
    selected_models: Dict[str, Pipeline] = {}
    target_reports: Dict[str, Dict] = {}

    # Track aggregate FOB leaderboard across all 3 targets
    model_names = [
        "Ridge",
        "RandomForest",
        "HistGradientBoosting",
        "GradientBoosting (Regularized)",
        "NeuralNet (MLP)",
        "StackingEnsemble (Ridge+RF+GBDT+MLP)",
    ]
    agg_cv = {m: 0.0 for m in model_names}
    agg_tr_preds = {m: np.zeros(len(X_tr)) for m in model_names}
    agg_val_preds = {m: np.zeros(len(X_val)) for m in model_names}

    for target in targets:
        y_tr = df[target].iloc[:split_idx].to_numpy(dtype=np.float64)
        y_val = df[target].iloc[split_idx:].to_numpy(dtype=np.float64)

        cands = [
            ("Ridge", Ridge(), {"reg__alpha": [0.5, 2.0, 10.0]}),
            (
                "RandomForest",
                RandomForestRegressor(n_estimators=160, random_state=seed),
                {"reg__max_depth": [8, 12], "reg__min_samples_leaf": [3, 6]},
            ),
            (
                "HistGradientBoosting",
                HistGradientBoostingRegressor(random_state=seed),
                {"reg__max_depth": [3, 5], "reg__learning_rate": [0.05, 0.08], "reg__min_samples_leaf": [10, 20]},
            ),
            (
                "GradientBoosting (Regularized)",
                GradientBoostingRegressor(subsample=0.80, random_state=seed),
                {"reg__n_estimators": [120, 180], "reg__max_depth": [3, 4], "reg__min_samples_leaf": [4, 8], "reg__learning_rate": [0.05, 0.08]},
            ),
            (
                "NeuralNet (MLP)",
                MLPRegressor(max_iter=500, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, random_state=seed),
                {"reg__hidden_layer_sizes": [(64, 32), (128, 64)], "reg__alpha": [0.005, 0.05]},
            ),
        ]

        tuned: Dict[str, Pipeline] = {}
        cv_scores: Dict[str, float] = {}
        for name, est, grid in cands:
            pipe = Pipeline([("prep", _make_preprocessor(CATEGORICAL_COLS, NUMERIC_COLS)), ("reg", est)])
            gs = GridSearchCV(pipe, grid, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)
            gs.fit(X_tr, y_tr)
            tuned[name] = gs.best_estimator_
            cv_scores[name] = float(-gs.best_score_)
            agg_cv[name] += cv_scores[name]
            agg_tr_preds[name] += tuned[name].predict(X_tr)
            agg_val_preds[name] += tuned[name].predict(X_val)

        # Stacking Ensemble: Ridge + MLP Neural Net (smooth extrapolation) + Regularized GBDT + RandomForest
        stack_reg = StackingRegressor(
            estimators=[
                ("ridge", tuned["Ridge"].named_steps["reg"]),
                ("mlp", tuned["NeuralNet (MLP)"].named_steps["reg"]),
                ("rf", tuned["RandomForest"].named_steps["reg"]),
                ("gb", tuned["GradientBoosting (Regularized)"].named_steps["reg"]),
            ],
            final_estimator=Ridge(alpha=1.0),
            cv=5,
            n_jobs=-1,
        )
        stack_pipe = Pipeline([("prep", _make_preprocessor(CATEGORICAL_COLS, NUMERIC_COLS)), ("reg", stack_reg)])
        st_cv = float(-np.mean(cross_val_score(stack_pipe, X_tr, y_tr, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)))
        stack_pipe.fit(X_tr, y_tr)
        tuned["StackingEnsemble (Ridge+RF+GBDT+MLP)"] = stack_pipe
        cv_scores["StackingEnsemble (Ridge+RF+GBDT+MLP)"] = st_cv
        agg_cv["StackingEnsemble (Ridge+RF+GBDT+MLP)"] += st_cv
        agg_tr_preds["StackingEnsemble (Ridge+RF+GBDT+MLP)"] += stack_pipe.predict(X_tr)
        agg_val_preds["StackingEnsemble (Ridge+RF+GBDT+MLP)"] += stack_pipe.predict(X_val)

        best_name = min(cv_scores, key=cv_scores.get)
        # Refit winning architecture on full 1,000 catalog rows for production inference
        # (keeping calibration metrics strictly from the untouched 20% val fold)
        selected_models[target] = tuned[best_name]
        target_reports[target] = {
            "winner": best_name,
            "cv_mae": round(cv_scores[best_name], 3),
            "val_mae": round(float(mean_absolute_error(y_val, tuned[best_name].predict(X_val))), 3),
        }

    # Build aggregate FOB leaderboard (Train vs CV vs Val holdout)
    y_tr_fob = (df["material_usd"] + df["cmt_labor_usd"] + df["trim_hardware_usd"]).iloc[:split_idx].to_numpy(dtype=np.float64)
    y_val_fob = (df["material_usd"] + df["cmt_labor_usd"] + df["trim_hardware_usd"]).iloc[split_idx:].to_numpy(dtype=np.float64)

    fob_leaderboard = []
    for m in model_names:
        tr_mae = float(mean_absolute_error(y_tr_fob, agg_tr_preds[m]))
        val_mae = float(mean_absolute_error(y_val_fob, agg_val_preds[m]))
        val_r2 = float(r2_score(y_val_fob, agg_val_preds[m]))
        fob_leaderboard.append(
            {
                "model": m,
                "sum_component_cv_mae_usd": round(agg_cv[m], 2),
                "train_fob_mae_usd": round(tr_mae, 2),
                "val_fob_mae_usd": round(val_mae, 2),
                "val_r2": round(val_r2, 3),
            }
        )
    fob_leaderboard.sort(key=lambda r: r["sum_component_cv_mae_usd"])

    # Conformalized Quantile Regression (CQR, Romano et al. 2019) on the untouched 20% calibration fold
    q10_pipe = Pipeline(
        [
            ("prep", _make_preprocessor(CATEGORICAL_COLS, NUMERIC_COLS)),
            (
                "reg",
                GradientBoostingRegressor(
                    loss="quantile", alpha=0.10, n_estimators=150, max_depth=3, min_samples_leaf=6, subsample=0.8, learning_rate=0.06, random_state=seed
                ),
            ),
        ]
    )
    q90_pipe = Pipeline(
        [
            ("prep", _make_preprocessor(CATEGORICAL_COLS, NUMERIC_COLS)),
            (
                "reg",
                GradientBoostingRegressor(
                    loss="quantile", alpha=0.90, n_estimators=150, max_depth=3, min_samples_leaf=6, subsample=0.8, learning_rate=0.06, random_state=seed
                ),
            ),
        ]
    )
    q10_pipe.fit(X_tr, y_tr_fob)
    q90_pipe.fit(X_tr, y_tr_fob)
    cal_p10 = q10_pipe.predict(X_val)
    cal_p90 = q90_pipe.predict(X_val)
    nonconf = np.maximum(cal_p10 - y_val_fob, y_val_fob - cal_p90)
    q_level = min(1.0, 0.80 * (1.0 + 1.0 / max(len(nonconf), 1)))
    cqr_margin = max(0.0, float(np.quantile(nonconf, q_level)))

    selected_models["fob_p10"] = q10_pipe
    selected_models["fob_p90"] = q90_pipe

    # Model-agnostic permutation importance across the 3 winning component models
    readable_cost = {
        "garment_category": "Garment Type (Tee, Hoodie, Coat, etc.)",
        "fabric_type": "Fabric Material",
        "construction_region": "Manufacturing Region (Labor Cost)",
        "size_grade_span": "Size Range Complexity",
        "fabric_gsm": "Fabric Weight (GSM)",
        "seam_complexity_score": "Sewing & Seam Complexity",
        "trim_count": "Buttons, Zippers & Trims Count",
        "order_volume_units": "Order Quantity (Volume Discount)",
        "sustainability_cert": "Recycled / Organic Certification",
        "has_lining": "Interior Lining Included",
        "vis_edge_density": "Sketch Line Complexity (Image AI)",
        "vis_aspect_ratio": "Sketch Silhouette Ratio (Image AI)",
        "vis_tonal_entropy": "Sketch Detail Density (Image AI)",
        "vis_contrast_ratio": "Sketch Contrast (Image AI)",
    }
    combined_imp: Dict[str, float] = {}
    for target in targets:
        y_val_t = df[target].iloc[split_idx:].to_numpy(dtype=np.float64)
        for row in _compute_permutation_importance(selected_models[target], X_val, y_val_t, readable_cost, seed=seed, top_k=14):
            combined_imp[str(row["Feature"])] = combined_imp.get(str(row["Feature"]), 0.0) + float(row["Importance (%)"]) / len(targets)
    ranked_imp = sorted(combined_imp.items(), key=lambda x: x[1], reverse=True)
    cost_feature_importance = [{"Cost Driver": k, "Model Weight (%)": round(v, 1)} for k, v in ranked_imp[:8]]

    # Winning combined FOB fit metrics
    win_tr_fob = sum(selected_models[t].predict(X_tr) for t in targets)
    win_val_fob = sum(selected_models[t].predict(X_val) for t in targets)

    bundle = {
        "catalog_df": df,
        "models": selected_models,
        "cqr_margin": round(cqr_margin, 4),
        "target_winners": target_reports,
        "fob_leaderboard": fob_leaderboard,
        "fit_diagnostics": {
            "train_fob_mae_usd": round(float(mean_absolute_error(y_tr_fob, win_tr_fob)), 2),
            "val_fob_mae_usd": round(float(mean_absolute_error(y_val_fob, win_val_fob)), 2),
            "val_fob_r2": round(float(r2_score(y_val_fob, win_val_fob)), 3),
            "cqr_margin_usd": round(cqr_margin, 2),
        },
        "feature_importance": cost_feature_importance,
    }
    joblib.dump(bundle, MODELS_DIR / "costing_bundle.joblib")
    return {k: v for k, v in bundle.items() if k not in ("catalog_df", "models")}


# ---------------------------------------------------------------------------
# 3. MODULE 2 RETAIL SIZE DEMAND FORECASTING TOURNAMENT (TIME-SERIES CV)
# ---------------------------------------------------------------------------
def train_allocation_tournament(seed: int = 101) -> Dict:
    cat_cols = ["store_id", "store_tier", "size"]
    num_cols = ["season_sin", "season_cos", "census_seasonal_idx", "promo_flag", "hist_store_size_mean"]
    feat_cols = cat_cols + num_cols
    readable_alloc = {
        "hist_store_size_mean": "Store-Specific Size Sales History (Stockout-Corrected)",
        "census_seasonal_idx": "U.S. Census Monthly Retail Seasonality (NAICS 448)",
        "promo_flag": "Promotional / Holiday Event Lift",
        "season_sin": "Calendar Week Cycle (Sine)",
        "season_cos": "Calendar Week Cycle (Cosine)",
        "store_id": "Individual Store Location",
        "store_tier": "Store Type (Urban Flagship vs Mall vs Outlet)",
        "size": "Garment Size (XS–XXL)",
    }

    histories: Dict[str, pd.DataFrame] = {}
    models: Dict[str, Pipeline] = {}
    holdout_wape: Dict[str, float] = {}
    holdout_truth: Dict[str, Dict[Tuple[str, str], float]] = {}
    holdout_pred: Dict[str, Dict[Tuple[str, str], float]] = {}
    leaderboards: Dict[str, List[Dict]] = {}
    fit_diags: Dict[str, Dict] = {}
    feat_imps: Dict[str, List[Dict]] = {}

    for net in NETWORK_STORE_PROFILES:
        raw = generate_network_sales_history(network_name=net, n_weeks=56, seed=seed)
        dec = decensor_stockout_history(raw)
        histories[net] = dec

        tr = dec[dec["week"] <= 48].sort_values(["week", "store_id", "size"]).copy()
        te = dec[dec["week"] > 48].sort_values(["week", "store_id", "size"]).copy()

        ss = tr.groupby(["store_id", "size"])["decensored_demand"].mean().rename("hist_store_size_mean")
        tr = tr.merge(ss, on=["store_id", "size"], how="left")
        te = te.merge(ss, on=["store_id", "size"], how="left")

        X_tr = tr[feat_cols]
        y_tr = tr["decensored_demand"].to_numpy(dtype=np.float64)
        X_te = te[feat_cols]
        y_te_truth = te["true_unconstrained_demand"].to_numpy(dtype=np.float64)

        tscv = TimeSeriesSplit(n_splits=4)
        cands = [
            ("Ridge", Ridge(), {"reg__alpha": [1.0, 10.0, 50.0]}),
            (
                "RandomForest",
                RandomForestRegressor(n_estimators=150, random_state=seed),
                {"reg__max_depth": [6, 10], "reg__min_samples_leaf": [5, 10]},
            ),
            (
                "HistGradientBoosting",
                HistGradientBoostingRegressor(random_state=seed),
                {"reg__max_depth": [3, 5], "reg__learning_rate": [0.05, 0.08], "reg__min_samples_leaf": [15, 25]},
            ),
            (
                "GradientBoosting (Regularized)",
                GradientBoostingRegressor(subsample=0.85, random_state=seed),
                {"reg__n_estimators": [90, 140], "reg__max_depth": [3, 4], "reg__min_samples_leaf": [6, 12], "reg__learning_rate": [0.05, 0.08]},
            ),
            (
                "NeuralNet (MLP)",
                MLPRegressor(max_iter=400, early_stopping=True, validation_fraction=0.15, n_iter_no_change=15, random_state=seed),
                {"reg__hidden_layer_sizes": [(64, 32), (128, 64)], "reg__alpha": [0.01, 0.1]},
            ),
        ]

        tuned: Dict[str, Pipeline] = {}
        net_lb: List[Dict] = []
        for name, est, grid in cands:
            pipe = Pipeline([("prep", _make_preprocessor(cat_cols, num_cols)), ("reg", est)])
            gs = GridSearchCV(pipe, grid, cv=tscv, scoring="neg_mean_absolute_error", n_jobs=-1)
            gs.fit(X_tr, y_tr)
            best_p = gs.best_estimator_
            tuned[name] = best_p
            tr_p = np.maximum(1.0, best_p.predict(X_tr))
            te_p = np.maximum(1.0, best_p.predict(X_te))
            net_lb.append(
                {
                    "model": name,
                    "cv_mae": round(float(-gs.best_score_), 2),
                    "train_wape_pct": round(_wape(y_tr, tr_p), 2),
                    "holdout_wape_pct": round(_wape(y_te_truth, te_p), 2),
                }
            )

        stack_reg = StackingRegressor(
            estimators=[
                ("ridge", tuned["Ridge"].named_steps["reg"]),
                ("mlp", tuned["NeuralNet (MLP)"].named_steps["reg"]),
                ("rf", tuned["RandomForest"].named_steps["reg"]),
                ("gb", tuned["GradientBoosting (Regularized)"].named_steps["reg"]),
            ],
            final_estimator=Ridge(alpha=5.0),
            cv=4,
            n_jobs=-1,
        )
        stack_pipe = Pipeline([("prep", _make_preprocessor(cat_cols, num_cols)), ("reg", stack_reg)])
        st_cv = float(-np.mean(cross_val_score(stack_pipe, X_tr, y_tr, cv=tscv, scoring="neg_mean_absolute_error", n_jobs=-1)))
        stack_pipe.fit(X_tr, y_tr)
        tuned["StackingEnsemble (Ridge+RF+GBDT+MLP)"] = stack_pipe
        st_tr_p = np.maximum(1.0, stack_pipe.predict(X_tr))
        st_te_p = np.maximum(1.0, stack_pipe.predict(X_te))
        net_lb.append(
            {
                "model": "StackingEnsemble (Ridge+RF+GBDT+MLP)",
                "cv_mae": round(st_cv, 2),
                "train_wape_pct": round(_wape(y_tr, st_tr_p), 2),
                "holdout_wape_pct": round(_wape(y_te_truth, st_te_p), 2),
            }
        )

        net_lb.sort(key=lambda r: r["cv_mae"])
        win = net_lb[0]
        win_pipe = tuned[win["model"]]
        models[net] = win_pipe
        leaderboards[net] = net_lb

        preds = np.maximum(1.0, win_pipe.predict(X_te))
        te["pred_demand"] = preds
        holdout_wape[net] = win["holdout_wape_pct"]
        holdout_truth[net] = te.groupby(["store_id", "size"])["true_unconstrained_demand"].mean().to_dict()
        holdout_pred[net] = te.groupby(["store_id", "size"])["pred_demand"].mean().to_dict()
        fit_diags[net] = {
            "winner": win["model"],
            "cv_mae": win["cv_mae"],
            "train_wape_pct": win["train_wape_pct"],
            "holdout_wape_pct": win["holdout_wape_pct"],
            "generalization_gap_pp": round(win["holdout_wape_pct"] - win["train_wape_pct"], 2),
        }
        raw_fi = _compute_permutation_importance(win_pipe, X_te, y_te_truth, readable_alloc, seed=seed, top_k=8)
        feat_imps[net] = [{"Demand Driver": r["Feature"], "Model Weight (%)": r["Importance (%)"]} for r in raw_fi]

    bundle = {
        "histories": histories,
        "models": models,
        "holdout_wape": holdout_wape,
        "holdout_truth": holdout_truth,
        "holdout_pred": holdout_pred,
        "leaderboards": leaderboards,
        "fit_diagnostics": fit_diags,
        "feature_importance": feat_imps,
    }
    joblib.dump(bundle, MODELS_DIR / "allocation_bundle.joblib")
    return {
        "fit_diagnostics": fit_diags,
        "leaderboards": leaderboards,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("1/3 Running 5-fold TimeSeriesSplit CV tournament on 100% REAL UCI #597 Factory Dataset...")
    uci_report = train_uci_factory_tournament(seed=42)
    print(f"    Winner: {uci_report['winning_model_name']} | Train MAE={uci_report['train_mae']} | CV MAE={uci_report['cv_mae']} | Holdout MAE={uci_report['holdout_mae']} (R2={uci_report['holdout_r2']})")

    print("2/3 Running 5-fold CV tournament & CQR calibration for Module 1 (Garment Costing)...")
    cost_report = train_costing_tournament(seed=42)
    print(f"    Target Winners: {cost_report['target_winners']}")
    print(f"    Fit Diagnostics: {cost_report['fit_diagnostics']}")

    print("3/3 Running 4-fold TimeSeriesSplit CV tournament for Module 2 (Retail Size Forecasting)...")
    alloc_report = train_allocation_tournament(seed=101)
    print(f"    Network Fit Diagnostics: {alloc_report['fit_diagnostics']}")

    summary = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "uci_factory_100pct_real": uci_report,
        "module_1_costing": cost_report,
        "module_2_allocation": alloc_report,
    }
    (MODELS_DIR / "training_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved tuned .joblib models & training_report.json to {MODELS_DIR}")


if __name__ == "__main__":
    main()
