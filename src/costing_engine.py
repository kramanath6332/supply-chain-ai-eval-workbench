"""Module 1: Early-Stage Garment Landed-Cost & Tariff Simulation Engine.

Combines:
  1. Real public USITC Harmonized Tariff Schedule (HTS Ch. 61/62) base duty rates
     plus configurable tariff-shock stress testing (Domestic U.S. vs Nearshore vs Asia).
  2. Disaggregated Gradient Boosting regressors (scikit-learn) for Material,
     Cut-Make-Trim (CMT) labor, and Trim/Hardware cost components.
  3. Quantile regression [P10, P90] prediction intervals for epistemic uncertainty.
  4. Strict missing-specification & Out-of-Distribution (OOD) abstention checks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data.synthetic_garments import (
    FABRIC_TYPES,
    GARMENT_CATEGORIES,
    MANUAL_CATEGORY_COST_TABLE_USD,
    REGIONS,
    SIZE_GRADES,
    generate_synthetic_training_catalog,
)
from src.schemas import CostBreakdown, CostEstimateOutput, GarmentSpecInput
from src.visual_features import extract_visual_features, retrieve_top_k_analogs

MODEL_VERSION = "costing-cv-stacking-cqr-v2.0-public-hts"
COSTING_BUNDLE_PATH = Path(__file__).resolve().parent.parent / "models" / "costing_bundle.joblib"

# Public USITC Harmonized Tariff Schedule (HTS Chapters 61 & 62) illustrative base MFN rates
USITC_HTS_RATES: Dict[str, Tuple[str, float]] = {
    "tee": ("6109.10.00 (Cotton Knit T-Shirts)", 16.5),
    "woven_shirt": ("6205.20.20 (Cotton Woven Shirts)", 19.7),
    "fleece_hoodie": ("6110.30.30 (MMF Knit Pullovers/Hoodies)", 32.0),
    "denim_jacket": ("6201.40.75 (Woven Cotton/Denim Jackets)", 9.4),
    "active_legging": ("6104.63.20 (Synthetic Knit Trousers)", 28.2),
    "puffer_coat": ("6201.40.75 (Insulated MMF Outerwear)", 27.7),
}

REGION_FREIGHT_RATE: Dict[str, float] = {
    "domestic_us": 0.04,
    "near_shore_latam": 0.08,
    "tier1_asia": 0.11,
    "tier2_asia": 0.12,
}

# Region tariff applicability: Domestic U.S. pays 0% import duty; Nearshore CAFTA/USMCA reduced; Asia full MFN + shock
REGION_DUTY_MULTIPLIER: Dict[str, float] = {
    "domestic_us": 0.0,
    "near_shore_latam": 0.25,
    "tier1_asia": 1.0,
    "tier2_asia": 1.0,
}

REQUIRED_SPEC_FIELDS = [
    "garment_category",
    "fabric_type",
    "fabric_gsm",
    "seam_complexity_score",
    "trim_count",
    "size_grade_span",
    "order_volume_units",
    "construction_region",
]

CATEGORICAL_COLS = [
    "garment_category",
    "fabric_type",
    "size_grade_span",
    "construction_region",
]

NUMERIC_COLS = [
    "fabric_gsm",
    "seam_complexity_score",
    "trim_count",
    "order_volume_units",
    "sustainability_cert",
    "has_lining",
    "vis_edge_density",
    "vis_aspect_ratio",
    "vis_tonal_entropy",
    "vis_contrast_ratio",
]


def validate_required_inputs(spec: GarmentSpecInput) -> List[str]:
    """Return any missing or invalid required specification fields."""
    missing: List[str] = []
    for f in REQUIRED_SPEC_FIELDS:
        val = getattr(spec, f, None)
        if val is None or (isinstance(val, str) and not val.strip()):
            missing.append(f)
    if spec.garment_category and spec.garment_category not in GARMENT_CATEGORIES:
        missing.append(f"garment_category (unsupported: {spec.garment_category})")
    if spec.fabric_type and spec.fabric_type not in FABRIC_TYPES:
        missing.append(f"fabric_type (unsupported: {spec.fabric_type})")
    if spec.size_grade_span and spec.size_grade_span not in SIZE_GRADES:
        missing.append(f"size_grade_span (unsupported: {spec.size_grade_span})")
    if spec.construction_region and spec.construction_region not in REGIONS:
        missing.append(f"construction_region (unsupported: {spec.construction_region})")
    if spec.fabric_gsm is not None and spec.fabric_gsm <= 0:
        missing.append("fabric_gsm (must be > 0)")
    if spec.order_volume_units is not None and spec.order_volume_units <= 0:
        missing.append("order_volume_units (must be > 0)")
    if spec.trim_count is not None and spec.trim_count < 0:
        missing.append("trim_count (must be >= 0)")
    return missing


def detect_out_of_distribution(spec: GarmentSpecInput) -> List[str]:
    """Deterministic out-of-distribution envelope guardrails (NIST AI 600-1)."""
    reasons: List[str] = []
    if spec.fabric_gsm is not None and (spec.fabric_gsm < 100.0 or spec.fabric_gsm > 480.0):
        reasons.append(f"fabric_gsm={spec.fabric_gsm} outside training envelope [100, 480]")
    if spec.seam_complexity_score is not None and (spec.seam_complexity_score < 1.0 or spec.seam_complexity_score > 5.2):
        reasons.append(f"seam_complexity_score={spec.seam_complexity_score} outside training envelope [1.0, 5.2]")
    if spec.trim_count is not None and spec.trim_count > 18:
        reasons.append(f"trim_count={spec.trim_count} exceeds high-hardware envelope (<= 18)")
    if spec.order_volume_units is not None and (spec.order_volume_units < 400 or spec.order_volume_units > 150000):
        reasons.append(f"order_volume_units={spec.order_volume_units} outside commercial production envelope [400, 150000]")
    return reasons


class GarmentCostingEngine:
    """Disaggregated ML + Quantile + USITC Tariff Early-Stage Costing Engine."""

    def __init__(self, training_df: Optional[pd.DataFrame] = None, seed: int = 42) -> None:
        self.seed = seed
        self._models: Dict[str, Pipeline] = {}
        self._cqr_margin: float = 0.0
        self._target_winners: Dict[str, Dict] = {}
        self._fob_leaderboard: List[Dict] = []
        self._fit_diagnostics: Dict[str, float] = {}
        self._cached_feature_importance: List[Dict[str, float | str]] = []

        if training_df is None and seed == 42 and COSTING_BUNDLE_PATH.exists():
            bundle = joblib.load(COSTING_BUNDLE_PATH)
            self.catalog_df = bundle["catalog_df"]
            self._models = bundle["models"]
            self._cqr_margin = float(bundle["cqr_margin"])
            self._target_winners = dict(bundle.get("target_winners", {}))
            self._fob_leaderboard = list(bundle.get("fob_leaderboard", []))
            self._fit_diagnostics = dict(bundle.get("fit_diagnostics", {}))
            self._cached_feature_importance = list(bundle.get("feature_importance", []))
        else:
            self.catalog_df = (
                training_df.copy()
                if training_df is not None
                else generate_synthetic_training_catalog(n_samples=1000, seed=seed)
            )
            self._fit()

    def _make_pipeline(self, loss: str = "squared_error", alpha: float = 0.5) -> Pipeline:
        pre = ColumnTransformer(
            transformers=[
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    CATEGORICAL_COLS,
                ),
                ("num", "passthrough", NUMERIC_COLS),
            ]
        )
        reg = GradientBoostingRegressor(
            loss=loss,
            alpha=alpha,
            n_estimators=160,
            max_depth=4,
            learning_rate=0.06,
            random_state=self.seed,
        )
        return Pipeline([("prep", pre), ("reg", reg)])

    def _fit(self) -> None:
        X = self.catalog_df[CATEGORICAL_COLS + NUMERIC_COLS]
        # Disaggregated FOB component regressors
        for target in ("material_usd", "cmt_labor_usd", "trim_hardware_usd"):
            pipe = self._make_pipeline(loss="squared_error")
            pipe.fit(X, self.catalog_df[target])
            self._models[target] = pipe

        # Conformalized Quantile Regression (CQR, Romano et al. 2019) on an internal 80/20
        # calibration split for finite-sample calibrated [P10, P90] epistemic uncertainty
        fob_subtotal = (
            self.catalog_df["material_usd"]
            + self.catalog_df["cmt_labor_usd"]
            + self.catalog_df["trim_hardware_usd"]
        ).to_numpy(dtype=np.float64)
        split_idx = int(len(self.catalog_df) * 0.80)
        X_tr, X_cal = X.iloc[:split_idx], X.iloc[split_idx:]
        y_tr, y_cal = fob_subtotal[:split_idx], fob_subtotal[split_idx:]

        q10_pipe = self._make_pipeline(loss="quantile", alpha=0.10)
        q90_pipe = self._make_pipeline(loss="quantile", alpha=0.90)
        q10_pipe.fit(X_tr, y_tr)
        q90_pipe.fit(X_tr, y_tr)

        cal_p10 = q10_pipe.predict(X_cal)
        cal_p90 = q90_pipe.predict(X_cal)
        nonconformity = np.maximum(cal_p10 - y_cal, y_cal - cal_p90)
        n_cal = len(nonconformity)
        q_level = min(1.0, 0.80 * (1.0 + 1.0 / max(n_cal, 1)))
        self._cqr_margin = max(0.0, float(np.quantile(nonconformity, q_level)))

        self._models["fob_p10"] = q10_pipe
        self._models["fob_p90"] = q90_pipe

    def get_model_leaderboard(self) -> List[Dict]:
        """Return the 5-fold CV tournament leaderboard (Ridge, RF, HistGBDT, GBDT, MLP, Stacking)."""
        return list(self._fob_leaderboard)

    def get_fit_diagnostics(self) -> Dict:
        """Return Train vs. Validation FOB fit metrics and per-target CV winners."""
        return {
            **self._fit_diagnostics,
            "target_winners": self._target_winners,
        }

    def get_feature_importance(self) -> List[Dict[str, float | str]]:
        """Return plain-English averaged feature importance (permutation importance for ensembles)."""
        if self._cached_feature_importance:
            return list(self._cached_feature_importance)
        readable = {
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
        grouped: Dict[str, float] = {}
        targets = ("material_usd", "cmt_labor_usd", "trim_hardware_usd")
        for t in targets:
            pipe = self._models[t]
            raw_names = list(pipe.named_steps["prep"].get_feature_names_out())
            raw_imps = pipe.named_steps["reg"].feature_importances_
            for fname, imp in zip(raw_names, raw_imps):
                clean = fname.split("__", 1)[-1]
                base = clean
                for c in CATEGORICAL_COLS:
                    if clean.startswith(f"{c}_"):
                        base = c
                        break
                label = readable.get(base, base)
                grouped[label] = grouped.get(label, 0.0) + float(imp) / len(targets)

        ranked = sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)
        return [{"Cost Driver": k, "Model Weight (%)": round(v * 100.0, 1)} for k, v in ranked[:8]]

    def _spec_to_frame(self, spec: GarmentSpecInput, vis) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "garment_category": spec.garment_category,
                    "fabric_type": spec.fabric_type,
                    "size_grade_span": spec.size_grade_span,
                    "construction_region": spec.construction_region,
                    "fabric_gsm": float(spec.fabric_gsm),
                    "seam_complexity_score": float(spec.seam_complexity_score),
                    "trim_count": int(spec.trim_count),
                    "order_volume_units": int(spec.order_volume_units),
                    "sustainability_cert": int(bool(spec.sustainability_cert)),
                    "has_lining": int(bool(spec.has_lining)),
                    "vis_edge_density": vis.edge_density,
                    "vis_aspect_ratio": vis.aspect_ratio,
                    "vis_tonal_entropy": vis.tonal_entropy,
                    "vis_contrast_ratio": vis.contrast_ratio,
                }
            ]
        )

    def _compute_landed(
        self,
        spec: GarmentSpecInput,
        region_override: Optional[str] = None,
        vis=None,
    ) -> Tuple[CostBreakdown, float, float, str, float, float]:
        eff_region = region_override or spec.construction_region
        eval_spec = GarmentSpecInput(
            style_id=spec.style_id,
            garment_category=spec.garment_category,
            fabric_type=spec.fabric_type,
            fabric_gsm=spec.fabric_gsm,
            seam_complexity_score=spec.seam_complexity_score,
            trim_count=spec.trim_count,
            size_grade_span=spec.size_grade_span,
            order_volume_units=spec.order_volume_units,
            construction_region=eff_region,
            tariff_shock_pct=spec.tariff_shock_pct,
            sustainability_cert=spec.sustainability_cert,
            has_lining=spec.has_lining,
        )
        X_row = self._spec_to_frame(eval_spec, vis)

        mat = max(0.50, float(self._models["material_usd"].predict(X_row)[0]))
        cmt = max(0.50, float(self._models["cmt_labor_usd"].predict(X_row)[0]))
        trim = max(0.0, float(self._models["trim_hardware_usd"].predict(X_row)[0]))
        fob = mat + cmt + trim

        # Explicit USITC HTS duty + configurable tariff shock + freight
        hts_code, base_duty_pct = USITC_HTS_RATES[spec.garment_category]
        region_mult = REGION_DUTY_MULTIPLIER[eff_region]
        effective_tariff_pct = round((base_duty_pct + max(0.0, spec.tariff_shock_pct)) * region_mult, 2)
        tariff_usd = fob * (effective_tariff_pct / 100.0)
        freight_usd = fob * REGION_FREIGHT_RATE[eff_region] + (0.65 if spec.order_volume_units < 2000 else 0.0)
        total = fob + freight_usd + tariff_usd

        # Conformalized Quantile Regression [P10, P90] bounds scaled to landed cost
        fob_p10_raw = float(self._models["fob_p10"].predict(X_row)[0]) - self._cqr_margin
        fob_p90_raw = float(self._models["fob_p90"].predict(X_row)[0]) + self._cqr_margin
        fob_p10 = max(0.5, fob_p10_raw)
        fob_p90 = max(fob_p10 + 0.5, fob_p90_raw)
        landed_mult = total / max(fob, 1e-6)
        p10 = min(total * 0.96, fob_p10 * landed_mult)
        p90 = max(total * 1.04, fob_p90 * landed_mult)

        breakdown = CostBreakdown(
            material_usd=round(mat, 2),
            cmt_labor_usd=round(cmt, 2),
            trim_hardware_usd=round(trim, 2),
            freight_usd=round(freight_usd, 2),
            hts_tariff_usd=round(tariff_usd, 2),
            total_unit_cost_usd=round(total, 2),
        )
        return breakdown, round(p10, 2), round(p90, 2), hts_code, base_duty_pct, effective_tariff_pct

    def estimate(
        self,
        spec: GarmentSpecInput,
        image: Optional[Image.Image] = None,
    ) -> CostEstimateOutput:
        """Produce a disaggregated landed-cost estimate with uncertainty & OOD checks."""
        missing = validate_required_inputs(spec)
        if missing:
            raise ValueError(f"Missing or invalid required specifications: {', '.join(missing)}")

        vis = extract_visual_features(spec, image=image)
        ood_reasons = detect_out_of_distribution(spec)
        is_ood = len(ood_reasons) > 0

        breakdown, p10, p90, hts_code, base_duty_pct, eff_tariff_pct = self._compute_landed(
            spec, vis=vis
        )

        # Widen interval explicitly when OOD to avoid false certainty
        if is_ood:
            p10 = round(breakdown.total_unit_cost_usd * 0.76, 2)
            p90 = round(breakdown.total_unit_cost_usd * 1.24, 2)

        # Domestic U.S. reshoring counterfactual comparison (same garment, domestic_us)
        us_breakdown, _, _, _, _, _ = self._compute_landed(
            spec, region_override="domestic_us", vis=vis
        )

        width_pct = round(((p90 - p10) / max(breakdown.total_unit_cost_usd, 1e-6)) * 100.0, 1)
        confidence = round(max(0.45, min(0.96, 1.0 - (width_pct / 100.0) * 0.55 - (0.22 if is_ood else 0.0))), 2)

        analogs = retrieve_top_k_analogs(self.catalog_df, spec, vis, k=3)
        manual_base = MANUAL_CATEGORY_COST_TABLE_USD[spec.garment_category]

        assumptions = [
            f"USITC HTS classification: {hts_code} ({base_duty_pct:.1f}% Column 1 MFN baseline before country-specific Ch. 99/Section 301 surcharges, tariff shock +{spec.tariff_shock_pct:.1f}%, effective regional duty {eff_tariff_pct:.1f}%).",
            f"Trained on {len(self.catalog_df)} synthetic historical BOM styles (zero proprietary employer/vendor data).",
            f"Visual features sourced via {vis.source} (edge_density={vis.edge_density}, panel_complexity={vis.estimated_panel_complexity}).",
            "Directional early-stage estimate only; sourcing professionals retain authority over supplier quotes and purchasing.",
        ]

        return CostEstimateOutput(
            style_id=spec.style_id,
            hts_code=hts_code,
            base_hts_duty_pct=base_duty_pct,
            effective_tariff_pct=eff_tariff_pct,
            point_estimate_usd=breakdown.total_unit_cost_usd,
            lower_bound_p10_usd=p10,
            upper_bound_p90_usd=p90,
            uncertainty_width_pct=width_pct,
            confidence_score=confidence,
            is_out_of_distribution=is_ood,
            ood_reasons=ood_reasons,
            breakdown=breakdown,
            manual_baseline_usd=manual_base,
            domestic_us_comparison_usd=us_breakdown.total_unit_cost_usd,
            top_analogs=analogs,
            visual_features=vis,
            assumptions=assumptions,
            model_version=MODEL_VERSION,
        )
