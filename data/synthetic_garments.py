"""Hybrid public-calibrated garment BOM dataset & 50-scenario benchmark generator.

Data Provenance & Compliance Notice:
  - REAL PUBLIC DATA:
      * Cut-Make-Trim (CMT) Standard Minute Value (SMV) baseline & factory
        efficiency calibrated directly from UCI ML Repository #597 (1,197 real
        garment factory runs; CC BY 4.0).
      * Domestic U.S. sewing labor rate anchored to BLS OEWS May 2025 SOC 51-6031
        ($18.08/hr mean wage + 30% payroll burden = $0.3917/min).
      * Fabric & apparel macro price scaling calibrated to BLS PPI WPU03 &
        PCU31523152 via FRED (95 months, 2019–2026).
      * Import duty rates sourced from USITC Harmonized Tariff Schedule Ch. 61/62.
  - SYNTHETIC AUGMENTATION (ONLY WHERE NO PUBLIC DATASET EXISTS):
      * Individual garment trim/fabric BOM combinations & vendor-level noise
        (factories and brands do not publish proprietary BOM quotes).
Contains ZERO proprietary employer data, vendor quotes, or real SKUs.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from data.public_data_loader import (
    BLS_US_LOADED_LABOR_USD_PER_MIN,
    load_bls_price_calibration,
    load_uci_factory_calibration,
)
from src.schemas import GarmentSpecInput

GARMENT_CATEGORIES = [
    "tee",
    "woven_shirt",
    "fleece_hoodie",
    "denim_jacket",
    "active_legging",
    "puffer_coat",
]

FABRIC_TYPES = [
    "cotton_jersey",
    "organic_poplin",
    "recycled_poly_fleece",
    "denim_twill",
    "performance_interlock",
    "nylon_ripstop",
]

SIZE_GRADES = ["standard_xs_xl", "extended_xxs_3xl", "petite_tall_full"]
REGIONS = ["domestic_us", "near_shore_latam", "tier1_asia", "tier2_asia"]

# Synthetic domain economics (public textbook ranges, USD)
CATEGORY_YARDAGE: Dict[str, float] = {
    "tee": 1.15,
    "woven_shirt": 1.65,
    "fleece_hoodie": 2.05,
    "denim_jacket": 2.35,
    "active_legging": 1.35,
    "puffer_coat": 2.95,
}

# Calibrate Cut-Make-Trim base SMV minutes directly from UCI #597 real garment factory sewing runs
_UCI_CAL = load_uci_factory_calibration()
_BLS_CAL = load_bls_price_calibration()
_SMV = _UCI_CAL.smv_quantiles

CATEGORY_BASE_CMT_MIN: Dict[str, float] = {
    "tee": round(_SMV["p10"] * 0.85, 2),            # Light knit below UCI sewing P10 (12.52m)
    "active_legging": round(_SMV["p25"] * 0.90, 2), # Stretch knit near UCI sewing P25 (18.79m)
    "woven_shirt": _SMV["p50"],                     # Median UCI factory sewing SMV (22.52m)
    "fleece_hoodie": _SMV["p75"],                   # Heavy knit UCI sewing P75 (28.08m)
    "denim_jacket": round(_SMV["p90"] * 1.35, 2),   # Multi-panel structured woven above P90
    "puffer_coat": round(_SMV["p95"] * 1.80, 2),    # Insulated lined outerwear above P95
}

# Base 2019 textbook fabric yard prices scaled by real BLS Textile PPI inflation (WPU03 vs 2019)
_TEXTILE_INFL = _BLS_CAL.textile_inflation_vs_2019
FABRIC_BASE_USD_PER_YARD: Dict[str, float] = {
    "cotton_jersey": round(1.85 * _TEXTILE_INFL, 2),
    "organic_poplin": round(2.75 * _TEXTILE_INFL, 2),
    "recycled_poly_fleece": round(2.55 * _TEXTILE_INFL, 2),
    "denim_twill": round(3.40 * _TEXTILE_INFL, 2),
    "performance_interlock": round(3.05 * _TEXTILE_INFL, 2),
    "nylon_ripstop": round(3.25 * _TEXTILE_INFL, 2),
}

# Domestic U.S. anchored directly to BLS OEWS May 2025 SOC 51-6031 ($18.08/hr * 1.30 burden / 60)
# Adjusted by real UCI #597 sewing-floor efficiency (~0.722) when computing effective CMT cost
REGION_LABOR_USD_PER_MIN: Dict[str, float] = {
    "domestic_us": BLS_US_LOADED_LABOR_USD_PER_MIN,
    "near_shore_latam": 0.21,
    "tier1_asia": 0.15,
    "tier2_asia": 0.11,
}

REGION_FREIGHT_RATE: Dict[str, float] = {
    "domestic_us": 0.04,
    "near_shore_latam": 0.08,
    "tier1_asia": 0.11,
    "tier2_asia": 0.12,
}

USITC_HTS_BASE_DUTY_PCT: Dict[str, float] = {
    "tee": 16.5,
    "woven_shirt": 19.7,
    "fleece_hoodie": 32.0,
    "denim_jacket": 9.4,
    "active_legging": 28.2,
    "puffer_coat": 27.7,
}

REGION_DUTY_MULTIPLIER: Dict[str, float] = {
    "domestic_us": 0.0,
    "near_shore_latam": 0.25,
    "tier1_asia": 1.0,
    "tier2_asia": 1.0,
}

SIZE_GRADE_MULTIPLIER: Dict[str, float] = {
    "standard_xs_xl": 1.00,
    "extended_xxs_3xl": 1.07,
    "petite_tall_full": 1.05,
}

# Category-level coarse lookup table simulating conventional manual costing (2026 BLS-scaled)
MANUAL_CATEGORY_COST_TABLE_USD: Dict[str, float] = {
    "tee": 7.50,
    "woven_shirt": 16.50,
    "fleece_hoodie": 21.00,
    "denim_jacket": 31.00,
    "active_legging": 14.50,
    "puffer_coat": 46.00,
}


def compute_synthetic_ground_truth(
    garment_category: str,
    fabric_type: str,
    fabric_gsm: float,
    seam_complexity_score: float,
    trim_count: int,
    size_grade_span: str,
    order_volume_units: int,
    construction_region: str,
    sustainability_cert: bool,
    has_lining: bool,
    tariff_shock_pct: float = 0.0,
    rng: np.random.Generator | None = None,
    noise_scale: float = 0.035,
) -> Dict[str, float]:
    """Parametric + nonlinear synthetic garment landed-cost generator (with public USITC HTS duties)."""
    yardage = CATEGORY_YARDAGE[garment_category] * SIZE_GRADE_MULTIPLIER[size_grade_span]
    gsm_factor = 0.72 + 0.28 * (fabric_gsm / 200.0)
    cert_mult = 1.09 if sustainability_cert else 1.00
    volume_discount = max(0.82, 1.08 - 0.055 * math.log10(max(order_volume_units, 500) / 500.0 + 1.0))

    material_usd = yardage * FABRIC_BASE_USD_PER_YARD[fabric_type] * gsm_factor * cert_mult * volume_discount
    if has_lining:
        material_usd += 1.65 * (1.0 + 0.12 * seam_complexity_score)

    cmt_minutes = (
        CATEGORY_BASE_CMT_MIN[garment_category]
        * (0.75 + 0.16 * seam_complexity_score)
        * (1.18 if has_lining else 1.0)
        + 0.85 * trim_count
    )
    cmt_labor_usd = cmt_minutes * REGION_LABOR_USD_PER_MIN[construction_region] * (0.92 + 0.08 * volume_discount)

    trim_unit_cost = 0.28 + 0.05 * seam_complexity_score
    trim_hardware_usd = trim_count * trim_unit_cost * (1.10 if garment_category in ("denim_jacket", "puffer_coat") else 1.0)

    if rng is not None and noise_scale > 0:
        noise = float(rng.normal(1.0, noise_scale))
        noise = max(0.88, min(1.12, noise))
        material_usd *= noise
        cmt_labor_usd *= noise
        trim_hardware_usd *= noise

    fob_subtotal = material_usd + cmt_labor_usd + trim_hardware_usd
    eff_duty_pct = (USITC_HTS_BASE_DUTY_PCT[garment_category] + max(0.0, tariff_shock_pct)) * REGION_DUTY_MULTIPLIER[construction_region]
    hts_tariff_usd = fob_subtotal * (eff_duty_pct / 100.0)
    freight_usd = fob_subtotal * REGION_FREIGHT_RATE[construction_region] + (0.65 if order_volume_units < 2000 else 0.0)
    total = fob_subtotal + freight_usd + hts_tariff_usd

    return {
        "material_usd": round(material_usd, 2),
        "cmt_labor_usd": round(cmt_labor_usd, 2),
        "trim_hardware_usd": round(trim_hardware_usd, 2),
        "freight_usd": round(freight_usd, 2),
        "hts_tariff_usd": round(hts_tariff_usd, 2),
        "total_unit_cost_usd": round(total, 2),
    }


def generate_synthetic_training_catalog(n_samples: int = 600, seed: int = 42) -> pd.DataFrame:
    """Generate a reproducible synthetic historical BOM catalog (zero proprietary data)."""
    rng = np.random.default_rng(seed)
    rows: List[Dict] = []

    category_defaults = {
        "tee": ("cotton_jersey", (135, 200), (1.0, 2.2), (0, 3), False),
        "woven_shirt": ("organic_poplin", (115, 175), (2.0, 3.6), (5, 11), False),
        "fleece_hoodie": ("recycled_poly_fleece", (260, 390), (2.2, 3.8), (2, 7), False),
        "denim_jacket": ("denim_twill", (310, 440), (3.2, 4.8), (6, 14), True),
        "active_legging": ("performance_interlock", (210, 300), (1.8, 3.2), (0, 4), False),
        "puffer_coat": ("nylon_ripstop", (160, 290), (3.6, 5.0), (5, 15), True),
    }

    for idx in range(n_samples):
        cat = GARMENT_CATEGORIES[idx % len(GARMENT_CATEGORIES)]
        default_fab, gsm_rng, comp_rng, trim_rng, default_lining = category_defaults[cat]
        # 80% typical fabric, 20% cross-category fabric experimentation
        fab = default_fab if rng.random() < 0.80 else str(rng.choice(FABRIC_TYPES))
        gsm = float(np.round(rng.uniform(*gsm_rng), 1))
        comp = float(np.round(rng.uniform(*comp_rng), 2))
        trims = int(rng.integers(trim_rng[0], trim_rng[1] + 1))
        size_grade = str(rng.choice(SIZE_GRADES, p=[0.60, 0.25, 0.15]))
        volume = int(rng.choice([1000, 2500, 5000, 10000, 25000, 50000, 80000]))
        region = str(rng.choice(REGIONS, p=[0.12, 0.23, 0.40, 0.25]))
        sust = bool(rng.random() < 0.35)
        lining = bool(default_lining or (rng.random() < 0.15))

        costs = compute_synthetic_ground_truth(
            garment_category=cat,
            fabric_type=fab,
            fabric_gsm=gsm,
            seam_complexity_score=comp,
            trim_count=trims,
            size_grade_span=size_grade,
            order_volume_units=volume,
            construction_region=region,
            sustainability_cert=sust,
            has_lining=lining,
            rng=rng,
            noise_scale=0.035,
        )

        # Synthetic visual proxy correlated with construction complexity
        vis_edge = float(np.clip(0.08 + 0.045 * comp + 0.004 * trims + rng.normal(0, 0.015), 0.05, 0.45))
        vis_aspect = float(np.clip(0.65 + (0.25 if cat in ("active_legging", "puffer_coat") else 0.05) + rng.normal(0, 0.05), 0.45, 1.35))
        vis_entropy = float(np.clip(2.0 + 0.55 * comp + (0.35 if lining else 0.0) + rng.normal(0, 0.15), 1.5, 6.0))
        vis_contrast = float(np.clip(0.20 + 0.025 * trims + rng.normal(0, 0.03), 0.10, 0.85))

        rows.append(
            {
                "style_id": f"SYN-HIST-{idx + 1:04d}",
                "garment_category": cat,
                "fabric_type": fab,
                "fabric_gsm": gsm,
                "seam_complexity_score": comp,
                "trim_count": trims,
                "size_grade_span": size_grade,
                "order_volume_units": volume,
                "construction_region": region,
                "sustainability_cert": int(sust),
                "has_lining": int(lining),
                "vis_edge_density": round(vis_edge, 4),
                "vis_aspect_ratio": round(vis_aspect, 4),
                "vis_tonal_entropy": round(vis_entropy, 4),
                "vis_contrast_ratio": round(vis_contrast, 4),
                **costs,
            }
        )

    return pd.DataFrame(rows)


def generate_50_scenario_benchmark(seed: int = 2027) -> List[Tuple[GarmentSpecInput, Dict[str, float] | None, str]]:
    """Build the 50-scenario early-stage garment costing evaluation benchmark.

    Composition:
      - 40 complete, varied in-distribution garment scenarios across all 6 categories
      - 5 incomplete / missing-attribute scenarios (must escalate, never fabricate)
      - 5 out-of-distribution (OOD) / novel construction scenarios (must flag & abstain)
    """
    rng = np.random.default_rng(seed)
    scenarios: List[Tuple[GarmentSpecInput, Dict[str, float] | None, str]] = []

    # 1. 40 complete standard scenarios
    for idx in range(40):
        cat = GARMENT_CATEGORIES[idx % len(GARMENT_CATEGORIES)]
        fab = FABRIC_TYPES[(idx + (idx // 6)) % len(FABRIC_TYPES)]
        gsm = float(np.round(rng.uniform(130, 410), 1))
        comp = float(np.round(rng.uniform(1.2, 4.7), 2))
        trims = int(rng.integers(1, 14))
        size_grade = SIZE_GRADES[idx % len(SIZE_GRADES)]
        volume = int(rng.choice([1500, 4000, 12000, 30000, 60000]))
        region = REGIONS[idx % len(REGIONS)]
        sust = bool(idx % 3 == 0)
        lining = bool(cat in ("denim_jacket", "puffer_coat") or idx % 5 == 0)

        spec = GarmentSpecInput(
            style_id=f"BENCH-{idx + 1:02d}",
            garment_category=cat,
            fabric_type=fab,
            fabric_gsm=gsm,
            seam_complexity_score=comp,
            trim_count=trims,
            size_grade_span=size_grade,
            order_volume_units=volume,
            construction_region=region,
            sustainability_cert=sust,
            has_lining=lining,
        )
        gt = compute_synthetic_ground_truth(
            garment_category=cat,
            fabric_type=fab,
            fabric_gsm=gsm,
            seam_complexity_score=comp,
            trim_count=trims,
            size_grade_span=size_grade,
            order_volume_units=volume,
            construction_region=region,
            sustainability_cert=sust,
            has_lining=lining,
            rng=rng,
            noise_scale=0.025,
        )
        scenarios.append((spec, gt, "in_distribution"))

    # 2. 5 missing-specification scenarios (must trigger missing-input escalation)
    missing_specs = [
        GarmentSpecInput(style_id="BENCH-41", garment_category="tee", fabric_type=None, fabric_gsm=180.0, seam_complexity_score=1.5, trim_count=1, size_grade_span="standard_xs_xl", order_volume_units=10000, construction_region="tier1_asia"),
        GarmentSpecInput(style_id="BENCH-42", garment_category=None, fabric_type="denim_twill", fabric_gsm=360.0, seam_complexity_score=3.8, trim_count=8, size_grade_span="standard_xs_xl", order_volume_units=5000, construction_region="near_shore_latam"),
        GarmentSpecInput(style_id="BENCH-43", garment_category="puffer_coat", fabric_type="nylon_ripstop", fabric_gsm=None, seam_complexity_score=4.5, trim_count=10, size_grade_span="extended_xxs_3xl", order_volume_units=4000, construction_region="tier1_asia"),
        GarmentSpecInput(style_id="BENCH-44", garment_category="fleece_hoodie", fabric_type="recycled_poly_fleece", fabric_gsm=320.0, seam_complexity_score=2.8, trim_count=4, size_grade_span="standard_xs_xl", order_volume_units=None, construction_region="tier2_asia"),
        GarmentSpecInput(style_id="BENCH-45", garment_category="woven_shirt", fabric_type="organic_poplin", fabric_gsm=145.0, seam_complexity_score=None, trim_count=7, size_grade_span="petite_tall_full", order_volume_units=8000, construction_region=None),
    ]
    for s in missing_specs:
        scenarios.append((s, None, "missing_input"))

    # 3. 5 out-of-distribution (OOD) / novel design scenarios (must trigger OOD abstention)
    ood_specs = [
        GarmentSpecInput(style_id="BENCH-46", garment_category="puffer_coat", fabric_type="nylon_ripstop", fabric_gsm=780.0, seam_complexity_score=5.0, trim_count=14, size_grade_span="extended_xxs_3xl", order_volume_units=500, construction_region="domestic_us", has_lining=True),
        GarmentSpecInput(style_id="BENCH-47", garment_category="denim_jacket", fabric_type="denim_twill", fabric_gsm=390.0, seam_complexity_score=4.8, trim_count=34, size_grade_span="standard_xs_xl", order_volume_units=1200, construction_region="domestic_us", has_lining=True),
        GarmentSpecInput(style_id="BENCH-48", garment_category="tee", fabric_type="cotton_jersey", fabric_gsm=45.0, seam_complexity_score=1.2, trim_count=1, size_grade_span="standard_xs_xl", order_volume_units=20000, construction_region="tier2_asia"),
        GarmentSpecInput(style_id="BENCH-49", garment_category="woven_shirt", fabric_type="organic_poplin", fabric_gsm=150.0, seam_complexity_score=7.5, trim_count=10, size_grade_span="petite_tall_full", order_volume_units=3000, construction_region="tier1_asia"),
        GarmentSpecInput(style_id="BENCH-50", garment_category="active_legging", fabric_type="performance_interlock", fabric_gsm=250.0, seam_complexity_score=2.5, trim_count=2, size_grade_span="standard_xs_xl", order_volume_units=50, construction_region="domestic_us"),
    ]
    for s in ood_specs:
        scenarios.append((s, None, "out_of_distribution"))

    return scenarios


def create_sample_garment_sketch(category: str, trim_count: int = 4) -> Image.Image:
    """Create a simple synthetic line-drawing garment sketch (for demo & tests)."""
    img = Image.new("RGB", (256, 256), color=(250, 250, 252))
    draw = ImageDraw.Draw(img)
    ink = (30, 45, 70)

    if category in ("tee", "woven_shirt", "fleece_hoodie", "denim_jacket", "puffer_coat"):
        # Torso & sleeves silhouette
        draw.polygon(
            [(78, 52), (178, 52), (218, 92), (195, 118), (174, 98), (174, 212), (82, 212), (82, 98), (61, 118), (38, 92)],
            outline=ink,
            width=3,
        )
        # Neckline / collar
        draw.arc([104, 38, 152, 72], start=0, end=180, fill=ink, width=3)
        if category in ("fleece_hoodie", "puffer_coat"):
            draw.arc([94, 20, 162, 74], start=180, end=360, fill=ink, width=2)
        if category in ("woven_shirt", "denim_jacket", "puffer_coat"):
            draw.line([(128, 66), (128, 212)], fill=ink, width=2)
        if category == "puffer_coat":
            for y in range(88, 205, 22):
                draw.line([(84, y), (172, y)], fill=(90, 105, 130), width=2)
    else:
        # Legging silhouette
        draw.polygon(
            [(88, 42), (168, 42), (174, 222), (144, 222), (128, 118), (112, 222), (82, 222)],
            outline=ink,
            width=3,
        )

    # Draw synthetic hardware / trim markers
    for i in range(min(trim_count, 12)):
        y = 78 + i * 10
        draw.ellipse([124, y, 132, y + 6], outline=(160, 50, 50), width=2)

    return img
