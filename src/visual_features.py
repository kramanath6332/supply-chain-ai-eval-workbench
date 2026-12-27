"""Lightweight non-proprietary visual feature extraction & BOM analog retrieval.

Extracts interpretable structural features from garment sketches/images using
Pillow (edge/seam density, silhouette aspect ratio, tonal entropy, contrast
ratio) and retrieves top-K nearest historical synthetic BOM analogs via cosine
similarity. Zero proprietary datasets or external vision API keys required.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from src.schemas import GarmentSpecInput, HistoricalAnalog, VisualFeatureVector


def extract_visual_features(
    spec: GarmentSpecInput,
    image: Optional[Image.Image] = None,
) -> VisualFeatureVector:
    """Extract structural features from an uploaded sketch or deterministic spec proxy."""
    pil_img = image
    if pil_img is None and spec.image_path:
        p = Path(spec.image_path)
        if p.exists():
            pil_img = Image.open(p)

    if pil_img is not None:
        gray = pil_img.convert("L").resize((128, 128))
        arr = np.asarray(gray, dtype=np.float32) / 255.0

        # Edge / seam complexity via Sobel-like FIND_EDGES filter
        edges = np.asarray(gray.filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
        edge_density = float(np.mean(edges > 0.12))

        # Silhouette bounding box aspect ratio (width / height of non-white ink)
        ink_mask = arr < 0.88
        if np.any(ink_mask):
            ys, xs = np.where(ink_mask)
            h = max(1, int(ys.max() - ys.min()))
            w = max(1, int(xs.max() - xs.min()))
            aspect_ratio = float(np.clip(w / h, 0.35, 1.60))
        else:
            aspect_ratio = 0.80

        # Shannon tonal entropy over 32 bins
        hist, _ = np.histogram(arr, bins=32, range=(0.0, 1.0), density=True)
        probs = hist[hist > 0]
        probs = probs / probs.sum()
        tonal_entropy = float(-np.sum(probs * np.log2(probs)))

        # Contrast ratio (P95 - P05 luminance spread)
        contrast_ratio = float(np.clip(np.percentile(arr, 95) - np.percentile(arr, 5), 0.05, 1.0))

        # Interpretable 1-5 complexity estimate combining edge density & entropy
        est_complexity = float(np.clip(1.0 + 7.5 * edge_density + 0.35 * tonal_entropy, 1.0, 5.0))
        return VisualFeatureVector(
            edge_density=round(edge_density, 4),
            aspect_ratio=round(aspect_ratio, 4),
            tonal_entropy=round(tonal_entropy, 4),
            contrast_ratio=round(contrast_ratio, 4),
            estimated_panel_complexity=round(est_complexity, 2),
            source="image_analysis",
        )

    # Deterministic spec-based visual proxy when no sketch file is attached
    comp = float(spec.sketch_complexity_hint or spec.seam_complexity_score or 2.5)
    trims = int(spec.trim_count or 4)
    cat = spec.garment_category or "tee"
    edge_density = float(np.clip(0.08 + 0.045 * comp + 0.004 * trims, 0.05, 0.45))
    aspect_ratio = 0.90 if cat in ("active_legging", "puffer_coat") else 0.72
    tonal_entropy = float(np.clip(2.0 + 0.55 * comp + (0.35 if spec.has_lining else 0.0), 1.5, 6.0))
    contrast_ratio = float(np.clip(0.20 + 0.025 * trims, 0.10, 0.85))
    return VisualFeatureVector(
        edge_density=round(edge_density, 4),
        aspect_ratio=round(aspect_ratio, 4),
        tonal_entropy=round(tonal_entropy, 4),
        contrast_ratio=round(contrast_ratio, 4),
        estimated_panel_complexity=round(float(np.clip(comp, 1.0, 5.0)), 2),
        source="synthetic_spec_proxy",
    )


def retrieve_top_k_analogs(
    catalog_df: pd.DataFrame,
    spec: GarmentSpecInput,
    vis: VisualFeatureVector,
    k: int = 3,
) -> List[HistoricalAnalog]:
    """Retrieve top-K nearest synthetic historical BOM styles via cosine similarity."""
    # Filter preference: prioritize same garment category if available, else full catalog
    subset = catalog_df[catalog_df["garment_category"] == spec.garment_category]
    if len(subset) < k:
        subset = catalog_df

    query_vec = np.array(
        [
            float(spec.fabric_gsm or 220.0) / 400.0,
            float(spec.seam_complexity_score or 2.5) / 5.0,
            float(spec.trim_count or 4) / 15.0,
            float(1.0 if spec.has_lining else 0.0),
            vis.edge_density * 2.0,
            vis.tonal_entropy / 5.0,
        ],
        dtype=np.float64,
    )

    mat = np.column_stack(
        [
            subset["fabric_gsm"].to_numpy(dtype=np.float64) / 400.0,
            subset["seam_complexity_score"].to_numpy(dtype=np.float64) / 5.0,
            subset["trim_count"].to_numpy(dtype=np.float64) / 15.0,
            subset["has_lining"].to_numpy(dtype=np.float64),
            subset["vis_edge_density"].to_numpy(dtype=np.float64) * 2.0,
            subset["vis_tonal_entropy"].to_numpy(dtype=np.float64) / 5.0,
        ]
    )

    q_norm = math.sqrt(float(np.dot(query_vec, query_vec))) + 1e-9
    m_norms = np.linalg.norm(mat, axis=1) + 1e-9
    sims = (mat @ query_vec) / (m_norms * q_norm)

    top_idx = np.argsort(-sims)[:k]
    analogs: List[HistoricalAnalog] = []
    for idx in top_idx:
        row = subset.iloc[int(idx)]
        analogs.append(
            HistoricalAnalog(
                style_id=str(row["style_id"]),
                garment_category=str(row["garment_category"]),
                fabric_type=str(row["fabric_type"]),
                fabric_gsm=float(row["fabric_gsm"]),
                reference_unit_cost_usd=float(row["total_unit_cost_usd"]),
                similarity_score=round(float(sims[int(idx)]), 4),
            )
        )
    return analogs
