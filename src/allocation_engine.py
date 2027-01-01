"""Module 2: Stockout-De-Censored Size-Level Forecasting & Constrained LP Allocation Engine.

Stage 1: Recovers latent unconstrained demand on historical stockout weeks and trains
         a scikit-learn GradientBoostingRegressor evaluated on out-of-time holdout weeks.
Stage 2: Solves a constrained Linear Program (scipy.optimize.linprog / HiGHS) maximizing
         expected net margin minus shipping and excess-inventory holding/markdown costs,
         strictly enforcing warehouse supply caps, store fixture capacities, and minimum
         visual presentation constraints.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data.synthetic_retail_network import (
    NATIONAL_STATIC_CURVE,
    NETWORK_STORE_PROFILES,
    SIZES,
    generate_network_sales_history,
)
from src.schemas import (
    AllocationOutput,
    AllocationRequestInput,
    StoreSizeAllocationRow,
)

MODEL_VERSION = "alloc-cv-stacking-lp-v2.0-census"
ALLOC_BUNDLE_PATH = Path(__file__).resolve().parent.parent / "models" / "allocation_bundle.joblib"


def decensor_stockout_history(df: pd.DataFrame) -> pd.DataFrame:
    """Recover unconstrained demand estimates on historical right-censored stockout weeks.

    Uses only observable POS fields (observed_sales, on_hand_start, days_in_stock,
    stocked_out) via daily sell-through velocity extrapolation with Empirical Bayes
    damping — never peeks at synthetic ground truth during training.
    """
    out = df.copy()
    has_days = "days_in_stock" in out.columns

    decensored = []
    for _, row in out.iterrows():
        obs = float(row["observed_sales"])
        if int(row["stocked_out"]) == 0:
            decensored.append(obs)
        elif has_days:
            days = float(np.clip(row["days_in_stock"], 1.0, 6.95))
            # Daily sales-velocity de-censoring (obs / fraction_of_week_in_stock),
            # conservatively capped at 3.0x observed sales to bound noise on short intervals
            velocity_est = obs * min(3.0, 7.0 / days)
            # Light shrinkage (90% velocity, 10% conservative floor) to stabilize small-count Poisson variance
            est = 0.90 * velocity_est + 0.10 * (obs * 1.15)
            decensored.append(round(max(obs, est), 2))
        else:
            decensored.append(round(obs * 1.25, 2))
    out["decensored_demand"] = decensored
    return out


class RetailAllocationEngine:
    """Two-stage De-Censored GBDT Forecaster + SciPy HiGHS Constrained LP Solver."""

    def __init__(self, seed: int = 101) -> None:
        self.seed = seed
        self._histories: Dict[str, pd.DataFrame] = {}
        self._models: Dict[str, Pipeline] = {}
        self._holdout_wape: Dict[str, float] = {}
        self._holdout_truth: Dict[str, Dict[Tuple[str, str], float]] = {}
        self._holdout_pred: Dict[str, Dict[Tuple[str, str], float]] = {}
        self._leaderboards: Dict[str, List[Dict]] = {}
        self._fit_diagnostics: Dict[str, Dict] = {}
        self._cached_feature_importance: Dict[str, List[Dict[str, float | str]]] = {}

        if seed == 101 and ALLOC_BUNDLE_PATH.exists():
            bundle = joblib.load(ALLOC_BUNDLE_PATH)
            self._histories = bundle["histories"]
            self._models = bundle["models"]
            self._holdout_wape = bundle["holdout_wape"]
            self._holdout_truth = bundle["holdout_truth"]
            self._holdout_pred = bundle["holdout_pred"]
            self._leaderboards = bundle.get("leaderboards", {})
            self._fit_diagnostics = bundle.get("fit_diagnostics", {})
            self._cached_feature_importance = bundle.get("feature_importance", {})
        else:
            for net in NETWORK_STORE_PROFILES:
                raw = generate_network_sales_history(network_name=net, n_weeks=56, seed=seed)
                dec = decensor_stockout_history(raw)
                self._histories[net] = dec
                self._fit_network(net, dec)

    def _fit_network(self, network_name: str, df: pd.DataFrame) -> None:
        # Strict time-based holdout: train weeks 1-48, evaluate weeks 49-56
        train = df[df["week"] <= 48].copy()
        test = df[df["week"] > 48].copy()

        # Compute store-size rolling historical mean strictly from training period
        ss_stats = (
            train.groupby(["store_id", "size"])["decensored_demand"]
            .mean()
            .rename("hist_store_size_mean")
        )
        train = train.merge(ss_stats, on=["store_id", "size"], how="left")
        test = test.merge(ss_stats, on=["store_id", "size"], how="left")

        cat_cols = ["store_id", "store_tier", "size"]
        num_cols = ["season_sin", "season_cos", "census_seasonal_idx", "promo_flag", "hist_store_size_mean"]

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
                        n_estimators=110,
                        max_depth=3,
                        learning_rate=0.07,
                        random_state=self.seed,
                    ),
                ),
            ]
        )
        pipe.fit(train[cat_cols + num_cols], train["decensored_demand"])
        self._models[network_name] = pipe

        preds = np.maximum(1.0, pipe.predict(test[cat_cols + num_cols]))
        test["pred_demand"] = preds

        # Evaluate WAPE against true unconstrained demand on holdout weeks
        truth_arr = test["true_unconstrained_demand"].to_numpy(dtype=np.float64)
        wape = float(np.sum(np.abs(truth_arr - preds)) / max(np.sum(truth_arr), 1.0) * 100.0)
        self._holdout_wape[network_name] = round(wape, 2)

        # Store average weekly holdout demand & predictions for allocation simulation
        self._holdout_truth[network_name] = (
            test.groupby(["store_id", "size"])["true_unconstrained_demand"].mean().to_dict()
        )
        self._holdout_pred[network_name] = (
            test.groupby(["store_id", "size"])["pred_demand"].mean().to_dict()
        )

    def get_model_leaderboard(self, network_name: str) -> List[Dict]:
        """Return TimeSeriesSplit CV model tournament leaderboard for a retail network."""
        return list(self._leaderboards.get(network_name, []))

    def get_fit_diagnostics(self, network_name: str) -> Dict:
        """Return Train WAPE vs. Out-of-Time Holdout WAPE generalization check."""
        return dict(self._fit_diagnostics.get(network_name, {}))

    def get_demand_forecast_timeseries(
        self,
        network_name: str = "northeast_apparel",
        store_id: Optional[str] = None,
        size: Optional[str] = None,
    ) -> Dict:
        """Return weekly 56-week POS history + out-of-time ML forecast (Weeks 49-56) and actuals."""
        net = network_name if network_name in self._histories else "northeast_apparel"
        df = self._histories[net].copy()
        available_stores = sorted(df["store_id"].unique().tolist())

        train = df[df["week"] <= 48].copy()
        test = df[df["week"] > 48].copy()
        ss_stats = (
            train.groupby(["store_id", "size"])["decensored_demand"]
            .mean()
            .rename("hist_store_size_mean")
        )
        test = test.merge(ss_stats, on=["store_id", "size"], how="left")
        cat_cols = ["store_id", "store_tier", "size"]
        num_cols = ["season_sin", "season_cos", "census_seasonal_idx", "promo_flag", "hist_store_size_mean"]
        test["forecast_demand"] = np.maximum(1.0, self._models[net].predict(test[cat_cols + num_cols]))

        applied_store: Optional[str] = None
        if store_id:
            match = next((s for s in available_stores if s.lower() == store_id.strip().lower()), None)
            if match:
                applied_store = match
                train = train[train["store_id"] == match]
                test = test[test["store_id"] == match]

        applied_size: Optional[str] = None
        if size:
            sz_clean = size.strip().upper()
            if sz_clean in SIZES:
                applied_size = sz_clean
                train = train[train["size"] == sz_clean]
                test = test[test["size"] == sz_clean]

        points: List[Dict] = []
        stockout_weeks_count = 0
        for w in sorted(train["week"].unique().tolist()):
            sub = train[train["week"] == w]
            so_cnt = int(sub["stocked_out"].sum())
            if so_cnt > 0:
                stockout_weeks_count += 1
            points.append(
                {
                    "week": int(w),
                    "label": f"W{int(w)}",
                    "phase": "history",
                    "observed_sales": round(float(sub["observed_sales"].sum()), 1),
                    "decensored_demand": round(float(sub["decensored_demand"].sum()), 1),
                    "forecast_demand": None,
                    "actual_unconstrained_demand": None,
                    "stockout_events": so_cnt,
                }
            )

        fc_vals: List[float] = []
        act_vals: List[float] = []
        for w in sorted(test["week"].unique().tolist()):
            sub = test[test["week"] == w]
            so_cnt = int(sub["stocked_out"].sum())
            obs = round(float(sub["observed_sales"].sum()), 1)
            fc = round(float(sub["forecast_demand"].sum()), 1)
            act = round(float(sub["true_unconstrained_demand"].sum()), 1)
            fc_vals.append(fc)
            act_vals.append(act)
            points.append(
                {
                    "week": int(w),
                    "label": f"W{int(w)}",
                    "phase": "holdout",
                    "observed_sales": obs,
                    "decensored_demand": None,
                    "forecast_demand": fc,
                    "actual_unconstrained_demand": act,
                    "stockout_events": so_cnt,
                }
            )

        # Row-level WAPE on the selected slice + weekly aggregate WAPE matching the plotted curve
        if len(test):
            t_arr = test["true_unconstrained_demand"].to_numpy(dtype=np.float64)
            p_arr = test["forecast_demand"].to_numpy(dtype=np.float64)
            slice_wape = round(float(np.sum(np.abs(t_arr - p_arr)) / max(np.sum(t_arr), 1.0) * 100.0), 2)
        else:
            slice_wape = float(self._holdout_wape[net])

        weekly_wape = round(
            float(sum(abs(a - f) for a, f in zip(act_vals, fc_vals)) / max(sum(act_vals), 1.0) * 100.0),
            2,
        )

        fit = self.get_fit_diagnostics(net)
        net_label = "Northeast Apparel" if net == "northeast_apparel" else "Sunbelt Athleisure"
        scope_parts = [net_label]
        if applied_store:
            scope_parts.append(applied_store)
        if applied_size:
            scope_parts.append(f"Size {applied_size}")
        return {
            "series_type": "store_forecast",
            "network_name": net,
            "network_label": net_label,
            "store_id": applied_store,
            "size": applied_size,
            "title": f"{' · '.join(scope_parts)} — 56-Week Demand & 8-Week ML Forecast",
            "source": "Synthetic POS calibrated to real U.S. Census MRTS NAICS 448 seasonality (Weeks 49–56 out-of-time holdout)",
            "unit": "units",
            "model_winner": fit.get("winner") or "Demand ML Ensemble",
            "holdout_wape_pct": slice_wape,
            "weekly_aggregate_wape_pct": weekly_wape,
            "total_forecast_units_8wk": round(sum(fc_vals), 1),
            "total_actual_units_8wk": round(sum(act_vals), 1),
            "stockout_weeks_count": stockout_weeks_count,
            "available_stores": available_stores,
            "feature_importance": self.get_feature_importance(net)[:5],
            "points": points,
        }

    def get_feature_importance(self, network_name: str) -> List[Dict[str, float | str]]:
        """Return plain-English feature importance for a network's trained demand forecaster."""
        if network_name in self._cached_feature_importance:
            return list(self._cached_feature_importance[network_name])
        pipe = self._models[network_name]
        cat_cols = ["store_id", "store_tier", "size"]
        readable = {
            "hist_store_size_mean": "Store-Specific Size Sales History (Stockout-Corrected)",
            "census_seasonal_idx": "U.S. Census Monthly Retail Seasonality (NAICS 448)",
            "promo_flag": "Promotional / Holiday Event Lift",
            "season_sin": "Calendar Week Cycle (Sine)",
            "season_cos": "Calendar Week Cycle (Cosine)",
            "store_id": "Individual Store Location",
            "store_tier": "Store Type (Urban Flagship vs Mall vs Outlet)",
            "size": "Garment Size (XS–XXL)",
        }
        raw_names = list(pipe.named_steps["prep"].get_feature_names_out())
        raw_imps = pipe.named_steps["reg"].feature_importances_
        grouped: Dict[str, float] = {}
        for fname, imp in zip(raw_names, raw_imps):
            clean = fname.split("__", 1)[-1]
            base = clean
            for c in cat_cols:
                if clean.startswith(f"{c}_"):
                    base = c
                    break
            label = readable.get(base, base)
            grouped[label] = grouped.get(label, 0.0) + float(imp)
        ranked = sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)
        return [{"Demand Driver": k, "Model Weight (%)": round(v * 100.0, 1)} for k, v in ranked if v > 0.005]

    def _static_baseline_allocation(
        self,
        stores: List[str],
        wh_supply: Dict[str, int],
        store_cap: Dict[str, int],
        min_pres: int,
    ) -> Dict[Tuple[str, str], int]:
        """Conventional static national size-curve allocation proportional to store capacity."""
        cap_total = sum(store_cap[s] for s in stores)
        alloc: Dict[Tuple[str, str], int] = {}
        store_used = {s: 0 for s in stores}

        for sz in SIZES:
            avail = wh_supply[sz]
            # Assign minimum presentation first
            for s in stores:
                alloc[(s, sz)] = min_pres
                store_used[s] += min_pres
                avail -= min_pres
            # Distribute remainder purely by store capacity share (ignoring local size skew)
            if avail > 0:
                for s in stores:
                    share = int(math.floor(avail * (store_cap[s] / max(cap_total, 1))))
                    room = max(0, store_cap[s] - store_used[s])
                    add = min(share, room)
                    alloc[(s, sz)] += add
                    store_used[s] += add
        return alloc

    def _evaluate_allocation(
        self,
        alloc: Dict[Tuple[str, str], int],
        truth_demand: Dict[Tuple[str, str], float],
        req: AllocationRequestInput,
    ) -> Tuple[float, int, float]:
        """Compute stockout rate %, excess inventory units, and expected net margin USD."""
        total_demand = 0.0
        total_unmet = 0.0
        total_excess = 0.0
        net_margin = 0.0

        for (s, sz), qty in alloc.items():
            d = truth_demand[(s, sz)]
            sold = min(float(qty), d)
            unmet = max(0.0, d - float(qty))
            excess = max(0.0, float(qty) - d)
            ship = req.shipping_cost_by_store_usd.get(s, 1.8)

            total_demand += d
            total_unmet += unmet
            total_excess += excess
            net_margin += (
                sold * (req.unit_retail_price_usd - req.unit_cost_usd)
                - qty * ship
                - excess * req.unit_holding_markdown_cost_usd
            )

        stockout_rate = (total_unmet / max(total_demand, 1e-6)) * 100.0
        return round(stockout_rate, 2), int(round(total_excess)), round(net_margin, 2)

    def optimize_allocation(self, req: AllocationRequestInput) -> AllocationOutput:
        """Solve constrained LP allocation using HiGHS and benchmark vs static size curves."""
        if req.network_name not in NETWORK_STORE_PROFILES:
            raise ValueError(f"Unknown retail network: {req.network_name}")

        stores = list(req.store_capacity_by_store.keys())
        n_s = len(stores)
        n_k = len(SIZES)
        n_pairs = n_s * n_k

        # Explicit pre-solve feasibility check (NIST reliability gate)
        min_p = max(0, int(req.min_presentation_per_store_size))
        for sz in SIZES:
            if req.warehouse_supply_by_size.get(sz, 0) < n_s * min_p:
                return AllocationOutput(
                    scenario_id=req.scenario_id,
                    network_name=req.network_name,
                    solver_status=f"INFEASIBLE: warehouse supply for size {sz} ({req.warehouse_supply_by_size.get(sz, 0)}) < min presentation ({n_s * min_p})",
                    feasible=False,
                    total_available_supply=sum(req.warehouse_supply_by_size.values()),
                    total_allocated_units=0,
                    forecast_wape_pct=self._holdout_wape[req.network_name],
                    baseline_stockout_rate_pct=0.0,
                    optimized_stockout_rate_pct=0.0,
                    baseline_excess_units=0,
                    optimized_excess_units=0,
                    baseline_net_margin_usd=0.0,
                    optimized_net_margin_usd=0.0,
                    margin_improvement_pct=0.0,
                    allocations=[],
                    assumptions=["Feasibility check blocked infeasible constraint set before LP invocation."],
                    model_version=MODEL_VERSION,
                )

        for s in stores:
            if req.store_capacity_by_store[s] < n_k * min_p:
                return AllocationOutput(
                    scenario_id=req.scenario_id,
                    network_name=req.network_name,
                    solver_status=f"INFEASIBLE: store capacity for {s} ({req.store_capacity_by_store[s]}) < min presentation ({n_k * min_p})",
                    feasible=False,
                    total_available_supply=sum(req.warehouse_supply_by_size.values()),
                    total_allocated_units=0,
                    forecast_wape_pct=self._holdout_wape[req.network_name],
                    baseline_stockout_rate_pct=0.0,
                    optimized_stockout_rate_pct=0.0,
                    baseline_excess_units=0,
                    optimized_excess_units=0,
                    baseline_net_margin_usd=0.0,
                    optimized_net_margin_usd=0.0,
                    margin_improvement_pct=0.0,
                    allocations=[],
                    assumptions=["Feasibility check blocked infeasible store capacity constraint."],
                    model_version=MODEL_VERSION,
                )

        pred_map = self._holdout_pred[req.network_name]
        truth_map = self._holdout_truth[req.network_name]

        # Piecewise-linear concave expected-sales LP (Newsvendor / Poisson sell-through tranches):
        # Prevents winner-take-all shipping edge effects under shortages while capturing optimal
        # safety stock when supply is plentiful. Still 100% pure Linear Programming (HiGHS).
        # Tranches: (width as fraction of predicted demand, marginal sell-through probability)
        tranches: List[Tuple[float, float]] = [
            (0.70, 0.99),  # Core high-certainty demand
            (0.25, 0.88),  # Near-mean demand (0.70 -> 0.95)
            (0.15, 0.62),  # Mild upside demand (0.95 -> 1.10)
            (0.20, 0.28),  # High-margin newsvendor buffer (1.10 -> 1.30)
        ]
        n_t = len(tranches)
        n_vars = n_pairs + n_pairs * n_t  # [x_0..x_{n-1}, s_{0,0}..s_{n-1,n_t-1}]

        margin_per_sale = req.unit_retail_price_usd - req.unit_cost_usd
        hold = req.unit_holding_markdown_cost_usd

        c = np.zeros(n_vars, dtype=np.float64)
        bounds: List[Tuple[float, Optional[float]]] = []
        pairs: List[Tuple[str, str]] = []

        for i, st in enumerate(stores):
            ship = req.shipping_cost_by_store_usd.get(st, 1.8)
            for k, sz in enumerate(SIZES):
                idx = i * n_k + k
                pairs.append((st, sz))
                c[idx] = ship + hold  # cost of allocating x
                bounds.append((float(min_p), float(req.store_capacity_by_store[st])))

        for j, (st, sz) in enumerate(pairs):
            d_hat = float(pred_map[(st, sz)])
            for t, (width_frac, sell_prob) in enumerate(tranches):
                s_idx = n_pairs + j * n_t + t
                c[s_idx] = -sell_prob * (margin_per_sale + hold)
                bounds.append((0.0, d_hat * width_frac))

        A_ub_rows: List[np.ndarray] = []
        b_ub: List[float] = []

        # 1. sum_t s_{j,t} - x_j <= 0  (total expected sold tranches cannot exceed allocated units)
        for j in range(n_pairs):
            row = np.zeros(n_vars, dtype=np.float64)
            row[j] = -1.0
            for t in range(n_t):
                row[n_pairs + j * n_t + t] = 1.0
            A_ub_rows.append(row)
            b_ub.append(0.0)

        # 2. Warehouse supply cap per size: sum_i x_{i,k} <= W_k
        for k, sz in enumerate(SIZES):
            row = np.zeros(n_vars, dtype=np.float64)
            for i in range(n_s):
                row[i * n_k + k] = 1.0
            A_ub_rows.append(row)
            b_ub.append(float(req.warehouse_supply_by_size[sz]))

        # 3. Store fixture capacity cap per store: sum_k x_{i,k} <= C_i
        for i, st in enumerate(stores):
            row = np.zeros(n_vars, dtype=np.float64)
            for k in range(n_k):
                row[i * n_k + k] = 1.0
            A_ub_rows.append(row)
            b_ub.append(float(req.store_capacity_by_store[st]))

        res = linprog(
            c=c,
            A_ub=np.vstack(A_ub_rows),
            b_ub=np.array(b_ub, dtype=np.float64),
            bounds=bounds,
            method="highs",
        )

        if not res.success:
            return AllocationOutput(
                scenario_id=req.scenario_id,
                network_name=req.network_name,
                solver_status=f"SOLVER_FAILED: {res.message}",
                feasible=False,
                total_available_supply=sum(req.warehouse_supply_by_size.values()),
                total_allocated_units=0,
                forecast_wape_pct=self._holdout_wape[req.network_name],
                baseline_stockout_rate_pct=0.0,
                optimized_stockout_rate_pct=0.0,
                baseline_excess_units=0,
                optimized_excess_units=0,
                baseline_net_margin_usd=0.0,
                optimized_net_margin_usd=0.0,
                margin_improvement_pct=0.0,
                allocations=[],
                assumptions=["HiGHS LP solver did not reach optimality."],
                model_version=MODEL_VERSION,
            )

        # Feasible largest-remainder integer rounding preserving warehouse supply & store caps
        raw_x = res.x[:n_pairs]
        lp_x = np.maximum(min_p, np.floor(raw_x + 1e-9).astype(int))
        store_used = {st: sum(int(lp_x[i * n_k + k]) for k in range(n_k)) for i, st in enumerate(stores)}
        for k, sz in enumerate(SIZES):
            sz_used = sum(int(lp_x[i * n_k + k]) for i in range(n_s))
            sz_rem_budget = int(req.warehouse_supply_by_size[sz]) - sz_used
            if sz_rem_budget <= 0:
                continue
            # Sort stores by largest fractional LP remainder where LP wanted more units
            fracs = sorted(
                [(float(raw_x[i * n_k + k] - lp_x[i * n_k + k]), i) for i in range(n_s)],
                reverse=True,
            )
            for frac, i in fracs:
                if sz_rem_budget <= 0 or frac < 1e-4:
                    break
                st = stores[i]
                if store_used[st] < req.store_capacity_by_store[st]:
                    lp_x[i * n_k + k] += 1
                    store_used[st] += 1
                    sz_rem_budget -= 1

        opt_alloc: Dict[Tuple[str, str], int] = {
            pairs[j]: int(lp_x[j]) for j in range(n_pairs)
        }
        base_alloc = self._static_baseline_allocation(
            stores, req.warehouse_supply_by_size, req.store_capacity_by_store, min_p
        )

        b_so, b_ex, b_margin = self._evaluate_allocation(base_alloc, truth_map, req)
        o_so, o_ex, o_margin = self._evaluate_allocation(opt_alloc, truth_map, req)
        margin_lift = round(((o_margin - b_margin) / max(abs(b_margin), 1.0)) * 100.0, 2)

        rows = [
            StoreSizeAllocationRow(
                store_id=st,
                size=sz,
                predicted_demand_units=round(float(pred_map[(st, sz)]), 1),
                baseline_static_units=base_alloc[(st, sz)],
                optimized_lp_units=opt_alloc[(st, sz)],
            )
            for (st, sz) in pairs
        ]

        return AllocationOutput(
            scenario_id=req.scenario_id,
            network_name=req.network_name,
            solver_status="OPTIMAL (HiGHS LP)",
            feasible=True,
            total_available_supply=sum(req.warehouse_supply_by_size.values()),
            total_allocated_units=sum(opt_alloc.values()),
            forecast_wape_pct=self._holdout_wape[req.network_name],
            baseline_stockout_rate_pct=b_so,
            optimized_stockout_rate_pct=o_so,
            baseline_excess_units=b_ex,
            optimized_excess_units=o_ex,
            baseline_net_margin_usd=b_margin,
            optimized_net_margin_usd=o_margin,
            margin_improvement_pct=margin_lift,
            allocations=rows,
            assumptions=[
                f"Trained on 48 weeks of stockout-de-censored synthetic POS history ({req.network_name}); evaluated on 8-week holdout (WAPE {self._holdout_wape[req.network_name]}%).",
                f"Disruption supply factor: {req.disruption_supply_factor:.2f}; minimum visual presentation: {min_p} units/store-size.",
                "Human allocation planners retain final sign-off before executing warehouse transfers.",
            ],
            model_version=MODEL_VERSION,
        )
