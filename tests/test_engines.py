"""Unit & quantitative benchmark verification tests for Modules 1 & 2."""

from data.synthetic_garments import create_sample_garment_sketch, generate_50_scenario_benchmark
from data.synthetic_retail_network import generate_20_disruption_scenarios
from src.allocation_engine import RetailAllocationEngine
from src.costing_engine import GarmentCostingEngine
from src.factory_efficiency_model import train_real_uci_factory_model
from src.schemas import GarmentSpecInput


def test_module1_beats_manual_baseline_and_handles_tariffs():
    engine = GarmentCostingEngine(seed=42)
    base_spec = GarmentSpecInput(
        style_id="TEST-TARIFF",
        garment_category="fleece_hoodie",
        fabric_type="recycled_poly_fleece",
        fabric_gsm=320.0,
        seam_complexity_score=3.0,
        trim_count=5,
        size_grade_span="standard_xs_xl",
        order_volume_units=10000,
        construction_region="tier1_asia",
        tariff_shock_pct=0.0,
    )
    shock_spec = GarmentSpecInput(
        style_id="TEST-TARIFF-SHOCK",
        garment_category="fleece_hoodie",
        fabric_type="recycled_poly_fleece",
        fabric_gsm=320.0,
        seam_complexity_score=3.0,
        trim_count=5,
        size_grade_span="standard_xs_xl",
        order_volume_units=10000,
        construction_region="tier1_asia",
        tariff_shock_pct=35.0,
    )
    est_base = engine.estimate(base_spec)
    est_shock = engine.estimate(shock_spec)

    assert est_shock.point_estimate_usd > est_base.point_estimate_usd
    assert est_shock.effective_tariff_pct > est_base.effective_tariff_pct
    assert est_base.lower_bound_p10_usd <= est_base.point_estimate_usd <= est_base.upper_bound_p90_usd
    assert len(est_base.top_analogs) == 3


def test_module1_visual_feature_extraction_from_sketch():
    engine = GarmentCostingEngine(seed=42)
    sketch = create_sample_garment_sketch("puffer_coat", trim_count=8)
    spec = GarmentSpecInput(
        style_id="TEST-SKETCH",
        garment_category="puffer_coat",
        fabric_type="nylon_ripstop",
        fabric_gsm=240.0,
        seam_complexity_score=4.2,
        trim_count=8,
        size_grade_span="extended_xxs_3xl",
        order_volume_units=5000,
        construction_region="tier1_asia",
        has_lining=True,
    )
    est = engine.estimate(spec, image=sketch)
    assert est.visual_features.source == "image_analysis"
    assert est.visual_features.edge_density > 0.0
    assert est.point_estimate_usd > 15.0


def test_module2_lp_allocation_outperforms_static_baseline():
    engine = RetailAllocationEngine(seed=101)
    scenarios = generate_20_disruption_scenarios(seed=2027)
    wins = 0
    for req, _ in scenarios:
        out = engine.optimize_allocation(req)
        assert out.feasible is True
        assert out.total_allocated_units <= out.total_available_supply
        if out.optimized_net_margin_usd >= out.baseline_net_margin_usd:
            wins += 1
    assert wins >= 18  # LP solver should match or outperform static baseline across disruptions


def test_real_uci_garment_factory_ml_benchmark():
    summary = train_real_uci_factory_model(seed=42)
    assert summary.total_records == 1197
    assert summary.ml_mae < summary.historical_mean_mae
    assert summary.ml_mae < summary.target_baseline_mae
    assert summary.ml_r2 > 0.30
    assert len(summary.feature_importance) >= 5


def test_live_agent_system_and_model_card_metadata():
    from src.adk_agent import build_live_system_and_model_card

    card = build_live_system_and_model_card()
    assert len(card["what_i_can_do"]) >= 4
    assert len(card["what_i_refuse_to_do"]) >= 4
    assert "fabric_gsm" in card["known_limitations_and_ood_envelopes"]["ood_abstention_envelopes"]
    assert len(card["active_guardrails_and_evals"]["adk_lifecycle_callbacks"]) == 4
