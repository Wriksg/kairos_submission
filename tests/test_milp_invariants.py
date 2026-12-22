import numpy as np
import backend.milp_optimizer as m


def test_reservoir_catalog_uses_ids():
    avail, names = m.load_reservoir_catalog()
    if avail:
        assert all(k.startswith("RES_") for k in avail)
        assert "Jayakwadi (Paithan)" in names.values()


def test_demand_standin_traceability():
    pop = np.array([1000.0, 2000.0])
    frac = np.array([0.5, 0.25])
    demand = m.derive_demand_kl_standin(pop, frac, lpcd_standin=55.0)
    np.testing.assert_allclose(demand, [27.5, 27.5])


def test_reservoir_cap_1a_throttles_res_man_with_tanker_scaling():
    base = m.DispatchProblem(
        reservoir_ids=["RES_MAN", "RES_TER"],
        taluka_ids=["T1_HIGH", "T2_MED", "T3_LOW_GATED"],
        reservoir_cap_kl=np.array([48.0, 48.0]),
        v_daily_avail_kl=np.array([120.0, 120.0]),
        demand_kl=np.array([24.0, 24.0, 10.0]),
        road_dist_km=np.array([[20.0, 30.0, 10.0], [25.0, 35.0, 15.0]]),
        fuel_rate_inr_per_km=42.0,
        p_sev_synthetic=np.array([0.50, 0.20, 0.05]),
        p_mod_synthetic=np.array([0.40, 0.36, 0.05]),
        fleet_max_trips=4,
        budget_inr=500000.0,
        drought_risk_gate=0.35,
    )
    stressed = m.DispatchProblem(
        **{**base.__dict__, "reservoir_cap_kl": np.array([1.0, 48.0])}
    )

    base_sol = m.solve_relief_dispatch(base)
    stress_sol = m.solve_relief_dispatch(stressed)

    base_trips = base_sol["x_trips"].sum(axis=1)
    stress_trips = stress_sol["x_trips"].sum(axis=1)
    assert stress_trips[0] == 0.0
    assert stress_trips[1] >= base_trips[1]
    checks = m.verify_hard_constraints(stressed, stress_sol)
    assert checks["reservoir_cap_ok"] is True
    assert checks["v_daily_avail_ok"] is True


def test_zero_drought_short_circuits_without_solver(monkeypatch):
    import scipy.optimize as spol

    calls = {"n": 0}
    orig = spol.milp

    def spy(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(spol, "milp", spy)
    if hasattr(m, "milp"):
        monkeypatch.setattr(m, "milp", spy)

    prob = m.DispatchProblem(
        reservoir_ids=["RES_JAY", "RES_YEL"],
        taluka_ids=["T1_HIGH", "T2_MED", "T3_LOW"],
        reservoir_cap_kl=np.array([120.0, 120.0]),
        v_daily_avail_kl=np.array([60.0, 60.0]),
        demand_kl=np.array([24.0, 24.0, 24.0]),
        road_dist_km=np.array([[20.0, 30.0, 10.0], [25.0, 35.0, 15.0]]),
        fuel_rate_inr_per_km=42.0,
        p_sev_synthetic=np.array([0.50, 0.20, 0.05]),
        p_mod_synthetic=np.array([0.10, 0.20, 0.05]),
        fleet_max_trips=4,
        budget_inr=500000.0,
        drought_risk_gate=0.35,
    )
    sol = m.solve_relief_dispatch(prob)
    assert calls["n"] == 0
    assert sol["status"] == "NO_EMERGENCY_DISPATCH_REQUIRED"
    assert sol["total_tankers_dispatched"] == 0
    assert sol["routes"] == []


def test_all_dry_fallback_allocates_fodder_and_alerts():
    prob = m.DispatchProblem(
        reservoir_ids=["RES_JAY", "RES_YEL"],
        taluka_ids=["T1_HIGH", "T2_MED", "T3_LOW"],
        reservoir_cap_kl=np.array([120.0, 120.0]),
        v_daily_avail_kl=np.array([0.0, 0.0]),
        demand_kl=np.array([24.0, 24.0, 24.0]),
        road_dist_km=np.array([[20.0, 30.0, 10.0], [25.0, 35.0, 15.0]]),
        fuel_rate_inr_per_km=42.0,
        p_sev_synthetic=np.array([0.50, 0.20, 0.05]),
        p_mod_synthetic=np.array([0.40, 0.36, 0.10]),
        fleet_max_trips=4,
        budget_inr=500000.0,
        drought_risk_gate=0.35,
        rainfed_cropland_km2_standin=np.array([12.0, 8.0, 4.0]),
    )
    sol = m.solve_relief_dispatch(prob)
    assert sol["status"] == "RESERVOIR_DEPLETED_FALLBACK"
    assert np.all(sol["x_trips"] == 0.0)
    assert np.any(sol["f_fodder_lakhs"] > 0.0)
    assert sol["jaldoot_alert"] is True


def test_sensitivity_shock_scales():
    base = m.DispatchProblem(
        reservoir_ids=["RES_JAY", "RES_YEL"],
        taluka_ids=["T1_HIGH", "T2_MED", "T3_LOW_GATED"],
        reservoir_cap_kl=np.array([120.0, 120.0]),
        v_daily_avail_kl=np.array([96.0, 96.0]),
        demand_kl=np.array([144.0, 144.0, 24.0]),
        road_dist_km=np.array([[20.0, 30.0, 10.0], [25.0, 35.0, 15.0]]),
        fuel_rate_inr_per_km=42.0,
        p_sev_synthetic=np.array([0.40, 0.20, 0.05]),
        p_mod_synthetic=np.array([0.38, 0.36, 0.05]),
        fleet_max_trips=12,
        budget_inr=2_000_000.0,
        drought_risk_gate=0.35,
    )

    expected_trips = {1.0: 12.0, 0.7: 10.0, 0.5: 8.0}

    for scale in (1.0, 0.7, 0.5):
        shock = m.DispatchProblem(
            **{
                **base.__dict__,
                "v_daily_avail_kl": np.maximum(
                    0.0, np.asarray(base.v_daily_avail_kl, dtype=float) * scale
                ),
                "p_mod_synthetic": np.clip(
                    base.p_mod_synthetic + (0.15 if scale < 1.0 else 0.0), 0.0, 1.0
                ),
                "p_sev_synthetic": np.clip(
                    base.p_sev_synthetic + (0.20 if scale < 1.0 else 0.0), 0.0, 1.0
                ),
            }
        )
        out = m.solve_with_sensitivity(base, shock)
        delta = out["delta"]

        add_tankers = float(delta["additional_tankers_needed"])
        trip_loss = float(delta["supply_capped_trip_loss"])

        assert trip_loss == max(0.0, -add_tankers)
        assert float(delta["baseline_total_trips"]) == 12.0
        assert float(delta["shocked_total_trips"]) == expected_trips[scale]

        newly_capped = delta["newly_capped_reservoirs"]
        if scale == 0.5:
            assert "RES_JAY" in newly_capped
        else:
            assert "RES_YEL" not in newly_capped


def test_milp_prioritizes_severity_over_raw_headcount():
    """
    MILP may protect fewer raw people than naive greedy when greedy's
    nearest-reservoir pick happens to be a lower-severity Taluka --
    this is correct behavior (MILP optimizes severity-weighted harm,
    not raw headcount), not a regression. This test locks in that the
    MILP's served population has a (weakly) higher average p_sev than
    greedy's, which is the actual invariant that should hold.
    """
    reservoir_ids = ["RES_MAN", "RES_VIS"]
    taluka_ids = ["T_HIGH_SEV_FAR", "T_LOW_SEV_NEAR"]
    prob = m.DispatchProblem(
        reservoir_ids=reservoir_ids,
        taluka_ids=taluka_ids,
        reservoir_cap_kl=np.array([1440.0, 1440.0]),
        v_daily_avail_kl=np.array([1440.0, 1440.0]),
        demand_kl=np.array([1440.0, 1440.0]),
        road_dist_km=np.array([[50.0, 10.0], [55.0, 12.0]]),
        fuel_rate_inr_per_km=42.0,
        p_sev_synthetic=np.array([0.65, 0.40]),
        p_mod_synthetic=np.array([0.70, 0.50]),
        fleet_max_trips=120,
        budget_inr=120_000_000.0,
        drought_risk_gate=0.35,
    )
    milp_sol = m.solve_relief_dispatch(prob)
    greedy_sol = m.solve_naive_greedy_baseline(prob)

    milp_trips = milp_sol["x_trips"].sum(axis=0)
    greedy_trips = greedy_sol["x_trips"].sum(axis=0)

    assert greedy_trips.sum() > 0 and milp_trips.sum() > 0, "both solvers must dispatch something for this check to be meaningful"

    milp_avg_sev = np.average(prob.p_sev_synthetic, weights=milp_trips)
    greedy_avg_sev = np.average(prob.p_sev_synthetic, weights=greedy_trips)

    assert milp_avg_sev >= greedy_avg_sev


def test_storage_aware_extraction_cap_respects_live_and_dead_storage():
    prob = m.DispatchProblem(
        reservoir_ids=["RES_MAN", "RES_TER", "RES_JAY"],
        taluka_ids=["T1"],
        reservoir_cap_kl=np.array([1e9, 1e9, 1e9]),
        demand_kl=np.array([100.0]),
        road_dist_km=np.array([[1.0], [1.0], [1.0]]),
        fuel_rate_inr_per_km=1.0,
        p_sev_synthetic=np.array([0.8]),
        p_mod_synthetic=np.array([0.8]),
        fleet_max_trips=100,
        budget_inr=1e9,
        reservoir_design_storage_mcm=np.array([100.0, 100.0, 100.0]),
        current_live_storage_mcm=np.array([4.0, 0.0, 80.0]),
        reservoir_dead_storage_mcm=np.array([0.0, 0.0, 10.0]),
    )
    # Live storage already excludes dead storage:
    # min(5% * design live storage, current live storage) MCM, converted to kL.
    np.testing.assert_allclose(
        prob.resolved_v_daily_avail_kl(),
        np.array([4.0, 0.0, 5.0]) * 1e6,
    )


def test_tanker_capacity_change_scales_trip_limit_from_kl_caps():
    common = dict(
        reservoir_ids=["RES_A"],
        taluka_ids=["T1"],
        reservoir_cap_kl=np.array([120.0]),
        v_daily_avail_kl=np.array([120.0]),
        demand_kl=np.array([120.0]),
        road_dist_km=np.array([[1.0]]),
        fuel_rate_inr_per_km=1.0,
        p_sev_synthetic=np.array([0.8]),
        p_mod_synthetic=np.array([0.8]),
        fleet_max_trips=100,
        budget_inr=1e9,
    )
    sol_12kl = m.solve_relief_dispatch(m.DispatchProblem(**common, tanker_volume_kl=12.0))
    sol_24kl = m.solve_relief_dispatch(m.DispatchProblem(**common, tanker_volume_kl=24.0))
    assert sol_12kl["total_trips"] == 10.0
    assert sol_24kl["total_trips"] == 5.0
    assert m.verify_hard_constraints(
        m.DispatchProblem(**common, tanker_volume_kl=24.0), sol_24kl
    )["reservoir_cap_ok"]


def test_catalog_storage_cap_uses_live_storage_not_design_storage(tmp_path):
    import json
    path = tmp_path / "reservoirs.json"
    path.write_text(json.dumps({"reservoirs": [{
        "reservoir_id": "RES_MAN",
        "name": "Manjara",
        "designed_live_storage_mcm": 100.0,
        "live_storage_mcm": 4.0,
        "dead_storage_mcm": 1.0,
    }]}), encoding="utf-8")
    avail, _ = m.load_reservoir_catalog(
        path,
        current_live_storage_mcm={"RES_MAN": 4.0},
    )
    assert avail["RES_MAN"] == 4_000_000.0


def test_missing_storage_snapshot_fails_closed_by_default():
    prob = m.DispatchProblem(
        reservoir_ids=["RES_A"],
        taluka_ids=["T1"],
        reservoir_cap_kl=np.array([1e9]),
        demand_kl=np.array([100.0]),
        road_dist_km=np.array([[1.0]]),
        fuel_rate_inr_per_km=1.0,
        p_sev_synthetic=np.array([0.8]),
        p_mod_synthetic=np.array([0.8]),
        fleet_max_trips=100,
        budget_inr=1e9,
        reservoir_design_storage_mcm=np.array([100.0]),
    )

    np.testing.assert_array_equal(
        prob.resolved_v_daily_avail_kl(),
        np.array([0.0]),
    )


def test_legacy_design_cap_requires_explicit_opt_in():
    prob = m.DispatchProblem(
        reservoir_ids=["RES_A"],
        taluka_ids=["T1"],
        reservoir_cap_kl=np.array([1e9]),
        demand_kl=np.array([100.0]),
        road_dist_km=np.array([[1.0]]),
        fuel_rate_inr_per_km=1.0,
        p_sev_synthetic=np.array([0.8]),
        p_mod_synthetic=np.array([0.8]),
        fleet_max_trips=100,
        budget_inr=1e9,
        reservoir_design_storage_mcm=np.array([100.0]),
        allow_legacy_design_cap_fallback=True,
    )

    np.testing.assert_array_equal(
        prob.resolved_v_daily_avail_kl(),
        np.array([5_000_000.0]),
    )


def test_gross_storage_subtracts_dead_storage_but_live_does_not():
    common = dict(
        reservoir_ids=["RES_A"],
        taluka_ids=["T1"],
        reservoir_cap_kl=np.array([1e9]),
        demand_kl=np.array([100.0]),
        road_dist_km=np.array([[1.0]]),
        fuel_rate_inr_per_km=1.0,
        p_sev_synthetic=np.array([0.8]),
        p_mod_synthetic=np.array([0.8]),
        fleet_max_trips=100,
        budget_inr=1e9,
        reservoir_design_storage_mcm=np.array([1000.0]),
        reservoir_dead_storage_mcm=np.array([10.0]),
    )

    live_prob = m.DispatchProblem(
        **common,
        current_live_storage_mcm=np.array([8.0]),
    )
    gross_prob = m.DispatchProblem(
        **common,
        current_gross_storage_mcm=np.array([8.0]),
    )

    np.testing.assert_array_equal(
        live_prob.resolved_v_daily_avail_kl(),
        np.array([8_000_000.0]),
    )
    np.testing.assert_array_equal(
        gross_prob.resolved_v_daily_avail_kl(),
        np.array([0.0]),
    )


def test_verified_live_storage_loader_reads_six_reservoirs(tmp_path):
    import json

    observations = [
        {"reservoir_id": "RES_JAY", "live_storage_mcm": 1138.54,
         "unit": "MCM", "verification_status": "VERIFIED"},
        {"reservoir_id": "RES_YEL", "live_storage_mcm": 319.22,
         "unit": "MCM", "verification_status": "VERIFIED"},
        {"reservoir_id": "RES_MAJ", "live_storage_mcm": 32.70,
         "unit": "MCM", "verification_status": "VERIFIED"},
        {"reservoir_id": "RES_MAN", "live_storage_mcm": 0.76,
         "unit": "MCM", "verification_status": "VERIFIED"},
        {"reservoir_id": "RES_TER", "live_storage_mcm": 10.74,
         "unit": "MCM", "verification_status": "VERIFIED"},
        {"reservoir_id": "RES_VIS", "live_storage_mcm": 34.63,
         "unit": "MCM", "verification_status": "VERIFIED"},
    ]

    path = tmp_path / "storage.json"
    path.write_text(json.dumps({"observations": observations}), encoding="utf-8")

    result = m.load_verified_live_storage_mcm(path)

    assert len(result) == 6
    assert result["RES_JAY"] == 1138.54
    assert result["RES_VIS"] == 34.63


def test_verified_live_storage_loader_ignores_unverified_observations(tmp_path):
    import json

    observations = [
        {"reservoir_id": "RES_JAY", "live_storage_mcm": 100.0,
         "unit": "MCM", "verification_status": "VERIFIED"},
        {"reservoir_id": "RES_VIS", "live_storage_mcm": 50.0,
         "unit": "MCM", "verification_status": "UNVERIFIED"},
    ]

    path = tmp_path / "storage.json"
    path.write_text(json.dumps({"observations": observations}), encoding="utf-8")

    result = m.load_verified_live_storage_mcm(path)

    assert result == {"RES_JAY": 100.0}
    assert "RES_VIS" not in result


def test_verified_live_storage_loader_rejects_duplicate_ids(tmp_path):
    import json
    import pytest

    observation = {
        "reservoir_id": "RES_JAY",
        "live_storage_mcm": 100.0,
        "unit": "MCM",
        "verification_status": "VERIFIED",
    }

    path = tmp_path / "storage.json"
    path.write_text(
        json.dumps({"observations": [observation, observation]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate"):
        m.load_verified_live_storage_mcm(path)


def test_verified_live_storage_loader_rejects_unsupported_units(tmp_path):
    import json
    import pytest

    path = tmp_path / "storage.json"
    path.write_text(
        json.dumps({
            "observations": [{
                "reservoir_id": "RES_JAY",
                "live_storage_mcm": 100.0,
                "unit": "KL",
                "verification_status": "VERIFIED",
            }]
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unsupported storage unit"):
        m.load_verified_live_storage_mcm(path)


def test_verified_live_storage_loader_rejects_negative_storage(tmp_path):
    import json
    import pytest

    path = tmp_path / "storage.json"
    path.write_text(
        json.dumps({
            "observations": [{
                "reservoir_id": "RES_JAY",
                "live_storage_mcm": -10.0,
                "unit": "MCM",
                "verification_status": "VERIFIED",
            }]
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid live storage"):
        m.load_verified_live_storage_mcm(path)
