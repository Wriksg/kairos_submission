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
        demand_kl=np.array([10.0, 10.0, 10.0]),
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
