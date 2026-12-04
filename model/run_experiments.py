"""
Execute the complete techno-commercial experiment suite for RefHum-42 (submission version v3)
and generate structured outputs:
  - data/simulation_results.json
  - data/experimental_log.md
"""

from __future__ import annotations

import copy
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

import numpy as np

from techno_commercial_model import (
    ComponentClass,
    FleetParams,
    compute_tco_bridge,
    event_unit_costs,
    load_reference_data,
    optimize_finite_horizon_pm,
    optimize_pm_intervals,
    renewal_reward_cost_rate,
    simulate_fleet_policy,
    solve_deterministic_renewal,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def scale_comps(
    comps_in: List[ComponentClass],
    life_mult: float = 1.0,
    spare_mult: float = 1.0,
    mttr_mult: float = 1.0,
    ids=None,
) -> List[ComponentClass]:
    out = []
    for c in comps_in:
        if ids is None or c.id in ids:
            out.append(
                ComponentClass(
                    id=c.id,
                    name=c.name,
                    location=c.location,
                    quantity_per_robot=c.quantity_per_robot,
                    distribution=c.distribution,
                    beta=c.beta,
                    life_metric=c.life_metric,
                    l10_hours=c.l10_hours * life_mult if c.l10_hours is not None else None,
                    median_hours=c.median_hours * life_mult if c.median_hours is not None else None,
                    mtbf_hours=c.mtbf_hours * life_mult if c.mtbf_hours is not None else None,
                    unit_bom_usd=c.unit_bom_usd,
                    unit_spare_usd=c.unit_spare_usd * spare_mult,
                    cm_mttr_hr=c.cm_mttr_hr * mttr_mult,
                    pm_labor_hr=c.pm_labor_hr * mttr_mult,
                    pm_eligible=c.pm_eligible,
                    refurbishable=c.refurbishable,
                    critical_gating=c.critical_gating,
                    provenance_tier=c.provenance_tier,
                )
            )
        else:
            out.append(copy.deepcopy(c))
    return out


PSA_POLICIES = ("cm_only", "cm_depot", "pm_cm", "pm_depot", "cbm_only", "cbm_depot")


def draw_psa_inputs(rng: np.random.Generator) -> dict:
    """One joint epistemic draw (priors documented in psa_epistemic.prior_structure)."""
    tri = lambda a, m, b: float(rng.triangular(a, m, b))  # noqa: E731
    d = {
        "m_act": tri(0.65, 1.00, 1.40),    # C1 and C2 rated life (shared)
        "m_hand": tri(0.55, 1.00, 1.50),   # C3 rated life (widest band)
        "m_bat": tri(0.75, 1.00, 1.35),    # C4 median life
        "m_elec": tri(0.70, 1.00, 1.40),   # C5-C9 rated life / MTBF (shared)
        "m_spare": tri(0.85, 1.00, 1.55),  # spares markup multiplier (1.11x-2.02x BOM)
        "p_det": tri(0.60, 0.80, 0.92),
        "a_trig": tri(0.72, 0.88, 0.94),
        "d_ref": tri(0.20, 0.40, 0.55),
        "k_ret": tri(0.20, 0.50, 0.80),
        "mldt": tri(0.5, 2.0, 6.0),
        "p_dt": tri(12.58, 25.16, 60.0),
        "l_fa": float(rng.uniform(0.5, 4.0)),
    }
    d["beta_mult"] = {cid: tri(0.85, 1.00, 1.15) for cid in ("C1", "C2", "C3", "C4", "C5")}
    return d


def evaluate_psa_draw(args) -> Dict[str, float]:
    """Deterministic LCOSv of all six policies for one PSA draw (runs in a worker process)."""
    comps, params, d = args
    life = {"C1": d["m_act"], "C2": d["m_act"], "C3": d["m_hand"], "C4": d["m_bat"]}
    c_s = []
    for c in comps:
        lm = life.get(c.id, d["m_elec"])
        beta = c.beta * d["beta_mult"].get(c.id, 1.0) if c.beta > 1.05 else c.beta
        c_s.append(
            ComponentClass(
                id=c.id, name=c.name, location=c.location, quantity_per_robot=c.quantity_per_robot,
                distribution=c.distribution, beta=beta, life_metric=c.life_metric,
                l10_hours=c.l10_hours * lm if c.l10_hours is not None else None,
                median_hours=c.median_hours * lm if c.median_hours is not None else None,
                mtbf_hours=c.mtbf_hours * lm if c.mtbf_hours is not None else None,
                unit_bom_usd=c.unit_bom_usd, unit_spare_usd=c.unit_spare_usd * d["m_spare"],
                cm_mttr_hr=c.cm_mttr_hr, pm_labor_hr=c.pm_labor_hr, pm_eligible=c.pm_eligible,
                refurbishable=c.refurbishable, critical_gating=c.critical_gating,
                provenance_tier=c.provenance_tier,
            )
        )
    p_s = replace(
        params,
        cbm_detection_probability=d["p_det"],
        cbm_trigger_life_fraction=d["a_trig"],
        depot_refurbishment_recovery_fraction=d["d_ref"],
        cm_depot_core_retention_fraction=d["k_ret"],
        mldt_hr=d["mldt"],
        unplanned_downtime_penalty_usd_per_hr=d["p_dt"],
        cbm_false_alarm_rate_per_robot_yr=d["l_fa"],
    )
    return {pol: solve_deterministic_renewal(c_s, p_s, policy=pol, dt_hr=25.0)["lcosv"] for pol in PSA_POLICIES}


def run_all() -> None:
    bom_path = DATA_DIR / "reference_humanoid_bom.json"
    comps, params, raw_bom = load_reference_data(bom_path)

    print(
        f"1/9 Running baseline 6-policy true 2x2+2 factorial MC (N={params.fleet_size_robots:,}, "
        f"M=100 reps = 500k rob-yr/policy, p_DT=${params.unplanned_downtime_penalty_usd_per_hr:.2f}/hr, "
        f"MLDT={params.mldt_hr:.1f} hr, wrench_rate=${params.effective_wrench_rate_usd_per_hr:.2f}/hr)..."
    )
    policy_keys = ["cm_only", "cm_depot", "pm_cm", "pm_depot", "cbm_only", "cbm_depot"]
    policies = {}
    analytic_validation = {}
    for idx, pol in enumerate(policy_keys):
        res = simulate_fleet_policy(comps, params, policy=pol, n_replications=100, seed=42 + idx * 100)
        det = solve_deterministic_renewal(comps, params, policy=pol, dt_hr=25.0)
        policies[pol] = res
        analytic_validation[pol] = det
        sm = res["summary_metrics"]
        diff = sm["lcosv_mean_usd_per_op_hr"] - det["lcosv"]
        print(
            f"  [{pol:9s}] MC=${sm['lcosv_mean_usd_per_op_hr']:.3f} vs Det=${det['lcosv']:.3f} (diff={diff:+.4f}), "
            f"SS=${det['steady_state_cost_per_op_hr']:.3f}, TermAdj=${det['lcosv_terminal_adj']:.3f}, "
            f"NPV=${sm['service_npv_fleet_mean_usd']/1e6:.2f}M, Avail={sm['availability_mean_pct']:.2f}%, "
            f"FTE={sm['technician_fte_fleet']:.2f}"
        )

    # Exact 2x2 factorial interaction using true CM+Depot cell
    l_cm = policies["cm_only"]["summary_metrics"]["lcosv_mean_usd_per_op_hr"]
    l_cm_dep = policies["cm_depot"]["summary_metrics"]["lcosv_mean_usd_per_op_hr"]
    l_cbm = policies["cbm_only"]["summary_metrics"]["lcosv_mean_usd_per_op_hr"]
    l_cbm_dep = policies["cbm_depot"]["summary_metrics"]["lcosv_mean_usd_per_op_hr"]
    sav_dep_only = l_cm - l_cm_dep
    sav_cbm_only = l_cm - l_cbm
    sav_combined = l_cm - l_cbm_dep
    interaction_2x2 = sav_combined - (sav_dep_only + sav_cbm_only)
    print(
        f"  -> True 2x2 Interaction: Combined=${sav_combined:.3f} ({100*sav_combined/l_cm:.1f}%) "
        f"vs CM+Depot=${sav_dep_only:.3f} + CBM-Only=${sav_cbm_only:.3f} => Interaction=+${interaction_2x2:.3f}/op-hr"
    )

    print("2/9 Running Finite-Horizon Optimal PM verification & analytical PM curves...")
    fh_pm_no_depot = optimize_finite_horizon_pm(comps, params, use_depot_refurb=False)
    fh_pm_with_depot = optimize_finite_horizon_pm(comps, params, use_depot_refurb=True)
    print(
        f"  -> Finite-Horizon Opt PM (no depot): saves ${fh_pm_no_depot['lcosv_saving_usd_per_op_hr']:.4f}/op-hr "
        f"(${fh_pm_no_depot['npv_saving_per_robot_usd']:.1f}/robot NPV)"
    )

    pm_curves = {}
    for c in comps:
        if c.pm_eligible and c.beta > 1.05:
            ec = event_unit_costs(c, params, use_depot_refurb=False)
            cm_rate = ec["cm_total"] / c.mttf
            t_grid = np.linspace(0.25 * c.eta, 2.0 * c.eta, 90)
            rates = [renewal_reward_cost_rate(c, float(t), params, False) for t in t_grid]
            best_i = int(np.argmin(rates))
            pm_curves[c.id] = {
                "name": c.name,
                "qty": c.quantity_per_robot,
                "beta": c.beta,
                "eta_hr": c.eta,
                "mttf_hr": c.mttf,
                "cm_only_rate_per_unit_hr": cm_rate,
                "opt_pm_hr": float(t_grid[best_i]),
                "opt_pm_rate_per_unit_hr": float(rates[best_i]),
                "cost_reduction_pct": 100.0 * (1.0 - rates[best_i] / cm_rate),
                "t_grid_hr": [round(float(x), 1) for x in t_grid],
                "rate_grid_usd_per_unit_hr": [round(float(y), 6) for y in rates],
            }

    print("3/9 Sweeping CBM/Depot structural assumptions (core retention, alpha_trig, p_det, delta_ref, lambda_FA, PHM breakeven, spares markup)...")
    # 3a. CM core-credit retention sweep (true 2x2 interaction sensitivity)
    core_retention_sweep = []
    for ret in [0.0, 0.25, 0.50, 0.75, 0.87, 1.0]:
        p_r = replace(params, cm_depot_core_retention_fraction=ret)
        d_cm = solve_deterministic_renewal(comps, p_r, policy="cm_only", dt_hr=25.0)["lcosv"]
        d_cmd = solve_deterministic_renewal(comps, p_r, policy="cm_depot", dt_hr=25.0)["lcosv"]
        d_cbm = solve_deterministic_renewal(comps, p_r, policy="cbm_only", dt_hr=25.0)["lcosv"]
        d_cbmd = solve_deterministic_renewal(comps, p_r, policy="cbm_depot", dt_hr=25.0)["lcosv"]
        inter = (d_cm - d_cbmd) - ((d_cm - d_cmd) + (d_cm - d_cbm))
        core_retention_sweep.append(
            {
                "cm_core_retention": ret,
                "cm_only_lcosv": d_cm,
                "cm_depot_lcosv": d_cmd,
                "cbm_only_lcosv": d_cbm,
                "cbm_depot_lcosv": d_cbmd,
                "interaction_usd_per_op_hr": inter,
                "cbm_depot_saving_pct": 100.0 * (1.0 - d_cbmd / d_cm),
            }
        )

    # 3b. CBM & Depot parameter stress tests
    cbm_stress = {
        "alpha_trig": [],
        "p_det": [],
        "delta_ref": [],
        "lambda_fa": [],
        "spares_markup": [],
    }
    base_det_cm = analytic_validation["cm_only"]["lcosv"]
    for a_tr in [0.60, 0.70, 0.80, 0.88, 0.95]:
        p_t = replace(params, cbm_trigger_life_fraction=a_tr)
        d_cbm_o = solve_deterministic_renewal(comps, p_t, policy="cbm_only", dt_hr=25.0)["lcosv"]
        d_cbm_d = solve_deterministic_renewal(comps, p_t, policy="cbm_depot", dt_hr=25.0)["lcosv"]
        cbm_stress["alpha_trig"].append(
            {
                "value": a_tr,
                "cbm_only_lcosv": d_cbm_o,
                "cbm_depot_lcosv": d_cbm_d,
                "cbm_depot_saving_pct": 100.0 * (1.0 - d_cbm_d / base_det_cm),
            }
        )
    for pd in [0.50, 0.70, 0.80, 0.90]:
        p_t = replace(params, cbm_detection_probability=pd)
        d_cbm_o = solve_deterministic_renewal(comps, p_t, policy="cbm_only", dt_hr=25.0)["lcosv"]
        d_cbm_d = solve_deterministic_renewal(comps, p_t, policy="cbm_depot", dt_hr=25.0)["lcosv"]
        cbm_stress["p_det"].append(
            {
                "value": pd,
                "cbm_only_lcosv": d_cbm_o,
                "cbm_depot_lcosv": d_cbm_d,
                "cbm_depot_saving_pct": 100.0 * (1.0 - d_cbm_d / base_det_cm),
            }
        )
    for dr in [0.0, 0.20, 0.40, 0.60]:
        p_t = replace(params, depot_refurbishment_recovery_fraction=dr)
        d_cmd = solve_deterministic_renewal(comps, p_t, policy="cm_depot", dt_hr=25.0)["lcosv"]
        d_cbm_d = solve_deterministic_renewal(comps, p_t, policy="cbm_depot", dt_hr=25.0)["lcosv"]
        cbm_stress["delta_ref"].append(
            {
                "value": dr,
                "cm_depot_lcosv": d_cmd,
                "cbm_depot_lcosv": d_cbm_d,
                "cbm_depot_saving_pct": 100.0 * (1.0 - d_cbm_d / base_det_cm),
            }
        )
    for lfa in [0.0, 1.5, 5.0, 10.0]:
        p_t = replace(params, cbm_false_alarm_rate_per_robot_yr=lfa)
        d_cbm_d = solve_deterministic_renewal(comps, p_t, policy="cbm_depot", dt_hr=25.0)["lcosv"]
        cbm_stress["lambda_fa"].append(
            {
                "value": lfa,
                "cbm_depot_lcosv": d_cbm_d,
                "cbm_depot_saving_pct": 100.0 * (1.0 - d_cbm_d / base_det_cm),
            }
        )
    # Spares markup over OEM BOM (baseline is ~1.30x; sweep 1.30x, 1.80x, 2.50x)
    for mk in [1.30, 1.80, 2.50]:
        mult = mk / 1.30
        c_mk = scale_comps(comps, spare_mult=mult)
        d_cm = solve_deterministic_renewal(c_mk, params, policy="cm_only", dt_hr=25.0)["lcosv"]
        d_pm = solve_deterministic_renewal(c_mk, params, policy="pm_cm", dt_hr=25.0)["lcosv"]
        d_cbmd = solve_deterministic_renewal(c_mk, params, policy="cbm_depot", dt_hr=25.0)["lcosv"]
        cbm_stress["spares_markup"].append(
            {
                "markup_over_bom": mk,
                "cm_only_lcosv": d_cm,
                "pm_cm_lcosv": d_pm,
                "cbm_depot_lcosv": d_cbmd,
                "cbm_depot_saving_pct": 100.0 * (1.0 - d_cbmd / d_cm),
            }
        )

    # PHM platform breakeven annual cost ($/robot-yr)
    dfs = np.array([(1.0 + params.discount_rate_wacc) ** (-(y + 1)) for y in range(params.horizon_years)])
    annuity_factor = float(np.sum(dfs))
    phm_breakeven_cbm_only_usd_yr = (
        analytic_validation["cm_only"]["npv_per_robot"] - analytic_validation["cbm_only"]["npv_per_robot"]
    ) / annuity_factor
    phm_breakeven_cbm_depot_usd_yr = (
        analytic_validation["cm_only"]["npv_per_robot"] - analytic_validation["cbm_depot"]["npv_per_robot"]
    ) / annuity_factor
    phm_breakeven_vs_cm_depot_usd_yr = (
        analytic_validation["cm_depot"]["npv_per_robot"] - analytic_validation["cbm_depot"]["npv_per_robot"]
    ) / annuity_factor
    phm_breakeven = {
        "cbm_only_vs_cm_only_usd_per_robot_yr": phm_breakeven_cbm_only_usd_yr,
        "cbm_depot_vs_cm_only_usd_per_robot_yr": phm_breakeven_cbm_depot_usd_yr,
        "cbm_depot_vs_cm_depot_usd_per_robot_yr": phm_breakeven_vs_cm_depot_usd_yr,
    }
    print(
        f"  -> PHM Platform Breakeven: CBM-Only=${phm_breakeven_cbm_only_usd_yr:,.0f}/rob-yr, "
        f"CBM+Depot vs CM+Depot=${phm_breakeven_vs_cm_depot_usd_yr:,.0f}/rob-yr, "
        f"CBM+Depot vs CM-Only=${phm_breakeven_cbm_depot_usd_yr:,.0f}/rob-yr"
    )

    print("4/9 Running Joint Probabilistic Sensitivity Analysis (PSA, S=1,000 epistemic draws, parallel)...")
    rng_psa = np.random.default_rng(2026)
    n_psa = 1000
    draws = [draw_psa_inputs(rng_psa) for _ in range(n_psa)]
    with ProcessPoolExecutor() as pool:
        psa_rows = list(pool.map(evaluate_psa_draw, [(comps, params, d) for d in draws], chunksize=10))
    psa_keys = ["cm_only", "cm_depot", "pm_cm", "pm_depot", "cbm_only", "cbm_depot"]
    psa_vals = {k: np.array([row[k] for row in psa_rows]) for k in psa_keys}
    psa_sav_pct = 100.0 * (1.0 - psa_vals["cbm_depot"] / psa_vals["cm_only"])
    psa_inter = (psa_vals["cm_only"] - psa_vals["cbm_depot"]) - (
        (psa_vals["cm_only"] - psa_vals["cm_depot"]) + (psa_vals["cm_only"] - psa_vals["cbm_only"])
    )

    def summarize_psa(arr):
        a = np.asarray(arr)
        return {
            "mean": float(np.mean(a)),
            "median": float(np.median(a)),
            "p05": float(np.percentile(a, 5)),
            "p25": float(np.percentile(a, 25)),
            "p75": float(np.percentile(a, 75)),
            "p95": float(np.percentile(a, 95)),
        }

    psa_results = {
        "n_draws": n_psa,
        "grid_dt_hr": 25.0,
        "prior_structure": {
            "C1_C2_life_multiplier": "Triangular(0.65, 1.00, 1.40), one draw shared by C1 and C2",
            "C3_life_multiplier": "Triangular(0.55, 1.00, 1.50)",
            "C4_life_multiplier": "Triangular(0.75, 1.00, 1.35)",
            "C5_C9_life_multiplier": "Triangular(0.70, 1.00, 1.40), one draw shared by C5-C9",
            "weibull_shape_multiplier_C1_C5": "Triangular(0.85, 1.00, 1.15), independent per class (rated life held fixed)",
            "spares_markup_multiplier": "Triangular(0.85, 1.00, 1.55) on the 1.30x baseline (1.11x-2.02x BOM)",
            "p_det": "Triangular(0.60, 0.80, 0.92)",
            "alpha_trig": "Triangular(0.72, 0.88, 0.94)",
            "delta_ref": "Triangular(0.20, 0.40, 0.55)",
            "kappa_ret": "Triangular(0.20, 0.50, 0.80)",
            "mldt_hr": "Triangular(0.5, 2.0, 6.0)",
            "p_dt_usd_per_hr": "Triangular(12.58, 25.16, 60.00)",
            "lambda_fa_per_robot_yr": "Uniform(0.5, 4.0)",
        },
        **{f"{k}_lcosv": summarize_psa(psa_vals[k]) for k in psa_keys},
        "cbm_depot_saving_pct": summarize_psa(psa_sav_pct),
        "interaction_usd_per_op_hr": summarize_psa(psa_inter),
        "baseline_percentile_in_psa": {
            k: float(100.0 * np.mean(psa_vals[k] <= analytic_validation[k]["lcosv"])) for k in psa_keys
        },
        "samples": {
            "cm_only": [round(float(x), 4) for x in psa_vals["cm_only"]],
            "cbm_depot": [round(float(x), 4) for x in psa_vals["cbm_depot"]],
            "saving_pct": [round(float(x), 2) for x in psa_sav_pct],
        },
    }
    print(
        f"  -> PSA 90% Epistemic Credible Intervals: "
        f"CM-Only [${psa_results['cm_only_lcosv']['p05']:.2f}, ${psa_results['cm_only_lcosv']['p95']:.2f}] (median ${psa_results['cm_only_lcosv']['median']:.2f}), "
        f"CBM+Depot [${psa_results['cbm_depot_lcosv']['p05']:.2f}, ${psa_results['cbm_depot_lcosv']['p95']:.2f}] (median ${psa_results['cbm_depot_lcosv']['median']:.2f}), "
        f"Saving [{psa_results['cbm_depot_saving_pct']['p05']:.1f}%, {psa_results['cbm_depot_saving_pct']['p95']:.1f}%]; "
        f"baseline percentiles CM {psa_results['baseline_percentile_in_psa']['cm_only']:.0f} / CBM+Dep {psa_results['baseline_percentile_in_psa']['cbm_depot']:.0f}"
    )

    print("5/9 Running MLDT logistics/response delay sweep (0, 2, 4, 8, 16 hr)...")
    mldt_sweep = []
    for m_hr in [0.0, 2.0, 4.0, 8.0, 16.0]:
        p_m = replace(params, mldt_hr=m_hr)
        d_cm = solve_deterministic_renewal(comps, p_m, policy="cm_only", dt_hr=25.0)
        d_pm = solve_deterministic_renewal(comps, p_m, policy="pm_cm", dt_hr=25.0)
        d_cbmd = solve_deterministic_renewal(comps, p_m, policy="cbm_depot", dt_hr=25.0)
        mldt_sweep.append(
            {
                "mldt_hr": m_hr,
                "cm_only_lcosv": d_cm["lcosv"],
                "cm_only_avail_pct": d_cm["availability_pct"],
                "pm_cm_lcosv": d_pm["lcosv"],
                "cbm_depot_lcosv": d_cbmd["lcosv"],
                "cbm_depot_avail_pct": d_cbmd["availability_pct"],
                "cbm_depot_saving_pct": 100.0 * (1.0 - d_cbmd["lcosv"] / d_cm["lcosv"]),
            }
        )

    # Planned-swap downtime sensitivity: PM/CBM swaps consume their swap time from scheduled hours
    # and are charged at the unplanned downtime penalty (instead of free off-shift execution).
    p_swap = replace(
        params,
        planned_swap_consumes_scheduled_hours=True,
        planned_pm_downtime_penalty_usd_per_hr=params.unplanned_downtime_penalty_usd_per_hr,
    )
    planned_swap_downtime = {}
    for pol in ("cm_only", "pm_cm", "cbm_only", "cbm_depot"):
        d_sw = solve_deterministic_renewal(comps, p_swap, policy=pol, dt_hr=25.0)
        planned_swap_downtime[pol] = {
            "baseline_lcosv": analytic_validation[pol]["lcosv"],
            "swap_downtime_lcosv": d_sw["lcosv"],
            "delta_usd_per_op_hr": d_sw["lcosv"] - analytic_validation[pol]["lcosv"],
            "availability_pct": d_sw["availability_pct"],
        }
    planned_swap_downtime["cbm_depot_saving_pct"] = 100.0 * (
        1.0 - planned_swap_downtime["cbm_depot"]["swap_downtime_lcosv"] / planned_swap_downtime["cm_only"]["swap_downtime_lcosv"]
    )

    print("6/9 Running Fleet Scale Economies sweep (N=50..10,000: coverage-floor on-site staffing vs roving pool)...")
    fleet_scale_results = []
    for n_rob in [50, 100, 250, 500, 1000, 2500, 5000, 10000]:
        p_roving = replace(params, fleet_size_robots=n_rob, enforce_integer_shift_staffing=False)
        p_onsite = replace(params, fleet_size_robots=n_rob, enforce_integer_shift_staffing=True)
        r_pm_rov = solve_deterministic_renewal(comps, p_roving, policy="pm_cm", dt_hr=25.0)
        r_cbm_rov = solve_deterministic_renewal(comps, p_roving, policy="cbm_depot", dt_hr=25.0)
        r_pm_int = solve_deterministic_renewal(comps, p_onsite, policy="pm_cm", dt_hr=25.0)
        r_cbm_int = solve_deterministic_renewal(comps, p_onsite, policy="cbm_depot", dt_hr=25.0)
        fleet_scale_results.append(
            {
                "fleet_size": n_rob,
                "pm_cm_roving_lcosv": r_pm_rov["lcosv"],
                "cbm_depot_roving_lcosv": r_cbm_rov["lcosv"],
                "pm_cm_onsite_int_lcosv": r_pm_int["lcosv"],
                "cbm_depot_onsite_int_lcosv": r_cbm_int["lcosv"],
                "pm_cm_onsite_labor_lcosv": r_pm_int["labor_lcosv"],
                "pm_cm_roving_labor_lcosv": r_pm_rov["labor_lcosv"],
                "spares_capital_per_robot_usd": r_pm_rov["spares_capital_usd"] / n_rob,
                "spares_carry_usd_per_op_hr": r_pm_rov["spares_carry_lcosv"],
                "pm_cm_raw_fte": r_pm_rov["raw_fte"],
                "pm_cm_int_fte": r_pm_int["staffed_fte"],
                "cbm_depot_raw_fte": r_cbm_rov["raw_fte"],
                "cbm_depot_int_fte": r_cbm_int["staffed_fte"],
                "cbm_depot_onsite_labor_lcosv": r_cbm_int["labor_lcosv"],
                "coverage_min_ftes": p_onsite.coverage_min_ftes,
            }
        )

    print("7/9 Running One-Way Tornado Sensitivities (both PM+CM and CBM+Depot)...")
    tornado_cbm = []
    cbm_sens_specs = [
        ("Actuator & Hand L10 (+/-25%)", lambda: (scale_comps(comps, life_mult=0.75, ids={"C1", "C2", "C3"}), params), lambda: (scale_comps(comps, life_mult=1.25, ids={"C1", "C2", "C3"}), params), "-25% L10", "+25% L10"),
        ("Spares Markup (1.3x vs 2.5x BOM)", lambda: (scale_comps(comps, spare_mult=1.0), params), lambda: (scale_comps(comps, spare_mult=2.5 / 1.3), params), "1.3x BOM", "2.5x BOM"),
        ("Depot Recovery delta_ref (0% vs 60%)", lambda: (comps, replace(params, depot_refurbishment_recovery_fraction=0.0)), lambda: (comps, replace(params, depot_refurbishment_recovery_fraction=0.60)), "0%", "60%"),
        ("CBM Trigger alpha_trig (0.65 vs 0.95)", lambda: (comps, replace(params, cbm_trigger_life_fraction=0.65)), lambda: (comps, replace(params, cbm_trigger_life_fraction=0.95)), "0.65", "0.95"),
        ("Unplanned Downtime Penalty ($0 vs $150/hr)", lambda: (comps, replace(params, unplanned_downtime_penalty_usd_per_hr=0.0)), lambda: (comps, replace(params, unplanned_downtime_penalty_usd_per_hr=150.0)), "$0/hr", "$150/hr"),
        ("MLDT Response Delay (0 vs 8 hr)", lambda: (comps, replace(params, mldt_hr=0.0)), lambda: (comps, replace(params, mldt_hr=8.0)), "0 hr", "8 hr"),
        ("CBM Detection p_det (0.50 vs 0.90)", lambda: (comps, replace(params, cbm_detection_probability=0.50)), lambda: (comps, replace(params, cbm_detection_probability=0.90)), "0.50", "0.90"),
        ("Paid Labor Rate (+/-25%)", lambda: (comps, replace(params, technician_paid_hourly_rate_usd=params.technician_paid_hourly_rate_usd * 0.75)), lambda: (comps, replace(params, technician_paid_hourly_rate_usd=params.technician_paid_hourly_rate_usd * 1.25)), "$43.97/hr", "$73.28/hr"),
    ]
    for label, lo_fn, hi_fn, lo_tag, hi_tag in cbm_sens_specs:
        c_lo, p_lo = lo_fn()
        c_hi, p_hi = hi_fn()
        v_lo = solve_deterministic_renewal(c_lo, p_lo, policy="cbm_depot", dt_hr=25.0)["lcosv"]
        v_hi = solve_deterministic_renewal(c_hi, p_hi, policy="cbm_depot", dt_hr=25.0)["lcosv"]
        tornado_cbm.append(
            {
                "parameter": label,
                "low_tag": lo_tag,
                "high_tag": hi_tag,
                "low_param_lcosv": v_lo,
                "high_param_lcosv": v_hi,
                "min_lcosv": min(v_lo, v_hi),
                "max_lcosv": max(v_lo, v_hi),
                "swing_usd_per_op_hr": abs(v_hi - v_lo),
            }
        )
    tornado_cbm.sort(key=lambda x: x["swing_usd_per_op_hr"], reverse=True)

    print("8/9 Running Ablations (LFP dual-stint, Reliability Frontier, Downtime Regimes, Equal-Hours Utilization)...")
    # LFP dual ablation: mass-constrained (3.25 hr/cycle => 11,375 hr median) vs equal-energy (4.5 hr/cycle => 15,750 hr median)
    def make_lfp(median_hr: float, spare_usd: float = 850.0, bom_usd: float = 650.0):
        cl = copy.deepcopy(comps)
        for i, c in enumerate(cl):
            if c.id == "C4":
                cl[i] = ComponentClass(
                    "C4", "Battery Pack (LFP)", c.location, 1, "weibull", 3.5, "median",
                    None, median_hr, None, bom_usd, spare_usd, 0.5, 0.3, True, False, True,
                )
        return cl

    lfp_mass_pm = solve_deterministic_renewal(make_lfp(11375.0), params, policy="pm_cm", dt_hr=25.0)
    lfp_mass_cbm = solve_deterministic_renewal(make_lfp(11375.0), params, policy="cbm_depot", dt_hr=25.0)
    lfp_eq_pm = solve_deterministic_renewal(make_lfp(15750.0), params, policy="pm_cm", dt_hr=25.0)
    lfp_eq_cbm = solve_deterministic_renewal(make_lfp(15750.0), params, policy="cbm_depot", dt_hr=25.0)

    # Reliability frontier (0.50x to 3.00x C1-C3 L10)
    reliability_frontier = []
    for mult in [0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]:
        c_m = scale_comps(comps, life_mult=mult, ids={"C1", "C2", "C3"})
        d_cm = solve_deterministic_renewal(c_m, params, policy="cm_only", dt_hr=25.0)
        d_pm = solve_deterministic_renewal(c_m, params, policy="pm_cm", dt_hr=25.0)
        d_cbmd = solve_deterministic_renewal(c_m, params, policy="cbm_depot", dt_hr=25.0)
        reliability_frontier.append(
            {
                "actuator_l10_multiplier": mult,
                "cm_only_lcosv": d_cm["lcosv"],
                "pm_cm_lcosv": d_pm["lcosv"],
                "cbm_depot_lcosv": d_cbmd["lcosv"],
                "pm_cm_availability_pct": d_pm["availability_pct"],
                "cbm_depot_availability_pct": d_cbmd["availability_pct"],
            }
        )

    # Downtime penalty regimes ($0, $12.58, $25.16, $45, $150, $500/hr)
    downtime_regimes = []
    for dt_pen in [0.0, 12.58, 25.16, 45.0, 150.0, 500.0]:
        p_dt = replace(params, unplanned_downtime_penalty_usd_per_hr=dt_pen)
        d_cm = solve_deterministic_renewal(comps, p_dt, policy="cm_only", dt_hr=25.0)
        d_pm = solve_deterministic_renewal(comps, p_dt, policy="pm_cm", dt_hr=25.0)
        d_cbmd = solve_deterministic_renewal(comps, p_dt, policy="cbm_depot", dt_hr=25.0)
        downtime_regimes.append(
            {
                "downtime_penalty_usd_per_hr": dt_pen,
                "cm_only_lcosv": d_cm["lcosv"],
                "pm_cm_lcosv": d_pm["lcosv"],
                "cbm_depot_lcosv": d_cbmd["lcosv"],
                "pm_savings_vs_cm_pct": 100.0 * (1.0 - d_pm["lcosv"] / d_cm["lcosv"]),
                "cbm_savings_vs_cm_pct": 100.0 * (1.0 - d_cbmd["lcosv"] / d_cm["lcosv"]),
            }
        )

    # Utilization regimes: include BOTH 5-yr calendar AND 10-yr equal-cumulative-hours single-shift!
    utilization_regimes = []
    for label, hrs_yr, horiz_yr in [
        ("Single-Shift 5-Yr (12.5k hr)", 2500.0, 5),
        ("Single-Shift 10-Yr (25k hr, Eq. Life)", 2500.0, 10),
        ("Two-Shift 5-Yr Baseline (25k hr)", 5000.0, 5),
        ("Near-24/7 5-Yr (32.5k hr)", 6500.0, 5),
    ]:
        p_u = replace(params, scheduled_operating_hours_per_year_per_robot=hrs_yr, horizon_years=horiz_yr)
        d_pm = solve_deterministic_renewal(comps, p_u, policy="pm_cm", dt_hr=25.0)
        d_cbm = solve_deterministic_renewal(comps, p_u, policy="cbm_depot", dt_hr=25.0)
        tb_pm = compute_tco_bridge(d_pm["lcosv"], d_pm["availability_pct"] / 100.0, p_u)
        tb_cbm = compute_tco_bridge(d_cbm["lcosv"], d_cbm["availability_pct"] / 100.0, p_u)
        utilization_regimes.append(
            {
                "regime": label,
                "scheduled_hr_per_yr": hrs_yr,
                "horizon_years": horiz_yr,
                "cumulative_hr": hrs_yr * horiz_yr,
                "pm_cm_lcosv": d_pm["lcosv"],
                "pm_cm_npv_per_robot": d_pm["npv_per_robot"],
                "pm_cm_ltco": tb_pm["total_ltco_usd_per_op_hr"],
                "cbm_depot_lcosv": d_cbm["lcosv"],
                "cbm_depot_npv_per_robot": d_cbm["npv_per_robot"],
                "cbm_depot_ltco": tb_cbm["total_ltco_usd_per_op_hr"],
            }
        )

    print("9/9 Computing Full TCO & Labor-Parity Bridge (with and without $1,000/robot battery float + dock CapEx)...")
    tco_bridge = {}
    tco_bridge_with_float = {}
    tco_bridge_float_3k = {}
    tco_bridge_direct = {}
    for pol in policy_keys:
        sm = policies[pol]["summary_metrics"]
        a_frac = sm["availability_mean_pct"] / 100.0
        tco_bridge[pol] = {
            f"capex_{c_k}k": compute_tco_bridge(
                sm["lcosv_mean_usd_per_op_hr"], a_frac, params, capex_usd=float(c_k * 1000), include_battery_float_capex=False
            )
            for c_k in [30, 50, 75]
        }
        tco_bridge_with_float[pol] = compute_tco_bridge(
            sm["lcosv_mean_usd_per_op_hr"], a_frac, params, capex_usd=50000.0, include_battery_float_capex=True
        )
        # Float/dock sensitivity at $3,000/robot (e.g., one spare pack plus a dock share)
        tco_bridge_float_3k[pol] = compute_tco_bridge(
            sm["lcosv_mean_usd_per_op_hr"], a_frac, params, capex_usd=53000.0, include_battery_float_capex=False
        )
        # Downtime convention: LCOSv already divides by productive hours, so the parity bridge can
        # exclude the downtime penalty (Direct LCOSv) to avoid counting lost output twice.
        tco_bridge_direct[pol] = compute_tco_bridge(
            sm["direct_lcosv_excl_downtime_usd_per_op_hr"], a_frac, params, capex_usd=50000.0, include_battery_float_capex=False
        )
    terminal_value_delta = {
        pol: analytic_validation[pol]["lcosv_terminal_adj"] - analytic_validation["cm_only"]["lcosv_terminal_adj"]
        for pol in policy_keys
    }

    oem_wear_bom = sum(c.quantity_per_robot * c.unit_bom_usd for c in comps)
    oem_total_bom = oem_wear_bom + raw_bom["non_wear_structural_bom_usd"]
    spare_total_value = sum(c.quantity_per_robot * c.unit_spare_usd for c in comps)
    actuators_bom = sum(c.quantity_per_robot * c.unit_bom_usd for c in comps if c.id in {"C1", "C2", "C3"})

    results = {
        "architecture_summary": {
            "name": raw_bom["architecture_name"],
            "total_actuated_dof": raw_bom["total_actuated_dof"],
            "total_tracked_fru_instances": sum(c.quantity_per_robot for c in comps),
            "oem_wearable_bom_usd": oem_wear_bom,
            "oem_structural_bom_usd": raw_bom["non_wear_structural_bom_usd"],
            "oem_total_bom_usd": oem_total_bom,
            "actuator_bom_share_pct": 100.0 * actuators_bom / oem_total_bom,
            "full_robot_spare_parts_sum_usd": spare_total_value,
            "enterprise_capex_baseline_usd": params.hardware_capex_baseline_usd,
        },
        "baseline_policies": {
            k: {key: val for key, val in v.items() if key != "mc_samples"} for k, v in policies.items()
        },
        "analytic_validation": analytic_validation,
        "factorial_2x2_summary": {
            "cm_only_lcosv": l_cm,
            "cm_depot_lcosv": l_cm_dep,
            "cbm_only_lcosv": l_cbm,
            "cbm_depot_lcosv": l_cbm_dep,
            "depot_alone_saving": sav_dep_only,
            "cbm_alone_saving": sav_cbm_only,
            "combined_saving": sav_combined,
            "interaction_usd_per_op_hr": interaction_2x2,
            "interaction_pct_pts": 100.0 * interaction_2x2 / l_cm,
        },
        "finite_horizon_pm": {
            "no_depot": fh_pm_no_depot,
            "with_depot": fh_pm_with_depot,
        },
        "pm_renewal_curves": pm_curves,
        "core_retention_sweep": core_retention_sweep,
        "cbm_depot_stress_tests": cbm_stress,
        "phm_breakeven": phm_breakeven,
        "psa_epistemic": psa_results,
        "mldt_sweep": mldt_sweep,
        "fleet_scale_economies": fleet_scale_results,
        "tornado_sensitivity_cbm_depot": tornado_cbm,
        "ablation_lfp_vs_nmc": {
            "nmc_pm_cm_lcosv": analytic_validation["pm_cm"]["lcosv"],
            "lfp_mass_3_25h_pm_cm_lcosv": lfp_mass_pm["lcosv"],
            "lfp_mass_3_25h_pm_cm_saving": analytic_validation["pm_cm"]["lcosv"] - lfp_mass_pm["lcosv"],
            "lfp_eq_4_5h_pm_cm_lcosv": lfp_eq_pm["lcosv"],
            "lfp_eq_4_5h_pm_cm_saving": analytic_validation["pm_cm"]["lcosv"] - lfp_eq_pm["lcosv"],
            "nmc_cbm_depot_lcosv": analytic_validation["cbm_depot"]["lcosv"],
            "lfp_mass_3_25h_cbm_depot_lcosv": lfp_mass_cbm["lcosv"],
            "lfp_mass_3_25h_cbm_depot_saving": analytic_validation["cbm_depot"]["lcosv"] - lfp_mass_cbm["lcosv"],
            "lfp_eq_4_5h_cbm_depot_lcosv": lfp_eq_cbm["lcosv"],
            "lfp_eq_4_5h_cbm_depot_saving": analytic_validation["cbm_depot"]["lcosv"] - lfp_eq_cbm["lcosv"],
        },
        "reliability_frontier": reliability_frontier,
        "downtime_regimes": downtime_regimes,
        "utilization_regimes": utilization_regimes,
        "tco_bridge": tco_bridge,
        "tco_bridge_with_battery_float_50k": tco_bridge_with_float,
        "tco_bridge_with_battery_float_3k_50k": tco_bridge_float_3k,
        "tco_bridge_direct_lcosv_50k": tco_bridge_direct,
        "terminal_value_delta_vs_cm_only": terminal_value_delta,
        "planned_swap_downtime_sensitivity": planned_swap_downtime,
        "staffing_coverage": {
            "technician_available_hours_per_year": params.technician_available_hours_per_year,
            "baseline_coverage_min_ftes": params.coverage_min_ftes,
        },
    }

    out_json = DATA_DIR / "simulation_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_json}")
    write_experimental_log(results, comps, params)


def write_experimental_log(results: dict, comps: List[ComponentClass], params: FleetParams) -> None:
    bp = results["baseline_policies"]
    av = results["analytic_validation"]
    f2 = results["factorial_2x2_summary"]
    psa = results["psa_epistemic"]
    lines = [
        "# Experimental Log (Submission Version v3 — N=1,000 Flagship Hub Baseline)",
        "",
        "## 1. Key Economic & Operational Anchors",
        f"- Fleet: N={params.fleet_size_robots:,} robots (58,000 FRUs), H={params.horizon_years} yr, {params.scheduled_operating_hours_per_year_per_robot:,.0f} op-hr/yr, WACC={100*params.discount_rate_wacc:.1f}%",
        f"- Paid Technician Rate: ${params.technician_paid_hourly_rate_usd:.2f}/paid-hr -> Effective Paid Cost per Wrench-Hr (2080/1650): ${params.effective_wrench_rate_usd_per_hr:.2f}/wrench-hr",
        f"- Human Warehouse Labor (BLS May 2025 SOC 53-7062 $19.35 x 1.30): ${params.warehouse_human_fully_burdened_usd_per_hr:.2f}/hr",
        f"- Baseline Downtime Penalty (1.0x W_human): ${params.unplanned_downtime_penalty_usd_per_hr:.2f}/hr; Baseline MLDT: {params.mldt_hr:.1f} hr/CM event",
        f"- Industrial Electricity (EIA EPM Table 5.3, 2025): ${params.industrial_electricity_usd_per_kwh:.4f}/kWh",
        "",
        "## 2. 2x2+2 Factorial Policy Comparison (MC vs. Deterministic Renewal, 25-h centred grid + Mature Steady-State)",
        "| Policy | MC LCOSv | Det. LCOSv | 90% Aleatory Fleet PI | Direct LCOSv (no DT) | Mature Steady-State | Term-Adj LCOSv (in-contract parts) | 5-Yr Fleet NPV ($M) | Avail (%) | FTE (Rob/Tech) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for pk, plab in [
        ("cm_only", "P1: CM-Only"),
        ("cm_depot", "P1b: CM+Depot"),
        ("pm_cm", "P2: PM+CM"),
        ("pm_depot", "P2b: PM+Depot"),
        ("cbm_only", "P3a: CBM-Only"),
        ("cbm_depot", "P3: CBM+Depot"),
    ]:
        sm = bp[pk]["summary_metrics"]
        dt = av[pk]
        lines.append(
            f"| {plab} | ${sm['lcosv_mean_usd_per_op_hr']:.3f} | ${dt['lcosv']:.3f} | "
            f"[${sm['lcosv_p05_usd_per_op_hr']:.3f}, ${sm['lcosv_p95_usd_per_op_hr']:.3f}] | "
            f"${sm['direct_lcosv_excl_downtime_usd_per_op_hr']:.3f} | ${dt['steady_state_cost_per_op_hr']:.3f} | "
            f"${dt['lcosv_terminal_adj']:.3f} | ${sm['service_npv_fleet_mean_usd']/1e6:.2f}M | "
            f"{sm['availability_mean_pct']:.2f}% | {sm['technician_fte_fleet']:.2f} ({sm['robots_per_technician']:.1f}) |"
        )

    lines += [
        "",
        f"- **True 2x2 Interaction (`CBM x Depot`):** Combined savings ${f2['combined_saving']:.3f}/op-hr ({100*f2['combined_saving']/f2['cm_only_lcosv']:.1f}%) vs. `CM+Depot` ${f2['depot_alone_saving']:.3f} + `CBM-Only` ${f2['cbm_alone_saving']:.3f} => **+${f2['interaction_usd_per_op_hr']:.3f}/op-hr (+{f2['interaction_pct_pts']:.1f} pp)** (conditional on 50% CM core-credit retention).",
        f"- **Finite-Horizon Optimal PM Check (same 25-h grid):** no depot saves **${results['finite_horizon_pm']['no_depot']['lcosv_saving_usd_per_op_hr']:.4f}/op-hr** (${results['finite_horizon_pm']['no_depot']['npv_saving_per_robot_usd']:.0f}/robot NPV); with depot **${results['finite_horizon_pm']['with_depot']['lcosv_saving_usd_per_op_hr']:.4f}/op-hr** (${results['finite_horizon_pm']['with_depot']['npv_saving_per_robot_usd']:.0f}/robot).",
        f"- **Terminal-Value Delta vs CM-Only ($/op-hr):** " + ", ".join(f"{k} {v:+.3f}" for k, v in results['terminal_value_delta_vs_cm_only'].items()) + ".",
        f"- **Planned-Swap Downtime Sensitivity:** CBM+Depot +${results['planned_swap_downtime_sensitivity']['cbm_depot']['delta_usd_per_op_hr']:.3f}/op-hr, CBM-Only +${results['planned_swap_downtime_sensitivity']['cbm_only']['delta_usd_per_op_hr']:.3f}, PM+CM +${results['planned_swap_downtime_sensitivity']['pm_cm']['delta_usd_per_op_hr']:.3f}; CBM+Depot saving becomes {results['planned_swap_downtime_sensitivity']['cbm_depot_saving_pct']:.1f}%.",
        f"- **Joint PSA 90% Epistemic Credible Intervals (S={psa['n_draws']}):** CM-Only `[${psa['cm_only_lcosv']['p05']:.2f}, ${psa['cm_only_lcosv']['p95']:.2f}]`, CBM+Depot `[${psa['cbm_depot_lcosv']['p05']:.2f}, ${psa['cbm_depot_lcosv']['p95']:.2f}]`, CBM+Depot % Saving `[{psa['cbm_depot_saving_pct']['p05']:.1f}%, {psa['cbm_depot_saving_pct']['p95']:.1f}%]` (median `{psa['cbm_depot_saving_pct']['median']:.1f}%`); medians CM-Only `${psa['cm_only_lcosv']['median']:.2f}`, CBM+Depot `${psa['cbm_depot_lcosv']['median']:.2f}`; baseline sits at the {psa['baseline_percentile_in_psa']['cm_only']:.0f}th / {psa['baseline_percentile_in_psa']['cbm_depot']:.0f}th percentile.",
        f"- **PHM Platform Breakeven:** CBM-Only = `${results['phm_breakeven']['cbm_only_vs_cm_only_usd_per_robot_yr']:,.0f}/robot-yr`; CBM+Depot vs. CM+Depot = `${results['phm_breakeven']['cbm_depot_vs_cm_depot_usd_per_robot_yr']:,.0f}/robot-yr`; CBM+Depot vs. CM-Only = `${results['phm_breakeven']['cbm_depot_vs_cm_only_usd_per_robot_yr']:,.0f}/robot-yr`.",
        "",
        "## 3. CM Core-Credit Retention Sweep (Conditional Synergy)",
        "| CM Core Retention | CM-Only | CM+Depot | CBM-Only | CBM+Depot | 2x2 Interaction ($/op-hr) | CBM+Depot Saving (%) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results["core_retention_sweep"]:
        lines.append(
            f"| {r['cm_core_retention']:.2f} | ${r['cm_only_lcosv']:.3f} | ${r['cm_depot_lcosv']:.3f} | "
            f"${r['cbm_only_lcosv']:.3f} | ${r['cbm_depot_lcosv']:.3f} | +${r['interaction_usd_per_op_hr']:.3f} | {r['cbm_depot_saving_pct']:.1f}% |"
        )

    lines += [
        "",
        "## 4. MLDT Response & Logistics Delay Sweep",
        "| MLDT (hr/CM) | CM-Only Avail (%) | CM-Only LCOSv | CBM+Depot Avail (%) | CBM+Depot LCOSv | CBM+Depot Saving (%) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in results["mldt_sweep"]:
        lines.append(
            f"| {m['mldt_hr']:.0f} | {m['cm_only_avail_pct']:.2f}% | ${m['cm_only_lcosv']:.3f} | "
            f"{m['cbm_depot_avail_pct']:.2f}% | ${m['cbm_depot_lcosv']:.3f} | {m['cbm_depot_saving_pct']:.1f}% |"
        )

    lines += [
        "",
        "## 5. Fleet Scale Economies: Coverage-Floor On-Site Staffing vs. Roving Pool (N=50..10,000)",
        "| N | PM+CM Roving LCOSv | PM+CM On-Site Int. LCOSv | On-Site Labor ($/op-hr) | Spares Cap/Rob ($) | Spares Carry ($/op-hr) | Raw -> Int FTE |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in results["fleet_scale_economies"]:
        lines.append(
            f"| {s['fleet_size']:,} | ${s['pm_cm_roving_lcosv']:.3f} | ${s['pm_cm_onsite_int_lcosv']:.3f} | "
            f"${s['pm_cm_onsite_labor_lcosv']:.3f} | ${s['spares_capital_per_robot_usd']:,.0f} | "
            f"${s['spares_carry_usd_per_op_hr']:.3f} | {s['pm_cm_raw_fte']:.2f} -> {s['pm_cm_int_fte']} |"
        )

    lines += [
        "",
        "## 6. Utilization Regimes (Calendar 5-Yr vs. Equal-Cumulative-Hours 10-Yr Single-Shift)",
        "| Regime | Cumulative Hr | PM+CM LCOSv | PM+CM LTCO | CBM+Depot LCOSv | CBM+Depot LTCO |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for u in results["utilization_regimes"]:
        lines.append(
            f"| {u['regime']} | {u['cumulative_hr']:,.0f} | ${u['pm_cm_lcosv']:.3f} | ${u['pm_cm_ltco']:.2f} | "
            f"${u['cbm_depot_lcosv']:.3f} | ${u['cbm_depot_ltco']:.2f} |"
        )

    lines += [
        "",
        "## 7. Spares Markup Sweep & LFP Dual-Stint Ablation",
        "| Spares Markup (x BOM) | CM-Only LCOSv | PM+CM LCOSv | CBM+Depot LCOSv | CBM+Depot Saving (%) |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]
    for mk in results["cbm_depot_stress_tests"]["spares_markup"]:
        lines.append(
            f"| {mk['markup_over_bom']:.2f}x | ${mk['cm_only_lcosv']:.3f} | ${mk['pm_cm_lcosv']:.3f} | "
            f"${mk['cbm_depot_lcosv']:.3f} | {mk['cbm_depot_saving_pct']:.1f}% |"
        )

    lfp = results["ablation_lfp_vs_nmc"]
    lines += [
        "",
        f"- **LFP Mass-Constrained (3.25 hr stint, L50=11,375 hr):** PM+CM saves **${lfp['lfp_mass_3_25h_pm_cm_saving']:.3f}/op-hr** (${lfp['nmc_pm_cm_lcosv']:.3f} -> ${lfp['lfp_mass_3_25h_pm_cm_lcosv']:.3f}); CBM+Depot saves **${lfp['lfp_mass_3_25h_cbm_depot_saving']:.3f}/op-hr**.",
        f"- **LFP Equal-Energy (4.5 hr stint, L50=15,750 hr):** PM+CM saves **${lfp['lfp_eq_4_5h_pm_cm_saving']:.3f}/op-hr** (${lfp['lfp_eq_4_5h_pm_cm_lcosv']:.3f}); CBM+Depot saves **${lfp['lfp_eq_4_5h_cbm_depot_saving']:.3f}/op-hr**.",
        "",
        "## 8. TCO Bridge ($50k CapEx; Human Warehouse Labor = $25.16/hr)",
        "| Policy | CapEx | LCOSv | SW+Energy | Total LTCO | Service Share | Breakeven Prod. Ratio | LTCO w/ $1k Float | LTCO w/ $3k Float | LTCO (Direct LCOSv) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for pk, plab in [("cm_only", "CM-Only"), ("pm_cm", "PM+CM"), ("cbm_depot", "CBM+Depot")]:
        tb = results["tco_bridge"][pk]["capex_50k"]
        tbf = results["tco_bridge_with_battery_float_50k"][pk]
        lines.append(
            f"| {plab} | ${tb['capex_usd_per_op_hr']:.2f} | ${tb['service_lcosv_usd_per_op_hr']:.2f} | "
            f"${tb['software_usd_per_op_hr']+tb['energy_usd_per_op_hr']:.2f} | ${tb['total_ltco_usd_per_op_hr']:.2f} | "
            f"{tb['service_share_of_ltco_pct']:.1f}% | {tb['breakeven_productivity_ratio']:.3f}x | ${tbf['total_ltco_usd_per_op_hr']:.2f} | "
            f"${results['tco_bridge_with_battery_float_3k_50k'][pk]['total_ltco_usd_per_op_hr']:.2f} | "
            f"${results['tco_bridge_direct_lcosv_50k'][pk]['total_ltco_usd_per_op_hr']:.2f} (rho {results['tco_bridge_direct_lcosv_50k'][pk]['breakeven_productivity_ratio']:.3f}x) |"
        )

    (DATA_DIR / "experimental_log.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {DATA_DIR / 'experimental_log.md'}")


if __name__ == "__main__":
    run_all()
