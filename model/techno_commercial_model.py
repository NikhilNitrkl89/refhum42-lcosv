"""
Techno-Commercial Reliability, Maintenance, and NPV Service Cost Engine
for Industrial Humanoid Robot Fleets (RefHum-42) — submission version v3.

Model features:
  1. Paid-hours labor accounting: effective cost per wrench-hour = w_paid * (2080/1650),
     matching total annual payroll of sized FTEs.
  2. On-site technician staffing with a coverage floor (one technician present for every
     scheduled hour: ceil(H_sched / H_avail), 3 FTE at two shifts) vs. fractional roving
     dispatch across N = 50..10,000 robots.
  3. Mean Logistics & Response Delay (MLDT, default 2.0 hr; swept 0-16 hr) on every
     unplanned CM event; optional planned-swap downtime sensitivity.
  4. 2x2+2 factorial policy design (CM-Only, CM+Depot, PM+CM, PM+Depot, CBM-Only,
     CBM+Depot) with sweepable CM core-credit retention.
  5. Peak-year Poisson spares sizing (Cycle Service Level = 98% no-stockout).
  6. Deterministic discretized renewal-equation solver (25-h centred grid; agrees with a
     1-h grid and with the Monte Carlo to within ~1 MC standard error) providing:
       - validation of the Monte Carlo simulator
       - mature-fleet steady-state service cost ($/op-hr)
       - finite-horizon optimal PM threshold search
       - terminal-value adjusted LCOSv (residual book value of in-contract purchases)
       - a 1,000-draw joint probabilistic sensitivity analysis (PSA).
  7. Battery median (L50) parameterization for NMC/LFP.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import integrate, stats


@dataclass
class ComponentClass:
    id: str
    name: str
    location: str
    quantity_per_robot: int
    distribution: str  # "weibull" or "exponential"
    beta: float
    life_metric: str  # "l10", "median", or "mtbf"
    l10_hours: Optional[float]
    median_hours: Optional[float]
    mtbf_hours: Optional[float]
    unit_bom_usd: float
    unit_spare_usd: float
    cm_mttr_hr: float
    pm_labor_hr: float
    pm_eligible: bool
    refurbishable: bool
    critical_gating: bool
    provenance_tier: str = ""
    eta: float = field(init=False)
    mttf: float = field(init=False)
    implied_l10: float = field(init=False)

    def __post_init__(self) -> None:
        if self.distribution == "exponential" or abs(self.beta - 1.0) < 1e-9:
            self.beta = 1.0
            assert self.mtbf_hours is not None
            self.eta = float(self.mtbf_hours)
            self.mttf = self.eta
            self.implied_l10 = self.eta * (-math.log(0.90))
        else:
            if self.life_metric == "median":
                assert self.median_hours is not None
                # R(L50) = exp(-(L50/eta)^beta) = 0.50 => eta = L50 / (ln 2)^(1/beta)
                self.eta = float(self.median_hours) / (math.log(2.0) ** (1.0 / self.beta))
                self.mttf = self.eta * math.gamma(1.0 + 1.0 / self.beta)
                self.implied_l10 = self.eta * ((-math.log(0.90)) ** (1.0 / self.beta))
            elif self.life_metric == "mtbf":
                assert self.mtbf_hours is not None
                self.eta = float(self.mtbf_hours) / math.gamma(1.0 + 1.0 / self.beta)
                self.mttf = float(self.mtbf_hours)
                self.implied_l10 = self.eta * ((-math.log(0.90)) ** (1.0 / self.beta))
            else:
                assert self.l10_hours is not None
                self.eta = float(self.l10_hours) / ((-math.log(0.90)) ** (1.0 / self.beta))
                self.mttf = self.eta * math.gamma(1.0 + 1.0 / self.beta)
                self.implied_l10 = float(self.l10_hours)


@dataclass
class FleetParams:
    fleet_size_robots: int = 1000
    horizon_years: int = 5
    scheduled_operating_hours_per_year_per_robot: float = 5000.0
    discount_rate_wacc: float = 0.08
    technician_paid_hourly_rate_usd: float = 58.62
    technician_paid_hours_per_year: float = 2080.0
    technician_effective_wrench_hours_per_year: float = 1650.0
    unplanned_cm_diagnostic_overhead_hr: float = 0.75
    mldt_hr: float = 2.0  # Mean Logistics & Response Delay per unplanned CM event
    unplanned_downtime_penalty_usd_per_hr: float = 25.16  # 1.0x W_human (BLS May 2025 SOC 53-7062)
    planned_pm_downtime_penalty_usd_per_hr: float = 0.0
    cm_collateral_damage_factor: float = 1.15
    spares_inventory_carrying_rate_annual: float = 0.22
    spares_replenishment_lead_time_days: float = 21.0
    spares_target_cycle_service_level: float = 0.98
    depot_refurbishment_recovery_fraction: float = 0.40
    cm_depot_core_retention_fraction: float = 0.50  # Share of delta_ref retained by failed CM cores
    fixed_fleet_service_overhead_usd_per_robot_per_yr: float = 450.0
    software_fleet_orchestration_usd_per_robot_per_yr: float = 2400.0
    hardware_capex_baseline_usd: float = 50000.0
    battery_float_and_dock_capex_usd_per_robot: float = 1000.0
    average_power_draw_kw: float = 0.45
    charger_roundtrip_efficiency: float = 0.88
    industrial_electricity_usd_per_kwh: float = 0.0851
    warehouse_human_fully_burdened_usd_per_hr: float = 25.16
    # CBM/PdM diagnostic parameters
    cbm_detection_probability: float = 0.80
    cbm_trigger_life_fraction: float = 0.88
    cbm_false_alarm_rate_per_robot_yr: float = 1.5
    cbm_false_alarm_labor_hr: float = 0.5
    cbm_platform_cost_usd_per_robot_yr: float = 0.0  # Baseline 0 (swept for breakeven analysis)
    # Planned PM/CBM swaps: baseline assumes they are done off-shift (no lost scheduled hours).
    # True = each planned swap consumes its swap time from scheduled operating hours (sensitivity).
    planned_swap_consumes_scheduled_hours: bool = False
    # Staffing mode: False = fractional/roving pooled payroll; True = integer on-site staffing that
    # must also cover every scheduled operating hour with at least one technician present.
    enforce_integer_shift_staffing: bool = False
    technician_available_hours_per_year: float = 1880.0  # 2,080 paid - ~200 h leave, holidays, training
    min_on_site_shift_ftes: Optional[int] = None  # None => coverage floor ceil(H_sched / H_avail)

    @property
    def effective_wrench_rate_usd_per_hr(self) -> float:
        """Paid-hours labor cost per effective wrench-hour (matches full FTE annual payroll)."""
        return self.technician_paid_hourly_rate_usd * (
            self.technician_paid_hours_per_year / self.technician_effective_wrench_hours_per_year
        )

    @property
    def annual_fte_payroll_usd(self) -> float:
        return self.technician_paid_hourly_rate_usd * self.technician_paid_hours_per_year

    @property
    def coverage_min_ftes(self) -> int:
        """Smallest crew that keeps one technician on site for every scheduled operating hour."""
        if self.min_on_site_shift_ftes is not None:
            return int(self.min_on_site_shift_ftes)
        return int(math.ceil(
            self.scheduled_operating_hours_per_year_per_robot / self.technician_available_hours_per_year - 1e-9
        ))


def load_reference_data(json_path: Path) -> Tuple[List[ComponentClass], FleetParams, dict]:
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    comps = [
        ComponentClass(
            id=c["id"],
            name=c["name"],
            location=c["location"],
            quantity_per_robot=c["quantity_per_robot"],
            distribution=c["distribution"],
            beta=c["beta"],
            life_metric=c.get("life_metric", "l10"),
            l10_hours=c.get("l10_hours"),
            median_hours=c.get("median_hours"),
            mtbf_hours=c.get("mtbf_hours"),
            unit_bom_usd=c["unit_bom_usd"],
            unit_spare_usd=c["unit_spare_usd"],
            cm_mttr_hr=c["cm_mttr_hr"],
            pm_labor_hr=c["pm_labor_hr"],
            pm_eligible=c["pm_eligible"],
            refurbishable=c["refurbishable"],
            critical_gating=c["critical_gating"],
            provenance_tier=c.get("provenance_tier", ""),
        )
        for c in raw["component_classes"]
    ]
    bp = raw["baseline_fleet_parameters"]
    params = FleetParams(
        fleet_size_robots=bp["fleet_size_robots"],
        horizon_years=bp["horizon_years"],
        scheduled_operating_hours_per_year_per_robot=bp["scheduled_operating_hours_per_year_per_robot"],
        discount_rate_wacc=bp["discount_rate_wacc"],
        technician_paid_hourly_rate_usd=bp["technician_paid_hourly_rate_usd"],
        technician_paid_hours_per_year=bp["technician_paid_hours_per_year"],
        technician_effective_wrench_hours_per_year=bp["technician_effective_wrench_hours_per_year"],
        unplanned_cm_diagnostic_overhead_hr=bp["unplanned_cm_diagnostic_overhead_hr"],
        mldt_hr=bp["mldt_hr"],
        unplanned_downtime_penalty_usd_per_hr=bp["unplanned_downtime_penalty_usd_per_hr"],
        planned_pm_downtime_penalty_usd_per_hr=bp["planned_pm_downtime_penalty_usd_per_hr"],
        cm_collateral_damage_factor=bp["cm_collateral_damage_factor"],
        spares_inventory_carrying_rate_annual=bp["spares_inventory_carrying_rate_annual"],
        spares_replenishment_lead_time_days=bp["spares_replenishment_lead_time_days"],
        spares_target_cycle_service_level=bp["spares_target_cycle_service_level"],
        depot_refurbishment_recovery_fraction=bp["depot_refurbishment_recovery_fraction"],
        cm_depot_core_retention_fraction=bp["cm_depot_core_retention_fraction"],
        fixed_fleet_service_overhead_usd_per_robot_per_yr=bp["fixed_fleet_service_overhead_usd_per_robot_per_yr"],
        software_fleet_orchestration_usd_per_robot_per_yr=bp["software_fleet_orchestration_usd_per_robot_per_yr"],
        hardware_capex_baseline_usd=bp["hardware_capex_baseline_usd"],
        battery_float_and_dock_capex_usd_per_robot=bp["battery_float_and_dock_capex_usd_per_robot"],
        average_power_draw_kw=bp["average_power_draw_kw"],
        charger_roundtrip_efficiency=bp["charger_roundtrip_efficiency"],
        industrial_electricity_usd_per_kwh=bp["industrial_electricity_usd_per_kwh"],
        warehouse_human_fully_burdened_usd_per_hr=bp["warehouse_human_fully_burdened_usd_per_hr"],
        technician_available_hours_per_year=bp.get("technician_available_hours_per_year", 1880.0),
    )
    return comps, params, raw


def event_unit_costs(
    comp: ComponentClass,
    params: FleetParams,
    use_depot_refurb: bool = False,
) -> Dict[str, float]:
    """Return direct event costs for CM (unplanned) and PM/CBM (planned) swaps."""
    wrench_rate = params.effective_wrench_rate_usd_per_hr

    cm_part_cost = comp.unit_spare_usd * params.cm_collateral_damage_factor
    if use_depot_refurb and comp.refurbishable:
        cm_part_cost *= 1.0 - params.cm_depot_core_retention_fraction * params.depot_refurbishment_recovery_fraction

    pm_part_cost = comp.unit_spare_usd
    if use_depot_refurb and comp.refurbishable:
        pm_part_cost *= 1.0 - params.depot_refurbishment_recovery_fraction

    cm_wrench_hr = comp.cm_mttr_hr + params.unplanned_cm_diagnostic_overhead_hr
    cm_labor_cost = cm_wrench_hr * wrench_rate
    # Total robot outage includes Mean Logistics & Response Delay (MLDT) + diagnostics + repair
    cm_downtime_hr = params.mldt_hr + cm_wrench_hr
    cm_downtime_cost = cm_downtime_hr * params.unplanned_downtime_penalty_usd_per_hr

    pm_labor_cost = comp.pm_labor_hr * wrench_rate
    pm_downtime_cost = comp.pm_labor_hr * params.planned_pm_downtime_penalty_usd_per_hr
    pm_downtime_hr = comp.pm_labor_hr if params.planned_swap_consumes_scheduled_hours else 0.0

    return {
        "cm_parts": cm_part_cost,
        "cm_labor": cm_labor_cost,
        "cm_wrench_hr": cm_wrench_hr,
        "cm_downtime": cm_downtime_cost,
        "cm_downtime_hr": cm_downtime_hr,
        "cm_total": cm_part_cost + cm_labor_cost + cm_downtime_cost,
        "pm_parts": pm_part_cost,
        "pm_labor": pm_labor_cost,
        "pm_wrench_hr": comp.pm_labor_hr,
        "pm_downtime": pm_downtime_cost,
        "pm_downtime_hr": pm_downtime_hr,
        "pm_total": pm_part_cost + pm_labor_cost + pm_downtime_cost,
    }


def renewal_reward_cost_rate(
    comp: ComponentClass,
    t_pm: float,
    params: FleetParams,
    use_depot_refurb: bool = False,
) -> float:
    """Long-run steady-state expected cost per operating hour under age replacement at T_PM."""
    ec = event_unit_costs(comp, params, use_depot_refurb=use_depot_refurb)
    r_t = math.exp(-((t_pm / comp.eta) ** comp.beta))
    f_t = 1.0 - r_t
    expected_cycle_hr, _ = integrate.quad(
        lambda u: math.exp(-((u / comp.eta) ** comp.beta)),
        0.0,
        t_pm,
        limit=100,
    )
    if expected_cycle_hr <= 1e-9:
        return float("inf")
    return (ec["cm_total"] * f_t + ec["pm_total"] * r_t) / expected_cycle_hr


def optimize_pm_intervals(
    comps: List[ComponentClass],
    params: FleetParams,
    use_depot_refurb: bool = False,
) -> Dict[str, Optional[float]]:
    """Find steady-state Barlow-Hunter optimal age-replacement threshold T_PM* per class."""
    opt_intervals: Dict[str, Optional[float]] = {}
    for comp in comps:
        if not comp.pm_eligible or comp.beta <= 1.05:
            opt_intervals[comp.id] = None
            continue
        ec = event_unit_costs(comp, params, use_depot_refurb=use_depot_refurb)
        cm_only_rate = ec["cm_total"] / comp.mttf
        grid = np.linspace(0.20 * comp.eta, 2.50 * comp.eta, 231)
        rates = [renewal_reward_cost_rate(comp, float(t), params, use_depot_refurb) for t in grid]
        best_idx = int(np.argmin(rates))
        best_rate = rates[best_idx]
        if best_rate < cm_only_rate * 0.999:
            opt_intervals[comp.id] = float(grid[best_idx])
        else:
            opt_intervals[comp.id] = None
    return opt_intervals


def compute_pooled_spares_inventory(
    comps: List[ComponentClass],
    peak_annual_demand_by_class: Dict[str, float],
    params: FleetParams,
) -> Dict[str, dict]:
    """
    Size site-level pooled spare parts safety stock per component class on PEAK-YEAR
    (Year-H) fleet demand using Poisson quantiles at target Cycle Service Level
    (no-stockout probability during replenishment lead time L_d).
    """
    lead_yr = params.spares_replenishment_lead_time_days / 365.0
    inventory: Dict[str, dict] = {}
    for comp in comps:
        lam_lead = max(peak_annual_demand_by_class.get(comp.id, 0.0) * lead_yr, 0.0)
        qty = int(stats.poisson.ppf(params.spares_target_cycle_service_level, lam_lead))
        if comp.critical_gating:
            qty = max(1, qty)
        cap_val = qty * comp.unit_spare_usd
        annual_carry = cap_val * params.spares_inventory_carrying_rate_annual
        inventory[comp.id] = {
            "lead_time_expected_demand": lam_lead,
            "stock_units": qty,
            "inventory_value_usd": cap_val,
            "annual_carrying_cost_usd": annual_carry,
        }
    return inventory


# ===========================================================================
# Exact Discretized Deterministic Renewal-Equation Engine
# (Independent validation of MC + Steady-State + Finite-Horizon PM + Fast PSA)
# ===========================================================================
def _discrete_renewal_counts(
    comp: ComponentClass,
    policy: str,
    params: FleetParams,
    t_pm: Optional[float],
    dt_hr: float = 25.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Solve the discretized renewal equation for ONE FRU instance over H years:
      m(n) = p(n) + sum_{k=1}^{n-1} m(k) * p(n-k)
    Bins are centred: step n carries the probability mass of ((n - 1/2) dt, (n + 1/2) dt]
    (the mass of [0, dt/2] is merged into step 1), so cycles are not delayed by half a step.
    Year boundaries split the boundary step half/half.

    Returns (expected_cm_per_year[H], expected_pm_per_year[H], residual_value_fraction), where
    residual_value_fraction is the expected straight-line residual book value, as a fraction of a
    new part, of the unit installed at the horizon IF it was purchased during the contract
    (units still original at T_hor are CapEx-funded and receive no service credit).
    """
    h_years = params.horizon_years
    hrs_yr = params.scheduled_operating_hours_per_year_per_robot
    steps_per_yr = int(round(hrs_yr / dt_hr))
    n_steps = h_years * steps_per_yr

    use_pm = policy in ("pm_cm", "pm_depot") and (t_pm is not None)
    use_cbm = policy in ("cbm_only", "cbm_depot") and comp.pm_eligible and comp.beta > 1.05

    # Centred bin edges: e[0] = 0, e[n] = (n + 1/2) dt for n >= 1  => step n covers (e[n-1], e[n]]
    edges = np.concatenate([[0.0], (np.arange(1, n_steps + 1, dtype=np.float64) + 0.5) * dt_hr])

    def weib_cdf(x: np.ndarray, scale: float) -> np.ndarray:
        return 1.0 - np.exp(-((np.maximum(x, 0.0) / scale) ** comp.beta))

    cdf_w = weib_cdf(edges, comp.eta)
    p_cm = np.zeros(n_steps + 1, dtype=np.float64)
    p_pm = np.zeros(n_steps + 1, dtype=np.float64)

    if use_pm and t_pm is not None:
        k_pm = max(1, int(round(t_pm / dt_hr)))
        if k_pm <= n_steps:
            p_cm[1:k_pm] = cdf_w[1:k_pm] - cdf_w[0 : k_pm - 1]
            f_t = 1.0 - math.exp(-((t_pm / comp.eta) ** comp.beta))
            p_cm[k_pm] = max(f_t - cdf_w[k_pm - 1], 0.0)  # failures just before the PM age
            p_pm[k_pm] = 1.0 - f_t
        else:
            p_cm[1:] = cdf_w[1:] - cdf_w[:-1]
    elif use_cbm:
        p_det = params.cbm_detection_probability
        a_tr = params.cbm_trigger_life_fraction
        # Unplanned CM occurs with prob (1 - p_det) at T_fail
        p_cm[1:] = (1.0 - p_det) * (cdf_w[1:] - cdf_w[:-1])
        # Planned CBM occurs with prob p_det at a_tr * T_fail => Weibull(beta, a_tr * eta)
        cdf_cbm = weib_cdf(edges, a_tr * comp.eta)
        p_pm[1:] = p_det * (cdf_cbm[1:] - cdf_cbm[:-1])
    else:
        p_cm[1:] = cdf_w[1:] - cdf_w[:-1]

    p_tot = p_cm + p_pm

    # Renewal densities for all replacement events (O(N^2); N = 1,000 steps at dt = 25 h)
    m_tot = np.zeros(n_steps + 1, dtype=np.float64)
    m_cm = np.zeros(n_steps + 1, dtype=np.float64)
    m_pm = np.zeros(n_steps + 1, dtype=np.float64)
    for n in range(1, n_steps + 1):
        conv_cm = p_cm[n] + float(np.dot(m_tot[1:n], p_cm[n - 1 : 0 : -1]))
        conv_pm = p_pm[n] + float(np.dot(m_tot[1:n], p_pm[n - 1 : 0 : -1]))
        m_cm[n] = conv_cm
        m_pm[n] = conv_pm
        m_tot[n] = conv_cm + conv_pm

    # Aggregate into contract years; the step centred on a year boundary is split half/half,
    # and the half of the final step lying beyond the horizon is excluded.
    cm_yr = np.zeros(h_years, dtype=np.float64)
    pm_yr = np.zeros(h_years, dtype=np.float64)
    for y in range(h_years):
        s0 = y * steps_per_yr
        s1 = (y + 1) * steps_per_yr
        lo = 0.5 if y > 0 else 0.0
        cm_yr[y] = lo * m_cm[s0] + float(np.sum(m_cm[s0 + 1 : s1])) + 0.5 * m_cm[s1]
        pm_yr[y] = lo * m_pm[s0] + float(np.sum(m_pm[s0 + 1 : s1])) + 0.5 * m_pm[s1]

    # Residual value at T_hor of units bought during the contract.
    # P(current unit was installed at step j, j >= 1) = m_tot[j] * P(cycle > (n_steps - j) dt).
    if use_pm and t_pm is not None:
        exp_cycle, _ = integrate.quad(lambda u: math.exp(-((u / comp.eta) ** comp.beta)), 0.0, t_pm, limit=80)
    elif use_cbm:
        exp_cycle = comp.mttf * (
            (1.0 - params.cbm_detection_probability)
            + params.cbm_detection_probability * params.cbm_trigger_life_fraction
        )
    else:
        exp_cycle = comp.mttf
    j = np.arange(1, n_steps + 1)
    ages = (n_steps - j) * dt_hr
    surv_age = np.exp(-((ages / comp.eta) ** comp.beta))
    if use_pm and t_pm is not None:
        surv_age = np.where(ages < t_pm, surv_age, 0.0)
    elif use_cbm:
        p_d = params.cbm_detection_probability
        surv_age = (1.0 - p_d) * surv_age + p_d * np.exp(
            -((ages / (params.cbm_trigger_life_fraction * comp.eta)) ** comp.beta)
        )
    book = np.clip(1.0 - ages / max(exp_cycle, 1.0), 0.0, 1.0)
    residual_value_frac = float(np.sum(m_tot[1:] * surv_age * book))
    return cm_yr, pm_yr, residual_value_frac


def solve_deterministic_renewal(
    comps: List[ComponentClass],
    params: FleetParams,
    policy: str = "pm_cm",
    custom_pm_intervals: Optional[Dict[str, Optional[float]]] = None,
    dt_hr: float = 25.0,
) -> dict:
    """
    Deterministic analytic/renewal-equation evaluation of a fleet policy.
    Returns exact expected LCOSv, steady-state mature-fleet cost ($/op-hr),
    terminal-value-adjusted LCOSv, availability, and yearly cost profile.
    """
    n_robots = params.fleet_size_robots
    h_years = params.horizon_years
    hrs_yr = params.scheduled_operating_hours_per_year_per_robot
    use_depot = policy in ("cm_depot", "pm_depot", "cbm_depot")
    use_pm = policy in ("pm_cm", "pm_depot")
    use_cbm = policy in ("cbm_only", "cbm_depot")

    if use_pm:
        pm_intervals = (
            custom_pm_intervals
            if custom_pm_intervals is not None
            else optimize_pm_intervals(comps, params, use_depot_refurb=use_depot)
        )
    else:
        pm_intervals = {c.id: None for c in comps}

    parts_yr = np.zeros(h_years)
    labor_yr = np.zeros(h_years)
    dt_cost_yr = np.zeros(h_years)
    dt_hr_yr = np.zeros(h_years)
    wrench_yr = np.zeros(h_years)
    cm_ev_yr = np.zeros(h_years)
    pm_ev_yr = np.zeros(h_years)

    peak_demand: Dict[str, float] = {}
    steady_state_direct_per_robot_hr = 0.0
    steady_state_dt_hr_per_robot_hr = 0.0
    steady_state_wrench_per_robot_hr = 0.0
    steady_state_demand: Dict[str, float] = {}
    terminal_credit_per_robot = 0.0

    for comp in comps:
        ec = event_unit_costs(comp, params, use_depot_refurb=use_depot)
        t_pm = pm_intervals.get(comp.id)
        cm_1, pm_1, rul_frac = _discrete_renewal_counts(comp, policy, params, t_pm, dt_hr=dt_hr)
        mult = n_robots * comp.quantity_per_robot

        cm_f = cm_1 * mult
        pm_f = pm_1 * mult
        parts_yr += cm_f * ec["cm_parts"] + pm_f * ec["pm_parts"]
        labor_yr += cm_f * ec["cm_labor"] + pm_f * ec["pm_labor"]
        dt_cost_yr += cm_f * ec["cm_downtime"] + pm_f * ec["pm_downtime"]
        dt_hr_yr += cm_f * ec["cm_downtime_hr"] + pm_f * ec["pm_downtime_hr"]
        wrench_yr += cm_f * ec["cm_wrench_hr"] + pm_f * ec["pm_wrench_hr"]
        cm_ev_yr += cm_f
        pm_ev_yr += pm_f

        # Peak-year (Year-H) fleet demand for spares sizing
        peak_demand[comp.id] = float(np.max(cm_f + pm_f))

        # Terminal credit per robot: straight-line residual book value of in-contract purchases
        terminal_credit_per_robot += comp.quantity_per_robot * ec["pm_parts"] * rul_frac

        # Exact asymptotic steady-state (renewal-reward theorem) per robot-hour
        if use_pm and t_pm is not None:
            r_t = math.exp(-((t_pm / comp.eta) ** comp.beta))
            f_t = 1.0 - r_t
            e_cyc, _ = integrate.quad(lambda u: math.exp(-((u / comp.eta) ** comp.beta)), 0.0, t_pm, limit=80)
            rate_cm = comp.quantity_per_robot * f_t / e_cyc
            rate_pm = comp.quantity_per_robot * r_t / e_cyc
        elif use_cbm and comp.pm_eligible and comp.beta > 1.05:
            p_d = params.cbm_detection_probability
            e_cyc = comp.mttf * ((1.0 - p_d) + p_d * params.cbm_trigger_life_fraction)
            rate_cm = comp.quantity_per_robot * (1.0 - p_d) / e_cyc
            rate_pm = comp.quantity_per_robot * p_d / e_cyc
        else:
            rate_cm = comp.quantity_per_robot / comp.mttf
            rate_pm = 0.0

        steady_state_direct_per_robot_hr += rate_cm * ec["cm_total"] + rate_pm * ec["pm_total"]
        steady_state_dt_hr_per_robot_hr += rate_cm * ec["cm_downtime_hr"] + rate_pm * ec["pm_downtime_hr"]
        steady_state_wrench_per_robot_hr += rate_cm * ec["cm_wrench_hr"] + rate_pm * ec["pm_wrench_hr"]
        steady_state_demand[comp.id] = (rate_cm + rate_pm) * n_robots * hrs_yr

    if use_cbm:
        fa_ev_yr = params.cbm_false_alarm_rate_per_robot_yr * n_robots
        fa_wrench = fa_ev_yr * params.cbm_false_alarm_labor_hr
        wrench_yr += fa_wrench
        labor_yr += fa_wrench * params.effective_wrench_rate_usd_per_hr
        steady_state_wrench_per_robot_hr += (
            params.cbm_false_alarm_rate_per_robot_yr * params.cbm_false_alarm_labor_hr / hrs_yr
        )
        steady_state_direct_per_robot_hr += (
            params.cbm_false_alarm_rate_per_robot_yr
            * params.cbm_false_alarm_labor_hr
            * params.effective_wrench_rate_usd_per_hr
            / hrs_yr
        )

    # Integer multi-shift on-site staffing override if enabled
    mean_annual_wrench_fleet = float(np.mean(wrench_yr))
    raw_fte = mean_annual_wrench_fleet / params.technician_effective_wrench_hours_per_year
    if params.enforce_integer_shift_staffing:
        staffed_fte = max(params.coverage_min_ftes, math.ceil(raw_fte))
        labor_yr = np.full(h_years, staffed_fte * params.annual_fte_payroll_usd, dtype=np.float64)
    else:
        staffed_fte = raw_fte

    spares_inv = compute_pooled_spares_inventory(comps, peak_demand, params)
    annual_spares_carry = sum(v["annual_carrying_cost_usd"] for v in spares_inv.values())
    spares_capital = sum(v["inventory_value_usd"] for v in spares_inv.values())

    phm_annual_fleet = (params.cbm_platform_cost_usd_per_robot_yr * n_robots) if use_cbm else 0.0
    annual_fixed_overhead = params.fixed_fleet_service_overhead_usd_per_robot_per_yr * n_robots

    dfs = np.array([(1.0 + params.discount_rate_wacc) ** (-(y + 1)) for y in range(h_years)])
    sched_fleet_yr = np.full(h_years, n_robots * hrs_yr, dtype=np.float64)
    prod_hrs_yr = np.maximum(sched_fleet_yr - dt_hr_yr, 1.0)
    tot_cost_yr = parts_yr + labor_yr + dt_cost_yr + annual_spares_carry + annual_fixed_overhead + phm_annual_fleet
    direct_cost_yr = parts_yr + labor_yr + annual_spares_carry + annual_fixed_overhead + phm_annual_fleet

    npv_fleet = float(tot_cost_yr @ dfs)
    disc_hrs_fleet = float(prod_hrs_yr @ dfs)
    lcosv = npv_fleet / disc_hrs_fleet
    direct_lcosv = float(direct_cost_yr @ dfs) / disc_hrs_fleet
    avail_pct = 100.0 * float(np.sum(prod_hrs_yr) / np.sum(sched_fleet_yr))

    # Terminal-value adjusted LCOSv: credits the discounted straight-line residual book value at
    # Year H of FRUs purchased during the contract (original, CapEx-funded units get no credit)
    disc_term_credit_fleet = (terminal_credit_per_robot * n_robots) * dfs[-1]
    lcosv_terminal_adj = (npv_fleet - disc_term_credit_fleet) / disc_hrs_fleet

    # Steady-state mature-fleet cost per productive operating hour
    ss_spares_inv = compute_pooled_spares_inventory(comps, steady_state_demand, params)
    ss_spares_carry_per_rob_hr = sum(v["annual_carrying_cost_usd"] for v in ss_spares_inv.values()) / (n_robots * hrs_yr)
    ss_fixed_per_rob_hr = (
        params.fixed_fleet_service_overhead_usd_per_robot_per_yr
        + (params.cbm_platform_cost_usd_per_robot_yr if use_cbm else 0.0)
    ) / hrs_yr
    ss_avail = max(1.0 - steady_state_dt_hr_per_robot_hr, 0.01)
    steady_state_cost_per_prod_hr = (
        steady_state_direct_per_robot_hr + ss_spares_carry_per_rob_hr + ss_fixed_per_rob_hr
    ) / ss_avail

    return {
        "policy": policy,
        "lcosv": lcosv,
        "direct_lcosv": direct_lcosv,
        "lcosv_terminal_adj": lcosv_terminal_adj,
        "steady_state_cost_per_op_hr": steady_state_cost_per_prod_hr,
        "steady_state_availability_pct": 100.0 * ss_avail,
        "npv_per_robot": npv_fleet / n_robots,
        "npv_fleet": npv_fleet,
        "availability_pct": avail_pct,
        "cm_per_robot_yr": float(np.sum(cm_ev_yr) / (n_robots * h_years)),
        "pm_per_robot_yr": float(np.sum(pm_ev_yr) / (n_robots * h_years)),
        "spares_capital_usd": spares_capital,
        "raw_fte": raw_fte,
        "staffed_fte": staffed_fte,
        "yearly_cost_per_op_hr": [float(tot_cost_yr[y] / prod_hrs_yr[y]) for y in range(h_years)],
        "labor_lcosv": float((labor_yr @ dfs) / disc_hrs_fleet),
        "spares_carry_lcosv": float((np.full(h_years, annual_spares_carry) @ dfs) / disc_hrs_fleet),
        "pm_intervals": pm_intervals,
    }


def optimize_finite_horizon_pm(
    comps: List[ComponentClass],
    params: FleetParams,
    use_depot_refurb: bool = False,
    dt_hr: float = 25.0,
) -> Dict[str, dict]:
    """
    Optimize age-replacement threshold T_PM directly over the finite H-year horizon
    (minimum 5-year discounted service NPV per class) using the deterministic renewal solver.
    The run-to-failure reference and every PM candidate are solved on the SAME grid (dt_hr).
    """
    policy = "pm_depot" if use_depot_refurb else "pm_cm"
    base_pol = "cm_depot" if use_depot_refurb else "cm_only"
    base_res = solve_deterministic_renewal(comps, params, policy=base_pol, dt_hr=dt_hr)
    opt_map: Dict[str, Optional[float]] = {c.id: None for c in comps}

    # Optimize each wear-out class independently (additive across independent classes)
    class_details = {}
    for comp in comps:
        if not comp.pm_eligible or comp.beta <= 1.05:
            continue
        ec = event_unit_costs(comp, params, use_depot_refurb=use_depot_refurb)
        h_years = params.horizon_years
        hrs_yr = params.scheduled_operating_hours_per_year_per_robot
        dfs = np.array([(1.0 + params.discount_rate_wacc) ** (-(y + 1)) for y in range(h_years)])

        cm0, pm0, _ = _discrete_renewal_counts(comp, base_pol, params, None, dt_hr=dt_hr)
        best_npv = float((cm0 * ec["cm_total"] + pm0 * ec["pm_total"]) @ dfs)
        best_t = None
        for frac in np.linspace(0.30, 2.50, 221):
            cand_t = float(frac * comp.eta)
            cm1, pm1, _ = _discrete_renewal_counts(comp, policy, params, cand_t, dt_hr=dt_hr)
            cand_npv = float((cm1 * ec["cm_total"] + pm1 * ec["pm_total"]) @ dfs)
            if cand_npv < best_npv - 1e-6:
                best_npv = cand_npv
                best_t = cand_t
        opt_map[comp.id] = best_t
        class_details[comp.id] = {
            "finite_opt_pm_hr": round(best_t, 1) if best_t is not None else None,
            "cm_only_class_npv_1unit": float((cm0 * ec["cm_total"]) @ dfs),
            "finite_opt_class_npv_1unit": best_npv,
        }

    fh_res = solve_deterministic_renewal(comps, params, policy=policy, custom_pm_intervals=opt_map, dt_hr=dt_hr)
    return {
        "base_cm_lcosv": base_res["lcosv"],
        "finite_horizon_opt_lcosv": fh_res["lcosv"],
        "lcosv_saving_usd_per_op_hr": base_res["lcosv"] - fh_res["lcosv"],
        "npv_saving_per_robot_usd": base_res["npv_per_robot"] - fh_res["npv_per_robot"],
        "optimal_intervals_hr": opt_map,
        "class_details": class_details,
    }


# ===========================================================================
# Discrete-Event Monte Carlo Fleet Renewal Simulation
# ===========================================================================
def simulate_fleet_policy(
    comps: List[ComponentClass],
    params: FleetParams,
    policy: str = "pm_cm",  # "cm_only", "cm_depot", "pm_cm", "pm_depot", "cbm_only", "cbm_depot"
    n_replications: int = 100,
    seed: int = 42,
    custom_pm_intervals: Optional[Dict[str, Optional[float]]] = None,
) -> dict:
    rng = np.random.default_rng(seed)
    n_robots = params.fleet_size_robots
    h_years = params.horizon_years
    hrs_per_yr = params.scheduled_operating_hours_per_year_per_robot
    total_hrs = h_years * hrs_per_yr

    use_depot = policy in ("cm_depot", "pm_depot", "cbm_depot")
    use_pm = policy in ("pm_cm", "pm_depot")
    use_cbm = policy in ("cbm_only", "cbm_depot")

    if use_pm:
        pm_intervals = (
            custom_pm_intervals
            if custom_pm_intervals is not None
            else optimize_pm_intervals(comps, params, use_depot_refurb=use_depot)
        )
    else:
        pm_intervals = {c.id: None for c in comps}

    unit_costs = {c.id: event_unit_costs(c, params, use_depot_refurb=use_depot) for c in comps}
    wrench_rate = params.effective_wrench_rate_usd_per_hr

    rep_parts = np.zeros((n_replications, h_years))
    rep_labor = np.zeros((n_replications, h_years))
    rep_downtime_cost = np.zeros((n_replications, h_years))
    rep_downtime_hr = np.zeros((n_replications, h_years))
    rep_cm_events = np.zeros((n_replications, h_years))
    rep_pm_events = np.zeros((n_replications, h_years))
    rep_wrench_hr = np.zeros((n_replications, h_years))

    # Track per-class yearly replacements for peak-year spares sizing
    class_yr_total = {c.id: np.zeros(h_years, dtype=np.float64) for c in comps}
    class_cm_total = {c.id: 0.0 for c in comps}
    class_pm_total = {c.id: 0.0 for c in comps}
    class_cost_total = {c.id: 0.0 for c in comps}

    for r in range(n_replications):
        for comp in comps:
            n_instances = n_robots * comp.quantity_per_robot
            ec = unit_costs[comp.id]
            t_pm = pm_intervals.get(comp.id)

            t_curr = np.zeros(n_instances, dtype=np.float64)
            active = np.ones(n_instances, dtype=bool)

            while np.any(active):
                idx = np.where(active)[0]
                u = rng.uniform(1e-12, 1.0 - 1e-12, size=idx.size)
                lifetimes = comp.eta * ((-np.log(1.0 - u)) ** (1.0 / comp.beta))

                if use_pm and t_pm is not None:
                    is_pm = lifetimes >= t_pm
                    step = np.where(is_pm, t_pm, lifetimes)
                elif use_cbm and comp.pm_eligible and comp.beta > 1.05:
                    detected = rng.uniform(0.0, 1.0, size=idx.size) < params.cbm_detection_probability
                    is_pm = detected
                    step = np.where(is_pm, lifetimes * params.cbm_trigger_life_fraction, lifetimes)
                else:
                    is_pm = np.zeros(idx.size, dtype=bool)
                    step = lifetimes

                t_next = t_curr[idx] + step
                in_horizon = t_next < total_hrs

                if np.any(in_horizon):
                    ev_t = t_next[in_horizon]
                    ev_pm = is_pm[in_horizon]
                    years = np.minimum((ev_t // hrs_per_yr).astype(int), h_years - 1)

                    pm_years = years[ev_pm]
                    cm_years = years[~ev_pm]

                    if pm_years.size > 0:
                        pm_counts = np.bincount(pm_years, minlength=h_years)
                        rep_pm_events[r] += pm_counts
                        rep_parts[r] += pm_counts * ec["pm_parts"]
                        rep_labor[r] += pm_counts * ec["pm_labor"]
                        rep_downtime_cost[r] += pm_counts * ec["pm_downtime"]
                        rep_downtime_hr[r] += pm_counts * ec["pm_downtime_hr"]
                        rep_wrench_hr[r] += pm_counts * ec["pm_wrench_hr"]
                        class_pm_total[comp.id] += float(pm_years.size)
                        class_yr_total[comp.id] += pm_counts
                        class_cost_total[comp.id] += float(pm_years.size) * ec["pm_total"]

                    if cm_years.size > 0:
                        cm_counts = np.bincount(cm_years, minlength=h_years)
                        rep_cm_events[r] += cm_counts
                        rep_parts[r] += cm_counts * ec["cm_parts"]
                        rep_labor[r] += cm_counts * ec["cm_labor"]
                        rep_downtime_cost[r] += cm_counts * ec["cm_downtime"]
                        rep_downtime_hr[r] += cm_counts * ec["cm_downtime_hr"]
                        rep_wrench_hr[r] += cm_counts * ec["cm_wrench_hr"]
                        class_cm_total[comp.id] += float(cm_years.size)
                        class_yr_total[comp.id] += cm_counts
                        class_cost_total[comp.id] += float(cm_years.size) * ec["cm_total"]

                t_curr[idx] = t_next
                active[idx] = in_horizon

        if use_cbm:
            fa_events = rng.poisson(params.cbm_false_alarm_rate_per_robot_yr * n_robots, size=h_years)
            rep_wrench_hr[r] += fa_events * params.cbm_false_alarm_labor_hr
            rep_labor[r] += fa_events * params.cbm_false_alarm_labor_hr * wrench_rate

    # Peak-year (max across years, typically Year 5) demand per class for spares sizing
    peak_annual_demand = {
        c.id: float(np.max(class_yr_total[c.id] / n_replications)) for c in comps
    }
    spares_inv = compute_pooled_spares_inventory(comps, peak_annual_demand, params)
    total_spares_value = sum(v["inventory_value_usd"] for v in spares_inv.values())
    annual_spares_carry = sum(v["annual_carrying_cost_usd"] for v in spares_inv.values())
    annual_fixed_overhead = params.fixed_fleet_service_overhead_usd_per_robot_per_yr * n_robots
    phm_annual_fleet = (params.cbm_platform_cost_usd_per_robot_yr * n_robots) if use_cbm else 0.0

    # Integer multi-shift staffing override if enabled
    mean_annual_wrench_hrs_fleet = float(np.mean(rep_wrench_hr.sum(axis=1) / h_years))
    raw_tech_fte = mean_annual_wrench_hrs_fleet / params.technician_effective_wrench_hours_per_year
    if params.enforce_integer_shift_staffing:
        staffed_fte = max(params.coverage_min_ftes, math.ceil(raw_tech_fte))
        rep_labor = np.full((n_replications, h_years), staffed_fte * params.annual_fte_payroll_usd, dtype=np.float64)
    else:
        staffed_fte = raw_tech_fte

    discount_factors = np.array([(1.0 + params.discount_rate_wacc) ** (-(y + 1)) for y in range(h_years)])
    scheduled_fleet_hrs_yr = np.full(h_years, n_robots * hrs_per_yr, dtype=np.float64)

    rep_total_cost_yr = (
        rep_parts + rep_labor + rep_downtime_cost + annual_spares_carry + annual_fixed_overhead + phm_annual_fleet
    )
    rep_prod_hrs_yr = np.maximum(scheduled_fleet_hrs_yr[None, :] - rep_downtime_hr, 1.0)

    rep_npv_fleet = rep_total_cost_yr @ discount_factors
    rep_npv_per_robot = rep_npv_fleet / n_robots
    rep_disc_prod_hrs = rep_prod_hrs_yr @ discount_factors
    rep_lcosv = rep_npv_fleet / rep_disc_prod_hrs
    rep_undisc_cost_per_hr = rep_total_cost_yr.sum(axis=1) / rep_prod_hrs_yr.sum(axis=1)
    rep_availability = rep_prod_hrs_yr.sum(axis=1) / scheduled_fleet_hrs_yr.sum()

    mean_disc_hrs_per_robot = float(np.mean(rep_disc_prod_hrs)) / n_robots
    mean_parts_npv_r = float(np.mean(rep_parts @ discount_factors)) / n_robots
    mean_labor_npv_r = float(np.mean(rep_labor @ discount_factors)) / n_robots
    mean_down_npv_r = float(np.mean(rep_downtime_cost @ discount_factors)) / n_robots
    mean_spares_npv_r = float((np.full(h_years, annual_spares_carry) @ discount_factors) / n_robots)
    mean_over_npv_r = float((np.full(h_years, annual_fixed_overhead + phm_annual_fleet) @ discount_factors) / n_robots)

    rep_direct_cost_yr = rep_parts + rep_labor + annual_spares_carry + annual_fixed_overhead + phm_annual_fleet
    rep_direct_lcosv = (rep_direct_cost_yr @ discount_factors) / rep_disc_prod_hrs

    yearly_profile = []
    for y in range(h_years):
        mean_yr_hrs = float(np.mean(rep_prod_hrs_yr[:, y])) / n_robots
        mean_yr_cost = float(np.mean(rep_total_cost_yr[:, y])) / n_robots
        yearly_profile.append(
            {
                "year": y + 1,
                "parts_usd_per_robot": float(np.mean(rep_parts[:, y])) / n_robots,
                "labor_usd_per_robot": float(np.mean(rep_labor[:, y])) / n_robots,
                "downtime_usd_per_robot": float(np.mean(rep_downtime_cost[:, y])) / n_robots,
                "spares_carry_usd_per_robot": annual_spares_carry / n_robots,
                "fixed_overhead_usd_per_robot": (annual_fixed_overhead + phm_annual_fleet) / n_robots,
                "total_usd_per_robot": mean_yr_cost,
                "cm_events_per_robot": float(np.mean(rep_cm_events[:, y])) / n_robots,
                "pm_events_per_robot": float(np.mean(rep_pm_events[:, y])) / n_robots,
                "cost_per_op_hr": mean_yr_cost / mean_yr_hrs,
                "availability": mean_yr_hrs / hrs_per_yr,
            }
        )

    class_summary = []
    total_direct_event_cost = sum(class_cost_total.values()) / (n_replications * n_robots)
    for c in comps:
        cm_r = class_cm_total[c.id] / (n_replications * n_robots)
        pm_r = class_pm_total[c.id] / (n_replications * n_robots)
        cost_r = class_cost_total[c.id] / (n_replications * n_robots)
        class_summary.append(
            {
                "id": c.id,
                "name": c.name,
                "qty": c.quantity_per_robot,
                "beta": c.beta,
                "eta_hr": round(c.eta, 1),
                "mttf_hr": round(c.mttf, 1),
                "implied_l10_hr": round(c.implied_l10, 1),
                "opt_pm_hr": round(pm_intervals[c.id], 1) if pm_intervals[c.id] is not None else None,
                "cm_events_5yr_per_robot": round(cm_r, 3),
                "pm_events_5yr_per_robot": round(pm_r, 3),
                "direct_event_cost_5yr_per_robot_usd": round(cost_r, 2),
                "direct_event_cost_per_op_hr": round(cost_r / total_hrs, 4),
                "share_of_direct_event_cost_pct": round(100.0 * cost_r / max(total_direct_event_cost, 1e-9), 2),
            }
        )

    return {
        "policy": policy,
        "fleet_size": n_robots,
        "horizon_years": h_years,
        "n_replications": n_replications,
        "pm_intervals_hr": pm_intervals,
        "summary_metrics": {
            "lcosv_mean_usd_per_op_hr": float(np.mean(rep_lcosv)),
            "lcosv_std_usd_per_op_hr": float(np.std(rep_lcosv, ddof=1)),
            "lcosv_se_usd_per_op_hr": float(np.std(rep_lcosv, ddof=1) / math.sqrt(n_replications)),
            "lcosv_p05_usd_per_op_hr": float(np.percentile(rep_lcosv, 5)),
            "lcosv_p50_usd_per_op_hr": float(np.percentile(rep_lcosv, 50)),
            "lcosv_p95_usd_per_op_hr": float(np.percentile(rep_lcosv, 95)),
            "direct_lcosv_excl_downtime_usd_per_op_hr": float(np.mean(rep_direct_lcosv)),
            "undiscounted_service_cost_usd_per_op_hr": float(np.mean(rep_undisc_cost_per_hr)),
            "service_npv_per_robot_mean_usd": float(np.mean(rep_npv_per_robot)),
            "service_npv_per_robot_p05_usd": float(np.percentile(rep_npv_per_robot, 5)),
            "service_npv_per_robot_p95_usd": float(np.percentile(rep_npv_per_robot, 95)),
            "service_npv_fleet_mean_usd": float(np.mean(rep_npv_fleet)),
            "availability_mean_pct": float(np.mean(rep_availability) * 100.0),
            "availability_p05_pct": float(np.percentile(rep_availability, 5) * 100.0),
            "cm_events_per_robot_per_yr": float(np.mean(rep_cm_events.sum(axis=1) / (n_robots * h_years))),
            "pm_events_per_robot_per_yr": float(np.mean(rep_pm_events.sum(axis=1) / (n_robots * h_years))),
            "robot_mtbf_cm_hours": float(
                np.mean(rep_prod_hrs_yr.sum(axis=1) / np.maximum(rep_cm_events.sum(axis=1), 1.0))
            ),
            "fleet_spares_capital_usd": total_spares_value,
            "fleet_spares_pct_of_fleet_capex": 100.0 * total_spares_value / (n_robots * params.hardware_capex_baseline_usd),
            "annual_spares_carrying_usd_per_robot": annual_spares_carry / n_robots,
            "technician_fte_fleet": staffed_fte,
            "technician_raw_fte_fleet": raw_tech_fte,
            "robots_per_technician": n_robots / max(staffed_fte, 1e-9),
        },
        "cost_stack_lcosv_usd_per_op_hr": {
            "parts": mean_parts_npv_r / mean_disc_hrs_per_robot,
            "labor": mean_labor_npv_r / mean_disc_hrs_per_robot,
            "downtime_penalty": mean_down_npv_r / mean_disc_hrs_per_robot,
            "spares_carrying": mean_spares_npv_r / mean_disc_hrs_per_robot,
            "fixed_overhead": mean_over_npv_r / mean_disc_hrs_per_robot,
        },
        "cost_stack_npv_per_robot_usd": {
            "parts": mean_parts_npv_r,
            "labor": mean_labor_npv_r,
            "downtime_penalty": mean_down_npv_r,
            "spares_carrying": mean_spares_npv_r,
            "fixed_overhead": mean_over_npv_r,
        },
        "yearly_profile": yearly_profile,
        "class_summary": class_summary,
        "spares_inventory": spares_inv,
        "mc_samples": {
            "lcosv": rep_lcosv.tolist(),
            "npv_per_robot": rep_npv_per_robot.tolist(),
            "availability_pct": (rep_availability * 100.0).tolist(),
        },
    }


def compute_tco_bridge(
    service_lcosv: float,
    availability_frac: float,
    params: FleetParams,
    capex_usd: Optional[float] = None,
    include_battery_float_capex: bool = False,
) -> dict:
    base_capex = params.hardware_capex_baseline_usd if capex_usd is None else capex_usd
    capex = base_capex + (params.battery_float_and_dock_capex_usd_per_robot if include_battery_float_capex else 0.0)
    h = params.horizon_years
    r = params.discount_rate_wacc
    dfs = np.array([(1.0 + r) ** (-(y + 1)) for y in range(h)])
    eff_hrs_yr = params.scheduled_operating_hours_per_year_per_robot * availability_frac
    disc_hrs = float(np.sum(eff_hrs_yr * dfs))

    capex_per_op_hr = capex / disc_hrs
    energy_per_op_hr = (
        params.average_power_draw_kw / params.charger_roundtrip_efficiency
    ) * params.industrial_electricity_usd_per_kwh
    software_npv = float(np.sum(params.software_fleet_orchestration_usd_per_robot_per_yr * dfs))
    software_per_op_hr = software_npv / disc_hrs

    total_ltco = capex_per_op_hr + service_lcosv + energy_per_op_hr + software_per_op_hr
    service_share_pct = 100.0 * service_lcosv / total_ltco
    human_rate = params.warehouse_human_fully_burdened_usd_per_hr

    return {
        "capex_usd": capex,
        "capex_usd_per_op_hr": capex_per_op_hr,
        "service_lcosv_usd_per_op_hr": service_lcosv,
        "energy_usd_per_op_hr": energy_per_op_hr,
        "software_usd_per_op_hr": software_per_op_hr,
        "total_ltco_usd_per_op_hr": total_ltco,
        "service_share_of_ltco_pct": service_share_pct,
        "human_fully_burdened_usd_per_hr": human_rate,
        "effective_cost_at_prod_ratio": {
            "0.50x": total_ltco / 0.50,
            "0.75x": total_ltco / 0.75,
            "1.00x": total_ltco / 1.00,
        },
        "breakeven_productivity_ratio": total_ltco / human_rate,
    }
