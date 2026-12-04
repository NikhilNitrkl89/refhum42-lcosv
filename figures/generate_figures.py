#!/usr/bin/env python3
"""
Generate all 6 publication-grade IEEE Access figures (300 DPI PNG + vector PDF)
for the Industrial Humanoid Fleet Operations techno-commercial paper (Major Revision v2).

All plotted quantities are loaded strictly from:
  - data/simulation_results.json
  - data/reference_humanoid_bom.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SIM_PATH = PROJECT_ROOT / "data" / "simulation_results.json"
BOM_PATH = PROJECT_ROOT / "data" / "reference_humanoid_bom.json"
OUT_DIR = SCRIPT_DIR

# ---------------------------------------------------------------------------
# Academic Colorblind-Safe Palette (IEEE Access Publication Standard)
# ---------------------------------------------------------------------------
NAVY = "#1B4965"
STEEL = "#3D7A9E"
TEAL = "#2A9D8F"
AMBER = "#E9A03B"
CRIMSON = "#C84B31"
SLATE = "#5C6B73"
CHARCOAL = "#2F3A40"
LIGHT_SLATE = "#94A3AD"
SOFT_GRAY = "#E5E7EB"
PALE_NAVY = "#EAF1F6"
PALE_TEAL = "#E6F5F3"
PALE_AMBER = "#FDF4E3"
PALE_CRIMSON = "#FAEEEB"


# ---------------------------------------------------------------------------
# Global Typography & Matplotlib Styling
# ---------------------------------------------------------------------------
def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "axes.labelweight": "normal",
        "axes.edgecolor": "#374151",
        "axes.linewidth": 0.75,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "xtick.color": "#1F2937",
        "ytick.color": "#1F2937",
        "legend.fontsize": 6.9,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#D1D5DB",
        "legend.framealpha": 0.96,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.65,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "figure.dpi": 150,
    })


def style_axes(ax: plt.Axes, grid_axis: str = "y", keep_right: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    if not keep_right:
        ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.55, alpha=0.6)
    else:
        ax.grid(False)


def save_figure(fig: plt.Figure, stem: str) -> None:
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {png_path.name} & {pdf_path.name}")


# ===========================================================================
# FIGURE 1: RefHum-42 BOM Decomposition, Service Pipeline & Cost Pareto
# ===========================================================================
def make_fig1(sim: dict, bom: dict) -> None:
    fig = plt.figure(figsize=(7.16, 3.68))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.07, 1.13], wspace=0.33)

    # Left column split into BOM bar chart (top) + 4-stage pipeline diagram (bottom)
    left_gs = outer[0].subgridspec(2, 1, height_ratios=[1.22, 1.02], hspace=0.40)
    ax_bom = fig.add_subplot(left_gs[0])
    ax_map = fig.add_subplot(left_gs[1])
    ax_par = fig.add_subplot(outer[1])

    # --- Panel (a) Top: RefHum-42 OEM BOM Subsystem Breakdown ---
    classes_by_id = {c["id"]: c for c in bom["component_classes"]}
    tot_bom = sim["architecture_summary"]["oem_total_bom_usd"]
    struct_bom = float(bom["non_wear_structural_bom_usd"])

    def grp_bom(ids: list[str]) -> float:
        return sum(classes_by_id[i]["quantity_per_robot"] * classes_by_id[i]["unit_bom_usd"] for i in ids)

    groups = [
        ("Body Actuators\n(C1+C2, 28 DoF)", grp_bom(["C1", "C2"]), NAVY),
        ("Avionics & Sensors\n(C6–C9, 21 FRUs)", grp_bom(["C6", "C7", "C8", "C9"]), SLATE),
        ("Structural Frame\n(Non-wear Chassis)", struct_bom, LIGHT_SLATE),
        ("Dexterous Hands\n(C3, 14 DoF, 2 FRUs)", grp_bom(["C3"]), STEEL),
        ("Battery & Harnesses\n(C4+C5, 7 FRUs)", grp_bom(["C4", "C5"]), AMBER),
    ]

    labels_g = [g[0] for g in groups][::-1]
    vals_g = [g[1] for g in groups][::-1]
    cols_g = [g[2] for g in groups][::-1]
    y_pos = np.arange(len(groups))

    bars = ax_bom.barh(y_pos, [v / 1000.0 for v in vals_g], height=0.64, color=cols_g, edgecolor="white", linewidth=0.6)
    style_axes(ax_bom, grid_axis="x")
    ax_bom.set_yticks(y_pos)
    ax_bom.set_yticklabels(labels_g, fontsize=6.6)
    ax_bom.set_xlabel("OEM Hardware BOM ($k / robot)", fontsize=7.5)
    ax_bom.set_xlim(0, 17.8)
    ax_bom.set_xticks([0, 4, 8, 12, 16])
    tot_dof = sim["architecture_summary"]["total_actuated_dof"]
    ax_bom.set_title(f"(a) RefHum-42 OEM BOM (${tot_bom/1000:.1f}k, {tot_dof} DoF)", loc="left", fontsize=8.3, pad=5)

    for bar, val in zip(bars, vals_g):
        pct = 100.0 * val / tot_bom
        ax_bom.text(
            bar.get_width() + 0.22,
            bar.get_y() + bar.get_height() / 2.0,
            f"${val/1000:.2f}k ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=6.5,
            color=CHARCOAL,
            fontweight="bold" if val >= 4900 else "normal",
            parse_math=False,
        )

    act_bom_k = grp_bom(["C1", "C2", "C3"]) / 1000.0
    act_share = sim["architecture_summary"]["actuator_bom_share_pct"]
    ax_bom.text(
        0.99, 0.05,
        f"C1–C3 = ${act_bom_k:.2f}k\n({act_share:.1f}% OEM BOM)",
        transform=ax_bom.transAxes,
        ha="right", va="bottom",
        fontsize=6.25, color=NAVY, fontweight="bold",
        parse_math=False,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PALE_NAVY, edgecolor=NAVY, linewidth=0.6),
    )

    # --- Panel (a) Bottom: 4-Stage Bottom-Up Techno-Commercial Pipeline ---
    ax_map.set_xlim(-0.02, 1.02)
    ax_map.set_ylim(0.0, 1.03)
    ax_map.axis("off")

    ax_map.text(
        0.50, 1.02,
        "4-Stage Techno-Commercial Service Pipeline",
        ha="center", va="top", fontsize=7.0, fontweight="bold", color=NAVY,
    )

    n_fru = sim["architecture_summary"]["total_tracked_fru_instances"]
    n_psa = sim["psa_epistemic"]["n_draws"]
    rows = [
        (f"RefHum-42 ({n_fru} FRUs)", "Weibull + Exp Physics"),
        ("6-Policy 2×2+2 Design", "MC + Renewal Validation"),
        ("Peak Spares + Paid FTE", "5-Yr NPV + Steady-State"),
        (f"LCOSv + {n_psa}× PSA", "LTCO & Labor Parity"),
    ]

    row_y = [0.71, 0.49, 0.27, 0.05]
    box_h = 0.175
    for idx, ((left_txt, right_txt), y0) in enumerate(zip(rows, row_y)):
        bg_l = PALE_NAVY if idx < 3 else "#DDEAF2"
        bg_r = PALE_TEAL if idx < 3 else "#D2EFEA"
        ec_l = STEEL if idx < 3 else NAVY
        ec_r = TEAL
        fw = "bold" if idx == 3 else "normal"

        box_l = FancyBboxPatch(
            (0.0, y0), 0.455, box_h,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            facecolor=bg_l, edgecolor=ec_l, linewidth=0.65,
        )
        box_r = FancyBboxPatch(
            (0.530, y0), 0.470, box_h,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            facecolor=bg_r, edgecolor=ec_r, linewidth=0.65,
        )
        ax_map.add_patch(box_l)
        ax_map.add_patch(box_r)
        ax_map.text(0.2275, y0 + box_h / 2.0, left_txt, ha="center", va="center", fontsize=5.85, color=CHARCOAL, fontweight=fw, parse_math=False)
        ax_map.text(0.765, y0 + box_h / 2.0, right_txt, ha="center", va="center", fontsize=5.85, color=CHARCOAL, fontweight=fw, parse_math=False)
        ax_map.annotate(
            "", xy=(0.522, y0 + box_h / 2.0), xytext=(0.463, y0 + box_h / 2.0),
            arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.9, mutation_scale=6.5),
        )

    # --- Panel (b): 5-Year Direct Service Cost Pareto (C1–C9) ---
    pm_cls = sorted(
        sim["baseline_policies"]["pm_cm"]["class_summary"],
        key=lambda x: x["direct_event_cost_per_op_hr"],
        reverse=True,
    )
    cbm_map = {c["id"]: c for c in sim["baseline_policies"]["cbm_depot"]["class_summary"]}

    short_names = {
        "C3": "C3 Hands",
        "C2": "C2 Linear",
        "C1": "C1 Rotary",
        "C4": "C4 Battery",
        "C5": "C5 Harness",
        "C9": "C9 Power",
        "C8": "C8 F/T&IMU",
        "C7": "C7 Cameras",
        "C6": "C6 Compute",
    }

    ids = [c["id"] for c in pm_cls]
    x_idx = np.arange(len(ids))
    pm_costs = [c["direct_event_cost_per_op_hr"] for c in pm_cls]
    pm_shares = [c["share_of_direct_event_cost_pct"] for c in pm_cls]
    cbm_costs = [cbm_map[cid]["direct_event_cost_per_op_hr"] for cid in ids]
    cum_pct = np.cumsum(pm_shares)

    def class_color(cid: str) -> str:
        if cid in ("C1", "C2", "C3"):
            return NAVY
        if cid in ("C4", "C5"):
            return AMBER
        return SLATE

    bar_colors = [class_color(cid) for cid in ids]

    # Subtle shaded zone behind top-3 wear-out mechanical classes
    ax_par.axvspan(-0.48, 2.48, color=PALE_NAVY, alpha=0.65, zorder=0)

    ax_par.bar(x_idx, pm_costs, width=0.60, color=bar_colors, edgecolor="white", linewidth=0.6, zorder=2)
    ax_par.scatter(
        x_idx, cbm_costs, s=26, marker="D", color=TEAL, edgecolor="white", linewidth=0.7,
        zorder=4, label="CBM+Depot",
    )
    for xi, yp, yc in zip(x_idx, pm_costs, cbm_costs):
        if yp - yc > 0.02:
            ax_par.plot([xi, xi], [yc, yp], color="white", linewidth=1.0, alpha=0.85, zorder=3)

    style_axes(ax_par, grid_axis="y", keep_right=True)
    ax_par.set_xticks(x_idx)
    ax_par.set_xticklabels([short_names[cid] for cid in ids], fontsize=6.6, rotation=32, ha="right", rotation_mode="anchor")
    ax_par.set_ylabel("Direct Event Cost ($/op-hr)", fontsize=7.9, color=CHARCOAL)
    ax_par.set_ylim(0, 0.64)
    ax_par.set_title("(b) 5-Yr Direct Service Cost Pareto (C1–C9)", loc="left", fontsize=8.3, pad=5)

    for i in range(3):
        ax_par.text(
            x_idx[i], pm_costs[i] + 0.013,
            f"{pm_shares[i]:.1f}%",
            ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=NAVY,
        )

    # Right axis: Cumulative % Pareto line
    ax_cum = ax_par.twinx()
    ax_cum.spines["top"].set_visible(False)
    ax_cum.spines["right"].set_color(CRIMSON)
    ax_cum.plot(
        x_idx, cum_pct, color=CRIMSON, marker="o", markersize=3.6, linewidth=1.55,
        zorder=5, label="Cumulative %",
    )
    ax_cum.set_ylabel("Cumulative Cost Share (%)", fontsize=7.9, color=CRIMSON)
    ax_cum.set_ylim(0, 134)
    ax_cum.set_yticks([0, 25, 50, 75, 100])
    ax_cum.tick_params(axis="y", colors=CRIMSON, labelsize=7.3)

    top3_cum = cum_pct[2]
    ax_cum.axhline(top3_cum, xmin=0.0, xmax=0.33, color=CRIMSON, linestyle=":", linewidth=0.9, alpha=0.8)
    ax_cum.annotate(
        f"C3+C2+C1 = {top3_cum:.1f}%\nof direct service cost",
        xy=(2.0, top3_cum),
        xytext=(3.55, 52.0),
        fontsize=6.7,
        fontweight="bold",
        color=CRIMSON,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PALE_CRIMSON, edgecolor=CRIMSON, linewidth=0.65),
        arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=0.9, connectionstyle="arc3,rad=-0.16"),
    )

    leg_handles = [
        mpatches.Patch(facecolor=NAVY, label="Mech. Wear (C1–C3)"),
        mpatches.Patch(facecolor=AMBER, label="Consum. (C4–C5)"),
        mpatches.Patch(facecolor=SLATE, label="Electr. (C6–C9)"),
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor=TEAL, markeredgecolor="white", markersize=5.0, label="CBM+Depot"),
        plt.Line2D([0], [0], color=CRIMSON, marker="o", markersize=3.6, lw=1.5, label="Cumul. %"),
    ]
    ax_par.legend(
        handles=leg_handles,
        loc="upper right",
        bbox_to_anchor=(0.995, 0.995),
        ncol=2,
        fontsize=6.05,
        handlelength=1.1,
        columnspacing=0.75,
        handletextpad=0.35,
        borderpad=0.26,
    )

    save_figure(fig, "fig1_architecture_bom_pareto")


# ===========================================================================
# FIGURE 2: 6-Policy Cost-Stack Decomposition & New-Fleet Wear-Out Ramp
# ===========================================================================
def make_fig2(sim: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.16, 3.65),
        gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.27},
    )

    # --- Panel (a): All 6 Policies Stacked LCOSv + 90% Aleatory PI + PSA Epistemic CI ---
    pol_keys = ["cm_only", "cm_depot", "pm_cm", "pm_depot", "cbm_only", "cbm_depot"]
    pol_labels = ["CM-\nOnly", "CM+\nDepot", "PM+\nCM", "PM+\nDepot", "CBM-\nOnly", "CBM+\nDepot"]
    x = np.arange(len(pol_keys))

    stack_keys = [
        ("parts", "Parts", NAVY),
        ("labor", "Labor", TEAL),
        ("downtime_penalty", "Downtime", CRIMSON),
        ("spares_carrying", "Spares Carry", AMBER),
        ("fixed_overhead", "Fixed O/H", SLATE),
    ]

    bottoms = np.zeros(len(pol_keys))
    for skey, slabel, scol in stack_keys:
        vals = np.array([sim["baseline_policies"][pk]["cost_stack_lcosv_usd_per_op_hr"][skey] for pk in pol_keys])
        ax_a.bar(x, vals, width=0.58, bottom=bottoms, color=scol, edgecolor="white", linewidth=0.45, label=slabel, zorder=2)
        bottoms += vals

    means = np.array([sim["baseline_policies"][pk]["summary_metrics"]["lcosv_mean_usd_per_op_hr"] for pk in pol_keys])
    p05s = np.array([sim["baseline_policies"][pk]["summary_metrics"]["lcosv_p05_usd_per_op_hr"] for pk in pol_keys])
    p95s = np.array([sim["baseline_policies"][pk]["summary_metrics"]["lcosv_p95_usd_per_op_hr"] for pk in pol_keys])

    # 90% aleatory fleet PI error bars (tight at N=1,000)
    ax_a.errorbar(
        x, means,
        yerr=[means - p05s, p95s - means],
        fmt="none", ecolor=CHARCOAL, elinewidth=1.0, capsize=2.5, capthick=0.85, zorder=4,
    )

    for xi, m, hi in zip(x, means, p95s):
        ax_a.text(
            xi, hi + 0.032, f"${m:.3f}",
            ha="center", va="bottom", fontsize=6.25, fontweight="bold",
            color=TEAL if xi == 5 else CHARCOAL,
            parse_math=False,
        )

    # PSA 90% Epistemic Credible Interval reference markers for CM-Only & CBM+Depot
    psa = sim["psa_epistemic"]
    psa_cm_lo, psa_cm_hi = psa["cm_only_lcosv"]["p05"], psa["cm_only_lcosv"]["p95"]
    psa_cbm_lo, psa_cbm_hi = psa["cbm_depot_lcosv"]["p05"], psa["cbm_depot_lcosv"]["p95"]

    # Draw crisp vertical epistemic range brackets cleanly outside outer bar edges
    for bx_ep, lo_ep, hi_ep, col_ep in [
        (-0.46, psa_cm_lo, psa_cm_hi, NAVY),
        (5.46, psa_cbm_lo, psa_cbm_hi, TEAL),
    ]:
        ax_a.plot([bx_ep, bx_ep], [lo_ep, hi_ep], color=col_ep, linestyle="--", linewidth=1.15, zorder=5)
        ax_a.plot([bx_ep - 0.075, bx_ep + 0.075], [lo_ep, lo_ep], color=col_ep, linewidth=1.15, zorder=5)
        ax_a.plot([bx_ep - 0.075, bx_ep + 0.075], [hi_ep, hi_ep], color=col_ep, linewidth=1.15, zorder=5)

    # True 2x2 factorial interaction callout + PSA epistemic CI summary
    f2x2 = sim["factorial_2x2_summary"]
    red_pct = 100.0 * (f2x2["cm_only_lcosv"] - f2x2["cbm_depot_lcosv"]) / f2x2["cm_only_lcosv"]
    inter_val = f2x2["interaction_usd_per_op_hr"]

    ax_a.annotate(
        f"-{red_pct:.1f}% vs. CM-Only\n2×2 Interaction: +${inter_val:.3f}/hr\n(at 50% CM core ret.)",
        xy=(5.0, p95s[5] + 0.16),
        xytext=(3.78, 2.28),
        ha="center", va="center",
        fontsize=6.1, fontweight="bold", color=NAVY,
        parse_math=False,
        bbox=dict(boxstyle="round,pad=0.23", facecolor=PALE_TEAL, edgecolor=TEAL, linewidth=0.7),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.95, connectionstyle="arc3,rad=-0.16"),
    )

    ax_a.text(
        0.075, 0.815,
        f"PSA 90% CI ({psa['n_draws']}×):\n"
        f"CM: [${psa_cm_lo:.2f}, ${psa_cm_hi:.2f}]\n"
        f"C+D: [${psa_cbm_lo:.2f}, ${psa_cbm_hi:.2f}]",
        transform=ax_a.transAxes,
        ha="left", va="top",
        fontsize=5.75, color=CHARCOAL,
        parse_math=False,
        bbox=dict(boxstyle="round,pad=0.21", facecolor=PALE_NAVY, edgecolor=STEEL, linewidth=0.6),
        zorder=6,
    )

    style_axes(ax_a, grid_axis="y")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(pol_labels, fontsize=6.7)
    ax_a.set_xlim(-0.68, 5.68)
    ax_a.set_ylabel("Levelized Cost of Service, LCOSv ($/op-hr)")
    ax_a.set_ylim(0, 3.10)
    ax_a.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax_a.set_title("(a) 6-Policy LCOSv Stack (90% Fleet PI & PSA CI)", loc="left", fontsize=8.2, pad=6)

    leg_handles_a = [
        mpatches.Patch(facecolor=NAVY, label="Parts"),
        mpatches.Patch(facecolor=TEAL, label="Labor"),
        mpatches.Patch(facecolor=CRIMSON, label="Downtime"),
        mpatches.Patch(facecolor=AMBER, label="Spares"),
        mpatches.Patch(facecolor=SLATE, label="Fixed O/H"),
        plt.Line2D([0], [0], color=NAVY, linestyle="--", lw=1.15, label="PSA 90% CI"),
    ]
    ax_a.legend(
        handles=leg_handles_a,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.995),
        ncol=3,
        fontsize=6.1,
        handlelength=1.1,
        columnspacing=0.65,
        handletextpad=0.32,
        borderpad=0.24,
    )

    # --- Panel (b): New-Fleet Wear-Out Ramp vs. Mature-Fleet Steady-State ---
    years = np.array([y["year"] for y in sim["baseline_policies"]["cm_only"]["yearly_profile"]])
    y_cm = np.array([y["cost_per_op_hr"] for y in sim["baseline_policies"]["cm_only"]["yearly_profile"]])
    y_pm = np.array([y["cost_per_op_hr"] for y in sim["baseline_policies"]["pm_cm"]["yearly_profile"]])
    y_cbm = np.array([y["cost_per_op_hr"] for y in sim["baseline_policies"]["cbm_depot"]["yearly_profile"]])

    ss_cm = sim["analytic_validation"]["cm_only"]["steady_state_cost_per_op_hr"]
    ss_cbm = sim["analytic_validation"]["cbm_depot"]["steady_state_cost_per_op_hr"]

    # Highlight steep Year 1 -> Year 2 wear-out ramp
    ax_b.axvspan(1.0, 2.0, color=PALE_AMBER, alpha=0.80, zorder=0)
    y12_ratio = y_cm[1] / y_cm[0]
    ax_b.text(
        1.50, 2.38, f"Yr 1→2 Ramp\n({y12_ratio:.1f}× CM-Only)",
        ha="center", va="top", fontsize=6.25, fontweight="bold", color="#9A5B0B",
    )

    # Shaded savings gap between CM-Only and CBM+Depot
    ax_b.fill_between(years, y_cbm, y_cm, color=PALE_TEAL, alpha=0.68, zorder=1)

    # Mature-Fleet Steady-State horizontal dashed asymptotes
    ax_b.axhline(ss_cm, color=CHARCOAL, linestyle=":", linewidth=1.15, zorder=2)
    ax_b.axhline(ss_cbm, color=TEAL, linestyle=":", linewidth=1.15, zorder=2)

    ax_b.text(
        2.72, ss_cm + 0.055,
        f"Mature Steady-State: ${ss_cm:.2f}/hr",
        ha="center", va="bottom", fontsize=6.05, fontweight="bold", color=CHARCOAL, parse_math=False,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.85),
    )
    ax_b.text(
        3.52, ss_cbm + 0.055,
        f"Steady-State: ${ss_cbm:.2f}",
        ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=TEAL, parse_math=False,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.88),
    )

    ax_b.plot(years, y_cm, color=CHARCOAL, linestyle="--", linewidth=1.6, marker="s", markersize=4.4, label="CM-Only", zorder=3)
    ax_b.plot(years, y_pm, color=CRIMSON, linestyle="-", linewidth=1.55, marker="o", markersize=4.2, label="PM+CM", zorder=4)
    ax_b.plot(years, y_cbm, color=TEAL, linestyle="-", linewidth=2.1, marker="D", markersize=4.6, label="CBM+Depot", zorder=5)

    ramp_cm = y_cm[-1] / y_cm[0]
    ramp_cbm = y_cbm[-1] / y_cbm[0]

    ax_b.text(
        0.92, y_cm[0] + 0.04, f"${y_cm[0]:.2f}",
        fontsize=6.4, color=CHARCOAL, ha="right", va="center", parse_math=False,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.15, alpha=0.82),
    )
    ax_b.text(1.08, y_cbm[0] - 0.07, f"${y_cbm[0]:.2f}", fontsize=6.5, color=TEAL, fontweight="bold", ha="left", va="top", parse_math=False)

    ax_b.text(
        5.09, y_cm[-1] + 0.12, f"${y_cm[-1]:.2f}\n({ramp_cm:.1f}× Y1)",
        fontsize=6.4, color=CHARCOAL, ha="left", va="center", fontweight="bold", parse_math=False,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.25, alpha=0.88),
    )
    ax_b.text(5.09, y_pm[-1] - 0.14, f"${y_pm[-1]:.2f}", fontsize=6.35, color=CRIMSON, ha="left", va="center", parse_math=False)
    ax_b.text(
        5.09, y_cbm[-1] - 0.06, f"${y_cbm[-1]:.2f}\n({ramp_cbm:.1f}× Y1)",
        fontsize=6.4, color=TEAL, ha="left", va="center", fontweight="bold", parse_math=False,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.25, alpha=0.90),
    )

    # Year-5 gap callout using consistent -% reduction sign
    y5_gap = y_cm[-1] - y_cbm[-1]
    y5_red_pct = 100.0 * y5_gap / y_cm[-1]
    ax_b.annotate(
        f"Yr-5 Gap: -${y5_gap:.2f}/hr\n(-{y5_red_pct:.1f}%)",
        xy=(4.85, 0.5 * (y_cm[-1] + y_cbm[-1])),
        xytext=(3.75, 0.94),
        ha="center", va="center",
        fontsize=6.3, fontweight="bold", color=NAVY,
        parse_math=False,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=TEAL, linewidth=0.65),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.9),
    )

    style_axes(ax_b, grid_axis="y")
    ax_b.set_xticks(years)
    ax_b.set_xticklabels([f"Yr {int(yr)}\n({int(yr)*5}k hr)" for yr in years], fontsize=6.8)
    ax_b.set_xlim(0.55, 5.85)
    ax_b.set_ylim(0.35, 3.08)
    ax_b.set_ylabel("Annual Service Cost ($/op-hr)")
    ax_b.set_title("(b) New-Fleet Wear-Out Ramp vs. Steady-State", loc="left", fontsize=8.2, pad=6)
    ax_b.legend(
        loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=3,
        fontsize=6.2, handlelength=1.35, columnspacing=0.75, handletextpad=0.32, borderpad=0.24,
    )

    save_figure(fig, "fig2_policy_cost_stack_and_ramp")


# ===========================================================================
# FIGURE 3: Analytical Renewal-Reward PM Flatness & Downtime Penalty Regimes
# ===========================================================================
def make_fig3(sim: dict, bom: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.16, 3.55),
        gridspec_kw={"width_ratios": [1.0, 1.18], "wspace": 0.27},
    )

    # Compute exact v2 C_CM/C_PM ratios dynamically from BOM
    p = bom["baseline_fleet_parameters"]
    wr = p["technician_effective_wrench_rate_usd_per_hr"]
    diag = p["unplanned_cm_diagnostic_overhead_hr"]
    mldt = p["mldt_hr"]
    pdt = p["unplanned_downtime_penalty_usd_per_hr"]
    coll = p["cm_collateral_damage_factor"]
    ratios = []
    for c in bom["component_classes"]:
        if c["pm_eligible"]:
            sp = c["unit_spare_usd"]
            c_cm = sp * coll + (c["cm_mttr_hr"] + diag) * wr + (c["cm_mttr_hr"] + diag + mldt) * pdt
            c_pm = sp + c["pm_labor_hr"] * wr
            ratios.append(c_cm / c_pm)
    r_min, r_max = min(ratios), max(ratios)
    fin_pm_sav = sim["finite_horizon_pm"]["no_depot"]["lcosv_saving_usd_per_op_hr"]

    # --- Panel (a): Normalized Renewal-Reward PM Curves ---
    curve_specs = [
        ("C2", "C2 Linear (β=2.5)", NAVY, "-"),
        ("C3", "C3 Hands (β=2.8)", CRIMSON, "--"),
        ("C4", "C4 Battery (β=3.5)", AMBER, "-."),
        ("C5", "C5 Harness (β=2.4)", TEAL, "-"),
    ]

    ax_a.axhline(1.0, color=CHARCOAL, linestyle=":", linewidth=1.0, zorder=1, label="CM-Only (1.00)")

    opt_label_pos = {
        "C5": (0.68, 0.906),
        "C2": (1.28, 0.942),
        "C4": (1.58, 0.962),
        "C3": (1.56, 1.022),
    }

    for cid, label, col, ls in curve_specs:
        c = sim["pm_renewal_curves"][cid]
        eta = c["eta_hr"]
        cm_rate = c["cm_only_rate_per_unit_hr"]
        t_norm = np.array(c["t_grid_hr"]) / eta
        g_norm = np.array(c["rate_grid_usd_per_unit_hr"]) / cm_rate

        ax_a.plot(t_norm, g_norm, color=col, linestyle=ls, linewidth=1.65, label=label, zorder=3)

        opt_x = c["opt_pm_hr"] / eta
        opt_y = c["opt_pm_rate_per_unit_hr"] / cm_rate
        red = c["cost_reduction_pct"]

        ax_a.scatter([opt_x], [opt_y], marker="*", s=68, color=col, edgecolor="white", linewidth=0.45, zorder=5)
        tx, ty = opt_label_pos[cid]
        ax_a.annotate(
            f"{cid}: -{red:.1f}%",
            xy=(opt_x, opt_y),
            xytext=(tx, ty),
            fontsize=6.5, fontweight="bold", color=col,
            ha="center", va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.85),
            zorder=6,
        )

    ax_a.text(
        0.975, 0.968,
        f"Low $C_{{\\mathrm{{CM}}}}/C_{{\\mathrm{{PM}}}}$ ({r_min:.2f}×–{r_max:.2f}×)\n"
        f"→ flat renewal valleys;\n"
        f"5-Yr finite PM saves ${fin_pm_sav:.4f}/hr",
        transform=ax_a.transAxes,
        ha="right", va="top",
        fontsize=6.25, color=CHARCOAL,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PALE_NAVY, edgecolor=STEEL, linewidth=0.65),
    )

    style_axes(ax_a, grid_axis="both")
    ax_a.set_xlim(0.45, 2.02)
    ax_a.set_ylim(0.888, 1.20)
    ax_a.set_xlabel("Normalized Replacement Age, $T_{\\mathrm{PM}} / \\eta$")
    ax_a.set_ylabel("Normalized Cost Rate, $g(T_{\\mathrm{PM}}) / g_{\\mathrm{CM}}$")
    ax_a.set_title("(a) Barlow–Hunter Renewal-Reward Curves", loc="left", fontsize=8.2, pad=6)
    ax_a.legend(loc="upper right", bbox_to_anchor=(0.98, 0.72), fontsize=6.3, handlelength=1.55, borderpad=0.26)

    # --- Panel (b): Downtime Penalty Regimes ($0, $25.16 Base, $45, $150, $500/hr) ---
    target_dts = [0.0, 25.16, 45.0, 150.0, 500.0]
    regimes = [r for r in sim["downtime_regimes"] if any(abs(r["downtime_penalty_usd_per_hr"] - dt) < 1e-6 for dt in target_dts)]

    cm_v = [r["cm_only_lcosv"] for r in regimes]
    pm_v = [r["pm_cm_lcosv"] for r in regimes]
    cbm_v = [r["cbm_depot_lcosv"] for r in regimes]
    cbm_sav = [r["cbm_savings_vs_cm_pct"] for r in regimes]
    pm_sav = [r["pm_savings_vs_cm_pct"] for r in regimes]

    regime_labels = [
        "$0/hr\nRedund.",
        "$25.16/hr\nLabor Base",
        "$45/hr\nHigh-Wage",
        "$150/hr\nHigh-Thru",
        "$500/hr\nLine-Stop",
    ]

    x = np.arange(len(regimes))
    w = 0.26

    # Subtle vertical highlight behind baseline $25.16/hr
    ax_b.axvspan(1 - 0.45, 1 + 0.45, color=PALE_NAVY, alpha=0.65, zorder=0)

    ax_b.bar(x - w, cm_v, width=w, color=SLATE, edgecolor="white", linewidth=0.5, label="CM-Only", zorder=2)
    ax_b.bar(x, pm_v, width=w, color=CRIMSON, edgecolor="white", linewidth=0.5, label="PM+CM", zorder=2)
    ax_b.bar(x + w, cbm_v, width=w, color=TEAL, edgecolor="white", linewidth=0.5, label="CBM+Depot", zorder=2)

    for i in range(len(regimes)):
        # CM-Only label above left bar
        ax_b.text(
            x[i] - w - 0.04, cm_v[i] + 0.08, f"${cm_v[i]:.2f}",
            ha="center", va="bottom", fontsize=5.65, color=CHARCOAL, parse_math=False,
        )
        # CBM+Depot dollar value shifted clear of red bar
        ax_b.text(
            x[i] + w + 0.075, cbm_v[i] + 0.08, f"${cbm_v[i]:.2f}",
            ha="center", va="bottom", fontsize=5.55, fontweight="bold", color=TEAL, parse_math=False,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.80),
        )
        # Consistent -% cost reduction pill cleanly above the group (compact so pills never crowd)
        top_group = max(cm_v[i], pm_v[i])
        pill_y = top_group + 0.56 if i < 4 else cm_v[i] + 0.52
        pill_txt = f"-{cbm_sav[i]:.1f}%" if i < 4 else f"C+D -{cbm_sav[i]:.1f}%"
        ax_b.text(
            x[i] + 0.02, pill_y,
            pill_txt,
            ha="center", va="bottom", fontsize=5.85, fontweight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.15", facecolor=PALE_TEAL, edgecolor=TEAL, linewidth=0.5),
            zorder=6,
        )

    # Highlight PM+CM flipping to cost reduction at $150/hr and $500/hr using consistent -% sign
    ax_b.annotate(
        f"PM+CM cost reduction:\n-{pm_sav[3]:.1f}% ($150) & -{pm_sav[4]:.1f}% ($500)",
        xy=(x[4], pm_v[4] + 0.08),
        xytext=(1.88, 5.15),
        ha="center", va="center",
        fontsize=6.2, fontweight="bold", color=CRIMSON,
        parse_math=False,
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PALE_CRIMSON, edgecolor=CRIMSON, linewidth=0.65),
        arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=0.95, connectionstyle="arc3,rad=-0.08"),
        zorder=7,
    )
    # Secondary arrow routed cleanly to the LEFT of the $150/hr teal pill
    ax_b.annotate(
        "",
        xy=(x[3] - 0.02, pm_v[3] + 0.08),
        xytext=(1.95, 4.70),
        arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=0.85, alpha=0.85, connectionstyle="arc3,rad=0.22"),
        zorder=5,
    )

    style_axes(ax_b, grid_axis="y")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(regime_labels, fontsize=6.45)
    ax_b.set_ylabel("Fleet LCOSv ($/op-hr)")
    ax_b.set_xlim(-0.56, 4.62)
    ax_b.set_ylim(0, 6.85)
    ax_b.set_yticks([0, 1, 2, 3, 4, 5, 6])
    ax_b.set_title("(b) Unplanned Downtime Penalty Regimes", loc="left", fontsize=8.2, pad=6)
    ax_b.legend(loc="upper left", fontsize=6.5, borderpad=0.28)

    save_figure(fig, "fig3_pm_renewal_and_downtime_regimes")


# ===========================================================================
# FIGURE 4: CBM+Depot One-Way Tornado & Actuator/Hand L10 Reliability Frontier
# ===========================================================================
def make_fig4(sim: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.16, 3.60),
        gridspec_kw={"width_ratios": [1.20, 1.0], "wspace": 0.27},
    )

    # --- Panel (a): CBM+Depot One-Way Sensitivity Tornado ---
    base = sim["analytic_validation"]["cbm_depot"]["lcosv"]
    rows = sorted(sim["tornado_sensitivity_cbm_depot"], key=lambda r: r["swing_usd_per_op_hr"], reverse=False)

    short_param = {
        "Spares Markup (1.3x vs 2.5x BOM)": "Spares Markup (1.3×–2.5×)",
        "Actuator & Hand L10 (+/-25%)": "Actuator & Hand $L_{10}$ (±25%)",
        "Unplanned Downtime Penalty ($0 vs $150/hr)": r"Downtime (\$0–\$150/hr)",
        "Depot Recovery delta_ref (0% vs 60%)": r"Depot Recovery $\delta_{\mathrm{ref}}$ (0–60%)",
        "CBM Trigger alpha_trig (0.65 vs 0.95)": r"CBM Trigger $\alpha_{\mathrm{trig}}$ (0.65–0.95)",
        "CBM Detection p_det (0.50 vs 0.90)": r"CBM Detection $p_{\mathrm{det}}$ (0.50–0.90)",
        "MLDT Response Delay (0 vs 8 hr)": "MLDT Delay (0–8 hr)",
        "Paid Labor Rate (+/-25%)": "Paid Labor Rate (±25%)",
    }

    y = np.arange(len(rows))
    for i, r in enumerate(rows):
        lo_val = r["min_lcosv"]
        hi_val = r["max_lcosv"]

        if r["low_param_lcosv"] < r["high_param_lcosv"]:
            fav_tag, adv_tag = r["low_tag"], r["high_tag"]
        else:
            fav_tag, adv_tag = r["high_tag"], r["low_tag"]

        # Favorable shift (left of baseline)
        if base - lo_val > 1e-4:
            ax_a.barh(
                i, base - lo_val, left=lo_val, height=0.60,
                color=TEAL, edgecolor="white", linewidth=0.45,
                label="Favorable Shift" if i == len(rows) - 2 else None, zorder=2,
            )
        # Adverse shift (right of baseline)
        if hi_val - base > 1e-4:
            ax_a.barh(
                i, hi_val - base, left=base, height=0.60,
                color=CRIMSON, edgecolor="white", linewidth=0.45,
                label="Adverse Shift" if i == len(rows) - 1 else None, zorder=2,
            )

        # Clean left & right tags (parse_math=False prevents '$' mathtext issues)
        ax_a.text(
            lo_val - 0.028, i, fav_tag,
            ha="right", va="center", fontsize=5.85,
            color=SLATE if abs(base - lo_val) <= 1e-4 else NAVY,
            parse_math=False,
        )

        ax_a.text(
            hi_val + 0.028, i,
            f"{adv_tag} (Δ${r['swing_usd_per_op_hr']:.2f})",
            ha="left", va="center", fontsize=5.85,
            color=CRIMSON if r["swing_usd_per_op_hr"] >= 0.30 else SLATE,
            parse_math=False,
        )

    ax_a.axvline(base, color=CHARCOAL, linestyle="--", linewidth=1.0, zorder=4)
    ax_a.text(
        base, len(rows) - 0.34,
        f"Base: ${base:.3f}",
        ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=CHARCOAL, parse_math=False,
    )

    style_axes(ax_a, grid_axis="x")
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([short_param[r["parameter"]] for r in rows], fontsize=6.55)
    ax_a.set_xlim(0.70, 2.98)
    ax_a.set_xticks([1.0, 1.5, 2.0, 2.5])
    ax_a.set_ylim(-0.6, len(rows) + 0.25)
    ax_a.set_xlabel("CBM+Depot Fleet LCOSv ($/op-hr)")
    ax_a.set_title("(a) CBM+Depot One-Way Tornado Sensitivity", loc="left", fontsize=8.2, pad=6)
    ax_a.legend(loc="lower right", fontsize=6.3, borderpad=0.26)

    # --- Panel (b): Actuator/Hand L10 Reliability Frontier + PSA Saving Band ---
    rf = sim["reliability_frontier"]
    mult = np.array([r["actuator_l10_multiplier"] for r in rf])
    cm_r = np.array([r["cm_only_lcosv"] for r in rf])
    pm_r = np.array([r["pm_cm_lcosv"] for r in rf])
    cbm_r = np.array([r["cbm_depot_lcosv"] for r in rf])

    ax_b.axhspan(0.55, 1.00, color=PALE_TEAL, alpha=0.82, zorder=0)
    ax_b.axhline(1.00, color=TEAL, linestyle="--", linewidth=1.0, zorder=1)
    ax_b.text(3.02, 0.60, "Sub-$1.00/op-hr Target Zone", ha="right", va="bottom", fontsize=6.4, fontweight="bold", color=TEAL, parse_math=False)

    ax_b.axvline(1.0, color=SLATE, linestyle=":", linewidth=1.0, zorder=1)
    ax_b.text(1.04, 3.74, "1.0× Baseline", ha="left", va="top", fontsize=6.3, color=SLATE)

    ax_b.plot(mult, cm_r, color=CHARCOAL, linestyle="--", linewidth=1.5, marker="s", markersize=4.2, label="CM-Only", zorder=3)
    ax_b.plot(mult, pm_r, color=CRIMSON, linestyle="-", linewidth=1.5, marker="o", markersize=4.0, alpha=0.88, label="PM+CM", zorder=4)
    ax_b.plot(mult, cbm_r, color=TEAL, linestyle="-", linewidth=2.1, marker="D", markersize=4.6, label="CBM+Depot", zorder=5)

    # 0.5x cliff annotations cleanly clear of lines
    ax_b.text(0.57, pm_r[0] + 0.05, f"${pm_r[0]:.2f}", fontsize=6.5, fontweight="bold", color=CRIMSON, ha="left", va="bottom", parse_math=False)
    ax_b.text(0.50, cbm_r[0] + 0.13, f"${cbm_r[0]:.2f}", fontsize=6.4, fontweight="bold", color=TEAL, ha="center", va="bottom", parse_math=False)

    # Sub-$1.00 crossings from exact v2 data (CBM+Depot < $1 at 2.0x; CM/PM < $1 at 2.5x)
    idx_20 = list(mult).index(2.0)
    idx_25 = list(mult).index(2.5)
    ax_b.annotate(
        f"CBM+Depot < $1\nby 2.0× (${cbm_r[idx_20]:.2f})",
        xy=(2.0, cbm_r[idx_20]),
        xytext=(1.76, 2.08),
        ha="center", va="center",
        fontsize=6.15, fontweight="bold", color=TEAL,
        parse_math=False,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=TEAL, linewidth=0.65),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.9, connectionstyle="arc3,rad=0.14"),
    )
    ax_b.annotate(
        f"CM/PM < $1\nby 2.5× (${pm_r[idx_25]:.2f})",
        xy=(2.5, pm_r[idx_25]),
        xytext=(2.52, 1.66),
        ha="center", va="center",
        fontsize=6.2, fontweight="bold", color=CRIMSON,
        parse_math=False,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=CRIMSON, linewidth=0.65),
        arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=0.9, connectionstyle="arc3,rad=-0.10"),
    )

    # PSA 90% Epistemic Saving Band callout (consistent -% reduction sign)
    sav_p05 = sim["psa_epistemic"]["cbm_depot_saving_pct"]["p05"]
    sav_p95 = sim["psa_epistemic"]["cbm_depot_saving_pct"]["p95"]
    ax_b.text(
        0.975, 0.72,
        f"{sim['psa_epistemic']['n_draws']:,}× PSA 90% Saving Band:\n-{sav_p05:.1f}% to -{sav_p95:.1f}% (C+D vs CM)",
        transform=ax_b.transAxes,
        ha="right", va="top",
        fontsize=6.05, fontweight="bold", color=NAVY,
        parse_math=False,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PALE_NAVY, edgecolor=NAVY, linewidth=0.6),
    )

    style_axes(ax_b, grid_axis="both")
    ax_b.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax_b.set_xticklabels(["0.5×", "1.0×", "1.5×", "2.0×", "2.5×", "3.0×"], fontsize=7.0)
    ax_b.set_xlim(0.35, 3.12)
    ax_b.set_ylim(0.55, 3.88)
    ax_b.set_xlabel("Actuator & Hand (C1–C3) $L_{10}$ Life Multiplier")
    ax_b.set_ylabel("Fleet LCOSv ($/op-hr)")
    ax_b.set_title("(b) Actuator/Hand $L_{10}$ Reliability Frontier", loc="left", fontsize=8.2, pad=6)
    ax_b.legend(loc="upper right", fontsize=6.4, borderpad=0.28)

    save_figure(fig, "fig4_tornado_and_reliability_frontier")


# ===========================================================================
# FIGURE 5: Fleet Scale Economies (Integer Staffing + Spares) & MLDT Sweep
# ===========================================================================
def make_fig5(sim: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.16, 3.65),
        gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.42},
    )

    # --- Panel (a): Fleet Scale Economies (N = 50 to 10,000, log10 axis) ---
    fs = sim["fleet_scale_economies"]
    ns = [r["fleet_size"] for r in fs]
    x = np.log10(np.array(ns, dtype=float))
    spares_cap = [r["spares_capital_per_robot_usd"] for r in fs]
    pm_int = [r["pm_cm_onsite_int_lcosv"] for r in fs]
    pm_rov = [r["pm_cm_roving_lcosv"] for r in fs]
    cbm_int = [r["cbm_depot_onsite_int_lcosv"] for r in fs]
    cbm_rov = [r["cbm_depot_roving_lcosv"] for r in fs]
    pm_ftes = [r["pm_cm_int_fte"] for r in fs]
    n50_labor = fs[0]["pm_cm_onsite_labor_lcosv"]

    def fmt_n(n: int) -> str:
        if n >= 1000:
            val = n / 1000.0
            return f"{int(val)}k" if val.is_integer() else f"{val:.1f}k"
        return str(n)

    # Subtle highlight at N=50-100 small-fleet staffing penalty zone
    ax_a.axvspan(np.log10(50.0) - 0.16, np.log10(100.0) + 0.14, color=PALE_CRIMSON, alpha=0.65, zorder=0)

    bar_cols = [NAVY if n == 1000 else STEEL for n in ns]
    ax_a.bar(x, spares_cap, width=0.175, color=bar_cols, alpha=0.86, edgecolor="white", linewidth=0.5, zorder=2)

    # Direct spares values on selected bars to avoid crowding
    for idx_b, (xi, sc) in enumerate(zip(x, spares_cap)):
        if idx_b in (0, 2, 4, 7):
            ax_a.text(
                xi, sc + 26, f"${sc:,.0f}",
                ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=NAVY, parse_math=False,
                zorder=5,
            )

    style_axes(ax_a, grid_axis="y", keep_right=True)
    ax_a.set_xticks(x)
    # Include integer 2-shift FTE count right below each N tick!
    ax_a.set_xticklabels([f"{fmt_n(n)}\n({fte})" for n, fte in zip(ns, pm_ftes)], fontsize=6.15)
    ax_a.set_xlim(np.log10(50.0) - 0.20, np.log10(10000.0) + 0.22)
    ax_a.set_xlabel("Fleet Size $N$ (On-Site Integer FTEs in Parentheses)")
    ax_a.set_ylabel("Peak Pooled Spares ($/robot)", color=NAVY)
    ax_a.tick_params(axis="y", colors=NAVY)
    ax_a.set_ylim(0, 2650)
    ax_a.set_yticks([0, 300, 600, 900, 1200])
    ax_a.set_title("(a) Fleet Scale: Integer Staffing & Spares Pooling", loc="left", fontsize=8.1, pad=6)

    # Secondary axis for LCOSv curves positioned cleanly in upper half above bars
    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_color(CRIMSON)

    l_pm_int, = ax_a2.plot(x, pm_int, color=CRIMSON, linestyle="-", linewidth=1.7, marker="o", markersize=3.8, label="PM+CM On-Site Int.", zorder=4)
    l_pm_rov, = ax_a2.plot(x, pm_rov, color=CRIMSON, linestyle="--", linewidth=1.3, marker="o", markersize=3.0, markerfacecolor="white", label="PM+CM Roving", zorder=3)
    l_cbm_int, = ax_a2.plot(x, cbm_int, color=TEAL, linestyle="-", linewidth=1.7, marker="D", markersize=3.7, label="C+D On-Site Int.", zorder=5)
    l_cbm_rov, = ax_a2.plot(x, cbm_rov, color=TEAL, linestyle="--", linewidth=1.3, marker="D", markersize=3.0, markerfacecolor="white", label="C+D Roving", zorder=4)

    ax_a2.set_ylabel("Fleet LCOSv ($/op-hr)", color=CRIMSON)
    ax_a2.tick_params(axis="y", colors=CRIMSON, labelsize=7.1)
    ax_a2.set_ylim(0.0, 3.25)
    ax_a2.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0])

    # Small-fleet integer staffing penalty callout
    ax_a2.annotate(
        f"N=50 min {sim['fleet_scale_economies'][0]['pm_cm_int_fte']} FTE:\n${pm_int[0]:.2f} vs ${pm_rov[0]:.2f}/hr\n(Labor=${n50_labor:.2f}/hr)",
        xy=(x[0], pm_int[0]),
        xytext=(np.log10(480.0), 2.55),
        ha="center", va="center",
        fontsize=5.85, fontweight="bold", color=CRIMSON,
        parse_math=False,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=PALE_CRIMSON, edgecolor=CRIMSON, linewidth=0.6),
        arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=0.85, connectionstyle="arc3,rad=0.14"),
    )

    # Spares reduction pill cleanly positioned in open right-middle channel
    sp_drop = 100.0 * (spares_cap[0] - spares_cap[-1]) / spares_cap[0]
    ax_a.text(
        0.975, 0.325,
        f"Spares -{sp_drop:.1f}%\n(${spares_cap[0]:,.0f}→${spares_cap[-1]:,.0f})",
        transform=ax_a.transAxes,
        ha="right", va="center",
        fontsize=5.6, fontweight="bold", color=NAVY,
        parse_math=False,
        bbox=dict(boxstyle="round,pad=0.17", facecolor=PALE_NAVY, edgecolor=NAVY, linewidth=0.55),
        zorder=6,
    )

    handles_a = [
        mpatches.Patch(facecolor=STEEL, alpha=0.86, label="Spares $/bot"),
        l_pm_int, l_pm_rov, l_cbm_int, l_cbm_rov,
    ]
    ax_a.legend(
        handles=handles_a,
        loc="upper right",
        bbox_to_anchor=(0.995, 0.995),
        ncol=2,
        fontsize=5.55,
        handlelength=1.2,
        columnspacing=0.55,
        handletextpad=0.28,
        borderpad=0.22,
    )

    # --- Panel (b): MLDT Response Delay (0-16 hr) Impact on Availability & LCOSv ---
    ms = sim["mldt_sweep"]
    mldt_x = np.array([r["mldt_hr"] for r in ms], dtype=float)
    cm_av = np.array([r["cm_only_avail_pct"] for r in ms])
    cbm_av = np.array([r["cbm_depot_avail_pct"] for r in ms])
    cm_lc = np.array([r["cm_only_lcosv"] for r in ms])
    cbm_lc = np.array([r["cbm_depot_lcosv"] for r in ms])
    sav_pct = np.array([r["cbm_depot_saving_pct"] for r in ms])

    # Baseline MLDT = 2 hr reference line (label placed in open middle-upper white space)
    ax_b.axvline(2.0, color=SLATE, linestyle=":", linewidth=1.0, zorder=1)
    ax_b.text(
        2.30, 97.65, "2 hr\nBase",
        ha="left", va="center", fontsize=5.85, color=SLATE, fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.25, alpha=0.85),
    )

    # UPPER ZONE: Availability (%) on left axis
    ax_b.fill_between(mldt_x, cm_av, cbm_av, color=PALE_NAVY, alpha=0.55, zorder=1)
    la1, = ax_b.plot(mldt_x, cbm_av, color=TEAL, linestyle="-", linewidth=1.9, marker="D", markersize=4.2, label="Avail: CBM+Dep", zorder=4)
    la2, = ax_b.plot(mldt_x, cm_av, color=NAVY, linestyle="-", linewidth=1.65, marker="s", markersize=4.1, label="Avail: CM-Only", zorder=3)

    # Endpoint labels for Availability (clear of 2 hr dotted line)
    ax_b.text(0.0, cbm_av[0] + 0.18, f"{cbm_av[0]:.1f}%", fontsize=5.95, fontweight="bold", color=TEAL, ha="left", va="bottom")
    ax_b.text(
        -0.55, cm_av[0] - 0.30, f"{cm_av[0]:.1f}%",
        fontsize=5.95, fontweight="bold", color=NAVY, ha="left", va="top",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.85),
    )
    ax_b.text(16.1, cbm_av[-1] + 0.18, f"{cbm_av[-1]:.1f}%", fontsize=6.05, fontweight="bold", color=TEAL, ha="right", va="bottom")
    ax_b.text(16.1, cm_av[-1] - 0.22, f"{cm_av[-1]:.1f}%", fontsize=6.05, fontweight="bold", color=NAVY, ha="right", va="top")

    style_axes(ax_b, grid_axis="y", keep_right=True)
    ax_b.set_xticks([0, 2, 4, 8, 12, 16])
    ax_b.set_xlim(-0.85, 16.85)
    ax_b.set_ylim(91.4, 101.4)
    ax_b.set_yticks([96, 97, 98, 99, 100])
    ax_b.set_xlabel("Mean Logistics & Response Delay, MLDT (hr)")
    ax_b.set_ylabel("Fleet Availability (%)", color=NAVY)
    ax_b.tick_params(axis="y", colors=NAVY)
    ax_b.set_title("(b) MLDT Impact on Availability & LCOSv", loc="left", fontsize=8.1, pad=6)

    # LOWER ZONE: LCOSv ($/op-hr) on right axis
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_color(CRIMSON)

    ax_b2.fill_between(mldt_x, cbm_lc, cm_lc, color=PALE_TEAL, alpha=0.65, zorder=1)
    lc1, = ax_b2.plot(mldt_x, cm_lc, color=CRIMSON, linestyle="--", linewidth=1.65, marker="o", markersize=4.0, label="LCOSv: CM-Only", zorder=4)
    lc2, = ax_b2.plot(mldt_x, cbm_lc, color=TEAL, linestyle="--", linewidth=1.85, marker="D", markersize=3.8, markerfacecolor="white", label="LCOSv: CBM+Dep", zorder=5)

    ax_b2.set_ylabel("Fleet LCOSv ($/op-hr)", color=CRIMSON)
    ax_b2.tick_params(axis="y", colors=CRIMSON, labelsize=7.1)
    ax_b2.set_ylim(0.85, 5.15)
    ax_b2.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0])

    # Direct LCOSv endpoint labels (white halo clear of dotted line)
    ax_b2.text(
        -0.45, cm_lc[0] + 0.14, f"${cm_lc[0]:.2f}",
        fontsize=5.85, fontweight="bold", color=CRIMSON, ha="left", va="bottom", parse_math=False,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.88),
    )
    ax_b2.text(
        -0.45, cbm_lc[0] - 0.12, f"${cbm_lc[0]:.2f}",
        fontsize=5.85, fontweight="bold", color=TEAL, ha="left", va="top", parse_math=False,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.88),
    )
    ax_b2.text(16.0, cm_lc[-1] + 0.10, f"${cm_lc[-1]:.2f}", fontsize=6.05, fontweight="bold", color=CRIMSON, ha="right", va="bottom", parse_math=False)
    ax_b2.text(16.0, cbm_lc[-1] - 0.11, f"${cbm_lc[-1]:.2f}", fontsize=6.05, fontweight="bold", color=TEAL, ha="right", va="top", parse_math=False)

    # Consistent -% cost reduction pill cleanly clear of 2 hr Base and 96.6% label
    ax_b2.annotate(
        f"C+D Cost Reduction:\n-{sav_pct[0]:.1f}% (0h) → -{sav_pct[-1]:.1f}% (16h)",
        xy=(12.4, 0.5 * (np.interp(12.4, mldt_x, cm_lc) + np.interp(12.4, mldt_x, cbm_lc))),
        xytext=(7.8, 2.74),
        ha="center", va="center",
        fontsize=5.8, fontweight="bold", color=NAVY,
        parse_math=False,
        bbox=dict(boxstyle="round,pad=0.19", facecolor="white", edgecolor=TEAL, linewidth=0.65),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.85),
    )

    ax_b.legend(
        handles=[la1, la2, lc1, lc2],
        loc="upper center",
        bbox_to_anchor=(0.50, 0.995),
        ncol=2,
        fontsize=5.7,
        handlelength=1.35,
        columnspacing=0.65,
        handletextpad=0.30,
        borderpad=0.22,
    )

    save_figure(fig, "fig5_fleet_scale_and_battery_ablation")


# ===========================================================================
# FIGURE 6: Full LTCO Bridge Across CapEx Tiers & Human-Labor Parity
# ===========================================================================
def make_fig6(sim: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.16, 3.60),
        gridspec_kw={"width_ratios": [1.08, 1.05], "wspace": 0.28},
    )

    # --- Panel (a): Grouped Stacked LTCO Bridge ---
    tiers = ["capex_30k", "capex_50k", "capex_75k"]
    tier_titles = ["$30k CapEx", "$50k CapEx", "$75k CapEx"]
    policies = ["pm_cm", "cbm_depot"]

    positions = []
    sub_labels = []
    capex_v, serv_v, sw_v, en_v, tot_v, share_v = [], [], [], [], [], []

    group_centers = [0.0, 1.32, 2.64]
    bar_w = 0.42
    offsets = [-0.225, 0.225]

    for g_idx, tk in enumerate(tiers):
        for p_idx, pk in enumerate(policies):
            d = sim["tco_bridge"][pk][tk]
            positions.append(group_centers[g_idx] + offsets[p_idx])
            sub_labels.append("PM" if pk == "pm_cm" else "C+D")
            capex_v.append(d["capex_usd_per_op_hr"])
            serv_v.append(d["service_lcosv_usd_per_op_hr"])
            sw_v.append(d["software_usd_per_op_hr"])
            en_v.append(d["energy_usd_per_op_hr"])
            tot_v.append(d["total_ltco_usd_per_op_hr"])
            share_v.append(d["service_share_of_ltco_pct"])

    pos = np.array(positions)
    capex_v = np.array(capex_v)
    serv_v = np.array(serv_v)
    sw_v = np.array(sw_v)
    en_v = np.array(en_v)
    tot_v = np.array(tot_v)

    ax_a.bar(pos, capex_v, width=bar_w, color=NAVY, edgecolor="white", linewidth=0.5, label="Hardware CapEx", zorder=2)
    ax_a.bar(pos, serv_v, width=bar_w, bottom=capex_v, color=CRIMSON, edgecolor="white", linewidth=0.5, label="Service (LCOSv)", zorder=2)
    ax_a.bar(pos, sw_v, width=bar_w, bottom=capex_v + serv_v, color=AMBER, edgecolor="white", linewidth=0.5, label="Fleet Software", zorder=2)
    ax_a.bar(pos, en_v, width=bar_w, bottom=capex_v + serv_v + sw_v, color=TEAL, edgecolor="white", linewidth=0.5, label="Electricity", zorder=2)

    for i in range(len(pos)):
        ax_a.text(pos[i], tot_v[i] + 0.09, f"${tot_v[i]:.2f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=CHARCOAL, parse_math=False)
        ax_a.text(
            pos[i], capex_v[i] + serv_v[i] / 2.0,
            f"{share_v[i]:.1f}%",
            ha="center", va="center", fontsize=6.0, fontweight="bold", color="white",
        )

    for gc, tt in zip(group_centers, tier_titles):
        ax_a.text(gc, -0.82, tt, ha="center", va="top", fontsize=7.2, fontweight="bold", color=NAVY, parse_math=False)

    # CapEx-Compression Inversion callout cleanly above $30k bars (arrow routed well clear of $3.89)
    ax_a.annotate(
        f"CapEx Inversion ($30k):\nServ. ${serv_v[0]:.2f} > CapEx ${capex_v[0]:.2f}",
        xy=(pos[0] - 0.21, capex_v[0] + serv_v[0] * 0.55),
        xytext=(0.20, 5.75),
        ha="center", va="center",
        fontsize=5.85, fontweight="bold", color=CRIMSON,
        parse_math=False,
        bbox=dict(boxstyle="round,pad=0.21", facecolor=PALE_CRIMSON, edgecolor=CRIMSON, linewidth=0.65),
        arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=0.95, connectionstyle="arc3,rad=0.45"),
    )

    # Dynamic 2-line compact note box sitting strictly inside axes and cleanly above $6.17
    ur_map = {r["regime"]: r for r in sim["utilization_regimes"]}
    ltco_10yr = ur_map["Single-Shift 10-Yr (25k hr, Eq. Life)"]["pm_cm_ltco"]
    ltco_5yr = ur_map["Two-Shift 5-Yr Baseline (25k hr)"]["pm_cm_ltco"]
    bat_float_delta = (
        sim["tco_bridge_with_battery_float_50k"]["pm_cm"]["total_ltco_usd_per_op_hr"]
        - sim["tco_bridge"]["pm_cm"]["capex_50k"]["total_ltco_usd_per_op_hr"]
    )
    ax_a.text(
        0.50, 0.872,
        f"Eq. 25k hr: 10-Yr 1-Shift ${ltco_10yr:.2f} vs 2-Shift ${ltco_5yr:.2f}\n"
        f"+$1k Battery Float/Dock: +${bat_float_delta:.2f}/op-hr",
        transform=ax_a.transAxes,
        ha="center", va="top",
        fontsize=5.45, color=NAVY, fontweight="bold",
        parse_math=False,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=PALE_NAVY, edgecolor=STEEL, linewidth=0.55),
    )

    style_axes(ax_a, grid_axis="y")
    ax_a.set_xticks(pos)
    ax_a.set_xticklabels(sub_labels, fontsize=6.8)
    ax_a.set_xlim(-0.56, 3.20)
    ax_a.set_ylim(0, 9.25)
    ax_a.set_yticks([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    ax_a.set_ylabel("Levelized Total Cost of Ownership ($/op-hr)")
    ax_a.set_title("(a) Full LTCO Bridge (PM vs. C+D)", loc="left", fontsize=8.2, pad=6)
    ax_a.legend(
        loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=2,
        fontsize=6.0, handlelength=1.05, columnspacing=0.65, borderpad=0.22,
    )

    # --- Panel (b): Effective Human-Equivalent Cost vs. May 2025 BLS SOC 53-7062 ---
    human_hr = sim["tco_bridge"]["pm_cm"]["capex_50k"]["human_fully_burdened_usd_per_hr"]

    rho_grid = np.linspace(0.11, 1.02, 220)
    curves_b = [
        ("pm_cm", "capex_75k", "$75k PM+CM", SLATE, "--", "s"),
        ("pm_cm", "capex_50k", "$50k PM+CM", CRIMSON, "-", "o"),
        ("cbm_depot", "capex_50k", "$50k CBM+Dep", TEAL, "-", "D"),
        ("cbm_depot", "capex_30k", "$30k CBM+Dep", NAVY, "-.", "^"),
    ]

    ax_b.axhspan(0, human_hr, color=PALE_TEAL, alpha=0.52, zorder=0)
    ax_b.axhline(human_hr, color=CRIMSON, linestyle="--", linewidth=1.25, zorder=2)
    ax_b.text(
        1.04, human_hr + 0.65,
        f"May 2025 BLS SOC 53-7062: ${human_hr:.2f}/hr",
        ha="right", va="bottom", fontsize=6.05, fontweight="bold", color=CRIMSON, parse_math=False,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.45, alpha=0.88),
        zorder=7,
    )

    key_rhos = [("0.50x", 0.50), ("0.75x", 0.75), ("1.00x", 1.00)]
    for pk, tk, lbl, col, ls, mk in curves_b:
        d = sim["tco_bridge"][pk][tk]
        ltco = d["total_ltco_usd_per_op_hr"]
        be = d["breakeven_productivity_ratio"]
        mask = (ltco / rho_grid) <= 30.8
        ax_b.plot(rho_grid[mask], ltco / rho_grid[mask], color=col, linestyle=ls, linewidth=1.65 if "50k" in tk else 1.35, label=lbl, zorder=3)

        pts_x = [r for _, r in key_rhos]
        pts_y = [d["effective_cost_at_prod_ratio"][k] for k, _ in key_rhos]
        ax_b.scatter(pts_x, pts_y, marker=mk, s=24, color=col, edgecolor="white", linewidth=0.5, zorder=5)
        ax_b.scatter([be], [human_hr], marker="*", s=54, color=col, edgecolor="white", linewidth=0.4, zorder=6)

    d50_pm = sim["tco_bridge"]["pm_cm"]["capex_50k"]
    d50_cbm = sim["tco_bridge"]["cbm_depot"]["capex_50k"]

    # Breakeven callout cleanly positioned with white backing (well clear of legend & curves)
    be_lo = d50_cbm["breakeven_productivity_ratio"]
    be_hi = d50_pm["breakeven_productivity_ratio"]
    ax_b.annotate(
        f"Breakeven ($50k):\n{be_lo:.3f}×–{be_hi:.3f}×",
        xy=(0.5 * (be_lo + be_hi), human_hr - 0.1),
        xytext=(0.24, 18.2),
        ha="left", va="center",
        fontsize=6.1, fontweight="bold", color=NAVY,
        parse_math=False,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=NAVY, linewidth=0.65),
        arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.85),
    )

    # $50k at 0.50x callout cleanly in lower-right open space
    eff_pm_50 = d50_pm["effective_cost_at_prod_ratio"]["0.50x"]
    eff_cbm_50 = d50_cbm["effective_cost_at_prod_ratio"]["0.50x"]
    margin_50 = human_hr / eff_pm_50
    ax_b.annotate(
        f"$50k at 0.50×:\n${eff_pm_50:.2f} (PM) / ${eff_cbm_50:.2f} (C+D)",
        xy=(0.50, eff_pm_50),
        xytext=(0.55, 13.8),
        ha="left", va="center",
        fontsize=6.05, color=CHARCOAL, fontweight="bold",
        parse_math=False,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=SLATE, linewidth=0.6),
        arrowprops=dict(arrowstyle="-|>", color=CHARCOAL, lw=0.85),
    )

    ax_b.text(
        1.03, 0.85,
        f"Economic Surplus (>{math.floor(margin_50 * 10) / 10:.1f}× margin at 0.50×)",
        ha="right", va="bottom", fontsize=6.1, color=TEAL, fontweight="bold",
    )

    style_axes(ax_b, grid_axis="both")
    ax_b.set_xlim(0.08, 1.06)
    ax_b.set_ylim(0, 30.2)
    ax_b.set_xticks([0.20, 0.50, 0.75, 1.00])
    ax_b.set_xticklabels(["0.20×", "0.50×", "0.75×", "1.00×"], fontsize=7.1)
    ax_b.set_xlabel("Robot-to-Human Productivity Ratio, $\\rho$")
    ax_b.set_ylabel("Effective Cost ($/human-eq. hr)")
    ax_b.set_title("(b) Human-Labor Productivity Parity", loc="left", fontsize=8.2, pad=6)
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.995, 0.835), fontsize=6.0, handlelength=1.35, borderpad=0.24, labelspacing=0.22)

    save_figure(fig, "fig6_tco_labor_parity_bridge")


def main() -> None:
    configure_style()
    with open(SIM_PATH, "r", encoding="utf-8") as f:
        sim = json.load(f)
    with open(BOM_PATH, "r", encoding="utf-8") as f:
        bom = json.load(f)

    make_fig1(sim, bom)
    make_fig2(sim)
    make_fig3(sim, bom)
    make_fig4(sim)
    make_fig5(sim)
    make_fig6(sim)
    print("All 6 figures generated successfully.")


if __name__ == "__main__":
    main()
