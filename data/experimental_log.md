# Experimental Log (Submission Version v3 — N=1,000 Flagship Hub Baseline)

## 1. Key Economic & Operational Anchors
- Fleet: N=1,000 robots (58,000 FRUs), H=5 yr, 5,000 op-hr/yr, WACC=8.0%
- Paid Technician Rate: $58.62/paid-hr -> Effective Paid Cost per Wrench-Hr (2080/1650): $73.90/wrench-hr
- Human Warehouse Labor (BLS May 2025 SOC 53-7062 $19.35 x 1.30): $25.16/hr
- Baseline Downtime Penalty (1.0x W_human): $25.16/hr; Baseline MLDT: 2.0 hr/CM event
- Industrial Electricity (EIA EPM Table 5.3, 2025): $0.0851/kWh

## 2. 2x2+2 Factorial Policy Comparison (MC vs. Deterministic Renewal, 25-h centred grid + Mature Steady-State)
| Policy | MC LCOSv | Det. LCOSv | 90% Aleatory Fleet PI | Direct LCOSv (no DT) | Mature Steady-State | Term-Adj LCOSv (in-contract parts) | 5-Yr Fleet NPV ($M) | Avail (%) | FTE (Rob/Tech) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| P1: CM-Only | $1.854 | $1.854 | [$1.845, $1.864] | $1.651 | $2.522 | $1.507 | $36.71M | 99.17% | 14.10 (70.9) |
| P1b: CM+Depot | $1.697 | $1.697 | [$1.687, $1.707] | $1.495 | $2.295 | $1.439 | $33.62M | 99.17% | 14.10 (70.9) |
| P2: PM+CM | $1.852 | $1.852 | [$1.843, $1.861] | $1.659 | $2.484 | $1.511 | $36.70M | 99.21% | 13.89 (72.0) |
| P2b: PM+Depot | $1.703 | $1.703 | [$1.694, $1.713] | $1.532 | $2.179 | $1.439 | $33.77M | 99.30% | 13.74 (72.8) |
| P3a: CBM-Only | $1.664 | $1.664 | [$1.657, $1.672] | $1.585 | $2.155 | $1.305 | $33.12M | 99.68% | 10.27 (97.3) |
| P3: CBM+Depot | $1.376 | $1.375 | [$1.368, $1.382] | $1.296 | $1.759 | $1.109 | $27.37M | 99.68% | 10.28 (97.3) |

- **True 2x2 Interaction (`CBM x Depot`):** Combined savings $0.478/op-hr (25.8%) vs. `CM+Depot` $0.156 + `CBM-Only` $0.190 => **+$0.132/op-hr (+7.1 pp)** (conditional on 50% CM core-credit retention).
- **Finite-Horizon Optimal PM Check (same 25-h grid):** no depot saves **$0.0028/op-hr** ($41/robot NPV); with depot **$0.0165/op-hr** ($306/robot).
- **Terminal-Value Delta vs CM-Only ($/op-hr):** cm_only +0.000, cm_depot -0.068, pm_cm +0.005, pm_depot -0.068, cbm_only -0.202, cbm_depot -0.397.
- **Planned-Swap Downtime Sensitivity:** CBM+Depot +$0.038/op-hr, CBM-Only +$0.039, PM+CM +$0.006; CBM+Depot saving becomes 23.8%.
- **Joint PSA 90% Epistemic Credible Intervals (S=1000):** CM-Only `[$1.65, $2.75]`, CBM+Depot `[$1.27, $2.05]`, CBM+Depot % Saving `[14.8%, 32.5%]` (median `23.7%`); medians CM-Only `$2.09`, CBM+Depot `$1.59`; baseline sits at the 21th / 15th percentile.
- **PHM Platform Breakeven:** CBM-Only = `$903/robot-yr`; CBM+Depot vs. CM+Depot = `$1,565/robot-yr`; CBM+Depot vs. CM-Only = `$2,343/robot-yr`.

## 3. CM Core-Credit Retention Sweep (Conditional Synergy)
| CM Core Retention | CM-Only | CM+Depot | CBM-Only | CBM+Depot | 2x2 Interaction ($/op-hr) | CBM+Depot Saving (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.00 | $1.854 | $1.854 | $1.664 | $1.408 | +$0.256 | 24.1% |
| 0.25 | $1.854 | $1.776 | $1.664 | $1.392 | +$0.194 | 24.9% |
| 0.50 | $1.854 | $1.697 | $1.664 | $1.375 | +$0.132 | 25.8% |
| 0.75 | $1.854 | $1.619 | $1.664 | $1.359 | +$0.070 | 26.7% |
| 0.87 | $1.854 | $1.581 | $1.664 | $1.351 | +$0.040 | 27.1% |
| 1.00 | $1.854 | $1.540 | $1.664 | $1.342 | +$0.008 | 27.6% |

## 4. MLDT Response & Logistics Delay Sweep
| MLDT (hr/CM) | CM-Only Avail (%) | CM-Only LCOSv | CBM+Depot Avail (%) | CBM+Depot LCOSv | CBM+Depot Saving (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 99.53% | $1.758 | 99.83% | $1.336 | 24.0% |
| 2 | 99.17% | $1.854 | 99.68% | $1.375 | 25.8% |
| 4 | 98.80% | $1.950 | 99.53% | $1.414 | 27.5% |
| 8 | 98.07% | $2.145 | 99.23% | $1.492 | 30.4% |
| 16 | 96.61% | $2.543 | 98.63% | $1.650 | 35.1% |

## 5. Fleet Scale Economies: Coverage-Floor On-Site Staffing vs. Roving Pool (N=50..10,000)
| N | PM+CM Roving LCOSv | PM+CM On-Site Int. LCOSv | On-Site Labor ($/op-hr) | Spares Cap/Rob ($) | Spares Carry ($/op-hr) | Raw -> Int FTE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 50 | $1.870 | $3.017 | $1.474 | $940 | $0.042 | 0.69 -> 3 |
| 100 | $1.862 | $2.272 | $0.737 | $766 | $0.034 | 1.39 -> 3 |
| 250 | $1.857 | $1.923 | $0.393 | $652 | $0.029 | 3.47 -> 4 |
| 500 | $1.854 | $1.871 | $0.344 | $589 | $0.026 | 6.95 -> 7 |
| 1,000 | $1.852 | $1.869 | $0.344 | $546 | $0.024 | 13.89 -> 14 |
| 2,500 | $1.851 | $1.867 | $0.344 | $507 | $0.022 | 34.74 -> 35 |
| 5,000 | $1.850 | $1.866 | $0.344 | $488 | $0.022 | 69.47 -> 70 |
| 10,000 | $1.849 | $1.863 | $0.342 | $475 | $0.021 | 138.94 -> 139 |

## 6. Utilization Regimes (Calendar 5-Yr vs. Equal-Cumulative-Hours 10-Yr Single-Shift)
| Regime | Cumulative Hr | PM+CM LCOSv | PM+CM LTCO | CBM+Depot LCOSv | CBM+Depot LTCO |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Single-Shift 5-Yr (12.5k hr) | 12,500 | $1.449 | $7.49 | $1.177 | $7.21 |
| Single-Shift 10-Yr (25k hr, Eq. Life) | 25,000 | $1.876 | $5.89 | $1.436 | $5.43 |
| Two-Shift 5-Yr Baseline (25k hr) | 25,000 | $1.852 | $4.90 | $1.375 | $4.41 |
| Near-24/7 5-Yr (32.5k hr) | 32,500 | $1.981 | $4.34 | $1.435 | $3.78 |

## 7. Spares Markup Sweep & LFP Dual-Stint Ablation
| Spares Markup (x BOM) | CM-Only LCOSv | PM+CM LCOSv | CBM+Depot LCOSv | CBM+Depot Saving (%) |
| :---: | :---: | :---: | :---: | :---: |
| 1.30x | $1.854 | $1.852 | $1.375 | 25.8% |
| 1.80x | $2.327 | $2.331 | $1.745 | 25.0% |
| 2.50x | $2.989 | $2.997 | $2.264 | 24.2% |

- **LFP Mass-Constrained (3.25 hr stint, L50=11,375 hr):** PM+CM saves **$0.115/op-hr** ($1.852 -> $1.737); CBM+Depot saves **$0.108/op-hr**.
- **LFP Equal-Energy (4.5 hr stint, L50=15,750 hr):** PM+CM saves **$0.143/op-hr** ($1.709); CBM+Depot saves **$0.133/op-hr**.

## 8. TCO Bridge ($50k CapEx; Human Warehouse Labor = $25.16/hr)
| Policy | CapEx | LCOSv | SW+Energy | Total LTCO | Service Share | Breakeven Prod. Ratio | LTCO w/ $1k Float | LTCO w/ $3k Float | LTCO (Direct LCOSv) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CM-Only | $2.53 | $1.85 | $0.53 | $4.91 | 37.8% | 0.195x | $4.96 | $5.06 | $4.70 (rho 0.187x) |
| PM+CM | $2.52 | $1.85 | $0.53 | $4.90 | 37.8% | 0.195x | $4.95 | $5.06 | $4.71 (rho 0.187x) |
| CBM+Depot | $2.51 | $1.38 | $0.53 | $4.41 | 31.2% | 0.175x | $4.46 | $4.56 | $4.33 (rho 0.172x) |
