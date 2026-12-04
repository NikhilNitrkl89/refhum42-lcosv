# RefHum-42: Lifecycle Service Cost Model for Industrial Humanoid Robot Fleets

Code and data for the paper *Techno-Commercial Lifecycle Service Cost Modeling for Industrial Humanoid Robot Fleets* (N. Kumar, submitted to IEEE Access).

The model builds an open 42-DoF reference humanoid (RefHum-42: 58 field-replaceable units in nine classes) and estimates fleet service cost per productive operating hour (the Levelized Cost of Service, LCOSv) under six maintenance policies:

- run-to-failure (CM-Only) and CM+Depot;
- age-based PM (PM+CM) and PM+Depot;
- condition-based maintenance (CBM-Only) and CBM+Depot.

It combines Barlow–Hunter renewal-reward optimization, a fleet Monte Carlo simulator, and a deterministic renewal-equation solver. The solver validates the simulator and also produces the steady-state costs, finite-horizon PM results, sweeps, and a 1,000-draw joint probabilistic sensitivity analysis.

## Reproduce

Requires Python 3.11 or later.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cd model && ../.venv/bin/python run_experiments.py      # ~1 min on 8 cores; writes data/*.json and data/*.md
cd ../figures && ../.venv/bin/python generate_figures.py # writes the six figures (PDF + PNG)
```

The Monte Carlo uses fixed seeds (`42 + 100 * policy_index`) and the PSA uses seed `2026`, so a re-run reproduces `data/simulation_results.json` exactly.

## What produces what

| Paper item | Source |
|---|---|
| Table II (component classes) and Table III (parameters) | `data/reference_humanoid_bom.json` (values, provenance tier, and basis for every input) |
| Table IV (six-policy comparison) | `baseline_policies` (Monte Carlo), `analytic_validation` (deterministic solver, steady state, terminal value), `psa_epistemic` |
| Table V (component-class attribution) | `baseline_policies.*.class_summary`, `pm_renewal_curves` |
| Table VI (CBM/depot stress tests) | `core_retention_sweep`, `cbm_depot_stress_tests`, `phm_breakeven`, `planned_swap_downtime_sensitivity` |
| Table VII (TCO bridge) | `tco_bridge`, `tco_bridge_with_battery_float_*`, `tco_bridge_direct_lcosv_50k`, `utilization_regimes` |
| Finite-horizon PM check | `finite_horizon_pm` |
| Fig. 1–6 | `figures/generate_figures.py` reading `data/simulation_results.json` |
| Fleet-scale, MLDT, downtime, LFP, frontier results | `fleet_scale_economies`, `mldt_sweep`, `downtime_regimes`, `ablation_lfp_vs_nmc`, `reliability_frontier` |

`data/experimental_log.md` summarizes all of these in readable tables.

## Files

- `model/techno_commercial_model.py`: component reliability, unit event costs, renewal-reward PM optimization, spares sizing, deterministic renewal solver, Monte Carlo simulator, TCO bridge.
- `model/run_experiments.py`: runs every experiment in the paper.
- `figures/generate_figures.py`: builds the figures.
- `docs/literature_search.md`: the documented literature search referred to in Section II.

## License

Code: MIT (see `LICENSE`). Data files in `data/` and figures in `figures/`: Creative Commons Attribution 4.0 (CC BY 4.0).

## Citation

See `CITATION.cff`. Please cite the archived release (Zenodo DOI) and the paper.

## Disclosure

Parts of this code were prototyped with large language model assistance (Anthropic Claude, Google Gemini), as disclosed in the paper. The author reviewed and is responsible for all of it.
