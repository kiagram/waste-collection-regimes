# Reproduce the study

The [v2.0.0 release](https://github.com/kiagram/waste-collection-regimes/releases/tag/v2.0.0) is the research snapshot for analysis **v4** (`MODEL_VERSION` in [`src/swc/config.py`](../src/swc/config.py)). Follow the [Python 3.13 setup](../README.md#quick-start) before running commands from the repository root.

## Rebuild tables and figures from archived outputs

```bash
python scripts/21_tables.py
python scripts/15_figures.py
```

Use the interpreter from the virtual environment (`.venv/bin/python` on macOS/Linux or `.\.venv\Scripts\python.exe` in PowerShell), or activate the environment first. Neither command reruns the simulations. The scripts write Tables 3–7 to [`results/tables_v4/`](../results/tables_v4/) and Figures 2–7 to [`results/figures/`](../results/figures/). Add `--map --no-roads` to regenerate Figure 1 from the archived instance without road geometry. With `--map` alone, the script attempts to fetch the road geometry from OpenStreetMap, so the result can differ from the archive. The archived day-level outputs (`days_*.csv`) allow readers to check the simulation summaries.

## Rerun experiments

`bash reproduce.sh [processes]` runs the experiment pipeline; the original run took about two to three days on 16 cores. Use a separate checkout to avoid overwriting tracked outputs. The scripts use seeded random streams and resumable day files. For a fresh simulation run, move the archived outputs out of `results/` in that checkout first, but keep the [extra-cells CSV](../results/regime_map_v4_extra_cells.csv). Leave `data/` intact: the pipeline reads the archived [Tehran instance](../data/processed/) and [Wyndham JSON files](../data/raw/) rather than rebuilding them.

On macOS, [LightGBM needs OpenMP](https://github.com/lightgbm-org/LightGBM/tree/v4.7.0/python-package#install-from-pypi); install it with `brew install libomp` before running the forecasting benchmark. Check that `python -c "import lightgbm"` succeeds with the same interpreter you will use for the pipeline.

The wrapper can print `ALL DONE` even if an experiment failed. Check the per-stage logs in `results/logs/` and confirm the expected outputs below. See [`reproduce.sh`](../reproduce.sh) for invocation order and log filenames.

| Article output | Script or command | Archived location |
|---|---|---|
| Fig. 1: District 6 instance | `swc.tehran.build()` (internet required), `15_figures.py --map` | [`data/processed/`](../data/processed/), [`fig1_tehran_d6.png`](../results/figures/fig1_tehran_d6.png) |
| §6.1: Engine quality | `04_validate_heuristic.py`, `17_heuristic_quality.py`, `20_long_search.py`, `18_engine_bias.py` | [`heuristic_quality_v4/`](../results/heuristic_quality_v4/), [`long_search_v4_it20000x4/`](../results/long_search_v4_it20000x4/) |
| Table 3, Fig. 2: Value of sensing | `06_regime_map.py` (3 replications, then 8 in cells listed in `regime_map_v4_extra_cells.csv`), `08_break_even.py 8` | [`regime_map_v4_n150_r8_it5000/`](../results/regime_map_v4_n150_r8_it5000/) |
| Fig. 3: Cost–overflow frontiers | `07_overflow_price_sweep.py 3 5000` | [`frontiers_v4_n150_cv1_r3_it5000/`](../results/frontiers_v4_n150_cv1_r3_it5000/) |
| Table 4, Fig. 4: District 6 options | `09_tehran_sim.py 5 5000` | [`tehran_d6_v4_r5_it5000/`](../results/tehran_d6_v4_r5_it5000/) |
| Table 7, §6.4: Robustness | `12_tehran_sensitivity.py 3 5000 5`, `13_cost_robustness.py`, `18_engine_bias.py 8` | [`tehran_sensitivity_v4_r3_it5000/`](../results/tehran_sensitivity_v4_r3_it5000/), [`cost_robustness.csv`](../results/tehran_d6_v4_r5_it5000/cost_robustness.csv), `heuristic_quality_v4/bias_*.csv` |
| §4.2: Statistical warm-up check | `22_warmup.py` | `results/warmup_mser5_v4*.csv` |
| Table 5, Fig. 5: Forecasting | `05_forecast_benchmark.py <h> <threshold> [tolerance]` | `results/forecast_benchmark_v4_*/` |
| Fig. 6: Fleet trade-off | `10_fleet_tradeoff.py 3 5000` | [`fleet_tradeoff_tehran_v4/`](../results/fleet_tradeoff_tehran_v4/) |
| Table 6, Fig. 7: Exact fronts | `16_exact_fronts_tehran.py 6 12 6 120 8 full` (also `selective`) | `results/exact_fronts_tehran_v4_*/` |
| §6.6: Carbon proxy | `19_carbon_proxy.py 6 12 120 8` | [`carbon_proxy_v4_s6_n12_tl120/`](../results/carbon_proxy_v4_s6_n12_tl120/) |
| §5.4: Expert survey | `11_bwm_analysis.py` (requires local `survey/responses.csv`, not included) | `results/bwm_survey/` when run |

The frontier script reads the summaries in `regime_map_v4_n150_r3_it5000/`. Its day files are replications 0–2 in the eight-replication archive. The [v3 snapshot](https://github.com/kiagram/waste-collection-regimes/tree/0e5b085ce368fa3f7bd85517e3458f1e3fe7557e) contains the results of the first submission.

## Technical notes

- [Risk-priced selective routing](../src/swc/model_cpsat.py) charges the zone-weighted overflow risk a visit would avoid, $c^o\omega m(P_{\mathrm{skip}}-P_{\mathrm{serve}})$, with Gamma-distributed fill increments. Points above their zone's overflow tolerance must be served when feasible; unavoidable violations are reported. The CP-SAT model uses a heterogeneous, multi-trip fleet, load-dependent CO₂ and a [lexicographic ε-constraint method](../src/swc/pareto.py) for cost–CO₂ fronts.
- The [PyVRP engine](../src/swc/heuristic_pyvrp.py) uses a greedy warm start, exact truck-type swaps, and best-of-two runs with the same objective, including any carbon price.
- The [policy experiments](../src/swc/experiments.py) compare fixed and elapsed-time rules with and without risk estimates, sensor thresholds, and myopic and look-ahead risk policies. They use common random numbers and leave-one-replication-out tuning. The [simulation](../src/swc/simulate.py) tracks street spill, cleanup cost, and daily mass balance.
- The [forecast benchmark](../src/swc/forecast.py) compares the operational Gamma model, LightGBM and conformalised quantile regression using date-averaged Diebold–Mariano tests and a moving-block bootstrap over dates. The [Bayesian best–worst analysis](../src/swc/bwm.py) includes input consistency checks.

## Data and licences

- **Code:** [MIT](../LICENSE).
- **Wyndham City smart-bin data:** Wyndham City Council, via data.gov.au, Creative Commons Attribution 2.5 Australia. See [`data/raw/SOURCE.md`](../data/raw/SOURCE.md).
- **Tehran District 6 instance:** derived from OpenStreetMap, © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), under ODbL 1.0. The base case models one 1,100 L container per alley; this is not an inventory. Fleet and cost parameters are benchmarks and assumptions ([configuration](../src/swc/config.py), [instance builder](../src/swc/tehran.py)), not municipal records.
- **Results and figures:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Survey instrument:** the [questionnaire and response template](../survey/) are provided in English and Persian; no responses are included. Zone sensitivities are illustrative. Municipalities can collect their own responses and use `11_bwm_analysis.py` to elicit weights.
