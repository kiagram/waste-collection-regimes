# When does sensor-based waste collection pay off?

**An operations research case study in municipal waste collection.** The study compares fill-level sensors with route scheduling and added container capacity. It asks when the savings from better collection decisions cover the cost of a sensor network.

Research by [Kiarash Sanaei Namaghi](https://kiarash.tech/) and Seyyed Mohammad Javad Mirzapour Al-e-hashem. This repository contains the code, data and results for the manuscript under review.

[![Tests](https://github.com/kiagram/waste-collection-regimes/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/kiagram/waste-collection-regimes/actions/workflows/tests.yml) · [Research release v2.0.0](https://github.com/kiagram/waste-collection-regimes/releases/tag/v2.0.0) · [Reproduction guide](docs/reproduction.md) · [Citation](CITATION.cff)

## What the study found

- **Sensors paid off in some settings, not all.** In the synthetic districts, the result depended on how quickly and how unevenly containers filled, and on the district layout. The benchmark was the best tested policy *without* sensors, not automatically daily collection. [Regime results (Table 3)](results/tables_v4/table3_regime.md)
- **Added capacity did better in the base Tehran District 6 simulation.** In the high-variability case, doubling container capacity without sensors reduced mean overflows from 300.6 to 62.8 containers/day and modeled social cost from about $15,041 to $6,134/day. The best sensor policy at existing capacity cost about $15,300/day. These are simulated outcomes, not measured municipal savings. [District 6 results (Table 4)](results/tables_v4/table4_tehran.md) · [Sensitivity analysis (Table 7)](results/tables_v4/table7_robustness.md)

![Savings from the best sensor policy compared with the best no-sensor policy across filling speeds, for high and low variability. The dashed line marks the sensor-network cost.](results/figures/fig2_value_of_sensing.png)

*Figure 2. In the synthetic districts, the estimated social-cost savings cover the sensor network where the points clear the dashed cost line. The error bars show uncertainty across simulation replications. [PDF](results/figures/fig2_value_of_sensing.pdf)*

## What the code does

| Component | Role |
|---|---|
| [Risk model](src/swc/risk.py) and [exact routing](src/swc/model_cpsat.py) | Price the overflow risk a visit would avoid, apply zone-specific service thresholds, and optimize routes for a heterogeneous, multi-trip fleet with load-dependent CO₂. |
| [District-scale routing](src/swc/heuristic_pyvrp.py) and [simulation](src/swc/simulate.py) | Use PyVRP for nightly routes and compare sensor and no-sensor policies over a rolling horizon. Spilled waste remains on the street until collected. |
| [Tehran case study](src/swc/tehran.py) and [Wyndham forecast benchmark](src/swc/forecast.py) | Build a modeled collection network from OpenStreetMap and benchmark overflow forecasts on open smart-bin readings from Wyndham City, Australia. |

## Quick start

Clone the repository and run the commands below from its root. The research release uses Python 3.13.

**macOS / Linux**

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q tests
.venv/bin/python scripts/02_pareto_demo.py 6 1 60 5
```

**Windows (PowerShell)**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe scripts/02_pareto_demo.py 6 1 60 5
```

The demo solves a six-point synthetic routing problem and writes a cost–CO₂ frontier as JSON in `results/`. To rebuild the paper's tables and figures from the archived outputs without rerunning the simulations, see the [reproduction guide](docs/reproduction.md).

## Data, licensing and citation

Tehran District 6 is an OpenStreetMap-derived case study, not a verified municipal inventory. The model uses one 1,100 L container per alley as its base case; fleet costs and zone sensitivities are study assumptions. See the [reproduction guide](docs/reproduction.md#data-and-licences) for data sources and attribution.

Code: [MIT](LICENSE). Results and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). If you use this work, see [CITATION.cff](CITATION.cff) for both authors and the manuscript citation.