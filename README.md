# Multi-Agent Prediction Markets

An agent-based simulation of a prediction market in which traders with different risk profiles, beliefs and information sources trade securities on binary events. The project reproduces and extends the model of Jumadinova and Dasgupta (2011) and compares agents that **adapt how much they trust each information source** with agents that follow the paper's fixed rule. It is written in Python with [Mesa](https://mesa.readthedocs.io/), with an interactive [Solara](https://solara.dev/) interface and a statistical evaluation notebook.

> **About this repository.** This is a cleaned snapshot of a group project for the course *Autonomous Agents and Multiagent Systems* (AASMA, 2025/26) at Instituto Superior Técnico, developed collaboratively by three students (see [AUTHORS.md](AUTHORS.md)). The Git history of the original repository is not included. No licence has been chosen yet (see [Licence](#licence)).

## Overview

- **Market.** Traders hold private beliefs about independent binary events. During each day the public market price is derived from the beliefs; at the end of the day traders submit buy or sell orders, which are cleared in a single batch auction.
- **Information.** Several information sources emit noisy signals about each event. Sources differ in how often they report (arrival rate), how often they point to the true outcome (precision) and how strong the signals are (impact variance). Each trader has its own access to and trust in each source.
- **Agents.** `BaselineTrader` follows a non-adaptive reliability rule from the paper that depends on the trader's risk profile. `AdaptiveTrader` updates its reliability for each source after every event, from how well the source's signals matched the real outcome.
- **Questions studied.** (1) How does the quality of the information sources affect price accuracy and convergence? (2) Do adaptive traders outperform baseline traders in an environment with sources of mixed quality?

## Research Background

The model comes from J. Jumadinova and P. Dasgupta, *A Multi-agent System for Analyzing the Effect of Information on Prediction Markets*, International Journal of Intelligent Systems 26, 383-409 (2011). According to its abstract, the paper studies how information-related parameters (arrival rate, reliability, accessibility and impact of information) affect traders' beliefs and trading behaviour in an agent-based prediction market, and compares the agents' strategy with a zero-intelligence strategy. The paper itself is not redistributed here.

What this project does, as described in the group's course presentation and visible in the code:

| | Reproduced from the paper | Added or changed by the group |
|---|---|---|
| Information | Arrival rate, reliability, availability and impact of signals; Poisson arrivals | A set of information sources shared by all events, with per-source precision |
| Traders | Beliefs updated from information and from the market price; utility-based optimal quantity; risk-dependent baseline reliability | `AdaptiveTrader`, which learns per-source reliability from outcomes |
| Market | Market price derived from the traders' beliefs | Orders cleared in a call market (batch auction) at one clearing price, which makes trading zero-sum |
| Evaluation | Information parameters and trader behaviour | Agent-level wealth comparison, prediction error, convergence and statistical tests over repeated runs |
| Tooling | | Interactive Solara dashboard, Mesa data collection |

The zero-intelligence comparison from the paper is **not** implemented here.

## Agent Architecture

```mermaid
classDiagram
    class PredictionMarketModel {
        +step()
        +generate_events()
        +generate_information_signal()
        +aggregate_market_prices()
        +process_orders()
        +end_events()
    }
    class Trader {
        wealth
        risk
        beliefs
        reliabilities
        availabilities
        holdings
        +update_beliefs_from_info()
        +update_beliefs_from_market()
        +compute_q_star()
        +place_orders()
        +execute_order()
        +end_event()
    }
    class BaselineTrader {
        +baseline_update_reliabilities()
    }
    class AdaptiveTrader {
        weight_factor_update_rate
        +adaptive_update_reliabilities()
    }
    Trader <|-- BaselineTrader
    Trader <|-- AdaptiveTrader
    PredictionMarketModel "1" o-- "*" Trader : agents
```

Each trader holds, per event, a belief in [0, 1], a position (long or short) and a weight that sets how much it trusts its own belief versus the market price. Per information source it holds an availability (0, 0.5 or 1) and a reliability. Risk is one of 0.3, 0.6 or 0.9 and enters a power utility of wealth. Initial wealth is drawn from a normal distribution with mean 500.

**Belief updates.** With a signal of impact ζ in [-0.5, 0.5] and reliability r, the belief b becomes `r * clip(b - ζ * ln(b)) + (1 - r) * b`. With the market price p and weight w it becomes `w * b + (1 - w) * p`.

**Reliability.**
- *Baseline:* every day each reliability is redrawn from a distribution chosen by the trader's risk level (cautious traders trust sources less, risk takers more).
- *Adaptive:* when an event ends, for each source that sent signals the accuracy is `1 - |clip(mean impact + 0.5) - outcome|`, and the reliability becomes `λ * old + (1 - λ) * accuracy`, with λ = 0.1 in the experiments.

**Trading.** From its belief, the market price, its risk and its utility, a trader computes a target position (`q*` in the code), and orders the difference to its current holdings, limited by what it can afford. A security pays 1 if the event outcome matches the position; short positions are collateralised.

## Simulation Methodology

Each simulated day has `ticks_per_day` ticks (5 in the experiments):

```mermaid
flowchart TD
    A["First tick of the day: generate events and news"] --> B["Traders update beliefs from information"]
    B --> C["Middle ticks: market price = midpoint of lowest and highest belief"]
    C --> D["Traders update beliefs from the market price"]
    D --> E["Last tick: traders compute target positions and place orders"]
    E --> F["Batch auction: sort order book, match while bid >= ask"]
    F --> G["One clearing price for all matched orders"]
    G --> H["Finished events pay out; adaptive traders update reliabilities"]
    H --> A
```

Information signals are drawn per source and event: the number of signals per day is Poisson, each signal points to the true outcome with probability equal to the source's precision, and its magnitude is perturbed according to the impact variance. Events are binary, independent, have a random outcome and last a random number of days.

**Experimental setup** (from the evaluation notebook): 50 traders (half adaptive, half baseline), 200 events, 5 ticks per day, event generation probability 0.6, event duration 3 to 8 days, and **150 independent runs per scenario** with base seed 123. In every run the arrival rate and impact variance of each source are perturbed uniformly by ±2 and ±0.1. Three scenarios differ only in source precision:

| Scenario | Source precisions |
|---|---|
| Good information | 0.95, 0.93, 0.90, 0.85, 0.80 |
| Bad information | 0.50, 0.40, 0.30, 0.20, 0.10 |
| Mixed information | 0.95, 0.85, 0.65, 0.45, 0.25, 0.15 |

Metrics: average final and relative wealth, prediction error (mean |market price - outcome|), convergence rate (fraction of events whose price came within 0.1 of the outcome at least once), convergence speed, and price variance. Groups are compared with Welch's t-test at the 5% level.

## Experimental Results

### Results reported by the original project

These come from the original evaluation notebook (the outputs are preserved in [`evaluation/evaluation_runner.ipynb`](evaluation/evaluation_runner.ipynb)). The notebook does not set numpy's random seed, so rerunning it gives similar but not identical numbers.

**Information quality (good vs bad sources, 150 runs each)**

| Metric | Good sources | Bad sources |
|---|---|---|
| Prediction error | 0.160 | 0.699 |
| Convergence rate (within 0.1 of outcome) | 0.952 | 0.000 |
| Mean price variance per event | 0.0172 | 0.0121 |

Both prediction error and convergence rate differ significantly (Welch's t-test, p < 0.05). In the bad-information scenario no event converged, so convergence speed is undefined there. The comparison of final wealth between the two scenarios is not informative, because trading is zero-sum and the average wealth is conserved (the test returns p = 1.0).

**Adaptive vs baseline traders (mixed sources, 150 runs)**

| Metric | Adaptive | Baseline |
|---|---|---|
| Mean final wealth (initial mean 500) | 734.2 | 266.0 |
| Mean relative wealth change | +0.468 | -0.468 |

The difference is significant (p of about 6e-96). Because the market is zero-sum and the two groups have equal size, the two relative changes necessarily mirror each other.

![Market price evolution](docs/images/price-evolution.png)

![Prediction error](docs/images/prediction-error.png) ![Convergence rate](docs/images/convergence-rate.png)

![Wealth over time](docs/images/wealth-over-time.png)

![Relative wealth](docs/images/relative-wealth.png) ![Final wealth](docs/images/final-wealth-adaptive-vs-baseline.png)

The wealth-over-time curves average the runs that are still going at each tick, so the last few hundred ticks average fewer runs and are less reliable.

### Reproduction check for this portfolio version

To check that the cleaned code behaves like the original, the three scenarios were rerun with the notebook's parameters (150 runs each, about 1.4 s per run). This check seeded numpy per run, which the original notebook does not do, so the numbers are close to the original but not identical.

| Metric | Original notebook | Rerun |
|---|---|---|
| Prediction error, good / bad | 0.160 / 0.699 | 0.159 / 0.699 |
| Convergence rate, good / bad | 0.952 / 0.000 | 0.954 / 0.000 |
| Mixed: final wealth adaptive / baseline | 734.2 / 266.0 | 740.2 / 260.0 |
| Mixed: runs where adaptive ends richer | not reported | 136 of 150 |

The total wealth of the traders was conserved in every run, as expected for a zero-sum market.

The rerun also showed something the original notebook did not test. Adaptive traders ended richer than baseline traders **in all three scenarios**, including the good-information (130 of 150 runs) and bad-information (138 of 150 runs) ones. The mixed-information result therefore does not by itself show that the advantage comes from identifying the best sources; part of it may come from other differences between the two trader types. This was not investigated further.

## Technologies

Python 3.12, [Mesa](https://mesa.readthedocs.io/) 3.5 (agent-based modelling), NumPy, pandas, SciPy (statistics), Matplotlib and Altair (plots), Solara (web interface), Jupyter (evaluation notebook). See [THIRD_PARTY.md](THIRD_PARTY.md).

## Getting Started

Python 3.12 or newer is required (the code uses nested quotes inside f-strings).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` is a full pinned freeze of the original environment. It contains the Jupyter kernel but not a notebook front end; install JupyterLab (`pip install jupyterlab`) or use an editor with notebook support to open the notebook.

```bash
python main.py                  # terminal simulation with step-by-step debug output
solara run app.py               # interactive dashboard (follow the link printed in the terminal)
python -m unittest discover -s tests -v   # smoke tests (see below)
```

To rerun the experiments, open `evaluation/evaluation_runner.ipynb` from the `evaluation/` directory and run the cells in order. The full experiment is 450 simulations and writes per-run CSV files to `evaluation/results/`, which can take several gigabytes (the folder is git-ignored). Roughly 11 minutes of computation were needed in the reproduction check above.

### What was checked in this version

- All Python files parse; `main.py` runs to completion.
- `app.py` imports, and `solara run app.py` starts a server that answers HTTP 200 on localhost. The dashboard itself was not inspected in a browser.
- Six smoke tests in [`tests/test_smoke.py`](tests/test_smoke.py) pass: termination, zero-sum wealth, value ranges, seeded repeatability and the metrics code. They were added for this version and do not validate the model against the paper.
- The environment used for these checks had slightly newer or older patch versions than `requirements.txt` for a few packages (for example numpy 2.4.4 instead of 2.4.6). A fresh install from `requirements.txt` was not tested.

## Limitations

- The model is simplified: binary independent events, synthetic information signals and a small set of source configurations. Nothing is calibrated to real markets.
- The market price is the midpoint between the lowest and the highest belief, so it is driven by the two most extreme traders.
- Convergence rate counts an event as converged if its price came within 0.1 of the outcome at any moment, not if it stayed there.
- The adaptive ratio was fixed at 0.5; other mixes were not explored.
- The same `weight_factor_update_rate` (0.1) was used for all adaptive traders; no sensitivity analysis was done.
- Reproducibility: the market draws the number of daily signals from numpy's global random generator, which the Mesa seed does not control. Runs with the same seed are only repeatable if numpy is seeded as well (the smoke test does this).
- The zero-intelligence comparison of the original paper is not included, and there is no comparison with real prediction-market data.

## Authors and References

Eduardo Cardoso, Martim Rito and Tiago Santos. Contributions are described in [AUTHORS.md](AUTHORS.md).

- J. Jumadinova and P. Dasgupta. A Multi-agent System for Analyzing the Effect of Information on Prediction Markets. *International Journal of Intelligent Systems* 26, 383-409, 2011.
- Mesa: agent-based modelling in Python. https://mesa.readthedocs.io/
- Solara. https://solara.dev/

## Licence

No licence has been selected yet, and none is granted by this repository. A licence will be added only after all three authors have agreed on one; until then the default copyright rules apply.
