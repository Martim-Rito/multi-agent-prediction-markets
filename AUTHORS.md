# Authors

This project was developed as a group project for the course *Autonomous Agents and Multiagent Systems* (AASMA, 2025/26) at Instituto Superior Técnico, University of Lisbon, by a group of three students:

- Eduardo Cardoso
- Martim Rito
- Tiago Santos

The work was done collaboratively in a shared Git repository. Each author is credited below for the areas they worked on most; the project is a joint work of the group.

## Who worked on what

The table below was reconstructed from the original Git history (commit authorship and `git blame` on the surviving lines). It is **indicative only**: it does not capture pair work, design discussions, reviews or the report and presentations, and it should be reviewed and corrected by the authors before publication.

| Area | Main contributor(s) | Notes |
|---|---|---|
| Market model, event generation, information sources and news signals (`market.py`) | Tiago Santos | Most of the file; Martim Rito adjusted the model for the adaptive agents |
| Trader structure, belief updates, utility, optimal quantity and order placement (`trader.py`) | Tiago Santos | Initial implementation |
| Baseline and adaptive trader variants, reliability update rules, parameter tuning, stabilisation of utility and quantity logic, wealth fixes (`trader.py`, `main.py`) | Martim Rito | Several commits on these areas |
| Batch order matching and single clearing price | Tiago Santos | Refactor of order placement and matching |
| Interactive Solara interface (`app.py`) | Tiago Santos | |
| Terminal simulation (`main.py`) | Tiago Santos, Martim Rito | |
| Evaluation metrics and plots (`evaluation/metrics.py`, `evaluation/visualization.py`) | Eduardo Cardoso | Martim Rito contributed to part of the metrics code |
| Experiment pipeline and statistical comparisons (`evaluation/evaluation_runner.ipynb`) | Eduardo Cardoso, Martim Rito | Martim Rito wrote the first version of the scenario pipeline and statistical tests; Eduardo Cardoso implemented the final evaluation scenarios |
| `requirements.txt` | Tiago Santos | |
| Original setup README | Martim Rito | The README in this repository was rewritten for the portfolio version |

## Changes in this portfolio version

This repository is a cleaned snapshot prepared after the course. The Git history of the original repository is not included. The following files were added or rewritten for this version and are not part of the original submission: `README.md`, `AUTHORS.md`, `THIRD_PARTY.md`, `.gitignore`, `tests/test_smoke.py` and the figures in `docs/images/` (extracted from the original evaluation notebook). The notebook outputs were trimmed of progress messages and local paths; no code cell was changed.

## Licence

No licence has been chosen. Until all three authors agree on one, the default copyright rules apply and no permission to reuse the code is granted by this repository.

## Reference

The model reproduced and extended here is described in:

J. Jumadinova and P. Dasgupta, "A Multi-agent System for Analyzing the Effect of Information on Prediction Markets", *International Journal of Intelligent Systems*, vol. 26, pp. 383-409, 2011. The authors of this repository are not affiliated with the authors of the paper.
