# Third-party software and material

This repository does not copy any third-party source code. It depends on the packages below, which are installed separately with `pip install -r requirements.txt`.

## Direct dependencies

Licences were read from the metadata of the packages installed in the environment used for the checks in this version (versions in the second column are those in `requirements.txt`). Please confirm them again before redistributing anything that bundles these packages.

| Package | Pinned version | Use | Licence (from package metadata) |
|---|---|---|---|
| Mesa | 3.5.1 | Agent-based modelling framework | Apache-2.0 |
| NumPy | 2.4.6 | Random sampling, numerics | BSD-3-Clause (the bundled-components list also names 0BSD, MIT, Zlib and CC0-1.0) |
| pandas | 3.0.3 | Data collection and metrics | BSD-3-Clause |
| SciPy | 1.17.1 | Statistical tests | BSD-3-Clause |
| Matplotlib | 3.10.9 | Plots | Matplotlib licence (PSF-based) |
| Altair | 6.1.0 | Charts in the interface | BSD-3-Clause |
| Solara (`solara`, `solara-ui`, `solara-server`) | 1.57.4 | Interactive web interface | MIT |
| ipykernel, IPython, nbformat, jupyter_core | 7.2.0, 9.13.0, 5.10.4, 5.9.1 | Running the evaluation notebook | BSD-3-Clause |

`requirements.txt` is a full freeze of the original environment (86 packages, including transitive dependencies). The transitive dependencies were not audited one by one.

## Referenced work

- J. Jumadinova and P. Dasgupta, "A Multi-agent System for Analyzing the Effect of Information on Prediction Markets", *International Journal of Intelligent Systems* 26, 383-409, 2011. The model implemented here is based on this paper. The article is published by Wiley and is **not** included in this repository.

## Material deliberately not included

- The course assignment, the proposal, intermediate and final presentations, and the report of the original submission.
- The raw simulation output of the original experiments (several gigabytes of CSV files).

## Figures

The images in `docs/images/` were extracted from the outputs stored in `evaluation/evaluation_runner.ipynb` and were produced by the project's own plotting code. They contain no third-party data.
