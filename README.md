# Does Estimating Asset-Specific Uncertainty Improve Portfolio Decisions?

*Evidence from Enhanced Portfolio Optimization.* A three-person research project for FRE 6123 Financial Risk Management, NYU Tandon, Fall 2026.

Enhanced Portfolio Optimization (EPO; Pedersen, Babu and Levine, 2021) shrinks a noisy mean–variance problem with one scalar parameter, so every asset's signal is treated as equally reliable. We ask when that single scalar is enough, and whether estimating a separate uncertainty for each asset improves decisions once that uncertainty itself has to be estimated and trading costs are paid.

## Findings

- **Replication.** On the 49 French industry portfolios with a 12-month momentum signal (1942–2018), annually selected EPO raises the gross Sharpe ratio from 0.32 (raw mean–variance) to 0.77, recovering the paper's central pattern.
- **Known uncertainty.** In a 49-asset Gaussian simulation with 1,000 paired draws per setting, even the utility-optimal scalar loses about 12% and 29% of oracle utility in the two heterogeneous settings. Accurate asset-specific uncertainty can be worth having.
- **Estimated uncertainty.** Controlled estimation error absorbs part of that benefit, though gains remain at the error dispersion measured in a synthetic calibration of our bootstrap estimator.
- **History.** Under a common 10% volatility target and a gross cap of 3, net of 10 bp trading costs and short-borrow fees, the heterogeneous-minus-scalar certainty-equivalent difference is +18 bp a year in 1970–2018 (95% paired block-bootstrap interval −85 to +88) and −44 bp in 2019–2025 (−149 to +57). Higher trading costs shrink the early gain.

The historical evidence supports keeping scalar EPO as the practical baseline: we find no consistent net improvement from asset-specific uncertainty for this forecast and these trading rules.

## Method

1. **Benchmark.** Momentum scores, 60-month covariance with a 5% preliminary shrinkage, and scalar EPO with the shrinkage parameter re-selected each January from the preceding 60 months.
2. **Scalar compression.** Compare the heterogeneous allocation with the best scalar allocation under the same information set, separating the loss from picking the scalar badly from the irreducible loss of the scalar family.
3. **Uncertainty estimator.** Per-industry OLS forecasts on 120 months, refit 200 times with shared 12-month block bootstrap dates; the variance of the fitted conditional mean, scaled by return variance, winsorized and normalized to mean one, is the relative uncertainty.
4. **Matched backtest.** Scalar and heterogeneous portfolios share the forecasts, covariance, universe, risk aversion (γ = 3) and the annually selected shrinkage; only the relative uncertainty weights differ. 10 bp per dollar traded, 50 bp a year on short exposure.
5. **Inference.** Net certainty-equivalent differences with 1,000 paired moving-block bootstrap draws (12-month blocks; 6 and 24 as sensitivity), reported separately for 1970–2018 and 2019–2025.

## Repository

```text
src/epo_project/   data, replication, simulation, reliability, backtest, evaluation, diagnostics
tests/             estimator, timing, accounting and inference tests (62)
data/              French Data Library downloads and derived inputs (see data/README.md)
output/            result tables, diagnostics and design decisions
report/            LaTeX sources and the build script for the paper
doc/               the reference paper
end_to_end_pipeline.ipynb   the full pipeline with results
workflow.md        step-by-step plan, deliverables and acceptance criteria
```

## Reproduce

Python 3.10 or later with the packages in `requirements.txt` (the paper run used Python 3.13).

```sh
python -m pip install -r requirements.txt
PYTHONPATH=src python -m pytest -q     # 62 tests
```

Run `end_to_end_pipeline.ipynb` from the repository root to rebuild every step from the tracked data; no download is needed. Individual steps:

```sh
PYTHONPATH=src python -m epo_project.reliability   # forecasts and relative uncertainty
PYTHONPATH=src python -m epo_project.backtest      # matched portfolios
PYTHONPATH=src python -m epo_project.evaluation    # performance and bootstrap intervals
```

`python report/build.py` regenerates the paper's 17 figures and 15 tables and compiles `report/build/main.pdf` (needs a TeX distribution with `latexmk`). Accounting and timing conventions are in [output/design_decisions.md](output/design_decisions.md); manifests in `output/` record input, code and output hashes.

## Data and reference

Monthly value-weighted 49 Industry Portfolios and the Fama/French risk-free rate, from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) (CRSP vintage 202608).

Pedersen, L. H., Babu, A. and Levine, A. (2021). Enhanced Portfolio Optimization. *Financial Analysts Journal*, 77(2), 124–151. [doi:10.1080/0015198X.2020.1854543](https://doi.org/10.1080/0015198X.2020.1854543). The copy in `doc/` is distributed under CC BY-NC-ND 4.0; that license covers the paper only. Provenance is in [doc/README.md](doc/README.md).
