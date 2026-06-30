# Stochastic Methods in Machine Learning — Course Labs

Notebooks exploring stochastic optimization and probabilistic approaches to
machine learning — from gradient-based and evolutionary optimizers to Bayesian
optimization, adversarial robustness and loss-landscape analysis.

> Course: **Stochastic Methods in ML** · Computer Science (ML & AI), AGH UST (2026)

## Labs

| # | Folder | Topic |
|---|---|---|
| 01 | `Lab1/`  | Sampling & synthetic data generation |
| 02 | `Lab2/`  | Gradient-descent extensions — Momentum and Adam |
| 03 | `Lab3/`  | Adversarial examples |
| 04 | `Lab4/`  | Model-based offline optimization |
| 05 | `Lab5/`  | Gradient boosting with CatBoost |
| 06 | `Lab6/`  | Bayesian optimization |
| 07 | `Lab7/`  | Visualizing the loss landscape of neural nets |
| 08 | `Lab8/`  | CMA-ES (evolution strategies) |
| 10 | `Lab10/` | Differential evolution |
| 11 | `Lab11/` | LLMs × evolutionary algorithms |
| 12 | `Lab12/` | Multi-objective portfolio optimization |
| 13 | `Lab13/` | Grokking — delayed generalization |

Many labs include animated GIFs of optimizers converging on benchmark functions
(e.g. Rosenbrock).

## Tech stack

- **Python 3**, Jupyter notebooks
- **NumPy**, **SciPy**, **Matplotlib**
- **PyTorch** — neural-network labs (adversarial examples, loss landscapes, grokking)
- **CatBoost** — gradient boosting (Lab5)
- **Optuna** / **CMA-ES** / differential-evolution and other evolutionary optimizers

## Setup

```bash
uv sync
```

## Running

```bash
uv run jupyter lab
```

Then open any `LabN/LabN.ipynb`.
