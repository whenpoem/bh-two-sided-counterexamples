# Counterexamples to FDR control of the Benjamini–Hochberg procedure under two-sided Gaussian dependence

Code and numerical output accompanying the paper *Finite-Dimensional Counterexamples to FDR Control of the Benjamini-Hochberg Procedure under Two-Sided Gaussian Dependence* (Wentao Meng, 2026, Hexagon).

In a one-factor Gaussian model with positive pairwise correlations and two-sided p-values, the paper exhibits explicit configurations in which the BH procedure has FDR above the nominal level $q$, and certifies each by a computer-assisted proof (Arb ball arithmetic plus an explicit IEEE 754 rounding-error bound). With one non-null hypothesis the smallest certified failures are $K = 237$ at $q = 0.05$, $K = 124$ at $q = 0.01$ and $K = 86$ at $q = 0.001$; with two non-nulls, $K = 220$ at $q = 0.05$.

## Layout

- `blockfdr.py` — exact FDR in the one-factor block model by leave-one-out downward recursion.
- `bhfdr.py`, `search.py`, `run_mvn4.py` — early exact/simulation code and the first parameter searches (`results/`).
- `main/cert_arb.py` — certified lower bound on the FDR (the computer-assisted proof of the main theorem).
- `main/test_cert_arb.py` — validation tests for `cert_arb.py`.
- `main/verify_upward.py` — independent exact FDR by upward recursion over $R = k$.
- `main/plan_deltas.py`, `main/deltas_*.json` — adaptive step sizes used by the certification runs.
- `main/window_dp.py`, `main/halfwindow.py`, `main/limit_window.py`, `main/limit_model.py`, `main/hw_*.py` — the analytical FDR upper bounds (window and half-window bounds) and their thresholds.
- `main/search7_general_alt.py`, `main/search8_window_fixedq.py`, `main/search8_allK.py` — searches over general Gaussian alternatives and fixed-$q$ window thresholds.
- `main/gpu_mc.py` — stratified GPU Monte Carlo cross-check (PyTorch with CUDA).
- `main/certarb_final_reaggregated.log` — full-precision outputs of all certification runs; `main/COUNTEREXAMPLES.md` (Chinese) records every counterexample and its checks.
- `*.log`, `*.jsonl` — logs of the runs reported in the paper.

## Requirements

Python 3.11 with NumPy, SciPy, Numba and `python-flint` 0.9.0 (Arb). The paper's runs used NumPy 2.4.4, SciPy 1.17.1 and Numba 0.67.0.

## Re-running the certified lower bounds

Run from `main/`. Arguments of `cert_arb.py`: $K$, $m_1$, $q$, $\mu$, $b_0$, step size, integration cutoff $Y_{\max}$, and mode (`lower` for the certified bound). Parameters are read as exact decimals or fractions. Each run must report `dropped=0`.

| Case | Arguments after `python cert_arb.py` | Certified lower bound on FDR/q | Time (8 processes) |
|---|---|---|---|
| $K=86$, $q=0.001$ | `86 1 1/1000 6.212166948980419 0.43952739322924966 5e-6 7 lower` | 1.0000358072 | about 7 min |
| $K=124$, $q=0.01$ | `124 1 1/100 5.15204 0.328745 5e-6 7 lower` | 1.0000268353 | about 9 min |
| $K=237$, $q=0.05$ | `237 1 1/20 4.640486 0.231594 1e-4 7 lower --deltas deltas_G.json` | 1.0000081574 | about 2.4 h |
| $K=220$, $q=0.05$, two non-nulls | `220 2 1/20 4.563563 0.271154 1e-4 7 lower --deltas deltas_I.json` | 1.0000101140 | about 2.0 h |
| $K=44$, $q\approx1.51\times10^{-133}$ | `44 1 1.5084e-133 48.92553491439938 0.9772385088179252 1e-4 27 lower --deltas deltas_D.json --split 0.25` | 1.0001014006 | about 2 min |

The per-cell checkpoint files written by these runs (`certarb_*.chk`, up to 125 MB each) are not included; the commands above regenerate them. `REPRODUCE_zh.md` (Chinese) gives the full list of runs, the exact-value checks and the search commands.

## AI use

The research direction was determined entirely by the author. Claude Opus 5.5 (Anthropic) conducted autonomous thought experiments, wrote the numerical code, and carried out computations. The manuscript was primarily written by the author, with Gemini 4 Neon (Google) assisting in polishing portions of the English phrasing. The author has checked and understood all proofs and computations and takes full responsibility for its content.
