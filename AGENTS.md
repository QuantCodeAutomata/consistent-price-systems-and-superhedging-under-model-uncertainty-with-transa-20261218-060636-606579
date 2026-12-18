# Guide for coding agents

Implements numerical verification of Zhang & Zhang, "Consistent price systems and superhedging under model
uncertainty with transaction costs and short-sale constraints" (arXiv:2608.21873v2): FTAP and superhedging
duality with bid-ask spreads, single- and multi-period, with and without short-sale constraints, and robust
lower/upper systems. All data is synthetic; there is no market-data loader.

## Layout
- `src/config.py` all parameters (module-level variables with source comments; no classes or dicts).
- `src/lp.py` LP helpers; `src/single_period.py`, `src/single_period_robust.py` single-period model (Sec. 2);
  `src/tree.py`, `src/tree_lp.py`, `src/tree_cps.py`, `src/tree_robust.py` finite-tree model (Sec. 3, Appendix A);
  `src/report.py` result tables and plots.
- `data/generate_synthetic.py` synthetic markets.
- `exp/exp1.py` ... `exp/exp7.py` experiments; `tests/` pytest suite; `results/` outputs and `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest -m "not market_data"` (no market-data tests exist, so `python -m pytest` is equivalent)
- Experiments: `python -m exp.exp1` ... `python -m exp.exp7`; the defaults are the full configuration
  (each experiment is small; there is no reduced configuration). `./reproduce.sh` runs everything.

## Conventions
- Parameters only in `src/config.py`; synthetic data only via `data/generate_synthetic.py`.
- Experiments call the `src/` functions as written and add no private generators.
- Never commit date-indexed series or `.html` files; `results/` holds aggregate tables and `.png` figures only.
- If market data is ever added, API keys go only in an uncommitted `.env`.
- Rerunning an experiment overwrites its files in `results/`; numbers and verdicts in `results/RESULTS.md` must be
  checked against the new files and updated by hand.
