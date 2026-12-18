# Consistent price systems and superhedging under model uncertainty with transaction costs and short-sale constraints

Paper: Wenqing Zhang and Lin Zhang, *Consistent price systems and superhedging under model uncertainty with
transaction costs and short-sale constraints*, arXiv:2608.21873v2 [q-fin.MF], 17 Dec 2026.

The paper studies finite-state, discrete-time markets with bid-ask spreads, a family of physical measures and
optional short-sale constraints. This repository verifies its results numerically on synthetic finite markets
(single-period and finite-tree multi-period), using linear programs and explicit polyhedral computations.
No market data is used.

| Experiment | Content | Paper reference |
|---|---|---|
| `exp.exp1` | Single-period FTAP and superhedging duality, unconstrained | Lemma 2.1, Thms 2.1-2.2 |
| `exp.exp2` | Single-period FTAP and duality with short-sale constraints | Thms 2.3-2.4 |
| `exp.exp3` | Robust Q-lower / Q-upper systems, Example 2.1 | Defs 2.4-2.5, Cor. 2.1, Thm 2.5, Example 2.1 |
| `exp.exp4` | Multi-period FTAP, solvency cones, backward cone recursion, dual process | Thm 3.1, Lemma 3.1, Remark 3.2, (3.9)-(3.17) |
| `exp.exp5` | Multi-period superhedging duality (Appendix A.1 LP pair) | Thm 3.2, (3.20)-(3.21), (A.1)-(A.2) |
| `exp.exp6` | Constrained multi-period duality (Appendix A.2 LP pair) | Thms 3.3-3.4, Lemma 3.2, (3.28) |
| `exp.exp7` | Recursive robust lower/upper systems, rectangular Example 3.1, agreement condition | Thm 3.5, Cor. 3.1, (3.29)-(3.33), Example 3.1 |

## Layout
- `src/` library modules (`config.py` holds all parameters); `data/generate_synthetic.py` generates the synthetic
  single-period markets; `exp/` experiment scripts; `tests/` pytest suite; `results/` aggregate metric tables,
  figures and `RESULTS.md`.

## Usage
```
pip install -r requirements.txt
python -m pytest -m "not market_data"     # tests (no market data is used)
python -m exp.exp1                        # ... likewise exp2 ... exp7 (each finishes in about a minute or less)
./reproduce.sh                            # tests and all experiments
```
Each experiment accepts `--n-markets N` (number of random markets); the defaults in `src/config.py` are the
configuration used for the reported results.
