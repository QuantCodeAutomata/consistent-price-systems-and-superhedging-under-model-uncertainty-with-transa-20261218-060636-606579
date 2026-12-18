# Results

Paper: Wenqing Zhang and Lin Zhang, *Consistent price systems and superhedging under model uncertainty with
transaction costs and short-sale constraints*, arXiv:2608.21873v2 [q-fin.MF], 17 Dec 2026.

The paper is theoretical and reports no numerical results. Every experiment therefore checks, on randomly generated
finite markets (synthetic data only, no market data), that the statements of the theorems hold. Verdict rule: a
statement is "reproduced" if it holds in all tested cases (counts equal the number of cases checked) and, for
numerical identities, to the tolerances `TOL_FEAS = 1e-7`, `TOL_DUALITY = 1e-6` (`src/config.py`); the Example
values are compared with the values printed in the paper. Metrics are in `results/exp<N>_metrics.json`, tables in
`results/exp<N>_table.csv`, figures in `results/exp1_primal_vs_dual.png`, `exp2_primal_vs_dual.png`,
`exp5_primal_vs_dual.png`, `exp6_constrained_vs_unconstrained.png`.

## Single-period FTAP and superhedging duality, unconstrained (Lemma 2.1, Theorems 2.1-2.2) — `python -m exp.exp1`

Setup: 1500 random markets (K in 2..8, M in 1..3; 500 with the proportional-cost spread, 1000 with random spreads),
5600 random cash claims on arbitrage-free markets.

| Metric | Paper | Result | Verdict |
|---|---|---|---|
| NA(P) iff a consistent price system exists (Thm 2.1) | equivalence | 1500/1500 agree (1120 NA, 380 arbitrage) | reproduced |
| Arbitrage LP strategy is a valid arbitrage under P | exists when NA fails | 380/380 | reproduced |
| Cone-separation (C ∩ R_+^{K+1} = {0}) agrees with NA | equivalence | 1500/1500 | reproduced |
| Separating functional gives a valid full-support CPS | exists under NA | 1120/1120, min Q = 2.8e-3 | reproduced |
| Primal = dual superhedging cost (Thm 2.2) | equality | max gap 2.0e-14 over 5600 claims | reproduced |
| Full-support supremum equals the optimum (mixing, eps-lower bounds) | equality in the limit | feasible in 1120/1120 markets; max deviation 4.5e-5 at the smallest eps | reproduced |
| Lemma 2.1 positivity conditions coincide | equivalence | 500/500 | reproduced |
| Price band, pi_upper = pi_sup | equality | 1120/1120 | reproduced |

## Single-period constrained FTAP and duality (Theorems 2.3-2.4) — `python -m exp.exp2`

Setup: 1500 random markets (M <= 2), 6580 claims on NA^+ markets.

| Metric | Paper | Result | Verdict |
|---|---|---|---|
| NA^+(P) iff a supermartingale CPS exists (Thm 2.3) | equivalence | 1500/1500 (1316 NA^+, 184 arbitrage) | reproduced |
| Constructive pair S*(0)=ask, S*(1)=bid is a valid CPS | whenever NA^+ | 1316/1316 | reproduced |
| Primal = dual constrained cost (Thm 2.4) | equality | max gap 3.7e-14 | reproduced |
| Full-support supremum equals the optimum | equality in the limit | 1316/1316; max deviation 6.7e-5 | reproduced |
| NA implies NA^+; pi_sup,+ >= pi_sup | ordering | 1500/1500 and 1104/1104 markets | reproduced |
| NA^+ without NA | possible | 212 markets | consistent with the paper |

## Robust Q-lower and Q-upper systems; Example 2.1 — `python -m exp.exp3`

| Metric | Paper | Result | Verdict |
|---|---|---|---|
| Example 2.1: inf_Q E_Q[S_1*(1)] | 0.1 | 0.1 | reproduced |
| Example 2.1: lower system with S*(0)=0.50 | exists | exists (LP and direct check) | reproduced |
| Example 2.1: C(0) of h=(-1,1,1) | 0 | 0 | reproduced |
| Example 2.1: V^+(1) in both states | 0.3 | 0.3 | reproduced |
| Example 2.1: no Q-upper system (sup_Q E_Q = 1.2 > 0.50) | none | none (LP) | reproduced |
| Cor. 2.1: NA^+ gives a lower system for the singleton family | holds | 1286/1286 | reproduced |
| Thm 2.5: upper system implies NA^+ | holds | 0 counterexamples; 897 upper systems | reproduced |
| Upper implies lower | holds | 1500/1500 | reproduced |
| Lower system with a constrained arbitrage | possible | 10 random markets (plus Example 2.1) | consistent with the paper |
| Obstruction inequality inf_Q E_Q[sum h S*] >= sum h inf_Q E_Q[S*] | holds | 30000/30000 pairs (largest gap 1.74) | reproduced |

## Multi-period FTAP on a finite tree (Theorem 3.1, Lemma 3.1, Remark 3.2) — `python -m exp.exp4`

Setup: 400 random trees (K in {2,3}, T in {1,2,3}, M in {1,2}), 987 initial nodes; 385 trees have a node with zero
spread (no efficient friction).

| Metric | Paper | Result | Verdict |
|---|---|---|---|
| NA(P) iff a multi-period CPS exists (Thm 3.1) | equivalence | 987/987 initial nodes, 400/400 markets (547 NA nodes, 440 arbitrage nodes) | reproduced |
| Arbitrage strategies valid | exist when NA fails | 440/440 | reproduced |
| Dual process Z (Lemma 3.1) valid: Z_0>0, R-martingales, spread inequalities, Bayes' formula | holds | 547/547 | reproduced |
| Remark 3.2: martingale shadow prices lie in K~*_t | holds | 547/547 | reproduced |
| Recursion (3.9)-(3.10) vs LP membership test | same set | 17692/17692 points | reproduced |
| Shadow value W* is a Q-supermartingale with W*(0) <= C(0), V(T) <= W*(T) | holds | 547/547 nodes, worst violation 3.6e-15 | reproduced |

K~*_t is also nonempty at 161 of the 440 arbitrage nodes; the paper does not claim emptiness under arbitrage.

## Multi-period superhedging duality, unconstrained (Theorem 3.2, Appendix A.1) — `python -m exp.exp5`

Setup: 400 random NA trees (from 1106 generated, filtered by the NA test), 3135 (initial node, claim) pairs.

| Metric | Paper | Result | Verdict |
|---|---|---|---|
| Primal (A.1) = dual (A.2) at every initial node | equality | max gap 2.9e-14 | reproduced |
| Dual objective = E_Q[X given A_a] for the recovered CPS | equality | 3135/3135 | reproduced |
| Mixed (epsilon) systems are valid full-support CPS | holds | 3135/3135 | reproduced |
| Value under epsilon-mixing approaches the optimum | convergence | monotone in eps in 3135/3135; deviation 8.6e-4 at the smallest eps | reproduced |
| Full-support sup with all terminal weights >= 1e-3 of the largest attainable minimum weight | equals the optimum in the limit | max gap 8.1e-3 | reproduced (limit not attained at a finite weight bound) |
| Global pasting, identity (3.20) | holds | 400/400 markets | reproduced |
| Valuation band (3.21): lower <= upper = pi_sup | holds | 3135/3135 | reproduced |

## Multi-period constrained superhedging duality (Theorems 3.3-3.4, Lemma 3.2, Appendix A.2) — `python -m exp.exp6`

Setup: 400 random constrained trees (T in {2,3}), 997 initial nodes, 1431 (node, claim) pairs on NA^+ nodes.

| Metric | Paper | Result | Verdict |
|---|---|---|---|
| NA^+(P) iff a supermartingale CPS exists (Thm 3.3) | equivalence | 997/997 nodes, 400/400 markets (686 NA^+, 311 arbitrage) | reproduced |
| Constrained arbitrage strategies valid | exist when NA^+ fails | 311/311 | reproduced |
| Constrained primal (A.3) = dual | equality | max gap 1.7e-14 | reproduced |
| Initial max-adjustment preserves the dual constraints and the objective | holds | 1431/1431 (raised at 757 nodes) | reproduced |
| Recovered (Q, S*) is a full-support supermartingale CPS | holds | 1431/1431 | reproduced |
| Lemma 3.2 process Z valid | holds | 686/686 | reproduced |
| Global pasting (3.28) | holds | 186/186 NA^+ markets | reproduced |
| pi^{sup,+} >= pi^sup | ordering | 1431/1431 pairs (strict at 742) | reproduced |
| Full-support sup with terminal weights >= 1e-3 of the largest attainable minimum weight | equals the optimum in the limit | max gap 7.5e-3 | reproduced (limit not attained at a finite weight bound) |

## Recursive robust lower and upper systems; Example 3.1; agreement condition (Theorem 3.5, Corollary 3.1, (3.29)-(3.33)) — `python -m exp.exp7`

| Metric | Paper | Result | Verdict |
|---|---|---|---|
| Example 3.1: lower conditional expectation at date 1 | 0.21 | 0.21 | reproduced |
| Example 3.1: upper conditional expectation at date 1 | 1.09 | 1.09 | reproduced |
| Example 3.1: lower system (constant 0.50) exists | yes | yes (test and LP) | reproduced |
| Example 3.1: upper system exists | no | no (U exceeds the ask by 0.59; LP infeasible) | reproduced |
| Example 3.1: C(0), V^+(2) of (-1,1,1) | 0, 0.30 on every path | 0, 0.30 | reproduced |
| Thm 3.5: feasibility tests match LP existence | iff | lower 246/246 checked, upper 400/400 | reproduced |
| bid <= L <= U | holds | 400/400 | reproduced |
| Slack form (3.32) | iff | 400/400 | reproduced |
| Tower identities under rectangularity | hold | 349/349 for each of the lower and upper expectations (400/400 families passed) | reproduced |
| Agreement condition (3.33) iff L = U | iff | 400/400 | reproduced |
| Identical transition kernels give L = U | holds | 100/100 | reproduced |
| Heterogeneous families | gap Delta = U - L can be positive | positive in 297/300, mean 0.51, max 2.28 | consistent with the paper |
| Cor. 3.1 (NA^+ gives a lower system) | holds | 237/237 | reproduced |
| Obstruction inequality | holds | minimum gap -1.8e-15 (zero within rounding) | reproduced |

## Deviations from the paper

- Data: the paper gives no numerical instances other than Examples 2.1 and 3.1 (reproduced with the paper's values).
  All other markets are random; the distributions (number of states, assets, price ranges, volatilities, drifts,
  spreads, size of the families P and Q, kernel widths, zero-spread probability) are choices of this
  implementation, listed in `src/config.py`; the paper does not specify them. Market sampling includes both
  arbitrage-free and arbitrage-containing cases. The family P of physical measures is sampled so that the union of
  supports covers all states, condition (2.2)/(3.2).
- Tolerances for LP feasibility, duality equality and strict positivity are not specified in the paper; values are in
  `src/config.py`.
- Strict positivity of Q is verified by lower bounds on the state weights (single-period: epsilon-mixing grid
  `MIXING_EPS`; multi-period: terminal weights bounded below by a fraction `TMIN_FRACTION = 1e-3` of the largest
  attainable minimum weight). The suprema over full-support systems are therefore reported as deviations from the
  optimum at these finite bounds (max 8.1e-3 in exp5 and 7.5e-3 in exp6); the paper's statement is the limit.
- Lower bound pi_0(X) of the valuation band (3.21) is computed by a separate LP minimising E_Q[X given A_a] over the
  dual constraint set; the paper does not state this LP.
- The vertex-based polytope computation of the modified cones (3.9)-(3.10) is implemented for M <= 2, as in the
  experiment design.
- The initial distribution used for global pasting is a strictly positive distribution chosen by the implementation;
  the paper allows any.
- Robust families on trees (exp7) are rectangular families given by per-node probability intervals; the one-step
  infimum/supremum are computed by LP and checked against vertex enumeration capped at `EXP7_MAX_VERTEX_COMBOS`.

## Not reproduced

Nothing to report: all selected experiments were run in their full configuration. The paper's statements about the
converse of Theorem 2.5 are not asserted by the paper (sufficiency only), and none is tested.
