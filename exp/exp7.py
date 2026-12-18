"""Experiment 7: recursive feasibility of robust lower / upper systems on a tree (Sec. 3.5, Thm 3.5, Example 3.1, (3.30)-(3.33)).

Run: python -m exp.exp7 [--n-markets N]
"""
import argparse
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from data.generate_synthetic import example31_market, random_rectangular_family, random_tree_claim, random_tree_market
from src import config
from src import tree_robust as tr
from src.report import save_summary
from src.tree import TreeMarket, all_nodes, date, initial_nodes, subtree, succ
from src.tree_cps import cps_from_dual, strategy_cost_value
from src.tree_lp import find_tree_arbitrage, strictly_positive_dual

TOL = config.TOL_FEAS


def example31() -> Dict[str, float]:
    """Example 3.1: date-1 lower/upper expectations, lower system exists, no upper system, (-1,1,1) is an arbitrage."""
    mkt = example31_market()
    kernels = tr.example31_kernels()
    L, U = tr.minimal_processes(mkt, kernels)
    nodes1 = [b for b in all_nodes(2, 2) if date(b) == 1]
    lower_e = np.array([tr.conditional_expectation(kernels, 2, b, L, upper=False) for b in nodes1])
    upper_e = np.array([tr.conditional_expectation(kernels, 2, b, U, upper=True) for b in nodes1])
    ft = tr.feasibility_tests(mkt, L, U)
    S_lower = {b: (mkt.bid[b].copy() if date(b) == 2 else np.full(2, config.EX31_SPREAD[1])) for b in all_nodes(2, 2)}
    h = np.array(config.EX31_PORTFOLIO)
    costs, payoffs, arb = [], [], []
    for a in initial_nodes(2):
        levels = subtree(a, 2, 2)
        strat = {"h0": {b: h[0] for lev in levels for b in lev}, "h": {b: h[1:].copy() for lev in levels for b in lev}}
        c0, V = strategy_cost_value(mkt, a, strat, constrained=True)
        costs.append(c0)
        payoffs += list(V.values())
        arb.append(find_tree_arbitrage(mkt, a, constrained=True) is not None)
    return {
        "lower_expectation_date1_max": float(lower_e.max()), "lower_expectation_date1_min": float(lower_e.min()),
        "upper_expectation_date1_max": float(upper_e.max()), "upper_expectation_date1_min": float(upper_e.min()),
        "U_date1_minus_ask": float(max(U[b].max() for b in nodes1) - config.EX31_SPREAD[1]),
        "lower_feasible_test": float(ft["lower_feasible"]), "upper_feasible_test": float(ft["upper_feasible"]),
        "lower_system_constant_0.50_valid": float(tr.system_is_valid(mkt, kernels, S_lower, "lower")),
        "lower_exists_lp": float(tr.system_exists_lp(mkt, kernels, "lower")),
        "upper_exists_lp": float(tr.system_exists_lp(mkt, kernels, "upper")),
        "portfolio_cost_C0_max_abs": float(np.abs(costs).max()),
        "portfolio_payoff_min": float(min(payoffs)), "portfolio_payoff_max": float(max(payoffs)),
        "constrained_arbitrage_found_all_initial_nodes": float(all(arb)),
    }


def pasted_cps_kernels(mkt: TreeMarket) -> Optional[Tuple[tr.Kernels, Dict]]:
    """Singleton family {Qhat} of Cor. 3.1 from supermartingale CPS on every initial subtree; None if NA^+ fails."""
    kernel, S = {}, {}
    for a in initial_nodes(mkt.K):
        if find_tree_arbitrage(mkt, a, constrained=True) is not None:
            return None
        _, z = strictly_positive_dual(mkt, a, constrained=True)
        cps = cps_from_dual(mkt, a, z, constrained=True)
        kernel.update(cps["kernel"])
        S.update(cps["S"])
    return tr.singleton_kernels(kernel), S


def check_family(rng: np.random.Generator, mkt: TreeMarket, kernels: tr.Kernels, identical: bool) -> Dict[str, object]:
    """Thm 3.5 (recursions vs LP), (3.32), tower identities, (3.33) and the obstruction inequality on one family."""
    K, T = mkt.K, mkt.T
    L, U = tr.minimal_processes(mkt, kernels)
    ft = tr.feasibility_tests(mkt, L, U)
    rec: Dict[str, object] = {"K": K, "T": T, "identical": identical, **ft}
    rec["slack_form_agrees_upper"] = (not ft["lower_feasible"]) or tr.slack_form_upper_feasible(mkt, L, U) == ft["upper_feasible"]
    rec["upper_implies_lower"] = (not ft["upper_feasible"]) or ft["lower_feasible"]
    for kind, S, ok in (("lower", L, ft["lower_feasible"]), ("upper", U, ft["upper_feasible"])):
        lp = tr.system_exists_lp(mkt, kernels, kind)
        rec[f"{kind}_lp_checked"] = lp is not None
        rec[f"{kind}_lp_agrees"] = lp is None or lp == ok
        rec[f"{kind}_process_valid"] = (not ok) or tr.system_is_valid(mkt, kernels, S, kind)
    agree = tr.agreement_condition(mkt, kernels, L)
    gap = tr.max_gap(L, U)
    rec.update({"agreement_33": agree, "L_equals_U": gap <= TOL, "agreement_iff_L_equals_U": agree == (gap <= TOL), "gap": gap})
    a = initial_nodes(K)[0]
    X = random_tree_claim(rng, mkt, scale=1.0)
    for name, upper in (("tower_upper", True), ("tower_lower", False)):
        nested = tr.nested_expectation(kernels, K, T, a, X, upper)
        direct = tr.direct_expectation(kernels, K, T, a, X, upper)
        rec[f"{name}_checked"] = direct is not None
        rec[f"{name}_ok"] = direct is None or abs(nested - direct) <= TOL
    worst = np.inf
    for b in all_nodes(K, T - 1):
        S = {c: rng.uniform(mkt.bid[c], mkt.ask[c]) for c in succ(b, K)}
        for _ in range(10):
            h = np.abs(rng.standard_normal(mkt.M))
            worst = min(worst, tr.obstruction_inequality(kernels, K, b, S, h)["gap"])
    rec["obstruction_min_gap"] = worst
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-markets", type=int, default=config.EXP7_N_FAMILIES)
    args = ap.parse_args()
    rng = np.random.default_rng(config.SEED + 7)
    ex = example31()
    recs, cor = [], []
    for i in range(args.n_markets):
        mkt = random_tree_market(rng)
        identical = i % 4 == 0
        recs.append(check_family(rng, mkt, random_rectangular_family(rng, mkt.K, mkt.T, identical=identical), identical))
        pasted = pasted_cps_kernels(mkt)
        if pasted is not None:
            kern, S = pasted
            Ls, Us = tr.minimal_processes(mkt, kern)
            cor.append(tr.system_is_valid(mkt, kern, S, "lower") and tr.feasibility_tests(mkt, Ls, Us)["lower_feasible"])
    df = pd.DataFrame(recs)
    het, ident = df[~df.identical], df[df.identical]
    metrics = {
        "example31": ex, "n_families": len(df), "n_identical_families": len(ident),
        "n_lower_feasible": int(df.lower_feasible.sum()), "n_upper_feasible": int(df.upper_feasible.sum()),
        "n_lower_but_not_upper": int((df.lower_feasible & ~df.upper_feasible).sum()),
        "ordering_bid_le_L_le_U_holds": int(df.ordering.sum()),
        "upper_implies_lower_holds": int(df.upper_implies_lower.sum()),
        "slack_form_32_agrees": int(df.slack_form_agrees_upper.sum()),
        "lower_lp_checked": int(df.lower_lp_checked.sum()), "lower_lp_agrees": int(df.lower_lp_agrees.sum()),
        "upper_lp_checked": int(df.upper_lp_checked.sum()), "upper_lp_agrees": int(df.upper_lp_agrees.sum()),
        "lower_process_valid_when_feasible": int(df.lower_process_valid.sum()),
        "upper_process_valid_when_feasible": int(df.upper_process_valid.sum()),
        "tower_upper_checked": int(df.tower_upper_checked.sum()), "tower_upper_ok": int(df.tower_upper_ok.sum()),
        "tower_lower_checked": int(df.tower_lower_checked.sum()), "tower_lower_ok": int(df.tower_lower_ok.sum()),
        "agreement_iff_L_equals_U": int(df.agreement_iff_L_equals_U.sum()),
        "identical_families_agreement_holds": int(ident.agreement_33.sum()),
        "identical_families_L_equals_U": int(ident.L_equals_U.sum()),
        "heterogeneous_families": len(het), "heterogeneous_agreement_holds": int(het.agreement_33.sum()),
        "heterogeneous_mean_gap": float(het.gap.mean()), "heterogeneous_max_gap": float(het.gap.max()),
        "heterogeneous_positive_gap": int((het.gap > TOL).sum()),
        "cor31_markets_NA_plus": len(cor), "cor31_lower_system_holds": int(sum(cor)),
        "obstruction_min_gap": float(df.obstruction_min_gap.min()),
    }
    table = df.groupby(["K", "T", "identical"]).agg(
        n=("gap", "size"), lower=("lower_feasible", "sum"), upper=("upper_feasible", "sum"),
        agreement=("agreement_33", "sum"), mean_gap=("gap", "mean")).reset_index()
    save_summary("exp7", metrics, table)
    print(metrics)


if __name__ == "__main__":
    main()
