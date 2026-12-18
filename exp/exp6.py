"""Experiment 6: constrained multi-period FTAP and superhedging duality (Thms 3.3, 3.4, Lemma 3.2, Appendix A.2).

Run: python -m exp.exp6 [--n-markets N]
"""
import argparse
from typing import Dict

import numpy as np
import pandas as pd

from data.generate_synthetic import random_tree_claim, random_tree_market
from src import config
from src.report import save_summary, scatter_plot
from src.tree import TreeMarket, initial_nodes, terminal_nodes, succ
from src.tree_cps import (cps_from_dual, cps_violations, random_strategy, shadow_value_violations,
                          z_process_violations)
from src.tree_lp import (adjust_initial, find_tree_arbitrage, mix, strictly_positive_dual, superhedge_dual,
                         superhedge_primal, terminal_expectation)

TOL = config.TOL_FEAS


def cps_ok(mkt: TreeMarket, a, z) -> bool:
    """Valid supermartingale consistent price system (Def. 3.3) recovered from the dual process z."""
    v = cps_violations(mkt, a, cps_from_dual(mkt, a, z, constrained=True), constrained=True)
    return v["min_terminal_mass"] > 0 and max(v["spread"], v["martingale"], v["kernel_rows"], v["total_mass_error"]) <= TOL


def check_nodes_arbitrage(rng: np.random.Generator, mkt: TreeMarket, a) -> Dict[str, object]:
    """Thm 3.3 (NA^+ iff supermartingale CPS), Lemma 3.2, shadow-value supermartingale, hierarchy NA => NA^+."""
    arb = find_tree_arbitrage(mkt, a, constrained=True)
    t_star, z = strictly_positive_dual(mkt, a, constrained=True)
    na_plus = arb is None
    rec: Dict[str, object] = {"na_plus": na_plus, "thm33_agree": na_plus == (t_star > config.MIN_Q_POSITIVE),
                              "na": find_tree_arbitrage(mkt, a) is None}
    rec["hierarchy_ok"] = (not rec["na"]) or na_plus  # M_T subset M_T^+  <=>  NA(P) implies NA^+(P)
    if not na_plus:
        rec["arb_valid"] = arb["C0"] <= TOL and min(arb["V"].values()) >= -TOL and sum(arb["V"].values()) > 0.5
        return rec
    rec["cps_valid"] = cps_ok(mkt, a, z)
    zv = z_process_violations(mkt, a, adjust_initial(mkt, a, z), constrained=True)
    rec["lemma32_valid"] = zv["min_Z0"] > 0 and max(zv["martingale_Z0"], zv["martingale_Zm"], zv["spread"], zv["density_mean_error"]) <= TOL
    cps = cps_from_dual(mkt, a, z, constrained=True)
    worst = 0.0
    for _ in range(config.EXP4_N_STRATEGIES):
        sv = shadow_value_violations(mkt, a, cps, random_strategy(rng, mkt, a, constrained=True), constrained=True)
        worst = max(worst, *sv.values())
    rec["shadow_value_worst"] = worst
    return rec


def check_claim(mkt: TreeMarket, a, X: Dict, z_plus, t_star: float) -> Dict[str, object]:
    """Thm 3.4 at one initial node: primal (A.3) = dual, initial adjustment, epsilon-mixing, ordering vs unconstrained."""
    pr = superhedge_primal(mkt, a, X, constrained=True)
    du, z = superhedge_dual(mkt, a, X, constrained=True)
    assert pr.ok and du.ok
    # Appendix A.2 adjustment, exercised on the dual process whose initial risky price is lowered to the smallest
    # value allowed by the supermartingale flow inequality at the initial node
    zlow = mix(z, z_plus, config.MIXING_EPS[-1])  # full-support process
    zlow["zm"][a] = sum(zlow["zm"][c] for c in succ(a, mkt.K))
    zadj = adjust_initial(mkt, a, zlow)
    raised = bool(np.any(zadj["zm"][a] > zlow["zm"][a] + 1e-12))
    z0a = zlow["z0"][a]
    adj_ok = bool(np.all(zadj["zm"][a] <= mkt.ask[a] * z0a + TOL) and np.all(zadj["zm"][a] >= mkt.bid[a] * z0a - TOL)
                  and np.all(zadj["zm"][a] >= sum(zadj["zm"][c] for c in succ(a, mkt.K)) - TOL)
                  and abs(terminal_expectation(zadj, X, a, mkt.T) - terminal_expectation(zlow, X, a, mkt.T)) <= TOL
                  and cps_ok(mkt, a, zlow))  # cps_from_dual applies the adjustment before checking
    mix_ok = []
    for eps in config.MIXING_EPS:
        zm = mix(z, z_plus, eps)
        mix_ok.append(cps_ok(mkt, a, zm))
    du_pos, _ = superhedge_dual(mkt, a, X, constrained=True, tmin=config.TMIN_FRACTION * t_star)
    un = superhedge_primal(mkt, a, X)
    pi_unc = un.value if un.ok else float("-inf")  # unconstrained market with arbitrage: cost unbounded below
    return {"primal": pr.value, "dual": du.value, "gap": abs(pr.value - du.value), "raised": raised, "adjust_ok": adj_ok,
            "mixing_cps_valid": all(mix_ok), "tmin_value_gap": abs(du_pos.value - du.value) if du_pos.ok else float("nan"),
            "pi_unconstrained": pi_unc, "order_ok": pr.value >= pi_unc - TOL,
            "unconstrained_finite": un.ok, "strictly_above": bool(pr.value > pi_unc + 1e-7), "zmix": mix(z, z_plus, config.MIXING_EPS[-1])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-markets", type=int, default=config.EXP6_N_MARKETS)
    args = ap.parse_args()
    rng = np.random.default_rng(config.SEED + 6)
    arb_recs, claim_recs, mk_recs = [], [], []
    for _ in range(args.n_markets):
        mkt = random_tree_market(rng, t_choices=config.EXP6_T_CHOICES)
        inits = initial_nodes(mkt.K)
        node_recs = [check_nodes_arbitrage(rng, mkt, a) for a in inits]
        arb_recs += [{**r, "K": mkt.K, "T": mkt.T} for r in node_recs]
        na_plus_market = all(r["na_plus"] for r in node_recs)
        glob_ok = True
        if na_plus_market:
            mu = rng.dirichlet(np.ones(len(inits)))
            for _ in range(config.EXP6_N_CLAIMS):
                X = random_tree_claim(rng, mkt)
                mass, dev = 0.0, []
                for a, w in zip(inits, mu):
                    t_star, z_plus = strictly_positive_dual(mkt, a, constrained=True)
                    r = check_claim(mkt, a, X, z_plus, t_star)
                    zm = r.pop("zmix")
                    term = terminal_nodes(a, mkt.K, mkt.T)
                    mass += w * sum(zm["z0"][b] for b in term)
                    glob_ok &= min(w * zm["z0"][b] for b in term) > 0
                    dev.append(abs(terminal_expectation(zm, X, a, mkt.T) - r["dual"]))
                    claim_recs.append({**r, "K": mkt.K, "T": mkt.T})
                glob_ok &= abs(mass - 1.0) <= TOL and max(dev) <= config.MIXING_EPS[-1] * config.EXP5_CLAIM_SCALE * 20
        mk_recs.append({"K": mkt.K, "T": mkt.T, "na_plus": na_plus_market, "global_ok": glob_ok,
                        "thm33_market_agree": all(r["thm33_agree"] for r in node_recs)})
    ar, cl, mk = pd.DataFrame(arb_recs), pd.DataFrame(claim_recs), pd.DataFrame(mk_recs)
    npl = ar[ar.na_plus]
    metrics = {
        "n_markets": len(mk), "n_markets_NA_plus": int(mk.na_plus.sum()), "n_markets_constrained_arbitrage": int((~mk.na_plus).sum()),
        "n_initial_nodes": len(ar), "n_nodes_NA_plus": len(npl), "n_nodes_constrained_arbitrage": int((~ar.na_plus).sum()),
        "n_nodes_NA_unconstrained": int(ar.na.sum()),
        "thm33_node_agreement": int(ar.thm33_agree.sum()), "thm33_market_agreement": int(mk.thm33_market_agree.sum()),
        "constrained_arbitrage_strategies_valid": int(ar.arb_valid.dropna().astype(int).sum()),
        "supermartingale_cps_valid": int(npl.cps_valid.astype(int).sum()),
        "lemma32_Z_valid": int(npl.lemma32_valid.astype(int).sum()),
        "hierarchy_NA_implies_NA_plus_nodes": int(ar.hierarchy_ok.sum()),
        "nodes_NA_plus_but_not_NA": int((ar.na_plus & ~ar.na).sum()),
        "shadow_value_worst_violation": float(npl.shadow_value_worst.max()),
        "claims_nodes_checked": len(cl), "max_primal_dual_gap": float(cl.gap.max()),
        "initial_adjustment_raised_nodes": int(cl.raised.sum()), "initial_adjustment_valid": int(cl.adjust_ok.sum()),
        "mixing_supermartingale_cps_valid": int(cl.mixing_cps_valid.sum()),
        "max_tmin_value_gap": float(np.nanmax(cl.tmin_value_gap)), "tmin_fraction_of_t_star": config.TMIN_FRACTION,
        "global_pasting_ok_markets": int(mk[mk.na_plus].global_ok.sum()),
        "ordering_pi_plus_ge_pi_nodes": int(cl.order_ok.sum()),
        "ordering_checked_with_finite_unconstrained_cost": int(cl.unconstrained_finite.sum()),
        "ordering_strict_nodes": int((cl.strictly_above & cl.unconstrained_finite).sum()),
    }
    table = mk.groupby(["K", "T"]).agg(n=("na_plus", "size"), n_NA_plus=("na_plus", "sum"),
                                       thm33_agree=("thm33_market_agree", "sum")).reset_index()
    save_summary("exp6", metrics, table)
    fin = cl[cl.unconstrained_finite]
    scatter_plot("exp6_constrained_vs_unconstrained", fin.pi_unconstrained, fin.primal, "unconstrained superhedging cost",
                 "constrained superhedging cost", "Thm 3.4: pi^{sup,+} >= pi^{sup}")
    print(metrics)


if __name__ == "__main__":
    main()
