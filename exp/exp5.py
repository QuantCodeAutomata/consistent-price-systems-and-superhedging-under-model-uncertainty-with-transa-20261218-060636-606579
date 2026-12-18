"""Experiment 5: multi-period superhedging duality (Thm 3.2), Appendix A.1 primal/dual pair, global pasting (3.20), band (3.21).

Run: python -m exp.exp5 [--n-markets N]
"""
import argparse
from typing import Dict

import numpy as np
import pandas as pd

from data.generate_synthetic import random_tree_claim, random_tree_market
from src import config
from src.report import save_summary, scatter_plot
from src.tree import TreeMarket, initial_nodes, terminal_nodes
from src.tree_cps import cps_from_dual, cps_violations
from src.tree_lp import mix, strictly_positive_dual, superhedge_dual, superhedge_primal, terminal_expectation, has_tree_arbitrage

TOL = config.TOL_FEAS


def check_node(mkt: TreeMarket, a, X: Dict, z_plus, t_star: float) -> Dict[str, object]:
    """Primal/dual values, epsilon-mixing, recovered (Q, S*) and the valuation band at one initial node."""
    pr = superhedge_primal(mkt, a, X)
    du, z = superhedge_dual(mkt, a, X)
    lo, z_lo = superhedge_dual(mkt, a, X, maximize=False)
    assert pr.ok and du.ok and lo.ok
    rec: Dict[str, object] = {"primal": pr.value, "dual": du.value, "gap": abs(pr.value - du.value),
                              "obj_matches_expectation": abs(terminal_expectation(z, X, a, mkt.T) - du.value) <= TOL,
                              "band_lower": lo.value, "band_ordered": lo.value <= du.value + TOL}
    full, mix_ok, cps_ok, expect_ok = [], [], [], []
    for eps in config.MIXING_EPS:
        zm = mix(z, z_plus, eps)
        cps = cps_from_dual(mkt, a, zm)
        v = cps_violations(mkt, a, cps)
        cps_ok.append(v["min_terminal_mass"] > 0 and max(v["spread"], v["martingale"], v["kernel_rows"], v["total_mass_error"]) <= TOL)
        val = terminal_expectation(zm, X, a, mkt.T)
        expect_ok.append(abs(sum(cps["mass"][b] * X[b] for b in terminal_nodes(a, mkt.K, mkt.T)) - val) <= TOL)
        full.append(abs(val - du.value))
    rec.update(mixing_cps_valid=all(cps_ok), mixing_expectation_ok=all(expect_ok),
               mixing_dev_by_eps=full, mixing_monotone=all(full[i] >= full[i + 1] - 1e-12 for i in range(len(full) - 1)),
               mixing_last_dev=full[-1])
    # Full-support suprema: bounding every terminal weight below by a small fraction of t* recovers the same value up to O(fraction)
    du_pos, _ = superhedge_dual(mkt, a, X, tmin=config.TMIN_FRACTION * t_star)
    rec["tmin_value_gap"] = abs(du_pos.value - du.value) if du_pos.ok else float("nan")
    rec["z"] = z
    return rec


def check_market(rng: np.random.Generator, mkt: TreeMarket) -> Dict[str, object]:
    """Per-node checks plus the global pasting (3.20) with a random strictly positive initial distribution."""
    inits = initial_nodes(mkt.K)
    mu = rng.dirichlet(np.ones(len(inits)))
    out: Dict[str, object] = {"nodes": [], "global_ok": True}
    for _ in range(config.EXP5_N_CLAIMS):
        X = random_tree_claim(rng, mkt)
        recs, glob_mass, glob_exp = [], 0.0, []
        for a, w in zip(inits, mu):
            t_star, z_plus = strictly_positive_dual(mkt, a)
            r = check_node(mkt, a, X, z_plus, t_star)
            eps = config.MIXING_EPS[-1]
            zm = mix(r.pop("z"), z_plus, eps)
            term = terminal_nodes(a, mkt.K, mkt.T)
            glob_mass += w * sum(zm["z0"][b] for b in term)
            q_min = min(w * zm["z0"][b] for b in term)
            glob_exp.append((w, terminal_expectation(zm, X, a, mkt.T), r["dual"], q_min))
            recs.append(r)
        ok = abs(glob_mass - 1.0) <= TOL and all(g[3] > 0 for g in glob_exp) and all(
            abs(g[1] - g[2]) <= config.MIXING_EPS[-1] * config.EXP5_CLAIM_SCALE * 20 for g in glob_exp)
        out["nodes"] += recs
        out["global_ok"] = out["global_ok"] and ok
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-markets", type=int, default=config.EXP5_N_MARKETS)
    args = ap.parse_args()
    rng = np.random.default_rng(config.SEED + 5)
    nodes, markets, tried = [], [], 0
    while len(markets) < args.n_markets:
        tried += 1
        mkt = random_tree_market(rng)
        if has_tree_arbitrage(mkt):
            continue  # Thm 3.2 assumes NA(P)
        res = check_market(rng, mkt)
        markets.append({"K": mkt.K, "T": mkt.T, "M": mkt.M, "global_ok": res["global_ok"]})
        nodes += [{**r, "K": mkt.K, "T": mkt.T} for r in res["nodes"]]
    nd, mk = pd.DataFrame(nodes), pd.DataFrame(markets)
    metrics = {
        "markets_generated": tried, "markets_NA_used": len(mk), "claims_nodes_checked": len(nd),
        "max_primal_dual_gap": float(nd.gap.max()),
        "dual_objective_equals_conditional_expectation": int(nd.obj_matches_expectation.astype(int).sum()),
        "mixing_cps_valid": int(nd.mixing_cps_valid.astype(int).sum()),
        "mixing_expectation_matches": int(nd.mixing_expectation_ok.astype(int).sum()),
        "mixing_monotone_in_eps": int(nd.mixing_monotone.astype(int).sum()),
        "mixing_eps_grid": list(config.MIXING_EPS),
        "max_mixing_deviation_at_smallest_eps": float(nd.mixing_last_dev.max()),
        "max_tmin_value_gap": float(np.nanmax(nd.tmin_value_gap)), "tmin_fraction_of_t_star": config.TMIN_FRACTION,
        "global_pasting_ok_markets": int(mk.global_ok.astype(int).sum()),
        "band_lower_le_upper": int(nd.band_ordered.astype(int).sum()),
        "band_strict_nodes": int((nd.band_lower < nd.dual - TOL).sum()),
        "max_node_dual_value_abs": float(nd.dual.abs().max()),
    }
    table = nd.groupby(["K", "T"]).agg(n=("gap", "size"), max_gap=("gap", "max"),
                                       band_ordered=("band_ordered", "sum")).reset_index()
    save_summary("exp5", metrics, table)
    scatter_plot("exp5_primal_vs_dual", nd.primal, nd.dual, "primal superhedging cost (A.1)", "dual value (A.2)",
                 "Theorem 3.2: primal vs dual at initial nodes")
    print(metrics)


if __name__ == "__main__":
    main()
