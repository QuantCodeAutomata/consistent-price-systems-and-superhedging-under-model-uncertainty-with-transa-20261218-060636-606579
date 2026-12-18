"""Experiment 4: multi-period FTAP (Thm 3.1), Lemma 3.1, modified cones (3.9)-(3.10) / Remark 3.2, shadow value (3.14)-(3.17).

Run: python -m exp.exp4 [--n-markets N]
"""
import argparse
from typing import Dict

import numpy as np
import pandas as pd

from data.generate_synthetic import random_tree_market
from src import config
from src.report import save_summary
from src.tree import TreeMarket, initial_nodes
from src.tree_cps import (cps_from_dual, cps_violations, dual_membership_lp, modified_slices, random_strategy,
                          shadow_value_violations, slice_contains, z_process_violations)
from src.tree_lp import find_tree_arbitrage, strictly_positive_dual

TOL = config.TOL_FEAS


def check_node(rng: np.random.Generator, mkt: TreeMarket, a) -> Dict[str, object]:
    """All checks of experiment 4 on the subtree of one initial node a."""
    arb = find_tree_arbitrage(mkt, a)
    t_star, z = strictly_positive_dual(mkt, a)
    has_cps = t_star > config.MIN_Q_POSITIVE
    rec: Dict[str, object] = {"K": mkt.K, "T": mkt.T, "M": mkt.M, "na": arb is None, "thm31_agree": (arb is None) == has_cps}
    if arb is not None:
        rec["arb_valid"] = arb["C0"] <= TOL and min(arb["V"].values()) >= -TOL and sum(arb["V"].values()) > 0.5
    slices = modified_slices(mkt, a)
    memb_total = memb_agree = 0
    for _ in range(config.EXP4_N_MEMBERSHIP_POINTS):  # K~* membership: polytope recursion vs LP test at the initial node
        s = rng.uniform(mkt.bid[a], mkt.ask[a]) if rng.random() < 0.7 else rng.uniform(0.2, 2.0, mkt.M)
        in_box = bool(np.all(s >= mkt.bid[a] - 1e-9) and np.all(s <= mkt.ask[a] + 1e-9))
        if not in_box:
            continue
        memb_total += 1
        memb_agree += int(slice_contains(slices[a], s) == dual_membership_lp(mkt, a, a, s) if len(slices[a]) else
                          not dual_membership_lp(mkt, a, a, s))
    rec.update(memb_total=memb_total, memb_agree=memb_agree)
    rec["Ktilde_nonempty"] = len(slices[a]) > 0
    if arb is None:
        cps = cps_from_dual(mkt, a, z)
        v = cps_violations(mkt, a, cps)
        rec["cps_valid"] = v["min_terminal_mass"] > 0 and max(v["spread"], v["martingale"], v["kernel_rows"], v["total_mass_error"]) <= TOL
        rec["min_terminal_mass"] = v["min_terminal_mass"]
        zv = z_process_violations(mkt, a, z)
        rec["z_valid"] = zv["min_Z0"] > 0 and max(zv["martingale_Z0"], zv["martingale_Zm"], zv["spread"], zv["density_mean_error"]) <= TOL
        rec["remark32"] = all(slice_contains(slices[b], cps["S"][b]) for b in cps["S"])
        worst = {"supermartingale": 0.0, "initial": 0.0, "terminal": 0.0}
        for _ in range(config.EXP4_N_STRATEGIES):
            sv = shadow_value_violations(mkt, a, cps, random_strategy(rng, mkt, a))
            worst = {k: max(worst[k], sv[k]) for k in worst}
        rec["shadow_value_ok"] = max(worst.values()) <= TOL
        rec["shadow_value_worst"] = max(worst.values())
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-markets", type=int, default=config.EXP4_N_MARKETS)
    args = ap.parse_args()
    rng = np.random.default_rng(config.SEED + 4)
    node_recs, mk_recs = [], []
    for _ in range(args.n_markets):
        mkt = random_tree_market(rng)
        recs = [check_node(rng, mkt, a) for a in initial_nodes(mkt.K)]
        node_recs += recs
        zero_spread = any(np.any(mkt.ask[n] - mkt.bid[n] <= 1e-12) for n in mkt.bid)
        mk_recs.append({"K": mkt.K, "T": mkt.T, "na_market": all(r["na"] for r in recs),
                        "thm31_market_agree": all(r["thm31_agree"] for r in recs), "zero_spread_node": zero_spread})
    nd, mk = pd.DataFrame(node_recs), pd.DataFrame(mk_recs)
    na = nd[nd.na]
    metrics = {
        "n_markets": len(mk), "n_markets_NA": int(mk.na_market.sum()), "n_markets_with_arbitrage": int((~mk.na_market).sum()),
        "n_markets_with_zero_spread_node": int(mk.zero_spread_node.sum()),
        "n_initial_nodes": len(nd), "n_nodes_NA": len(na),
        "thm31_node_agreement": int(nd.thm31_agree.sum()), "thm31_market_agreement": int(mk.thm31_market_agree.sum()),
        "arbitrage_strategies_valid": int(nd.arb_valid.dropna().astype(int).sum()), "n_arbitrage_nodes": int((~nd.na).sum()),
        "cps_valid": int(na.cps_valid.astype(int).sum()), "z_process_valid": int(na.z_valid.astype(int).sum()),
        "min_terminal_mass_over_nodes": float(na.min_terminal_mass.min()),
        "remark32_holds": int(na.remark32.astype(int).sum()),
        "membership_points": int(nd.memb_total.sum()), "membership_agree": int(nd.memb_agree.sum()),
        "Ktilde_nonempty_at_NA_nodes": int(na.Ktilde_nonempty.sum()),
        "Ktilde_nonempty_at_arbitrage_nodes": int(nd[~nd.na].Ktilde_nonempty.sum()),
        "shadow_value_ok_nodes": int(na.shadow_value_ok.astype(int).sum()), "shadow_value_worst_violation": float(na.shadow_value_worst.max()),
        "n_random_strategies": int(len(na) * config.EXP4_N_STRATEGIES),
    }
    table = mk.groupby(["K", "T"]).agg(n=("na_market", "size"), n_NA=("na_market", "sum"),
                                       thm31_agree=("thm31_market_agree", "sum")).reset_index()
    save_summary("exp4", metrics, table)
    print(metrics)


if __name__ == "__main__":
    main()
