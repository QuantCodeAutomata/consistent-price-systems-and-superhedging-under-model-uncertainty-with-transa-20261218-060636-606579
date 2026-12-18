"""Experiment 2: constrained single-period FTAP (Thm 2.3) and superhedging duality (Thm 2.4), M subset of M-hat.

Run: python -m exp.exp2 [--n-markets N]
"""
import argparse
from typing import Dict

import numpy as np
import pandas as pd

from data.generate_synthetic import random_claim, random_sp_market
from src import config
from src import single_period as sp
from src.report import save_summary, scatter_plot


def check_market(rng: np.random.Generator, mkt: sp.SPMarket) -> Dict[str, object]:
    """Thm 2.3 / 2.4 checks and the comparison with the unconstrained market for one market."""
    arb_c, cps_c = sp.find_arbitrage(mkt, True), sp.find_cps(mkt, True)
    na_c, na_u = arb_c is None, sp.find_arbitrage(mkt, False) is None
    cps_u = sp.find_cps(mkt, False)
    rec: Dict[str, object] = {"na_plus": na_c, "na": na_u, "thm23_agree": na_c == (cps_c is not None),
                              "hierarchy_na": (not na_u) or na_c,                       # NA => NA^+
                              "hierarchy_M": cps_u is None or cps_c is not None}        # M nonempty => M-hat nonempty
    if cps_c is not None:
        rec["cps_valid"] = sp.cps_is_valid(mkt, cps_c, True)
        built = sp.cps_from_q(mkt, cps_c["q"], True)  # S*(0) = ask, S*(1) = bid
        rec["constructive_valid"] = built is not None and sp.cps_is_valid(mkt, built, True) and bool(
            np.allclose(built["S0"], mkt.ask0) and np.allclose(built["S1"], mkt.bid1))
        f = sp.strictly_positive_separator(sp.cone_generators(mkt, True))
        sep = sp.cps_from_separator(mkt, f, True) if f is not None else None
        rec["separator_valid"] = sep is not None and sp.cps_is_valid(mkt, sep, True)
    if arb_c is not None:
        rec["arb_valid"] = sp.is_arbitrage(mkt, arb_c, True)
    if na_c:
        gaps, dom, mix_ok, pairs, full = [], [], [], [], []
        for _ in range(config.EXP2_N_CLAIMS):
            X = random_claim(rng, mkt.K)
            pr, du = sp.superhedge_primal(mkt, X, True), sp.superhedge_dual(mkt, X, True)
            assert pr.ok and du.ok
            gaps.append(abs(pr.value - du.value))
            pairs.append((pr.value, du.value))
            full.append(abs(sp.superhedge_dual(mkt, X, True, q_min=config.MIN_Q_POSITIVE).value - du.value))
            mix = sp.mixing_values(mkt, X, du.x, cps_c["q"], config.MIXING_EPS, True)
            mix_ok.append(all(r["feasible"] and r["q_min"] > 0 for r in mix))
            if na_u:
                pu = sp.superhedge_primal(mkt, X, False)
                assert pu.ok
                dom.append(pr.value >= pu.value - config.TOL_DUALITY)
        rec.update(max_duality_gap=max(gaps), max_full_support_gap=max(full), mixing_feasible=all(mix_ok),
                   pairs=pairs, ordering_ok=all(dom) if dom else None)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-markets", type=int, default=config.EXP2_N_MARKETS)
    args = ap.parse_args()
    rng = np.random.default_rng(config.SEED + 2)
    recs = [check_market(rng, random_sp_market(rng, m_max=config.EXP2_M_MAX)) for _ in range(args.n_markets)]
    df = pd.DataFrame(recs).reindex(columns=sorted({k for r in recs for k in r} | {"arb_valid", "cps_valid", "constructive_valid", "separator_valid"}))
    pairs = [p for r in recs for p in r.get("pairs", [])]
    pl = df[df.na_plus]
    ordered = pl.ordering_ok.dropna().astype(bool)
    metrics = {
        "n_markets": len(df), "n_na_plus": int(df.na_plus.sum()), "n_constrained_arbitrage": int((~df.na_plus).sum()),
        "n_na_and_na_plus": int((df.na & df.na_plus).sum()),
        "n_na_plus_but_arbitrage_unconstrained": int((df.na_plus & ~df.na).sum()),
        "thm23_agreement": int(df.thm23_agree.sum()),
        "cps_valid": int(df.cps_valid.dropna().sum()), "constructive_ask_bid_valid": int(df.constructive_valid.dropna().sum()),
        "separator_valid": int(df.separator_valid.dropna().sum()),
        "arbitrage_valid": int(df.arb_valid.dropna().sum()),
        "hierarchy_NA_implies_NAplus": int(df.hierarchy_na.sum()), "hierarchy_M_subset_Mhat": int(df.hierarchy_M.sum()),
        "n_claims": len(pairs), "max_duality_gap": float(pl.max_duality_gap.max()),
        "max_full_support_gap": float(pl.max_full_support_gap.max()),
        "mixing_feasible_markets": int(pl.mixing_feasible.sum()),
        "ordering_markets_checked": int(len(ordered)), "ordering_markets_holding": int(ordered.sum()),
    }
    table = df.groupby(["na", "na_plus"]).agg(n=("na", "size"), thm23_agree=("thm23_agree", "sum")).reset_index()
    save_summary("exp2", metrics, table)
    scatter_plot("exp2_primal_vs_dual", [p[0] for p in pairs], [p[1] for p in pairs],
                 "constrained primal cost", "constrained dual supremum", "Theorem 2.4: primal vs dual (random claims)")
    print(metrics)


if __name__ == "__main__":
    main()
