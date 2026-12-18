"""Experiment 3: robust Q-lower / Q-upper single-period systems, Example 2.1, Cor. 2.1, Thm 2.5.

Run: python -m exp.exp3 [--n-markets N]
"""
import argparse
from typing import Dict

import numpy as np
import pandas as pd

from data.generate_synthetic import example21_market, random_q_family, random_sp_market
from src import config
from src import single_period as sp
from src import single_period_robust as rb
from src.report import save_summary


def example21() -> Dict[str, float]:
    """Example 2.1: lower system valid, no upper system, portfolio (-1,1,1) is a constrained arbitrage."""
    mkt, Q = example21_market()
    h = np.array(config.EX21_PORTFOLIO)
    out = rb.example21_check(mkt, Q, h)
    out["na_plus_fails"] = float(not sp.no_arbitrage(mkt, True))
    out["portfolio_is_arbitrage"] = float(sp.is_arbitrage(mkt, h, True))
    out["lower_exists_lp"] = float(rb.system_exists_lp(mkt, Q, "lower"))
    out["upper_exists_lp"] = float(rb.system_exists_lp(mkt, Q, "upper"))
    out["min_sup_E_S1_vs_ask"] = float(rb.sup_expectation(Q, mkt.bid1).min() - mkt.ask0.max())
    return out


def check_pair(rng: np.random.Generator, mkt: sp.SPMarket, Q: np.ndarray) -> Dict[str, object]:
    """Lower/upper existence (constructive and LP), NA^+, Thm 2.5, Cor. 2.1 and the obstruction inequality."""
    lower, upper = rb.robust_system(mkt, Q, "lower"), rb.robust_system(mkt, Q, "upper")
    na_plus = sp.no_arbitrage(mkt, True)
    rec: Dict[str, object] = {
        "lower": lower is not None, "upper": upper is not None, "na_plus": na_plus,
        "lower_lp_agree": (lower is not None) == rb.system_exists_lp(mkt, Q, "lower"),
        "upper_lp_agree": (upper is not None) == rb.system_exists_lp(mkt, Q, "upper"),
        "lower_valid": lower is None or rb.system_is_valid(mkt, Q, lower, "lower"),
        "upper_valid": upper is None or rb.system_is_valid(mkt, Q, upper, "upper"),
        "thm25_holds": upper is None or na_plus,                 # upper system => NA^+
        "upper_implies_lower": upper is None or lower is not None,
    }
    if na_plus:
        cps = sp.find_cps(mkt, True)
        single = rb.robust_system(mkt, cps["q"][None, :], "lower")
        rec["cor21_holds"] = single is not None and rb.system_is_valid(mkt, cps["q"][None, :], single, "lower")
    hs = np.abs(rng.standard_normal((20, mkt.M)))
    S1 = rng.uniform(mkt.bid1, mkt.ask1)
    rec["obstruction_holds"] = all(rb.obstruction_inequality(Q, h, S1)["gap"] >= -1e-12 for h in hs)
    rec["obstruction_max_gap"] = max(rb.obstruction_inequality(Q, h, S1)["gap"] for h in hs)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-markets", type=int, default=config.EXP3_N_MARKETS)
    args = ap.parse_args()
    rng = np.random.default_rng(config.SEED + 3)
    ex = example21()
    recs = []
    for _ in range(args.n_markets):
        mkt = random_sp_market(rng, m_max=2)
        recs.append(check_pair(rng, mkt, random_q_family(rng, mkt.K)))
    df = pd.DataFrame(recs)
    plus = df[df.na_plus]
    metrics = {
        "example21": ex,
        "n_pairs": len(df),
        "n_na_plus": int(df.na_plus.sum()),
        "n_lower": int(df.lower.sum()), "n_upper": int(df.upper.sum()),
        "n_upper_and_not_na_plus": int((df.upper & ~df.na_plus).sum()),
        "thm25_holds_all": int(df.thm25_holds.sum()),
        "upper_implies_lower_all": int(df.upper_implies_lower.sum()),
        "cor21_checked": int(len(plus)), "cor21_holds": int(plus.cor21_holds.sum()),
        "lower_but_arbitrage": int((df.lower & ~df.na_plus).sum()),
        "na_plus_but_no_upper": int((df.na_plus & ~df.upper).sum()),
        "lp_agreement_lower": int(df.lower_lp_agree.sum()), "lp_agreement_upper": int(df.upper_lp_agree.sum()),
        "constructed_lower_valid": int(df.lower_valid.sum()), "constructed_upper_valid": int(df.upper_valid.sum()),
        "obstruction_pairs": len(df) * 20, "obstruction_holds_pairs": int(df.obstruction_holds.sum()),
        "obstruction_max_gap": float(df.obstruction_max_gap.max()),
    }
    table = df.groupby(["upper", "lower", "na_plus"]).size().reset_index(name="n")
    save_summary("exp3", metrics, table)
    print(metrics)


if __name__ == "__main__":
    main()
