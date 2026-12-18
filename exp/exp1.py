"""Experiment 1: single-period FTAP (Thm 2.1), superhedging duality (Thm 2.2), Lemma 2.1, cone separation.

Run: python -m exp.exp1 [--n-markets N]
"""
import argparse
from typing import Dict

import numpy as np
import pandas as pd

from data.generate_synthetic import proportional_market, random_claim, random_physical_family, random_sp_market
from src import config
from src import single_period as sp
from src.report import save_summary, scatter_plot


def check_market(rng: np.random.Generator, mkt: sp.SPMarket, P: np.ndarray) -> Dict[str, float]:
    """All Thm 2.1 / 2.2 checks for one market; returns a flat record of booleans and gaps."""
    arb = sp.find_arbitrage(mkt)
    cps = sp.find_cps(mkt)
    na = arb is None
    rec: Dict[str, float] = {"K": mkt.K, "M": mkt.M, "na": na, "cps_found": cps is not None}
    rec["thm21_agree"] = na == (cps is not None)
    if arb is not None:
        rec["arb_valid_under_P"] = sp.is_arbitrage_under_family(mkt, arb, P)
    if cps is not None:
        rec["cps_valid"] = sp.cps_is_valid(mkt, cps)
        built = sp.cps_from_q(mkt, cps["q"])
        rec["cps_from_q_valid"] = built is not None and sp.cps_is_valid(mkt, built)
    G = sp.cone_generators(mkt)
    meets = sp.cone_meets_positive_orthant(G)
    f = sp.strictly_positive_separator(G)
    rec["cone_agree"] = (not meets) == na and (f is not None) == na
    if f is not None:
        sep = sp.cps_from_separator(mkt, f)
        rec["separator_cps_valid"] = sep is not None and sp.cps_is_valid(mkt, sep)
        rec["separator_Q_min"] = float(f[1:].min() / f[0])
    if na:
        gaps, mix_dev, mix_ok, band_ok, pairs = [], [], [], [], []
        for _ in range(config.EXP1_N_CLAIMS):
            X = random_claim(rng, mkt.K)
            pr, du = sp.superhedge_primal(mkt, X), sp.superhedge_dual(mkt, X)
            assert pr.ok and du.ok
            gaps.append(abs(pr.value - du.value))
            pairs.append((pr.value, du.value))
            full = sp.superhedge_dual(mkt, X, q_min=config.MIN_Q_POSITIVE)
            mix = sp.mixing_values(mkt, X, du.x, cps["q"], config.MIXING_EPS)
            mix_ok.append(all(r["feasible"] and r["q_min"] > 0 for r in mix))
            mix_dev.append(abs(mix[-1]["value"] - du.value))  # smallest epsilon
            rec.setdefault("full_support_gap", 0.0)
            rec["full_support_gap"] = max(rec["full_support_gap"], abs(full.value - du.value))
            band = sp.price_band(mkt, X)
            band_ok.append(abs(band["upper"] - band["upper_primal"]) < config.TOL_DUALITY
                           and abs(band["lower"] - band["lower_via_primal"]) < config.TOL_DUALITY
                           and band["lower"] <= band["upper"] + config.TOL_DUALITY)
        rec.update(max_duality_gap=max(gaps), mixing_feasible=all(mix_ok), mixing_last_dev=max(mix_dev),
                   band_ok=all(band_ok), primal_dual_pairs=pairs)
    return rec


def lemma21_trials(rng: np.random.Generator, n: int) -> Dict[str, float]:
    """Lemma 2.1: sup_P E_P[X] > 0  <=>  E_R[X] > 0  <=>  X > 0 somewhere, for random X >= 0 (sparse half of the time)."""
    agree = 0
    for _ in range(n):
        K = int(rng.integers(config.SP_K_RANGE[0], config.SP_K_RANGE[1] + 1))
        P = random_physical_family(rng, K)
        X = np.abs(random_claim(rng, K)) * (rng.random(K) < rng.uniform(0.0, 1.0))
        r = sp.lemma21_positivity(P, X)
        agree += int(r["sup_P_E_P"] == r["E_R"] == r["somewhere"])
    return {"trials": n, "all_three_agree": agree}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-markets", type=int, default=config.EXP1_N_MARKETS)
    args = ap.parse_args()
    rng = np.random.default_rng(config.SEED + 1)
    recs = []
    for i in range(args.n_markets):
        K = int(rng.integers(config.SP_K_RANGE[0], config.SP_K_RANGE[1] + 1))
        kind = "random" if i % 3 else "proportional"
        if kind == "random":
            mkt = random_sp_market(rng, K=K)
        else:  # proportional special case, lambda in [0,1]
            M = int(rng.integers(config.SP_M_RANGE[0], config.SP_M_RANGE[1] + 1))
            mid0 = rng.uniform(*config.SP_PRICE_RANGE, size=M)
            mid1 = mid0 * np.exp(rng.uniform(*config.SP_DRIFT_RANGE) + rng.uniform(*config.SP_TERMINAL_VOL_RANGE) * rng.standard_normal((K, M)))
            mkt = proportional_market(mid0, mid1, float(rng.uniform(0.0, 1.0)))
        rec = check_market(rng, mkt, random_physical_family(rng, K))
        rec["kind"] = kind
        recs.append(rec)
    df = pd.DataFrame(recs)
    pairs = [p for r in recs for p in r.get("primal_dual_pairs", [])]
    lem = lemma21_trials(rng, config.EXP1_N_LEMMA_TRIALS)
    na = df[df.na]
    metrics = {
        "n_markets": len(df), "n_no_arbitrage": int(df.na.sum()), "n_arbitrage": int((~df.na).sum()),
        "thm21_agreement": int(df.thm21_agree.sum()),
        "arbitrage_valid_under_P": int(df.arb_valid_under_P.dropna().sum()),
        "cps_valid": int(df.cps_valid.dropna().sum()), "cps_from_q_valid": int(df.cps_from_q_valid.dropna().sum()),
        "cone_agreement": int(df.cone_agree.sum()),
        "separator_cps_valid": int(df.separator_cps_valid.dropna().sum()),
        "separator_min_Q": float(df.separator_Q_min.dropna().min()),
        "n_claims": len(pairs),
        "max_duality_gap": float(na.max_duality_gap.max()),
        "max_full_support_gap": float(na.full_support_gap.max()),
        "mixing_feasible_markets": int(na.mixing_feasible.sum()),
        "band_ok_markets": int(na.band_ok.sum()),
        "lemma21": lem,
    }
    for kind, g in df.groupby("kind"):
        metrics[f"agreement_{kind}"] = f"{int(g.thm21_agree.sum())}/{len(g)}"
        metrics[f"no_arbitrage_{kind}"] = int(g.na.sum())
    table = df.drop(columns=["primal_dual_pairs"]).groupby(["kind", "na"]).agg(
        n=("na", "size"), thm21_agree=("thm21_agree", "sum"), cone_agree=("cone_agree", "sum"),
        max_gap=("max_duality_gap", "max")).reset_index()
    save_summary("exp1", metrics, table)
    scatter_plot("exp1_primal_vs_dual", [p[0] for p in pairs], [p[1] for p in pairs],
                 "primal superhedging cost", "dual supremum", "Theorem 2.2: primal vs dual (random claims)")
    print(metrics)


if __name__ == "__main__":
    main()
