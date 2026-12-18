"""Robust single-period systems for a fixed family Q of pricing measures (paper Sec. 2.4, Defs. 2.4-2.5,
Thm 2.5, Cor. 2.1, Example 2.1).

Family Q is an explicit list of probability vectors (rows of an array of shape (J, K)) satisfying (2.10):
sup_{Q in Q} Q({w}) > 0 for all w.
"""
from typing import Dict, Optional

import numpy as np

from src import config
from src.lp import solve_lp
from src.single_period import SPMarket, initial_cost, terminal_value


def satisfies_210(Q: np.ndarray) -> bool:
    """Condition (2.10): every state has positive mass under some member of Q."""
    return bool((np.asarray(Q).max(axis=0) > 0).all())


def inf_expectation(Q: np.ndarray, x: np.ndarray) -> np.ndarray:
    """inf_{Q in family} E_Q[x] for each column of x (shape (K,) or (K, M))."""
    return (np.asarray(Q) @ np.asarray(x)).min(axis=0)


def sup_expectation(Q: np.ndarray, x: np.ndarray) -> np.ndarray:
    """sup_{Q in family} E_Q[x] for each column of x."""
    return (np.asarray(Q) @ np.asarray(x)).max(axis=0)


def robust_system(mkt: SPMarket, Q: np.ndarray, kind: str) -> Optional[Dict[str, np.ndarray]]:
    """Constructive Q-lower / Q-upper system (Defs. 2.4 / 2.5).

    The smallest right-hand side is obtained with S*(1) = bid and the weakest left-hand side with S*(0) = ask,
    so a system exists iff Sbar_m(0) >= inf (lower) / sup (upper) of E_Q[S_m(1)] for every m.
    """
    assert kind in ("lower", "upper") and satisfies_210(Q)
    bound = inf_expectation(Q, mkt.bid1) if kind == "lower" else sup_expectation(Q, mkt.bid1)
    if (bound > mkt.ask0 + config.TOL_FEAS).any():
        return None
    return {"S0": mkt.ask0.copy(), "S1": mkt.bid1.copy()}


def system_is_valid(mkt: SPMarket, Q: np.ndarray, sys: Dict[str, np.ndarray], kind: str) -> bool:
    """Check Definition 2.4 / 2.5 for a given S*: spread containment and the robust (super)martingale inequality."""
    tol = config.TOL_FEAS
    S0, S1 = sys["S0"], sys["S1"]
    in_spread = ((S0 >= mkt.bid0 - tol).all() and (S0 <= mkt.ask0 + tol).all()
                 and (S1 >= mkt.bid1 - tol).all() and (S1 <= mkt.ask1 + tol).all())
    rhs = inf_expectation(Q, S1) if kind == "lower" else sup_expectation(Q, S1)
    return bool(in_spread and (S0 >= rhs - tol).all())


def system_exists_lp(mkt: SPMarket, Q: np.ndarray, kind: str) -> bool:
    """Independent existence test by linear programming over the shadow prices (s0_m, s1_{k,m}).

    Upper: s0_m >= Q_j . s1_m for every j (one LP per asset).  Lower: for each asset some j with
    s0_m >= Q_j . s1_m (finite disjunction over the explicit family).  Assets decouple.
    """
    Q = np.asarray(Q, float)
    K, M = mkt.K, mkt.M
    for m in range(M):
        bounds = [(mkt.bid0[m], mkt.ask0[m])] + [(mkt.bid1[k, m], mkt.ask1[k, m]) for k in range(K)]
        rows = [np.concatenate([[-1.0], Q[j]]) for j in range(Q.shape[0])]   # Q_j.s1 - s0 <= 0
        zero = np.zeros(K + 1)
        if kind == "upper":
            ok = solve_lp(zero, np.array(rows), np.zeros(len(rows)), bounds=bounds).ok
        else:
            ok = any(solve_lp(zero, r[None, :], np.zeros(1), bounds=bounds).ok for r in rows)
        if not ok:
            return False
    return True


def obstruction_inequality(Q: np.ndarray, h: np.ndarray, S1: np.ndarray) -> Dict[str, float]:
    """inf_Q E_Q[sum_m h_m S*_m(1)] versus sum_m h_m inf_Q E_Q[S*_m(1)] for h >= 0 (Sec. 2.4 discussion)."""
    h = np.asarray(h, float)
    assert (h >= 0).all()
    lhs = float((np.asarray(Q) @ (S1 @ h)).min())
    rhs = float(h @ inf_expectation(Q, S1))
    return {"lhs": lhs, "rhs": rhs, "gap": lhs - rhs}


def example21_check(mkt: SPMarket, Q: np.ndarray, h: np.ndarray) -> Dict[str, float]:
    """Numbers reported in Example 2.1 for the given market, family and portfolio h = (h_0, h_1, h_2)."""
    sys_ = {"S0": mkt.ask0.copy(), "S1": mkt.bid1.copy()}
    return {
        "inf_E_S1": float(inf_expectation(Q, mkt.bid1).max()),
        "sup_E_S1": float(sup_expectation(Q, mkt.bid1).min()),
        "lower_system_valid": float(system_is_valid(mkt, Q, sys_, "lower")),
        "upper_system_valid": float(system_is_valid(mkt, Q, sys_, "upper")),
        "C0": initial_cost(mkt, h),
        "V_min": float(terminal_value(mkt, h, constrained=True).min()),
        "V_max": float(terminal_value(mkt, h, constrained=True).max()),
    }
