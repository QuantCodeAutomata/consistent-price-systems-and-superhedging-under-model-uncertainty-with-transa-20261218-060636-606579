"""Single-period finite-state market with bid-ask spreads (paper Sec. 2.1-2.4).

Market: states w_1..w_K, riskless asset (bid=ask=1) and M risky assets with bid/ask prices
S_m(0) <= Sbar_m(0) (deterministic) and S_m(1;w) <= Sbar_m(1;w).
Holdings h = (h_0, h_1, ..., h_M); costs (2.3) and liquidation values (2.4), (2.9) are
implemented with the long/short split h_m = u_m - v_m of Sec. 2.2.
All linear programs use scipy.optimize.linprog (HiGHS) through src.lp.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from src import config
from src.lp import LPResult, solve_lp


@dataclass
class SPMarket:
    """Bid/ask data. bid0, ask0: shape (M,); bid1, ask1: shape (K, M)."""

    bid0: np.ndarray
    ask0: np.ndarray
    bid1: np.ndarray
    ask1: np.ndarray

    def __post_init__(self) -> None:
        self.bid0, self.ask0 = np.asarray(self.bid0, float), np.asarray(self.ask0, float)
        self.bid1, self.ask1 = np.asarray(self.bid1, float), np.asarray(self.ask1, float)
        assert self.bid0.shape == self.ask0.shape and self.bid1.shape == self.ask1.shape
        assert self.bid1.ndim == 2 and self.bid1.shape[1] == self.bid0.size
        assert (self.bid0 >= 0).all() and (self.bid1 >= 0).all(), "prices must be nonnegative"
        assert (self.bid0 <= self.ask0).all() and (self.bid1 <= self.ask1).all(), "need bid <= ask"

    @property
    def K(self) -> int:
        return self.bid1.shape[0]

    @property
    def M(self) -> int:
        return self.bid0.size


# --------------------------------------------------------------------------- costs and values
def initial_cost(mkt: SPMarket, h: Sequence[float]) -> float:
    """C(0) = h_0 + sum_m [h_m^+ Sbar_m(0) - h_m^- S_m(0)]  (eq. 2.3)."""
    h = np.asarray(h, float)
    pos, neg = np.maximum(h[1:], 0.0), np.maximum(-h[1:], 0.0)
    return float(h[0] + pos @ mkt.ask0 - neg @ mkt.bid0)


def terminal_value(mkt: SPMarket, h: Sequence[float], constrained: bool = False) -> np.ndarray:
    """V(1;w) = h_0 + sum_m [h_m^+ S_m(1;w) - h_m^- Sbar_m(1;w)] (eq. 2.4); constrained: V^+ (eq. 2.9, h_m >= 0)."""
    h = np.asarray(h, float)
    pos, neg = np.maximum(h[1:], 0.0), np.maximum(-h[1:], 0.0)
    if constrained:
        assert (h[1:] >= -1e-12).all(), "short-sale constraint violated"
    return h[0] + mkt.bid1 @ pos - mkt.ask1 @ neg


def is_arbitrage(mkt: SPMarket, h: Sequence[float], constrained: bool = False, tol: float = 1e-9) -> bool:
    """Statewise arbitrage test for a given h: C(0) <= 0, V(1) >= 0 everywhere, V(1) > 0 somewhere."""
    v = terminal_value(mkt, h, constrained)
    return initial_cost(mkt, h) <= tol and bool((v >= -tol).all()) and bool((v > tol).any())


def is_arbitrage_under_family(mkt: SPMarket, h: Sequence[float], P: np.ndarray, constrained: bool = False,
                              tol: float = 1e-9) -> bool:
    """Definition 2.1: V(1) >= 0 P-q.s. (P-a.s. for every P in the family) and P(V(1) > 0) > 0 for some P."""
    P = np.asarray(P, float)
    v = terminal_value(mkt, h, constrained)
    nonneg = all(((v >= -tol) | (p <= 0)).all() for p in P)
    positive = any(p[v > tol].sum() > 0 for p in P)
    return initial_cost(mkt, h) <= tol and nonneg and positive


# --------------------------------------------------------------------------- Lemma 2.1
def covers_all_states(P: np.ndarray) -> bool:
    """Condition (2.2): sup_{P in family} P({w}) > 0 for every state w."""
    return bool((np.asarray(P).max(axis=0) > 0).all())


def full_support_reference(P: np.ndarray) -> np.ndarray:
    """R_P = (1/|P|) sum_k P_k, a full-support element of conv(P) (Lemma 2.1)."""
    P = np.asarray(P, float)
    assert covers_all_states(P), "family violates the support-covering condition (2.2)"
    return P.mean(axis=0)


def lemma21_positivity(P: np.ndarray, X: np.ndarray, tol: float = 1e-12) -> Dict[str, bool]:
    """The three positivity conditions of Lemma 2.1 for X >= 0."""
    X = np.asarray(X, float)
    assert (X >= 0).all()
    R = full_support_reference(P)
    return {
        "sup_P_E_P": bool((np.asarray(P) @ X).max() > tol),
        "E_R": bool(R @ X > tol),
        "somewhere": bool((X > tol).any()),
    }


# --------------------------------------------------------------------------- arbitrage LP
def _strategy_layout(mkt: SPMarket, constrained: bool):
    """Variables x = [h_0, u_1..u_M, (v_1..v_M)], bounds, and the matrices mapping x to (C(0), V(1;.))."""
    M, K = mkt.M, mkt.K
    if constrained:
        cost = np.concatenate([[1.0], mkt.ask0])
        val = np.hstack([np.ones((K, 1)), mkt.bid1])
        bounds = [(None, None)] + [(0, None)] * M
    else:
        cost = np.concatenate([[1.0], mkt.ask0, -mkt.bid0])
        val = np.hstack([np.ones((K, 1)), mkt.bid1, -mkt.ask1])
        bounds = [(None, None)] + [(0, None)] * (2 * M)
    return cost, val, bounds


def _holdings(x: np.ndarray, M: int, constrained: bool) -> np.ndarray:
    h = np.empty(M + 1)
    h[0] = x[0]
    h[1:] = x[1:M + 1] if constrained else x[1:M + 1] - x[M + 1:2 * M + 1]
    return h


def find_arbitrage(mkt: SPMarket, constrained: bool = False) -> Optional[np.ndarray]:
    """LP arbitrage search (Sec. 2.2). Returns an arbitrage strategy h or None.

    maximise sum_w V(1;w) s.t. C(0) <= 0, V(1;w) >= 0, sum_w V(1;w) <= 1.  Since the feasible set is a cone,
    the optimum is 1 if an arbitrage exists (rescaled to sum V = 1) and 0 otherwise.
    """
    cost, val, bounds = _strategy_layout(mkt, constrained)
    K = mkt.K
    A_ub = np.vstack([cost[None, :], -val, val.sum(axis=0)[None, :]])
    b_ub = np.concatenate([[0.0], np.zeros(K), [1.0]])
    res = solve_lp(val.sum(axis=0), A_ub, b_ub, bounds=bounds, maximize=True)
    assert res.ok, "arbitrage LP is bounded and feasible (x=0)"
    if res.value < 0.5:
        return None
    h = _holdings(res.x, mkt.M, constrained)
    assert is_arbitrage(mkt, h, constrained, tol=1e-7), "LP returned a non-arbitrage strategy"
    return h


def no_arbitrage(mkt: SPMarket, constrained: bool = False) -> bool:
    """NA(P) (constrained=False) or NA^+(P) (constrained=True) under the support-covering condition."""
    return find_arbitrage(mkt, constrained) is None


# --------------------------------------------------------------------------- consistent price systems
def find_cps(mkt: SPMarket, constrained: bool = False) -> Optional[Dict[str, np.ndarray]]:
    """Search a (supermartingale) consistent price system (Defs. 2.2, 2.3) as a linear program.

    Variables q_k, z_{k,m} = q_k S*_m(1;w_k), z0_m = S*_m(0), t.  maximise t s.t. q_k >= t, sum q = 1,
    S_m(1;k) q_k <= z_{k,m} <= Sbar_m(1;k) q_k, S_m(0) <= z0_m <= Sbar_m(0) and
    z0_m = sum_k z_{k,m} (martingale) or z0_m >= sum_k z_{k,m} (supermartingale).
    Strict positivity of Q is certified by the optimal t > MIN_Q_POSITIVE.
    """
    K, M = mkt.K, mkt.M
    nq, nz = K, K * M
    n = nq + nz + M + 1
    iq, iz, i0, it = 0, nq, nq + nz, nq + nz + M

    def zi(k: int, m: int) -> int:
        return iz + k * M + m

    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    for k in range(K):
        row = np.zeros(n); row[it] = 1.0; row[iq + k] = -1.0   # t - q_k <= 0
        A_ub.append(row); b_ub.append(0.0)
        for m in range(M):
            row = np.zeros(n); row[zi(k, m)] = -1.0; row[iq + k] = mkt.bid1[k, m]   # bid*q - z <= 0
            A_ub.append(row); b_ub.append(0.0)
            row = np.zeros(n); row[zi(k, m)] = 1.0; row[iq + k] = -mkt.ask1[k, m]   # z - ask*q <= 0
            A_ub.append(row); b_ub.append(0.0)
    row = np.zeros(n); row[iq:iq + K] = 1.0
    A_eq.append(row); b_eq.append(1.0)
    for m in range(M):
        row = np.zeros(n)
        for k in range(K):
            row[zi(k, m)] = 1.0
        row[i0 + m] = -1.0
        if constrained:
            A_ub.append(row.copy()); b_ub.append(0.0)    # sum_k z_km <= z0_m (supermartingale)
        else:
            A_eq.append(row); b_eq.append(0.0)
    bounds = [(0, None)] * nq + [(0, None)] * nz + [(mkt.bid0[m], mkt.ask0[m]) for m in range(M)] + [(0, 1.0)]
    c = np.zeros(n); c[it] = 1.0
    res = solve_lp(c, np.array(A_ub), np.array(b_ub), np.array(A_eq), np.array(b_eq), bounds, maximize=True)
    if not res.ok or res.value <= config.MIN_Q_POSITIVE:
        return None
    x = res.x
    q = x[iq:iq + K]
    z = x[iz:iz + nz].reshape(K, M)
    return {"q": q / q.sum(), "S0": x[i0:i0 + M].copy(), "S1": z / q[:, None], "margin": float(res.value)}


def cps_violations(mkt: SPMarket, cps: Dict[str, np.ndarray], constrained: bool = False) -> Dict[str, float]:
    """Largest violations of Definition 2.2 / 2.3 for a candidate (Q, S*)."""
    q, S0, S1 = cps["q"], cps["S0"], cps["S1"]
    mart = S0 - q @ S1   # S*(0) - E_Q[S*(1)]
    return {
        "q_min": float(q.min()),
        "q_sum_err": float(abs(q.sum() - 1.0)),
        "spread0": float(max((mkt.bid0 - S0).max(), (S0 - mkt.ask0).max(), 0.0)),
        "spread1": float(max((mkt.bid1 - S1).max(), (S1 - mkt.ask1).max(), 0.0)),
        "martingale": float(max(-mart.max(), 0.0) if constrained else np.abs(mart).max()),
    }


def cps_is_valid(mkt: SPMarket, cps: Dict[str, np.ndarray], constrained: bool = False) -> bool:
    v = cps_violations(mkt, cps, constrained)
    return v["q_min"] > 0 and max(v["q_sum_err"], v["spread0"], v["spread1"], v["martingale"]) <= config.TOL_FEAS


def cps_from_q(mkt: SPMarket, q: np.ndarray, constrained: bool = False, mix: float = 0.5) -> Optional[Dict[str, np.ndarray]]:
    """Constructive shadow prices of the proofs of Thms 2.1 / 2.3 for a given full-support q.

    Unconstrained: S*(0) in [max(S(0), E_q S(1)), min(Sbar(0), E_q Sbar(1))] (the two inequalities of the proof),
    S*(1) = (1-alpha) S(1) + alpha Sbar(1) with alpha matching S*(0) = E_q[S*(1)].
    Constrained: S*(0) = Sbar(0) (ask), S*(1) = S(1) (bid), valid iff Sbar(0) >= E_q S(1).
    Returns None when the required inequalities fail.
    """
    q = np.asarray(q, float)
    Eb, Ea = q @ mkt.bid1, q @ mkt.ask1
    tol = config.TOL_FEAS
    if constrained:
        if (Eb > mkt.ask0 + tol).any():
            return None
        return {"q": q, "S0": mkt.ask0.copy(), "S1": mkt.bid1.copy()}
    lo, hi = np.maximum(mkt.bid0, Eb), np.minimum(mkt.ask0, Ea)
    if (lo > hi + tol).any():
        return None
    hi = np.maximum(hi, lo)
    S0 = lo + mix * (hi - lo)
    width = Ea - Eb
    alpha = np.where(width > 1e-14, (S0 - Eb) / np.where(width > 1e-14, width, 1.0), 0.0)
    alpha = np.clip(alpha, 0.0, 1.0)
    S1 = (1 - alpha)[None, :] * mkt.bid1 + alpha[None, :] * mkt.ask1
    return {"q": q, "S0": S0, "S1": S1}


# --------------------------------------------------------------------------- cone separation (proof of Thm 2.1)
def cone_generators(mkt: SPMarket, constrained: bool = False) -> np.ndarray:
    """Generators (columns, in R^{K+1}) of C = G - R_+^{K+1}, G = {(-C(0), V(1;w_1..w_K))} (proof of Thm 2.1).

    Columns: cash +-1, long unit of asset m, short unit of asset m (unconstrained only) and free disposal -e_i.
    """
    K, M = mkt.K, mkt.M
    gens: List[np.ndarray] = []
    gens.append(np.concatenate([[-1.0], np.ones(K)]))
    gens.append(np.concatenate([[1.0], -np.ones(K)]))
    for m in range(M):
        gens.append(np.concatenate([[-mkt.ask0[m]], mkt.bid1[:, m]]))
        if not constrained:
            gens.append(np.concatenate([[mkt.bid0[m]], -mkt.ask1[:, m]]))
    for i in range(K + 1):
        e = np.zeros(K + 1); e[i] = -1.0
        gens.append(e)
    return np.array(gens).T


def cone_meets_positive_orthant(G: np.ndarray) -> bool:
    """True iff cone(G) intersects R_+^{K+1} in a nonzero point (equivalent to NA failing)."""
    n = G.shape[0]
    # x = G lam >= 0, sum x <= 1, maximise sum x
    A_ub = np.vstack([-G, G.sum(axis=0)[None, :]])
    b_ub = np.concatenate([np.zeros(n), [1.0]])
    res = solve_lp(G.sum(axis=0), A_ub, b_ub, bounds=(0, None), maximize=True)
    assert res.ok
    return res.value > 0.5


def strictly_positive_separator(G: np.ndarray) -> Optional[np.ndarray]:
    """f in R^{K+1}, f >> 0, with f.g <= 0 for every generator g (strict separation of cone(G) from R_+^{K+1}\\{0}).

    maximise t s.t. f_i >= t, sum f = 1, G^T f <= 0.  Returns None if no strictly positive f exists.
    """
    n, ng = G.shape
    c = np.zeros(n + 1); c[n] = 1.0
    A_ub = np.vstack([np.hstack([G.T, np.zeros((ng, 1))]),
                      np.hstack([-np.eye(n), np.ones((n, 1))])])
    b_ub = np.zeros(ng + n)
    A_eq = np.concatenate([np.ones(n), [0.0]])[None, :]
    res = solve_lp(c, A_ub, b_ub, A_eq, np.array([1.0]), [(None, None)] * n + [(0, 1.0)], maximize=True)
    if not res.ok or res.value <= config.MIN_Q_POSITIVE:
        return None
    return res.x[:n]


def cps_from_separator(mkt: SPMarket, f: np.ndarray, constrained: bool = False) -> Optional[Dict[str, np.ndarray]]:
    """Q({w_k}) = f_k / f_0 and shadow prices of the proof of Thms 2.1 / 2.3.

    The cash generators force f_0 = sum_k f_k, so q = f[1:] / f[0] is a probability vector.
    """
    f = np.asarray(f, float)
    assert abs(f[0] - f[1:].sum()) <= 1e-7 * max(1.0, f[0]), "cash generators must give f_0 = sum f_k"
    return cps_from_q(mkt, f[1:] / f[0], constrained)


# --------------------------------------------------------------------------- superhedging (Thms 2.2, 2.4)
def superhedge_primal(mkt: SPMarket, X: np.ndarray, constrained: bool = False) -> LPResult:
    """pi_sup(X) = min C(0) s.t. V(1;w) >= X(w) (Sec. 2.2); constrained: pi_sup,+(X) with h_m >= 0."""
    cost, val, bounds = _strategy_layout(mkt, constrained)
    return solve_lp(cost, -val, -np.asarray(X, float), bounds=bounds)


def dual_constraints(mkt: SPMarket, constrained: bool):
    """Dual feasibility of q (q >= 0, sum q = 1): sum_k q_k S_m(1;k) <= Sbar_m(0) and, if unconstrained,
    sum_k q_k Sbar_m(1;k) >= S_m(0) (interval overlap of Thm 2.2 / bid-ask side of Thm 2.4)."""
    A = [mkt.bid1.T]
    b = [mkt.ask0]
    if not constrained:
        A.append(-mkt.ask1.T)
        b.append(-mkt.bid0)
    return np.vstack(A), np.concatenate(b)


def superhedge_dual(mkt: SPMarket, X: np.ndarray, constrained: bool = False, q_min: float = 0.0,
                    minimize: bool = False) -> LPResult:
    """sup (or inf) of E_q[X] over q in the dual set; q_min > 0 restricts to q_k >= q_min (full support)."""
    A_ub, b_ub = dual_constraints(mkt, constrained)
    return solve_lp(np.asarray(X, float), A_ub, b_ub, np.ones((1, mkt.K)), np.array([1.0]),
                    [(q_min, None)] * mkt.K, maximize=not minimize)


def dual_feasible(mkt: SPMarket, q: np.ndarray, constrained: bool = False, tol: float = config.TOL_FEAS) -> bool:
    A_ub, b_ub = dual_constraints(mkt, constrained)
    return bool((q >= -tol).all() and abs(q.sum() - 1) <= tol and (A_ub @ q <= b_ub + tol).all())


def mixing_values(mkt: SPMarket, X: np.ndarray, q_star: np.ndarray, q_plus: np.ndarray, eps_list: Sequence[float],
                  constrained: bool = False) -> List[Dict[str, float]]:
    """Mixing argument: q_eps = (1-eps) q* + eps q^+ is dual feasible with full support, value -> E_{q*}[X]."""
    out = []
    for eps in eps_list:
        qe = (1 - eps) * q_star + eps * q_plus
        out.append({"eps": float(eps), "feasible": dual_feasible(mkt, qe, constrained),
                    "q_min": float(qe.min()), "value": float(qe @ X)})
    return out


def price_band(mkt: SPMarket, X: np.ndarray) -> Dict[str, float]:
    """Valuation band (2.7) for the unconstrained market: [pi_lower, pi_upper] = [inf, sup] E_Q[X] over the dual set,
    with pi_lower(X) = -pi_sup(-X) cross-checked through the primal LP."""
    up = superhedge_dual(mkt, X)
    lo = superhedge_dual(mkt, X, minimize=True)
    lo_primal = -superhedge_primal(mkt, -np.asarray(X, float)).value
    return {"lower": lo.value, "upper": up.value, "lower_via_primal": lo_primal,
            "upper_primal": superhedge_primal(mkt, X).value}
