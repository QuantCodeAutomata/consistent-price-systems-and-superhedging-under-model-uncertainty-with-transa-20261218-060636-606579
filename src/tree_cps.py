"""Multi-period consistent price systems on a finite tree (Sec. 3.2-3.4, Lemma 3.1/3.2, Remark 3.2).

Public API
* ``solvency_cone_contains(mkt, node, y)``           y in K_t(a) (eq. 3.7)
* ``dual_cone_generators(mkt, node)``                generators (1, s) of K_t*(a) (eq. 3.8), shape (2^M, 1+M)
* ``modified_slices(mkt, a) -> {node: (n, M) array}`` vertices of the normalised slice {s : (1,s) in K~*_t(b)}
                                                      by the backward recursion (3.9)-(3.10); empty array = {0}
* ``slice_contains(P, s)``                           s in conv(P)
* ``dual_membership_lp(mkt, a, node, s, constrained)`` LP test of (1,s) in K~*(node) through the dual flow constraints
* ``cps_from_dual(mkt, a, z, constrained)``          (Q kernel, Q mass of nodes, shadow prices S*) from a dual process
* ``cps_violations(mkt, a, cps, constrained)``       size of violations of the consistent-price-system conditions
* ``z_process_violations(mkt, a, z, constrained)``   violations of the properties of Lemma 3.1 / 3.2 for Z = zeta / R(A_b)
* ``random_strategy`` / ``strategy_cost_value`` / ``shadow_value_violations``  self-financing strategies and (3.14)-(3.17)
"""
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError

from src import config
from src.tree import Node, TreeMarket, date, parent, reference_measure, subtree, succ, terminal_nodes
from src.tree_lp import DualProcess, _acc, _build_dual, _solve, adjust_initial


# ------------------------------------------------------------------------------------------ solvency cones
def solvency_cone_contains(mkt: TreeMarket, node: Node, y: np.ndarray, tol: float = 1e-12) -> bool:
    """y = (y_0, y_1..y_M) in K_t(a): y_0 + sum_m y_m^+ bid_m - y_m^- ask_m >= 0  (eq. 3.7)."""
    y = np.asarray(y, float)
    val = y[0] + np.sum(np.maximum(y[1:], 0) * mkt.bid[node]) - np.sum(np.maximum(-y[1:], 0) * mkt.ask[node])
    return bool(val >= -tol)


def dual_cone_generators(mkt: TreeMarket, node: Node) -> np.ndarray:
    """Extreme rays (1, s), s_m in {bid_m, ask_m}, of K_t*(a) = {lambda (1,s): lambda >= 0, s in [bid, ask]} (eq. 3.8)."""
    lo, hi = mkt.bid[node], mkt.ask[node]
    corners = _box_corners(lo, hi)
    return np.hstack([np.ones((len(corners), 1)), corners])


# ------------------------------------------------------------------------------- polytope helpers (M <= 2)
def _box_corners(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    grids = np.meshgrid(*[[l, h] if h > l else [l] for l, h in zip(lo, hi)], indexing="ij")
    return np.unique(np.stack([g.ravel() for g in grids], axis=1), axis=0)


def slice_contains(P: np.ndarray, s: np.ndarray, tol: float = 1e-9) -> bool:
    """s in conv(P) via LP: min t s.t. |P^T w - s|_inf <= t, sum w = 1, w >= 0; membership iff t <= tol."""
    if len(P) == 0:
        return False
    n, M = P.shape
    c = np.r_[np.zeros(n), 1.0]
    A_ub = np.vstack([np.hstack([P.T, -np.ones((M, 1))]), np.hstack([-P.T, -np.ones((M, 1))])])
    b_ub = np.r_[np.asarray(s, float), -np.asarray(s, float)]
    A_eq = np.r_[np.ones(n), 0.0][None, :]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0], bounds=[(0, None)] * (n + 1), method="highs")
    assert res.status == 0
    return bool(res.fun <= tol)


def _extreme_points(P: np.ndarray) -> np.ndarray:
    """Vertices of conv(P) for P in R^M, M <= 2 (degenerate hulls handled)."""
    P = np.unique(np.round(P, 12), axis=0)
    M = P.shape[1]
    if len(P) <= 1:
        return P
    if M == 1:
        return np.array([[P.min()], [P.max()]]) if P.max() > P.min() else P[:1]
    try:
        return P[ConvexHull(P).vertices]
    except QhullError:  # collinear points: the two extremes along the dominant direction
        d = P[-1] - P[0] if np.linalg.norm(P[-1] - P[0]) > 0 else P.std(axis=0)
        proj = P @ (d / np.linalg.norm(d))
        return P[[int(np.argmin(proj)), int(np.argmax(proj))]]


def _clip_segment(p: np.ndarray, q: np.ndarray, lo: np.ndarray, hi: np.ndarray, tol: float = 1e-12):
    """Liang-Barsky clip of the segment [p, q] to the box [lo, hi]; returns the two endpoints or None."""
    t0, t1 = 0.0, 1.0
    d = q - p
    for i in range(len(p)):
        if abs(d[i]) < 1e-15:
            if p[i] < lo[i] - tol or p[i] > hi[i] + tol:
                return None
            continue
        ta, tb = (lo[i] - p[i]) / d[i], (hi[i] - p[i]) / d[i]
        if ta > tb:
            ta, tb = tb, ta
        t0, t1 = max(t0, ta), min(t1, tb)
        if t0 > t1 + tol:
            return None
    return p + max(t0, 0.0) * d, p + min(t1, 1.0) * d


def _intersect_with_box(P: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Vertices of conv(P) ∩ [lo, hi]; every vertex is a vertex of P in the box, a box corner in conv(P), or the
    end point of a segment between two points of P clipped to the box."""
    if len(P) == 0:
        return P.reshape(0, len(lo))
    cands: List[np.ndarray] = []
    inside = np.all((P >= lo - 1e-12) & (P <= hi + 1e-12), axis=1)
    cands.extend(P[inside])
    for corner in _box_corners(lo, hi):
        if slice_contains(P, corner):
            cands.append(corner)
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            clipped = _clip_segment(P[i], P[j], lo, hi)
            if clipped is not None:
                cands.extend(clipped)
    if not cands:
        return P[:0]
    return _extreme_points(np.clip(np.array(cands), lo, hi))


def modified_slices(mkt: TreeMarket, a: Node) -> Dict[Node, np.ndarray]:
    """Backward recursion (3.9)-(3.10) on the subtree of ``a``, in normalised form.

    The cone K~*_t(b) = {0} or {lambda (1, s) : s in B~(b)}; B~ is the polytope returned as a vertex array.
    B~(T,b) = [bid, ask]; B~(t,b) = [bid, ask](b) ∩ conv(union over successors c of B~(t+1,c)); the closed convex
    hull of the union of cones is the cone over the convex hull of the union of the slices."""
    assert mkt.M <= 2, "vertex-based polytope recursion implemented for M <= 2"
    K, T = mkt.K, mkt.T
    levels = subtree(a, K, T)
    out: Dict[Node, np.ndarray] = {}
    for b in levels[-1]:
        out[b] = _box_corners(mkt.bid[b], mkt.ask[b])
    for lev in reversed(levels[:-1]):
        for b in lev:
            union = np.vstack([out[c] for c in succ(b, K)])
            out[b] = _intersect_with_box(union, mkt.bid[b], mkt.ask[b])
    return out


def dual_membership_lp(mkt: TreeMarket, a: Node, node: Node, s: np.ndarray, constrained: bool = False) -> bool:
    """(1, s) in K~*_t(node)  iff  there is a dual process on the subtree of ``node`` (flow equalities, spread
    inequalities) with (z_0, z)(node) = (1, s): K~* is the set of root values of dual processes, because the sum of
    the successor cones is the closed convex hull of their union."""
    assert not constrained
    if len(node) == mkt.T + 1:  # terminal node: K~*_T = K*_T, the spread box
        return bool((s >= mkt.bid[node] - 1e-12).all() and (s <= mkt.ask[node] + 1e-12).all())
    cols, eq, ub, levels = _build_dual(mkt, node, False)
    for m in range(mkt.M):
        eq.add({cols[("z", node, m)]: 1.0}, float(s[m]))
    res = _solve(cols, {}, eq, ub)
    return res.ok


# --------------------------------------------------------------------------------- consistent price systems
def cps_from_dual(mkt: TreeMarket, a: Node, z: DualProcess, constrained: bool = False) -> Dict[str, Dict]:
    """(Q, S*) on the subtree of a from a dual process: Q(A_b | A_a) = sum of z_0(T, .) below b,
    kernel p(c | b) = z_0(c) / z_0(b), S*_m(b) = z_m(b) / z_0(b) (Lemma 3.1, Theorem 3.2 proof).
    For the constrained dual the initial shadow price is raised to the bid (Appendix A.2)."""
    if constrained:
        z = adjust_initial(mkt, a, z)
    levels = subtree(a, mkt.K, mkt.T)
    nodes = [b for lev in levels for b in lev]
    mass = {b: z["z0"][b] / z["z0"][a] for b in nodes}  # Q(A_b | A_a), by the cash flow equalities
    S = {b: z["zm"][b] / z["z0"][b] for b in nodes}
    kernel = {b: np.array([z["z0"][c] / z["z0"][b] for c in succ(b, mkt.K)]) for lev in levels[:-1] for b in lev}
    return {"mass": mass, "S": S, "kernel": kernel}


def cps_violations(mkt: TreeMarket, a: Node, cps: Dict[str, Dict], constrained: bool = False) -> Dict[str, float]:
    """Sizes of violations (0 = valid) of: full support, spread, (super)martingale property by Bayes' formula,
    and Q a probability measure (kernel rows sum to one)."""
    K, T = mkt.K, mkt.T
    levels = subtree(a, K, T)
    mass, S = cps["mass"], cps["S"]
    term = levels[-1]
    out = {
        "min_terminal_mass": min(mass[b] for b in term),
        "total_mass_error": abs(sum(mass[b] for b in term) - 1.0),
        "spread": 0.0,
        "martingale": 0.0,
        "kernel_rows": 0.0,
    }
    for lev in levels:
        for b in lev:
            out["spread"] = max(out["spread"], float(np.max(mkt.bid[b] - S[b])), float(np.max(S[b] - mkt.ask[b])))
    for lev in levels[:-1]:
        for b in lev:
            cond = sum(mass[c] * S[c] for c in succ(b, K)) / mass[b]  # E_Q[S*(t+1) | A_b], Bayes
            gap = S[b] - cond
            out["martingale"] = max(out["martingale"], float(np.max(-gap)) if constrained else float(np.max(np.abs(gap))))
            out["kernel_rows"] = max(out["kernel_rows"], abs(cps["kernel"][b].sum() - 1.0))
    return out


def z_process_violations(mkt: TreeMarket, a: Node, z: DualProcess, constrained: bool = False) -> Dict[str, float]:
    """Lemma 3.1 (3.2 if constrained): zeta scaled so that zeta_0(0,a) = R(A_a), Z_i(t,b) = zeta_i(t,b) / R(A_b), R the
    uniform reference measure on paths.  Violations of: Z_0 > 0, R-(super)martingale property of Z, spread
    inequalities S Z_0 <= Z_m <= Sbar Z_0 and E_R[dQ/dR | A_a] = 1 with dQ/dR = Z_0(T) / Z_0(0)."""
    K, T = mkt.K, mkt.T
    levels = subtree(a, K, T)
    scale = reference_measure(a, K) / z["z0"][a]
    R = {b: reference_measure(b, K) for lev in levels for b in lev}
    Z0 = {b: scale * z["z0"][b] / R[b] for lev in levels for b in lev}
    Zm = {b: scale * z["zm"][b] / R[b] for lev in levels for b in lev}
    out = {"min_Z0": min(Z0.values()), "martingale_Z0": 0.0, "martingale_Zm": 0.0, "spread": 0.0, "density_mean_error": 0.0}
    for lev in levels:
        for b in lev:
            out["spread"] = max(out["spread"], float(np.max(mkt.bid[b] * Z0[b] - Zm[b])), float(np.max(Zm[b] - mkt.ask[b] * Z0[b])))
    for lev in levels[:-1]:
        for b in lev:
            ch = succ(b, K)
            e0 = sum(R[c] / R[b] * Z0[c] for c in ch)
            em = sum(R[c] / R[b] * Zm[c] for c in ch)
            out["martingale_Z0"] = max(out["martingale_Z0"], abs(e0 - Z0[b]))
            gap = em - Zm[b]
            out["martingale_Zm"] = max(out["martingale_Zm"], float(np.max(gap)) if constrained else float(np.max(np.abs(gap))))
    term = levels[-1]
    dens = sum(R[b] / R[a] * Z0[b] / Z0[a] for b in term)
    out["density_mean_error"] = abs(dens - 1.0)
    return out


# --------------------------------------------------------------------------- strategies and shadow value
def random_strategy(rng: np.random.Generator, mkt: TreeMarket, a: Node, constrained: bool = False,
                    disposal: float = 0.2) -> Dict[str, Dict]:
    """Random self-financing strategy (3.6) on the subtree of a: holdings h_m(b) nodewise, h_0 from the equality
    h_0(b) - h_0(b^-) + sum_m [(dh_m)^+ ask - (dh_m)^- bid] = -d(b), d >= 0 (free disposal)."""
    K, T, M = mkt.K, mkt.T, mkt.M
    levels = subtree(a, K, T)
    h0: Dict[Node, float] = {a: float(rng.uniform(-2, 2))}
    h: Dict[Node, np.ndarray] = {a: rng.uniform(0, 2, M) if constrained else rng.normal(0, 1.5, M)}
    for lev in levels[1:]:
        for b in lev:
            p = parent(b)
            h[b] = rng.uniform(0, 2, M) if constrained else h[p] + rng.normal(0, 1.0, M)
            dh = h[b] - h[p]
            trade_cost = np.sum(np.maximum(dh, 0) * mkt.ask[b] - np.maximum(-dh, 0) * mkt.bid[b])
            h0[b] = h0[p] - trade_cost - float(rng.uniform(0, disposal))
    return {"h0": h0, "h": h}


def strategy_cost_value(mkt: TreeMarket, a: Node, strat: Dict[str, Dict], constrained: bool = False) -> Tuple[float, Dict[Node, float]]:
    """Initial cost C(0,a) (3.4) and terminal liquidation values V(T,b) (3.5) / V^+(T,b) (3.23)."""
    h0, h = strat["h0"], strat["h"]
    C0 = h0[a] + float(np.sum(np.maximum(h[a], 0) * mkt.ask[a] - np.maximum(-h[a], 0) * mkt.bid[a]))
    V = {}
    for b in terminal_nodes(a, mkt.K, mkt.T):
        V[b] = h0[b] + float(np.sum(np.maximum(h[b], 0) * mkt.bid[b] - np.maximum(-h[b], 0) * mkt.ask[b]))
    return C0, V


def shadow_value_violations(mkt: TreeMarket, a: Node, cps: Dict[str, Dict], strat: Dict[str, Dict],
                            constrained: bool = False) -> Dict[str, float]:
    """(3.14)-(3.17): W*(t,b) = h_0(b) + h(b) . S*(b) is a Q-supermartingale, W*(0,a) <= C(0,a), V(T,b) <= W*(T,b).
    Returns the largest violation of each inequality (<= tol means it holds)."""
    K, T = mkt.K, mkt.T
    levels = subtree(a, K, T)
    mass, S, h0, h = cps["mass"], cps["S"], strat["h0"], strat["h"]
    W = {b: h0[b] + float(h[b] @ S[b]) for lev in levels for b in lev}
    C0, V = strategy_cost_value(mkt, a, strat, constrained)
    out = {"supermartingale": 0.0, "initial": W[a] - C0, "terminal": 0.0}
    for lev in levels[:-1]:
        for b in lev:
            cond = sum(mass[c] * W[c] for c in succ(b, K)) / mass[b]
            out["supermartingale"] = max(out["supermartingale"], cond - W[b])
    for b in levels[-1]:
        out["terminal"] = max(out["terminal"], V[b] - W[b])
    return out
