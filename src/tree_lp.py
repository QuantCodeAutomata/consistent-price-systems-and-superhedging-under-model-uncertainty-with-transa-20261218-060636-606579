"""Multi-period finite-tree linear programs (Sec. 3, Appendix A.1 / A.2).

Public API (all functions work on one initial node ``a`` in N_0, because strategies started at different
initial atoms of F_0 do not interact):

* ``superhedge_primal(mkt, a, X, constrained=False) -> LPResult``       primal (A.1) / (A.3); X: Dict[terminal node, float]
* ``superhedge_dual(mkt, a, X, constrained=False, maximize=True, tmin=0.0) -> (LPResult, z)``   dual (A.2) / constrained dual
* ``strictly_positive_dual(mkt, a, constrained=False) -> (t_star, z)``  dual process with max-min terminal weight
* ``find_tree_arbitrage(mkt, a, constrained=False) -> Optional[dict]``  arbitrage strategy (Def. 3.1) or None
* ``dual_process`` ``z = {"z0": {node: float}, "zm": {node: ndarray(M)}}``
"""
from typing import Dict, List, Optional, Tuple

import numpy as np

from src import config
from src.lp import LPResult, solve_lp
from src.tree import Node, TreeMarket, date, parent, subtree, succ

DualProcess = Dict[str, Dict[Node, np.ndarray]]


class _Cols:
    """Column registry for LP assembly."""

    def __init__(self) -> None:
        self.index: Dict[tuple, int] = {}
        self.bounds: List[Tuple[Optional[float], Optional[float]]] = []

    def add(self, key: tuple, bounds: Tuple[Optional[float], Optional[float]]) -> int:
        assert key not in self.index
        self.index[key] = len(self.bounds)
        self.bounds.append(bounds)
        return self.index[key]

    def __getitem__(self, key: tuple) -> int:
        return self.index[key]

    @property
    def n(self) -> int:
        return len(self.bounds)


class _Rows:
    """Row registry: each row is a dict {column: coefficient} with a right-hand side."""

    def __init__(self) -> None:
        self.rows: List[Dict[int, float]] = []
        self.rhs: List[float] = []

    def add(self, coeffs: Dict[int, float], rhs: float = 0.0) -> None:
        self.rows.append(coeffs)
        self.rhs.append(rhs)

    def matrix(self, n: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if not self.rows:
            return None, None
        A = np.zeros((len(self.rows), n))
        for i, r in enumerate(self.rows):
            for j, c in r.items():
                A[i, j] += c
        return A, np.array(self.rhs)


def _acc(d: Dict[int, float], j: int, c: float) -> None:
    d[j] = d.get(j, 0.0) + c


def _build_primal(mkt: TreeMarket, a: Node, constrained: bool):
    """Variables and constraints of (A.1)/(A.3) shared by the superhedging and arbitrage programs.

    Returns (cols, eq, ub, cost_row, value_rows) where ``value_rows[b]`` is the terminal liquidation value
    V(T, b) as a coefficient dict and ``cost_row`` the initial cost C(0, a)."""
    K, T, M = mkt.K, mkt.T, mkt.M
    levels = subtree(a, K, T)
    cols, eq, ub = _Cols(), _Rows(), _Rows()
    for lev in levels:
        for b in lev:
            cols.add(("h0", b), (None, None))
            for m in range(M):
                cols.add(("h", b, m), (0, None) if constrained else (None, None))
                cols.add(("u", b, m), (0, None))
                if not (constrained and b == a):  # no sale variable at the initial node in (A.3)
                    cols.add(("v", b, m), (0, None))
            if b != a:
                cols.add(("d", b), (0, None))
    for b in levels[-1]:
        for m in range(M):
            cols.add(("l", b, m), (0, None))
            if not constrained:
                cols.add(("r", b, m), (0, None))
    for lev in levels:
        for b in lev:
            bid, ask = mkt.bid[b], mkt.ask[b]
            for m in range(M):
                row = {cols[("h", b, m)]: 1.0, cols[("u", b, m)]: -1.0}
                if ("v", b, m) in cols.index:
                    row[cols[("v", b, m)]] = 1.0
                if b != a:
                    row[cols[("h", parent(b), m)]] = -1.0
                eq.add(row)
            if b != a:  # self-financing with free disposal, (3.6)
                row = {cols[("h0", b)]: 1.0, cols[("h0", parent(b))]: -1.0, cols[("d", b)]: 1.0}
                for m in range(M):
                    _acc(row, cols[("u", b, m)], ask[m])
                    if ("v", b, m) in cols.index:
                        _acc(row, cols[("v", b, m)], -bid[m])
                eq.add(row)
    cost_row = {cols[("h0", a)]: 1.0}
    for m in range(M):
        _acc(cost_row, cols[("u", a, m)], mkt.ask[a][m])
        if ("v", a, m) in cols.index:
            _acc(cost_row, cols[("v", a, m)], -mkt.bid[a][m])
    value_rows: Dict[Node, Dict[int, float]] = {}
    for b in levels[-1]:
        bid, ask = mkt.bid[b], mkt.ask[b]
        row = {cols[("h0", b)]: 1.0}
        for m in range(M):
            if constrained:
                eq.add({cols[("h", b, m)]: 1.0, cols[("l", b, m)]: -1.0})
            else:
                eq.add({cols[("h", b, m)]: 1.0, cols[("l", b, m)]: -1.0, cols[("r", b, m)]: 1.0})
            _acc(row, cols[("l", b, m)], bid[m])
            if not constrained:
                _acc(row, cols[("r", b, m)], -ask[m])
        value_rows[b] = row
    return cols, eq, ub, cost_row, value_rows


def _solve(cols: _Cols, c: Dict[int, float], eq: _Rows, ub: _Rows, maximize: bool = False) -> LPResult:
    cvec = np.zeros(cols.n)
    for j, v in c.items():
        cvec[j] += v
    A_eq, b_eq = eq.matrix(cols.n)
    A_ub, b_ub = ub.matrix(cols.n)
    return solve_lp(cvec, A_ub, b_ub, A_eq, b_eq, cols.bounds, maximize)


def superhedge_primal(mkt: TreeMarket, a: Node, X: Dict[Node, float], constrained: bool = False) -> LPResult:
    """Primal LP (A.1) (or (A.3) if ``constrained``): minimal initial cost of superhedging X at initial node a."""
    cols, eq, ub, cost_row, value_rows = _build_primal(mkt, a, constrained)
    for b, row in value_rows.items():
        ub.add({j: -c for j, c in row.items()}, -float(X[b]))  # V(T,b) >= X(b)
    return _solve(cols, cost_row, eq, ub)


def find_tree_arbitrage(mkt: TreeMarket, a: Node, constrained: bool = False) -> Optional[dict]:
    """Arbitrage (Def. 3.1) started at initial node a: C(0,a) <= 0, V(T,b) >= 0 for all b, sum_b V(T,b) >= 1.

    Returns {"C0": float, "V": {node: value}} for a feasible strategy, otherwise None."""
    cols, eq, ub, cost_row, value_rows = _build_primal(mkt, a, constrained)
    ub.add(dict(cost_row), 0.0)
    ub.add({j: -c for j, c in cost_row.items()}, 1.0)  # C >= -1: wlog C = 0 by adding cash, keeps the LP bounded
    total: Dict[int, float] = {}
    for b, row in value_rows.items():
        ub.add({j: -c for j, c in row.items()}, 0.0)
        for j, c in row.items():
            _acc(total, j, c)
    eq.add(dict(total), 1.0)  # strict positivity somewhere, normalised by scaling the strategy
    res = _solve(cols, cost_row, eq, ub)  # a nonzero objective avoids HiGHS "unknown" status on pure feasibility
    if res.status == "infeasible":
        return None
    assert res.ok, "cost is bounded below on the normalised arbitrage cone"
    x = res.x
    val = lambda row: sum(c * x[j] for j, c in row.items())
    return {"C0": val(cost_row), "V": {b: val(r) for b, r in value_rows.items()}}


def has_tree_arbitrage(mkt: TreeMarket, constrained: bool = False) -> bool:
    """NA(P) fails (resp. NA^+(P)) iff an arbitrage exists at some initial node."""
    from src.tree import initial_nodes
    return any(find_tree_arbitrage(mkt, a, constrained) is not None for a in initial_nodes(mkt.K))


def _build_dual(mkt: TreeMarket, a: Node, constrained: bool, extra_t: bool = False):
    """Dual program (A.2) / its constrained version (Appendix A.2) on the subtree of a."""
    K, T, M = mkt.K, mkt.T, mkt.M
    levels = subtree(a, K, T)
    cols, eq, ub = _Cols(), _Rows(), _Rows()
    for lev in levels:
        for b in lev:
            cols.add(("z0", b), (0, None))
            for m in range(M):
                cols.add(("z", b, m), (None, None))
    if extra_t:
        cols.add(("t",), (0, None))
    eq.add({cols[("z0", a)]: 1.0}, 1.0)
    for t, lev in enumerate(levels):
        for b in lev:
            bid, ask = mkt.bid[b], mkt.ask[b]
            if len(b) - 1 < T:
                children = succ(b, K)
                row = {cols[("z0", b)]: 1.0}
                for c in children:
                    row[cols[("z0", c)]] = -1.0
                eq.add(row)
                for m in range(M):
                    row = {cols[("z", b, m)]: 1.0}
                    for c in children:
                        row[cols[("z", c, m)]] = -1.0
                    if constrained:  # supermartingale flow: z_m(b) >= sum_c z_m(c)
                        ub.add({j: -v for j, v in row.items()}, 0.0)
                    else:
                        eq.add(row)
            for m in range(M):
                ub.add({cols[("z", b, m)]: 1.0, cols[("z0", b)]: -ask[m]}, 0.0)  # z_m <= ask z_0
                if not (constrained and b == a):  # initial lower bound is absent in the constrained dual
                    ub.add({cols[("z0", b)]: bid[m], cols[("z", b, m)]: -1.0}, 0.0)  # bid z_0 <= z_m
    if extra_t:
        for b in levels[-1]:
            ub.add({cols[("t",)]: 1.0, cols[("z0", b)]: -1.0}, 0.0)
    return cols, eq, ub, levels


def _extract(cols: _Cols, x: np.ndarray, levels: List[List[Node]], M: int) -> DualProcess:
    z0 = {b: float(x[cols[("z0", b)]]) for lev in levels for b in lev}
    zm = {b: np.array([x[cols[("z", b, m)]] for m in range(M)]) for lev in levels for b in lev}
    return {"z0": z0, "zm": zm}


def superhedge_dual(mkt: TreeMarket, a: Node, X: Dict[Node, float], constrained: bool = False,
                    maximize: bool = True, tmin: float = 0.0) -> Tuple[LPResult, Optional[DualProcess]]:
    """Dual LP: max (or min) sum_b z_0(T,b) X(b) over dual processes; ``tmin`` lower-bounds every z_0(T,b)."""
    cols, eq, ub, levels = _build_dual(mkt, a, constrained)
    for b in levels[-1]:
        lo, hi = cols.bounds[cols[("z0", b)]]
        cols.bounds[cols[("z0", b)]] = (tmin, hi)
    c = {cols[("z0", b)]: float(X[b]) for b in levels[-1]}
    res = _solve(cols, c, eq, ub, maximize=maximize)
    if not res.ok:
        return res, None
    return res, _extract(cols, res.x, levels, mkt.M)


def strictly_positive_dual(mkt: TreeMarket, a: Node, constrained: bool = False) -> Tuple[float, Optional[DualProcess]]:
    """Maximise the smallest terminal weight t = min_b z_0(T,b) over dual processes.

    t* > 0 iff a (supermartingale) consistent price system exists at a (Lemma 3.1/3.2, Thm 3.1/3.3).
    Returns (t*, process); t* = 0 when no dual process has full support (the process is None if none exists)."""
    cols, eq, ub, levels = _build_dual(mkt, a, constrained, extra_t=True)
    res = _solve(cols, {cols[("t",)]: 1.0}, eq, ub, maximize=True)
    if not res.ok:  # no dual process at all (e.g. a spread-free node whose prices cannot be a martingale)
        return 0.0, None
    return res.value, _extract(cols, res.x, levels, mkt.M)


def adjust_initial(mkt: TreeMarket, a: Node, z: DualProcess) -> DualProcess:
    """Appendix A.2: z_m(0,a) <- max{bid_m(0,a) z_0(0,a), z_m(0,a)}; leaves z_0 and the objective unchanged."""
    out = {"z0": dict(z["z0"]), "zm": {b: v.copy() for b, v in z["zm"].items()}}
    out["zm"][a] = np.maximum(mkt.bid[a] * z["z0"][a], z["zm"][a])
    return out


def mix(z: DualProcess, z_plus: DualProcess, eps: float) -> DualProcess:
    """(1-eps) z + eps z^+ (mixing argument of the proofs of Thm 3.2 / 3.4); feasible set is convex."""
    return {k: {b: (1 - eps) * z[k][b] + eps * z_plus[k][b] for b in z[k]} for k in ("z0", "zm")}


def terminal_expectation(z: DualProcess, X: Dict[Node, float], a: Node, T: int) -> float:
    """sum_b z_0(T,b) X(b) = E_Q[X | A_a] for the measure Q(. | A_a) = z_0(T, .)."""
    return float(sum(z["z0"][b] * X[b] for b in X if len(b) == T + 1 and b[:1] == a))
