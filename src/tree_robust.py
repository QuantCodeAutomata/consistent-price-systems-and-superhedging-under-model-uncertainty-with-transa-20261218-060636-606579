"""Multi-period robust lower / upper systems for a rectangular family Q (paper Sec. 3.5, Defs. 3.4-3.5,
recursions (3.30)-(3.31), Theorem 3.5, condition (3.33), Corollary 3.1, Example 3.1).

A rectangular family is given by ``kernels``: for every nonterminal node b a pair (lo, hi) of vectors in R^K with
0 < lo <= hi; the admissible one-step conditional laws at b are {p : lo <= p <= hi, sum p = 1}, chosen independently
at every node (the pasting of Sec. 3.5).  Conditional lower/upper expectations (3.29) at b are the min/max over that set.
"""
import itertools
from typing import Dict, Optional, Tuple

import numpy as np

from src import config
from src.lp import solve_lp
from src.tree import Node, TreeMarket, all_nodes, date, subtree, succ

Kernels = Dict[Node, Tuple[np.ndarray, np.ndarray]]
Process = Dict[Node, np.ndarray]


# ------------------------------------------------------------------------------------- one-step expectations
def box_expectation(lo: np.ndarray, hi: np.ndarray, x: np.ndarray, upper: bool) -> float:
    """sup (``upper``) or inf of p . x over {lo <= p <= hi, sum p = 1} (greedy allocation of the free mass)."""
    assert lo.sum() <= 1 + 1e-12 and hi.sum() >= 1 - 1e-12
    p = lo.astype(float).copy()
    free = 1.0 - p.sum()
    for k in np.argsort(-x if upper else x):
        add = min(hi[k] - lo[k], free)
        p[k] += add
        free -= add
    assert abs(free) < 1e-9
    return float(p @ x)


def box_vertices(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Vertices of {lo <= p <= hi, sum p = 1}: all but one coordinate at a bound, the last one by normalisation."""
    K = len(lo)
    out = []
    for free in range(K):
        others = [k for k in range(K) if k != free]
        for choice in itertools.product([0, 1], repeat=K - 1):
            p = np.zeros(K)
            for k, c in zip(others, choice):
                p[k] = hi[k] if c else lo[k]
            p[free] = 1.0 - p.sum()
            if lo[free] - 1e-12 <= p[free] <= hi[free] + 1e-12:
                out.append(np.clip(p, lo, hi))
    return np.unique(np.round(np.array(out), 12), axis=0)


def conditional_expectation(kernels: Kernels, K: int, b: Node, values: Process, upper: bool) -> np.ndarray:
    """E_t^Q[x] (lower) or Ebar_t^Q[x] (upper) at node b for the nodewise constants ``values`` on the successors."""
    lo, hi = kernels[b]
    V = np.array([values[c] for c in succ(b, K)])  # (K, M)
    return np.array([box_expectation(lo, hi, V[:, m], upper) for m in range(V.shape[1])])


# ----------------------------------------------------------------------------------------- recursions
def minimal_processes(mkt: TreeMarket, kernels: Kernels) -> Tuple[Process, Process]:
    """(3.30)-(3.31): L(T)=U(T)=bid; L(t,b)=max{bid(b), E_t L(t+1)}, U(t,b)=max{bid(b), Ebar_t U(t+1)} (assetwise)."""
    K, T = mkt.K, mkt.T
    L: Process = {}
    U: Process = {}
    for b in all_nodes(K, T):
        if date(b) == T:
            L[b] = mkt.bid[b].copy()
            U[b] = mkt.bid[b].copy()
    for t in range(T - 1, -1, -1):
        for b in [n for n in all_nodes(K, T) if date(n) == t]:
            L[b] = np.maximum(mkt.bid[b], conditional_expectation(kernels, K, b, L, upper=False))
            U[b] = np.maximum(mkt.bid[b], conditional_expectation(kernels, K, b, U, upper=True))
    return L, U


def feasibility_tests(mkt: TreeMarket, L: Process, U: Process, tol: float = config.TOL_FEAS) -> Dict[str, bool]:
    """Theorem 3.5: lower feasible iff L <= ask everywhere; upper feasible iff U <= ask; and bid <= L <= U."""
    nodes = list(L)
    return {
        "lower_feasible": all(np.all(L[b] <= mkt.ask[b] + tol) for b in nodes),
        "upper_feasible": all(np.all(U[b] <= mkt.ask[b] + tol) for b in nodes),
        "ordering": all(np.all(mkt.bid[b] <= L[b] + tol) and np.all(L[b] <= U[b] + tol) for b in nodes),
    }


def slack_form_upper_feasible(mkt: TreeMarket, L: Process, U: Process, tol: float = config.TOL_FEAS) -> bool:
    """(3.32): U - L <= ask - L at every node (read under lower feasibility)."""
    return all(np.all((U[b] - L[b]) <= (mkt.ask[b] - L[b]) + tol) for b in L)


def system_is_valid(mkt: TreeMarket, kernels: Kernels, S: Process, kind: str, tol: float = config.TOL_FEAS) -> bool:
    """Definitions 3.4 / 3.5: S* in the spread at every node and S*(t,b) >= E_t^Q (lower) / Ebar_t^Q (upper) S*(t+1)."""
    assert kind in ("lower", "upper")
    for b in S:
        if np.any(S[b] < mkt.bid[b] - tol) or np.any(S[b] > mkt.ask[b] + tol):
            return False
        if date(b) < mkt.T:
            rhs = conditional_expectation(kernels, mkt.K, b, S, upper=(kind == "upper"))
            if np.any(S[b] < rhs - tol):
                return False
    return True


# ------------------------------------------------------------------------- independent LP existence check
def n_vertex_combos(kernels: Kernels, K: int, T: int) -> int:
    n = 1
    for b in all_nodes(K, T - 1):
        n *= len(box_vertices(*kernels[b]))
        if n > 10 ** 9:
            break
    return n


def system_exists_lp(mkt: TreeMarket, kernels: Kernels, kind: str,
                     max_combos: int = config.EXP7_MAX_VERTEX_COMBOS) -> Optional[bool]:
    """Existence of a valid system by linear programming over the shadow prices (assets decouple).

    Upper: S*(b) >= v . S*(children) for every vertex v of every kernel box (one LP).  Lower: for every node some
    vertex v works, an enumeration over vertex choices (one LP each).  Returns None if the enumeration exceeds
    ``max_combos``."""
    K, T = mkt.K, mkt.T
    nodes = all_nodes(K, T)
    idx = {b: i for i, b in enumerate(nodes)}
    nonterm = all_nodes(K, T - 1)
    verts = {b: box_vertices(*kernels[b]) for b in nonterm}
    if kind == "lower" and n_vertex_combos(kernels, K, T) > max_combos:
        return None

    def row(b: Node, v: np.ndarray) -> np.ndarray:
        r = np.zeros(len(nodes))
        r[idx[b]] = -1.0
        for c, w in zip(succ(b, K), v):
            r[idx[c]] += w
        return r  # v . S(children) - S(b) <= 0

    for m in range(mkt.M):
        bounds = [(mkt.bid[b][m], mkt.ask[b][m]) for b in nodes]
        zero = np.zeros(len(nodes))
        if kind == "upper":
            A = np.array([row(b, v) for b in nonterm for v in verts[b]])
            ok = solve_lp(zero, A, np.zeros(len(A)), bounds=bounds).ok
        else:
            ok = False
            for choice in itertools.product(*[range(len(verts[b])) for b in nonterm]):
                A = np.array([row(b, verts[b][i]) for b, i in zip(nonterm, choice)])
                if solve_lp(zero, A, np.zeros(len(A)), bounds=bounds).ok:
                    ok = True
                    break
        if not ok:
            return False
    return True


# ------------------------------------------------------------------------------ dynamic consistency, (3.33)
def nested_expectation(kernels: Kernels, K: int, T: int, a: Node, X: Dict[Node, float], upper: bool) -> float:
    """Ebar_t^Q[X] at a computed by the backward recursion x(b) = Ebar_t^Q[x(children)] (right side of the tower identity)."""
    val = {b: np.array([X[b]]) for lev in subtree(a, K, T) for b in lev if date(b) == T}
    for lev in reversed(subtree(a, K, T)[:-1]):
        for b in lev:
            val[b] = conditional_expectation(kernels, K, b, val, upper)
    return float(val[a][0])


def direct_expectation(kernels: Kernels, K: int, T: int, a: Node, X: Dict[Node, float], upper: bool,
                       max_combos: int = config.EXP7_MAX_VERTEX_COMBOS) -> Optional[float]:
    """sup/inf over all pasted measures of E_Q[X | A_a], by enumerating vertex kernels at every node of the subtree
    (E_Q[X|A_a] is linear in each node's kernel given the others, so extremes sit at vertex combinations)."""
    levels = subtree(a, K, T)
    nodes = [b for lev in levels[:-1] for b in lev]
    verts = [box_vertices(*kernels[b]) for b in nodes]
    if np.prod([len(v) for v in verts], dtype=float) > max_combos:
        return None
    best = -np.inf if upper else np.inf
    for choice in itertools.product(*[range(len(v)) for v in verts]):
        kern = {b: verts[i][j] for i, (b, j) in enumerate(zip(nodes, choice))}
        val = {b: float(X[b]) for b in levels[-1]}
        for lev in reversed(levels[:-1]):
            for b in lev:
                val[b] = float(sum(p * val[c] for p, c in zip(kern[b], succ(b, K))))
        best = max(best, val[a]) if upper else min(best, val[a])
    return float(best)


def agreement_condition(mkt: TreeMarket, kernels: Kernels, L: Process, tol: float = config.TOL_FEAS) -> bool:
    """(3.33): max{bid, E_t L(t+1)} = max{bid, Ebar_t L(t+1)} at every nonterminal node."""
    for b in all_nodes(mkt.K, mkt.T - 1):
        lo = np.maximum(mkt.bid[b], conditional_expectation(kernels, mkt.K, b, L, upper=False))
        hi = np.maximum(mkt.bid[b], conditional_expectation(kernels, mkt.K, b, L, upper=True))
        if np.any(np.abs(hi - lo) > tol):
            return False
    return True


def max_gap(L: Process, U: Process) -> float:
    """Delta = max over nodes and assets of U - L."""
    return float(max(np.max(U[b] - L[b]) for b in L))


def obstruction_inequality(kernels: Kernels, K: int, b: Node, S: Process, h: np.ndarray) -> Dict[str, float]:
    """inf_Q E_Q[sum_m h_m S*_m(t+1) | A_b] versus sum_m h_m inf_Q E_Q[S*_m(t+1) | A_b], h >= 0."""
    assert (h >= 0).all()
    lo, hi = kernels[b]
    V = np.array([S[c] for c in succ(b, K)])
    lhs = box_expectation(lo, hi, V @ h, upper=False)
    rhs = float(h @ conditional_expectation(kernels, K, b, S, upper=False))
    return {"lhs": lhs, "rhs": rhs, "gap": lhs - rhs}


def singleton_kernels(kernel: Dict[Node, np.ndarray]) -> Kernels:
    """Family {Qhat}: the pasted measure with kernel p(.|b) is a rectangular family with lo = hi = p."""
    return {b: (np.asarray(p, float), np.asarray(p, float)) for b, p in kernel.items()}


def example31_kernels() -> Kernels:
    """Example 3.1: Q(X_{t+1}=1 | A_b) in [0.1, 0.9] independently at every node, E = {0, 1}."""
    lo_p, hi_p = config.EX31_TRANSITION_BOUNDS
    return {b: (np.array([1 - hi_p, lo_p]), np.array([1 - lo_p, hi_p])) for b in all_nodes(2, 1)}
