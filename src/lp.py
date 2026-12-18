"""Thin wrapper around scipy.optimize.linprog (HiGHS) with explicit status handling."""
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import linprog

OPTIMAL, INFEASIBLE, UNBOUNDED = "optimal", "infeasible", "unbounded"


@dataclass
class LPResult:
    """Outcome of an LP: status in {optimal, infeasible, unbounded}, objective value and solution."""

    status: str
    value: float
    x: Optional[np.ndarray]

    @property
    def ok(self) -> bool:
        return self.status == OPTIMAL


def solve_lp(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None, maximize: bool = False) -> LPResult:
    """Solve min c@x (or max if ``maximize``) with HiGHS.

    ``bounds`` is a list of (lo, hi) pairs (None = unbounded) or a single pair applied to every variable.
    Raises RuntimeError for solver failures other than infeasible/unbounded.
    """
    c = np.asarray(c, dtype=float)
    n = c.size
    if bounds is None:
        bounds = (0, None)
    sign = -1.0 if maximize else 1.0
    kw = dict(A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    res = linprog(sign * c, **kw)
    if res.status == 4 and "not recognized" in res.message:
        # HiGHS presolve occasionally ends with model_status Unknown on degenerate infeasible programs
        res = linprog(sign * c, options={"presolve": False}, **kw)
    if res.status == 0:
        return LPResult(OPTIMAL, float(sign * res.fun), np.asarray(res.x))
    if res.status == 2:
        return LPResult(INFEASIBLE, float("nan"), None)
    if res.status == 3:
        return LPResult(UNBOUNDED, float("inf") if maximize else float("-inf"), None)
    # HiGHS may report "unbounded or infeasible" (status 4); resolve it with a zero objective
    if res.status == 4 and "unbounded or infeasible" in res.message.lower():
        probe = linprog(np.zeros(n), A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if probe.status == 2:
            return LPResult(INFEASIBLE, float("nan"), None)
        if probe.status == 0:
            return LPResult(UNBOUNDED, float("inf") if maximize else float("-inf"), None)
    raise RuntimeError(f"LP solver failure (status {res.status}): {res.message}")


def is_feasible(A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None, n: Optional[int] = None) -> bool:
    """Feasibility of a polyhedron (zero objective)."""
    if n is None:
        n = (A_ub if A_ub is not None else A_eq).shape[1]
    return solve_lp(np.zeros(n), A_ub, b_ub, A_eq, b_eq, bounds).ok
