"""Synthetic markets for all experiments (no external market data is used).

Single-period generators (Sec. 2), the exact instance of Example 2.1, multi-period tree generators (Sec. 3)
and rectangular kernel families (Sec. 3.5, Example 3.1).
"""
from typing import Dict, Optional, Tuple

import numpy as np

from src import config
from src.single_period import SPMarket
from src.tree import Node, TreeMarket, all_nodes, initial_nodes, parent, succ


# --------------------------------------------------------------------------- single period
def proportional_market(mid0: np.ndarray, mid1: np.ndarray, lam: float) -> SPMarket:
    """Proportional transaction-cost special case: bid = (1-lam) S, ask = (1+lam) S, lam in [0,1] (Sec. 2.1)."""
    assert 0.0 <= lam <= 1.0
    mid0, mid1 = np.asarray(mid0, float), np.asarray(mid1, float)
    return SPMarket((1 - lam) * mid0, (1 + lam) * mid0, (1 - lam) * mid1, (1 + lam) * mid1)


def random_sp_market(rng: np.random.Generator, K: Optional[int] = None, M: Optional[int] = None,
                     m_max: Optional[int] = None) -> SPMarket:
    """Random single-period market with 0 <= bid <= ask.

    Initial mid prices, per-market drift and volatility are random so that both arbitrage-free and
    arbitrage-containing markets occur; spreads are either proportional (common lambda) or state dependent.
    """
    if K is None:
        K = int(rng.integers(config.SP_K_RANGE[0], config.SP_K_RANGE[1] + 1))
    if M is None:
        hi = config.SP_M_RANGE[1] if m_max is None else min(m_max, config.SP_M_RANGE[1])
        M = int(rng.integers(config.SP_M_RANGE[0], hi + 1))
    mid0 = rng.uniform(*config.SP_PRICE_RANGE, size=M)
    drift = rng.uniform(*config.SP_DRIFT_RANGE)
    vol = rng.uniform(*config.SP_TERMINAL_VOL_RANGE)
    mid1 = mid0[None, :] * np.exp(drift + vol * rng.standard_normal((K, M)))
    lam0 = rng.uniform(0.0, config.SP_SPREAD_MAX, size=M)
    bid0, ask0 = (1 - lam0) * mid0, (1 + lam0) * mid0
    if rng.random() < config.SP_NOISE_SPREAD_PROB:
        lam1 = rng.uniform(0.0, config.SP_SPREAD_MAX, size=(K, M))
    else:
        lam1 = np.full((K, M), rng.uniform(0.0, config.SP_SPREAD_MAX))
    return SPMarket(bid0, ask0, (1 - lam1) * mid1, (1 + lam1) * mid1)


def random_physical_family(rng: np.random.Generator, K: int) -> np.ndarray:
    """Family P of probability vectors (rows) whose supports jointly cover all states (condition 2.2)."""
    n = int(rng.integers(config.SP_P_FAMILY_SIZE[0], config.SP_P_FAMILY_SIZE[1] + 1))
    P = np.zeros((n, K))
    for j in range(n):
        support = rng.random(K) < 0.6
        if not support.any():
            support[rng.integers(K)] = True
        w = rng.dirichlet(np.ones(support.sum()))
        P[j, support] = w
    for k in np.where(P.max(axis=0) == 0)[0]:
        j = int(rng.integers(n))
        P[j, k] = rng.uniform(0.05, 0.5)
        P[j] /= P[j].sum()
    assert (P.max(axis=0) > 0).all()
    return P


def random_claim(rng: np.random.Generator, K: int, scale: float = config.SP_CLAIM_SCALE) -> np.ndarray:
    """Random cash claim X: Omega -> R."""
    return scale * rng.standard_normal(K)


def random_q_family(rng: np.random.Generator, K: int, kind: Optional[str] = None) -> np.ndarray:
    """Random family Q satisfying (2.10): 'singleton', 'dirac' (all unit vectors) or 'list' of full-support vectors."""
    if kind is None:
        kind = str(rng.choice(["singleton", "dirac", "list"]))
    if kind == "singleton":
        return rng.dirichlet(np.ones(K))[None, :]
    if kind == "dirac":
        return np.eye(K)
    n = int(rng.integers(config.EXP3_Q_FAMILY_SIZE[0], config.EXP3_Q_FAMILY_SIZE[1] + 1))
    return rng.dirichlet(np.ones(K), size=n)


def example21_market() -> Tuple[SPMarket, np.ndarray]:
    """Example 2.1: two states, two risky assets, initial spread [0.45, 0.50], no terminal spread.
    Returns the market and the family Q = {delta_w1, delta_w2}."""
    lo, hi = config.EX21_SPREAD
    term = np.array(config.EX21_TERMINAL, float).T   # (K=2, M=2): row k = state, column m = asset
    mkt = SPMarket(np.full(2, lo), np.full(2, hi), term, term)
    return mkt, np.eye(2)


# --------------------------------------------------------------------------- multi-period trees
def random_tree_market(rng: np.random.Generator, K: Optional[int] = None, T: Optional[int] = None,
                       M: Optional[int] = None, t_choices: Optional[Tuple[int, ...]] = None) -> TreeMarket:
    """Random finite tree (Sec. 3.1) with node-dependent bid/ask prices and nontrivial F_0.

    Every initial node has its own random initial quote; mid prices follow a log-random walk with a
    per-market drift; the half-spread of every (node, asset) is proportional with a random lambda, and is
    zero with probability TREE_ZERO_SPREAD_PROB (so no efficient-friction assumption is imposed)."""
    while True:
        k = K if K is not None else int(rng.choice(config.TREE_K_CHOICES))
        t = T if T is not None else int(rng.choice(t_choices or config.TREE_T_CHOICES))
        if sum(k ** (s + 1) for s in range(t + 1)) <= config.TREE_MAX_NODES:
            break
    m = M if M is not None else int(rng.choice(config.TREE_M_CHOICES))
    drift = rng.uniform(*config.TREE_DRIFT_RANGE)
    mid: Dict[Node, np.ndarray] = {}
    for a in initial_nodes(k):
        mid[a] = rng.uniform(*config.SP_PRICE_RANGE, size=m)
    bid: Dict[Node, np.ndarray] = {}
    ask: Dict[Node, np.ndarray] = {}
    for node in all_nodes(k, t):
        if len(node) > 1:
            mid[node] = mid[parent(node)] * np.exp(drift + config.TREE_STEP_VOL * rng.standard_normal(m))
        lam = rng.uniform(0.0, config.TREE_SPREAD_MAX, size=m)
        lam[rng.random(m) < config.TREE_ZERO_SPREAD_PROB] = 0.0
        bid[node], ask[node] = (1 - lam) * mid[node], (1 + lam) * mid[node]
    return TreeMarket(k, t, m, bid, ask)


def random_tree_claim(rng: np.random.Generator, mkt: TreeMarket, scale: float = config.EXP5_CLAIM_SCALE) -> Dict[Node, float]:
    """Random F_T-measurable cash claim, payoffs in [-scale, scale] (wide ranges stress the LPs)."""
    return {b: float(rng.uniform(-scale, scale)) for b in all_nodes(mkt.K, mkt.T) if len(b) == mkt.T + 1}


def example31_market() -> TreeMarket:
    """Example 3.1: T=2, E={0,1}, two risky assets with spread [0.45, 0.50] at dates 0 and 1 at every node and
    no spread at maturity; terminal prices S_1(2) = (0.1, 1.2), S_2(2) = (1.2, 0.1) for X_2 = 0, 1."""
    lo, hi = config.EX31_SPREAD
    term = np.array(config.EX31_TERMINAL, float)  # row m, column X_2
    bid, ask = {}, {}
    for node in all_nodes(2, 2):
        if len(node) < 3:
            bid[node], ask[node] = np.full(2, lo), np.full(2, hi)
        else:
            bid[node] = ask[node] = term[:, node[-1]].copy()
    return TreeMarket(2, 2, 2, bid, ask)


def random_rectangular_family(rng: np.random.Generator, K: int, T: int,
                             identical: bool = False) -> Dict[Node, Tuple[np.ndarray, np.ndarray]]:
    """Rectangular family (Sec. 3.5): at every nonterminal node an interval box [lo_k, hi_k] for the one-step
    conditional probabilities of the K successors (all lo_k > 0 so pasted measures have full support).
    ``identical=True`` gives every node the same (singleton) kernel, the situation of condition (3.33)."""
    kernels: Dict[Node, Tuple[np.ndarray, np.ndarray]] = {}
    base = rng.dirichlet(5 * np.ones(K))
    for node in all_nodes(K, T - 1):
        p = base if identical else rng.dirichlet(5 * np.ones(K))
        w = 0.0 if identical else rng.uniform(*config.EXP7_KERNEL_WIDTH_RANGE)
        lo = np.maximum(p - w, 1e-3)
        hi = np.minimum(p + w, 1.0)
        lo = np.minimum(lo, p)
        kernels[node] = (lo, hi)
    return kernels
