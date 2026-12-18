"""Finite tree market of Sec. 3.1: path space Omega = E^{T+1}, nodes N_t = E^{t+1}, canonical filtration with
nontrivial F_0 = sigma(X_0). A node is the tuple (x_0, ..., x_t) of states observed up to date t."""
import itertools
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

Node = Tuple[int, ...]


@dataclass
class TreeMarket:
    """Bid/ask price vectors (length M) at every node; K states per date, horizon T."""

    K: int
    T: int
    M: int
    bid: Dict[Node, np.ndarray]
    ask: Dict[Node, np.ndarray]

    def __post_init__(self) -> None:
        for node in all_nodes(self.K, self.T):
            b, a = np.asarray(self.bid[node], float), np.asarray(self.ask[node], float)
            assert b.shape == (self.M,) and a.shape == (self.M,)
            assert (b >= 0).all() and (b <= a + 1e-15).all(), f"need 0 <= bid <= ask at {node}"


def nodes_at(K: int, t: int) -> List[Node]:
    """N_t = E^{t+1}."""
    return [tuple(x) for x in itertools.product(range(K), repeat=t + 1)]


def all_nodes(K: int, T: int) -> List[Node]:
    return [n for t in range(T + 1) for n in nodes_at(K, t)]


def succ(node: Node, K: int) -> List[Node]:
    """Succ_t(a): one-step successors of a node."""
    return [node + (k,) for k in range(K)]


def parent(node: Node) -> Node:
    """b^-: parent of a non-initial node."""
    assert len(node) >= 2
    return node[:-1]


def date(node: Node) -> int:
    return len(node) - 1


def initial_nodes(K: int) -> List[Node]:
    return nodes_at(K, 0)


def subtree(a: Node, K: int, T: int) -> List[List[Node]]:
    """N_t(a) for t = date(a), ..., T (list indexed from the date of a)."""
    levels = [[a]]
    for _ in range(date(a), T):
        levels.append([c for b in levels[-1] for c in succ(b, K)])
    return levels


def terminal_nodes(a: Node, K: int, T: int) -> List[Node]:
    return subtree(a, K, T)[-1]


def reference_measure(node: Node, K: int) -> float:
    """R(A_b) for the uniform full-support reference measure on E^{T+1}: K^{-(t+1)} for b in N_t."""
    return float(K) ** -(date(node) + 1)


def path_measure_of_node(Qpath: Dict[Node, float], node: Node) -> float:
    """Q(A_b) = total mass of the paths (terminal nodes) passing through b."""
    return sum(p for w, p in Qpath.items() if w[:len(node)] == node)
