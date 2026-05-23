from __future__ import annotations

import numpy as np

from ..._backends import has_qpbo
from ..undirected import UndirectedGraph


def solve_pairwise_mincut(graph: UndirectedGraph, weights: np.ndarray, improve: bool = True) -> np.ndarray:
    """Minimize sum_e w_e * [label_u != label_v] over binary node labels."""
    weights = np.asarray(weights, dtype=np.float64)
    if graph.numberOfNodes == 0:
        return np.zeros(0, dtype=np.uint64)

    if has_qpbo():
        try:
            return _solve_thinqpbo(graph, weights, improve=improve)
        except Exception:
            pass

    return _solve_greedy_multicut(graph, weights)


def _solve_thinqpbo(graph: UndirectedGraph, weights: np.ndarray, improve: bool) -> np.ndarray:
    import thinqpbo as tq

    qpbo = tq.QPBODouble()
    qpbo.add_node(graph.numberOfNodes)
    for edge in graph.edges():
        u, v = graph.uv(edge)
        w = float(weights[edge])
        qpbo.add_pairwise_term(int(u), int(v), 0.0, w, w, 0.0)

    qpbo.solve()
    qpbo.compute_weak_persistencies()
    labels = np.zeros(graph.numberOfNodes, dtype=np.uint64)
    for node in graph.nodes():
        labels[node] = int(qpbo.get_label(node))
    return labels


def _solve_greedy_multicut(graph: UndirectedGraph, weights: np.ndarray) -> np.ndarray:
    from .multicut import MulticutGreedyAdditiveSettings, MulticutGreedyAdditiveSolver, MulticutObjective

    objective = MulticutObjective(graph, weights)
    solver = MulticutGreedyAdditiveSolver(objective, MulticutGreedyAdditiveSettings())
    return solver.optimize()
