from __future__ import annotations

import numpy as np

from ...undirected import UndirectedGraph
from ...._backends import has_cplex, has_glpk, has_gurobi, has_pulp


def solve_multicut_ilp(graph: UndirectedGraph, weights: np.ndarray, solver_name: str | None = None) -> np.ndarray:
    if not has_pulp():
        raise RuntimeError("multicut ILP requires pulp; install with: uv sync")

    import pulp

    n = graph.numberOfNodes
    edges = list(graph.edges())
    y = {edge: pulp.LpVariable(f"y_{edge}", cat="Binary") for edge in edges}

    if solver_name is None:
        if has_cplex():
            solver_name = "CPLEX"
        elif has_gurobi():
            solver_name = "GUROBI"
        elif has_glpk():
            solver_name = "GLPK_CMD"
        else:
            solver_name = pulp.PULP_CBC_CMD(msg=False).solver  # type: ignore[attr-defined]

    prob = pulp.LpProblem("multicut", pulp.LpMinimize)
    prob += pulp.lpSum(float(weights[edge]) * y[edge] for edge in edges)

    # Cycle constraints for triangles (necessary but not sufficient; good for small graphs)
    adjacency: dict[int, set[int]] = {node: set() for node in graph.nodes()}
    for edge in edges:
        u, v = graph.uv(edge)
        adjacency[u].add(v)
        adjacency[v].add(u)

    for u in graph.nodes():
        neighbors = sorted(adjacency[u])
        for i, v in enumerate(neighbors):
            for w in neighbors[i + 1 :]:
                if w in adjacency[v]:
                    e_uv = graph.findEdge(u, v)
                    e_uw = graph.findEdge(u, w)
                    e_vw = graph.findEdge(v, w)
                    prob += y[e_uv] + y[e_uw] + y[e_vw] >= 2

    if isinstance(solver_name, str):
        if solver_name.upper() == "CPLEX" and has_cplex():
            solver = pulp.CPLEX_CMD(msg=False)
        elif solver_name.upper() == "GUROBI" and has_gurobi():
            solver = pulp.GUROBI_CMD(msg=False)
        elif solver_name.upper() in {"GLPK", "GLPK_CMD"}:
            solver = pulp.GLPK_CMD(msg=False)
        else:
            solver = pulp.PULP_CBC_CMD(msg=False)
    else:
        solver = solver_name

    prob.solve(solver)

    cut_edges = {edge for edge in edges if pulp.value(y[edge]) > 0.5}
    labels = np.arange(n, dtype=np.uint64)
    ufd_parent = list(range(n))

    def find(x: int) -> int:
        while ufd_parent[x] != x:
            ufd_parent[x] = ufd_parent[ufd_parent[x]]
            x = ufd_parent[x]
        return x

    for edge in cut_edges:
        u, v = graph.uv(edge)
        ru, rv = find(u), find(v)
        if ru != rv:
            ufd_parent[rv] = ru

    for node in range(n):
        labels[node] = find(node)
    return labels
