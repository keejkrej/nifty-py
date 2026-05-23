from __future__ import annotations

from . import agglo
from . import opt
from .grid import (
    UndirectedGridGraph,
    UndirectedGridGraph2DSimpleNh,
    UndirectedGridGraph3DSimpleNh,
)
from .opt import lifted_multicut, mincut, minstcut, multicut
from .opt.multicut import MulticutObjectiveUndirectedGraph
from .undirected import UndirectedGraph

__all__ = [
    "UndirectedGraph",
    "UndirectedGridGraph",
    "UndirectedGridGraph2DSimpleNh",
    "UndirectedGridGraph3DSimpleNh",
    "undirectedGraph",
    "undirectedGridGraph",
    "gridGraph",
    "randomGraph",
    "agglo",
    "opt",
    "multicut",
    "mincut",
    "minstcut",
    "lifted_multicut",
    "ilpSettings",
    "run_label_propagation",
]

ilpSettings = multicut.ilpSettings

UndirectedGraph.MulticutObjective = MulticutObjectiveUndirectedGraph
UndirectedGraph.LiftedMulticutObjective = lifted_multicut.LiftedMulticutObjectiveUndirectedGraph


def undirectedGraph(numberOfNodes: int) -> UndirectedGraph:
    return UndirectedGraph(numberOfNodes)


def undirectedGridGraph(shape, simpleNh=True):
    if not simpleNh:
        raise RuntimeError("currently only simpleNh is implemented")
    shape = [int(s) for s in shape]
    if len(shape) == 2:
        return UndirectedGridGraph2DSimpleNh(shape)
    if len(shape) == 3:
        return UndirectedGridGraph3DSimpleNh(shape)
    raise RuntimeError("currently only 2D and 3D grid graph is exposed to python")


gridGraph = undirectedGridGraph


def randomGraph(numberOfNodes: int, numberOfEdges: int) -> UndirectedGraph:
    import numpy as np

    g = UndirectedGraph(numberOfNodes)
    uv = np.random.randint(low=0, high=numberOfNodes - 1, size=numberOfEdges * 2)
    uv = uv.reshape(-1, 2)
    where = np.where(uv[:, 0] != uv[:, 1])[0]
    uv = uv[where, :]
    g.insertEdges(uv)
    while g.numberOfEdges < numberOfEdges:
        u, v = np.random.randint(low=0, high=numberOfNodes - 1, size=2)
        if u != v:
            g.insertEdge(int(u), int(v))
    return g


def run_label_propagation(
    graph: UndirectedGraph,
    edge_values=None,
    nb_iter=1,
    local_edges=None,
    size_constr=-1,
    nb_threads=-1,
):
    import numpy as np

    del nb_threads
    nb_edges = graph.numberOfEdges
    edge_values = np.ones((nb_edges,), dtype="float32") if edge_values is None else edge_values
    if edge_values.shape[0] != nb_edges:
        raise ValueError("edge_values length must match number of edges")

    if local_edges is not None:
        local_edges = np.require(local_edges, dtype="bool")
    else:
        local_edges = np.ones_like(edge_values).astype("bool")

    nb_nodes = graph.numberOfNodes
    node_labels = np.arange(0, nb_nodes, dtype=np.uint64)

    for _ in range(nb_iter):
        for node in graph.nodes():
            label_scores: dict[int, float] = {}
            for neighbor in graph.nodeAdjacency(node):
                neighbor_label = int(node_labels[neighbor])
                for edge in graph.edges():
                    u, v = graph.uv(edge)
                    if (u, v) == (node, neighbor) or (v, u) == (node, neighbor):
                        if local_edges[edge]:
                            label_scores[neighbor_label] = label_scores.get(neighbor_label, 0.0) + edge_values[edge]
                        break
            if label_scores:
                best = max(label_scores.values())
                candidates = [label for label, score in label_scores.items() if score == best]
                node_labels[node] = candidates[0]

    return node_labels
