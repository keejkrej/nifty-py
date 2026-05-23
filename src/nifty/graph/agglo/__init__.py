from __future__ import annotations

import numpy as np

from ..undirected import UndirectedGraph


class EdgeWeightedClusterPolicy:
    def __init__(
        self,
        graph: UndirectedGraph,
        edgeIndicators: np.ndarray,
        edgeSizes: np.ndarray,
        nodeSizes: np.ndarray,
    ):
        self.graph = graph
        self.edge_indicators = np.asarray(edgeIndicators, dtype=np.float64)
        self.edge_sizes = np.asarray(edgeSizes, dtype=np.float64)
        self.node_sizes = np.asarray(nodeSizes, dtype=np.float64)

    def numberOfNodes(self) -> int:
        return self.graph.numberOfNodes

    def numberOfEdges(self) -> int:
        return self.graph.numberOfEdges


class AgglomerativeClustering:
    def __init__(self, cluster_policy: EdgeWeightedClusterPolicy):
        self.cluster_policy = cluster_policy
        self._labels: np.ndarray | None = None

    def run(self) -> None:
        graph = self.cluster_policy.graph
        n = graph.numberOfNodes
        parent = list(range(n))
        rank = [0] * n
        weights = self.cluster_policy.edge_indicators.copy()

        heap: list[tuple[float, int, int]] = []
        for edge in graph.edges():
            u, v = graph.uv(edge)
            heap.append((-weights[edge], edge, u, v))
        heap.sort()

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def merge(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra == rb:
                return
            if rank[ra] < rank[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            if rank[ra] == rank[rb]:
                rank[ra] += 1

        for neg_w, edge, u, v in heap:
            if -neg_w <= 0:
                break
            if find(u) != find(v):
                merge(u, v)

        self._labels = np.array([find(i) for i in range(n)], dtype=np.uint64)

    def result(self) -> np.ndarray:
        if self._labels is None:
            raise RuntimeError("call run() before result()")
        return self._labels


def edgeWeightedClusterPolicy(
    graph: UndirectedGraph,
    edgeIndicators: np.ndarray,
    edgeSizes: np.ndarray,
    nodeSizes: np.ndarray,
) -> EdgeWeightedClusterPolicy:
    return EdgeWeightedClusterPolicy(graph, edgeIndicators, edgeSizes, nodeSizes)


def agglomerativeClustering(cluster_policy: EdgeWeightedClusterPolicy) -> AgglomerativeClustering:
    return AgglomerativeClustering(cluster_policy)
