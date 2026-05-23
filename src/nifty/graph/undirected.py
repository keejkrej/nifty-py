from __future__ import annotations

from collections.abc import Iterator
from typing import Iterable

import numpy as np


class _GraphIter:
    def __init__(self, items: Iterable[int]):
        self._items = iter(items)

    def __iter__(self) -> _GraphIter:
        return self

    def __next__(self) -> int:
        return next(self._items)


class UndirectedGraph:
    """Adjacency-list undirected graph with contiguous edge ids."""

    def __init__(self, number_of_nodes: int = 0, reserve_edges: int = 0):
        self._number_of_nodes = int(number_of_nodes)
        self._adjacency: list[set[int]] = [set() for _ in range(self._number_of_nodes)]
        self._edges: list[tuple[int, int]] = []
        self._edge_lookup: dict[tuple[int, int], int] = {}

    @property
    def numberOfNodes(self) -> int:
        return self._number_of_nodes

    @property
    def numberOfEdges(self) -> int:
        return len(self._edges)

    @property
    def nodeIdUpperBound(self) -> int:
        return max(self._number_of_nodes - 1, 0)

    @property
    def edgeIdUpperBound(self) -> int:
        return max(len(self._edges) - 1, 0)

    def _edge_key(self, u: int, v: int) -> tuple[int, int]:
        return (u, v) if u <= v else (v, u)

    def insertEdge(self, u: int, v: int) -> int:
        u, v = int(u), int(v)
        if u == v:
            return -1
        key = self._edge_key(u, v)
        if key in self._edge_lookup:
            return self._edge_lookup[key]
        edge_id = len(self._edges)
        self._edges.append(key)
        self._edge_lookup[key] = edge_id
        self._adjacency[u].add(v)
        self._adjacency[v].add(u)
        return edge_id

    def insertEdges(self, array: np.ndarray) -> None:
        array = np.asarray(array, dtype=np.uint64)
        if array.ndim != 2 or array.shape[1] != 2:
            raise ValueError("insertEdges expects an Nx2 array")
        for u, v in array:
            self.insertEdge(int(u), int(v))

    def findEdge(self, u: int, v: int | tuple[int, int] | list[int] | None = None) -> int:
        if v is None:
            if isinstance(u, (tuple, list)):
                a, b = u
            else:
                raise TypeError("findEdge expects (u, v) or uv pair")
            return self.findEdge(int(a), int(b))
        return self._edge_lookup.get(self._edge_key(int(u), int(v)), -1)

    def findEdges(self, uv: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, dtype=np.uint64)
        out = np.empty(uv.shape[0], dtype=np.int64)
        for i, (u, v) in enumerate(uv):
            out[i] = self.findEdge(int(u), int(v))
        return out

    def u(self, edge: int) -> int:
        return self._edges[int(edge)][0]

    def v(self, edge: int) -> int:
        return self._edges[int(edge)][1]

    def uv(self, edge: int) -> tuple[int, int]:
        return self._edges[int(edge)]

    def uvIds(self) -> np.ndarray:
        if not self._edges:
            return np.zeros((0, 2), dtype=np.uint64)
        return np.asarray(self._edges, dtype=np.uint64)

    def nodes(self) -> _GraphIter:
        return _GraphIter(range(self._number_of_nodes))

    def edges(self) -> _GraphIter:
        return _GraphIter(range(len(self._edges)))

    def nodeAdjacency(self, node_id: int) -> _GraphIter:
        return _GraphIter(self._adjacency[int(node_id)])

    def assign(self, number_of_nodes: int = 0, reserve_edges: int = 0) -> None:
        self.__init__(number_of_nodes, reserve_edges)

    def shrinkToFit(self) -> None:
        return None

    def nodeLabelsToEdgeLabels(self, node_labels: np.ndarray) -> np.ndarray:
        node_labels = np.asarray(node_labels, dtype=np.uint64)
        out = np.zeros(self.numberOfEdges, dtype=np.uint16)
        for edge in self.edges():
            u, v = self.uv(edge)
            out[edge] = 1 if node_labels[u] != node_labels[v] else 0
        return out

    def serialize(self) -> np.ndarray:
        data = [self.numberOfNodes, self.numberOfEdges]
        for u, v in self._edges:
            data.extend([u, v])
        return np.asarray(data, dtype=np.uint64)

    def deserialize(self, serialization: np.ndarray) -> None:
        serialization = np.asarray(serialization, dtype=np.uint64).ravel()
        n_nodes = int(serialization[0])
        n_edges = int(serialization[1])
        self.assign(n_nodes)
        for i in range(n_edges):
            u = int(serialization[2 + 2 * i])
            v = int(serialization[2 + 2 * i + 1])
            self.insertEdge(u, v)

    def extractSubgraphFromNodes(self, node_list: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        node_set = set(int(n) for n in np.asarray(node_list).ravel())
        inner: list[int] = []
        outer: list[int] = []
        for edge in self.edges():
            u, v = self.uv(edge)
            u_in = u in node_set
            v_in = v in node_set
            if u_in and v_in:
                inner.append(edge)
            elif u_in or v_in:
                outer.append(edge)
        return np.asarray(inner, dtype=np.int64), np.asarray(outer, dtype=np.int64)

    def edgesFromNodeList(self, node_list) -> list[int]:
        inner, _ = self.extractSubgraphFromNodes(np.asarray(node_list))
        return inner.tolist()

    def __str__(self) -> str:
        return f"#Nodes {self.numberOfNodes} #Edges {self.numberOfEdges}"
