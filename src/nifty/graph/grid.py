from __future__ import annotations

from collections.abc import Sequence

from .undirected import UndirectedGraph, _GraphIter


class UndirectedGridGraph(UndirectedGraph):
    """Grid graph with simple (axis-aligned) neighborhood connectivity."""

    def __init__(self, shape: Sequence[int]):
        self._shape = tuple(int(s) for s in shape)
        self._dim = len(self._shape)
        n_nodes = 1
        for s in self._shape:
            n_nodes *= s
        super().__init__(n_nodes)
        self._build_edges()

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    def _build_edges(self) -> None:
        for coord in self._iter_coordinates():
            u = self.coordinateToNode(coord)
            for axis in range(self._dim):
                ncoord = list(coord)
                ncoord[axis] += 1
                if ncoord[axis] < self._shape[axis]:
                    v = self.coordinateToNode(tuple(ncoord))
                    self.insertEdge(u, v)

    def _iter_coordinates(self):
        if self._dim == 1:
            for x0 in range(self._shape[0]):
                yield (x0,)
        elif self._dim == 2:
            for x0 in range(self._shape[0]):
                for x1 in range(self._shape[1]):
                    yield (x0, x1)
        elif self._dim == 3:
            for x0 in range(self._shape[0]):
                for x1 in range(self._shape[1]):
                    for x2 in range(self._shape[2]):
                        yield (x0, x1, x2)
        else:
            raise RuntimeError("currently only 1D, 2D and 3D grid graphs are supported")

    def coordinateToNode(self, coord: Sequence[int]) -> int:
        coord = tuple(int(c) for c in coord)
        node = 0
        stride = 1
        for axis in range(self._dim - 1, -1, -1):
            node += coord[axis] * stride
            stride *= self._shape[axis]
        return node

    def nodeToCoordinate(self, node: int) -> list[int]:
        node = int(node)
        coord = [0] * self._dim
        for axis in range(self._dim - 1, -1, -1):
            coord[axis] = node % self._shape[axis]
            node //= self._shape[axis]
        return coord


UndirectedGridGraph2DSimpleNh = UndirectedGridGraph
UndirectedGridGraph3DSimpleNh = UndirectedGridGraph
