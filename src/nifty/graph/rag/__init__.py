from __future__ import annotations

import numpy as np

from ..undirected import UndirectedGraph
from ..._fast import compute_rag_edge_pairs


class ExplicitLabelsGridRag(UndirectedGraph):
    """Region adjacency graph built from a label image."""

    def __init__(
        self,
        labels: np.ndarray,
        number_of_labels: int,
        shape: tuple[int, ...] | None = None,
    ):
        self._labels = np.asarray(labels)
        self._shape = tuple(self._labels.shape) if shape is None else shape
        self._number_of_labels = int(number_of_labels)
        super().__init__(self._number_of_labels)
        self._compute_rag()

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def numberOfLabels(self) -> int:
        return self._number_of_labels

    def _compute_rag(self) -> None:
        edge_u, edge_v = compute_rag_edge_pairs(self._labels)
        seen: set[tuple[int, int]] = set()
        for u, v in zip(edge_u, edge_v):
            key = (int(u), int(v)) if int(u) <= int(v) else (int(v), int(u))
            if key in seen:
                continue
            seen.add(key)
            UndirectedGraph.insertEdge(self, key[0], key[1])

    def insertEdge(self, u: int, v: int) -> int:
        raise RuntimeError("cannot insert edges into a region adjacency graph")


ExplicitLabelsGridRag2D = ExplicitLabelsGridRag
ExplicitLabelsGridRag3D32 = ExplicitLabelsGridRag
ExplicitLabelsGridRag3D64 = ExplicitLabelsGridRag


def explicitLabelsGridRag2D(
    labels: np.ndarray,
    numberOfLabels: int,
    blockShape=None,
    numberOfThreads: int = -1,
    serialization=None,
):
    del blockShape, numberOfThreads, serialization
    return ExplicitLabelsGridRag2D(labels, numberOfLabels)


def explicitLabelsGridRag3D32(
    labels: np.ndarray,
    numberOfLabels: int,
    blockShape=None,
    numberOfThreads: int = -1,
    serialization=None,
):
    del blockShape, numberOfThreads, serialization
    return ExplicitLabelsGridRag3D32(labels, numberOfLabels)


def explicitLabelsGridRag3D64(
    labels: np.ndarray,
    numberOfLabels: int,
    blockShape=None,
    numberOfThreads: int = -1,
    serialization=None,
):
    del blockShape, numberOfThreads, serialization
    return ExplicitLabelsGridRag3D64(labels, numberOfLabels)


def gridRag(
    labels,
    numberOfLabels=None,
    blockShape=None,
    numberOfThreads=-1,
    serialization=None,
    dtype="uint32",
):
    labels = np.require(labels, dtype=dtype)
    dim = labels.ndim
    numberOfLabels = int(labels.max()) + 1 if numberOfLabels is None else int(numberOfLabels)
    blockShape = [100] * dim if blockShape is None else blockShape
    del blockShape, numberOfThreads, serialization

    if dim == 2:
        return explicitLabelsGridRag2D(labels, numberOfLabels=numberOfLabels)
    if dim == 3:
        factory = explicitLabelsGridRag3D32 if np.dtype(dtype) == np.dtype("uint32") else explicitLabelsGridRag3D64
        return factory(labels, numberOfLabels=numberOfLabels)
    raise RuntimeError("wrong dimension, currently only 2D and 3D is implemented")
