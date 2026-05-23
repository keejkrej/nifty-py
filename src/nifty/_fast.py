from __future__ import annotations

import numpy as np

from ._backends import has_numba

if has_numba():
    from numba import njit, prange
else:

    def njit(*args, **kwargs):
        def decorator(func):
            return func

        if args and callable(args[0]):
            return args[0]
        return decorator

    def prange(*args):
        return range(*args)


@njit(cache=True)
def _take_1d(relabeling: np.ndarray, to_relabel: np.ndarray, out: np.ndarray) -> None:
    for i in range(to_relabel.shape[0]):
        out[i] = relabeling[to_relabel[i]]


@njit(cache=True)
def _ufd_find(parents: np.ndarray, element: int) -> int:
    root = element
    while parents[root] != root:
        root = parents[root]
    while element != root:
        tmp = parents[element]
        parents[element] = root
        element = tmp
    return root


@njit(cache=True)
def _ufd_merge(parents: np.ndarray, ranks: np.ndarray, a: int, b: int) -> int:
    r1 = _ufd_find(parents, a)
    r2 = _ufd_find(parents, b)
    if ranks[r1] < ranks[r2]:
        parents[r1] = r2
        return -1
    if ranks[r1] > ranks[r2]:
        parents[r2] = r1
        return -1
    if r1 != r2:
        parents[r2] = r1
        ranks[r1] += 1
        return -1
    return 0


@njit(cache=True)
def _compute_rag_edges_2d(labels: np.ndarray, edge_u: np.ndarray, edge_v: np.ndarray) -> int:
    count = 0
    h, w = labels.shape
    for y in range(h):
        for x in range(w):
            la = labels[y, x]
            if x + 1 < w:
                lb = labels[y, x + 1]
                if la != lb:
                    edge_u[count] = la
                    edge_v[count] = lb
                    count += 1
            if y + 1 < h:
                lb = labels[y + 1, x]
                if la != lb:
                    edge_u[count] = la
                    edge_v[count] = lb
                    count += 1
    return count


@njit(cache=True)
def _compute_rag_edges_3d(labels: np.ndarray, edge_u: np.ndarray, edge_v: np.ndarray) -> int:
    count = 0
    d, h, w = labels.shape
    for z in range(d):
        for y in range(h):
            for x in range(w):
                la = labels[z, y, x]
                if x + 1 < w:
                    lb = labels[z, y, x + 1]
                    if la != lb:
                        edge_u[count] = la
                        edge_v[count] = lb
                        count += 1
                if y + 1 < h:
                    lb = labels[z, y + 1, x]
                    if la != lb:
                        edge_u[count] = la
                        edge_v[count] = lb
                        count += 1
                if z + 1 < d:
                    lb = labels[z + 1, y, x]
                    if la != lb:
                        edge_u[count] = la
                        edge_v[count] = lb
                        count += 1
    return count


def take_1d(relabeling: np.ndarray, to_relabel: np.ndarray) -> np.ndarray:
    relabeling = np.asarray(relabeling)
    flat = np.asarray(to_relabel, dtype=relabeling.dtype).ravel()
    out = np.empty(flat.shape, dtype=relabeling.dtype)
    _take_1d(relabeling, flat, out)
    return out


def compute_rag_edge_pairs(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = np.ascontiguousarray(labels)
    max_edges = labels.size * labels.ndim
    edge_u = np.empty(max_edges, dtype=np.int64)
    edge_v = np.empty(max_edges, dtype=np.int64)
    if labels.ndim == 2:
        count = _compute_rag_edges_2d(labels, edge_u, edge_v)
    elif labels.ndim == 3:
        count = _compute_rag_edges_3d(labels, edge_u, edge_v)
    else:
        raise RuntimeError("numba rag builder supports 2D and 3D only")
    return edge_u[:count], edge_v[:count]
