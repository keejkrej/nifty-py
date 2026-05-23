from __future__ import annotations

from typing import Iterator

import numpy as np


class Ufd:
    """Disjoint-set (union-find) data structure with path compression."""

    def __init__(self, number_of_indices: int):
        self.assign(number_of_indices)

    def assign(self, size: int) -> None:
        size = int(size)
        self._parents = list(range(size))
        self._ranks = [0] * size
        self._number_of_sets = size

    def reset(self) -> None:
        if self._number_of_sets < len(self._parents):
            self._number_of_sets = len(self._parents)
            for j in range(self._number_of_sets):
                self._parents[j] = j

    @property
    def numberOfElements(self) -> int:
        return len(self._parents)

    @property
    def numberOfSets(self) -> int:
        return self._number_of_sets

    def find(self, element: int | np.ndarray) -> int | np.ndarray:
        if isinstance(element, np.ndarray):
            out = np.empty(element.shape, dtype=element.dtype)
            flat = element.ravel()
            flat_out = out.ravel()
            for i, idx in enumerate(flat):
                flat_out[i] = self._find_single(int(idx))
            return out
        return self._find_single(int(element))

    def _find_single(self, element: int) -> int:
        root = element
        while self._parents[root] != root:
            root = self._parents[root]
        while element != root:
            tmp = self._parents[element]
            self._parents[element] = root
            element = tmp
        return root

    def merge(self, element1: int | np.ndarray, element2: int | np.ndarray | None = None) -> None:
        if element2 is None and isinstance(element1, np.ndarray):
            pairs = np.asarray(element1)
            if pairs.ndim == 2 and pairs.shape[1] == 2:
                for a, b in pairs:
                    self.merge(int(a), int(b))
            else:
                raise ValueError("merge expects a pair or an Nx2 array")
            return
        if element2 is None:
            raise TypeError("merge expects two elements or an Nx2 array")

        if isinstance(element2, np.ndarray):
            pairs = np.asarray(element2)
            if pairs.ndim == 2 and pairs.shape[1] == 2:
                for a, b in pairs:
                    self.merge(int(a), int(b))
            else:
                raise ValueError("merge expects a pair or an Nx2 array")
            return

        r1 = self._find_single(int(element1))
        r2 = self._find_single(int(element2))
        if self._ranks[r1] < self._ranks[r2]:
            self._parents[r1] = r2
            self._number_of_sets -= 1
        elif self._ranks[r1] > self._ranks[r2]:
            self._parents[r2] = r1
            self._number_of_sets -= 1
        elif r1 != r2:
            self._parents[r2] = r1
            self._ranks[r1] += 1
            self._number_of_sets -= 1

    def insert(self, number: int) -> None:
        number = int(number)
        start = len(self._parents)
        self._parents.extend(range(start, start + number))
        self._ranks.extend([0] * number)
        self._number_of_sets += number

    def elementLabeling(self) -> np.ndarray:
        out = np.empty(self.numberOfElements, dtype=np.uint64)
        self._element_labeling(out)
        return out

    def _element_labeling(self, out: np.ndarray) -> None:
        rep_to_label: dict[int, int] = {}
        label = 0
        for j in range(self.numberOfElements):
            rep = self._find_single(j)
            if rep not in rep_to_label:
                rep_to_label[rep] = label
                label += 1
            out[j] = rep_to_label[rep]

    def representativesToSets(self) -> list[list[int]]:
        rep_to_label: dict[int, int] = {}
        label = 0
        for j in range(self.numberOfElements):
            rep = self._find_single(j)
            if rep not in rep_to_label:
                rep_to_label[rep] = label
                label += 1

        out: list[list[int]] = [[] for _ in range(label)]
        for j in range(self.numberOfElements):
            rep = self._find_single(j)
            out[rep_to_label[rep]].append(j)
        return out


class Ufd_UInt32(Ufd):
    pass


class Ufd_UInt64(Ufd):
    pass
