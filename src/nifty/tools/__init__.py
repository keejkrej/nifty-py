from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from multiprocessing import cpu_count

import numpy as np

from .blocking import (
    Block1d,
    Block2d,
    Block3d,
    Block4d,
    BlockWithHalo1d,
    BlockWithHalo2d,
    BlockWithHalo3d,
    BlockWithHalo4d,
    Blocking1d,
    Blocking2d,
    Blocking3d,
    Blocking4d,
    blocking,
)

__all__ = [
    "blocking",
    "take",
    "takeDict",
    "mapFeaturesToLabelArray",
    "parallelForEach",
    "progressBar",
    "Blocking1d",
    "Blocking2d",
    "Blocking3d",
    "Blocking4d",
    "Block1d",
    "Block2d",
    "Block3d",
    "Block4d",
    "BlockWithHalo1d",
    "BlockWithHalo2d",
    "BlockWithHalo3d",
    "BlockWithHalo4d",
]


def take(relabeling: np.ndarray, to_relabel: np.ndarray) -> np.ndarray:
    from .._fast import take_1d

    relabeling = np.asarray(relabeling)
    shape = to_relabel.shape
    return take_1d(relabeling, to_relabel).reshape(shape)


def takeDict(relabeling: dict[int, int], to_relabel: np.ndarray) -> np.ndarray:
    shape = to_relabel.shape
    flat = np.asarray(to_relabel).ravel()
    out = np.empty(flat.shape, dtype=np.uint64)
    for i, value in enumerate(flat):
        out[i] = relabeling[int(value)]
    return out.reshape(shape)


def mapFeaturesToLabelArray(
    label_array: np.ndarray,
    feature_array: np.ndarray,
    ignore_label: int = -1,
    fill_value: float = 0.0,
    nb_threads: int = -1,
) -> np.ndarray:
    label_array = np.asarray(label_array, dtype=np.int64).ravel()
    feature_array = np.asarray(feature_array, dtype=np.float32)
    n = label_array.shape[0]
    nb_features = feature_array.shape[1]
    out = np.full((n, nb_features), fill_value, dtype=np.float32)
    for n_id in range(n):
        label = label_array[n_id]
        if label != ignore_label and label < feature_array.shape[0]:
            out[n_id] = feature_array[label]
    return out.reshape(label_array.shape + (nb_features,))


def parallelForEach(iterable, f, nWorkers: int | None = None, showBar: bool = False, size=None, name=None):
    if nWorkers in (-1, None):
        nWorkers = cpu_count()
    if not showBar:
        if nWorkers in (0, 1):
            for item in iterable:
                f(item)
        else:
            with ThreadPoolExecutor(max_workers=nWorkers) as executor:
                for item in iterable:
                    executor.submit(f, item)
        return

    if size is None:
        raise RuntimeError("if showBar==True, size must be specified")

    done = [0]

    def wrapped(val):
        f(val)
        done[0] += 1
        bar.update(done[0])

    with progressBar(size=size, name=name) as bar:
        parallelForEach(iterable=iterable, f=wrapped, nWorkers=nWorkers, showBar=False)


class Progressbar:
    def __init__(self, size: int, name: str | None = None):
        self.maxValue = size
        self.name = name or ""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        info = f"{self.maxValue}/{self.maxValue}"
        print(info.ljust(20))

    def update(self, val: int):
        info = f"{val}/{self.maxValue}"
        print(info.ljust(20), end="\r", flush=True)


def progressBar(size: int, name: str | None = None) -> Progressbar:
    return Progressbar(size, name)
