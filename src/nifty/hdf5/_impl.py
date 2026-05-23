from __future__ import annotations

from pathlib import Path
from typing import Sequence

import h5py
import numpy as np


class Hdf5Array:
    def __init__(
        self,
        handle,
        name: str,
        shape: Sequence[int],
        chunk_shape: Sequence[int] | None = None,
        dtype=np.uint32,
    ):
        self._file = handle
        self._name = name
        chunk_shape = tuple(chunk_shape) if chunk_shape is not None else None
        if name in handle:
            self._dataset = handle[name]
        else:
            self._dataset = handle.create_dataset(
                name,
                shape=tuple(shape),
                chunks=chunk_shape,
                dtype=dtype,
            )

    @property
    def shape(self):
        return self._dataset.shape

    @property
    def ndim(self) -> int:
        return self._dataset.ndim

    def readSubarray(self, roi_begin: Sequence[int], roi_end: Sequence[int]) -> np.ndarray:
        slices = tuple(slice(int(b), int(e)) for b, e in zip(roi_begin, roi_end))
        return np.asarray(self._dataset[slices])

    def writeSubarray(self, roi_begin: Sequence[int], values: np.ndarray) -> None:
        values = np.asarray(values)
        roi_end = [int(b) + int(values.shape[i]) for i, b in enumerate(roi_begin)]
        slices = tuple(slice(int(b), int(e)) for b, e in zip(roi_begin, roi_end))
        self._dataset[slices] = values

    def __getitem__(self, indexing):
        roi_begin = []
        roi_end = []
        for item in indexing:
            if isinstance(item, int):
                roi_begin.append(item)
                roi_end.append(item + 1)
            else:
                roi_begin.append(int(item.start or 0))
                roi_end.append(int(item.stop))
        return self.readSubarray(roi_begin, roi_end)

    def __setitem__(self, indexing, value):
        roi_begin = []
        roi_end = []
        for item in indexing:
            roi_begin.append(int(item.start))
            roi_end.append(int(item.stop))
        self.writeSubarray(roi_begin, value)


def _make_array_cls(name: str):
    return type(name, (Hdf5Array,), {})


Hdf5ArrayUInt8 = _make_array_cls("Hdf5ArrayUInt8")
Hdf5ArrayUInt16 = _make_array_cls("Hdf5ArrayUInt16")
Hdf5ArrayUInt32 = _make_array_cls("Hdf5ArrayUInt32")
Hdf5ArrayUInt64 = _make_array_cls("Hdf5ArrayUInt64")
Hdf5ArrayInt8 = _make_array_cls("Hdf5ArrayInt8")
Hdf5ArrayInt16 = _make_array_cls("Hdf5ArrayInt16")
Hdf5ArrayInt32 = _make_array_cls("Hdf5ArrayInt32")
Hdf5ArrayInt64 = _make_array_cls("Hdf5ArrayInt64")
Hdf5ArrayFloat32 = _make_array_cls("Hdf5ArrayFloat32")
Hdf5ArrayFloat64 = _make_array_cls("Hdf5ArrayFloat64")


def createFile(path: str | Path, mode: str = "a"):
    return h5py.File(path, mode)


def hdf5Array(dtype, *args, **kwargs):
    mapping = {
        np.dtype("uint8"): Hdf5ArrayUInt8,
        np.dtype("uint16"): Hdf5ArrayUInt16,
        np.dtype("uint32"): Hdf5ArrayUInt32,
        np.dtype("uint64"): Hdf5ArrayUInt64,
        np.dtype("int8"): Hdf5ArrayInt8,
        np.dtype("int16"): Hdf5ArrayInt16,
        np.dtype("int32"): Hdf5ArrayInt32,
        np.dtype("int64"): Hdf5ArrayInt64,
        np.dtype("float32"): Hdf5ArrayFloat32,
        np.dtype("float64"): Hdf5ArrayFloat64,
    }
    dtype = np.dtype(dtype)
    try:
        cls = mapping[dtype]
    except KeyError as exc:
        raise RuntimeError(f"Datatype {dtype} not supported!") from exc
    return cls(*args, **kwargs)
