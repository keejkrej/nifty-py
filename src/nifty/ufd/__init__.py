from __future__ import annotations

from ._core import Ufd, Ufd_UInt32, Ufd_UInt64

__all__ = ["Ufd", "Ufd_UInt32", "Ufd_UInt64", "ufd", "boost_ufd"]


def ufd(size: int, dtype: str = "uint64") -> Ufd:
    if dtype not in ("uint32", "uint64"):
        raise RuntimeError("dtype must be 'uint32' or 'uint64'")
    if dtype == "uint32":
        return Ufd_UInt32(int(size))
    return Ufd_UInt64(int(size))


def boost_ufd(elements, dtype: str = "uint64") -> Ufd:
    import numpy as np

    elements = np.asarray(elements)
    if dtype not in ("uint32", "uint64"):
        raise RuntimeError("dtype must be 'uint32' or 'uint64'")
    upper_bound = int(elements.max()) + 1
    ufd_obj = ufd(upper_bound, dtype=dtype)
    for a, b in elements:
        ufd_obj.merge(int(a), int(b))
    return ufd_obj
