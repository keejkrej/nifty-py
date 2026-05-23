from __future__ import annotations

from .. import Configuration

__all__: list[str] = []

if Configuration.WITH_HDF5:
    from . import _impl as _hdf5
    from ._impl import *

    for key in _hdf5.__dict__:
        if not key.startswith("_"):
            __all__.append(key)
