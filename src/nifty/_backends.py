from __future__ import annotations

import importlib.util
from functools import lru_cache


@lru_cache(maxsize=None)
def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def has_hdf5() -> bool:
    return _has_module("h5py")


def has_zarr() -> bool:
    return _has_module("zarr")


def has_qpbo() -> bool:
    return _has_module("thinqpbo")


def has_networkx() -> bool:
    return _has_module("networkx")


def has_pulp() -> bool:
    return _has_module("pulp")


def has_gurobi() -> bool:
    return _has_module("gurobipy")


def has_cplex() -> bool:
    return _has_module("cplex")


def has_glpk() -> bool:
    return has_pulp() and (_has_module("glpk") or _has_module("swiglpk"))


def has_numba() -> bool:
    return _has_module("numba")


def qpbo_available() -> bool:
    """QPBO-style binary energy minimization (thinqpbo or networkx fallback)."""
    return has_qpbo() or has_networkx()
