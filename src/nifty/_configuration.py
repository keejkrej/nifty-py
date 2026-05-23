"""Runtime feature flags backed by installed Python packages."""

from __future__ import annotations

from ._backends import (
    has_cplex,
    has_glpk,
    has_gurobi,
    has_hdf5,
    has_numba,
    has_pulp,
    has_qpbo,
    has_zarr,
    qpbo_available,
)


class LogLevel:
    NONE = 0
    WARN = 1
    INFO = 2
    DEBUG = 3


class Configuration:
    WITH_HDF5 = has_hdf5()
    WITH_Z5 = has_zarr()
    WITH_ZLIB = True
    WITH_QPBO = qpbo_available()
    WITH_CPLEX = has_cplex()
    WITH_GUROBI = has_gurobi()
    WITH_GLPK = has_glpk() or has_pulp()
    WITH_LP_MP = False
    WITH_VIGRA = False
    WITH_OPENMP = has_numba()
    WITH_NUMBA = has_numba()
    WITH_THINQPBO = has_qpbo()
    WITH_PULP = has_pulp()
