import numpy as np
import pytest

import nifty
from nifty import Configuration


def test_configuration_reflects_python_backends():
    assert Configuration.WITH_HDF5 is True
    assert Configuration.WITH_NUMBA is True
    assert Configuration.WITH_PULP is True
    assert Configuration.WITH_QPBO is True
    assert Configuration.WITH_GLPK is True


def test_hdf5_array_roundtrip(tmp_path):
    if not Configuration.WITH_HDF5:
        pytest.skip("h5py not installed")

    import nifty.hdf5 as nhdf5

    path = tmp_path / "test.h5"
    with nhdf5.createFile(path) as handle:
        arr = nhdf5.hdf5Array("uint32", handle, "labels", [4, 4], [2, 2])
        data = np.arange(16, dtype=np.uint32).reshape(4, 4)
        arr.writeSubarray([0, 0], data)
        read = arr.readSubarray([0, 0], [4, 4])
        assert np.array_equal(read, data)


def test_mincut_objective():
    g = nifty.graph.UndirectedGraph(4)
    g.insertEdges(np.array([[0, 1], [1, 2], [2, 3]], dtype=np.uint64))
    w = np.array([1.0, 2.0, 3.0])
    obj = nifty.graph.opt.mincut.mincutObjective(g, w)
    labels = np.array([0, 0, 1, 1], dtype=np.uint64)
    assert obj.evalNodeLabels(labels) == 2.0


def test_mincut_qpbo_solver():
    g = nifty.graph.UndirectedGraph(4)
    g.insertEdges(np.array([[0, 1], [1, 2], [2, 3]], dtype=np.uint64))
    w = np.array([1.0, 1.0, 1.0])
    obj = nifty.graph.opt.mincut.mincutObjective(g, w)
    solver = obj.mincutQpboFactory(improve=False).create(obj)
    labels = solver.optimize()
    assert labels.shape == (4,)
