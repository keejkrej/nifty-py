import numpy as np
import pytest

import nifty
import nifty.graph
import nifty.graph.rag as nrag


class TestUndirectedGridGraph:
    def test_2d_simple_nh(self):
        shape = [3, 4]
        g = nifty.graph.undirectedGridGraph(shape)
        assert g.numberOfNodes == 12

        def vi(x0, x1):
            return x0 * shape[1] + x1

        counter = 0
        e_counter = 0
        for x0 in range(shape[0]):
            for x1 in range(shape[1]):
                u = vi(x0, x1)
                assert u == counter
                coord = g.nodeToCoordinate(u)
                assert g.coordinateToNode(coord) == counter
                assert coord[0] == x0
                assert coord[1] == x1

                if x0 + 1 < shape[0]:
                    v = vi(x0 + 1, x1)
                    e = g.findEdge(u, v)
                    uu, vv = g.uv(e)
                    assert uu != vv
                    assert uu in (u, v)
                    assert vv in (u, v)
                    assert e > -1
                    e_counter += 1
                if x1 + 1 < shape[1]:
                    v = vi(x0, x1 + 1)
                    e = g.findEdge(u, v)
                    uu, vv = g.uv(e)
                    assert uu != vv
                    assert uu in (u, v)
                    assert vv in (u, v)
                    assert e > -1
                    e_counter += 1
                counter += 1

        assert e_counter == g.numberOfEdges


class TestRag:
    def test_explicit_labels_rag2d(self):
        labels = np.array(
            [
                [0, 1, 2],
                [0, 0, 2],
                [3, 3, 2],
                [4, 4, 4],
            ],
            dtype="uint32",
        )
        n_labels = labels.max() + 1
        rag = nrag.gridRag(labels, n_labels, numberOfThreads=1)

        should_edges = [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3), (2, 4), (3, 4)]
        should_not_edges = [(0, 4), (1, 3), (1, 4)]

        assert rag.numberOfNodes == 5
        assert rag.numberOfEdges == len(should_edges)
        assert rag.shape == tuple(labels.shape)

        for edge in should_edges:
            assert rag.findEdge(edge) >= 0
        for edge in should_not_edges:
            assert rag.findEdge(edge) == -1

        with pytest.raises(RuntimeError):
            rag.insertEdge(0, 1)


class TestMulticut:
    def test_greedy_additive(self):
        np.random.seed(7)
        grid_size = [6, 6]

        def nid(x, y):
            return x * grid_size[1] + y

        g = nifty.graph.UndirectedGraph(grid_size[0] * grid_size[1])
        for x in range(grid_size[0]):
            for y in range(grid_size[1]):
                u = nid(x, y)
                if x + 1 < grid_size[0]:
                    g.insertEdge(u, nid(x + 1, y))
                if y + 1 < grid_size[1]:
                    g.insertEdge(u, nid(x, y + 1))

        w = np.random.rand(g.numberOfEdges) * 3.0 - 2.0
        obj = nifty.graph.multicut.multicutObjective(g, w)
        solver = obj.greedyAdditiveFactory().create(obj)
        labels = solver.optimize(obj.verboseVisitor(1000))
        assert labels.shape[0] == g.numberOfNodes
