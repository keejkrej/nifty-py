import numpy as np

import nifty
import nifty.graph
import nifty.graph.agglo as nagglo


def test_agglomerative_clustering():
    g = nifty.graph.UndirectedGraph(4)
    edges = np.array([[0, 1], [0, 2], [0, 3]], dtype="uint64")
    g.insertEdges(edges)

    edge_indicators = np.ones(g.numberOfEdges)
    edge_sizes = np.ones(g.numberOfEdges)
    node_sizes = np.ones(g.numberOfNodes)

    cluster_policy = nagglo.edgeWeightedClusterPolicy(
        graph=g,
        edgeIndicators=edge_indicators,
        edgeSizes=edge_sizes,
        nodeSizes=node_sizes,
    )
    clustering = nagglo.agglomerativeClustering(cluster_policy)
    clustering.run()
    seg = clustering.result()
    assert seg.shape == (4,)
