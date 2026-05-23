import numpy as np
import pytest

import nifty.tools as nt
from nifty.ufd import ufd


class TestBlocking:
    def test_blocking_blocks_per_axis(self):
        blocking = nt.blocking(
            roiBegin=[0, 0, 0],
            roiEnd=[5, 6, 7],
            blockShape=[3, 3, 3],
            blockShift=[0, 0, 0],
        )
        assert blocking.blocksPerAxis == (2, 2, 3)

        blocking = nt.blocking(
            roiBegin=[0, 0, 0],
            roiEnd=[5, 6, 7],
            blockShape=[3, 3, 3],
            blockShift=[0, 1, 0],
        )
        assert blocking.blocksPerAxis == (2, 3, 3)

    def test_blocking_2d(self):
        blocking = nt.blocking(
            roiBegin=[0, 0],
            roiEnd=[5, 7],
            blockShape=[3, 3],
            blockShift=[0, 0],
        )
        assert blocking.blocksPerAxis == (2, 3)

        halo = [2, 2]
        blocks = [blocking.getBlock(i) for i in range(blocking.numberOfBlocks)]
        blocks_with_halo = [blocking.getBlockWithHalo(i, halo) for i in range(blocking.numberOfBlocks)]

        assert blocks[0].begin == (0, 0)
        assert blocks[0].end == (3, 3)
        assert blocks_with_halo[0].innerBlock.begin == (0, 0)
        assert blocks_with_halo[0].innerBlock.end == (3, 3)
        assert blocks_with_halo[0].outerBlock.begin == (0, 0)
        assert blocks_with_halo[0].outerBlock.end == (5, 5)

    def test_neighbors(self):
        blocking = nt.blocking(roiBegin=[0, 0, 0], roiEnd=[40, 35, 17], blockShape=[5, 5, 5])
        neighbors = {}
        for block_id in range(blocking.numberOfBlocks):
            nbrs = [
                blocking.getNeighborId(block_id, axis=i // 2, lower=bool(i % 2))
                for i in range(6)
            ]
            neighbors[block_id] = [nbr for nbr in nbrs if nbr != -1]

        for block_id, nbrs in neighbors.items():
            for nbr_id in nbrs:
                assert block_id in neighbors[nbr_id]


class TestUfd:
    def test_merge_and_labeling(self):
        ds = ufd(5)
        ds.merge(np.array([[0, 1], [2, 3]], dtype=np.uint64))
        labels = ds.elementLabeling()
        assert labels[0] == labels[1]
        assert labels[2] == labels[3]
        assert labels[0] != labels[2]


class TestTake:
    def test_take(self):
        relabeling = np.array([10, 20, 30], dtype=np.uint64)
        values = np.array([[0, 1], [2, 2]], dtype=np.uint64)
        out = nt.take(relabeling, values)
        assert out.tolist() == [[10, 20], [30, 30]]
