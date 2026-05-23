from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class Block:
    begin: tuple[int, ...]
    end: tuple[int, ...]

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(e - b for b, e in zip(self.begin, self.end))


@dataclass(frozen=True)
class BlockWithHalo:
    outerBlock: Block
    innerBlock: Block

    @property
    def innerBlockLocal(self) -> Block:
        l_begin = tuple(i - o for i, o in zip(self.innerBlock.begin, self.outerBlock.begin))
        l_end = tuple(i - o for i, o in zip(self.innerBlock.end, self.outerBlock.begin))
        return Block(l_begin, l_end)


class Blocking:
    def __init__(
        self,
        roi_begin: Sequence[int],
        roi_end: Sequence[int],
        block_shape: Sequence[int],
        block_shift: Sequence[int] | None = None,
    ):
        self._dim = len(roi_begin)
        self._roi_begin = tuple(int(v) for v in roi_begin)
        self._roi_end = tuple(int(v) for v in roi_end)
        self._block_shape = tuple(int(v) for v in block_shape)
        self._block_shift = tuple(int(v) for v in (block_shift or [0] * self._dim))

        self._blocks_per_axis: list[int] = []
        self._number_of_blocks = 1
        for d in range(self._dim):
            dim_size = self._roi_end[d] - (self._roi_begin[d] - self._block_shift[d])
            bs = self._block_shape[d]
            bpa = dim_size // bs + int(dim_size % bs != 0)
            self._blocks_per_axis.append(bpa)
            self._number_of_blocks *= bpa

        self._blocks_per_axis_strides = [1] * self._dim
        for d in range(self._dim - 2, -1, -1):
            self._blocks_per_axis_strides[d] = (
                self._blocks_per_axis_strides[d + 1] * self._blocks_per_axis[d + 1]
            )

    @property
    def roiBegin(self) -> tuple[int, ...]:
        return self._roi_begin

    @property
    def roiEnd(self) -> tuple[int, ...]:
        return self._roi_end

    @property
    def blockShape(self) -> tuple[int, ...]:
        return self._block_shape

    @property
    def blockShift(self) -> tuple[int, ...]:
        return self._block_shift

    @property
    def blocksPerAxis(self) -> tuple[int, ...]:
        return tuple(self._blocks_per_axis)

    @property
    def numberOfBlocks(self) -> int:
        return self._number_of_blocks

    def _block_axis_position(self, block_id: int, axis: int) -> int:
        index = block_id
        block_pos = 0
        for d in range(self._dim):
            block_pos = index // self._blocks_per_axis_strides[d]
            index -= block_pos * self._blocks_per_axis_strides[d]
            if d == axis:
                return block_pos
        return block_pos

    def getBlock(self, block_index: int) -> Block:
        index = int(block_index)
        begin_coord: list[int] = []
        end_coord: list[int] = []
        for d in range(self._dim):
            block_coord = index // self._blocks_per_axis_strides[d]
            index -= block_coord * self._blocks_per_axis_strides[d]
            begin_at_d = (self._roi_begin[d] - self._block_shift[d]) + block_coord * self._block_shape[d]
            end_at_d = min(begin_at_d + self._block_shape[d], self._roi_end[d])
            begin_coord.append(max(begin_at_d, self._roi_begin[d]))
            end_coord.append(end_at_d)
        return Block(tuple(begin_coord), tuple(end_coord))

    def getBlockWithHalo(
        self,
        block_index: int,
        halo_begin: Sequence[int],
        halo_end: Sequence[int] | None = None,
    ) -> BlockWithHalo:
        if halo_end is None:
            halo_end = halo_begin
        inner = self.getBlock(block_index)
        outer_begin: list[int] = []
        outer_end: list[int] = []
        for d in range(self._dim):
            outer_begin.append(max(inner.begin[d] - int(halo_begin[d]), self._roi_begin[d]))
            outer_end.append(min(inner.end[d] + int(halo_end[d]), self._roi_end[d]))
        return BlockWithHalo(Block(tuple(outer_begin), tuple(outer_end)), inner)

    def getNeighborId(self, block_id: int, axis: int, lower: bool) -> int:
        block_pos = self._block_axis_position(block_id, axis)
        if lower and block_pos == 0:
            return -1
        if not lower and block_pos == self._blocks_per_axis[axis] - 1:
            return -1
        stride = self._blocks_per_axis_strides[axis]
        return block_id + (-stride if lower else stride)

    def blockGridPosition(self, block_index: int) -> tuple[int, ...]:
        return tuple(self._block_axis_position(block_index, d) for d in range(self._dim))

    def coordinatesToBlockId(self, coordinates: Sequence[int]) -> int:
        block_index = 0
        for d in range(self._dim):
            block_index += (coordinates[d] // self._block_shape[d]) * self._blocks_per_axis_strides[d]
        return block_index

    def getBlockIdsInBoundingBox(
        self, roi_begin: Sequence[int], roi_end: Sequence[int]
    ) -> list[int]:
        ids: list[int] = []
        for block_id in range(self.numberOfBlocks):
            block = self.getBlock(block_id)
            if all(
                block.begin[d] >= roi_begin[d] and block.end[d] <= roi_end[d]
                for d in range(self._dim)
            ):
                ids.append(block_id)
        return ids

    def getBlockIdsOverlappingBoundingBox(
        self, roi_begin: Sequence[int], roi_end: Sequence[int]
    ) -> list[int]:
        if self._dim != 3:
            raise NotImplementedError("getBlockIdsOverlappingBoundingBox is only implemented for 3D")

        min_chunk = [math.floor(roi_begin[d] / self._block_shape[d]) for d in range(3)]
        max_chunk = [
            int(math.ceil(roi_end[d] / float(self._block_shape[d]))) for d in range(3)
        ]
        for d in range(3):
            if min_chunk[d] == max_chunk[d]:
                max_chunk[d] += 1

        ids: list[int] = []
        for cx in range(min_chunk[0], max_chunk[0]):
            for cy in range(min_chunk[1], max_chunk[1]):
                for cz in range(min_chunk[2], max_chunk[2]):
                    ids.append(
                        self._blocks_per_axis_strides[0] * cx
                        + self._blocks_per_axis_strides[1] * cy
                        + self._blocks_per_axis_strides[2] * cz
                    )
        return ids


def _make_blocking_cls(dim: int):
    name = f"Blocking{dim}d"
    return type(name, (Blocking,), {})


Blocking1d = _make_blocking_cls(1)
Blocking2d = _make_blocking_cls(2)
Blocking3d = _make_blocking_cls(3)
Blocking4d = _make_blocking_cls(4)
Block1d = Block
Block2d = Block
Block3d = Block
Block4d = Block
BlockWithHalo1d = BlockWithHalo
BlockWithHalo2d = BlockWithHalo
BlockWithHalo3d = BlockWithHalo
BlockWithHalo4d = BlockWithHalo


def blocking(
    roiBegin: Sequence[int],
    roiEnd: Sequence[int],
    blockShape: Sequence[int],
    blockShift: Sequence[int] | None = None,
) -> Blocking:
    ndim = len(roiBegin)
    if ndim not in (1, 2, 3, 4):
        raise RuntimeError("only 1, 2, 3 and 4d blocking is currently implemented")
    cls = {1: Blocking1d, 2: Blocking2d, 3: Blocking3d, 4: Blocking4d}[ndim]
    if blockShift is None:
        blockShift = [0] * ndim
    return cls(
        [int(v) for v in roiBegin],
        [int(v) for v in roiEnd],
        [int(v) for v in blockShape],
        [int(v) for v in blockShift],
    )
