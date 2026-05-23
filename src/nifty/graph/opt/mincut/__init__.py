from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...undirected import UndirectedGraph
from .._qpbo import solve_pairwise_mincut
from ...._configuration import LogLevel


@dataclass
class MincutVerboseVisitor:
    visitNth: int = 1
    timeLimit: float = 0.0

    def begin(self, solver) -> None:
        del solver

    def end(self, solver) -> None:
        del solver

    def visit(self, solver) -> bool:
        del solver
        return True


class MincutObjective:
    def __init__(self, graph: UndirectedGraph, weights: np.ndarray):
        self._graph = graph
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape[0] != graph.edgeIdUpperBound + 1:
            raise ValueError("weights length must match graph.edgeIdUpperBound + 1")
        self._weights = weights.copy()

    @property
    def graph(self) -> UndirectedGraph:
        return self._graph

    @property
    def weights(self) -> np.ndarray:
        return self._weights

    def evalNodeLabels(self, node_labels: np.ndarray) -> float:
        total = 0.0
        for edge in self._graph.edges():
            u, v = self._graph.uv(edge)
            if node_labels[u] != node_labels[v]:
                total += self._weights[edge]
        return total


MincutObjectiveUndirectedGraph = MincutObjective
MincutObjectiveEdgeContractionGraphUndirectedGraph = MincutObjective


def mincutObjective(graph: UndirectedGraph, weights: np.ndarray) -> MincutObjective:
    return MincutObjective(graph, weights)


@dataclass
class MincutQpboSettings:
    improve: bool = True


class MincutQpboFactory:
    def __init__(self, settings: MincutQpboSettings | None = None):
        self.settings = settings or MincutQpboSettings()

    def create(self, objective: MincutObjective) -> MincutQpboSolver:
        return MincutQpboSolver(objective, self.settings)


class MincutQpboSolver:
    def __init__(self, objective: MincutObjective, settings: MincutQpboSettings):
        self.objective = objective
        self.settings = settings

    def optimize(self, visitor: MincutVerboseVisitor | None = None) -> np.ndarray:
        if visitor is not None:
            visitor.begin(self)
        labels = solve_pairwise_mincut(
            self.objective.graph,
            self.objective.weights,
            improve=self.settings.improve,
        )
        if visitor is not None:
            visitor.end(self)
        return labels


@dataclass
class MincutGreedyAdditiveSettings:
    weightStopCond: float = 0.0
    nodeNumStopCond: float = -1.0
    improve: bool = True


class MincutGreedyAdditiveFactory:
    def __init__(self, settings: MincutGreedyAdditiveSettings | None = None):
        self.settings = settings or MincutGreedyAdditiveSettings()

    def create(self, objective: MincutObjective) -> MincutQpboSolver:
        return MincutQpboSolver(objective, MincutQpboSettings(improve=self.settings.improve))


def _attach_objective_methods(cls: type) -> None:
    cls.verboseVisitor = staticmethod(lambda visitNth=1, timeLimit=0: MincutVerboseVisitor(int(visitNth), float(timeLimit)))
    cls.mincutQpboFactory = staticmethod(lambda improve=True: MincutQpboFactory(MincutQpboSettings(improve=bool(improve))))
    cls.greedyAdditiveFactory = staticmethod(
        lambda weightStopCond=0.0, nodeNumStopCond=-1.0, improve=True: MincutGreedyAdditiveFactory(
            MincutGreedyAdditiveSettings(
                weightStopCond=float(weightStopCond),
                nodeNumStopCond=float(nodeNumStopCond),
                improve=bool(improve),
            )
        )
    )


_attach_objective_methods(MincutObjective)
