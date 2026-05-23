from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np

from ...undirected import UndirectedGraph
from ...._configuration import Configuration, LogLevel
from ._ilp import solve_multicut_ilp


@dataclass
class IlpBackendSettings:
    relativeGap: float = 0.0
    absoluteGap: float = 0.0
    memLimit: float = -1.0


def ilpSettings(relativeGap=0.0, absoluteGap=0.0, memLimit=-1.0) -> IlpBackendSettings:
    return IlpBackendSettings(
        relativeGap=float(relativeGap),
        absoluteGap=float(absoluteGap),
        memLimit=float(memLimit),
    )


class MulticutObjective:
    def __init__(self, graph: UndirectedGraph, weights: np.ndarray):
        self._graph = graph
        weights = np.asarray(weights, dtype=np.float64)
        if weights.ndim != 1:
            raise ValueError("weights must be one-dimensional")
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
        node_labels = np.asarray(node_labels, dtype=np.uint64)
        total = 0.0
        for edge in self._graph.edges():
            u, v = self._graph.uv(edge)
            if node_labels[u] != node_labels[v]:
                total += self._weights[edge]
        return total


MulticutObjectiveUndirectedGraph = MulticutObjective


def multicutObjective(graph: UndirectedGraph, weights: np.ndarray) -> MulticutObjective:
    return MulticutObjective(graph, weights)


@dataclass
class MulticutGreedyAdditiveSettings:
    weightStopCond: float = 0.0
    nodeNumStopCond: float = -1.0
    visitNth: int = 1
    seed: int = 42
    addNoise: bool = False
    sigma: float = 1.0


@dataclass
class VerboseVisitor:
    visitNth: int = 1
    timeLimitSolver: float = float("inf")
    timeLimitTotal: float = float("inf")
    logLevel: int = LogLevel.WARN
    log_names: list[str] = field(default_factory=list)
    log_values: list[float] = field(default_factory=list)

    def addLogNames(self, names: list[str]) -> None:
        self.log_names = list(names)
        self.log_values = [0.0] * len(names)

    def setLogValue(self, index: int, value: float) -> None:
        self.log_values[index] = value

    def begin(self, solver) -> None:
        del solver

    def end(self, solver) -> None:
        del solver

    def visit(self, solver) -> bool:
        del solver
        return True


class MulticutGreedyAdditiveFactory:
    def __init__(self, settings: MulticutGreedyAdditiveSettings | None = None):
        self.settings = settings or MulticutGreedyAdditiveSettings()

    def create(self, objective: MulticutObjective) -> MulticutGreedyAdditiveSolver:
        return MulticutGreedyAdditiveSolver(objective, self.settings)


class MulticutGreedyAdditiveSolver:
    def __init__(self, objective: MulticutObjective, settings: MulticutGreedyAdditiveSettings):
        self.objective = objective
        self.settings = settings

    def optimize(self, visitor: VerboseVisitor | None = None) -> np.ndarray:
        graph = self.objective.graph
        n_nodes = graph.numberOfNodes
        node_labels = np.arange(n_nodes, dtype=np.uint64)

        if graph.numberOfEdges == 0:
            return node_labels

        if visitor is not None:
            visitor.addLogNames(["#nodes", "topWeight"])
            visitor.begin(self)

        # cluster id per node
        cluster = list(range(n_nodes))
        cluster_size = [1] * n_nodes

        # active edges between cluster representatives: (a, b) with a < b -> weight
        active: dict[tuple[int, int], float] = {}
        for edge in graph.edges():
            u, v = graph.uv(edge)
            key = (u, v) if u < v else (v, u)
            active[key] = active.get(key, 0.0) + float(self.objective.weights[edge])

        heap: list[tuple[float, int, int]] = []
        counter = 0
        for (u, v), weight in active.items():
            heapq.heappush(heap, (-weight, counter, u, v))
            counter += 1

        current_nodes = n_nodes
        step = 0

        def find(node: int) -> int:
            while cluster[node] != node:
                cluster[node] = cluster[cluster[node]]
                node = cluster[node]
            return node

        def merge(a: int, b: int) -> int:
            nonlocal current_nodes
            ra, rb = find(a), find(b)
            if ra == rb:
                return ra
            if cluster_size[ra] < cluster_size[rb]:
                ra, rb = rb, ra
            cluster[rb] = ra
            cluster_size[ra] += cluster_size[rb]
            current_nodes -= 1
            return ra

        while heap:
            neg_w, _, u, v = heapq.heappop(heap)
            weight = -neg_w
            if weight <= self.settings.weightStopCond:
                break

            ru, rv = find(u), find(v)
            if ru == rv:
                continue

            new_root = merge(u, v)
            dead_root = rv if new_root == ru else ru

            # rewire edges from dead cluster to surviving cluster
            to_update: list[tuple[int, int, float]] = []
            for (a, b), w in list(active.items()):
                if a != dead_root and b != dead_root:
                    continue
                other = b if a == dead_root else a
                other_root = find(other)
                if other_root == new_root:
                    del active[(a, b)]
                    continue
                new_key = (new_root, other_root) if new_root < other_root else (other_root, new_root)
                to_update.append((a, b, w, new_key))

            for a, b, w, new_key in to_update:
                del active[(a, b)]
                active[new_key] = active.get(new_key, 0.0) + w
                heapq.heappush(heap, (-active[new_key], counter, new_key[0], new_key[1]))
                counter += 1

            if self.settings.nodeNumStopCond > 0:
                target = (
                    int(self.settings.nodeNumStopCond)
                    if self.settings.nodeNumStopCond >= 1.0
                    else int(graph.numberOfNodes * self.settings.nodeNumStopCond + 0.5)
                )
                if current_nodes <= target:
                    break
            if current_nodes <= 1:
                break

            step += 1
            if visitor is not None and step % self.settings.visitNth == 0:
                top_weight = -heap[0][0] if heap else 0.0
                visitor.setLogValue(0, current_nodes)
                visitor.setLogValue(1, top_weight)
                if not visitor.visit(self):
                    break

        for node in range(n_nodes):
            node_labels[node] = find(node)

        if visitor is not None:
            visitor.end(self)
        return node_labels


class MulticutDecomposerFactory:
    def __init__(self, submodel_factory=None, fallthrough_factory=None, number_of_threads: int = 1):
        self.submodel_factory = submodel_factory or MulticutGreedyAdditiveFactory()
        self.fallthrough_factory = fallthrough_factory or MulticutGreedyAdditiveFactory()
        self.number_of_threads = number_of_threads

    def create(self, objective: MulticutObjective) -> MulticutGreedyAdditiveSolver:
        del self.number_of_threads
        return self.submodel_factory.create(objective)


class MulticutIlpFactory:
    def __init__(self, ilp_solver: str | None = None):
        self.ilp_solver = ilp_solver

    def create(self, objective: MulticutObjective) -> MulticutIlpSolver:
        return MulticutIlpSolver(objective, self.ilp_solver)


class MulticutIlpSolver:
    def __init__(self, objective: MulticutObjective, ilp_solver: str | None):
        self.objective = objective
        self.ilp_solver = ilp_solver

    def optimize(self, visitor=None) -> np.ndarray:
        del visitor
        return solve_multicut_ilp(
            self.objective.graph,
            self.objective.weights,
            solver_name=self.ilp_solver,
        )


class ChainedSolversFactory:
    def __init__(self, factories: list):
        self.factories = factories

    def create(self, objective: MulticutObjective) -> ChainedMulticutSolver:
        return ChainedMulticutSolver(objective, self.factories)


class ChainedMulticutSolver:
    def __init__(self, objective: MulticutObjective, factories: list):
        self.objective = objective
        self.factories = factories

    def optimize(self, visitor=None) -> np.ndarray:
        labels = np.arange(self.objective.graph.numberOfNodes, dtype=np.uint64)
        for factory in self.factories:
            solver = factory.create(self.objective)
            labels = solver.optimize(visitor)
        return labels


def _attach_objective_methods(cls: type) -> None:
    cls.verboseVisitor = staticmethod(
        lambda visitNth=1, timeLimitSolver=float("inf"), timeLimitTotal=float("inf"), logLevel=LogLevel.WARN: VerboseVisitor(
            visitNth=int(visitNth),
            timeLimitSolver=float(timeLimitSolver),
            timeLimitTotal=float(timeLimitTotal),
            logLevel=logLevel,
        )
    )
    cls.loggingVisitor = cls.verboseVisitor

    def greedy_additive_factory(weightStopCond=0.0, nodeNumStopCond=-1.0, visitNth=1):
        settings = MulticutGreedyAdditiveSettings(
            weightStopCond=float(weightStopCond),
            nodeNumStopCond=float(nodeNumStopCond),
            visitNth=int(visitNth),
        )
        return MulticutGreedyAdditiveFactory(settings)

    cls.greedyAdditiveFactory = staticmethod(greedy_additive_factory)
    cls.defaultFactory = cls.greedyAdditiveFactory

    def multicut_decomposer_factory(submodelFactory=None, fallthroughFactory=None, numberOfThreads=1):
        return MulticutDecomposerFactory(submodelFactory, fallthroughFactory, numberOfThreads)

    cls.multicutDecomposerFactory = staticmethod(multicut_decomposer_factory)

    def chained_solvers_factory(factories):
        return ChainedSolversFactory(factories)

    cls.chainedSolversFactory = staticmethod(chained_solvers_factory)

    def multicut_ilp_factory(ilpSolver=None, addThreeCyclesConstraints=True, addOnlyViolatedThreeCyclesConstraints=True, ilpSolverSettings=None):
        del addThreeCyclesConstraints, addOnlyViolatedThreeCyclesConstraints, ilpSolverSettings
        if not Configuration.WITH_PULP:
            raise RuntimeError("multicut ILP requires pulp")
        if ilpSolver is None:
            if Configuration.WITH_CPLEX:
                ilpSolver = "cplex"
            elif Configuration.WITH_GUROBI:
                ilpSolver = "gurobi"
            elif Configuration.WITH_GLPK:
                ilpSolver = "glpk"
        return MulticutIlpFactory(ilpSolver)

    cls.multicutIlpFactory = staticmethod(multicut_ilp_factory)
    if Configuration.WITH_CPLEX:
        cls.multicutIlpCplexFactory = staticmethod(lambda **kw: multicut_ilp_factory(ilpSolver="cplex", **kw))
    if Configuration.WITH_GUROBI:
        cls.multicutIlpGurobiFactory = staticmethod(lambda **kw: multicut_ilp_factory(ilpSolver="gurobi", **kw))
    if Configuration.WITH_GLPK:
        cls.multicutIlpGlpkFactory = staticmethod(lambda **kw: multicut_ilp_factory(ilpSolver="glpk", **kw))


_attach_objective_methods(MulticutObjective)

MulticutObjectiveEdgeContractionGraphUndirectedGraph = MulticutObjective
