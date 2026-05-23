"""Lifted multicut stubs for API compatibility."""

from __future__ import annotations

from ...undirected import UndirectedGraph


class LiftedMulticutObjective:
    def __init__(self, graph: UndirectedGraph, weights, lifted_weights):
        raise NotImplementedError("lifted multicut is not yet implemented in nifty-py")


LiftedMulticutObjectiveUndirectedGraph = LiftedMulticutObjective
